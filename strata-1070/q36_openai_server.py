#!/usr/bin/env python3
"""q36_openai_server.py - an OpenAI-compatible HTTP front end for Strata's strata-q36 engine on the GTX 1070.

setup.py's server refuses Qwen3.6 (a `preview_family` there) and the `strata` binary cannot drive qwen35moe,
so this script plays the part serve/server.py plays for a supported family:

  * it reads the tokenizer and chat template from the GGUF (terminal/tools/strata_tokenizer.py, gguf_reader.py)
  * it keeps one `strata-q36 --serve` process resident (weights, the 8.54 GiB pinned expert arena and the VRAM
    tier load once) and drives the engine protocol: `GEN <max_new> [k=v ...] <id,id,...>` -> `T <id>` ... `DONE`
  * it answers POST /v1/chat/completions (stream and non-stream), POST /v1/completions,
    GET /v1/models, GET /v1/status, GET /metrics, and GET /health

Requests are serialized: one engine, one slot at a time (the engine's own --batch mode is not used here).

  python3 q36_openai_server.py --model /home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf --port 8081
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import deque
import contextlib
import json
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SRC = pathlib.Path("/home/owner/llama.cpp/strata-src")
sys.path.insert(0, str(SRC / "terminal/tools"))
sys.path.insert(0, str(SRC / "terminal"))

import jinja2                                     # noqa: E402
from gguf_reader import GGUFFile                  # noqa: E402
from strata_tokenizer import Tokenizer            # noqa: E402
from serve.server import Vision                   # noqa: E402

STOP_MARKERS = ("<|im_end|>", "<|endoftext|>")
VISION_MARKERS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>")
MAX_IMAGE_BYTES = 32 << 20


class Engine:
    """One resident `strata-q36 --serve` process, one request at a time."""

    def __init__(self, exe, model, ctx, chunk, cpu_threads, extra_args, log_path):
        self.model = model
        self.log = open(log_path, "a")
        self.lock = threading.Lock()
        self.metrics_lock = threading.Lock()
        self.info = {}
        self.died = 0
        self.generation = 0
        self.started_at = time.time()
        self.request_count = 0
        self.last_request_at = None
        self.last_timings = None
        self.live = None
        self.requests = deque(maxlen=100)
        self.totals = {
            "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
            "prompt_ms": 0, "decode_ms": 0, "since": self.started_at,
        }
        args = [exe, "--serve", "--model", model, "--max-context", str(ctx), "--chunk", str(chunk)]
        if cpu_threads:
            args += ["--cpu-threads", str(cpu_threads)]
        self.args = args + list(extra_args)
        self.log_path = log_path
        self._spawn()

    def _spawn(self):
        """Start the engine and wait for READY (the expert placement alone takes ~60 s on this box)."""
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, bufsize=1)
        deadline = time.time() + 900
        while True:
            l = self._line()
            if l is None:
                raise SystemExit("the engine died before READY (see %s)" % self.log_path)
            if l.startswith("INFO "):
                for kv in l.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = v
            if l.startswith("READY"):
                print("[engine] READY %s" % l[6:].strip(), flush=True)
                self.generation += 1
                break
            if time.time() > deadline:
                raise SystemExit("the engine did not reach READY in 900 s")

    def alive(self):
        return self.p.poll() is None

    def _line(self):
        """Read one protocol line, printing the engine's own stderr-style chatter on stdout instead."""
        while True:
            l = self.p.stdout.readline()
            if not l:
                return None
            l = l.rstrip("\n")
            if not l:
                continue
            if l.startswith(("INFO ", "strata-q36:")):
                print("[engine] " + l, flush=True)
                continue
            return l

    def generate(self, ids, max_new, keys, on_token, pictures=None):
        with self.lock:
            if not self.alive():                       # a previous crash: load the weights again
                self.died += 1
                print("[engine] respawning (attempt %d)" % self.died, flush=True)
                self._spawn()
            started_at = time.time()
            started = time.perf_counter()
            with self.metrics_lock:
                self.request_count += 1
                request_id = "q36-%d" % self.request_count
                self.live = {
                    "id": request_id, "state": "reading", "started": started,
                    "prompt_tokens": len(ids), "max_tokens": max_new, "generated": 0,
                    "first_token": None,
                }
            head = "%s %d" % ("GENI" if pictures else "GEN", max_new)
            if keys:
                head += " " + " ".join("%s=%s" % (k, v) for k, v in keys.items())
            out, finish, stats = [], "length", {}
            try:
                temporary = tempfile.NamedTemporaryFile(prefix="q36-images-", suffix=".sve", dir="/tmp") \
                    if pictures else contextlib.nullcontext(None)
                with temporary as emb:
                    if pictures:
                        blobs, image_keys = pictures
                        for blob in blobs:
                            emb.write(blob)
                        emb.flush()
                        head += " img_keys=%s %s" % (",".join(image_keys), emb.name)
                    self.p.stdin.write("%s %s\n" % (head, ",".join(map(str, ids))))
                    self.p.stdin.flush()
                    while True:
                        l = self._line()
                        if l is None:
                            rc = self.p.poll()
                            raise RuntimeError("the engine died mid-request (exit %s, see %s)" % (rc, self.log_path))
                        if l.startswith("T "):
                            t = int(l.split()[1])
                            out.append(t)
                            with self.metrics_lock:
                                if self.live:
                                    self.live["state"] = "generating"
                                    self.live["generated"] = len(out)
                                    if self.live["first_token"] is None:
                                        self.live["first_token"] = time.perf_counter()
                            if on_token:
                                on_token(t)
                        elif l.startswith("PP "):
                            stats["pp"] = l
                        elif l.startswith("DONE"):
                            # DONE <produced> <prompt_ids> <prompt_ms> <gen_ms> <stop|length|cancel> ...
                            f = l.split()
                            finish = f[5] if len(f) > 5 else "stop"
                            stats["prompt_ms"] = f[3] if len(f) > 3 else "0"
                            stats["gen_ms"] = f[4] if len(f) > 4 else "0"
                            break
                        elif l.startswith("ERR"):
                            raise RuntimeError("engine: " + l)
            except Exception:
                finish = "error"
                raise
            finally:
                self._record_request(request_id, started_at, started, ids, out, finish, stats)
            return out, finish, stats

    def _record_request(self, request_id, started_at, started, ids, out, finish, stats):
        def milliseconds(name):
            try:
                return max(0, float(stats.get(name, 0)))
            except (TypeError, ValueError):
                return None

        prompt_ms, decode_ms = milliseconds("prompt_ms"), milliseconds("gen_ms")
        ended_at = time.time()
        duration_s = max(0, time.perf_counter() - started)
        decode_tps = round(len(out) / (decode_ms / 1000), 1) if decode_ms else None
        record = {
            "id": request_id, "time": started_at, "finish": finish,
            "prompt_tokens": len(ids), "output_tokens": len(out), "reused": None,
            "prompt_ms": prompt_ms, "decode_ms": decode_ms, "decode_tok_s": decode_tps,
            "duration_s": round(duration_s, 3),
        }
        with self.metrics_lock:
            self.requests.append(record)
            self.last_request_at = ended_at
            self.last_timings = {"prompt_ms": prompt_ms, "gen_ms": decode_ms}
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += len(ids)
            self.totals["output_tokens"] += len(out)
            if prompt_ms is not None:
                self.totals["prompt_ms"] += prompt_ms
            if decode_ms is not None:
                self.totals["decode_ms"] += decode_ms
            self.live = None

    def status_snapshot(self):
        with self.metrics_lock:
            totals = dict(self.totals)
            in_flight = int(self.live is not None)
            last_request_at = self.last_request_at
            last_timings = dict(self.last_timings) if self.last_timings else None
        ctx = CHAT.ctx
        return {
            "service": "strata",
            "model": CHAT.name,
            "loaded": self.alive(),
            "engine": self.info.get("version"),
            "started": int(self.started_at),
            "uptime_s": max(0, int(time.time() - self.started_at)),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": 1, "requested": 1},
            "dialects": ["/v1/chat/completions", "/v1/completions", "/v1/messages"],
            "vision": {"enabled": VISION is not None, "available": bool(VISION and VISION.alive()), "error": None},
            "activity": {
                "requests": totals["requests"] + in_flight,
                "in_flight": in_flight,
                "last_request_at": int(last_request_at) if last_request_at else None,
            },
            "last_timings": last_timings,
        }

    def metrics_snapshot(self):
        now = time.time()
        with self.metrics_lock:
            live = dict(self.live) if self.live else None
            requests = [dict(row) for row in reversed(self.requests)]
            totals = dict(self.totals)
        if live:
            elapsed = max(0, time.perf_counter() - live.pop("started"))
            first_token = live.pop("first_token")
            live["elapsed_s"] = round(elapsed, 1)
            live["tok_s"] = (
                round(live["generated"] / max(0.001, time.perf_counter() - first_token), 1)
                if first_token and live["generated"] else None
            )
            live.update(queued=0, prompt_read=None, prompt_total=None, prefill_tok_s_mean=None, reused=None)
            live["running"] = 1
        else:
            live = {
                "state": "idle" if self.alive() else "unloaded", "queued": 0,
                "phase": None, "prompt_tokens": None, "prompt_read": None, "prompt_total": None,
                "generated": None, "max_tokens": None, "elapsed_s": None, "tok_s": None,
                "prefill_tok_s_mean": None, "reused": None, "running": 0,
            }
        return {
            "engine": {
                **self.info, "model": CHAT.name, "max_context": CHAT.ctx,
                "images": bool(VISION and VISION.alive()), "gen": self.generation,
            },
            "live": live,
            "requests": requests[:12],
            "requests_kept": len(requests),
            "totals": totals,
            "hardware": {},
            "hardware_static": {},
            "history": {},
            "time": now,
        }

    def stop(self):
        try:
            self.p.stdin.write("STOP\n")
            self.p.stdin.flush()
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


class Chat:
    def __init__(self, model_path, ctx):
        self.tok = Tokenizer.from_gguf(model_path)
        md = GGUFFile(pathlib.Path(model_path)).metadata
        tpl = md.get("tokenizer.chat_template")
        if not tpl:
            raise SystemExit("the GGUF carries no tokenizer.chat_template")
        self.tpl = jinja2.Environment().from_string(tpl)
        self.eos = md.get("tokenizer.ggml.eos_token_id")
        self.name = md.get("general.name") or pathlib.Path(model_path).stem
        self.ctx = ctx
        self.stop_ids = set()
        for m in STOP_MARKERS:
            ids = self.tok.encode(m, parse_special=True)
            if len(ids) == 1:
                self.stop_ids.add(ids[0])
        if isinstance(self.eos, int):
            self.stop_ids.add(self.eos)

    def prompt_ids(self, messages, enable_thinking):
        text = self.tpl.render(messages=messages, add_generation_prompt=True,
                               preserve_thinking=enable_thinking is False,
                               **({} if enable_thinking is None else {"enable_thinking": enable_thinking}))
        return text, self.tok.encode(text, parse_special=True)

    def decode(self, ids):
        out = []
        for t in ids:
            if t in self.stop_ids:
                break
            out.append(t)
        return self.tok.decode(out)


CFG = argparse.Namespace()
ENGINE = None
CHAT = None
VISION = None


def _image_bytes(part):
    if part.get("type") == "image":
        source = part.get("source")
        if not isinstance(source, dict) or source.get("type") != "base64":
            raise ValueError("images must use a base64 source")
        data = source.get("data")
    else:
        source = part.get("image_url")
        if isinstance(source, dict):
            source = source.get("url")
        if not isinstance(source, str) or not source.startswith("data:") or ";base64," not in source:
            raise ValueError("images must use a base64 data URL")
        data = source.split(";base64,", 1)[1]
    if not isinstance(data, str) or len(data) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("image data is missing or exceeds 32 MiB")
    try:
        decoded = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("image data is not valid base64") from None
    if not decoded or len(decoded) > MAX_IMAGE_BYTES:
        raise ValueError("image data is empty or exceeds 32 MiB")
    return decoded


def _prompt_with_pictures(messages, thinking):
    normalized, images, text_parts = [], [], []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("content blocks must be objects")
                kind = part.get("type")
                if kind == "text":
                    text = part.get("text", "")
                    if not isinstance(text, str):
                        raise ValueError("content text must be a string")
                    text_parts.append(text)
                    parts.append({"type": "text", "text": text})
                elif kind in ("image", "image_url", "input_image"):
                    images.append(_image_bytes(part))
                    parts.append({"type": "image"})
            content = parts if any(p["type"] == "image" for p in parts) else "".join(p["text"] for p in parts)
        else:
            raise ValueError("message content must be a string or an array")
        normalized.append({**message, "content": content})
    if images and any(marker in text for text in text_parts for marker in VISION_MARKERS):
        raise ValueError("image requests cannot contain literal vision markers")
    _, ids = CHAT.prompt_ids(normalized, thinking)
    if not images:
        return ids, None
    if VISION is None or not VISION.alive():
        raise ValueError("the image reader is not available")
    with VISION.batch():
        encoded = VISION.encode_all(images)
        blobs = [path.read_bytes() for path, _ in encoded]
        keys = [path.stem[:16] for path, _ in encoded]
    pad = CHAT.tok.encode("<|image_pad|>", parse_special=True)[0]
    start = CHAT.tok.encode("<|vision_start|>", parse_special=True)[0]
    expanded, index = [], 0
    for pos, token in enumerate(ids):
        if token == pad and pos and ids[pos - 1] == start:
            if index >= len(encoded):
                raise ValueError("the prompt and images do not match")
            expanded.extend([pad] * encoded[index][1])
            index += 1
        else:
            expanded.append(token)
    if index != len(encoded):
        raise ValueError("the prompt and images do not match")
    return expanded, (blobs, keys)


def sampling_keys(body):
    keys = {}
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                     ("min_p", "min_p"), ("seed", "seed"), ("repeat_penalty", "penalty_repeat"),
                     ("frequency_penalty", "penalty_freq"), ("presence_penalty", "penalty_present")):
        v = body.get(src)
        if v is not None:
            keys[dst] = v
    return keys


def _thinking_flag(body):
    """This 1070 front end answers directly by default; thinking mode is opt-in."""
    flag = body.get("enable_thinking")
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        flag = kwargs.get("enable_thinking", flag)
    return False if flag is None else bool(flag)


def _room(n_prompt):
    room = CFG.ctx - n_prompt - 8
    if room <= 0:
        raise ValueError("the prompt is %d tokens and the context is %d: nothing left to generate"
                         % (n_prompt, CFG.ctx))
    return room


def handle_chat(body, stream):
    msgs = body.get("messages") or []
    if not msgs:
        raise ValueError("messages is required")
    for m in msgs:
        if "content" not in m:
            raise ValueError("every message needs a content")
    if isinstance(body.get("max_tokens"), int):
        max_new = max(1, body["max_tokens"])
    elif isinstance(body.get("max_completion_tokens"), int):
        max_new = max(1, body["max_completion_tokens"])
    else:
        max_new = 512
    ids, pictures = _prompt_with_pictures(msgs, _thinking_flag(body))
    max_new = min(max_new, _room(len(ids)))
    keys = sampling_keys(body)

    if not stream:
        out, finish, _ = ENGINE.generate(ids, max_new, keys, None, pictures)
        return {"id": "chatcmpl-%d" % int(time.time() * 1000), "object": "chat.completion",
                "created": int(time.time()), "model": CHAT.name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": CHAT.decode(out)},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                          "total_tokens": len(ids) + len(out)}}
    return _stream_chat(ids, max_new, keys, pictures)


def _stream_chat(ids, max_new, keys, pictures=None):
    cid, created = "chatcmpl-%d" % int(time.time() * 1000), int(time.time())

    def event(content, finish=None):
        delta = {"content": content} if finish is None else {"content": "", "finish_reason": finish}
        return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                      "model": CHAT.name, "choices": [{"index": 0, "delta": delta}]},
                                     ensure_ascii=False) + "\n\n"

    pending, box = [], []

    def on_token(t):
        if t in CHAT.stop_ids:
            return
        piece = CHAT.tok.decode([t])
        if piece:
            pending.append(piece)

    def worker():
        try:
            box.append(ENGINE.generate(ids, max_new, keys, on_token, pictures) + (None,))
        except Exception as e:                                  # noqa: BLE001
            box.append((None, None, None, e))

    yield event("")
    threading.Thread(target=worker, daemon=True).start()
    while not box:
        if pending:
            yield event("".join(pending))
            pending.clear()
        time.sleep(0.04)
    out, finish, _, err = box[0]
    if err:
        yield "data: " + json.dumps({"error": {"message": str(err)}}) + "\n\n"
        yield "data: [DONE]\n\n"
        return
    if pending:
        yield event("".join(pending))
    yield event(None, finish)
    yield "data: [DONE]\n\n"


def _messages_prompt(body):
    """Anthropic Messages API shape: `system` is a top-level string, max_tokens is required there."""
    msgs = []
    sysp = body.get("system")
    if isinstance(sysp, str) and sysp:
        msgs.append({"role": "system", "content": sysp})
    elif isinstance(sysp, list):
        if any(isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image") for b in sysp):
            raise ValueError("images in the system prompt are not supported")
        msgs.append({"role": "system", "content": "".join(b.get("text", "") for b in sysp if isinstance(b, dict))})
    for m in body.get("messages") or []:
        msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    if not msgs:
        raise ValueError("messages is required")
    max_new = int(body.get("max_tokens") or 512)
    ids, pictures = _prompt_with_pictures(msgs, _thinking_flag(body))
    max_new = min(max_new, _room(len(ids)))
    keys = sampling_keys(body)
    return ids, max_new, keys, pictures


def handle_messages(body, stream):
    ids, max_new, keys, pictures = _messages_prompt(body)
    if not stream:
        out, finish, _ = ENGINE.generate(ids, max_new, keys, None, pictures)
        stop = {"stop": "end_turn", "length": "max_tokens"}.get(finish, "end_turn")
        mid = "strata-%d" % int(time.time() * 1000)
        return {"id": mid, "type": "message", "role": "assistant", "model": CHAT.name,
                "content": [{"type": "text", "text": CHAT.decode(out)}], "stop_reason": stop,
                "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": len(out)}}
    return _stream_messages(ids, max_new, keys, pictures)


def _stream_messages(ids, max_new, keys, pictures=None):
    # a generator function: its value is yielded, never returned
    mid, model = "strata-%d" % int(time.time() * 1000), CHAT.name

    def event(ev_name, data):
        return "event: %s\ndata: %s\n\n" % (ev_name, json.dumps(data, ensure_ascii=False))

    pending, box = [], []

    def on_token(t):
        if t in CHAT.stop_ids:
            return
        piece = CHAT.tok.decode([t])
        if piece:
            pending.append(piece)

    def worker():
        try:
            box.append(ENGINE.generate(ids, max_new, keys, on_token, pictures) + (None,))
        except Exception as e:                                  # noqa: BLE001
            box.append((None, None, None, e))

    yield event("message_start", {"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant",
                                                                    "model": model, "content": [], "usage": {"input_tokens": len(ids)}}})
    yield event("content_block_start", {"type": "content_block_start", "index": 0,
                                        "content_block": {"type": "text", "text": ""}})
    threading.Thread(target=worker, daemon=True).start()
    while not box:
        if pending:
            yield event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                 "delta": {"type": "text_delta", "text": "".join(pending)}})
            pending.clear()
        time.sleep(0.04)
    out, finish, _, err = box[0]
    if err:
        yield event("error", {"type": "error", "error": {"type": "api_error", "message": str(err)}})
        return
    if pending:
        yield event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "text_delta", "text": "".join(pending)}})
    yield event("content_block_stop", {"type": "content_block_stop", "index": 0})
    stop = {"stop": "end_turn", "length": "max_tokens"}.get(finish, "end_turn")
    yield event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                  "usage": {"output_tokens": len(out)}})
    yield event("message_stop", {"type": "message_stop"})


def handle_completion(body):
    prompt = body.get("prompt") or ""
    if isinstance(prompt, list):
        prompt = "".join(prompt)
    ids = CHAT.tok.encode(prompt, parse_special=True)
    max_new = min(int(body.get("max_tokens") or 256), _room(len(ids)))
    out, finish, _ = ENGINE.generate(ids, max_new, sampling_keys(body), None)
    return {"id": "cmpl-%d" % int(time.time() * 1000), "object": "text_completion", "created": int(time.time()),
            "model": CHAT.name, "choices": [{"index": 0, "text": CHAT.decode(out), "finish_reason": finish}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("[http] %s\n" % (fmt % a))

    def _json(self, code, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _sse(self, chunks):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for piece in chunks:
                data = piece.encode("utf-8")
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass                                    # the client hung up; the engine keeps its slot

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/")
        if p in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": CHAT.name, "object": "model",
                                                          "owned_by": "strata-q36",
                                                          "context_length": CHAT.ctx,
                                                          "strata": ENGINE.info}]})
        elif p == "/v1/status":
            self._json(200, ENGINE.status_snapshot())
        elif p == "/metrics":
            self._json(200, ENGINE.metrics_snapshot())
        elif p.startswith("/health"):
            self._json(200, {"status": "ok", "engine": ENGINE.info,
                             "alive": ENGINE.alive(), "pid": ENGINE.p.pid,
                             "respawns": ENGINE.died, "context_length": CHAT.ctx})
        else:
            self._json(404, {"error": {"message": "unknown route %s" % self.path}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            return self._json(400, {"error": {"message": "the body is not JSON"}})
        route = self.path.split("?")[0].rstrip("/")
        try:
            if route in ("/v1/chat/completions", "/chat/completions"):
                res = handle_chat(body, bool(body.get("stream")))
            elif route in ("/v1/completions", "/completions"):
                res = handle_completion(body)
            elif route in ("/v1/messages", "/messages"):          # apiType "messages" (Anthropic shape)
                res = handle_messages(body, bool(body.get("stream")))
            else:
                return self._json(404, {"error": {"message": "unknown route %s" % self.path}})
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:                                    # noqa: BLE001
            sys.stderr.write("[http] engine error: %r\n" % (e,))
            return self._json(500, {"error": {"message": "engine error: %s" % e}})
        if isinstance(res, str) or hasattr(res, "__next__"):
            self._sse(res)
        else:
            self._json(200, res)


def main():
    global CFG, ENGINE, CHAT, VISION
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(SRC / "engine/build-1070/strata-q36"))
    ap.add_argument("--model", default="/home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ctx", type=int, default=94208)
    ap.add_argument("--chunk", default="1024")
    ap.add_argument("--cpu-threads", type=int, default=3)
    ap.add_argument("--engine-arg", action="append", default=[],
                    help="an extra strata-q36 argument (repeat); e.g. --engine-arg=--expert-vram --engine-arg=3.2")
    ap.add_argument("--vision-exe", help="CPU picture reader executable")
    ap.add_argument("--mmproj", help="Qwen3.6 picture encoder GGUF")
    ap.add_argument("--log", default="/tmp/q36-engine.log")
    CFG = ap.parse_args()
    if bool(CFG.vision_exe) != bool(CFG.mmproj):
        ap.error("--vision-exe and --mmproj must be provided together")
    engine_args = list(CFG.engine_arg)
    if CFG.vision_exe and "--vision" not in engine_args:
        engine_args.append("--vision")
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        ENGINE = Engine(CFG.exe, CFG.model, CFG.ctx, CFG.chunk, CFG.cpu_threads, engine_args, CFG.log)
        CHAT = Chat(CFG.model, CFG.ctx)
        if CFG.vision_exe:
            VISION = Vision({"exe": CFG.vision_exe, "mmproj": CFG.mmproj, "model": CFG.model,
                             "threads": 4, "max_tokens": 300})
        srv = ThreadingHTTPServer((CFG.host, CFG.port), Handler)
        print("[http] %s -> http://%s:%d/v1 (ctx %d, stop ids %s)"
              % (CHAT.name, CFG.host, CFG.port, CFG.ctx, sorted(CHAT.stop_ids)), flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
    finally:
        if VISION:
            VISION.shutdown()
        if ENGINE:
            ENGINE.stop()


if __name__ == "__main__":
    main()
