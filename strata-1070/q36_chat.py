#!/usr/bin/env python3
"""q36_chat.py - drive the GTX 1070 strata-q36 --serve over the engine protocol with real text.

The GGUF carries the whole tokenizer (gpt2 byte-level BPE, pre=qwen35) and the chat template, so this
script encodes a chat prompt with terminal/tools/strata_tokenizer.py + jinja2, feeds the ids to the engine and
detokenizes the reply.  No llama.cpp needed.

  python3 q36_chat.py --model /path/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf \
      --exe /home/owner/llama.cpp/strata-src/engine/build-1070/strata-q36 \
      --ctx 4096 --chunk 1024 --max-new 256 "あなたの質問"
"""
import argparse, pathlib, subprocess, sys, time

SRC = pathlib.Path("/home/owner/llama.cpp/strata-src")
sys.path.insert(0, str(SRC / "terminal/tools"))

from strata_tokenizer import Tokenizer          # byte-level BPE reader of the GGUF's tokenizer
from gguf_reader import GGUFFile                 # metadata (chat_template)
import jinja2


def render_prompt(model: str, messages, add_generation_prompt=True, enable_thinking=None):
    tpl = GGUFFile(pathlib.Path(model)).metadata.get("tokenizer.chat_template")
    if not tpl:
        raise SystemExit("no tokenizer.chat_template in the GGUF")
    env = jinja2.Environment()
    ctx = {"messages": messages, "add_generation_prompt": add_generation_prompt}
    if enable_thinking is not None:
        ctx["enable_thinking"] = enable_thinking
    return env.from_string(tpl).render(**ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(SRC / "engine/build-1070/strata-q36"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--chunk", default="1024")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--system", default="You are a helpful assistant. 回答は簡潔にしてください。")
    ap.add_argument("--gen-keys", default="", help="extra GEN key=value pairs, e.g. 'temperature=0.7 top_k=40 seed=42'")
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--no-thinking", action="store_true", help="template's enable_thinking=false")
    ap.add_argument("prompt", nargs="+")
    args = ap.parse_args()

    prompt = " ".join(args.prompt)
    tk = Tokenizer.from_gguf(args.model)
    msgs = ([] if args.no_system else [{"role": "system", "content": args.system}]) + \
           [{"role": "user", "content": prompt}]
    text = render_prompt(args.model, msgs,
                         enable_thinking=(False if args.no_thinking else None))
    ids = tk.encode(text, parse_special=True)
    print("prompt chars %d -> %d tokens" % (len(text), len(ids)), flush=True)

    exe_args = [args.exe, "--serve", "--model", args.model,
                "--max-context", str(args.ctx), "--chunk", args.chunk,
                "--cpu-threads", str(args.cpu_threads)]
    p = subprocess.Popen(exe_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=sys.stderr, text=True, bufsize=1)

    ready = None
    while True:
        l = p.stdout.readline()
        if not l:
            raise SystemExit("engine died before READY")
        l = l.rstrip("\n")
        if l.startswith("INFO ") or l.startswith("strata-q36:"):
            print("[engine] " + l, flush=True)
        if l.startswith("READY"):
            ready = l
            break

    t0 = time.time()
    p.stdin.write("GEN %d%s %s\n" % (args.max_new, (" " + args.gen_keys) if args.gen_keys else "",
                                      ",".join(map(str, ids))))
    p.stdin.flush()

    toks, ttft = [], None
    while True:
        l = p.stdout.readline()
        if not l:
            break
        l = l.rstrip("\n")
        if l.startswith("T "):
            if ttft is None:
                ttft = time.time() - t0
            toks.append(int(l.split()[1]))
        elif l.startswith("DONE"):
            print("[engine] %s" % l, flush=True)
            break
        elif l.startswith("ERR"):
            raise SystemExit("engine: " + l)

    try:
        p.stdin.write("STOP\n")
        p.stdin.flush()
        p.stdin.close()
    except Exception:
        pass
    p.wait(timeout=60)

    out = tk.decode(toks)
    wall = time.time() - t0
    print("\n===== reply (%d tokens, %.1f s, %.1f tok/s decode, TTFT %.2f s) ====="
          % (len(toks), wall, (len(toks) - 1) / max(1e-9, wall - (ttft or 0)), ttft or 0))
    print(out)
    eos = tk.special_ids.get("eos")
    print("\n[eos %s emitted: %s]" % (eos, eos in toks))


if __name__ == "__main__":
    main()
