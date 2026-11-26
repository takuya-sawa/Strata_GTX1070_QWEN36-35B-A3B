#!/usr/bin/env python3
"""(1070)Qwen3.6-35B-A3B IQ2_XXS の性能チェック
http://localhost:8081 の OpenAI 互換 API を叩いて
TTFT / デコード速度 / 前処理速度 / メモリ使用量を測定する。
"""
import argparse
import json
import re
import subprocess
import time

import requests

ENGINE_LOG = "/tmp/q36-engine.log"


def engine_log_offset():
    try:
        with open(ENGINE_LOG, "rb") as f:
            f.seek(0, 2)
            return f.tell()
    except OSError as exc:
        print(f"  engine log を読めません: {exc}")
        return None


def engine_stats_after(offset):
    if offset is None:
        return None
    deadline = time.monotonic() + 2
    while True:
        try:
            with open(ENGINE_LOG, "rb") as f:
                f.seek(offset)
                lines = f.read().decode("utf-8", "replace").splitlines()
        except OSError as exc:
            print(f"  engine log を読めません: {exc}")
            return None
        matches = [line.strip() for line in lines
                   if "session " in line and "prompt" in line and "generated" in line and "tok/s" in line]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print("  engine log: 複数のリクエストが混在しているため計測値を特定できません")
            return None
        if time.monotonic() >= deadline:
            print("  engine log: このリクエストの計測値が見つかりません")
            return None
        time.sleep(0.05)


def nvidia_stats():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        util, mem, pw, temp = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return {"gpu_util": util, "mem_mib": mem, "power_w": pw, "temp_c": temp}
    except Exception:
        return None


def bench(base, messages, max_tokens, label, temperature=0.0):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    log_offset = engine_log_offset()
    t0 = time.monotonic()
    ttft = None
    n_content = 0
    n_chunks = 0
    text = []
    finish = None
    try:
        r = requests.post(f"{base}/v1/chat/completions", json=payload, stream=True, timeout=600)
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace")
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data.strip() == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choice = (obj.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content:
                if ttft is None:
                    ttft = time.monotonic() - t0
                n_content += 1
                text.append(content)
            if choice.get("finish_reason") or delta.get("finish_reason"):
                finish = choice.get("finish_reason") or delta.get("finish_reason")
            n_chunks += 1
    except Exception as exc:
        print(f"[{label}] エラー: {exc}")
        return None
    total = time.monotonic() - t0
    decode = total - (ttft or 0.0)
    stats = engine_stats_after(log_offset)
    m = None
    if stats:
        m = re.search(
            r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
            r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", stats)
    gpu = nvidia_stats()
    print(f"\n=== {label} ===")
    print(f"  HTTP TTFT        : {ttft:.2f} s" if ttft else "  HTTP TTFT        : n/a")
    print(f"  総経過時間        : {total:.2f} s")
    print(f"  ストリーム content chunks: {n_content}  (chunks {n_chunks}, finish={finish})")
    if n_content > 1 and decode > 0:
        print(f"  HTTP content chunks: {(n_content - 1) / decode:.2f} chunks/s (トークン速度ではない)")
    if m:
        print(f"  engine prompt     : {m.group(1)} tokens (reused {m.group(2)} + read {m.group(3)}) "
              f"in {int(m.group(4)) / 1000:.2f} s = {m.group(5)} tok/s")
        print(f"  engine generate   : {m.group(6)} tokens in {int(m.group(7)) / 1000:.2f} s = {m.group(8)} tok/s")
    else:
        print(f"  engine stats      : {stats}")
    if gpu:
        print(f"  GPU: {gpu['gpu_util']}% util, {gpu['mem_mib']} MiB, {gpu['power_w']} W, {gpu['temp_c']} C")
    return {"label": label, "ttft": ttft, "total": total, "chunks": n_content,
            "engine": stats, "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8081")
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    base = args.host.rstrip("/")

    h = requests.get(f"{base}/health", timeout=15)
    print("health:", h.json())

    results = []
    filler = "The quick brown fox jumps over the lazy dog. " * 200  # ~1600 tokens

    # 1. 短文 -> 長文生成（デコード速度）
    for i in range(args.rounds):
        results.append(bench(base, [{"role": "user", "content": "List 100 planets in order. Numbered list only."}],
                            300, f"decode warm #{i + 1} (prompt 最小, 300 tok 生成)"))

    # 2. 長文プロンプト（前処理速度）
    prompt = filler + "\nAnswer with exactly: DONE"
    previous = None
    for i in range(args.rounds):
        previous = bench(base, [{"role": "user", "content": prompt}],
                         8, f"prefill #{i + 1} (長文プロンプト)")
        results.append(previous)

    # 3. 前の回答を含む会話の続きで再利用を確認
    if previous and previous["text"]:
        results.append(bench(base, [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": previous["text"]},
            {"role": "user", "content": "Answer with exactly: OK"},
        ], 8, "conversation continuation (reused を確認)"))
    else:
        print("会話継続テストをスキップ: 直前の回答がありません")

    # 4. 混在（長文 + 長文生成）= 実使用に近いケース
    results.append(bench(base, [{"role": "user", "content": filler + "\nWrite a 200-word summary of the above."}],
                         280, "mixed (長文プロンプト + 280 tok 生成)"))

    print("\n\n===== サマリー =====")
    for r in results:
        if not r:
            continue
        m = re.search(r"\(([\d.]+) tok/s\), \d+ generated in \d+ ms \(([\d.]+) tok/s\)", r.get("engine") or "")
        pre = m.group(1) if m else "-"
        dec = m.group(2) if m else "-"
        ttft = f"{r['ttft']:.2f}s" if r["ttft"] is not None else "n/a"
        print(f"{r['label']:<45} TTFT {ttft}  engine prefill {pre} tok/s  decode {dec} tok/s")


if __name__ == "__main__":
    main()
