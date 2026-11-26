#!/usr/bin/env python3
"""KV キャッシュ再利用の実証: 同一会話を送り返した場合に reused が増えるか。"""
import re
import time

import requests

BASE = "http://localhost:8081"
ENGINE_LOG = "/tmp/q36-engine.log"


def engine_lines_after(n):
    with open(ENGINE_LOG, "r", errors="replace") as f:
        return f.read().splitlines()[-n:]


def chat(messages, max_tokens=40):
    before = sum(1 for _ in open(ENGINE_LOG, "r", errors="replace"))
    r = requests.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": messages, "max_tokens": max_tokens, "temperature": 0.0},
        timeout=600,
    )
    r.raise_for_status()
    j = r.json()
    reply = j["choices"][0]["message"]["content"]
    time.sleep(0.3)
    with open(ENGINE_LOG, "r", errors="replace") as f:
        after = f.read().splitlines()
    new = [ln for ln in after[before - 1:] if "session" in ln and "prompt" in ln]
    return reply, new


u1 = "Remember this code: def add(a, b): return a + b. Just reply OK."
print("--- turn 1 (初回: 全て read) ---")
r1, s1 = chat([{"role": "user", "content": u1}])
print("reply:", r1.strip()[:80])
for ln in s1:
    print(ln)

conv = [{"role": "user", "content": u1}, {"role": "assistant", "content": r1}]
print("\n--- turn 2 (同一会話 + 新しい質問: assistant を送り返す) ---")
r2, s2 = chat(conv + [{"role": "user", "content": "What does add do? One short sentence."}])
print("reply:", r2.strip()[:120])
for ln in s2:
    print(ln)

conv2 = conv + [{"role": "user", "content": "What does add do? One short sentence."},
                {"role": "assistant", "content": r2}]
print("\n--- turn 3 (2 -turn の会話をそのまま送り返す) ---")
r3, s3 = chat(conv2 + [{"role": "user", "content": "Now write 'def sub(a, b): return a - b'. Nothing else."}])
print("reply:", r3.strip()[:120])
for ln in s3:
    print(ln)

print("\n--- 比較: 過去をassistant抜きで貼り直すと? (prefix がずれる) ---")
r4, s4 = chat([{"role": "user", "content": u1 + "\n(assistant previously said something else)\n" + r2},
               {"role": "user", "content": "Answer with: END"}], 8)
for ln in s4:
    print(ln)

print("\n--- 比較: 同一プロンプトをもう一度 (同一長さは proper prefix ではない) ---")
r5, s5 = chat([{"role": "user", "content": u1}], 8)
for ln in s5:
    print(ln)
