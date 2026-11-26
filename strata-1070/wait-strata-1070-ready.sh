#!/usr/bin/env bash
set -u

# 起動中のサーバーが応答するまで待って、状態を表に出す。
# start-strata-1070-server.sh と Desktop のショートカットから呼ばれる。

PORT="${1:-8081}"
TIMEOUT="${2:-240}"
PIDFILE="/home/owner/llama.cpp/strata-1070/strata-1070.pid"

echo -n "[INFO] ロード待ち (0 s)"
for ((i = 1; i <= TIMEOUT; i++)); do
    body="$(curl -s -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null)"
    if [[ -n "$body" ]]; then
        if grep -q '"alive": *true' <<<"$body"; then
            echo
            echo "[INFO] READY: $body"
            exit 0
        fi
    fi
    if [[ -f "$PIDFILE" ]] && ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo
        echo "[ERROR] プロセスが終了しました。ログ: /tmp/q36-http.log"
        tail -n 20 /tmp/q36-http.log 2>/dev/null
        exit 1
    fi
    if (( i % 10 == 0 )); then
        last="$(tail -n 1 /tmp/q36-http.log 2>/dev/null)"
        echo
        echo "[INFO] ${i} s 経過  ${last:0:100}"
    else
        echo -n "."
    fi
    sleep 1
done
echo

echo "[ERROR] ${TIMEOUT} 秒以内に応答しませんでした。ログ: /tmp/q36-http.log"
exit 1
