#!/usr/bin/env bash
set -u

DIR="/home/owner/llama.cpp/strata-1070"
PIDFILE="$DIR/strata-1070.pid"
WEBUI_PIDFILE="$DIR/strata-1070-webui.pid"

stop_pid() {
    local pid="$1"
    if [[ -z "$pid" ]]; then return; fi
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null
        echo "[INFO] PID $pid を停止しました。"
    fi
}

if [[ -f "$PIDFILE" ]]; then
    stop_pid "$(cat "$PIDFILE")"
    rm -f "$PIDFILE"
fi

if [[ -f "$WEBUI_PIDFILE" ]]; then
    stop_pid "$(cat "$WEBUI_PIDFILE")"
    rm -f "$WEBUI_PIDFILE"
fi

# サーバ本体とエンジン(strata-q36)が残っていれば stop プロトコルの代わりに TERM する
for pid in $(pgrep -f "q36_openai_server.py" 2>/dev/null); do stop_pid "$pid"; done
for pid in $(pgrep -f "engine/build-1070/strata-q36 --serve" 2>/dev/null); do stop_pid "$pid"; done

echo "[INFO] 停止処理が完了しました。"
echo

echo "何かキーを押すとウィンドウを閉じます..."
read -r -n 1 -s || true
echo
exit 0
