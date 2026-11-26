#!/usr/bin/env bash
set -u

DIR="/home/owner/llama.cpp/strata-1070"
HOST_DIR="/home/owner/llama.cpp/strata-src/app/host"
PORT=8792
API_PORT=8081
PIDFILE="$DIR/strata-1070-webui.pid"
LOG="/tmp/strata-1070-webui.log"
URL="http://127.0.0.1:${PORT}/"
NODE_ROOT="$HOME/.local/share/strata/node-v24.12.0-linux-x64"

api_ready() {
    local status models
    status="$(curl -fsS --max-time 2 "http://127.0.0.1:${API_PORT}/v1/status")" || return 1
    python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s.get("service") == "strata" and s.get("loaded") is True and s.get("context", {}).get("native") == 94208 else 1)' <<< "$status" || return 1
    models="$(curl -fsS --max-time 2 "http://127.0.0.1:${API_PORT}/v1/models")" || return 1
    python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if any(m.get("owned_by") == "strata-q36" for m in d.get("data", [])) else 1)' <<< "$models"
}

if [[ -x "$NODE_ROOT/bin/node" ]]; then
    PATH="$NODE_ROOT/bin:$PATH"
    export PATH
fi

if ! command -v node >/dev/null 2>&1; then
    echo "[ERROR] Node.js 24.12+ が必要です。先に setup-strata-1070-webui.sh を実行してください。"
    exit 1
fi

NODE_VERSION="$(node -p 'process.versions.node')"
IFS=. read -r NODE_MAJOR NODE_MINOR _ <<< "$NODE_VERSION"
if (( NODE_MAJOR < 24 || (NODE_MAJOR == 24 && NODE_MINOR < 12) )); then
    echo "[ERROR] Node.js 24.12+ が必要です (現在: $NODE_VERSION)。"
    echo "先に $DIR/setup-strata-1070-webui.sh を実行してください。"
    exit 1
fi

if [[ ! -f "$HOST_DIR/dist/index.html" || ! -d "$HOST_DIR/node_modules" ]]; then
    echo "[ERROR] WebUI のビルドがありません。先に $DIR/setup-strata-1070-webui.sh を実行してください。"
    exit 1
fi

if ! python3 "$DIR/configure-strata-1070-webui.py"; then
    exit 1
fi

API_READY=0
if api_ready; then
    API_READY=1
else
    echo "Qwen3.6 サーバーを起動します。モデルのロードに時間がかかります。"
    if "$DIR/start-strata-1070-server.sh" --start-only; then
        for _ in {1..240}; do
            if api_ready; then
                API_READY=1
                break
            fi
            sleep 1
        done
    else
        echo "[WARN] Qwen3.6 サーバーを起動できませんでした。/tmp/q36-http.log を確認してください。"
    fi
fi

if [[ "$API_READY" -ne 1 ]]; then
    echo "[WARN] WebUI は実エンジン専用モードで開きます。Qwen3.6 API が利用できないため、チャットは使えません。"
    echo "[WARN] Qwen3.6 のログ: /tmp/q36-http.log と /tmp/q36-engine.log"
fi

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    WEB_PID="$(cat "$PIDFILE")"
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/api/health" >/dev/null; then
        echo "[INFO] 本家 WebUI は起動済みです: $URL"
        if command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$URL" >/dev/null 2>&1 &
        fi
        tail -n 40 --pid="$WEB_PID" -F "$LOG"
        exit 0
    fi
    echo "[ERROR] WebUI の PID ($WEB_PID) は動作中ですが応答しません。ログ: $LOG"
    exit 1
fi
if [[ -f "$PIDFILE" ]]; then
    rm -f "$PIDFILE"
fi

(
    cd "$HOST_DIR" || exit 1
    export STRATA_HOME="${STRATA_HOME:-$HOME/.strata}"
    export STRATA_REAL_ENGINE=1
    export STRATA_NO_ACQUIRE=1
    export STRATA_SERVER_URL="http://127.0.0.1:${API_PORT}/v1"
    export STRATA_TASK_REMOTE_MODEL="strata-1070:qwen36"
    export STRATA_BIND="127.0.0.1"
    export STRATA_PORT="$PORT"
    exec node server/index.mjs --dist dist
) >"$LOG" 2>&1 &

WEB_PID=$!
echo "$WEB_PID" > "$PIDFILE"
echo "本家 Strata WebUI を起動します: $URL"
echo "API: http://127.0.0.1:${API_PORT}/v1  |  ログ: $LOG"

READY=0
for _ in {1..90}; do
    if ! kill -0 "$WEB_PID" 2>/dev/null; then
        break
    fi
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/api/health" >/dev/null; then
        READY=1
        break
    fi
    sleep 1
done

if [[ "$READY" -ne 1 ]]; then
    echo "[ERROR] WebUI が起動しませんでした。ログ: $LOG"
    tail -n 40 "$LOG"
    exit 1
fi

if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
fi

if [[ "$API_READY" -eq 1 ]]; then
    echo "準備完了。停止用ショートカットで WebUI と Qwen3.6 サーバーを停止できます。"
else
    echo "WebUI は起動しましたが、Qwen3.6 エンジンは利用できません。停止用ショートカットで停止できます。"
fi
tail -n 40 --pid="$WEB_PID" -F "$LOG"
