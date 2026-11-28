#!/usr/bin/env bash
set -u

DIR="/home/owner/llama.cpp/strata-1070"
EXE="/home/owner/llama.cpp/strata-src/engine/build-1070/strata-q36"
MODEL="/home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"
VISION_EXE="/home/owner/llama.cpp/strata-src/terminal/build-vision-1070/bin/strata-vision"
MMPROJ="/home/owner/llama.cpp/models/Qwen3.6-mmproj-F16.gguf"
PORT=8081
PIDFILE="$DIR/strata-1070.pid"
HTTP_LOG="/tmp/q36-http.log"
ENGINE_LOG="/tmp/q36-engine.log"
START_ONLY=0
if [[ "${1:-}" == "--start-only" ]]; then
    START_ONLY=1
fi
KV_CACHE="${STRATA_1070_KV_CACHE:-q4}"
KV_ARG="fp4"
if [[ "$KV_CACHE" == "f32" ]]; then
    KV_ARG="fp32"
fi

follow_logs() {
    local pid="$1"
    echo "ログ表示中です (Ctrl+C で表示を終了。サーバー停止は停止用ショートカットを使ってください)。"
    tail -n 20 --pid="$pid" -F "$HTTP_LOG" "$ENGINE_LOG"
}

if [[ "$KV_CACHE" != "q4" && "$KV_CACHE" != "f32" ]]; then
    echo "[ERROR] STRATA_1070_KV_CACHE は q4 または f32 を指定してください。"
    exit 1
fi

if [[ ! -x "$EXE" ]]; then
    echo "[ERROR] strata-q36 が見つかりません: $EXE"
    exit 1
fi

if [[ ! -f "$MODEL" ]]; then
    echo "[ERROR] モデルが見つかりません: $MODEL"
    exit 1
fi

if [[ ! -x "$VISION_EXE" || ! -f "$MMPROJ" ]]; then
    echo "[ERROR] 画像リーダーまたは画像エンコーダーが見つかりません: $VISION_EXE, $MMPROJ"
    exit 1
fi

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    SERVER_PID="$(cat "$PIDFILE")"
    echo "[INFO] すでに起動しています (PID $SERVER_PID)。"
    echo "接続先: http://127.0.0.1:${PORT}"
    if [[ "$START_ONLY" -eq 1 ]]; then
        exit 0
    fi
    follow_logs "$SERVER_PID"
    exit 0
fi

echo "Strata Qwen3.6-35B-A3B (IQ2_XXS) を GTX 1070 向けに起動します"
echo "エンジン: strata-q36 (sm_61 ネイティブ CUDA 12.4 / experts 一部 VRAM + pinned host arena)"
echo "KV キャッシュ: $KV_CACHE (最新版エンジンの --kv $KV_ARG)"
echo "接続先: http://0.0.0.0:${PORT}  (OpenAI 形式 / Anthropic 形式 両対応)"
echo "モデルロードに 60 秒ほどかかります。ログ: /tmp/q36-http.log"
echo

nohup python3 "$DIR/q36_openai_server.py" \
    --exe "$EXE" \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --ctx 94208 \
    --chunk 1024 \
    --cpu-threads 3 \
    --vision-exe "$VISION_EXE" \
    --mmproj "$MMPROJ" \
    --engine-arg="--kv=$KV_ARG" \
    > "$HTTP_LOG" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$PIDFILE"
echo "起動しました (PID $SERVER_PID)。停止は stop-strata-1070-server.sh"
echo

# サーバー自身は background で走らせる（このターミナルを閉じても残り続ける）
# ここではモデルロードが終わって /health が ok になるまで待つ
/home/owner/llama.cpp/strata-1070/wait-strata-1070-ready.sh "$PORT" 240
RC=$?

if [[ "$RC" -ne 0 && -f "$PIDFILE" ]] && [[ "$(cat "$PIDFILE")" == "$SERVER_PID" ]]; then
    SERVER_CMD="$(ps -p "$SERVER_PID" -o args= 2>/dev/null || true)"
    if [[ "$SERVER_CMD" != *"q36_openai_server.py"* ]]; then
        rm -f "$PIDFILE"
    fi
fi

echo
if [[ $RC -eq 0 ]]; then
    echo "VS Code のモデルピッカーから (1070)Qwen3.6-35B-A3B IQ2_XXS を選んで使えます。"
else
    echo "[ERROR] 起動に失敗した可能性があります。ログを確認してください。"
fi

    if [[ "$START_ONLY" -eq 1 ]]; then
        exit "$RC"
    fi

echo
follow_logs "$SERVER_PID"
exit "$RC"
