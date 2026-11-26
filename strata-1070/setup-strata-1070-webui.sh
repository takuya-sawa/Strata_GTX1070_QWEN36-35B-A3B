#!/usr/bin/env bash
set -euo pipefail

HOST_DIR="/home/owner/llama.cpp/strata-src/app/host"
NODE_VERSION="v24.12.0"
ARCHIVE="node-${NODE_VERSION}-linux-x64.tar.xz"
NODE_PARENT="$HOME/.local/share/strata"
NODE_ROOT="$NODE_PARENT/node-${NODE_VERSION}-linux-x64"
CACHE="$HOME/.cache/strata-1070/node-${NODE_VERSION}"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "[ERROR] This setup script is for Linux x86_64."
    exit 1
fi

mkdir -p "$CACHE" "$NODE_PARENT"
if [[ ! -x "$NODE_ROOT/bin/node" ]]; then
    curl -fsSLo "$CACHE/$ARCHIVE" "https://nodejs.org/dist/${NODE_VERSION}/${ARCHIVE}"
    curl -fsSLo "$CACHE/SHASUMS256.txt" "https://nodejs.org/dist/${NODE_VERSION}/SHASUMS256.txt"
    (
        cd "$CACHE"
        grep -F "  $ARCHIVE" SHASUMS256.txt | sha256sum --check -
    )
    tar -xJf "$CACHE/$ARCHIVE" -C "$NODE_PARENT"
fi

export PATH="$NODE_ROOT/bin:$PATH"
echo "[INFO] Node: $(node --version)"
(
    cd "$HOST_DIR"
    npm ci
    npm run build
)
echo "[INFO] Strata WebUI is ready to launch."
