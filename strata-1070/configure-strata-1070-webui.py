#!/usr/bin/env python3
"""Register the local GTX 1070 API in Strata's private model-connections file."""

import json
import os
import tempfile
from pathlib import Path


CONNECTION = {
    "id": "strata-1070",
    "kind": "custom",
    "provider": None,
    "name": "Strata 1070 · Qwen3.6",
    "baseUrl": "http://127.0.0.1:8081/v1",
    "protocol": "openai-chat",
    "apiKey": "",
    "models": [{
        "id": "qwen36",
        "name": "(1070) Qwen3.6-35B-A3B IQ2_XXS",
        "contextMax": 94208,
        "maxOutput": 1024,
        "vision": False,
        "reasoning": True,
    }],
}


def main():
    home = Path(os.environ.get("STRATA_HOME") or Path.home() / ".strata")
    directory = home / "data"
    path = directory / "model-providers.json"
    directory.mkdir(parents=True, exist_ok=True)

    if path.exists():
        connections = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(connections, list):
            raise SystemExit("Strata's model-providers.json is not a JSON list; leaving it unchanged.")
    else:
        connections = []
    if not all(isinstance(item, dict) for item in connections):
        raise SystemExit("Strata's model-providers.json contains an invalid entry; leaving it unchanged.")

    existing = next((item for item in connections if item.get("id") == CONNECTION["id"]), None)
    if existing:
        if existing != CONNECTION:
            raise SystemExit(
                "The connection id 'strata-1070' already has different settings; "
                "leaving model-providers.json unchanged."
            )
        print("Strata 1070 API connection is already configured.")
        return

    connections.append(CONNECTION)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, prefix=".model-providers-", suffix=".tmp", delete=False
    ) as temporary:
        json.dump(connections, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temp_path = Path(temporary.name)
    os.chmod(temp_path, 0o600)
    os.replace(temp_path, path)
    os.chmod(path, 0o600)
    print("Configured the local Strata 1070 API connection.")


if __name__ == "__main__":
    main()
