# Strata GTX 1070 — Qwen3.6-35B-A3B

Strata inference engine v0.2.22 (engine 0.1.69) tuned to run **Qwen3.6-35B-A3B
(UD-IQ2_XXS)** on an **NVIDIA GTX 1070 (8 GB, sm_61)**, with the upstream
WebUI attached. Based on [Niko1221/Strata](https://github.com/Niko1221/Strata);
the original README is kept in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
日本語ガイド: [strata-1070/README.ja.md](strata-1070/README.ja.md)

## What differs from upstream

- IQ2_S (type 22) expert `down` kernels restored for SM61 (`engine/src/kernels/cuda/iq_kernels.cu`),
  so IQ2_XXS/IQ2_S Qwen3.6 models load on Pascal.
- Clearer error when an expert type is unsupported (Q6_K hint only for Q6_K).
- WebUI Monitor works with an external engine (`/v1/status`, `/metrics`).
- `strata-1070/`: launchers, OpenAI-compatible server, chat client, fan control, tests.

Tested: GTX 1070 8 GB, 16 GB RAM, CUDA 12.4, Q4 KV cache, 94,208-token context,
about 75–83 tok/s decode. The GGUF model is not included.

## GTX 1070: build and run

The included launchers currently use the machine-specific paths under
`/home/owner/llama.cpp`. On other machines, adjust those paths in the scripts and
desktop files before running them. The steps below use the tested paths:

```bash
mkdir -p /home/owner/llama.cpp
cd /home/owner/llama.cpp
git clone https://github.com/takuya-sawa/Strata_GTX1070_QWEN36-35B-A3B.git strata-src
cp -a strata-src/strata-1070 ./strata-1070

cmake -S strata-src/engine -B strata-src/engine/build-1070 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
cmake --build strata-src/engine/build-1070 --target strata-q36 -j6

# Download the model separately to /home/owner/llama.cpp/models/ (see the guide).
cd strata-1070
./setup-strata-1070-webui.sh
./start-strata-1070-webui.sh
```

Requires Linux x86_64, NVIDIA driver, CUDA toolkit, CMake, Python 3 and Python
`jinja2`. The WebUI is at http://127.0.0.1:8792/. Use
`./stop-strata-1070-server.sh` to stop it. Do not copy over an existing
`strata-1070` directory without reviewing its contents.

The API listens on `0.0.0.0:8081` **without authentication**: use a trusted
network or change the launcher's `--host` to `127.0.0.1`. The WebUI listens on
loopback only.

## License

MIT, same as upstream (see [LICENSE](LICENSE)).
