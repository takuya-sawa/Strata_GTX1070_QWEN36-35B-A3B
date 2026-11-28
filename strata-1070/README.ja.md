# Strata on GTX 1070 (sm_61)

Strata の最新エンジンを、コミュニティ向けの実験ビルドとして **GTX 1070 (sm_61 / 8 GB VRAM / RAM 15 GB)**
で動かすための作業ディレクトリです。エンジンは `strata-q36` (`qwen35moe`) を直接駆動しています。

## 構成

| 項目 | 値 |
|---|---|
| モデル | `/home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf` (10.76 GB, 40 層, 256 experts top-8) |
| エンジン | `/home/owner/llama.cpp/strata-src/engine/build-1070/strata-q36 --serve` |
| フロント | `q36_openai_server.py` → `http://0.0.0.0:8081/v1` |
| コンテキスト | 94208 トークン (入力と出力の合計) |
| VRAM 配置 | experts の一部を VRAM、全 experts を pinned host memory に配置。配置量はコンテキストと VRAM 空き容量により変動 |
| CPU pool | hybrid experts の残りを 4 スレッド (pool 3 + host 1) で処理 |
| KV キャッシュ | 最新エンジンの回転付き Q4 (`--kv fp4`)。`STRATA_1070_KV_CACHE=f32` で FP32 に戻せます |
| 画像入力 | CPU の `strata-vision` と Qwen3.6 用 `Qwen3.6-mmproj-F16.gguf` (画像あたり最大 300 トークン) |

ポート **8081** は Gemma 4 26B の llama-server (8080) と衝突しません。
ただし同じ GPU 上で 2 つのサーバを同時に動かさないでください (起動中は VRAM 約 7.5 GB を使います)。

## 起動 / 停止

Desktop にショートカットがあります (既存の `Gemma-4-26B-A4B-QAT.desktop` と同じ形式です)。
新たに導入する場合は、このディレクトリの `.desktop` ファイルをデスクトップへコピーしてください。
これらのショートカットとスクリプトは `/home/owner/llama.cpp` を前提とします。

| ショートカット | 動作 |
|---|---|
| `~/Desktop/Strata-1070-Q4-Server-Start.desktop` | Q4 KV サーバーと本家 WebUI を起動し、ブラウザーで開く |
| `~/Desktop/Strata-1070-Server-Stop.desktop` | WebUI、サーバー、`strata-q36` エンジンを停止して GPU を解放 |

ダブルクリックで起動します (初回のみ「信頼する」が必要になることがあります)。
サーバー本体は `nohup` でバックグラウンドに残し、起動ターミナルではHTTP/エンジンログを追従表示します。
Ctrl+C でログ表示だけを終了してもサーバーは動き続けます。停止用ショートカットでサーバーを止めると、ログ表示も終了します。

## GTX 1070 ファン制御

`1070FAN-Control.desktop` または `python3 fan_control_app.py` で起動します。
初期状態ではファン設定を変更せず、「カーブ制御を開始」を押したときだけ
GPU温度に応じたファンカーブを適用します。カーブ制御を停止するかアプリを閉じると、
NVIDIAの自動制御へ戻します。温度の読み取りに失敗した場合は100%を指示します。

初期カーブは `40:30,55:40,65:55,75:75,82:90,85:100` です
（温度℃:ファン%）。最低30%でファン停止を避け、85℃で100%にします。
カーブは画面で編集でき、保存先は `~/.config/1070fan-control/curve.json` です。
NVIDIAドライバーの手動ファン制御がX11で許可されていない場合、開始時にエラーを表示します。
その場合はXorgの `Coolbits=4` 設定が必要です。このアプリはシステム設定を自動変更しません。

ターミナルから直接使う場合:

```bash
./start-strata-1070-server.sh    # ロード後、HTTP/エンジンログを表示
./stop-strata-1070-server.sh
./wait-strata-1070-ready.sh      # /health が alive: true になるまで待って状態を表示
curl http://127.0.0.1:8081/health
```

二重起動は pidfile (`strata-1070.pid`) で検出して何もしません。
起動済みの場合は停止してから起動し直してください。FP32 に戻す場合:

```bash
STRATA_1070_KV_CACHE=f32 ./start-strata-1070-server.sh
```

## 本家 Strata WebUI

`strata-src/app/host` の本家 WebUI をブラウザーで使えます。初回だけ Node.js 24.12 と
WebUI の依存関係をユーザー領域へ準備してビルドします (Node は公式配布物の SHA-256 を検証):

```bash
./setup-strata-1070-webui.sh
```

起動用ショートカット、または次のコマンドで WebUI と Qwen サーバーを起動します。
Qwen サーバーが停止中なら、モデルをロードしてから WebUI を開きます。実モデルのロード中は
GTX 1070 の VRAM とシステム RAM を使用します。モデルをロードできない場合も WebUI は開き、
起動ターミナルに理由を表示します。その場合、エンジンが復旧するまでチャットは利用できません。
このモデルが必要とする `IQ2_XXS/IQ2_S` のexpert構成は、現行のnative CUDAカーネルへ対応を復元し、
実モデルの起動とWebUI経由の短いチャットを確認済みです。

```bash
./start-strata-1070-webui.sh
```

WebUI は `http://127.0.0.1:8792/` に loopback 限定で待ち受けます。停止用ショートカットは
WebUI と Qwen サーバーの両方を停止します。API接続 `Strata 1070 · Qwen3.6` は
`~/.strata/data/model-providers.json` に追加されます。既存の接続は保持し、同じ接続 ID が
別設定で使われている場合は上書きせず起動を中止します。APIキーは不要です。初回セットアップ画面は
「すぐにアプリを使う」で進み、チャット上部のモデル選択から
`(1070) Qwen3.6-35B-A3B IQ2_XXS` (API) を選んでください。

WebUI の Monitor は `/metrics` の実測リクエスト・トークン・速度を表示し、GPU/CPU センサー値は
本家ホスト自身のセンサー読み取りを使用します。Qwen フロントエンドが取得できないハードウェア値は
推測で埋めません。WebUI ホストは `STRATA_REAL_ENGINE=1` で動くため、実モデルが利用できない場合に
デモ応答へ切り替わりません。

Q4 KV は最新エンジンの回転付き `q4_0` 形式で、モデル重みの量子化とは別の非可逆圧縮です。
回答は FP32 キャッシュ使用時と異なることがあります。起動時に `--kv fp4` を選び、
FP32 に戻す場合は `STRATA_1070_KV_CACHE=f32` を指定します。

2026-11-10、GTX 1070、コンテキスト 94208・chunk 1024 の実測では、
Q4 の KV は 0.56 GiB、VRAM 常駐 experts は各層 74 個でした。
短文生成 180 トークンは FP32 17.5 tok/s、Q4 31.2 tok/s、約 9027 トークンの
前処理はそれぞれ 28.1 秒、28.7 秒でした。1 回ずつの参考値であり、
長文全般の品質や速度を保証するものではありません。

## API

- `POST /v1/chat/completions` (ストリーム / 非ストリーム)、`POST /v1/completions`、`GET /v1/models`、`GET /v1/status`、`GET /metrics`、`GET /health`
- `POST /v1/messages` (Anthropic 形式、VS Code の `apiType: "messages"` 用。ストリームは SSE)
- 画像は Anthropic の base64 ブロック、または OpenAI の base64 data URL で送れます。
  画像 URL やローカルファイルパスは受け付けません。1 画像の上限は 32 MiB です。
  画像処理は CPU を使い、画像エンコーダーをメモリに常駐させます。
  `/v1/status` の `vision.available` でリーダーの稼働を確認できます。
- **思考モードは既定で OFF** (`<think></think>` を空にして直接回答します)。
  思考させたいときだけ `enable_thinking: true` を送ってください
  (OpenAI 形式では `chat_template_kwargs`、Anthropic 形式ではトップレベル)。
- 非思考モードでは過去の assistant メッセージにも空の thinking ブロックを付け、
  前回生成時の形式と揃えます。これにより、同じエンジン上で会話を続ける場合に
  KV キャッシュを再利用しやすくなります。保持中のトークン列と次の入力の先頭が
  完全一致する場合のみ再利用されるため、別のリクエストが割り込んだ場合や履歴が
  変更された場合などは再処理されます。思考モードは従来どおりです。

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen36", "max_tokens": 128, "temperature": 0.2,
  "messages": [{"role": "user", "content": "1+1は？"}]}'
```

## VS Code

VS Code のモデル設定に接続先 `http://127.0.0.1:8081/v1`、model id `qwen36`、
表示名 `(1070)Qwen3.6-35B-A3B IQ2_XXS` を追加してください。
別 PC から接続する場合は、接続先をサーバーのアドレスに変更してください。

VS Code のチャットでモデルピッカーから **(1070)Qwen3.6-35B-A3B IQ2_XXS** を選べば使えます。
既定モデルを 1070 に切り替える場合は `~/.config/Code/User/settings.json` の
`chat.defaultModel` を、登録したモデルの識別子に変更してください。
ツール呼び出し (`toolCalling`) はこのフロントエンドでは未対応なので `false` です。
画像を添付するには、モデル設定で `vision: true` にしてください。
モデル設定の `maxInputTokens` は 93176、`maxOutputTokens` は 1024 に設定します
(コンテキスト 94208 のうち 8 トークンはサーバー側の余裕分)。
別 PC から使う場合は、その PC の VS Code 側のモデル設定も更新してください。

94208 トークンでは VRAM の空きは約 163 MiB で、常駐する GPU experts はありません。
他の GPU 使用状況によっては起動や推論が失敗する可能性があります。長い入力は処理にも時間がかかります。
98304 トークンでは VRAM 不足により起動できませんでした。

## 最新エンジンのビルド (0.1.69)

このリポジトリには `v0.2.22` を基に、モデルと WebUI の互換性修正を含めています。
`patches/sm61-iq2-down.patch` は旧版用の記録で、現在のソースには適用しません。
このリリースにはQwen3.6エンジン、SM_61向けの実験ビルド設定、回転付きQ4 KVキャッシュが含まれます。
以前のローカルQ4パッチは適用せず、最新版の `--kv fp4` を使用します。
画像リーダーのビルドには次を使用します。Qwen3.6 用の `mmproj-F16.gguf` は
`models/Qwen3.6-mmproj-F16.gguf` に置いてください。

```bash
cd /home/owner/llama.cpp/strata-src
cmake -S terminal/tools/vision -B terminal/build-vision-1070 \
      -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=OFF
cmake --build terminal/build-vision-1070 --target strata-vision -j2
```

```bash
cd /home/owner/llama.cpp/strata-src
cmake -S engine -B engine/build-1070 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
cmake --build engine/build-1070 --target strata-q36 -j6
```

## 実測 (UD-IQ2_XXS, ctx 8192, --cpu-threads 3)

以下は旧エンジン 0.1.59.1 の記録です。最新版では再測定していません。

| 測定 | 値 |
|---|---|
| pp128 | 約 210 tok/s |
| tg8 | 約 45 tok/s |
| 実チャット (45 tok prompt → 200 tok) | 33 tok/s |
| 短い応答 (HTTP 込み) | 約 1〜2 秒 |
| 数値検証 `STRATA_Q36_VERIFY=1` | 8975 comparisons, 0 mismatches |
| エンジン自動再起動 | クラッシュ後の次リクエストで約 85 秒で復旧 (検証済み、`/health` の `respawns` 増分) |

Strata 本体の docs/QWEN36.md が挙げる RTX 3060 12 GB (hybrid) の per-request 速度は
64.0 tok/s (llama.cpp `-ncmoe 28 -t 8` が 41.1 tok/s) です。
1070 では 56 トークンのプロンプト + 83 トークンの応答で **実測 約 38 tok/s (end-to-end)**、
2016 年製・VRAM 8 GB のカードとしては 3060 の 6 割弱という結果です
(decode 単体では 45 tok/s まで出るため、長い応答を生成させるほど相対的に有利になります)。

## CLI で手軽に試す

[q36_chat.py](./q36_chat.py) は HTTP を経由せずに `strata-q36 --serve` を直接駆動して応答を表示します。

```bash
./stop-strata-1070-server.sh    # GPU を占有しているため先に停止する
python3 q36_chat.py --model /home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf \
    --ctx 8192 --cpu-threads 3 --max-new 200 1+1は？
```

## モデルの入手

```bash
# 10.76 GB (HuggingFace: unsloth/Qwen3.6-35B-A3B-UD-IQ2_XXS)
huggingface-cli download unsloth/Qwen3.6-35B-A3B-UD-IQ2_XXS \
    Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf --local-dir /home/owner/llama.cpp/models
```
