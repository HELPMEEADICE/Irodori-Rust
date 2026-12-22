# Irodori-Rust

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh-CN.md">简体中文</a> |
  <a href="README.zh-TW.md">正體字</a> |
  <b>日本語</b> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL%20v3-blue.svg" alt="License: GPL v3"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="crates/cuda/README.md"><img src="https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="crates/vulkan/README.md"><img src="https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan" alt="Vulkan"></a>
  <a href="#推論オプションと精度"><img src="https://img.shields.io/badge/Audio-48%20kHz-8A2BE2" alt="48 kHz Audio"></a>
</p>

**[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** のためのネイティブ Rust 推論エンジン＆ローカルサーバーです。Python も PyTorch も仮想環境も一切不要。Hugging Face のオリジナル重みを置いてランチャーをダブルクリックするだけで、**CUDA** または **Vulkan** 上で 48 kHz の自然な日本語音声を高速に生成できます。

リアルタイム TUI モニター、CLI、OpenAI 互換のローカル HTTP / WebSocket API をすべて単一パッケージに収めています。

<p align="center">
  <img src="docs/images/tui-overview.png" alt="Irodori-Rust TUI 概要" width="900">
</p>

---

## なぜ Irodori-Rust なのか

- **Python 不要・重み変換不要** — オリジナルの `model.safetensors` と DACVAE の `weights.pth` を読み取り専用 `mmap` で直接ロードします。モデル変換も conda 環境も、実行時のネットワーク接続も必要ありません。
- **ネイティブ CUDA ＆ Vulkan 対応** — メインの Flow Matching モデルから 48 kHz DACVAE コーデックまで、すべてカスタム GPU カーネルで完結（コア計算の CPU フォールバックなし）。
- **高速かつ省 VRAM** — RTX 5080 Laptop（BF16・40 ステップ・48 kHz）環境で、60 秒音声の合成が **CUDA 約 1.45 秒**・**Vulkan 約 1.61 秒**。アプリ側メモリプール使用量は **約 1.5〜2.4 GiB** で、PyTorch 予約量の半分以下です。
- **組み込み TUI モニター** — リアルタイム速度倍率・RTF・各ステージ所要時間（Prepare / RF / DACVAE）・VRAM 内訳・ジョブ履歴をターミナル上でそのまま確認できます。
- **実用的なローカル API** — ネイティブ合成エンドポイント、OpenAI 互換 `/v1/audio/speech`、ボイスプリセット、フレーズ単位のストリーミング、WebSocket リアルタイム入力に対応しています。

---

## クイックスタート

### 1. ポータブル版をダウンロード

**GitHub Releases** からお使いの OS・GPU 向けの `.7z` を取得するか、**Actions → Build portable packages → Run workflow** から最新ビルドの Artifacts をダウンロードしてください。

| プラットフォーム | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | `cuda`, `vulkan`, `both` | `vulkan` |
| Linux | `cuda`, `vulkan`, `both` | `cuda`, `vulkan`, `both`（CUDA は SBSA 版） |

> **メモ:**
> - CUDA 版は CUDA 13.3 PTX をロードできる NVIDIA ドライバが必要です。`cublas` / `cublasLt` はアーカイブに同梱されています。
> - Linux で展開したら実行権限を付与してください：`chmod +x irodori irodori-monitor start-*.sh`。Linux CUDA CLI を直接実行する場合は `LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices` のようにライブラリパスを指定してください。

### 2. オリジナルモデル重みを配置

このリポジトリおよびリリースアーカイブにモデル重みは含まれていません。Hugging Face から取得し、実行ファイルと同じ階層に以下のように配置してください（`--models <パス>` または環境変数 `IRODORI_MODELS` での指定も可能です）：

```text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
```

期待されるバージョンと SHA-256 は [models-lock.json](models-lock.json) に記載されています。`config.yaml` の `model.path` / `model.codec_path` で個別ディレクトリを指定することもできます。

### 3. 起動する

**ワンクリックでサーバー + TUI を起動：**
- **Windows:** `start-auto.cmd`（または `start-cuda.cmd` / `start-vulkan.cmd`）をダブルクリック。
- **Linux:** `./start-auto.sh`（または `./start-cuda.sh` / `./start-vulkan.sh`）を実行。

`127.0.0.1:9880` でローカルサーバーが立ち上がり、同じウィンドウに TUI モニターが表示されます。**`Q`** または **`Ctrl+C`** でモニターとサーバーをまとめて安全に終了できます。

**CLI から直接合成する場合：**

```powershell
# 利用可能な CUDA / Vulkan デバイスを確認
.\irodori.exe devices

# 日本語音声を合成（自動尺予測・48 kHz WAV）
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output hello.wav

# Vulkan バックエンドで 2 秒固定合成
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav

# リファレンス音声を使ったゼロショット話者クローン
.\irodori.exe synthesize --backend cuda --reference-audio hello.wav --text "元気ですか。" --output clone.wav

# ヘッドレスで HTTP / WebSocket サーバーのみ起動
.\irodori.exe serve --backend auto
```

*（リファレンス音声には、使用権限のある録音のみをご利用ください。）*

---

## TUI モニター

`irodori-monitor` はモデル重みを一切読み込まない軽量な読み取り専用ダッシュボードです。ランチャー経由では匿名 IPC パイプでサーバーと連携し、起動済みサーバーへ接続する場合はローカル HTTP の `GET /monitor` をポーリングします。

```powershell
# 単一ウィンドウでサーバー＋モニターを起動（中国語 UI は --lang zh）
.\irodori-monitor.exe --launch -- --backend auto

# 既に起動しているローカルサーバーへ接続
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 1000
```

| 履歴ビュー（`2`） | デバイス・メモリビュー（`3`） |
| :---: | :---: |
| ![TUI 履歴](docs/images/tui-history.png) | ![TUI デバイス](docs/images/tui-device.png) |

**操作キー：** `1` 概要 · `2` 履歴 · `3` デバイス · `↑`/`↓` 履歴スクロール · `Home` 最新へ · `P` ポーリング一時停止 · `R` 再取得 · `?` ヘルプ · `Q` 終了。

推奨ウィンドウサイズは `100×28` 以上（最小 `76×22`）です。

---

## HTTP ＆ リアルタイム API

サーバーはデフォルトで `127.0.0.1:9880` にバインドされます（認証なしのためローカル利用限定としてください）。

```powershell
$body = @{ text = "おはようございます。"; seed = 42; num_steps = 40 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
  -OutFile api.wav

Invoke-RestMethod http://127.0.0.1:9880/healthz
```

| エンドポイント | 概要 |
| --- | --- |
| `POST /v1/irodori/synthesize`（`GET`/`POST /`） | ネイティブ合成（`text`, `seed`, `seconds`, `num_steps`, `reference_audio`, `voice_caption`, `style_caption`, `stream`, `response_format` 等）。48 kHz モノラル `wav` / `pcm` / `flac` / `ogg` / `mp3` を返却。 |
| `POST /v1/audio/speech` | OpenAI 互換 `input` モード（音声直接出力）およびレガシー `text` モード（24 kHz NDJSON または `GET /v1/audio/{id}`）。 |
| `WS /api-ws/v1/realtime` | リアルタイム WebSocket（`session.update`, `input_text_buffer.append`, `session.finish`, `response.cancel`）。 |
| `GET /v1/voices`, `GET`/`POST /change_refer` | `voices/` 配下の `voice.json` プリセット取得およびデフォルト話者の切り替え。 |
| `GET /healthz`, `/stats`, `/devices`, `/monitor` | ヘルスチェック、キュー・VRAM 統計、デバイス一覧、TUI 用差分スナップショット。 |
| `GET`/`POST /control` | ローカル制御（`{"command":"restart"}` または `{"command":"exit"}`）。 |

ストリーミング時はフレーズごとに 40 ステップ推論を行い、生成でき次第チャンクを送信します。

---

## 推論オプションと精度

- **デフォルト設定：** メインモデル BF16、コーデック重み FP32、デコーダ演算 `auto`、RF 40 ステップ、独立 CFG、線形スケジュール、48 kHz モノラル出力（25 フレーム/秒、1 セグメント最大 60 秒）。
- **自動混合精度デコード（`--decoder-math auto`）：**
  - 対応する **CUDA**（cuBLASLt HMMA 検証を通過した SM 12.0 または RTX 4080 SUPER [SM89, cuBLASLt 130501]）および **Vulkan**（FP16 協調行列対応の検証済みデバイス）では、BF16 実行時に DACVAE デコードで `fp16_acc32`（FP16 乗算・FP32 累算）を自動選択します。
  - 非対応環境では CUDA は `tf32`（対応時）または `fp32`、Vulkan は `fp32` にフォールバックします。
  - 厳密な FP32 デコードが必要な場合は `--decoder-math fp32`、メインモデルも含め完全 FP32 にする場合はさらに `--dtype fp32` を指定してください。
  - 優先順位：CLI 引数 > 環境変数 `IRO_CUDA_TF32=0/1` > `config.yaml`。実際に採用されたモードは起動ログや `/healthz` の `codec_math` で確認できます。
- **条件付け・入力音声：** 複数 `--reference-audio`、`--voice-caption`、`--style-caption`、続き生成（`--continuation-wav` + `--original-text`）に対応。モノラル WAV / FLAC を推奨しますが、MP3・Ogg Vorbis・M4A/AAC も読み込めます。
- **メモリとタイリング：** `--budget-mib 6144` でアプリバッファプール上限を設定（ドライバ内部メモリ除く）。`--tile 4096` で DACVAE デコードのタイル幅を制御（`--tile 0` は短文の数値検証用）。
- **再現性について：** 同じ整数 `--seed` でも異なる GPU / ドライバ間ではビット完全一致になりません。厳密な層別比較には `--noise` でリトルエンディアン FP32 ノイズ行列を直接渡してください。

---

## パフォーマンス実測

計測環境：**Windows x64・RTX 5080 Laptop (16 GiB)・ドライバ 621.47・CUDA 13.3**、BF16 メインモデル、デフォルト `fp16_acc32` デコーダ、40 ステップ、48 kHz、トリムなし、ウォーム中央値（`rf8final` / `2577e08`）：

| シナリオ | CUDA（RF / 合計） | Vulkan（RF / 合計） | CUDA RTF |
| --- | ---: | ---: | ---: |
| 1 秒（リファレンスあり） | 122 ms / **131 ms** | 180 ms / **185 ms** | 0.131 |
| 5 秒（リファレンスあり） | 267 ms / **315 ms** | 373 ms / **394 ms** | 0.063 |
| 60 秒（リファレンスあり） | 1521 ms / **1793 ms** | 1885 ms / **2139 ms** | 0.030 |
| 60 秒（リファレンスなし） | 1172 ms / **1453 ms** | 1360 ms / **1613 ms** | 0.024 |

参考として、同一マシンでのオリジナル PyTorch 版（cuDNN TF32 有効）は 60 秒・リファレンスなしで **1685 ms**・予約 VRAM 約 4.6 GiB です。Irodori-Rust はアクティブ約 1.5 GiB・プール予約ピーク約 2.0〜2.4 GiB で動作します。

詳細なベンチマーク・メモリ計測・最適化履歴・同ノイズ数値検証は各ドキュメントを参照してください：
- [PERFORMANCE.md](PERFORMANCE.md) · [PROFILING.md](PROFILING.md) · [OPTIMIZATION.md](OPTIMIZATION.md) · [NUMERICAL_VALIDATION.md](NUMERICAL_VALIDATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PROGRESS.md](PROGRESS.md)

---

## ソースからビルド

64-bit **Rust Stable** と **Cargo** が必要です。
- **Vulkan：** ビルド時に `glslangValidator` が必要（SPIR-V シェーダはバイナリへ埋め込まれます）。
- **CUDA：** ビルド・実行に CUDA 13.3（`nvrtc`, `cublas`, `cublasLt`）が必要です。
- **Windows：** MSYS2 UCRT64 GNU ツールチェーンでビルド・検証しています。

```powershell
# 両バックエンドをビルド（デフォルト）
cargo build --locked --release

# 単一バックエンドのみビルド
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda

# ポータブル版 ZIP を作成（Windows）
.\scripts\build.ps1 -Backend both -Zip

# ユニットテスト・モデル検証・実機 GPU 回帰テスト
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
```

`scripts\build.ps1` に `-ModelSource .\models` を付けると、ローカルモデルをポータブル出力フォルダへコピーできます（ZIP には含まれません）。

---

## ライセンスとクレジット

- **Irodori-Rust** のソースコードは **[GNU GPL v3.0](LICENSE)** で公開されています。
- モデル重みはこのリポジトリおよびリリースアーカイブに**含まれていません**。利用・再配布の際は各上流モデルのライセンスに従ってください：**[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)**、**[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**。
- 上流ライセンス文書は [licenses/](licenses/) に保存されています。
