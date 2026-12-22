# Irodori-Rust

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh-CN.md">简体中文</a> |
  <b>正體字</b> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL%20v3-blue.svg" alt="License: GPL v3"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="crates/cuda/README.md"><img src="https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="crates/vulkan/README.md"><img src="https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan" alt="Vulkan"></a>
  <a href="#推論選項與精度"><img src="https://img.shields.io/badge/Audio-48%20kHz-8A2BE2" alt="48 kHz Audio"></a>
</p>

專為 **[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** 打造的純 Rust 原生推論引擎與本機語音合成伺服器——不需要 Python、PyTorch 或繁瑣的虛擬環境，把原版 Hugging Face 權重放進資料夾，點兩下就能直接用 **CUDA** 或 **Vulkan** 跑出 48 kHz 日語語音。

內建單視窗 TUI 監控儀表板、指令列工具，以及相容 OpenAI 格式的本機 HTTP / WebSocket API。

<p align="center">
  <img src="docs/images/tui-overview.png" alt="Irodori-Rust TUI 總覽" width="900">
</p>

---

## 為什麼選擇 Irodori-Rust？

- **零 Python、零權重轉換** — 直接以唯讀 `mmap` 載入原版 `model.safetensors` 與 DACVAE 的 `weights.pth`。不用匯出模型、不用設定 conda，離線開箱即用。
- **原生 CUDA 與 Vulkan 雙後端** — 主模型（Flow Matching）與 48 kHz DACVAE 編解碼全程跑在自訂 GPU 核心上，核心運算不做 CPU 降級。
- **速度快、省顯示記憶體** — 在 RTX 5080 Laptop（BF16、40 步、48 kHz）上，合成 60 秒長音訊 **CUDA 約 1.45 秒**、**Vulkan 約 1.61 秒**，應用程式記憶體池峰值僅約 **1.5–2.4 GiB**，不到原版 PyTorch 預留顯示記憶體的一半。
- **開箱即用的 TUI 監控** — 在終端機裡即時查看生成倍率、RTF、各階段耗時（Prepare / RF / DACVAE）、顯示記憶體統計與任務紀錄，不額外佔用顯示記憶體。
- **完整的本機服務介面** — 提供原生合成端點、相容 OpenAI 的 `/v1/audio/speech`、聲音預設管理、片語級串流輸出與 WebSocket 即時輸入。

---

## 快速上手

### 1. 下載可攜版

前往 **GitHub Releases** 下載對應作業系統與顯示卡的 `.7z` 壓縮檔，也可以到 **Actions → Build portable packages → Run workflow** 手動觸發建置並下載 Artifacts。

| 平台 | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | `cuda`、`vulkan`、`both` | `vulkan` |
| Linux | `cuda`、`vulkan`、`both` | `cuda`、`vulkan`、`both`（CUDA 使用 SBSA） |

> **小提醒：**
> - CUDA 版本需要支援載入 CUDA 13.3 PTX 的 NVIDIA 驅動程式，`cublas` / `cublasLt` 已隨壓縮檔附帶。
> - Linux 解壓縮後請先加上執行權限：`chmod +x irodori irodori-monitor start-*.sh`。若直接從終端機呼叫 Linux CUDA 指令列，請帶入函式庫路徑：`LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices`。

### 2. 放入原版模型權重

本儲存庫與發行壓縮檔皆不含模型檔案。請從 Hugging Face 下載原版權重，依照下方目錄結構放在執行檔旁邊（或透過 `--models <路徑>`、環境變數 `IRODORI_MODELS` 指定相同結構）：

```text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
```

檔案版本與 SHA-256 雜湊值記錄在 [models-lock.json](models-lock.json)。也可以在 `config.yaml` 裡用 `model.path` 與 `model.codec_path` 分別指定兩個目錄。

### 3. 啟動執行

**單視窗啟動伺服器 + TUI 監控：**
- **Windows：** 對 `start-auto.cmd`（或 `start-cuda.cmd` / `start-vulkan.cmd`）點兩下。
- **Linux：** 執行 `./start-auto.sh`（或 `./start-cuda.sh` / `./start-vulkan.sh`）。

程式會在本機 `127.0.0.1:9880` 啟動伺服器，並在同一個視窗開啟即時監控介面。按下 **`Q`** 或 **`Ctrl+C`** 即可同時安全關閉監控與伺服器。

**或者直接用指令列合成：**

```powershell
# 查看可用的 CUDA / Vulkan 裝置
.\irodori.exe devices

# 合成日語語音（自動預測長度，48 kHz WAV）
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output hello.wav

# 用 Vulkan 後端固定生成 2 秒
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav

# 傳入參考音訊進行零樣本聲音複製
.\irodori.exe synthesize --backend cuda --reference-audio hello.wav --text "元気ですか。" --output clone.wav

# 僅啟動無介面的 HTTP / WebSocket 伺服器
.\irodori.exe serve --backend auto
```

*（請僅使用您擁有合法使用權的參考錄音。）*

---

## TUI 終端機監控

`irodori-monitor` 是一個輕量級的唯讀監控工具，本身不會載入任何模型權重。透過啟動腳本執行時，它會經由匿名 IPC 管線與伺服器通訊；若連線到已啟動的伺服器，則透過本機 HTTP 輪詢 `GET /monitor`。

```powershell
# 單視窗啟動伺服器與監控（中文介面可加 --lang zh）
.\irodori-monitor.exe --launch -- --backend auto

# 連線到已在背景執行的本機伺服器
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 1000
```

| 歷史檢視（`2`） | 裝置與記憶體檢視（`3`） |
| :---: | :---: |
| ![TUI 歷史](docs/images/tui-history.png) | ![TUI 裝置](docs/images/tui-device.png) |

**快捷鍵：** `1` 總覽 · `2` 歷史 · `3` 裝置 · `↑`/`↓` 捲動歷史 · `Home` 回到最新 · `P` 暫停輪詢 · `R` 立即重新整理 · `?` 說明 · `Q` 離開。

建議終端機視窗大小不小於 `100×28`（最低 `76×22`）。

---

## HTTP 與即時 API

伺服器預設監聽 `127.0.0.1:9880`，沒有身分驗證，請保持僅於本機存取。

```powershell
$body = @{ text = "おはようございます。"; seed = 42; num_steps = 40 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
  -OutFile api.wav

Invoke-RestMethod http://127.0.0.1:9880/healthz
```

| 端點路徑 | 說明 |
| --- | --- |
| `POST /v1/irodori/synthesize`（以及 `GET`/`POST /`） | 原生合成介面（支援 `text`、`seed`、`seconds`、`num_steps`、`reference_audio`、`voice_caption`、`style_caption`、`stream`、`response_format` 等），輸出 48 kHz 單聲道 `wav`、`pcm`、`flac`、`ogg` 或 `mp3`。 |
| `POST /v1/audio/speech` | 相容 OpenAI 的 `input` 直出模式，同時相容舊版 `text` 模式（24 kHz NDJSON 或透過 `GET /v1/audio/{id}` 下載）。 |
| `WS /api-ws/v1/realtime` | 即時 WebSocket 介面（`session.update`、`input_text_buffer.append`、`session.finish`、`response.cancel`）。 |
| `GET /v1/voices`、`GET`/`POST /change_refer` | 讀取 `voices/` 底下的 `voice.json` 預設並切換預設參考音色。 |
| `GET /healthz`、`/stats`、`/devices`、`/monitor` | 健康狀態檢查、佇列與顯示記憶體統計、裝置清單及 TUI 增量快照端點。 |
| `GET`/`POST /control` | 本機控制介面（`{"command":"restart"}` 或 `{"command":"exit"}`）。 |

串流模式會依片語逐段完成 40 步推論，生成完成後立即送出。

---

## 推論選項與精度

- **預設設定：** BF16 主模型、FP32 編解碼權重儲存、`auto` 自動解碼數學模式、40 步 RF、獨立 CFG、線性排程、48 kHz 單聲道輸出（每秒 25 幀，單段上限 60 秒）。
- **自動混合精度解碼（`--decoder-math auto`）：**
  - 在已驗證支援的 **CUDA**（通過 cuBLASLt HMMA 檢查的 SM 12.0 或 RTX 4080 SUPER [SM89, cuBLASLt 130501]）與 **Vulkan**（支援 FP16 協作矩陣的參考調度裝置）上，BF16 主模型會在 DACVAE 解碼階段預設採用 `fp16_acc32`（FP16 乘法、FP32 累加）。
  - 若硬體不符條件，CUDA 會優先降級至 `tf32`（支援時）或 `fp32`，Vulkan 則降級至 `fp32`。
  - 需要嚴格 FP32 解碼請加上 `--decoder-math fp32`；若主模型也要全 FP32 請再加 `--dtype fp32`。
  - 優先順序：指令列參數 > 環境變數 `IRO_CUDA_TF32=0/1` > `config.yaml`。實際啟用的模式可在啟動日誌或 `/healthz` 的 `codec_math` 欄位確認。
- **條件與音訊輸入：** 支援多組 `--reference-audio`、`--voice-caption`、`--style-caption`，以及續寫模式（`--continuation-wav` + `--original-text`）。建議使用單聲道 WAV / FLAC，亦支援解碼 MP3、Ogg Vorbis 與 M4A/AAC。
- **記憶體與分塊：** `--budget-mib 6144` 用於限制應用程式緩衝池上限（不含驅動程式內部開銷）；`--tile 4096` 控制 DACVAE 解碼分塊寬度（`--tile 0` 僅供短句數值比對）。
- **重現性說明：** 相同整數 `--seed` 無法保證跨不同顯示卡或驅動程式產生逐位元一致的雜訊；若需嚴格逐層比對，請透過 `--noise` 傳入小端 FP32 原始雜訊矩陣。

---

## 效能實測一覽

測試環境：**Windows x64、RTX 5080 Laptop (16 GiB)、驅動程式 621.47、CUDA 13.3**，BF16 主模型、預設 `fp16_acc32` 解碼、40 步、48 kHz、不剪尾、暖機後中位數（`rf8final` / `2577e08`）：

| 測試情境 | CUDA（RF / 總耗時） | Vulkan（RF / 總耗時） | CUDA RTF |
| --- | ---: | ---: | ---: |
| 1 秒（含參考音訊） | 122 ms / **131 ms** | 180 ms / **185 ms** | 0.131 |
| 5 秒（含參考音訊） | 267 ms / **315 ms** | 373 ms / **394 ms** | 0.063 |
| 60 秒（含參考音訊） | 1521 ms / **1793 ms** | 1885 ms / **2139 ms** | 0.030 |
| 60 秒（無參考音訊） | 1172 ms / **1453 ms** | 1360 ms / **1613 ms** | 0.024 |

作為對照，同機器上的原版 PyTorch 實作（開啟 cuDNN TF32）合成 60 秒無參考音訊耗時約 **1685 ms**、預留顯示記憶體約 4.6 GiB；Irodori-Rust 應用程式池活躍約 1.5 GiB、預留峰值約 2.0–2.4 GiB。

更完整的效能矩陣、記憶體統計口徑、最佳化紀錄與同雜訊數值驗證請參閱：
- [PERFORMANCE.md](PERFORMANCE.md) · [PROFILING.md](PROFILING.md) · [OPTIMIZATION.md](OPTIMIZATION.md) · [NUMERICAL_VALIDATION.md](NUMERICAL_VALIDATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PROGRESS.md](PROGRESS.md)

---

## 從原始碼建置

需要 64 位元 **Rust Stable** 與 **Cargo**。
- **Vulkan：** 編譯期需要 `glslangValidator`（SPIR-V 著色器會直接內嵌進執行檔）。
- **CUDA：** 編譯與執行需要 CUDA 13.3（`nvrtc`、`cublas`、`cublasLt`）。
- **Windows：** 本機以 MSYS2 UCRT64 GNU 工具鏈建置並驗證。

```powershell
# 建置雙後端（預設）
cargo build --locked --release

# 或單獨建置其中一個後端
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda

# 打包 Windows 可攜版 ZIP
.\scripts\build.ps1 -Backend both -Zip

# 執行單元測試、模型雜湊驗證與實卡 GPU 回歸測試
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
```

在 `scripts\build.ps1` 加上 `-ModelSource .\models` 可將本機模型複製到可攜資料夾（不會被打包進 ZIP 壓縮檔）。

---

## 授權條款與致謝

- **Irodori-Rust** 原始碼採用 **[GNU GPL v3.0](LICENSE)** 授權釋出。
- 本儲存庫與發行壓縮檔皆**不包含**模型權重。使用與散佈模型請遵循各自上游條款：**[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** 與 **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**。
- 上游授權條款全文保留於 [licenses/](licenses/) 目錄中。
