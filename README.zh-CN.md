# Irodori-Rust

<p align="center">
  <a href="README.md">English</a> |
  <b>简体中文</b> |
  <a href="README.zh-TW.md">正體字</a> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL%20v3-blue.svg" alt="License: GPL v3"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="crates/cuda/README.md"><img src="https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="crates/vulkan/README.md"><img src="https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan" alt="Vulkan"></a>
  <a href="#推理选项与精度"><img src="https://img.shields.io/badge/Audio-48%20kHz-8A2BE2" alt="48 kHz Audio"></a>
</p>

面向 **[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** 的纯 Rust 原生推理引擎与本地语音合成服务——不需要 Python、PyTorch 或复杂的虚拟环境，把原版 Hugging Face 权重放进去，双击就能用 **CUDA** 或 **Vulkan** 直接跑出 48 kHz 日语语音。

自带单窗口 TUI 监控面板、命令行工具，以及兼容 OpenAI 格式的本地 HTTP / WebSocket 服务。

<p align="center">
  <img src="docs/images/tui-overview.png" alt="Irodori-Rust TUI 总览" width="900">
</p>

---

## 为什么做 Irodori-Rust？

- **零 Python、零权重转换** — 直接以只读 `mmap` 加载原版 `model.safetensors` 和 DACVAE 的 `weights.pth`。不用导出模型、不用配 conda，离线开箱即用。
- **原生 CUDA 与 Vulkan 双后端** — 主模型（Flow Matching）和 48 kHz DACVAE 编解码全程跑在 GPU 自定义算子上，核心计算不做 CPU 回退。
- **速度快、显存省** — 在 RTX 5080 Laptop（BF16、40 步、48 kHz）上，合成 60 秒长音频 **CUDA 约 1.45 秒**、**Vulkan 约 1.61 秒**，应用显存池峰值仅约 **1.5–2.4 GiB**，不到原版 PyTorch 预留显存的一半。
- **开箱即用的 TUI 监控** — 在终端里实时查看生成倍率、RTF、各阶段耗时（Prepare / RF / DACVAE）、显存统计和任务历史，不占额外显存。
- **完整的本地服务接口** — 提供原生合成接口、OpenAI 兼容 `/v1/audio/speech`、声音预设管理、短语级流式输出与 WebSocket 实时输入。

---

## 快速上手

### 1. 下载便携包

前往 **GitHub Releases** 下载对应系统和显卡的 `.7z` 压缩包，也可以在 **Actions → Build portable packages → Run workflow** 手动触发构建并下载 Artifacts。

| 平台 | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | `cuda`、`vulkan`、`both` | `vulkan` |
| Linux | `cuda`、`vulkan`、`both` | `cuda`、`vulkan`、`both`（CUDA 使用 SBSA） |

> **提示：**
> - CUDA 版需要支持加载 CUDA 13.3 PTX 的 NVIDIA 驱动，`cublas` / `cublasLt` 已随包附带。
> - Linux 解压后请先赋予执行权限：`chmod +x irodori irodori-monitor start-*.sh`。若直接从终端调用 Linux CUDA 命令行，请带库路径运行：`LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices`。

### 2. 放入原版模型权重

仓库与发行包均不含模型文件。请从 Hugging Face 下载原版权重，按如下目录放到程序旁边（或通过 `--models <路径>`、环境变量 `IRODORI_MODELS` 指定同一结构）：

```text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
```

文件版本与 SHA-256 校验值见 [models-lock.json](models-lock.json)。也可以在 `config.yaml` 里通过 `model.path` 和 `model.codec_path` 分别指定两个目录。

### 3. 启动运行

**单窗口启动服务 + TUI 监控：**
- **Windows：** 双击 `start-auto.cmd`（或 `start-cuda.cmd` / `start-vulkan.cmd`）。
- **Linux：** 运行 `./start-auto.sh`（或 `./start-cuda.sh` / `./start-vulkan.sh`）。

程序会在本机 `127.0.0.1:9880` 启动服务，并在同一个窗口打开实时监控界面。按 **`Q`** 或 **`Ctrl+C`** 即可同时安全退出监控和服务。

**或者直接用命令行合成：**

```powershell
# 查看可用的 CUDA / Vulkan 设备
.\irodori.exe devices

# 合成日语语音（自动预测时长，48 kHz WAV）
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output hello.wav

# 用 Vulkan 后端固定生成 2 秒
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav

# 传入参考音频克隆音色
.\irodori.exe synthesize --backend cuda --reference-audio hello.wav --text "元気ですか。" --output clone.wav

# 仅启动无界面的 HTTP / WebSocket 服务
.\irodori.exe serve --backend auto
```

*（请仅使用您拥有合法使用权的参考录音。）*

---

## TUI 终端监控

`irodori-monitor` 是一个轻量级只读监控程序，本身不加载任何模型权重。通过启动脚本拉起时，它经由匿名 IPC 管道与服务通信；独立运行时，则通过本机 HTTP 轮询 `GET /monitor`。

```powershell
# 单窗口启动服务和中文界面监控
.\irodori-monitor.exe --lang zh --launch -- --backend auto

# 连接到已经运行的本地服务
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 1000
```

| 历史视图（`2`） | 设备与显存视图（`3`） |
| :---: | :---: |
| ![TUI 历史](docs/images/tui-history.png) | ![TUI 设备](docs/images/tui-device.png) |

**快捷键：** `1` 总览 · `2` 历史 · `3` 设备 · `↑`/`↓` 翻看历史 · `Home` 回到最新 · `P` 暂停轮询 · `R` 立即刷新 · `?` 帮助 · `Q` 退出。

建议终端窗口尺寸不小于 `100×28`（最低 `76×22`）。

---

## HTTP 与实时接口

服务默认监听 `127.0.0.1:9880`，无身份验证，请保持仅在本机使用。

```powershell
$body = @{ text = "おはようございます。"; seed = 42; num_steps = 40 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
  -OutFile api.wav

Invoke-RestMethod http://127.0.0.1:9880/healthz
```

| 接口路径 | 说明 |
| --- | --- |
| `POST /v1/irodori/synthesize`（以及 `GET`/`POST /`） | 原生合成接口（支持 `text`、`seed`、`seconds`、`num_steps`、`reference_audio`、`voice_caption`、`style_caption`、`stream`、`response_format` 等），输出 48 kHz 单声道 `wav`、`pcm`、`flac`、`ogg` 或 `mp3`。 |
| `POST /v1/audio/speech` | OpenAI 兼容 `input` 直出模式，同时兼容旧版 `text` 模式（24 kHz NDJSON 或通过 `GET /v1/audio/{id}` 下载）。 |
| `WS /api-ws/v1/realtime` | 实时 WebSocket 接口（`session.update`、`input_text_buffer.append`、`session.finish`、`response.cancel`）。 |
| `GET /v1/voices`、`GET`/`POST /change_refer` | 读取 `voices/` 下的 `voice.json` 预设并切换默认参考音色。 |
| `GET /healthz`、`/stats`、`/devices`、`/monitor` | 健康状态、队列与显存统计、设备列表以及 TUI 增量快照接口。 |
| `GET`/`POST /control` | 本机控制接口（`{"command":"restart"}` 或 `{"command":"exit"}`）。 |

流式模式按短语逐段完成 40 步推理并立即发送。

---

## 推理选项与精度

- **默认配置：** BF16 主模型、FP32 编解码权重存储、`auto` 自动解码数学模式、40 步 RF、独立 CFG、线性时间表、48 kHz 单声道输出（每秒 25 帧，单段上限 60 秒）。
- **自动混合精度解码（`--decoder-math auto`）：**
  - 在已验证支持的 **CUDA**（SM 12.0 或 RTX 4080 SUPER [SM89, cuBLASLt 130501] 且通过 cuBLASLt HMMA 检查）与 **Vulkan**（支持 FP16 协作矩阵的参考调度设备）上，BF16 主模型默认在 DACVAE 解码中使用 `fp16_acc32`（FP16 乘法、FP32 累加）。
  - 不满足条件时，CUDA 优先回落到 `tf32`（支持时）或 `fp32`，Vulkan 回落到 `fp32`。
  - 需要严格 FP32 解码可加 `--decoder-math fp32`；主模型也需 FP32 可再加 `--dtype fp32`。
  - 优先级：命令行参数 > 环境变量 `IRO_CUDA_TF32=0/1` > `config.yaml`。启动日志与 `/healthz` 中的 `codec_math` 会显示实际生效的模式。
- **条件与音频输入：** 支持多条 `--reference-audio`、`--voice-caption`、`--style-caption`，以及续写模式（`--continuation-wav` + `--original-text`）。推荐单声道 WAV/FLAC，也支持 MP3、Ogg Vorbis、M4A/AAC。
- **显存与分块：** `--budget-mib 6144` 限制应用缓冲池（不含驱动内部开销）；`--tile 4096` 控制 DACVAE 解码分块宽度（`--tile 0` 仅用于短句数值核对）。
- **确定性说明：** 同一 `--seed` 不保证跨不同显卡或驱动生成逐位相同的噪声；需要严格逐层对照时，可通过 `--noise` 传入小端 FP32 初始噪声矩阵。

---

## 性能实测一览

测试环境：**Windows x64、RTX 5080 Laptop (16 GiB)、驱动 621.47、CUDA 13.3**，BF16 主模型、默认 `fp16_acc32` 解码、40 步、48 kHz、不剪尾、热态中位数（`rf8final` / `2577e08`）：

| 测试场景 | CUDA（RF / 总耗时） | Vulkan（RF / 总耗时） | CUDA RTF |
| --- | ---: | ---: | ---: |
| 1 秒（带参考音频） | 122 ms / **131 ms** | 180 ms / **185 ms** | 0.131 |
| 5 秒（带参考音频） | 267 ms / **315 ms** | 373 ms / **394 ms** | 0.063 |
| 60 秒（带参考音频） | 1521 ms / **1793 ms** | 1885 ms / **2139 ms** | 0.030 |
| 60 秒（无参考音频） | 1172 ms / **1453 ms** | 1360 ms / **1613 ms** | 0.024 |

作为参考，同机原版 PyTorch（开启 cuDNN TF32）合成 60 秒无参考音频耗时约 **1685 ms**、预留显存约 4.6 GiB；Irodori-Rust 应用池活跃约 1.5 GiB、预留峰值约 2.0–2.4 GiB。

更完整的性能矩阵、显存口径、优化记录与同噪声数值验证见：
- [PERFORMANCE.md](PERFORMANCE.md) · [PROFILING.md](PROFILING.md) · [OPTIMIZATION.md](OPTIMIZATION.md) · [NUMERICAL_VALIDATION.md](NUMERICAL_VALIDATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PROGRESS.md](PROGRESS.md)

---

## 从源码构建

需要 64 位 **Rust Stable** 和 **Cargo**。
- **Vulkan：** 编译期需要 `glslangValidator`（SPIR-V 着色器会直接嵌入可执行文件）。
- **CUDA：** 编译与运行需要 CUDA 13.3（`nvrtc`、`cublas`、`cublasLt`）。
- **Windows：** 本机使用 MSYS2 UCRT64 GNU 工具链构建与验证。

```powershell
# 构建双后端（默认）
cargo build --locked --release

# 或单独构建某一个后端
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda

# 打包 Windows 便携版 ZIP
.\scripts\build.ps1 -Backend both -Zip

# 运行单元测试、模型校验及实卡 GPU 回归测试
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
```

在 `scripts\build.ps1` 中附加 `-ModelSource .\models` 可将本地模型复制到便携目录（不会打入压缩包）。

---

## 许可证与致谢

- **Irodori-Rust** 源码以 **[GNU GPL v3.0](LICENSE)** 协议发布。
- 本仓库与发行包均**不包含**模型权重。使用与分发模型请遵守各自上游协议：**[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** 与 **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**。
- 上游许可证文本保留在 [licenses/](licenses/) 目录中。
