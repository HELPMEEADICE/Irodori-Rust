# Irodori-Rust

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh-CN.md">简体中文</a> |
  <a href="README.zh-TW.md">正體字</a> |
  <a href="README.ja.md">日本語</a> |
  <b>한국어</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL%20v3-blue.svg" alt="License: GPL v3"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="crates/cuda/README.md"><img src="https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="crates/vulkan/README.md"><img src="https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan" alt="Vulkan"></a>
  <a href="#추론-옵션-및-정밀도"><img src="https://img.shields.io/badge/Audio-48%20kHz-8A2BE2" alt="48 kHz Audio"></a>
</p>

**[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** 를 위한 네이티브 Rust 추론 엔진이자 로컬 음성 합성 서버입니다. Python, PyTorch, 복잡한 가상환경 없이 원본 Hugging Face 가중치만 넣어 두고 런처를 더블클릭하면 **CUDA** 또는 **Vulkan** GPU에서 바로 48 kHz 일본어 음성을 빠르게 합성할 수 있습니다.

실시간 TUI 모니터, CLI, OpenAI 호환 로컬 HTTP / WebSocket API를 하나의 포터블 패키지로 제공합니다.

<p align="center">
  <img src="docs/images/tui-overview.png" alt="Irodori-Rust TUI 개요" width="900">
</p>

---

## 왜 Irodori-Rust인가요?

- **Python 불필요, 가중치 변환 불필요** — 원본 `model.safetensors`와 DACVAE `weights.pth`를 읽기 전용 `mmap`으로 바로 불러옵니다. 모델 변환, conda 환경 설정, 런타임 인터넷 연결이 필요 없습니다.
- **네이티브 CUDA & Vulkan 백엔드** — 메인 Flow Matching 모델과 48 kHz DACVAE 코덱 모두 커스텀 GPU 커널로 끝까지 실행됩니다(핵심 연산의 CPU 폴백 없음).
- **빠른 속도와 가벼운 VRAM** — RTX 5080 Laptop(BF16, 40스텝, 48 kHz) 기준 60초 분량 합성에 **CUDA 약 1.45초**, **Vulkan 약 1.61초**가 걸리며, 앱 메모리 풀 점유량은 **약 1.5~2.4 GiB**로 PyTorch 예약 메모리의 절반 이하입니다.
- **내장 TUI 대시보드** — 터미널에서 실시간 배속, RTF, 단계별 소요 시간(Prepare / RF / DACVAE), VRAM 사용량, 작업 이력을 바로 확인할 수 있습니다.
- **바로 쓰는 로컬 API** — 네이티브 합성 엔드포인트, OpenAI 호환 `/v1/audio/speech`, 음성 프리셋, 구문 단위 스트리밍, WebSocket 실시간 입력을 지원합니다.

---

## 빠른 시작

### 1. 포터블 빌드 다운로드

**GitHub Releases**에서 OS와 GPU에 맞는 `.7z` 파일을 받거나, **Actions → Build portable packages → Run workflow**를 실행해 최신 Artifacts를 다운로드하세요.

| 플랫폼 | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | `cuda`, `vulkan`, `both` | `vulkan` |
| Linux | `cuda`, `vulkan`, `both` | `cuda`, `vulkan`, `both` (CUDA는 SBSA) |

> **참고:**
> - CUDA 빌드는 CUDA 13.3 PTX를 로드할 수 있는 NVIDIA 드라이버가 필요합니다. `cublas` / `cublasLt`는 압축 파일에 포함되어 있습니다.
> - Linux에서는 압축 해제 후 실행 권한을 부여하세요: `chmod +x irodori irodori-monitor start-*.sh`. Linux CUDA CLI를 직접 호출할 때는 `LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices`처럼 라이브러리 경로를 지정하세요.

### 2. 원본 모델 가중치 배치

이 저장소와 릴리스 파일에는 모델 가중치가 포함되어 있지 않습니다. Hugging Face에서 원본 가중치를 받아 실행 파일 옆에 아래 구조로 두거나 `--models <경로>` 또는 `IRODORI_MODELS` 환경 변수로 지정하세요:

```text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
```

파일 버전과 SHA-256 해시는 [models-lock.json](models-lock.json)에 기록되어 있습니다. `config.yaml`의 `model.path`와 `model.codec_path`로 경로를 따로 지정할 수도 있습니다.

### 3. 실행하기

**한 번에 서버 + TUI 실행:**
- **Windows:** `start-auto.cmd` (또는 `start-cuda.cmd` / `start-vulkan.cmd`) 더블클릭.
- **Linux:** `./start-auto.sh` (또는 `./start-cuda.sh` / `./start-vulkan.sh`) 실행.

`127.0.0.1:9880`에서 로컬 서버가 시작되고 같은 창에 실시간 TUI 모니터가 열립니다. **`Q`** 또는 **`Ctrl+C`**를 누르면 모니터와 서버가 함께 깔끔하게 종료됩니다.

**CLI로 바로 합성하기:**

```powershell
# 사용 가능한 CUDA / Vulkan 장치 확인
.\irodori.exe devices

# 일본어 음성 합성 (자동 길이 예측, 48 kHz WAV)
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output hello.wav

# Vulkan 백엔드로 2초 고정 길이 합성
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav

# 참조 음성으로 제로샷 보이스 클로닝
.\irodori.exe synthesize --backend cuda --reference-audio hello.wav --text "元気ですか。" --output clone.wav

# 헤드리스 HTTP / WebSocket 서버만 실행
.\irodori.exe serve --backend auto
```

*(참조 음성에는 합법적인 사용 권한이 있는 녹음만 사용해 주세요.)*

---

## TUI 모니터

`irodori-monitor`는 모델 가중치를 전혀 로드하지 않는 가벼운 읽기 전용 터미널 대시보드입니다. 런처 모드에서는 익명 IPC 파이프로 서버와 통신하며, 이미 실행 중인 서버에 붙을 때는 로컬 HTTP `GET /monitor`를 폴링합니다.

```powershell
# 한 창에서 서버 + 모니터 실행 (중국어 UI는 --lang zh)
.\irodori-monitor.exe --launch -- --backend auto

# 이미 실행 중인 로컬 서버에 연결
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 1000
```

| 이력 보기 (`2`) | 장치 및 메모리 보기 (`3`) |
| :---: | :---: |
| ![TUI 이력](docs/images/tui-history.png) | ![TUI 장치](docs/images/tui-device.png) |

**단축키:** `1` 개요 · `2` 이력 · `3` 장치 · `↑`/`↓` 이력 스크롤 · `Home` 최신 항목 · `P` 폴링 일시정지 · `R` 새로고침 · `?` 도움말 · `Q` 종료.

권장 터미널 크기는 `100×28` 이상(최소 `76×22`)입니다.

---

## HTTP 및 실시간 API

서버는 기본적으로 인증 없이 `127.0.0.1:9880`에 바인딩됩니다. 로컬 환경에서만 사용하세요.

```powershell
$body = @{ text = "おはようございます。"; seed = 42; num_steps = 40 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
  -OutFile api.wav

Invoke-RestMethod http://127.0.0.1:9880/healthz
```

| 엔드포인트 | 설명 |
| --- | --- |
| `POST /v1/irodori/synthesize` (`GET`/`POST /`) | 네이티브 합성 (`text`, `seed`, `seconds`, `num_steps`, `reference_audio`, `voice_caption`, `style_caption`, `stream`, `response_format` 등). 48 kHz 모노 `wav`, `pcm`, `flac`, `ogg`, `mp3` 반환. |
| `POST /v1/audio/speech` | OpenAI 호환 `input` 모드(오디오 직접 반환) 및 레거시 `text` 모드(24 kHz NDJSON 또는 `GET /v1/audio/{id}`). |
| `WS /api-ws/v1/realtime` | 실시간 WebSocket (`session.update`, `input_text_buffer.append`, `session.finish`, `response.cancel`). |
| `GET /v1/voices`, `GET`/`POST /change_refer` | `voices/` 하위 `voice.json` 프리셋 조회 및 기본 참조 음성 변경. |
| `GET /healthz`, `/stats`, `/devices`, `/monitor` | 헬스 체크, 큐/VRAM 통계, 장치 목록, TUI 증분 스냅샷. |
| `GET`/`POST /control` | 로컬 제어 (`{"command":"restart"}` 또는 `{"command":"exit"}`). |

스트리밍 모드는 구문 단위로 40스텝 추론을 완료하는 즉시 청크를 전송합니다.

---

## 추론 옵션 및 정밀도

- **기본값:** BF16 메인 모델, FP32 코덱 저장, `auto` 디코더 연산, 40스텝 RF, 독립 CFG, 선형 스케줄, 48 kHz 모노 출력(초당 25프레임, 세그먼트당 최대 60초).
- **자동 혼합 정밀도 디코딩 (`--decoder-math auto`):**
  - 지원되는 **CUDA**(cuBLASLt HMMA 검사를 통과한 SM 12.0 또는 RTX 4080 SUPER [SM89, cuBLASLt 130501]) 및 **Vulkan**(FP16 협동 행렬을 지원하는 검증된 장치)에서는 BF16 실행 시 DACVAE 디코딩에 `fp16_acc32`(FP16 곱셈, FP32 누적)를 자동 선택합니다.
  - 미지원 환경에서는 CUDA가 `tf32`(지원 시) 또는 `fp32`로, Vulkan이 `fp32`로 자동 폴백합니다.
  - 엄격한 FP32 디코딩이 필요하면 `--decoder-math fp32`를, 메인 모델까지 완전 FP32로 실행하려면 `--dtype fp32`를 함께 지정하세요.
  - 우선순위: CLI 인자 > 환경 변수 `IRO_CUDA_TF32=0/1` > `config.yaml`. 실제 선택된 모드는 시작 로그나 `/healthz`의 `codec_math`에서 확인할 수 있습니다.
- **조건 및 오디오 입력:** 다중 `--reference-audio`, `--voice-caption`, `--style-caption`, 이어서 생성(`--continuation-wav` + `--original-text`)을 지원합니다. 모노 WAV/FLAC을 권장하며 MP3, Ogg Vorbis, M4A/AAC도 디코딩합니다.
- **메모리 및 타일링:** `--budget-mib 6144`는 앱 버퍼 풀 상한을 제어합니다(드라이버 오버헤드 제외). `--tile 4096`은 DACVAE 디코드 타일 폭을 지정합니다(`--tile 0`은 짧은 수치 검증용).
- **재현성 참고:** 동일한 정수 `--seed`라도 GPU나 드라이버가 다르면 비트 단위 완전 일치를 보장하지 않습니다. 엄밀한 레이어별 비교에는 `--noise`로 리틀엔디안 FP32 노이즈 행렬을 직접 전달하세요.

---

## 성능 요약

측정 환경: **Windows x64, RTX 5080 Laptop (16 GiB), 드라이버 621.47, CUDA 13.3**, BF16 메인 모델, 기본 `fp16_acc32` 디코더, 40스텝, 48 kHz, 트림 없음, 웜업 후 중앙값 (`rf8final` / `2577e08`):

| 시나리오 | CUDA (RF / 전체) | Vulkan (RF / 전체) | CUDA RTF |
| --- | ---: | ---: | ---: |
| 1초 (참조 음성 포함) | 122 ms / **131 ms** | 180 ms / **185 ms** | 0.131 |
| 5초 (참조 음성 포함) | 267 ms / **315 ms** | 373 ms / **394 ms** | 0.063 |
| 60초 (참조 음성 포함) | 1521 ms / **1793 ms** | 1885 ms / **2139 ms** | 0.030 |
| 60초 (참조 음성 없음) | 1172 ms / **1453 ms** | 1360 ms / **1613 ms** | 0.024 |

참고로 같은 머신에서 원본 PyTorch 구현(cuDNN TF32 활성화)은 60초 참조 없음 기준 **1685 ms**, 예약 VRAM 약 4.6 GiB를 사용합니다. Irodori-Rust는 활성 약 1.5 GiB, 풀 예약 피크 약 2.0~2.4 GiB로 동작합니다.

전체 벤치마크, 메모리 집계, 최적화 기록 및 동일 노이즈 수치 검증은 아래 문서에서 확인할 수 있습니다:
- [PERFORMANCE.md](PERFORMANCE.md) · [PROFILING.md](PROFILING.md) · [OPTIMIZATION.md](OPTIMIZATION.md) · [NUMERICAL_VALIDATION.md](NUMERICAL_VALIDATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PROGRESS.md](PROGRESS.md)

---

## 소스에서 빌드

64비트 **Rust Stable**과 **Cargo**가 필요합니다.
- **Vulkan:** 빌드 시 `glslangValidator`가 필요합니다(SPIR-V 셰이더가 바이너리에 내장됩니다).
- **CUDA:** 빌드 및 실행에 CUDA 13.3(`nvrtc`, `cublas`, `cublasLt`)이 필요합니다.
- **Windows:** MSYS2 UCRT64 GNU 툴체인으로 빌드 및 검증되었습니다.

```powershell
# 두 백엔드 모두 빌드 (기본)
cargo build --locked --release

# 단일 백엔드만 빌드
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda

# 포터블 ZIP 패키지 생성 (Windows)
.\scripts\build.ps1 -Backend both -Zip

# 단위 테스트, 모델 잠금 검증 및 실기기 GPU 회귀 테스트
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
```

`scripts\build.ps1`에 `-ModelSource .\models`를 추가하면 로컬 모델을 포터블 폴더로 복사할 수 있습니다(ZIP에는 포함되지 않습니다).

---

## 라이선스 및 출처

- **Irodori-Rust** 소스 코드는 **[GNU GPL v3.0](LICENSE)** 라이선스로 배포됩니다.
- 모델 가중치는 이 저장소와 릴리스 패키지에 **포함되어 있지 않습니다**. 사용 및 배포 시 각 원본 모델의 약관을 준수하세요: **[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)**, **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**.
- 상류 라이선스 전문은 [licenses/](licenses/)에 보관되어 있습니다.
