# 开发进度

## SM89 参考音频修正集成（2026-12-22）

5c97110 在 7f5c6ad 的 CUDA 内核和调度上集成参考音频硬件 FMA、响度舍入修正、回归测试及诊断工具。两轮没有稳定收益的预取、QKV 分流和 SwiGLU 逐行重填仅保留[实验记录](OPTIMIZATION.md)。

RTX 4080 SUPER，BF16、fp16_acc32/off、40 步、48 kHz。标准 23 项和额外 3 项参考输入共 4756 个编码及采样检查点逐位一致。CUDA 算子、跨版本回放及接缝通过，FP16_ACC32 的 10 个长度全局与接缝最大差均为零。21 个请求发生 3 次回收，FP32 及 WAV 哈希均一致。60 秒 long 正反两轮每版共 24 次，端到端中位数 560.159 → 563.208 ms。见[数值验收](NUMERICAL_VALIDATION.md)、[交叉计时](PERFORMANCE.md)和[诊断工具](PROFILING.md)。

## SM89 双路 SwiGLU（2026-12-22）

c4169e9 为已验证的 RTX 4080 SUPER RF 路径加入 3000 和 1500 行边块调度。可设 IRO_CUDA_SM89_SWIGLU_EDGES=0 恢复原内核。以 6a2b94e 为对照，生产图诊断中 3000 行累计 83.341 → 79.292 ms，两种尺寸合计 126.010 → 121.005 ms。正式 long 正反两轮每版共 40 个热请求，采样中位数 406.998 → 400.652 ms，端到端 551.007 → 543.950 ms。最快 536.453 ms，未达到 500 ms。BF16、fp16_acc32/off、40 步、48 kHz。23 项同噪声复验通过。见[分形状诊断](PROFILING.md)、[微测](OPTIMIZATION.md)、[交叉实测](PERFORMANCE.md)和[数值复验](NUMERICAL_VALIDATION.md)。

## RTX 4080 SUPER 长句采样（2026-12-22）

6a2b94e 调整 1500 和 3000 行联合 QKV 及下投影的网格顺序。范围限第四轮验证的设备和 RF 路径，可用 IRO_CUDA_SM89_PANELS=0 恢复。固定解锁后的 ad8c251 与候选，BF16、40 步、48 kHz、fp16_acc32/off。long 正向每版 10 次总计中位数 545.452 → 545.317 ms，反向每版 30 次 553.053 → 549.937 ms。未达到 500 ms。23 组同噪声、4149 个检查点、回收和接缝通过。见[生产图热点](PROFILING.md)、[交叉测量](PERFORMANCE.md)和[验收](NUMERICAL_VALIDATION.md)。后续优先检查 3000 行双路 SwiGLU，避免重复已测的循环展开及网格分组。

## RTX 4080 SUPER 解码优化（2026-12-22）

从 c121d27 在本地 codex/sm89-decoder-fp16 开发。b0857a0 增加显式 FP16_ACC32，8636fa1 扩展数值回放，ad8c251 在 BF16 主模型、SM89 RTX 4080 SUPER、cuBLASLt 130501 且布局检查通过时默认选择 fp16_acc32/off。编码器精度不变。高速采样仍需 IRO_CUDA_SM89_RF=1，独立包使用 start-cuda-sm89.cmd。显式 --decoder-math tf32 和 --decoder-math fp32 可切回对照。

本次解锁后重新进行 [A/B/B/A 测量](PERFORMANCE.md)，long 60 秒解码 203.786 → 148.258 ms，总耗时 617.799 → 573.813 ms。见[卷积消融](OPTIMIZATION.md)、[逐层、接缝、回收与试听](NUMERICAL_VALIDATION.md)。CUDA 独立包默认冒烟及 RF 模式 API 16 项作业通过。未复测其他 Ada 卡、物理 SM120 和 Vulkan 实卡，未重新生成跨卡 Golden。严格 FP32 短句不同分块的 1 LSB 差异仍保留。

独立 CUDA ZIP 逐项复读校验 86 个文件。SHA256 为 `4ABA3A90A94BA354ED9BD0CF766721F9C70FABC6563B1AB58723E94138117AC0`。包内主程序 SHA256 为 `7AF0E71F68CFA99BA3D77D01D0560AFA3ED9A67D3D285D4DA6B82AB5A64B0838`，与交叉计时 B 仅 PE 时间戳和校验和字段共 4 字节不同。打包后再次通过 CUDA 冒烟、16 项 API、服务退出与 IPC 检查。格式、离线 Clippy、模型检查和双端构建通过。

## RTX 4080 SUPER 第四轮（2026-12-22）

从 main 的 f44ae9f 新建本地 codex/cuda-sm89-r4 分支。以原第三轮高速程序 lt1 对比本轮 35904c3。RTX 4080 SUPER，SM 8.9，驱动 621.14，CUDA 13.3，cuBLASLt 130501，Rust stable 1.97 x64 GNU。保留原始 Python、模型、历史产物和 Cargo.lock。新结果放在独立目录。第四轮共 14 个提交，已通过 codex/cuda-sm89-r4（0ba574b）合入 main，默认调度保持不变。

- 正式 long 使用 60 秒、40 步、48 kHz、BF16、FP32 解码存储和累加、codec_math=tf32、decoder_tf32_scope=all。每版两组各预热 2 次、测 12 次，A/B/B/A。总中位数 1010.863→836.140 ms，采样 683.394→611.652 ms，解码 327.981→224.515 ms，最大值 861.241 ms。低于 1000 和 900 ms，仍未到 800 ms，采样未到 600 ms。1 秒尾延迟和初始化未改善。详见[完整矩阵](PERFORMANCE.md)。
- 2c2e554、ed3b630 实现 TF32 残差与单声道输出、七点及点卷积、前两级转置卷积重排。a9b3201 按本机重新校准投影，f794760 处理双分支投影、前缀复用及注意力，6f35abe 改单分支残差投影分块。854b8c3、015a8e7 和 35904c3 修正条件掩码、参考编码和 128 token 归约。ddfc44f、ace93e3 补充回放和边界检查，3f34d98 归档结果。见[消融](OPTIMIZATION.md)和[生产图](PROFILING.md)。
- [同噪声回放](NUMERICAL_VALIDATION.md)共 30 项，5308 个编码和采样检查点与本机 PyTorch 2.10.0+cu128 逐位相同。无参考 long 的 FP32 音频与 WAV 和原第三轮一致。参考克隆和部分条件的输出有意修正，原始阈值未变。跨 SM120 的 long WAV 余弦仍约 0.96041，未达 0.995。本机未重跑物理 SM120 和 Vulkan 全矩阵。未覆盖所有声音长度、条件组合、库版本或其他 Ada 型号。
- 格式、离线 Clippy、模型核验、CUDA 实卡测试及接缝回归通过。TF32 的额外分块 1024、2048 在 50、120、121、208、449、1500 帧的最大误差为零。21 次原序列和追加 12 次长短交替的独立回放各发生 117 次回收，开关前后每次 FP32、WAV SHA256 均相同。
- 仍需显式设 `IRO_CUDA_SM89_RF=1` 或用 CUDA 包内的 `start-cuda-sm89.cmd`。RF 打开时另设 `IRO_CUDA_SM89_R4=0` 可回到第三轮。清除 RF 或设为 0 恢复原默认 GPU 路径。设备、库和各算子限制见 [CUDA 说明](crates/cuda/README.md)。打包时不含模型、声音、追踪或本地配置覆盖。使用原模型目录设置 IRODORI_MODELS。

### 独立包验收

独立 CUDA 包由 a39f084 收录的脚本构建。ZIP 的 83 个条目逐一校验 SHA256，通过四个 x64 文件的依赖检查。ZIP SHA256 为 `7C1607D6E3440F3E488CADA5ED5F8C28AD6201B57434D427A19C0FC772BDD429`。默认和 RF 两种模式分别在仅有 Windows 系统目录的子进程 PATH 中完成真实合成、16 个服务任务、15 项 HTTP 矩阵、WebSocket 取消和超限、监控 IPC 与退出。开发侧另用 websockets 15.0.1，运行包不依赖该模块。未手动操作监控窗口。

发行包另做 long 交叉测量，每版 20 次，第三轮中位数 1017.904 ms，独立包 848.813 ms，P95 877.795 ms，最大值 883.030 ms。带参考声音的 1312 次顺序哈希、独立初始噪声、严格解码及开关回退的结果见[开关对照](NUMERICAL_VALIDATION.md)。后续优先检查双路 SwiGLU 和联合 QKV 的寄存器与访存开销，扩展参考长度、条件组合和不同 Ada 设备验证。保留跨代失败项。

### 开发复现

开发机需配置 CUDA_PATH、CUDA 13.3 的库搜索路径、glslangValidator 和 IRODORI_MODELS。将基线和候选程序分别冻结到独立目录。下列 $Tag 和 $Out 每次使用新值。$Voice 指向既有的参考 WAV，$Noise 为 long 的原始噪声，$Prev 为已含参考编码修正的 6f35abe。数值、性能、实卡回归和冒烟依次运行，不可重叠。Golden 与 SDPA 的完整命令见[开发验证](tools/golden/README.md)。

```powershell
cargo fmt --all -- --check
cargo-clippy clippy --workspace --all-targets --offline -- -D warnings
./scripts/test.ps1 -CheckModels
./scripts/test.ps1 -Backend cuda -GPU
./scripts/build.ps1 -Backend cuda -ReleaseId $Tag -Zip
$Pkg="dist/$Tag/irodori-cuda"
$Exe="$Pkg/irodori.exe"
./benchmarks/sm89-r4.ps1 -Base $Base -Exe $Exe -Out "$Out/formal" -Runs 12
./benchmarks/check-long.ps1 -Base $Prev -Exe $Exe -Backend cuda -Voice $Voice -Noise $Noise -DecoderMath tf32 -Sm89RF -Out "$Out/ordered"
$env:IRO_CUDA_SM89_RF='1'
./benchmarks/check-reuse.ps1 -Backend cuda -Exe $Exe -Out "$Out/reuse" -DecoderMath tf32
Remove-Item Env:IRO_CUDA_SM89_RF
./tools/smoke-package.ps1 -Backend cuda -ReleaseId $Tag -Models $env:IRODORI_MODELS -OutputDirectory "$Out/smoke" -Sm89RF -DecoderMath tf32
python -B tools/api/smoke.py --backend cuda --exe $Exe --models $env:IRODORI_MODELS --decoder-math tf32 --matrix --source $Voice --sm89-rf --out "$Out/api"
```

旧阶段的硬件、策略与结果按原日期保留。

## TF32 自动选择发行版（2026-12-17）

代码 `01420b1`，构建标识 `phase2-tf32-win64`。先看[自动选择实测](benchmarks/phase2-tf32-auto.csv)、[九项模式切换](benchmarks/phase2-tf32-switch.csv)、[HTTP](benchmarks/phase2-tf32-http.csv)和[分层回归](benchmarks/phase2-tf32-checks.csv)。`8b45d69` 已记录验收，`52939af` 切换自动模式，`01420b1` 让显式严格模式跳过 TF32 初始化。前一发行包和失败数据均保留。未在 AMD 实机或物理 6 GiB GPU 上验收。后续可研究参考编码舍入、FP32 主模型扩大 TF32 范围、冷启动与首请求耗时。

## 早期严格 FP32 发行版（2026-12-17）

Windows x64 三种包冻结在 `9109bdc`。双端 [60 秒复测](benchmarks/phase2-release.csv) 分别为 1766.333 和 2992.453 ms。新增长度递增时的空闲显存回收，变长预留峰值约 2373 / 2371 MiB。已复核 [HTTP](benchmarks/phase2-release-http.csv) 和[长句同噪声回放](benchmarks/phase2-release-numerics.csv)。后续开发提交包括可选 SM120 原生镜像、权重归一化和前缀逐层取证，均不计入上述发行包成绩。继续工作时，优先核对参考语音编码器的前几层舍入、前缀注意力与严格 FP32 解码耗时，保留失败记录。

从标签 phase2-base-71b3ee8 继续。15f7524 是第二阶段完整性能矩阵的冻结版本。CUDA 3362.029 → 1768.822 ms，Vulkan 8574.555 → 2864.629 ms。三句不再跨时长边界，双端 177 帧同噪声的最终潜变量均已对齐。额外 BF16 的标签和续写问题已定位，按设备保留经过验证的舍入路径。详细版本、实验开关和已知误差见[实验表](OPTIMIZATION.md)、[误差链](NUMERICAL_VALIDATION.md)和[瓶颈分析](PROFILING.md)。

尚需缩短 CUDA 的 FP32 解码时间，扩大长矩阵和不同条件的同噪声覆盖，并在其他硬件上验证。Vulkan 实测过本机 NVIDIA 和 Intel，AMD 暂无实卡。6 GiB 为软件预算，机器物理显存为 16 GiB。以下保留第一阶段开发记录。

截至 2026-12-17，本地 main 已实现 CUDA 与 Vulkan 两条原生生成路径。发行目录 dist/irodori-both 可从当前工作区直接启动，另外两个单后端目录可通过 --models 指向原始模型。Git 与压缩包均不含权重。当前没有配置远程仓库。启动与重建见 [README](README.md)。

## 已验证的阶段

| 阶段 | 关键提交 | 实现和实测 |
|---|---|---|
| M0 | afe1bc5 | 检查本机工具链、只读参考源码与权重，建工作区，测试末端裁剪覆盖 |
| M1 | 7b7523a、2f91bbe | mmap、原始 tokenizer、SafeTensors 和 PyTorch ZIP，核对 1027 + 317 个张量和文件 SHA-256 |
| M2 | 10d25e8 | 两个 GPU 后端的初始化、基础算子及真实设备对照，另测 Intel 核显 |
| M3 | d0b4e65 | 文本、参考音频和条件编码，PCM16 与参考音频预处理对照 |
| M4–M5 | 6fe6c02 | CUDA 时长预测、40 步 RF、DACVAE、日文语音，逐层误差见后续结果 |
| M6 | 99997b6 | Vulkan 完整生成和采样指令重放，RTX 与 Intel 均有真实 WAV |
| M7 | 5986f00、fd32136、f0a7d1b | CLI、队列、HTTP、分句 WAV/PCM、NDJSON、WebSocket，服务各通过 16 个作业与 15 项追加请求 |
| M8 | a82812b、c524f39、639d881、5f1fa61 | 图内舍入、分相卷积、调制表、BF16 协作矩阵、逐词元上传。优化后 20 组回放的 WAV 哈希与优化前一致 |
| M9 | a0a8d26、66ecead、f2b7682 | 双层精确裁剪、1500 帧边界回归，三程序各完成 10 次 60 秒和 100 次混合请求，预算 6144 MiB，未测真实 8 GB 卡 |
| M10 | fd32136、b2d15a8、f0a7d1b | Windows x64 三种 Release、PE 依赖检查、隔离 PATH 合成及开发验证脚本。重点兼容原项目常用接口 |

## 回归入口

- 运行 ./scripts/test.ps1 -CheckModels 验证普通测试及实际权重，另用 -GPU 运行设备测试。真实输入的测试标有 ignored，默认 cargo test 不包含这些结果。测试脚本、环境和协作规范见 [AGENTS.md](AGENTS.md)。
- [accuracy.csv](benchmarks/accuracy.csv) 汇总 20 项逐层比较的 4630 对数据。全部通过各自工程阈值，覆盖 UTF-8 日文、标签删除、声线、风格、续写、参考编码、时长、独立及轮流 CFG、sway、rescale、部分层 KV 缩放。9 组为 FP32，每端仅一组 BF16，不能由此推定所有文本或说话人的主观音质。
- [replay.csv](benchmarks/replay.csv) 核对优化前后相同噪声和参数的 WAV，两个后端各 10 项 SHA-256 相同。快速重放只覆盖最终文件。性能和误差细节见 [PERFORMANCE.md](PERFORMANCE.md)。
- 本机试听文件在 artifacts/listen，使用 python、cuda、vulkan 前缀，bf16 是「こんにちは」，continuation 是「今日はいい天気ですね。」。另有 intel-bf16.wav。目录与 Golden 数据不入库。
- ./tools/smoke-package.ps1 -Backend all -Models ./models 清理子进程 PATH 后检查三包，默认双端还可不传 -Models 使用包内模型。用参考项目的 Python 运行 tools/api/smoke.py --backend cuda --matrix 或 --backend vulkan --matrix 测本机私有端口，Python 仅用于开发期请求和检查。

## 三句补充测试

短句套件外另有 7.08 秒三句回归未满足相同报警阈值。参看 [passage.csv](benchmarks/passage.csv) 和性能记录。应继续排查多句时长预测跨舍入点、采样累积误差和 DACVAE 对细小扰动的敏感性。不要把短句通过率外推到整套模型。试听文件后缀 natural 表示自动时长，aligned 为固定 177 帧并加载对应 Python 初始噪声的 BF16 对照，ieee 为相同帧数下的 FP32 对照。

## 限制及继续工作

1. 本机 Rust 比实时快，但 RTX 的 60 秒耗时仍高于本机 Python。优先改进联合注意力和 FP32 卷积。实验 Flash 不默认启用。当前未采用 cuDNN，也未对不同机器做离线算子调优。图在一个请求的相同分支间复用。跨请求复用的是权重、部分条件、时间特征与显存池。
2. 未在 AMD 或实体 8 GB 显卡验证。Intel 仅验证 2 秒端到端与算子，通用 FP32 运算路径耗时显著。设备显存压力、驱动分配器以及操作系统保留量不能仅由应用计数推断。尚需更多设备、真人参考及长句主观听审。
3. 服务默认本机使用，支持 WAV、PCM 与原项目部分兼容接口。尚无所有压缩输出格式、远程参考、LoRA、独立声纹、全部配置项或多候选。流式粒度为短语，取消需等待当前段完成。变速与 FFmpeg 实现不同。参考录音限制在 120 秒以内。
4. 上线前在目标驱动中复测设备、隔离启动及长句。老驱动可能无法加载 PTX 9.3。Vulkan 仅在具备要求的设备上使用协作矩阵，其他设备走 GPU 着色器。非 Windows 尚未做发行测试。

## 发行后诊断的恢复点

发行源码标签 phase2-win64-9109bdc，打包脚本需包含 4264258 的变量名修复。核验见 [包哈希](benchmarks/phase2-package.csv) 和 [32 项重跑](benchmarks/phase2-release-regression.csv)。发行产物未包含 e2e0689 的参考编码器实验。该实验在 Vulkan 无注入续写上已对齐最终潜变量，见 [逐项记录](benchmarks/phase2-encoder.csv)。请勿将实验开关统一设为默认，CUDA 续写存在单独的投影舍入问题。

### 发行包校验

构建标识 phase2-tf32-win64，详见[文件大小与校验值](benchmarks/phase2-package-tf32.csv)和[长句运行传感器](benchmarks/phase2-win64-sensors.csv)。三包分别核对 70、68、64 个文件，未带权重。打包重新链接后双端 EXE SHA 与计时构建不同，Rust 与内核源码均为 01420b1。重新运行三包四条合成路径和双端包九项模式验证，结果与计时构建一致。60 秒计时和 HTTP 矩阵取自打包前同源码构建。

## tui 分支监控验证（2026-12-17）

57cf3d4 的服务及监控程序已在 Windows x64 双端 release 包验证。新增 GET /monitor，独立进程不加载模型。格式、工作区 Clippy、CheckModels、双端实卡便携包合成、双端 API smoke（各 16 个任务）和 ZIP 71 项 SHA256 通过。伪终端 116×34 验证总览、历史、设备、暂停及退出。未验证其他平台发行包。

RTX 5080 Laptop，CUDA BF16，codec_math=tf32，decoder_tf32_scope=all，48 kHz，40 步，Hello world，固定 2 秒，seed 42，不剪尾。回环 HTTP 串行完整读取 WAV，预热 4 次后依次关闭监控 40 次、开启默认轮询 80 次、关闭 40 次，三组端到端中位耗时 208.39 / 208.41 / 209.55 ms。监控工作集空闲 7.10 MiB、活跃 7.23 MiB。单次短测只能排查明显退化，未测旧版服务对照及 Vulkan 轮询开销。

## tui 单窗口启动（2026-12-17）

9afbd55 的 start 脚本通过 irodori-monitor --launch -- --backend 启动服务。子进程 serve --monitor-ipc 从标准输入读取逐行 JSON 游标，从标准输出返回状态。管道 EOF 请求正常退出，退出码 75 请求监控重启子进程。Windows 使用 CREATE_NO_WINDOW，stderr 由监控单独读取。实测三个 Windows 脚本带自定义端口及模型目录，完成 HTTP 合成、IPC 状态更新和 Q 退出，auto 另测本地重启。Linux 脚本已更新，尚未实机测试。

## Vulkan 采样优化（2026-12-17）

从 1d1d013 恢复。21331d0 采用四子组协作矩阵和 K8 注意力共享内存补齐。d07c154 将三路引导的 MLP 分成两段，在已有工作区内覆盖 4500 行。1f9c583 增加图管线统计。RTX 5080 Laptop，long 60 秒，40 步，BF16，codec_math=fp32，decoder_tf32_scope=off，3+10 次中位从 2989.32 降至 2038.79 ms，严格 CUDA 1843.82 ms。外部同噪声带参考的长句 4085.42 → 2543.95 ms。详见[性能表](PERFORMANCE.md)和[分层结果](NUMERICAL_VALIDATION.md)。

双端 32 项原阈值回归、40 组接缝、三句时长、14 组 Vulkan 生产哈希通过。短句未证明稳定改善。当前优先复查小矩阵分段归约、图中间复制和严格 FP32 残差卷积。仅在已验证的 PCI 设备启用宽管线，其他厂商与系统仍需实测。新采样未改变 CUDA 的 TF32 默认行为。所有改动仅本地提交。

收尾验证使用 1f9c583 的推理源码。格式检查、工作区严格 Clippy、CheckModels、双端构建及实卡测试通过。check-reuse 两端各 9 次，CUDA / Vulkan 最终累计淘汰 3 / 51，两种波形哈希均与禁用回收时相同。九项解码模式、双端 API 各 16 项协议任务、15 项请求矩阵和 IPC 退出通过。Windows 双端 ZIP 校验 75 个条目及 SHA256，独立 PATH 冒烟通过。打包重新链接后的 EXE 哈希不同于性能测量时的冻结程序，双端冒烟 WAV 均与冻结程序模式测试的对应输出一致。此次未重发单后端安装包。

## 短句 RF 和严格 FP32 卷积（2026-12-17）

从 59b6697 继续。35ecd7a、f2fe7b8 优化七点卷积、残差点卷积与上采样，e4b5abf 加入短矩阵管线、联合注意力选择和分组调制，90c3501 增加交错短句测试。只做本地提交。原始日志保留在 artifacts/v4，独立双端包标识 v4base、v4final。

- [逐请求数据](benchmarks/vulkan-short.csv)及[性能口径](PERFORMANCE.md)。1–5 秒变长连续请求相对 59b6697 分别加速 1.33、1.27、1.65、1.29、1.31 倍。60 秒 1966.28 ms，相对同轮 1d1d013 加速 1.52 倍，未达 2 倍。长句热态 RF 没有变快，严格解码降低约 11%。对照 CUDA 显式指定 --decoder-math fp32，未影响 CUDA 自动 TF32 默认值。
- fmt、严格 Clippy、模型检查、双端 Release、GPU 与接缝通过。Vulkan 的生产双哈希 14 组、回收对照 9 组、基础与扩展 Golden 15 项、长句、三句和自动时长通过，已对照抽听。[误差及边界](NUMERICAL_VALIDATION.md)保留 BF16 标签接近阈值的情况。双端 ZIP 75 项校验、独立 PATH 合成、两端 API 各 16 个协议任务、请求矩阵与 IPC 退出通过。
- 仍需攻克短句 RF 固定开销和长句矩阵吞吐。短图按整缓冲分析已接近依赖所允许的最少屏障，需要减少中间结果和依赖本身。优先研究共享同一输入的多投影调度、门控和输出打包合并。双缓冲、K16 重排及四次展开的筛选见[试验记录](OPTIMIZATION.md)。没有取得 SM、缓存或有效带宽硬件计数，不宣称达到上限。

## 可选 Vulkan VAE 混合精度（2026-12-17）

daabfed 实现半精度乘法、单精度累加，512bba4 增加模式校验和脚本支持。双端包 vae5final，原始记录在 artifacts/vae5。Vulkan 默认仍为严格 FP32。显式启用 --backend vulkan --dtype bf16 --decoder-math fp16_acc32，仅在验证过的参考调度设备上可用。

- RTX 5080 Laptop 60 秒 long，解码 602.78 → 250.90 ms，同机 CUDA TF32 为 363.98 ms。整段 1942.00 → 1601.62 ms，CUDA 为 1506.17 ms。1–2 秒端到端未测得收益。主要差距仍在 RF。见[分档数据](benchmarks/vae5-performance.csv)。
- 格式、Clippy、模型检查、双端构建、GPU、严格与实验模式接缝、Golden、三句、生产回放、试听及复用通过。严格模式 14 组输出与 b92c32e 双哈希相同。双端 ZIP 75 项校验、默认模式独立 PATH 冒烟、混合模式 API 16 项协议任务、请求矩阵和 IPC 通过。见[逐层误差](benchmarks/vae5-layers.csv)和[生产音频](benchmarks/vae5-audio.csv)。
- 保留严格模式用于对照。尚未验证其他显卡、其他驱动或 FP32 主模型的混合解码，不自动推广。

## 可选 CUDA VAE 混合解码（2026-12-17）

462881c 实现 SM 12.0 的固定 cuBLASLt HMMA 算法、卷积打包与激活融合，943c70a 扩展验证工具。运行参数 --backend cuda --dtype bf16 --decoder-math fp16_acc32，TF32 范围 off。默认 CUDA auto 仍按能力选择 TF32，Vulkan auto 仍为严格 FP32。双端开发包 vae6final，原始数据在 artifacts/vae6 和 golden/vae6-*，未发布。

- RTX 5080 Laptop 带参考 60 秒同噪声，对 TF32 两轮解码加速 1.32–1.35 倍，总耗时下降 1.1%–2.4%。Vulkan 混合解码仍更快。见[分档记录](benchmarks/vae6-performance.csv)和[倒序复测](benchmarks/vae6-reverse.csv)。
- 格式、Clippy、模型检查、双端 Release、GPU、双端接缝、Golden、三句、续写、生产回放、回收、API 和抽听完成。见[逐层记录](benchmarks/vae6-layers.csv)和[音频对照](benchmarks/vae6-audio.csv)。后续优先考察七点卷积读写及带参考的 RF 耗时。
- 额外带参考的 60 秒跨端检查在 RF 阶段超出 0.10 警戒线，两端严格模式也存在。固定同一潜变量后两端混合解码 SNR 68.27 dB。详见 NUMERICAL_VALIDATION.md。

## 双端默认混合解码（e9579c1）

本条更新前述历史默认策略。用户已授权 CUDA 和 Vulkan 在 BF16 主模型下按能力默认使用 fp16_acc32。保持 model.decoder_math 为 auto 即可。显式要求严格解码请传 --decoder-math fp32。CUDA 混合不可用时优先 TF32，Vulkan 混合不可用时选 FP32。旧配置和 CUDA 环境变量的显式覆盖继续生效。

双端开发包 vae7auto，实卡 RTX 5080 Laptop。格式、Clippy、模型、GPU、双端混合接缝、独立 PATH、API、回收和默认模式 Golden 回放通过。见[选择矩阵](benchmarks/vae7-modes.csv)。此轮只改变选择策略，没有重新计时。

## RF8 默认 CUDA 采样优化（2577e08）

SM120 BF16 打包投影覆盖短句和带参考的三分支 60 秒输入，复用 MLP 缓冲区，长查询使用 matrix_k8。保留双端默认混合解码、严格精度选项和现有 API。双端开发包 rf8final 在 RTX 5080 Laptop 上测得带参考 60 秒 CUDA RF 1520.65 ms，旧 CUDA 1810.43 ms，Vulkan 1885.23 ms。七组暖请求 CUDA 的 RF 与总耗时均低于 Vulkan。冷启动未见稳定改善，见[完整对照](benchmarks/rf8-performance.csv)。

格式、严格 Clippy、模型、双端构建、双端 GPU 算子与接缝、CUDA API 和生产回放通过。CUDA 12 组连续请求双哈希与旧版相同。c9f8fb7 将回收检查从 9 次扩展至 21 次，保留原序列前缀和原回收阈值。详见[数值验收](NUMERICAL_VALIDATION.md)。

## Intel Raptor Lake 核显（5f85438）

设备 1 的通用 Vulkan 路径新增分块 BF16 投影和按通道转置的七点卷积。2、10、60 秒热态耗时为 7.10、30.56、237.94 秒，相对 c770d31 提速 2.46、2.25、1.90 倍。详见[实测、复现与数值限制](benchmarks/intel-xe.md)及[完整计时和内存表](benchmarks/intel-xe.csv)。续写和三句的生产 WAV 与旧版相同，但相对 Python 仍超限。未启用原生 FP16 实验。

## Intel 核显长句（6365667）

双行注意力和 RF 向量读取将 60 秒热态降至 210.43 秒，相对 c770d31 提速 2.14 倍。10 和 60 秒的同噪声追踪与生产 WAV 在本机新旧调度之间逐位一致，60 秒与 Python Golden 的差异仍超限。详见[算子剖析、试听和回归](benchmarks/intel-long.md)及[三版本计时与内存](benchmarks/intel-long.csv)。

## CUDA 采样图（5d3c4ed）

合并 AdaLN 与投影打包，分析跨组读写以省去无用副本，并直接从 BF16 下投影计算门控残差。RTX 5080 Laptop 带参考 60 秒热态总耗时由 1790.40 降至 1768.97 ms，短句有升有降。详见[复测和限制](PERFORMANCE.md)、[逐轮数据](benchmarks/cuda-rf9.csv)及[数值回归](NUMERICAL_VALIDATION.md)。8 个生产 WAV 与 RF8 相同，21 次变长请求的回收回归通过。

## CUDA 短句（85a3376）

合并短句 CFG 分支的注意力和条件打包，调整短矩阵分块并提前录制热态采样图。带参考的 1–5 秒热态总耗时相对 9ab16f5 降低 5.77%–9.41%，相对 9c0c86f 的各档也有改善。60 秒相对 9ab16f5 增加 0.09%。见[交替复测](PERFORMANCE.md)、[调优记录](OPTIMIZATION.md)和[同噪声及生产回放验收](NUMERICAL_VALIDATION.md)。

## 短投影融合（5510f79）

CUDA 仅融合至 384 行，减少 GPU 启动，端到端提升尚不稳定。Vulkan 通过独立管线融合单个 32 行块，带参考 1 秒请求从 187.93 降至 184.66 ms。两端各 13 个生产请求与 8b1d249 的双哈希相同。见[筛选和复测](PERFORMANCE.md)、[图调度](PROFILING.md)与[数值验收](NUMERICAL_VALIDATION.md)。

## RF12 长短句热点优化（741adb5）

CUDA 短句使用矩阵加载，长句切换两种行数的 MLP 下投影。Vulkan 仅对六段下投影并行。RTX 5080 Laptop 带参考 4、5 秒 Vulkan 热态耗时分别降低 8.76%、6.18%，CUDA 1–5 秒降低 0.75%–1.74%。60 秒两端尚无稳定端到端收益。见[热点占比](PROFILING.md)、[筛选过程](OPTIMIZATION.md)、[两组交替实测](PERFORMANCE.md)及[逐层、接缝与生产回放](NUMERICAL_VALIDATION.md)。

## RF13 Vulkan 图内定位与优化（8bde6b6）

新增 Vulkan 图回放逐节点计时和调度数量校验。RTX 5080 Laptop 带参考 BF16、40 步、48 kHz 实测，投影调度的同进程开关对照中，4、5 秒端到端中位耗时降低 2.80%、2.11%。单独切换注意力的原生 BF16 打包及窗口判断后，60 秒 long 从 2150.38 降到 2116.02 ms。详见[热点](PROFILING.md)、[选择依据](OPTIMIZATION.md)、[交替复测](PERFORMANCE.md)与[回归](NUMERICAL_VALIDATION.md)。

## RF14 Vulkan 权重布局与长句键值（203d291）

RTX 5080 Laptop，BF16、40 步、48 kHz。分块方阵与门控在 1、2、3 秒独立进程中位耗时分别降低 4.37%、5.72%、10.28%，同进程四路交替降低 16.61%、17.51%、19.45%。60 秒 long 的 K/V 提前打包分别降低 1.15%、1.42%。双布局同时驻留多占 403.125 MiB，首次切换有额外上传。已核对 13 组生产双哈希、8 份 WAV、20 组接缝与 26 次回收对照。见[图内定位](PROFILING.md)、[实验与限制](PERFORMANCE.md)、[逐位回归](NUMERICAL_VALIDATION.md)。

## RF15 CUDA 图融合（960a19a）

RTX 5080 Laptop，BF16，40 步，48 kHz，带参考。3 秒图内矩阵乘与归约约占 83%，60 秒以矩阵乘和注意力为主。保持原有 GEMM 调度，复用可安全覆盖的投影与注意力缓冲区。长句图节点减少 2172 个，端到端中位数从 1688.72 降至 1658.52 ms，降低 1.79%。1–5 秒差异均不足 1 ms。13 组生产双哈希、8 份 WAV、逐层、20 组接缝及 21 组回收对照通过。详见[图内复测](PROFILING.md)、[筛选](OPTIMIZATION.md)、[正式计时](PERFORMANCE.md)和[验证](NUMERICAL_VALIDATION.md)。

## RF16 SM120 BF16 GEMM 与 K8 注意力（5a1a2a0）

RTX 5080 Laptop，BF16，40 步，48 kHz。50 和 150 行的零工作区投影使带参考 2 秒请求中位耗时从 96.32 降到 92.09 ms，降低 4.40%。60 秒 long 用同一程序切换按头键值和三缓冲，耗时降低 0.41%，差异小于轮间波动。其余短句变化小于 1 ms。13 组生产双哈希、8 份 WAV、同噪声逐层、20 组接缝和 21 组回收对照均通过。详见[调度开关](ARCHITECTURE.md)、[筛选](OPTIMIZATION.md)、[图内诊断](PROFILING.md)、[交替计时](PERFORMANCE.md)和[数值验收](NUMERICAL_VALIDATION.md)。

## RF17 · SM120 长句融合（0e8f0ae、7d0f0d9）

三名子任务分别验证双投影、单投影和数值对照。RTX 5080 Laptop，BF16，40 步，48 kHz。1500 行融合两个投影与 SwiGLU，4500 行保留门投影并融合上投影与激活。其他行数不变。设置 IRO_CUDA_FUSED_SWIGLU=0 可关闭。60 秒长句热态中位耗时较 RF16 降低 2.37%，同一内嵌 PTX 程序开关对照降低 2.08%。13 组生产双哈希和 8 份 WAV 匹配，接缝、逐层和回收检查通过。详见 [性能](PERFORMANCE.md)、[原始计时](benchmarks/rf17.csv)、[内核筛选](OPTIMIZATION.md)、[图内占比](PROFILING.md)、[精度](NUMERICAL_VALIDATION.md)。

## RF18 · CUDA 短句投影与混合解码（5e35266、3b494a8、e0aba65）

RTX 5080 Laptop，BF16、40 步、48 kHz，codec_math=fp16_acc32，decoder_tf32_scope=off。合并短句投影的分段归约，集中读取门控，直接计算解码器的七点滑窗和后续激活。相对 RF17，带参考 1 秒和 3 秒的热态中位总耗时分别下降 10.68%、11.03%。60 秒 long 解码从 277.03 降至 238.08 ms，端到端从 1729.18 降至 1683.51 ms。长句采样仍由矩阵乘和 K8 注意力主导，未观察到稳定的采样提速。笔记本频率波动及额外 GPU 进程的处理见[正式计时](PERFORMANCE.md)。

CUDA 算子、20 组严格解码接缝、10 组混合解码接缝、13 组生产双哈希、8 份同噪声 WAV 与 21 组回收对照通过。详见[热点](PROFILING.md)、[调度开关](ARCHITECTURE.md)、[内核筛选](OPTIMIZATION.md)和[数值验收](NUMERICAL_VALIDATION.md)。

## RF19 · CUDA 长句 RF 采样（74d9a09、1ffb574、c637e63、217682c）

RTX 5080 Laptop，带参考 60 秒，BF16、40 步、48 kHz，codec_math=fp16_acc32，decoder_tf32_scope=off。共享首层相同输入的四投影与前 1472 个键的 K8 状态，长矩阵共用三段流水，融合部分门控残差写回。相对 RF18，热态采样中位数从 1355.19 到 1324.18 ms（−2.29%），总计从 1584.02 到 1553.10 ms（−1.95%）。两版 1312 次有序追踪、13 组生产双哈希和 21 组跨请求回收对照一致。

复测见[正式计时](PERFORMANCE.md)、[内核筛选](OPTIMIZATION.md)、[热点](PROFILING.md)与[数值验收](NUMERICAL_VALIDATION.md)。三路首层前缀需要完全相同的潜变量输入，详见[调度条件](ARCHITECTURE.md)。普通按头 K8 和四投影仍是两个最大单项。

## RF20 · CUDA 普通 K8 与长矩阵（7eba35f、a9c1a04、be8f79d、d4fd158）

RTX 5080 Laptop，带参考 60 秒，40 步，48 kHz，BF16，codec_math=fp16_acc32，decoder_tf32_scope=off。普通 K8 收紧末块计算范围并使用双缓冲，保留 QK 和 PV 原来的累加次序。两档长矩阵共用重排后的权重读取，融合门和上投影，分组读取残差。与 RF19 交叉运行的 24 次正式测量中，采样中位数从 1330.06 到 1290.58 ms（−2.97%），总耗时从 1560.78 到 1521.79 ms（−2.50%）。

1312 次有序追踪、13 组生产双哈希、8 份回放 WAV 和 21 组回收对照均匹配。详见[正式计时](PERFORMANCE.md)、[图内热点与功耗采集](PROFILING.md)、[乘法吞吐探针](OPTIMIZATION.md)、[内核调度](ARCHITECTURE.md)和[精度验收](NUMERICAL_VALIDATION.md)。

反向再测 24 次，功耗限制在 256 个高负载观测点全部生效，两版时钟中位数同为 2430 MHz。采样 1330.09 → 1288.31 ms（−3.14%），端到端降低 2.69%。明细见[反向复测与功耗限制](PERFORMANCE.md#反向复测与功耗限频)。

## RF21 · Vulkan 短投影与长句采样（2cb403d、f629667、329f2b6、f311da1）

RTX 5080 Laptop，驱动 621.47，主模型 BF16，codec_math=fp16_acc32，decoder_tf32_scope=off，40 步，48 kHz。基线 7d53da1 的长句图中，三类矩阵乘合计 56.93%，注意力 23.56%。重排矩阵分块，调整三分支下投影的行数，验证硬件片段布局后改用寄存器注意力，并把旋转和上下文拼接合入分支。60 秒长句回放调度从 20226 降至 11706，热态总耗时中位数从 2055.07 降至 1787.32 ms，减少 13.03%。

短句优化覆盖激活、门控与下投影布局。混合时长切换时直接在显存中重排已有权重，代价是部分请求组合可能额外常驻约 108 MiB。逐时长性能及反向复测的外部负载变化见[性能记录](PERFORMANCE.md)。接下来应独立测量 100、125 行六段下投影以及 300、375 行三分支投影。长句应优先看门控、联合注意力与方阵。

两版的 1312 次有序张量写入和 13 组生产双哈希匹配。8 个 Golden 音频场景、三句时长、26 组回收检查、30 组解码接缝均通过。详见[数值验收](NUMERICAL_VALIDATION.md)、[筛选过程](OPTIMIZATION.md)、[节点分析](PROFILING.md)及[设备门槛与开关](ARCHITECTURE.md)。

## SM89 首轮 CUDA 优化（27dc11e）

在 RTX 4080 SUPER 上验证了全局注意力 softmax 寄存器缓存、BF16 打包 AdaLN 及短句首步录图。保留既有采样和 TF32 解码策略。1–5 秒热态请求耗时中位数降低 3.48%–6.66%，60 秒 long 变化小于轮次波动，暂按持平处理。见[交叉计时](PERFORMANCE.md)、[逐层与接缝验收](NUMERICAL_VALIDATION.md)和[独立开关](crates/cuda/README.md)。其他计算能力保留原调度。

首轮保留原采样调度。第二轮独立测量长句 QK、PV、softmax 和主投影，第三轮增加可选参考调度。FP16 解码仍限 SM120。

## SM89 第二轮长句（948a025）

RTX 4080 SUPER、cuBLASLt 130501 采用 384 行查询分块和三个形状的 Lt 计划。60 秒 long 总耗时中位数 2515.74 → 2164.11 ms，降低 13.98%。BF16，tf32/all，40 步，48 kHz。第一轮和第二轮默认输出逐位一致。长句 Flash 的两个候选均超限，仅保留实验开关。相对现有 Python 长句 Golden 的差异仍待排查。后续建议先定位两边首次分歧的调度和投影，再评估 Flash。不要直接启用 SM120 整套参考调度。

详见[交叉计时](PERFORMANCE.md)、[投影筛选](OPTIMIZATION.md)、[算子事件](PROFILING.md)、[数值与回放](NUMERICAL_VALIDATION.md)和[设备限制与开关](crates/cuda/README.md)。

## SM89 第三轮长句（6761bf3）

4080 SUPER 的可选 `IRO_CUDA_SM89_RF=1` 将 60 秒 long 的热推理中位数从 2180.22 ms 降到 1077.17 ms。40 步、48 kHz、BF16、解码 tf32/all。本机 Python 的 163 个采样与编码检查点逐位一致。历史 SM120 的 Python WAV 余弦仍为 0.96041，未通过跨卡阈值。默认调度不变。详见 [逐层验收](NUMERICAL_VALIDATION.md)、[计时](PERFORMANCE.md) 和 [开关](crates/cuda/README.md)。

## Vulkan SM89 首轮（d8b5db7）

4080 SUPER 可设置 IRO_VULKAN_SM89_RF=1 启用 BF16 参考调度。long 60 秒、40 步、48 kHz、fp32/off 的热中位数 3203.71 → 1115.27 ms。本机 Python 长句 163 个检查点逐位一致。standard 5 秒和 20 秒仍未通过，保持默认关闭。后续优先排查首步注意力及 MLP，以及 FP32 解码偶发长延迟。见[开关](crates/vulkan/README.md)、[性能](PERFORMANCE.md)与[逐层对照](NUMERICAL_VALIDATION.md)。

## SM89 Vulkan 第二轮（432c5d3）

仍需显式设置 IRO_VULKAN_SM89_RF=1，仅在 4080 SUPER 验证。标准短文本 5、10、20、60 秒与 long 60 秒的 BF16、fp32/off 均对齐本机 Python 全部 163 项。自动解码在 5、20 秒及 long 同样通过。20 秒固定短句有重复和停顿，本机 Python 也存在该现象。接下来应优先调查长尾根因、其余时长以及参考与续写输入，暂不推广到其他设备。

FP32 解码在残差对之间按命令数同步，避免长时间积累命令。长句热测 16 次总中位数 1066.45 ms，解码最大值 1246.39 ms。新版本仍有两次解码超过一秒。详见[精度与试听](NUMERICAL_VALIDATION.md)、[分段顺序](ARCHITECTURE.md)、[长尾与短句计时](PERFORMANCE.md)和[设备开关](crates/vulkan/README.md)。
