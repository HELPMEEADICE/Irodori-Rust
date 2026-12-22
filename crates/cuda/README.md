# CUDA 后端

## SM89 第四轮开关与兼容范围

本轮仍为显式选择。以 `IRO_CUDA_SM89_RF=1` 开启参考调度，在设备名为 NVIDIA GeForce RTX 4080 SUPER、计算能力 8.9、cuBLASLt 版本整数 130501 时启用第四轮。运行时使用 Rust、CUDA 和 cuBLAS。发行包 `start-cuda-sm89.cmd` 仅为本次启动设置 RF。普通 `start-cuda.cmd` 未设置该变量。请在干净进程中选择下表配置，修改后重启服务。

| 选择 | 效果 |
|---|---|
| 不设 `IRO_CUDA_SM89_RF` 或设为 0 | 原默认 CUDA GPU 路径 |
| `IRO_CUDA_SM89_RF=1` 且 `IRO_CUDA_SM89_R4=0` | 第三轮高速路径，含原先的边界误差 |
| `IRO_CUDA_SM89_RF=1` | 适用设备上的第四轮，未支持形状保留已有 GPU 实现 |
| `IRO_CUDA_RF=0` | 关闭 CUDA 参考调度，也影响其他 CUDA 架构 |

诊断开关仅在启动前设置。以下选项取 0 可逐项排除候选。未单独验证的开关组合不可作为正式成绩。

- 在已验证的 Ada BF16 参考调度上，参考音频响度滤波会在支持 FMA 的 x86_64 主机使用硬件融合乘加，并按 FP32 舍入块能量及门限均值。此项影响参考语音及续写。可用 `IRO_LUFS_FMA=0` 诊断非融合滤波。
- `IRO_CUDA_SM89_SWIGLU_EDGES=0` 恢复原双路 SwiGLU。默认在上述第四轮设备上为 3000、1500 行使用较小的尾块，4500 行仍走原内核。保持两路投影及 SiLU 的 BF16 舍入位置。与 `IRO_CUDA_SM89_PANELS` 独立，关闭 `IRO_CUDA_SM89_M3` 会同时排除 3000 行路径。
- `IRO_CUDA_SM89_PANELS=0` 可在上述第四轮设备上恢复原网格。默认对 1500、3000 行长 QKV 和 MLP 下投影按权重面板遍历，未改变权重布局或工作区。见[两轮计时](../../PERFORMANCE.md)。
- `IRO_CUDA_SM89_M3` 控制 3000 行长投影和首层共享，`IRO_CUDA_SM89_RESIDUAL96` 控制 1500 行的 96 行残差投影。
- `IRO_CUDA_SM89_K8` 控制合格长形状的成对 K8 乘加，`IRO_CUDA_SM89_MID_MATRIX` 控制中等序列矩阵注意力。
- `IRO_CUDA_SM89_PROJECTIONS` 控制本机校准的投影调度，`IRO_CUDA_SM89_UP` 单独控制零工作区上投影。
- `IRO_CUDA_SM89_ENCODER` 控制 DACVAE 参考编码器。文本、说话人归约与上下文掩码仍随 R4 调度选择，完整退回请设 `IRO_CUDA_SM89_R4=0`。
- `IRO_CUDA_DECODE` 控制快速解码。独立开关为 `IRO_CUDA_SM89_CONV7`、`IRO_CUDA_SM89_SPLIT_CONV7`、`IRO_CUDA_SM89_CONV1`、`IRO_CUDA_SM89_COL2IM`。只对白名单窗口使用新增 TF32 融合，主干 BF16，解码乘法 TF32，存储与累加 FP32。严格基线显式用 `--decoder-math fp32`。

设备名、库及形状限制只约束本轮优化。原有第三轮 RF 实验选择仍按原规则。例如其他 Ada 型号显式开启 RF 并不表示已通过本轮验收。禁止将断言或单算子结果外推到其他芯片或驱动。实验数据见[第四轮计时](../../benchmarks/sm89-r4-performance.csv)和[逐场景数值](../../benchmarks/sm89-r4-numerics.csv)。

### 第四轮算子回归

先按 [Golden 回放](../../tools/golden/README.md)生成 12 层 Q/K/V 与 cuBLASLt 输入。开发构建需有 NVRTC。在本机按下面顺序串行执行，保持默认算法选择，不要设置 IRO_CUDA_TF32_FIXED。实测 7610 个合成线性投影的普通执行和图回放均与参考 BF16 位模式一致。这些探针覆盖切换区间，不能代替真实模型的逐层对照。

```powershell
$env:IRO_CUDA_SM89_RF='1'
$env:IRO_CUDA_TEST_ADA_REPLAY=(Resolve-Path "$T/sdpa").Path
$env:IRO_CUDA_SM89_FIXTURES=(Resolve-Path "$T/lt").Path
python -B tools/golden/ada_lt.py --log "$T/lt/lt.log" --csv "$T/plans.csv"
foreach($op in 'ada_projection','ada_project96','ada_flash_r4','ada_encoder','ada_norm','ada_decoder'){
    cargo test --release --locked --offline -p iro-cuda --test $op -- --include-ignored --nocapture --test-threads=1
    if($LASTEXITCODE){throw $op}
}
```

使用 cudarc 动态加载 Driver API 与 cuBLAS，在单个私有流上执行。所有卷积、权重归一化、类型转换、采样、噪声生成都由 GPU 完成。模型层保持时间轴在前的连续布局。权重投影使用行主序 X[m,k]、W[n,k]，按列主序 Wᵀ X 交给 cuBLAS。DACVAE 使用 FP32 存储与累加，解码可单独选择乘法精度。

## 解码乘法精度

默认 `--decoder-math auto` 在 SM 12.0 或已验证的 RTX 4080 SUPER（SM89、cuBLASLt 130501）上，BF16 主模型且混合计划可用时优先使用 FP16 乘数与 FP32 累加。其余 SM80 及更新 CUDA 设备沿用 TF32。未选用 FP16 时，旧架构或设置 `NVIDIA_TF32_OVERRIDE=0` 会自动使用严格 FP32，此时显式请求 `--decoder-math tf32` 会报错。`--decoder-math fp32` 保持原严格路径。命令行优先于 `IRO_CUDA_TF32=0/1`，后者优先于配置中的 `model.decoder_math`。

RTX 4080 SUPER（SM89，cuBLASLt 130501）可在 BF16 主模型下显式指定 `--decoder-math fp16_acc32`，无需启用参考采样调度。此时 `codec_math=fp16_acc32`，`decoder_tf32_scope=off`。选择时检查 HMMA 的 FP16 乘数和 FP32 累加标志，并校验算法 21、64×64、32×6、非 split-K 的零工作区计划。上采样、1×1、展开七点卷积写连续 FP32 行，分相七点卷积的输出行距为 7 倍通道数。各实际形状首次创建计划时仍逐项检查。显式请求遇到不兼容的设备或计划将报错。

解码过程中可用 `IRO_CUDA_FUSED_CONV7=0` 对照融合七点卷积与分相 Lt 路径，`IRO_CUDA_RESIDUAL_REUSE=0` 禁用残差缓冲复用，`IRO_CUDA_DECODE=0` 关闭默认紧凑尾块和融合残差。SM89 的这些 FP16 优化仅在解码器切换到该模式时生效。编码器保持原精度。

TF32 解码期内，每次符合范围的 GEMM 单独请求 [cuBLAS 13.3 的 CUBLAS_COMPUTE_32F_FAST_TF32](https://docs.nvidia.com/cuda/archive/13.3.0/cublas/index.html)。库可按形状选择 TF32 乘法，输入、输出及累加保持 FP32。切换时作废旧图，不改句柄全局模式。编码器、RF、Snake、偏置、残差加法及专用末端单声道卷积保留原精度。

|主模型|启用 TF32 时的默认范围|允许使用 TF32 的矩阵乘法|
|---|---|---|
|BF16、FP16|`all`|七点分相卷积、融合残差的 1×1 投影、上采样及普通解码投影|
|FP32|`late`|仅最后两级 192、96 通道残差的七点卷积和 1×1 投影，覆盖融合与展开路径|

FP32 主模型使用 `all` 时，标签、续写及 KV 三项超限。改为 `late` 后通过原门槛。BF16 主模型的 60 秒同噪声测试中，最终潜变量与 Python 逐位一致，PCM SNR 从严格解码的 98.387 dB 变为 66.883 dB。TF32 结果须单列。实卡为 RTX 5080 Laptop，CUDA 13.3。见[数值验收](../../NUMERICAL_VALIDATION.md)和[计时对照](../../PERFORMANCE.md)。

分块宽度至少为 1024 且使用紧凑尾段时，TF32 解码为前两级固定最多 120 个真实输入帧，末块向左取足上下文。后两级在小块上也用七相的 `[tap,channel]` 累加次序，避免跨过 2,097,152 个激活元素时切回 `[channel,tap]`。单独覆盖 `IRO_TF32_WINDOW`、`IRO_COMPACT_TAIL`、`IRO_CUDA_CONV7` 或裁剪第二级会改变验收条件。

以下开关用于诊断，正式对照应清除。

- `IRO_CUDA_TF32_OPS` 在启用 TF32 时覆盖范围。`7` 仅同通道七点卷积，`71` 再加同通道 1×1，`71u` 再加上采样。`late7` 仅最后两级七点卷积，`late96` 仅最后一级七点及 1×1 残差卷积。`late` 和 `all` 与上表含义相同。
- `IRO_CUDA_TF32_FIXED=1` 使用 cuBLASLt 算法 21、64×64、16×6、无 split-K，检查 TF32 乘、FP32 累加和零工作区，最多缓存 256 组形状描述符。设备或库不支持该实现时返回错误。仅固定算法仍可能因卷积布局切换产生接缝偏差，默认使用 cuBLAS。

设置 `IRO_CUDA_EVENTS=shapes` 可检查 `conv7_tf32`、`conv1_tf32`、`gemm_tf32` 调用，它们记录请求类型，不能据此推断 Tensor Core 实际利用率。独立测试 `cargo test --release -p iro-cuda --test conv -- decoder_tf32 --ignored --nocapture` 检查误差、切换后的图和恢复严格路径时的逐位一致性。设置 `IRO_CUDA_PROFILE=1` 可对 96、192、384 通道的长句形状做同步 A/B/B/A 测量。

## 构建和运行

常规构建在开机加载 CUDA 后端时通过 NVRTC 按设备架构编译。发行版可在构建机上提前编译 PTX 并嵌入程序。此时目标机器需要支持生成 PTX 版本的驱动、cuBLAS 和 cuBLASLt 动态库。CUDA 13.3 Windows 版本对应 cublas64_13.dll、cublasLt64_13.dll。常规版本另需 nvrtc64_130_0.dll、nvrtc-builtins64_133.dll。编译器和发行包不依赖 CUDA 头文件、cuDNN 或 PyTorch。

~~~powershell
$env:IRO_CUDA_EMBED_PTX = '1'
cargo build --release --no-default-features --features cuda
cargo test --release -p iro-cuda -- --ignored --nocapture --test-threads=1
~~~

发行版默认只嵌入 PTX。若构建时同时设置 `IRO_CUDA_EMBED_SM120=1` 和 `IRO_CUDA_EMBED_PTX=1`，构建脚本会额外调用 Toolkit 的 ptxas，将同一份 compute_80 PTX 编译为 SM120 原生镜像。仅计算能力 12.0 的设备优先尝试该镜像。编译或加载失败时使用原有 PTX，运行时设置 `IRO_CUDA_CUBIN=0` 可强制走 PTX。其他计算能力不受影响。

原型基于 9109bdc，RTX 5080 Laptop，CUDA 13.3。以同一可执行文件顺序测试 PTX、原生、原生、PTX，每组为两个新进程，组间使用独立的空 `CUDA_CACHE_PATH`。组内首进程的模块加载及内核符号查找依次为 1279.424、3.027、2.664、1309.596 ms，再启动为 5.980、2.841、2.458、5.311 ms。8 次 1 秒 BF16、40 步输出的 FP32 与 PCM16 文件哈希分别一致。该项只说明本项目 CUDA 模块的初始化成本。独立缓存同时影响驱动及库，不能用这组进程总耗时代表日常推理。

测试需要显卡，nvrtc_build 单测总需要 NVRTC。显卡测试建议 SM80 或更新。可设置 IRO_CUDA_TEST_NOISE 指向参考程序使用 seed 42、50 帧、FP32 生成的 noise.f32，进行全量逐位比较。若设置 IRO_CUDA_PROFILE=1，conv 和 projections 测试会额外用长句形状测量一组重复调用的同步平均时间。

## 算子分析

设置 `IRO_CUDA_EVENTS=1` 后，后端在销毁时向 stderr 写出 `CUDA_EVENTS` CSV 和一行 `CUDA_COUNTS`。按同一实例自创建以来的累计 GPU 毫秒降序排列，包含初次上传和预热。设为 `shapes` 可按形状细分，Linear 为 M×N×K，Attention 为查询数×键数×头数，Conv7 为行数×通道×膨胀，Im2col/Col2im 为行数×通道×核宽。默认关闭。正式基准须清除此变量。

- 以同一 CUDA 流上的两枚计时事件包围每次提交，在现有同步点收集结果。最多复用 4096 对，池满或退出时的额外同步计入 profile_syncs。gpu_ms 包含供给不足时的空闲间隔，host_submit_ms 为主机提交 API 耗时，两者可能重叠。不要相加。
- 默认图内不插入事件。Graph/replay 单独测整图重放，capture_host_ms 记录捕获和实例化尝试的主机时间。设置 `IRO_NO_GRAPH=1` 可测 RF 各次调用，但不再包含图优化。两个模式均应单独保存结果。
- kernels 仅计自研内核，blas 计库调用，无法据此知道库内部内核数。二者及 D2D 次数、字节数均按实际重放次数计入，纯捕获不累加。H2D、D2H、D2D 只计明确复制，不代表总显存带宽。stream_syncs 只计后端显式流同步。allocs 含应用缓冲与后端工作区分配次数，workspace_bytes 为后端自管工作区容量，不含 cuBLAS、驱动和事件开销。异常退出或提交失败的记录不可用于结论。

## 精度与优化

- 计算能力 8.9 默认保留原采样时间表和 SGEMM 注意力。设置 `IRO_CUDA_SM89=0` 可同时关闭以下三项优化。开关在创建设备时读取。
  - 无局部窗口且键长不超过 2048 时，softmax 每个线程在寄存器中保留最多 8 个分数及其指数，保持 256 列步长和原 FP32 归约顺序。用 `IRO_CUDA_CACHED_SOFTMAX=0` 恢复分次读写。
  - BF16 主模型使用打包调制表时融合 AdaLN，384 行以内每个线程块处理一行。用 `IRO_CUDA_ADALN=0` 关闭融合。
  - BF16 热态请求在潜变量不超过 256 行、输出投影已缓存且前两步分支一致时允许从首步录图。用 `IRO_CUDA_FIRST_CAPTURE=0` 恢复从后续步骤开始录图。
- 8.9 上核验默认 BF16 解码时给 `benchmarks/check-long.ps1` 传入 `-ExpectedAuto tf32`，校验 `codec_math=tf32`、`decoder_tf32_scope=all`。严格对照用 `-DecoderMath fp32`，校验 `fp32/off`。
- SM120 的 BF16 主模型默认启用参考采样路径，等价于联合启用 `IRO_CUDA_GEMM=bf16text`、`IRO_CUDA_FLASH=k8`、`IRO_CUDA_WELFORD=1`、`IRO_CUDA_GELU=legacy`、`IRO_CUDA_MLP=1`、`IRO_CUDA_JOINT=1`、`IRO_CUDA_ADALN=1` 和共享层的 `IRO_BF16_DT=1`、`IRO_BATCH_CFG=1`、`IRO_CFG_TABLE=1`。设置 `IRO_CUDA_RF=0` 恢复旧的默认采样选择。明确指定任一单项参数时以该项为准，包括设为 0。未指定 GEMM 且无法初始化 cuBLASLt 时回退到原 CUDA 采样路径。
- 打包 MLP 支持 1 至 4500 行。输入临时打包到独立输出的存储区，门控与上投影占用两块工作区，下投影复用上投影位置。4500 行共需 66,240,000 字节。先将 SiLU 舍入到 BF16，再将逐元素乘积舍入为 BF16，直接交给下投影。GPU 回放中复用相同地址。RTX 5080 Laptop 上 1500 和 3000 行独立测试分别由 1.0272、1.9982 ms 降至 0.8650、1.5436 ms，预热 5 次，50 次重放后同步取均值，常规执行和重放输出均逐位相同。

- `IRO_CUDA_FLASH=efficient` 和 `IRO_CUDA_FLASH=k8` 是两个独立的 BF16 注意力对照。前者按 [PyTorch 2.10 Efficient SDPA](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L1102-L1241) 的顺序先将缩放后 QK 乘 log2(e)，再按 64 键一块更新最大值并对差值取 exp2。分母每 32 列独立归约，四个 lane 先按 xor 1 再按 xor 2 求和。分子在 PV 之前将未归一化的指数值转为 BF16。后者还把 QK 和 PV 的每条 m16n8k16 改成顺序两条 m16n8k8，匹配本机 PyTorch 的 [Tensor Core 指令形状](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h)。两者保持 FP32 累加和输出归一化。各自在 SM80 以上 BF16 执行，显式 FP16 沿用原 FP16 Flash 内核。数值对照须以相同设备、库版本、掩码及有效键顺序为准。
- `IRO_CUDA_JOINT=1` 在 SM120 的 BF16 K8 路径中直接读取 CFG 分支对应的 Q、K、V 行，同时对 Q、K 执行 RoPE 并按 BF16 打包。各组上下文沿用原拼接顺序。输出经 BF16 舍入后直接写回该分支，不为行切片和拼接分配 FP32 张量。使用已有工作区，需求为 `(查询行数 + 2 × 键行数) × 1280 × 2` 字节。超出 64 MiB 或需要逐层追踪时仍执行展开路径。独立回归见 [joint.rs](tests/joint.rs)。
- `IRO_CUDA_ADALN=1` 将 1280 维 RMSNorm、仿射变换和 BF16 舍入合在一个内核。使用现有的归约次序，在寄存器中保留原行，省去中间 FP32 张量。需要 SM89 或 SM120、BF16 主模型和直接读取调制表。用 `IRO_CUDA_PROFILE=1` 运行 [adaln.rs](tests/adaln.rs) 时额外比较融合前后的同步耗时。
- `IRO_CUDA_GEMM=bf16out` 仅在 BF16 主模型无偏置投影尝试直接由 cuBLAS 输出 BF16，再由 GPU 展开为 FP32。输入保留在同一个工作区前部以便复用，输出单独占用按 256 字节对齐的后部。cuBLAS 计算类型仍为 CUBLAS_COMPUTE_32F，但算法选择与中间归约可能受输出类型影响。有偏置层保留先加偏置再舍入的顺序。该开关不改变 FP32 DACVAE。
- `IRO_CUDA_GEMM=bf16bias`、`bf16lt`、`bf16ref` 均包含 bf16out 的无偏置投影。对 RF 末端 1280 到 32 维的速度投影，bf16bias 使用 BF16 输出再加偏置。bf16lt 采用 cuBLASLt 默认启发式和偏置尾处理。bf16ref 在 SM120 尝试复现本机 PyTorch 2.10、cuBLAS 12.8 的分段归约和偏置舍入位置。cuBLASLt 只保存一个按行数和设备地址校验的计划，1 MiB 临时空间取自现有工作区。尝试指定算法前用库接口校验支持情况与工作区需求，失败则改用启发式结果。其他架构直接采用启发式。库和 GPU 改变后需要复验。
- `IRO_CUDA_WELFORD=1` 对 BF16 的 768 维文本 LayerNorm 使用与 [ATen](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L122-L229) 相同的四个 warp 合并顺序。逐线程处理连续四个值，再按 512 元素步长继续。向量化读取和显式乘加保留分组的舍入点。
- `IRO_CUDA_GEMM=bf16dit` 继承 bf16ref，并在 SM120 使用实测 DiT 无偏置投影的分段归约配置。`bf16text` 在此基础上还覆盖文本投影。形状区间来自 [probe_dit.py](../../tools/golden/probe_dit.py) 和 [probe_text.py](../../tools/golden/probe_text.py) 的 cuBLASLt 日志。每个已知权重形状只缓存最近一个计划，分段投影至多使用 2 MiB 工作区，和速度投影共用后端已有的临时空间。
- `IRO_CUDA_GELU=legacy` 使用 CUDA 12.8 对应的 FP32 分段误差函数近似，再按 BF16 舍入。仅用于 BF16 GeGLU。以 60 秒文本第 10 层为例，Wi 输出逐位相同，GeGLU 在索引 212315 首次出现 0.0000152587890625 的偏差。第 12 层开始传到残差输出。本机 CUDA 13.3 的 erff 和 12.8 在近似多项式上有差异，BF16 舍入后仍可出现不同的结果。
- SM120 默认启用紧凑解码、融合残差和单声道卷积。`IRO_CUDA_DECODE=0` 恢复旧的默认选择，`IRO_COMPACT_TAIL`、`IRO_RESIDUAL7`、`IRO_MONO7` 可分别设为 0 或 1 覆盖。融合残差适用于 96、192、384 通道且主激活不少于 2097152 个元素。第一、二次 Snake 分别合入七点卷积的输入重排和输出偏置处理，1×1 卷积后再一次性累加偏置与残差，保留 FP32 和原加法顺序。
- SM120 高速解码在上述融合残差不超过 8388608 个元素时，先将第一个卷积与 Snake 的结果写入输出区，再把 1×1 的结果写入已用完的七点卷积工作区。最后一步读取投影、偏置和残差并写回输出。工作区上限不变，`IRO_CUDA_RESIDUAL_REUSE=0` 可单独关闭。`IRO_CUDA_CONV7_PAD=1` 可在 96 通道融合残差中将每相的列数补到 16 的整数倍，仅在现有分配容量足够时应用，默认关闭。
- FP32 末端单声道直接卷积每个线程块从共享内存中读取 22 个输入位置和 672 个权重，计算 16 个输出。保留本机长向量 GEMV 的 512 加 160 分段、16 组顺序求和及偏置顺序，跳过完整 im2col。
- SM80 及更新架构可使用 BF16，SM75 混合精度选择 FP16，显式 FP16 也可在更新的 GPU 使用。混合精度权重在 GPU 上打包，激活在关键位置取整后以 FP32 暂存。投影用 16 位输入与权重、32 位累加。FP16 的指数范围小于 BF16，长文本或特殊输入需要额外校验。
- 参考注意力拆为两次按头批处理的 GEMM 和一次稳定 softmax，按查询分片，保留全部合法键。SM80 及更新架构可设置 IRO_CUDA_FLASH=1，在混合精度下改用内嵌的 64×64 分块 Tensor Core 内核，包含局部掩码与尾块处理。在线 softmax 及概率舍入会产生数值差异。实验选项 IRO_CUDA_FLASH=pv16 会在 BF16 主模型保留 QK 的 BF16 输入，单独把概率和值转换成 FP16 做乘积，以增加概率尾数位。极小概率可能因 FP16 范围下溢，极大的 V 也可能溢出。
- 默认在图捕获时检查 Map、Norm、RoPE 紧接同长度精度取整的序列。仅当后续命令在原临时数据被读取前完整覆盖该区间，且改写后的输出与输入不重叠时，才将取整合入前一个内核。这样既保留原舍入点，也保留图外可见的缓冲内容。可用 IRO_CUDA_FUSE_ROUND=0 和 IRO_NO_MODULATE=1 分别关闭图内舍入折叠和调制表直接读取。
- 流采样的 CUDA Graph 先记录已实际执行的 GPU 指令，再通过捕获重复提交的方式建立图。编排层负责更新固定地址的时间和步长，且须保证各个重放之间不读写图内部临时缓冲。每个实例最多保留一张图。释放存储、修改精度或扩展工作区时图失效。IRO_NO_GRAPH=1 可关闭图路径。
- 投影输入打包只占一个可复用工作区。Q、K、V 或 MLP 读取同一份激活时省去重复打包。写入原 ID、上传、释放、进入或离开图、工作区改作其他用途时都会清空复用标记。IRO_CUDA_REUSE_X=0 可用于对照。
- 七核残差卷积按 dilation 分相，重排为连续窗口。每次 SGEMM 只计算每隔七个位置的一组输出，七次调用覆盖全体时间点。跨块直接从原始输入读取感受野，只有真正的音频边界补零。默认在 96、192、384 通道且时间与通道乘积至少 2097152 的层使用。IRO_CUDA_CONV7=0 强制常规 im2col，设为 1 可在所有兼容层尝试。
- CUDA 工作区用于投影输入打包、注意力分片和七核卷积。七核卷积分支临时空间限制在 64 MiB，与其它分支共用同一分配。工作区随最大需求增长，按二次幂取整。主模型池统计不含后端工作区。CUDA 默认池 used、reserved 及其历史峰值包含异步分配的工作区，仍可能遗漏 cuBLAS 自管显存。驱动 free 与 total 也会受其他进程影响。

## 算子回归记录

2026-12-17 第二阶段，RTX 5080 Laptop，CUDA 13.3。使用三句 BF16 Python 逐层捕获，按相同 Q/K/V 单独回放 25 层文本与第 0 步 12 层 RF。PyTorch 版本为 2.10.0+cu128，实际 SDPA 调度为 Efficient。每层另核对 Rust eager 与 CUDA Graph 重放结果相同。共 2,987,520 个 BF16 输出，以下为和 PyTorch 逐位不同的元素数。

| 实现 | 不同元素 |
|---|---:|
| FP32 分片后舍入 | 363606 |
| 旧版 Flash BF16 | 1016 |
| 旧版 Flash pv16 | 367054 |
| efficient | 929 |
| efficient 仅 QK 改用 K8 | 83 |
| efficient 仅 PV 改用 K8 | 874 |
| k8 | 0 |

实验中调整倒数、融合 exp2 前的缩放与减法、交换两组 32 维 QK 或 PV 的累加次序均未消除偏差。60 秒 long.txt 第 0 层的 [1500,20,64] 查询及 1610 个有效键另有 1,920,000 个输出，efficient 有 1057 个差异，k8 为 0。预热 5 次后连续调用 100 次并同步，含输入格式转换和输出舍入的 eager 平均耗时分别为 0.359、0.431 ms。PyTorch 相同紧凑输入测得 Efficient 0.439 ms，cuDNN Attention 0.189 ms 且 1058 个差异。该 PyTorch 构建没有可用的 FlashAttention 后端。单算子回放无法证明端到端数值一致。

在同一 1500 行、1610 键的 K8 测试中，另做两次 A/B/A 对照。以 `ldmatrix` 读取共享内存时，原版、实验版、原版耗时分别为 0.4281、0.4446、0.3953 ms。先打包 K、V 再用 `cp.async` 搬到共享内存时分别为 0.4282、0.4062、0.3945 ms。两组实验的该层及三句 37 层独立输出均逐位对齐。前一组实验版更慢，后一组差值小于两轮原版计时波动，均未保留。

同一三句样本的 ModernBERT 第 0 层 MLP 末投影 [14,3072] × [768,3072]ᵀ，在相同 GeGLU 输入上，普通路径相对 Python 有 3450/10752 项差异，bf16out 为 0。以上实验均不改变其他精度的验收标准。

### 分支与调制

在 SM120 参考路径默认开启，可用 `IRO_CUDA_QKV=0` 回退。参考采样可将 1 至 4500 行的查询、键、值和门控直接投影到 BF16 工作区。每组投影只打包一次输入。四次矩阵乘后按分支复用已读完的输入空间，直接完成 64 维 RMSNorm 和 RoPE，保留两次 BF16 舍入。K8 输出及 sigmoid 各自先舍入，乘积再舍入。64 MiB 无法容纳整组投影和一个分支时自动走展开路径。逐层追踪始终使用展开路径。

QKV 和 MLP 以所有分支的总行数选择投影。288 行及以下单独保留 2 MiB 给 cuBLASLt，维持原有 DiT 分段归约。带门控的 K8 按单个分支的查询行数选择内核，1024 行起用 matrix_k8，其余用 gated_k8。可用 IRO_CUDA_PREFETCH=0、1、2 分别指定 gated_k8、prefetch_k8、matrix_k8。

最初将门控只在乘积后舍入，导致 1026 行测试中 227067 个结果不同，真实 60 秒同噪声重放的 WAV 只达到 13.43 dB。恢复 sigmoid 的单独舍入后，[joint.rs](tests/joint.rs) 的 1026、1500、3000 行独立比较与图重放均逐位相同。60 秒重放的 WAV 与展开追踪逐位相同，二者相对 Python 均为 98.39 dB。

联合注意力用 1、64、177、1500 查询行，覆盖空上下文、多组上下文、非零分支偏移和续写位置。融合 AdaLN 用 1、53、177、1500、3000 行，另在捕获后更新调制表。两项常规执行和 CUDA Graph 重放均与各自的展开路径逐位相同。独立 AdaLN 内核以原版、融合、融合、原版依次执行，1500 行分别为 33.81、14.93、14.68、32.40 微秒，3000 行分别为 49.17、18.49、17.96、49.10 微秒。每组预热 10 次，连续提交 100 次后同步，取 5 组单次均值的中位数。该计时包含主机提交开销。

对相同的嵌入 PTX 使用 CUDA 13.3 的 `ptxas --gpu-name=sm_120 -v -warn-spills`。每线程寄存器数分别为 joint_k8 117、flash64_k8 128、joint_pack 28、joint_context 18、packed_adaln 56、row_norm 40、modulate 14、packed_swiglu 23、conv7_mono 40。两个 K8 内核的静态共享内存均为 18432 字节，conv7_mono 为 13160 字节。上述内核均无寄存器溢出。这里记录离线编译结果，驱动即时编译可能不同，未测得运行期 SM 占用率。

### BF16 速度投影

用 [probe_output.py](../../tools/golden/probe_output.py) 的 `--profile-rows` 导出真实首步输入、权重和给定行数的 PyTorch 结果。各行数使用同一输入循环填充或截断，只有原始行数对应实际模型调用。复测时指定该输出目录。

~~~powershell
$env:IRO_CUDA_GEMM = 'bf16ref'
cargo run --offline --release -p iro-cuda --example velocity -- golden/phase2/outrows
~~~

另可将 [probe_gemv.py](../../tools/golden/probe_gemv.py) 导出的 `gelu.f32` 传给 `IRO_CUDA_TEST_GELU`，并设置 `IRO_CUDA_GELU=legacy`。运行 `cargo test --release -p iro-cuda --test ops bf16_gelu -- --ignored`。本机 GPU 在 65280 个有限 BF16 编码及统一映射为零的 256 个非有限编码上，常规执行与图重放均逐位匹配 PyTorch 全表。

RTX 5080 Laptop 上逐一检查 1 到 768 行，PyTorch 在 52 到 532 行间使用算法 21 的 32×32 分块和 BF16 分段归约。日志中的 split 数 8 和 9 对应相同的 192 宽分段，最后一段宽 128。CUDA 13.3 上取相同分段、再将偏置移至 BF16 输出舍入后，354 行共 11328 项的差异从 2779 降为 0。保持库默认算法时差 3791 项。其余行数使用不分段的算法 21 和偏置尾处理。bf16ref 在上述 768 组和另测的 16 组（最多 3000 行）均与 Python 和自身图重放逐位相同。此结果限于该权重、输入和设备。

### FP32 卷积

RTX 5080 Laptop 的 FP32 卷积另做了两组独立 SGEMM 探测。以下读数不含 Snake、权重重排、去分相及模型其余部分。

- 对 6 个形状分别比较 cuBLAS 与 cuBLASLt 启发式给出的 8 个零工作区 FP32 算法，均预热 3 次后同步计时 15 次取均值。192、96 通道单相 GEMM 的 cuBLAS 复测分别为 166.10、109.69 微秒，逐位一致的 cuBLASLt 最快为 166.26、128.45 微秒。384 通道分相和 768 通道 im2col 均无逐位一致的 cuBLASLt 候选。96 通道 1×1 卷积从 122.46 到 119.36 微秒，192 通道从 180.37 到 179.59 微秒。未采用这组替换。
- 对 33024×192、66048×96、14160×384 和 12368×384 的 7 点卷积，分别测膨胀率 1 与 9。以步长式批量 SGEMM 将七相写到不相交的连续输出区，全部形状更慢，且 384 通道与七次独立 SGEMM 不逐位相同。另以七次独立 SGEMM 比较分相列数补齐到 16、64、128、256 倍数。预热 3 次，连续 6 组后同步，取三轮均值的中位数。96 通道膨胀率 1 的原始、补齐到 16 倍数、原始读数为 804、753、800 微秒，膨胀率 9 为 798、751、773 微秒，均逐位一致。其余形状收益不稳定。

- 66048×96 单声道末端，预热 5 次后同步计时 50 次，直接卷积平均 0.07002 ms，普通 im2col 加 GEMV 为 0.62218 ms。随机测试的 1、3、1920、66048 行逐位相同，8、17 行最大偏差为 0.00000072。
- 膨胀率 1 的七点残差卷积，连续 30 次同步均值，七次 SGEMM 改为一次 SgemmBatched 后 66048×96 从 0.83147 增至 1.54371 ms，33024×192 从 1.31910 增至 2.82009 ms，均逐位相同。14520×384 还有 5367205 个差异。另用 64 MiB 内的紧凑 im2col 合行，20 次同步均值，前两种形状分别从 0.84195、1.34054 增至 1.03736、1.50128 ms。转置权重并改用 NN 布局能将 14520×384 从 2.32427 降为 1.78743 ms，但改变 5046073 个值且其余主形状更慢。这三项实验均已撤去。
- 在同一流上临时加载 cuDNN 9.10.2，使用 CUDNN_FMA_MATH 和 FP32 张量，包含布局转换、权重重排和偏置。预热 5 次后同步计时 10 次。66048×96、33024×192 的膨胀率 1 卷积，原 SGEMM 分别为 0.839、1.305 ms，NCHW implicit precomp 为 1.034、1.507 ms，NHWC implicit precomp 为 0.966、1.429 ms。NHWC implicit 在这两组上逐位一致，但需 1.755、1.909 ms，膨胀率 9 时增至 29.687、59.440 ms 且出现偏差。已移除这项实验，发行包无需 cuDNN。

以下结果取自本机 RTX 5080 Laptop，在 CUDA 13.3 开发环境下使用 Rust Release 构建。微基准只比较独立算子，不能直接作为完整语音合成速度。

- 参考项目 PyTorch 2.10.0+cu128 生成的 50 帧、seed 42 初始噪声与 CUDA 后端输出的 1600 个 FP32 值逐位相同。第二段噪声使用 Philox 的下一个计数块，前八个值与独立标量公式在 1e-5 内一致。
- 三种 Flash 路径各覆盖五组形状。输入由 BF16 和 FP16 均可精确表示的数构成。相对本后端 FP32 SDPA，BF16 路径的最大绝对误差为 0.0014584，五组中最大的 RMSE 为 0.0004813。pv16 与 FP16 分别得到相同的最大绝对误差 0.0002018 和最大 RMSE 0.0000617。此测试没有包含完整语音流中不同精度权重产生的偏差。
- BF16 与 FP16 的图内舍入折叠使用 35×1280 输入测试，重放结果与独立舍入操作逐位一致。
- 记录热身后两种投影序列，分别计时 20 次 CUDA Graph 重放并在前后同步。测试中重复使用同一块投影权重，不反映不同权重的缓存压力。打包输入复用后，四个 1500×1280 输入的 1280 维投影均值从 0.331 ms 变为 0.310 ms，两个 3000×1280 输入的 3680 维投影均值从 1.216 ms 变为 1.162 ms。最后一个投影输出均逐位一致。
- 七核卷积按 11 组输入对照普通 im2col，共测得最大绝对误差 0.00004005。65536×96、dilation=3 时，10 次同步计时均值从 1.420 ms 变为 0.861 ms。1024×768、dilation=1 时从 0.499 ms 增至 1.002 ms，因此默认排除该规格。

## SM89 长句实验与默认路径

`IRO_CUDA_SM89=0` 关闭三轮 SM89 优化。第二轮自动调度仅在 RTX 4080 SUPER、计算能力 8.9 且 cuBLASLt 返回版本 130501 时生效。以下开关均在创建设备时读取。

- BF16、20 头、无局部窗口、1500 行且键数在 1500–2048 的注意力保留两次 FP32 SGEMM。每次最多处理 384 个查询行，仍计算所有键。设置 `IRO_CUDA_SM89_TILE=0` 恢复 64 MiB 上限对应的原分块，正整数表示每块行数上限。
- 默认 cuBLASLt 仅加速无偏置、非直接 BF16 输出的三种投影。按 [m,n,k]，方阵 [1500,1280,1280] 取启发式列表下标 2，上投影 [1500 或 3000,3680,1280] 取下标 3。BF16 输入、FP32 累加与输出，沿用原舍入内核。下投影沿用 cuBLAS。设置 `IRO_CUDA_SM89_LT=0` 可关闭。256 字节对齐、零工作区、非分段归约、录图前能够创建计划是使用该路径的条件。
- 实验时显式设置 `IRO_CUDA_SM89_LT=1` 会覆盖自动选择。对 1024–4500 行投影使用 `IRO_CUDA_SM89_LT_RANK`（默认 0），可用 `IRO_CUDA_SM89_LT_SQUARE`、`IRO_CUDA_SM89_LT_UP`、`IRO_CUDA_SM89_LT_DOWN` 分别指定 0–7 或 off。不同库版本的列表可能变化，部分下投影会改变结果。用 `IRO_CUDA_PROFILE=1` 运行 ada_projection 测试会输出每个候选的逐位比较和同步微测。普通测试直接对照默认路径。
- `IRO_CUDA_SM89_LONG_FLASH=k8` 或 `efficient` 仅用于数值实验。限定 BF16、20 头、无窗口、1024–1500 行，键数介于行数与 2048 之间。全局 `IRO_CUDA_FLASH` 优先。两种模式均未通过本轮 60 秒同噪声阈值，不要用于需要保持原波形的合成。

## SM89 参考调度实验（6761bf3）

设置 `IRO_CUDA_SM89_RF=1`，在 SM89 启用 BF16 参考采样、K8 Flash、融合投影与门控。值 `plain` 可单独检查未启用成组融合的调度。删除变量即可恢复原默认。全局 `IRO_CUDA_RF=0` 或 `IRO_CUDA_SM89=0` 会禁用该实验。复现时请清除其他实验开关，尤其是 `IRO_CUDA_FLASH` 和 `IRO_CUDA_GEMM`。解码自动模式保持 tf32/all。

已在 RTX 4080 SUPER、cuBLASLt 130501、110 个文本 token、无参考音频、60 秒 long 验证。文本下投影 97–128 行按此卡 PyTorch 的两段原地归约选择 Lt 算法。不同库、设备或其他长度不能由此推定逐位一致。此选项作用于整个后端实例，未完成全场景验收，仅建议独立进程实验。
