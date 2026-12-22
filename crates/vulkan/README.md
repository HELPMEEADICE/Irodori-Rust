# Vulkan 后端

## 独立构建与回归

构建时需要可执行的 `glslangValidator`，也可以将环境变量 `GLSLANG_VALIDATOR` 指向它的完整路径。
`build.rs` 生成的 SPIR-V 直接嵌入二进制。运行时只需对应厂商的 Vulkan 驱动与系统加载器。

在工作区根目录执行以下命令，仅构建 Vulkan 版程序。按[模型目录说明](../../README.md#原始模型目录)放置原始权重。

```powershell
cargo build --locked --release -p irodori --no-default-features --features vulkan
.\target\release\irodori.exe devices
.\target\release\irodori.exe synthesize --backend vulkan --device 0 --text "こんにちは" --seconds 2 --seed 42 --no-trim --output vk.wav
```

GPU 回归和微基准应串行运行。算子测试默认选择设备 0，第二组设备 1 的命令仅适用于有两张 GPU 的机器。`IRO_VULKAN_DEVICE` 只控制以下集成测试，命令行推理用 `--device`。

```powershell
cargo test -p iro-vulkan --lib
cargo test -p iro-vulkan --test compute -- --ignored --nocapture
cargo test -p iro-vulkan --test conv7 -- --ignored --nocapture
cargo test -p iro-vulkan --test modulate -- --ignored --nocapture
$env:IRO_VULKAN_DEVICE = "1"
cargo test -p iro-vulkan --test compute -- --ignored --nocapture
cargo test -p iro-vulkan --test modulate -- --ignored --nocapture
Remove-Item Env:IRO_VULKAN_DEVICE
cargo run --release -p iro-vulkan --example profile
$env:IRO_VULKAN_NO_MMA = "1"
cargo run --release -p iro-vulkan --example profile
Remove-Item Env:IRO_VULKAN_NO_MMA
```

微基准固定使用设备 0，先预热一次，再记录七次独立提交并等待 fence 的中位耗时。它包含 CPU 录制和提交，不含管线初始化、上传和结果回读。输出校验和仅用于快速检查，误差断言在 `tests/compute.rs`。

在设备 0 支持 BF16 协作矩阵的机器上，可单独验证短句投影。一般每个工作组负责 32×64 个输出，对 2 至 128 行的输入默认改用 16×16 分块，以便同时调度更多工作组。`IRO_VULKAN_SMALL_MMA=0` 关闭短句优化。短句矩阵分块不改变内积累加次序，也不分配额外全局工作区。短句微基准按每批 32 次算子调用计算单次平均时间，报告七批的中位数。

```powershell
cargo test -p iro-vulkan --lib compare_mma_tiles -- --ignored --nocapture
cargo run --release -p iro-vulkan --example profile -- --short
$env:IRO_VULKAN_SMALL_MMA = "0"
cargo run --release -p iro-vulkan --example profile -- --short
Remove-Item Env:IRO_VULKAN_SMALL_MMA
```

## 时间戳诊断

设置 `IRO_VULKAN_CAPS=1` 后运行 `irodori devices`，标准错误会输出设备扩展、队列时间戳位数和周期、子组功能、部分可用特性及 KHR 协作矩阵形状。扩展名未列出时，部分功能可能已进入 Vulkan 核心；以实际 feature 位为准。performanceCounterQueryPools 仅描述能力，不代表已采集硬件计数器。

使用 `IRO_VULKAN_TIMESTAMPS=1` 在设备关闭时向标准错误打印整个进程内该设备的累计数据，设为 `shape` 按主要形状再拆分。每次主命令中的调度、传输和二级命令执行前后记录 BOTTOM_OF_PIPE 时间戳，使用原有提交 fence 后读取，按队列有效位宽处理回绕。图重放作为整体计时，内部调度、同步和复制按实际重放次数累计。搭配 `IRO_NO_GRAPH=1` 查看未融合时的完整算子分布。时间戳、驱动排队及并行命令可影响归因，正式端到端计时应关闭上述变量和追踪。

时间戳之间有额外的写可见性屏障，诊断计数单列。异步队列的相邻时间戳仍可能出现归因异常，使用 `IRO_VULKAN_TIMESTAMPS=serial` 按主命令分别提交和等待，记录 TOP_OF_PIPE 至 BOTTOM_OF_PIPE 并按形状汇总。该模式会显著增加调度和同步成本。

`vk_profile` 的 descriptor_updates 为描述符集更新调用数，capture_cpu_ms 为成功录制二级命令的 CPU 时间。page_peak_bytes 统计设备页 vkAllocateMemory 的峰值，主机可见暂存单列。copy_bytes 仅为 Copy 着色器复制的有效载荷，未含 Slice、着色器中间张量及硬件缓存流量。统计要求 pending=0 且 failed=false。

## TF32 协作矩阵可行性

Vulkan 的 DACVAE 保持 FP32。第二阶段在 RTX 5080 Laptop、WDDM 621.47 上保存的 `IRO_VULKAN_CAPS=1` 日志中，驱动共列出 21 组 KHR 子组矩阵。按乘数 A、B 的类型统计，FP16 有 6 组，8 位整数有 10 组，BF16 有 1 组，FP8 有 4 组。没有一组以 FLOAT32 作为乘数。日志中的 `1000491002` 和 `1000491003` 对应 FP8 的 E4M3 和 E5M2。核查依据为本机 Vulkan 头文件版本 363 和 [VkComponentTypeKHR 枚举](https://docs.vulkan.org/refpages/latest/refpages/source/VkComponentTypeKHR.html)。

[矩阵属性](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)中 C 和结果的 FLOAT32 仅描述累加及输出。当前类型枚举也没有独立的 TF32 选项。驱动声明支持 `VK_NV_cooperative_matrix2`，已有日志未记录其[灵活维度属性](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixFlexibleDimensionsPropertiesNV.html)。该查询仍需逐组检查 A、B 的类型及厂商明确的乘法精度约定。手动截断 FP32 尾数后调用普通 FMA 无法据此确认使用了 Tensor Core，因此本次不启用或报告 Vulkan TF32 加速。

## 命令图依赖诊断

`IRO_VULKAN_GRAPH_STATS=1` 打印原始算子数、融合后的调度数和实际内部屏障数。额外的 `critical whole` 与 `ranges` 为依赖图最长链对应的最少同步间隔，分别按整个缓冲区和复制子区间分析。两者都是录制时的 CPU 诊断，需遍历调度对，正式计时请关闭。

`IRO_VULKAN_GRAPH_LEVELS=1` 按读写依赖分层重排。独立的 `IRO_VULKAN_GRAPH_RANGES=1` 只在两个操作均为复制时检查源和目标的有效区间，保留所有重叠的先读后写、先写后读及连续写入依赖。两项实验默认均关闭，且 `IRO_VULKAN_NO_FUSION` 会停用它们。

## 已验证内核的设备选择

NVIDIA 且子组宽度为 32 时默认选择 `IRO_VULKAN_FMA_MLP`、`IRO_VULKAN_NORM64`、`IRO_VULKAN_CONV96` 及 `IRO_MONO7` 四条路径。子组归约另要求支持 shuffle。分别设为 0 可回到先前的计算路径，其他厂商默认沿用通用着色器。显式设置为 1 仅在具备所需能力时生效。启用 BF16 参考调度时优先使用 MMA 尾块，保留 FMA 投影回退。

## 打包 MLP 与投影

本机 RTX 5080 Laptop 的 BF16 参考调度默认启用这两项优化。设置 `IRO_VULKAN_MLP=0` 和 `IRO_VULKAN_PROJECT=0` 可分别关闭。在没有对应管线或工作区分配失败时回退到原有 GPU 算子。

BF16 参考设备默认开启 `IRO_VULKAN_CTA=1`，四个子组共享输入和权重面板，投影和回投使用 128×128，门控使用 128×64 双投影。`IRO_VULKAN_CTA=0` 选择原单子组内核。`IRO_VULKAN_GATE_CTA=0` 单独关闭宽门控。`IRO_VULKAN_MLP_PACK=1` 默认配合 CTA，将输入按 BF16 打包到输出的前半段。w1、w3、SiLU 和门控乘积保留原舍入顺序。门控、回投与 1280 方阵投影共用初次分配的 22138880 B 工作区，计入 Vulkan 页和 vk_workspace，未计入共享层应用池。

`IRO_VULKAN_MLP_SHORT=0` 关闭 289–1023 行的打包门控与投影。更短的几种尺寸保留分段求和与中间舍入。宽门控和回投均可用时，3001–4500 行分两段，从后向前写回。宽投影在具备完整 MLP 工作区时也覆盖到 4500 行。`IRO_VULKAN_PROJECT=0` 和 `IRO_VULKAN_MLP=0` 分别关闭打包方阵投影和门控。单独开启投影时工作区 7700480 B。

`IRO_VULKAN_PAD=0` 可恢复 K8 注意力的原始共享内存行距。默认仅在参考设备且共享内存至少 44288 B 时将 Q/K/V 行距从 32 字调整为 36 字。分数仍用 64 字，掩码和在线 softmax 的计算顺序不变。

用 `cargo test --offline --release -p iro-vulkan --test packed_mlp -- --ignored --nocapture` 和 `cargo test --offline --release -p iro-vulkan --lib packed_projection -- --ignored --nocapture` 串行验证原始输出和图重放。两项都在 fence 同步后交替计时。

## 解码残差工作区复用

`IRO_VULKAN_RESIDUAL_TILES=1` 在已有采样工作区时，将 96、192 通道 FP32 残差的中间激活保存在参数区后方。按 64 行对齐分块，首层卷积始终从未裁剪的输入读取相邻样本。每块的第二层直接写回目标行。没有工作区、捕获命令或不支持的通道数仍使用普通路径。设置 `IRO_VULKAN_RESIDUAL_PACK=1` 并执行 `cargo test --release --offline -p iro-vulkan --lib residual_tile_boundaries -- --ignored --nocapture`，比较整块、尾部不足一块和跨页参数下的结果。

## 转置卷积前的 FP32 投影

本机 BF16 参考调度的 FP32 解码默认复用 64×96 残差投影分块，仅用于四种无偏置投影。可用 `IRO_VULKAN_UP96=0` 禁用。使用 `cargo test --release --offline -p iro-vulkan --lib upsample_tiles -- --ignored --nocapture` 校验原始 FP32 GEMM、特化管线和命令重放是否逐位相同。

## CFG 分支注意力

`IRO_VULKAN_PACKED_ATTN=1` 在参考调度中试验每个分支 1024–1500 行时的 BF16 打包投影。Q、K、V、gate 和补齐后的输入共用现有 22,138,880 字节工作区。Q/K 的 RMSNorm、位置旋转和输出 sigmoid 门控均保留 BF16 中间舍入。超出容量或存在内部掩码时由共享层和后端回退。使用 `cargo test --release --offline -p iro-vulkan --test attention -- --ignored --nocapture` 比较单分支、双分支和更新输入后的命令重放。

在参考调度中，`IRO_VULKAN_MASKED=1` 可在不填充 K/V 缓冲的情况下按原始逻辑位置切分 64 列块。最多支持六组按紧排偏移排序的空洞，保留被掩盖的键在分母和 PV 累加中的位置。验证命令为 `cargo test --release --offline -p iro-vulkan --test masked -- --ignored --nocapture`。

`IRO_VULKAN_PREFIX=1` 试验在条件编码器的 1996 维 FFN 中暂存不完整的协作矩阵片段。针对 2–160 行的 768→1996 投影与 1996→768 分段投影。后者在 2–16、17–128、129–160 行时分别每 256、400、672 个输入通道舍入至 BF16，再以 FP32 累加各段。用含 `prefix_w{1,2,3}_weight_0.f32` 的逐层捕获目录运行 `cargo run --release --offline -p iro-vulkan --example mlp -- golden/phase2/cont-rf --prefix --exact`。每次投影和门控均使用各自的参考输入。将 `--prefix` 换成 `--prefix-rows` 可额外读取上一级目录中的 `prefix-rows.m{13,17,33,65,129}.f32`，检查不同批量下的分段宽度。

`IRO_VULKAN_JOINT=1` 在 BF16 参考调度、DiT 旋转与 efficient8 均可用时，将同一分支的旋转和 QKV 打包合并，按顺序附加各段条件 KV，结果直接写回指定行。所有调度复用 22,138,880 字节的固定 MLP 工作区。超出容量的分支继续使用原注意力路径。用 `cargo test --offline --release -p iro-vulkan --test joint -- --ignored --nocapture` 比较零至两段条件、非零位置与输出偏移、无图及图重放。

## FP32 残差卷积

在本机 RTX 5080 Laptop 的 BF16 参考调度中默认启用 FP32 残差融合，`IRO_RESIDUAL7=0` 可回退。在两次计算调度中完成两次 Snake、七点卷积、逐点卷积及残差。利用同一 GPU 页内的只读参数和偏移量，沿用四个描述符。跨页或范围超限的参数组各增加一次 GPU 打包，复用采样工作区。没有采样工作区时最多另分配 595,968 字节，见 `vk_workspace residual_bytes`。分配失败自动回到原实现。设置 `IRO_VULKAN_RESIDUAL_STATS=1` 查看命中情况，`IRO_VULKAN_RESIDUAL_PACK=1` 强制测试两组打包。测试时设置 `IRO_RESIDUAL7=1` 和 `IRO_VULKAN_PROFILE=1` 并执行 `cargo test --offline --release -p iro-vulkan --test conv7 residual_pair -- --ignored --nocapture` 验证小块和长句尺寸并交替计时。

设置 `IRO_VULKAN_CONV96=1` 试用 64×96 输出分块的七点膨胀卷积。四种通道数恰好都整除为 96 列的工作组，每组向量化读取输入和连续权重，保留按通道再按核位置的累加顺序。设置 `IRO_VULKAN_PROFILE=1` 后运行 `cargo test --offline --release -p iro-vulkan --test conv7 residuals -- --ignored --nocapture` 对照 im2col 与 GEMM。

## 末端单声道投影

`IRO_MONO7=1` 对 DACVAE 最后的 96→1 声道七点 FP32 卷积启用直接计算。四个相邻输出共享十行输入，累加顺序和 32 线程归约树均与 im2col 加 GEMV 一致，原始时间维边缘补零，不分配展开张量。运行 `cargo test --offline --release -p iro-vulkan --test conv7 mono -- --ignored --nocapture` 进行逐位核验和交替计时。

## BF16 参考调度

`IRO_VULKAN_GELU=legacy` 独立试验 BF16 GeGLU 对齐，采用与 CUDA 后端相同的分段 erf 多项式。使用 `cargo test --offline --release -p iro-vulkan --lib legacy_gelu -- --ignored --nocapture` 对所有 BF16 位模式测试重放，存在本地 `golden/phase2/gemv/gelu.f32` 时另做逐位核验。

RTX 5080 Laptop（PCI 10de:2c19）默认使用 BF16 参考调度。RTX 4080 SUPER（PCI 10de:2702）可设置 `IRO_VULKAN_SM89_RF=1` 启用，默认关闭。两者均可用 `IRO_VULKAN_RF=0` 禁用。要求 32 线程 shuffle 子组、BF16 协作矩阵、16×16 矩阵管线和至少 41216 字节共享内存。初始化所需管线失败时自动重试原配置。其他设备不在本次启用范围内。

4080 SUPER 采用已有的 legacy GELU。在 97–128 行的 3072→768 文本下投影中，每行沿 K 分成两个 1536 元素的部分。第一段舍入到 BF16，第二段以 FP32 加入，结果再舍入。启用后自动解码可选择 FP16 乘法和 FP32 累加。若要保持 FP32 解码，请显式传入 `--decoder-math fp32`。

第二轮在同一开关下调整了 125、250、500、1000 行的 DiT 投影。5 秒与 20 秒均需核对 CFG 双分支及后半程单分支。诊断时可设置 `IRO_TRACE_MLP=1`，配合 `--trace` 和 `IRO_TRACE_STEP=20` 抓取该步首个块的 `mlp_in`、`mlp_out`，仅适用于合并投影的调用。清除这些变量后再计时。

SM89 参考调度将采样回放限制为每批一次。FP32 解码在残差对之间检查待提交命令数，达到 32 时等待 GPU，并在第二级上采样后裁去内部块的冗余邻域，每边保留 64 行。输出样本数不变。若要单独复查这些策略，`IRO_VULKAN_SINGLE_REPLAY=0` 恢复两次回放，`IRO_VULKAN_DECODE_BATCH=0` 关闭额外的残差同步，`IRO_TRIM_STAGE2=0` 恢复原邻域。最后一项仅用于诊断，正式计时请清除。

```powershell
$env:IRO_VULKAN_SM89_RF='1'
./benchmarks/stress.ps1 -Backend vulkan -Case long -DecoderMath fp32 -Out target/ada-long
Remove-Item Env:IRO_VULKAN_SM89_RF
```


该组合将 `IRO_VULKAN_SDPA` 设为 `efficient8`，并对 `IRO_VULKAN_` 前缀下的 ROPE、RMS1280、MMA_TAIL、RF_SPLIT、TEXT_SPLIT、TIME、WELFORD、GEMV_PAIR、DIT_SPLIT 使用默认值 1。每个单项的显式设置优先。后端通过 `reference_schedule()` 通知共享层使用匹配的时间、分支和采样调度。

`IRO_VULKAN_GEMV_PAIR=1` 实验单行 BF16 条件投影的归约顺序，1280→3840 使用 16 线程跨步，512→1280 使用 32 线程各连续累加 16 项，192→1280 使用 8 线程各连续累加 24 项，最后做树形归约。配合 `IRO_CFG_TABLE=1` 检查 CFG 关闭后的时间表及调制表。

`IRO_VULKAN_DIT_SPLIT=1` 按参考设备 cuBLASLt 逐形状记录对部分 BF16 无偏置 DiT 投影启用分段归约，要求 16×16 协作矩阵管线。1280→1280 在 161–288 行、1280→3680 在 65–96 行、3680→1280 在 97–288 行分段。分段数取实测的 2、3、4 或 6。177 行的两种三段投影经同输入对照，宽度分别为 448 和 1232，末段按剩余元素计算。其他形状的分段宽度仍待复核。

`IRO_VULKAN_TEXT_SPLIT=1` 试验 3072→768 的 BF16 文本下投影分段累加。2–16、17–29、30–128、129–160 行分别按内积宽度 384、1536、640、1024 计算 BF16 部分和，在同一子组中用 FP32 合计，再按原输出精度舍入。分段数取自参考设备的逐行扫描，14 行与 110 行的分段宽度已对照相同输入，其他设备和形状仍待复核。

`IRO_VULKAN_RF_SPLIT=1` 单独试验 52–532 行的 1280→32 带偏置 BF16 速度投影，要求 16×16 协作矩阵管线。沿内积维度按 192 分段，末段 128，合计七份 BF16 部分和后先舍入到 BF16，再加偏置和舍入。此范围来自参考端 1–768 行逐形状扫描，换设备或库版本需复核。无需开启 MMA 尾块或 RF_BIAS。单独开启 RF_BIAS 会对范围外投影也使用偏置前舍入。

`IRO_VULKAN_RMS1280=1` 在支持 32 线程 shuffle 子组的设备上试验 BF16 速度场和文本末端的 RMSNorm 与 AdaLN 对齐。对 512 及 1280 维 RMSNorm，每个子组处理一行，每线程分四路累加，再按 16、8、4、2、1 的距离合并。AdaLN 仿射变换分开执行乘法和加法，保留中间 FP32 舍入。

`IRO_VULKAN_ROPE=1` 在 BF16 相邻通道旋转且底数为 10000 时，使用参考设备 powf 对 32 个固定指数的 FP32 舍入值。索引 21 和 25 与高精度幂再舍入相差 1 ULP。三角函数按本工程 CUDA 13.3 编译结果的常规区间系数计算，复数乘法分别舍入实数乘积与加减结果。其余底数和 ModernBERT 的拆半旋转仍走原路径。

`IRO_VULKAN_WELFORD=1` 在 NVIDIA 的 32 线程子组上为 BF16 文本塔的 768 维 LayerNorm 使用 Welford 方差计算。每个工作组的四个子组分别处理 256、256、128、128 个通道，按 0+2、1+3 后再合并的顺序计算整行的统计量。改变浮点运算顺序，需单独验证文本和时长。

## BF16 分块注意力实验

`IRO_VULKAN_SDPA=efficient` 为 BF16 主模型启用 64×64 在线 softmax，要求 NVIDIA、32 线程子组 shuffle、16×16×16 BF16 协作矩阵和至少 41216 字节共享内存。QK 与 PV 采用 FP32 累积，按 log₂ 单位缩放分数，按两组 32 列归约分母，未归一化的概率舍入至 BF16。局部窗口和末块使用相同掩码逻辑。FP16、FP32 或不支持的设备沿用先前路径。

该设备没有枚举 K=8 的 BF16 矩阵形状。`IRO_VULKAN_SDPA=efficient8` 将每个 16 项内积拆成前后各 8 项，另一半置零，试验与参考内核相同的累加边界。使用矩阵加载实际片段得到行和 K 位置，不假设寄存器分布。上述路径仅作实验。

~~~powershell
$env:BACKEND = "vulkan"
$env:IRO_VULKAN_SDPA = "efficient8"
cargo run --offline --release --example sdpa -- golden/phase2/rf-bf16
cargo run --offline --release --example sdpa -- golden/phase2/long-rf
Remove-Item Env:IRO_VULKAN_SDPA,Env:BACKEND
~~~

## D=64 归一化

设置 `IRO_VULKAN_NORM64=1` 在支持 32 线程子组与 shuffle 的 NVIDIA 设备试验每个子组处理一个 64 维向量的加权 RMSNorm。按原共享内存归约树从间隔 32 开始两两相加。保留图内舍入和两个输出，未满足能力要求时沿用原管线。使用 `cargo test --offline --release -p iro-vulkan --lib compare_norm64 -- --ignored --nocapture` 运行逐位对照与独立调度耗时测试。

## BF16 非整块列宽实验

`IRO_VULKAN_FMA_MLP=1` 为 BF16 速度场 3680×1280 权重使用向量加载，保留原有 FP32 FMA 累加顺序。NVIDIA 且子组宽度为 32 时默认使用 64×128 分块，末块覆盖 96 列，设 `IRO_VULKAN_FMA_WIDE=0` 恢复 64×64 分块。其他设备显式开启 FMA_MLP 后默认使用 64×64 分块。使用 `cargo test --offline --release -p iro-vulkan --lib fma_mlp -- --ignored --nocapture` 对照普通 GEMM 的偏置和舍入两种情况。与 MMA 尾块实验独立验证，若同时开启则优先选择可用的 MMA 管线。

速度场 MLP 的 w1 和 w3 输出宽度为 3680，末块有 32 列。设置 `IRO_VULKAN_MMA_TAIL=1` 在支持 BF16 MMA 的设备上将可选列宽放宽至 16 的倍数。普通管线仍按 32×64 分块，在最后一块对每个 16 列权重片、偏置及输出做边界保护，不分配填充张量。短句的 16×16 管线按实际列数分发。

~~~powershell
cargo run --offline --release -p iro-vulkan --example profile -- --mlp
$env:IRO_VULKAN_MMA_TAIL = "1"
cargo test --offline -p iro-vulkan --lib mma_tail -- --ignored --nocapture
cargo run --offline --release -p iro-vulkan --example profile -- --mlp
Remove-Item Env:IRO_VULKAN_MMA_TAIL
~~~

## 计算路径

- 通用路径要求 Vulkan 1.1、计算队列、四个 storage buffer 绑定、128 个工作组线程和至少 16 KiB 工作组共享内存。枚举时排除 CPU 设备，优先独显。每个张量须满足该设备的 `maxStorageBufferRange`，超限会返回错误。
- 默认 BF16 主模型、FP32 编码、40 步线性调度和独立 CFG。解码 auto 在已验证的参考调度上优先启用 FP16 协作矩阵乘法、FP32 累加，初始化不可用时保持 FP32。可显式指定 --decoder-math fp32。权重从原始 FP32 字节上传。线性层在 GPU 上按最近偶数舍入打包 BF16，每个 32 位字存两个权重。通用路径展开为 FP32 并用 FP32 累加。模型显式控制需要舍入的中间激活。
- 分词后按索引从只读映射中将每行 3072 字节上传到 GPU，在 GPU 上舍入。默认无需把完整的 300 MiB 词嵌入表放到设备。`IRO_FULL_VOCAB=1` 恢复整表上传和 GPU Gather，用于对照。
- 对支持 BF16 协作矩阵的设备，查询驱动扩展、特性、子组大小和实际矩阵形状。当前使用 32 线程子组和 16×16×16 的 BF16 输入、FP32 累加。输出宽度须是 64 的倍数，内积长度须是 16 的倍数。设备、构建期编译器或张量形状不满足要求时使用通用计算着色器。单行及单通道线性层单独走矩阵向量乘法。
- SDPA 每次读入 16 个键值，用在线 softmax 累积最大值、分母和加权值，FP32 计算，不分配完整分数矩阵。支持 32 线程子组和 shuffle 的 NVIDIA 设备可在寄存器保存查询，每个工作组处理 32 个查询。Intel 核显实测该变体数值不符，其余厂商统一使用共享内存处理 16 个查询。设置 `IRO_VULKAN_NO_SHUFFLE=1` 可禁用前者。
- 可选 FP16 模式用 GLSL 显式实现 IEEE 最近偶数舍入，权重和激活仍在 GPU 上处理，使用通用着色器、FP32 累加。FP16 与 BF16 范围不同，请分别校验精度。
- 采样步数不超过 128 时默认预计算并缓存最近一组调制表。`IRO_NO_TABLE=1` 禁用预计算。Vulkan 默认从当前步的 [72,1280] 表拆出 shift、scale、gate 分开计算。设置 `IRO_VULKAN_MODULATE=1` 可试验直接读取表的融合算子，`IRO_NO_MODULATE=1` 优先关闭该优化。门控先把乘积舍入到模型精度，再做残差相加和第二次舍入。普通仿射变换乘加后只舍入一次。
- 在本机 RTX 5080 Laptop 的 BF16 参考调度及 RMS1280 都有效时，默认将 RMSNorm 与仿射调制合并为一次调度，并直接读取表。每个子组处理一行，保持平方和的归约顺序、独立乘加及末尾 BF16 舍入。显式 `IRO_VULKAN_ADALN=0` 可关闭该默认优化，`IRO_VULKAN_MODULATE=0` 也会关闭直接读取表。用 `cargo test --release --offline -p iro-vulkan --test modulate packed_adaln -- --ignored --nocapture` 检验 25、177、1500、3000 行输入和不同参数下的重放结果。
- 初始噪声按每个标量一个子序列计算 Philox4x32-10 和 Box-Muller。用 `IRO_VULKAN_NOISE_GOLDEN` 指定 seed 42 的 Python CUDA FP32 初始噪声绝对路径时，`compute` 额外比较该噪声文件（最多 48000 个值）。设备数值精度、高斯变换和 CUDA 设备原生调度会影响逐位一致性，跨后端逐层验证使用同一份初始噪声。
- DACVAE 残差中的 7 点卷积用共享内存直接从输入加载膨胀窗口，使用和展开后 GEMM 相同的 FP32 累加顺序。设置 `IRO_VULKAN_NO_CONV7=1` 可强制使用 im2col 路径。在算子测试中设置 `IRO_VULKAN_PROFILE=1` 可对 5 组实际通道和膨胀系数进行对照，计时为连续 7 次算子调用并等待 fence 的平均耗时。
- 64 MiB 显存页按设备要求对齐并子分配，释放时合并相邻空闲区。超过 32 MiB 的张量单独分配。主程序维护跨请求的张量池。本后端的显存页、32 MiB 主机暂存区和驱动开销不包含在逻辑张量字节数中。若支持 `VK_EXT_memory_budget`，`driver_memory` 返回设备本地堆的进程用量估计与动态预算，单位为字节。集显通常使用共享系统内存。
- 普通命令每批最多 1024 条，批内独立描述符集在 fence 完成后复用。采样阶段可将固定地址、固定形状的调度序列录制到二级命令缓冲区。期间若发生主机传输或释放张量，取消录制。每段最多 8192 个算子，只保留一份当前可执行图，上一份在其最后的提交完成后释放。设置 `IRO_NO_GRAPH=1` 可以关闭上层图复用。
- 回放时，可合并部分逐点运算、归一化、旋转与紧随其后的舍入，保留原始输出和舍入结果。相互没有读写依赖的节点共享同一同步屏障。设置 `IRO_VULKAN_NO_FUSION=1` 关闭两项优化，设置 `IRO_VULKAN_GRAPH_STATS=1` 记录融合前算子数、实际调度数及图内屏障数量。
- 仅在启用上下文 KV 缓存、独立 CFG、关闭追踪且未指定 `rescale_k` 和 `speaker_kv_scale` 时尝试采样图重放。每次提交最多重放两次。未满足条件时仍在 Vulkan GPU 上逐算子执行。

## 跨设备验证与限制

RTX 5080 Laptop 的长句、混合长度和数值对照见[性能记录](../../PERFORMANCE.md)。Intel RaptorLake-S Mobile 核显已实测单句端到端。AMD 和其他厂商尚未实测。核显结果仅覆盖下述输入，尚未验证其 60 秒与混合长度稳定性。

Intel 测例用「こんにちは」、seed 42、BF16 主模型、FP32 解码、40 步、相同的 Python 初始噪声和 `--tile 2048`。输出 48 kHz 单声道 PCM16，共 96000 点。逐点对比 Python BF16 的 PCM16 波形，SNR 为 29.9528 dB。该对照有数值差异，仍需试听。以下数据来自一次进程首条合成，含按需上传，单列初始化时间。

| 指标 | 实测 |
|---|---:|
| 初始化 | 985.93 ms |
| 条件准备、采样、解码 | 823.20 / 15441.90 / 2624.69 ms |
| 合成总耗时、RTF | 19007.23 ms / 9.504 |
| 应用池活跃峰值、预留峰值 | 1474.90 / 1800.61 MiB |
| 请求结束时驱动报告的设备本地堆用量 | 1851.58 MiB |
| 进程工作集峰值 | 4410.82 MiB |

复现同噪声测试需先生成开发期 Golden Data。下例使用设备 1，按本机枚举结果调整。噪声文件为 50×32 个小端 FP32 数值，共 6400 字节，SHA-256 为 `264ec2e05a7cfafe701363d6fa60ff44e1c676f8504924c3b1beae36064420bb`。

```powershell
.\target\release\irodori.exe synthesize --backend vulkan --device 1 --dtype bf16 --text "こんにちは" --seconds 2 --steps 40 --seed 42 --tile 2048 --noise golden\suite\python\bf16\noise.f32 --no-trim --output intel-bf16.wav
```

默认 `--tile 4096` 控制 DACVAE 末两级之前的分块宽度。末级单声道卷积的 im2col 工作区最多需要 `(tile + 32) × 16 × 96 × 7 × 4` 字节，宽度 4096 时约 169.31 MiB，2048 时约 85.31 MiB。程序会根据应用池余量限制非零宽度，并在超过设备单缓冲上限时继续减半。例如上限为 128 MiB 且池余量充足时，默认宽度减至 2048。`--tile 0` 保留整段解码，不受上述保护。其他张量也必须各自满足设备上限。核显使用共享内存，应用池、驱动与工作集统计可能重叠，不能相加作为物理占用。

## RF21 性能排查

本轮优化在 RTX 5080 Laptop（PCI 10DE:2C19）的 BF16 参考调度上验证。通过能力检查后，寄存器注意力还会在设备初始化时验证实际协作矩阵分量顺序。自检不匹配时保留原 Vulkan 注意力路径。其他显卡的性能需要分别实测。

|排查目的|启动前设置的环境变量|
|---|---|
|保留寄存器注意力，展开长句旋转和分支拼接|`IRO_VULKAN_LONG_JOINT=0`|
|同时禁用寄存器注意力与长句联合打包|`IRO_VULKAN_REGISTER_ATTN=0`|
|保留短句方阵和门控分块，仅禁用下投影分块|`IRO_VULKAN_TILED_DOWN=0`|

这些开关用于定位单项变化。严格复现旧版请使用 7d53da1 单独构建的程序。计时前清除调试开关。参见[分块调度](../../ARCHITECTURE.md)、[实卡复测](../../PERFORMANCE.md)和[逐层验收](../../NUMERICAL_VALIDATION.md)。

## 算子验证记录

下表来自 Windows x64、MSYS2 Rust 1.100、glslang 16.6，GPU 使用同一组着色器，测试宿主为 Debug 构建。它记录每次改动的独立 A/B 实验，不是整句推理时间。

| RTX 5080 Laptop 测例 | 改动前 | 改动后 | 计时方式 |
|---|---:|---:|---|
| BF16 GEMM [600,1280] × [1280,1280]ᵀ，从 16×64 改为 32×64 协作矩阵分块 | 195 μs | 104 μs | 7 次中位数 |
| BF16 GEMM [3000,1280] × [1280,1280]ᵀ，同上 | 610 μs | 289 μs | 7 次中位数 |
| SDPA，3000 查询、3080 键、20 头，使用子组 shuffle | 7251 μs | 5466 μs | 7 次中位数 |
| FP32 7 点卷积，65536 帧、96 通道、膨胀系数 1，省掉 168 MiB 展开张量 | 1.918 ms | 1.354 ms | 7 次平均 |
| FP32 7 点卷积，32768 帧、192 通道、膨胀系数 3 | 2.754 ms | 2.063 ms | 7 次平均 |

7 点卷积对显式 im2col + GEMM 的测试逐位一致。31 查询、43 键、3 头的全局 SDPA 对 Rust 标量对照最大绝对误差为 RTX 1.937e-6 和 Intel 1.967e-6。seed 42 前 1600 个正态样本对 Python CUDA 的最大绝对误差为 RTX 1.826e-6 和 Intel 1.610e-6。每项对照仅代表该测试向量。

RTX 与 Intel 分别在 FP32、BF16、FP16 下测试了第 0、3、69 行起始的三组调制参数，25×1280 输入上的仿射和门控结果均与拆分算子逐位一致。RTX 上额外对比 BF16 协作矩阵两种分块，五组短句投影在输出舍入前、后均逐位一致，共对比 643072 个数值。
