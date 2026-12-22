//! GPU-only, single-stream CUDA execution. Loading this crate does not require
//! CUDA when only the Vulkan backend is used.
use anyhow::{ensure, Context, Result};
use cudarc::{
    cublas::{
        self,
        sys::{
            cublasComputeType_t::{CUBLAS_COMPUTE_32F, CUBLAS_COMPUTE_32F_FAST_TF32},
            cublasGemmAlgo_t,
            cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T},
            cudaDataType::{CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F},
        },
        CudaBlas,
    },
    driver::{
        self, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg,
    },
    nvrtc,
};
use iro_gpu::{Backend, Id, Op};
use std::{collections::HashMap, sync::Arc};
mod fuse;
#[cfg(test)]
mod long_tests;
mod lt;
mod profile;
#[cfg(test)]
mod short_tests;
use profile::{Call, Profile};

/// CUDA driver counters in bytes. Device free space includes other processes.
/// Pool high watermarks cover this process's default stream-ordered allocator
/// since creation, including attention scratch. They do not include unrelated
/// cuBLAS allocations, display memory or the context's fixed overhead.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    pub total: u64,
    pub free: u64,
    pub pool_supported: bool,
    pub pool_reserved: u64,
    pub pool_reserved_peak: u64,
    pub pool_used: u64,
    pub pool_used_peak: u64,
}

/// Call after synchronizing the backend. Never resets the caller's counters.
pub fn memory(index: usize) -> Result<Memory> {
    ensure!(i32::try_from(index).is_ok(), "invalid CUDA device index");
    use driver::sys::{cuDeviceGetDefaultMemPool, cuMemPoolGetAttribute, CUmemPool_attribute::*};
    ensure!(
        unsafe { driver::sys::is_culib_present() },
        "CUDA driver unavailable"
    );
    let ctx = CudaContext::new(index)?;
    let (free, total) = ctx.mem_get_info()?;
    let mut pool = std::ptr::null_mut();
    if ctx.has_async_alloc() {
        // The primary context owns this handle for the duration of all reads.
        unsafe {
            cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        }
    }
    let query = |attr| -> Result<u64> {
        let mut value = 0u64;
        if !pool.is_null() {
            // The four usage counters below all have CUDA type cuuint64_t.
            unsafe {
                cuMemPoolGetAttribute(pool, attr, (&mut value as *mut u64).cast()).result()?;
            }
        }
        Ok(value)
    };
    Ok(Memory {
        total: total as u64,
        free: free as u64,
        pool_supported: ctx.has_async_alloc(),
        pool_reserved: query(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        pool_reserved_peak: query(CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
        pool_used: query(CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
        pool_used_peak: query(CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
    })
}

/// Query the driver without creating a context or initializing cuBLAS.
pub fn devices() -> Result<Vec<String>> {
    if !unsafe { driver::sys::is_culib_present() } {
        return Ok(vec![]);
    }
    (0..CudaContext::device_count()?)
        .map(|index| {
            let device = driver::result::device::get(index)?;
            let name = driver::result::device::get_name(device)?;
            let bytes = unsafe { driver::result::device::total_mem(device)? };
            Ok(format!("{name} ({} MiB)", bytes >> 20))
        })
        .collect()
}

pub fn open(index: usize) -> Result<Box<dyn Backend>> {
    ensure!(i32::try_from(index).is_ok(), "invalid CUDA device index");
    unsafe {
        ensure!(driver::sys::is_culib_present(), "CUDA driver unavailable");
        #[cfg(not(embedded_ptx))]
        ensure!(nvrtc::sys::is_culib_present(), "NVRTC library unavailable");
        ensure!(
            cublas::sys::is_culib_present(),
            "cuBLAS library unavailable"
        );
    }
    let ctx = CudaContext::new(index)?;
    // All accesses, including stream-ordered free, use a single private stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let blas = CudaBlas::new(stream.clone())?;
    let (major, minor) = ctx.compute_capability()?;
    ensure!((major, minor) >= (7, 5), "CUDA 13 requires SM75 or newer");
    #[cfg(embedded_ptx)]
    let ptx = nvrtc::Ptx::from_src(if major >= 8 {
        include_str!(concat!(env!("OUT_DIR"), "/compute_80.ptx"))
    } else {
        include_str!(concat!(env!("OUT_DIR"), "/compute_75.ptx"))
    });
    #[cfg(not(embedded_ptx))]
    let ptx = nvrtc::compile_ptx_with_opts(
        concat!(
            include_str!("../kernels/ops.cu"),
            "\n",
            include_str!("../kernels/flash.cu"),
            "\n",
            include_str!("../kernels/up.cu"),
            "\n",
            include_str!("../kernels/conv7.cu"),
            "\n",
            include_str!("../kernels/ada_encoder.cu"),
            "\n",
            include_str!("../kernels/short.cu")
        ),
        nvrtc::CompileOptions {
            name: Some("ops.cu".into()),
            fmad: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )
    .context("NVRTC compile ops.cu")?;
    #[cfg(embedded_sm120)]
    let module =
        if (major, minor) == (12, 0) && std::env::var("IRO_CUDA_CUBIN").as_deref() != Ok("0") {
            let image = include_bytes!(concat!(env!("OUT_DIR"), "/sm_120.cubin"));
            ctx.load_module(nvrtc::Ptx::from_binary(image.to_vec()))
                .or_else(|err| {
                    eprintln!("CUDA sm_120 image unavailable ({err}), using PTX");
                    ctx.load_module(ptx)
                })?
        } else {
            ctx.load_module(ptx)?
        };
    #[cfg(not(embedded_sm120))]
    let module = ctx.load_module(ptx)?;
    let mut f = HashMap::new();
    for name in [
        "pack16",
        "projection_residual",
        "packed_residual",
        "packed_swiglu",
        "expand_bf16",
        "bias_round",
        "modulate",
        "packed_adaln",
        "point",
        "gather",
        "slice_rows",
        "mean",
        "row_norm",
        "fp32_weight_norm",
        "layer768",
        "rope",
        "softmax",
        "softmax_cached",
        "im2col",
        "col2im",
        "conv7_input",
        "conv7_weights_half",
        "conv7_input_half",
        "conv7_weights",
        "conv7_out",
        "conv7_snake_input",
        "conv7_snake_out",
        "conv7_snake_half",
        "conv7_skip",
        "conv7_mono",
        "gaussian",
        "time_embedding",
        "transpose",
    ] {
        f.insert(name, module.load_function(name)?);
    }
    if major >= 8 {
        for name in [
            "flash64",
            "flash64_half",
            "flash64_pv16",
            "flash64_efficient",
            "flash64_k8",
            "masked_k8",
            "joint_pack",
            "joint_context",
            "joint_k8",
            "qkv_pack",
            "gated_k8",
            "cfg_gated_k8",
            "cfg_matrix_k8",
            "prefetch_k8",
            "matrix_k8",
            "packed_matrix_k8",
            "init_silu",
            "dual_swiglu",
            "ada_dual_swiglu",
            "ada_single_swiglu",
            "conv7_fused_half",
            "conv7_fused_tf32",
            "conv7_split_tf32",
            "conv1_skip_tf32",
            "col2im_ada4",
            "conv7_weights_tf32",
            "conv7_snake_input_tf32",
            "short_qkv",
            "short_swiglu",
            "long_qkv",
            "long_wo",
            "long_down",
            "ada_long_down96",
            "ada_long_wo96",
            "ada_encoder",
            "head_matrix_k8",
            "head_packed_matrix_k8",
            "ada_head_packed_matrix_k8",
            "prefix_packed_matrix_k8",
        ] {
            f.insert(name, module.load_function(name)?);
        }
    }
    let sm120 = (major, minor) == (12, 0);
    // Ada keeps the existing SGEMM attention, time schedule and GEMM
    // rounding by default. The reference schedule is a separate opt-in.
    let ada = (major, minor) == (8, 9) && std::env::var("IRO_CUDA_SM89").as_deref() != Ok("0");
    let tuned = ada
        && ctx
            .name()
            .is_ok_and(|name| name == "NVIDIA GeForce RTX 4080 SUPER")
        && lt::ada_version_matches();
    let ada_lt = match std::env::var("IRO_CUDA_SM89_LT").as_deref() {
        Ok("1") if ada => Some(lt::AdaProjection::open(false)?),
        Err(_) if tuned => lt::AdaProjection::open(true).ok(),
        _ => None,
    };
    let ada_rf = std::env::var("IRO_CUDA_SM89_RF");
    let r4 = tuned
        && ada_rf.as_deref() == Ok("1")
        && std::env::var("IRO_CUDA_SM89_R4").as_deref() != Ok("0")
        && std::env::var("IRO_CUDA_RF").as_deref() != Ok("0");
    let mut reference = (sm120 || ada && matches!(ada_rf.as_deref(), Ok("1" | "plain")))
        && std::env::var("IRO_CUDA_RF").as_deref() != Ok("0");
    let configured = std::env::var("IRO_CUDA_GEMM");
    let mut gemm = configured
        .as_deref()
        .ok()
        .or_else(|| reference.then_some("bf16text"));
    let velocity = match gemm {
        Some(mode @ ("bf16lt" | "bf16ref" | "bf16dit" | "bf16text")) => {
            match lt::Velocity::new(
                (sm120 || reference) && mode != "bf16lt",
                mode,
                ada && reference,
            ) {
                Ok(lt) => Some(lt.with_ada_r4(r4)),
                Err(err) if configured.is_err() => {
                    // Installing the optional dispatch as the default must
                    // not make an existing cuBLAS-only setup unusable.
                    eprintln!("cuBLASLt unavailable ({err:#}), using standard CUDA sampling");
                    reference = false;
                    gemm = None;
                    None
                }
                Err(err) => return Err(err),
            }
        }
        _ => None,
    };
    let packed_rf = sm120 || ada && reference && ada_rf.as_deref() == Ok("1");
    let ada_decode = r4 && packed_rf && std::env::var("IRO_CUDA_DECODE").as_deref() != Ok("0");
    let ada_encoder =
        r4 && packed_rf && std::env::var("IRO_CUDA_SM89_ENCODER").as_deref() != Ok("0");
    let flash = std::env::var("IRO_CUDA_FLASH");
    Ok(Box::new(Cuda {
        profile: Profile::open(&stream),
        stream,
        blas,
        f,
        mem: vec![None],
        free: Vec::new(),
        scratch: None,
        silu: None,
        fused_swiglu: packed_rf
            && reference
            && std::env::var("IRO_CUDA_FUSED_SWIGLU").as_deref() != Ok("0"),
        short_qkv: packed_rf
            && reference
            && std::env::var("IRO_CUDA_SHORT_QKV").as_deref() != Ok("0"),
        shared_qkv: packed_rf
            && reference
            && std::env::var("IRO_CUDA_SHARED_QKV").as_deref() != Ok("0"),
        prefix_k8: std::env::var("IRO_CUDA_PREFIX_K8").as_deref() != Ok("0"),
        long_gemm: packed_rf
            && reference
            && std::env::var("IRO_CUDA_LONG_GEMM").as_deref() != Ok("0"),
        short_swiglu: packed_rf
            && reference
            && std::env::var("IRO_CUDA_SHORT_SWIGLU").as_deref() != Ok("0"),
        packed: None,
        reuse_input: std::env::var("IRO_CUDA_REUSE_X").as_deref() != Ok("0"),
        bf16_output: matches!(
            gemm,
            Some("bf16out" | "bf16bias" | "bf16lt" | "bf16ref" | "bf16dit" | "bf16text")
        ),
        velocity,
        ada_lt,
        ada_encoder,
        encoder: if ada_encoder
            || sm120 && std::env::var("IRO_CUDA_ENCODER_LT").as_deref() == Ok("1")
        {
            match lt::Encoder::open() {
                Ok(handle) => Some(handle),
                Err(e) => {
                    eprintln!("CUDA encoder Lt unavailable ({e:#}), using cuBLAS");
                    None
                }
            }
        } else {
            None
        },
        bf16_rf_bias: gemm == Some("bf16bias"),
        reference,
        welford: std::env::var("IRO_CUDA_WELFORD").ok().map(|v| v == "1"),
        weight_norm: std::env::var("IRO_CUDA_WEIGHT_NORM").as_deref() == Ok("1"),
        legacy_gelu: std::env::var("IRO_CUDA_GELU").map_or(reference, |v| v == "legacy"),
        sm80: major >= 8,
        sm120,
        ada_half: tuned,
        packed_rf,
        decoder_fp16: false,
        decoder_tf32: DecoderTf32::Off,
        default_tf32: DecoderTf32::All,
        half_lt: None,
        tf32_lt: None,
        fast_decode: (sm120 || tuned) && std::env::var("IRO_CUDA_DECODE").as_deref() != Ok("0"),
        ada_reference: r4 && packed_rf,
        ada_swiglu_edges: r4
            && packed_rf
            && std::env::var("IRO_CUDA_SM89_SWIGLU_EDGES").as_deref() != Ok("0"),
        ada_panels: r4 && packed_rf && std::env::var("IRO_CUDA_SM89_PANELS").as_deref() != Ok("0"),
        ada_residual96: r4
            && packed_rf
            && std::env::var("IRO_CUDA_SM89_RESIDUAL96").as_deref() != Ok("0"),
        ada_mid_matrix: r4
            && packed_rf
            && std::env::var("IRO_CUDA_SM89_MID_MATRIX").as_deref() != Ok("0"),
        ada_flash: r4 && packed_rf && std::env::var("IRO_CUDA_SM89_K8").as_deref() != Ok("0"),
        ada_three: r4 && std::env::var("IRO_CUDA_SM89_M3").as_deref() != Ok("0"),
        ada_decode,
        ada_split: ada_decode && std::env::var("IRO_CUDA_SM89_SPLIT_CONV7").as_deref() != Ok("0"),
        ada_point: ada_decode && std::env::var("IRO_CUDA_SM89_CONV1").as_deref() != Ok("0"),
        ada_col: ada_decode && std::env::var("IRO_CUDA_SM89_COL2IM").as_deref() != Ok("0"),
        ada_conv: ada_decode && std::env::var("IRO_CUDA_SM89_CONV7").as_deref() != Ok("0"),
        fused_conv7: (sm120 || tuned)
            && std::env::var("IRO_CUDA_FUSED_CONV7").as_deref() != Ok("0"),
        mixed: false,
        fp16: major < 8,
        reference_flash: reference && flash.is_err(),
        ada_long_flash: if ada && flash.is_err() {
            match std::env::var("IRO_CUDA_SM89_LONG_FLASH").as_deref() {
                Ok("k8") => Some("flash64_k8"),
                Ok("efficient") => Some("flash64_efficient"),
                _ => None,
            }
        } else {
            None
        },
        head_kv: packed_rf && std::env::var("IRO_CUDA_HEAD_KV").as_deref() != Ok("0"),
        thin_adaln: (sm120 || ada) && std::env::var("IRO_CUDA_THIN_ADALN").as_deref() != Ok("0"),
        fuse_residual: packed_rf && std::env::var("IRO_CUDA_FUSE_RESIDUAL").as_deref() != Ok("0"),
        short_matrix: packed_rf && std::env::var("IRO_CUDA_SHORT_MATRIX").as_deref() != Ok("0"),
        gate_kernel: match std::env::var("IRO_CUDA_PREFETCH").as_deref() {
            Ok("2") => Some("matrix_k8"),
            Ok("1") => Some("prefetch_k8"),
            Ok(_) => Some("gated_k8"),
            Err(_) => None,
        },
        flash: match flash.as_deref() {
            Ok("1") => Some("flash64"),
            Ok("pv16") => Some("flash64_pv16"),
            Ok("efficient") => Some("flash64_efficient"),
            Ok("k8") => Some("flash64_k8"),
            _ => None,
        },
        conv7: match std::env::var("IRO_CUDA_CONV7").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        },
        recording: None,
        graph: None,
        enable_graphs: std::env::var("IRO_CUDA_GRAPHS").as_deref() != Ok("0"),
        ada_first_capture: ada && std::env::var("IRO_CUDA_FIRST_CAPTURE").as_deref() != Ok("0"),
        cached_softmax: ada && std::env::var("IRO_CUDA_CACHED_SOFTMAX").as_deref() != Ok("0"),
        ada_tile: if ada {
            std::env::var("IRO_CUDA_SM89_TILE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if tuned { 384 } else { 0 })
        } else {
            0
        },
        fold_rounds: std::env::var("IRO_CUDA_FUSE_ROUND").as_deref() != Ok("0"),
        fuse_adaln: (sm120 || ada)
            && std::env::var("IRO_CUDA_ADALN").map_or(
                ada || reference && (flash.is_err() || flash.as_deref() == Ok("k8")),
                |v| v == "1",
            ),
    }))
}

fn use_cached_softmax(enabled: bool, keys: usize, window: usize) -> bool {
    enabled && window == 0 && keys <= 2048
}

#[test]
fn cached_softmax_respects_capacity_and_local_mask() {
    for keys in [1, 256, 257, 1024, 1624, 2048] {
        assert!(use_cached_softmax(true, keys, 0));
        assert!(!use_cached_softmax(false, keys, 0));
        assert!(!use_cached_softmax(true, keys, 1));
        assert!(!use_cached_softmax(true, keys, 64));
    }
    assert!(!use_cached_softmax(true, 2049, 0));
}

type Command = (Op, Id, Id, Id, Id);
#[derive(Clone, Copy)]
struct PackedMlp {
    out: Id,
    x: Id,
    weights: [Id; 3],
    rows: usize,
}

#[derive(Clone, Copy)]
struct PackedAdaLn {
    discard: bool,
    out: Id,
    x: Id,
    table: Id,
    rows: usize,
    index: usize,
}

struct Joint {
    out: Id,
    q: Id,
    k: Id,
    v: Id,
    ctx: Vec<(Id, Id, usize)>,
    rows: usize,
    offset: usize,
    start: usize,
    keys: usize,
}

struct AttentionGate {
    ptr: u64,
    packed: bool,
    prefix: Option<(u64, u64, u32)>,
}

struct PackedAttention {
    out: Id,
    x: Id,
    weights: [Id; 6],
    branches: Vec<Vec<(Id, Id, usize)>>,
    rows: usize,
    start: usize,
    max_keys: usize,
    batch: usize,
}

#[derive(Clone, Copy)]
struct Masked {
    buffers: [Id; 4],
    rows: usize,
    heads: usize,
    keys: usize,
    padded: usize,
    spans: [u64; 4],
}

enum Fused {
    Masked(Masked),
    Qkv(PackedAttention),
    AdaLn(PackedAdaLn),
    Mlp(PackedMlp),
    Attention(Joint),
}

#[derive(Default)]
struct Recording {
    // Keep peephole passes local to each ordinary span. A fused operation
    // can read any live input and owns the scratch until its final write.
    groups: Vec<(Vec<Command>, Fused)>,
    commands: Vec<Command>,
}
impl PackedAttention {
    // Only the first guided block starts with identical copies of the same
    // projected latent. Require the exact copy suffix before the row-local
    // AdaLN. Branch contexts are still applied independently after RoPE.
    fn repeated_input(&self, span: &[Command], a: &PackedAdaLn) -> bool {
        const LEN: usize = 1500 * 1280;
        let count = self.branches.len();
        if !matches!((self.rows, count, self.batch), (4500, 3, 1) | (3000, 2, 1))
            || (a.rows, a.out, a.index) != (self.rows, self.x, 0)
            || span.len() < count
        {
            return false;
        }
        let copies = &span[span.len() - count..];
        let source = copies[0].2;
        source != a.x
            && copies.iter().enumerate().all(|(i, &cmd)| {
                matches!(cmd, (Op::Copy { src: 0, dst, len: LEN }, y, x, _, _)
                if dst == i * LEN && y == a.x && x == source)
            })
    }

    fn reads_context_or_weight(&self, id: Id) -> bool {
        self.weights.contains(&id)
            || self
                .branches
                .iter()
                .flatten()
                .any(|&(k, v, _)| k == id || v == id)
    }
}
struct Residual {
    discard: bool,
    out: Id,
    x: Id,
    table: Id,
    index: usize,
}

impl Recording {
    // The span has already been checked. AdaLN is the first remaining
    // operation and may itself be elided only after proving a later overwrite.
    fn replaced(&self, i: usize, next: &PackedAdaLn, id: Id, rows: usize) -> bool {
        ![next.x, next.table].contains(&id)
            && if next.out == id {
                next.rows >= rows
            } else {
                self.overwritten(i + 1, id, rows)
            }
    }

    // Only the immediately following Wo may consume this packed value.
    // Prove the gate or a later operation replaces the entire float buffer.
    fn feeds_projection(&self, i: usize, id: Id, rows: usize) -> bool {
        let Some((span, Fused::AdaLn(next))) = self.groups.get(i) else {
            return false;
        };
        let &[(Op::Linear { m, .. }, tmp, input, weight, _), (_, out, x, table, _)] =
            span.as_slice()
        else {
            return false;
        };
        (input, m) == (id, rows)
            && ![tmp, weight, x, table].contains(&input)
            && fuse::match_projection(span, true).is_some()
            && (out == input || self.replaced(i, next, input, m))
    }

    fn dead_projection(&self, i: usize) -> Option<Residual> {
        let (span, Fused::AdaLn(next)) = self.groups.get(i)? else {
            return None;
        };
        let &[(Op::Linear { m, .. }, tmp, ..), _] = span.as_slice() else {
            return None;
        };
        fuse::match_projection(span, true).filter(|_| self.replaced(i, next, tmp, m))
    }

    fn residual(&self, after: usize, m: PackedMlp, look_ahead: bool) -> Option<Residual> {
        let (span, Fused::AdaLn(next)) = self.groups.get(after)? else {
            return None;
        };
        let &[(
            Op::Modulate {
                rows,
                index,
                gated: true,
            },
            out,
            x,
            table,
            branch,
        )] = span.as_slice()
        else {
            return None;
        };
        if (branch, rows) != (m.out, m.rows)
            || [out, x, table].contains(&branch)
            || (!look_ahead && next.out != branch)
            || !self.replaced(after, next, branch, rows)
        {
            return None;
        }
        Some(Residual {
            discard: true,
            out,
            x,
            table,
            index,
        })
    }

    // Replay may expose every buffer to download. Stop at the first read,
    // partial write or opaque operation, including across fused groups.
    fn overwritten(&self, after: usize, id: Id, rows: usize) -> bool {
        for (span, op) in &self.groups[after..] {
            for &(cmd, dst, a, b, c) in span {
                if [a, b, c].contains(&id) {
                    return false;
                }
                if dst == id {
                    return fuse::written(cmd) >= rows * 1280;
                }
            }
            let (dst, n) = match op {
                Fused::AdaLn(a) if ![a.x, a.table].contains(&id) => (a.out, a.rows),
                Fused::Mlp(m) if m.x != id && !m.weights.contains(&id) => (m.out, m.rows),
                Fused::Qkv(q) if q.x != id && !q.reads_context_or_weight(id) => (q.out, q.rows),
                _ => return false,
            };
            if dst == id {
                return n >= rows;
            }
        }
        false
    }
}
#[test]
fn residual_needs_a_complete_overwrite_before_any_read() {
    let mut graph = Recording::default();
    let linear = (
        Op::Linear {
            m: 1500,
            n: 1280,
            k: 1280,
            bf16: true,
        },
        3,
        1,
        2,
        0,
    );
    let gate = (
        Op::Modulate {
            rows: 1500,
            index: 0,
            gated: true,
        },
        1,
        4,
        5,
        3,
    );
    let ada = PackedAdaLn {
        discard: false,
        out: 6,
        x: 1,
        table: 5,
        rows: 1500,
        index: 3,
    };
    graph.groups.push((vec![linear, gate], Fused::AdaLn(ada)));
    assert!(graph.feeds_projection(0, 1, 1500));
    assert!(!graph.feeds_projection(0, 1, 1499));
    assert!(!graph.feeds_projection(0, 2, 1500));
    graph.groups[0].0[1].1 = 7;
    // The AdaLN still reads the original attention buffer.
    assert!(!graph.feeds_projection(0, 1, 1500));
    graph.groups[0].1 = Fused::AdaLn(PackedAdaLn {
        x: 7,
        out: 1,
        ..ada
    });
    assert!(graph.feeds_projection(0, 1, 1500));
    graph.groups[0].0[1].2 = 1;
    assert!(!graph.feeds_projection(0, 1, 1500));
    graph.groups[0] = (vec![linear, gate], Fused::AdaLn(ada));
    assert!(graph.dead_projection(0).is_none());
    graph
        .groups
        .push((vec![], Fused::AdaLn(PackedAdaLn { out: 3, ..ada })));
    assert!(graph.dead_projection(0).unwrap().discard);
    graph.groups[0].1 = Fused::AdaLn(PackedAdaLn { x: 3, ..ada });
    assert!(graph.dead_projection(0).is_none());
    graph.groups[0].1 = Fused::AdaLn(PackedAdaLn {
        out: 3,
        rows: 1499,
        ..ada
    });
    assert!(graph.dead_projection(0).is_none());
    graph.groups[0] = (vec![gate], Fused::AdaLn(ada));
    let mlp = PackedMlp {
        out: 3,
        x: 6,
        weights: [7, 8, 9],
        rows: 1500,
    };
    assert!(graph.residual(0, mlp, false).is_none());
    assert!(graph.residual(0, mlp, true).is_some());
    graph.groups[0].0[0].2 = 3;
    assert!(graph.residual(0, mlp, true).is_none());
}

#[test]
fn sharing_requires_complete_identical_inputs_before_adaln() {
    let a = PackedAdaLn {
        discard: false,
        out: 3,
        x: 1,
        table: 2,
        rows: 4500,
        index: 0,
    };
    let q = PackedAttention {
        batch: 1,
        rows: 4500,
        x: a.out,
        out: 4,
        weights: [5; 6],
        start: 0,
        max_keys: 1501,
        branches: vec![vec![(6, 7, 1)], vec![], vec![]],
    };
    let len = 1500 * 1280;
    let span = [0, 1, 2].map(|i| {
        (
            Op::Copy {
                src: 0,
                dst: i * len,
                len,
            },
            a.x,
            8,
            0,
            0,
        )
    });
    let pair = PackedAttention {
        rows: 3000,
        branches: q.branches[..2].to_vec(),
        ..q
    };
    let pair_ada = PackedAdaLn { rows: 3000, ..a };
    assert!(pair.repeated_input(&span[..2], &pair_ada));
    assert!(!pair.repeated_input(&span[1..], &pair_ada));
    assert!(!pair.repeated_input(&span[..1], &pair_ada));
    assert!(!pair.repeated_input(&span[..2], &a));
    assert!(q.repeated_input(&span, &a));
    assert!(!q.repeated_input(&span[1..], &a));
    assert!(!q.repeated_input(&span, &PackedAdaLn { index: 6, ..a }));
    for cmd in [
        (span[1].0, a.x, 9, 0, 0),
        (span[1].0, 9, 8, 0, 0),
        (
            Op::Copy {
                src: 1,
                dst: len,
                len,
            },
            a.x,
            8,
            0,
            0,
        ),
        (
            Op::Copy {
                src: 0,
                dst: len,
                len: len - 1,
            },
            a.x,
            8,
            0,
            0,
        ),
        span[2],
    ] {
        assert!(!q.repeated_input(&[span[0], cmd, span[2]], &a));
    }
    assert!(!q.repeated_input(&span.map(|(op, y, ..)| (op, y, y, 0, 0)), &a));
}

#[test]
fn adaln_discard_requires_full_overwrite_before_any_read() {
    let mut graph = Recording::default();
    let ada = PackedAdaLn {
        discard: false,
        out: 3,
        x: 1,
        table: 2,
        rows: 10,
        index: 0,
    };
    graph.groups.push((vec![], Fused::AdaLn(ada)));
    assert!(graph.overwritten(0, 3, 10));
    assert!(!graph.overwritten(0, 3, 11));
    assert!(!graph.overwritten(0, 1, 10));
    assert!(!graph.overwritten(1, 3, 10));
    let copy = Op::Copy {
        src: 0,
        dst: 0,
        len: 1280,
    };
    graph.groups[0].0.push((copy, 4, 3, 0, 0));
    assert!(!graph.overwritten(0, 3, 10));
    graph.groups[0].0[0] = (copy, 3, 4, 0, 0);
    assert!(!graph.overwritten(0, 3, 10));
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecoderTf32 {
    Off,
    Conv7,
    Residual,
    Upsample,
    Late,
    Late7,
    Late96,
    All,
}

impl DecoderTf32 {
    fn parse(scope: &str) -> Result<Self> {
        Ok(match scope {
            "7" => Self::Conv7,
            "71" => Self::Residual,
            "71u" => Self::Upsample,
            "late" => Self::Late,
            "late7" => Self::Late7,
            "late96" => Self::Late96,
            "all" => Self::All,
            _ => anyhow::bail!(
                "TF32 scope (IRO_CUDA_TF32_OPS) must be 7, 71, 71u, late, late7, late96 or all"
            ),
        })
    }
    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Conv7 => "7",
            Self::Residual => "71",
            Self::Upsample => "71u",
            Self::Late => "late",
            Self::Late7 => "late7",
            Self::Late96 => "late96",
            Self::All => "all",
        }
    }
    fn conv7(self, channels: usize) -> bool {
        match self {
            Self::Off => false,
            Self::Late | Self::Late7 => matches!(channels, 96 | 192),
            Self::Late96 => channels == 96,
            _ => true,
        }
    }
    fn pointwise(self, channels: usize) -> bool {
        !matches!(self, Self::Conv7 | Self::Late7) && self.conv7(channels)
    }
    fn linear(self, n: usize, k: usize, bias: bool) -> bool {
        // Include the unfused path, so chunk length and tracing cannot
        // accidentally change which layers are eligible for TF32.
        self == Self::All
            || k == n * 7 && self.conv7(n)
            || k == n && self.pointwise(n)
            || self == Self::Upsample && n > k && !bias
    }
}

#[test]
fn late_tf32_decoder_products() {
    use DecoderTf32::*;
    for mode in [Late, Late7, Late96] {
        for c in [96, 192, 384, 768] {
            let seven = c == 96 || c == 192 && mode != Late96;
            let one = seven && mode != Late7;
            assert_eq!(mode.conv7(c), seven);
            assert_eq!(mode.pointwise(c), one);
            assert_eq!(mode.linear(c, c * 7, true), seven);
            assert_eq!(mode.linear(c, c, true), one);
        }
        for (n, k, bias) in [
            (1024, 32, true),
            (1536, 7 * 1024, true),
            (24 * 768, 1536, false),
            (20 * 384, 768, false),
            (16 * 192, 384, false),
            (4 * 96, 192, false),
            (1, 7 * 96, true),
        ] {
            assert!(!mode.linear(n, k, bias));
        }
    }
}

struct Cuda {
    // A graph may reference every buffer, scratch and cuBLAS workspace. Drop
    // this first. Never retain a graph if its storage can be released.
    graph: Option<CudaGraph>,
    velocity: Option<lt::Velocity>,
    ada_lt: Option<lt::AdaProjection>,
    ada_long_flash: Option<&'static str>,
    encoder: Option<lt::Encoder>,
    half_lt: Option<lt::Decoder>,
    tf32_lt: Option<lt::Decoder>,
    profile: Option<Box<Profile>>,
    recording: Option<Recording>,
    enable_graphs: bool,
    ada_first_capture: bool,
    cached_softmax: bool,
    ada_tile: usize,
    fold_rounds: bool,
    fuse_adaln: bool,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    f: HashMap<&'static str, CudaFunction>,
    mem: Vec<Option<CudaSlice<u8>>>,
    free: Vec<Id>,
    scratch: Option<CudaSlice<u8>>,
    silu: Option<CudaSlice<u16>>,
    fused_swiglu: bool,
    short_qkv: bool,
    shared_qkv: bool,
    prefix_k8: bool,
    long_gemm: bool,
    short_swiglu: bool,
    // Only one cached projection input. No extra storage. Invalidate before
    // writing its source ID, reusing scratch, or changing graph execution.
    packed: Option<(Id, usize)>,
    reuse_input: bool,
    bf16_output: bool,
    bf16_rf_bias: bool,
    reference: bool,
    reference_flash: bool,
    short_matrix: bool,
    head_kv: bool,
    thin_adaln: bool,
    fuse_residual: bool,
    gate_kernel: Option<&'static str>,
    welford: Option<bool>,
    weight_norm: bool,
    legacy_gelu: bool,
    sm80: bool,
    sm120: bool,
    ada_half: bool,
    packed_rf: bool,
    decoder_fp16: bool,
    decoder_tf32: DecoderTf32,
    default_tf32: DecoderTf32,
    fast_decode: bool,
    ada_decode: bool,
    ada_three: bool,
    ada_flash: bool,
    ada_reference: bool,
    ada_panels: bool,
    ada_swiglu_edges: bool,
    ada_residual96: bool,
    ada_encoder: bool,
    ada_mid_matrix: bool,
    ada_conv: bool,
    ada_split: bool,
    ada_point: bool,
    ada_col: bool,
    fused_conv7: bool,
    mixed: bool,
    fp16: bool,
    flash: Option<&'static str>,
    conv7: Option<bool>,
}

// Shape validation also protects C++ signed indexing in the CUDA kernels.
fn size(dims: &[usize]) -> Result<usize> {
    let mut n = 1;
    for &d in dims {
        ensure!(
            d > 0 && d <= i32::MAX as usize / n,
            "invalid CUDA shape {dims:?}"
        );
        n *= d;
    }
    Ok(n)
}

macro_rules! measure {
    ($s:expr, $name:expr, $call:expr, $submit:expr) => {{
        let start = match &mut $s.profile {
            Some(p) => p.begin($name, $call)?,
            None => None,
        };
        $submit;
        if let (Some(p), Some(start)) = (&mut $s.profile, start) {
            p.end(start)?;
        }
    }};
}

macro_rules! launch {
    ($s:expr,$name:expr,$count:expr,$($arg:expr),+ $(,)?) => {{
        launch!(@block $s,$name,$count,256,$($arg),+);
    }};
    (@block $s:expr,$name:expr,$count:expr,$block:expr,$($arg:expr),+ $(,)?) => {{
        let block=$block;
        let cfg=LaunchConfig{grid_dim:(($count).div_ceil(block) as u32,1,1),block_dim:(block as u32,1,1),shared_mem_bytes:0};
        // Signatures correspond to kernels/ops.cu. All device addresses are
        // owned by self until the last enqueued user on this stream finishes.
        measure!($s, $name, Call::Kernel,
            unsafe { $s.stream.launch_builder(&$s.f[$name])$(.arg(&$arg))+.launch(cfg) }
                .context($name)?);
    }};
}

impl Cuda {
    fn run_adaln(&mut self, op: PackedAdaLn, packed: u64) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        let PackedAdaLn {
            discard,
            out,
            x,
            table,
            rows,
            index,
        } = op;
        ensure!(index < 72 && index.is_multiple_of(3), "invalid AdaLN index");
        ensure!(out != x && out != table, "overlapping AdaLN buffers");
        let len = size(&[rows, 1280])?;
        let y = if discard { 0 } else { self.fp(out, len)? };
        let a = self.fp(x, len)?;
        let w = self.fp(table, 72 * 1280)? + (index * 1280 * 4) as u64;
        if self.packed.is_some_and(|(id, _)| id == out) {
            self.packed = None;
        }
        if let Some(p) = &mut self.profile {
            p.tag("AdaLN", [rows, 1280, 0]);
        }
        // One warp owns a row. Spread small grids over more SMs.
        launch!(
            @block self,
            "packed_adaln",
            rows * 32,
            if self.thin_adaln && rows <= 384 { 32 } else { 256 },
            y,
            a,
            w,
            rows as u32,
            packed
        );
        Ok(())
    }

    fn supports_joint_k8(&self) -> bool {
        self.packed_rf
            && self.mixed
            && !self.fp16
            && (self.reference_flash || self.flash == Some("flash64_k8"))
    }
    fn run_masked(&mut self, op: Masked) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        let Masked {
            buffers: [out, q, k, v],
            rows,
            heads,
            keys,
            padded,
            spans: [a, b, c, d],
        } = op;
        let len = size(&[rows, heads, 64])?;
        let kvlen = size(&[keys, heads, 64])?;
        let y = self.fp(out, len)?;
        let q = self.fp(q, len)?;
        let k = self.fp(k, kvlen)?;
        let v = self.fp(v, kvlen)?;
        if self.packed.is_some_and(|(id, _)| id == out) {
            self.packed = None;
        }
        if let Some(p) = &mut self.profile {
            p.tag("MaskedAttention", [rows, padded, heads]);
        }
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(64) as u32, heads as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // Only the all-valid speaker/prefix attention uses empty gaps.
        // The recorded shape also selects K16 on graph replay.
        if padded == keys {
            measure!(self, "flash64_efficient", Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f["flash64_efficient"])
                    .arg(&y)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&(rows as u32))
                    .arg(&(keys as u32))
                    .arg(&(heads as u32))
                    .arg(&0u32)
                    .launch(cfg)?;
            });
            return Ok(());
        }
        measure!(self, "masked_k8", Call::Kernel, unsafe {
            self.stream
                .launch_builder(&self.f["masked_k8"])
                .arg(&y)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&(rows as u32))
                .arg(&(padded as u32))
                .arg(&(heads as u32))
                .arg(&a)
                .arg(&b)
                .arg(&c)
                .arg(&d)
                .launch(cfg)?;
        });
        Ok(())
    }
    fn run_joint(&mut self, op: &Joint) -> Result<()> {
        const D: usize = 1280;
        self.stream.context().bind_to_thread()?;
        let end = op
            .offset
            .checked_add(op.rows)
            .context("branch rows overflow")?;
        let used = size(&[end, D])?;
        let offset = (op.offset * D * 4) as u64;
        let q = self.fp(op.q, used)? + offset;
        let k = self.fp(op.k, used)? + offset;
        let v = self.fp(op.v, used)? + offset;
        let y = self.fp(op.out, used)? + offset;
        let pairs = op.rows * D / 2;
        self.packed = None;
        let pq = self.workspace((op.rows + 2 * op.keys) * D * 2)?;
        let pk = pq + (op.rows * D * 2) as u64;
        let pv = pk + (op.keys * D * 2) as u64;
        if let Some(p) = &mut self.profile {
            p.tag("JointAttention", [op.rows, op.keys, 20]);
        }
        launch!(
            self,
            "joint_pack",
            pairs,
            pq,
            pk,
            pv,
            q,
            k,
            v,
            pairs as u32,
            10000f32,
            op.start as f32
        );
        self.branch_attention(y, [pq, pk, pv], op.rows, op.keys, &op.ctx, None)
    }
    fn pack_context(
        &mut self,
        pk: u64,
        pv: u64,
        rows: usize,
        ctx: &[(Id, Id, usize)],
    ) -> Result<()> {
        const D: usize = 1280;
        let mut dst = (rows * D * 2) as u64;
        for &(key, value, n) in ctx {
            let len = n * D;
            let src_k = self.fp(key, len)?;
            let src_v = self.fp(value, len)?;
            launch!(
                self,
                "joint_context",
                len / 2,
                pk + dst,
                pv + dst,
                src_k,
                src_v,
                (len / 2) as u32
            );
            dst += (len * 2) as u64;
        }
        Ok(())
    }
    fn head_layout(&self, rows: usize) -> bool {
        self.head_kv
            && self.gate_kernel.is_none()
            && (rows >= 1024 || self.ada_mid_matrix && matches!(rows, 375 | 750))
    }
    fn branch_attention(
        &mut self,
        y: u64,
        [pq, pk, pv]: [u64; 3],
        rows: usize,
        keys: usize,
        ctx: &[(Id, Id, usize)],
        gate: Option<AttentionGate>,
    ) -> Result<()> {
        self.pack_context(pk, pv, rows, ctx)?;
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(64) as u32, 20, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let packed = gate.as_ref().is_some_and(|g| g.packed);
        let name = if gate.as_ref().is_some_and(|g| g.prefix.is_some()) {
            "prefix_packed_matrix_k8"
        } else if gate.is_some() && self.head_layout(rows) {
            if packed && self.ada_flash && rows == 1500 && matches!(keys, 1500 | 1610 | 1624) {
                "ada_head_packed_matrix_k8"
            } else if packed {
                "head_packed_matrix_k8"
            } else {
                "head_matrix_k8"
            }
        } else if packed {
            "packed_matrix_k8"
        } else if gate.is_some() {
            self.gate_kernel.unwrap_or(
                if rows >= 1024
                    || (rows <= 256 && self.short_matrix)
                    || (self.ada_mid_matrix && (257..1024).contains(&rows))
                {
                    "matrix_k8"
                } else {
                    "gated_k8"
                },
            )
        } else {
            "joint_k8"
        };
        measure!(self, name, Call::Kernel, unsafe {
            let mut call = self.stream.launch_builder(&self.f[name]);
            let (rows, keys) = (rows as u32, keys as u32);
            call.arg(&y)
                .arg(&pq)
                .arg(&pk)
                .arg(&pv)
                .arg(&rows)
                .arg(&keys);
            if let Some(g) = &gate {
                call.arg(&g.ptr);
                if let Some((acc, stats, resume)) = &g.prefix {
                    call.arg(acc).arg(stats).arg(resume);
                }
            }
            call.launch(cfg)?;
        });
        Ok(())
    }
    fn projection_prefix(&self, rows: usize) -> usize {
        if let Some(lt) = &self.velocity {
            let bytes = lt.dit_workspace(rows);
            if bytes > lt::DIT_WORKSPACE {
                return bytes;
            }
        }
        if rows <= 288 {
            lt::DIT_WORKSPACE
        } else {
            0
        }
    }
    fn projection_workspace(&mut self, rows: usize, bytes: usize) -> Result<(u64, u64)> {
        // Preserve the short DiT split-K reductions. The workspace prefix
        // is disjoint from the packed inputs and outputs during replay.
        let prefix = self.projection_prefix(rows);
        let base = self.workspace(bytes + prefix)?;
        Ok((base + prefix as u64, base))
    }
    fn run_qkv(
        &mut self,
        op: &PackedAttention,
        ada: Option<PackedAdaLn>,
        packed_out: bool,
        shared: bool,
    ) -> Result<()> {
        const D: usize = 1280;
        self.stream.context().bind_to_thread()?;
        let m = op.rows;
        let rows = m / op.branches.len();
        let len = size(&[m, D])?;
        let y = self.fp(op.out, len)?;
        let x = self.fp(op.x, len)?;
        let [q, k, v, g, qw, kw] = op.weights;
        let qw = self.fp(qw, D)?;
        let kw = self.fp(kw, D)?;
        let slot = (len * 2) as u64;
        let row_bytes = (D * 2) as u64;
        // Store shared projections in the last branch's slots. In the
        // packed path each attention overwrites its own Q only after the
        // pack kernel has read it, including the last consumer.
        let projected = if shared { rows } else { m };
        let raw = (m - projected) as u64 * row_bytes;
        // One shared X for four GEMMs, followed by one or more compact
        // SDPA branches in the same slot. All addresses are 256B aligned.
        self.packed = None;
        let scratch = (4 * m + m.max(op.batch * (rows + 2 * op.max_keys))) * D * 2;
        // Per head, store 64 FP32 numerator values and four (max, sum)
        // pairs. Never spill into the next live K/V slot or grow the
        // existing 64 MiB allocation during capture.
        let extra = if shared
            && m == 3000
            && packed_out
            && self.prefix_k8
            && self.head_layout(rows)
            && scratch + rows * 20 * 72 * 4 <= 64 << 20
        {
            rows * 20 * 72 * 4
        } else {
            0
        };
        let (base, work) = self.projection_workspace(m, scratch + extra)?;
        let [q0, k0, v0, g0, pq] = [0, 1, 2, 3, 4].map(|i| base + i * slot);
        if let Some(ada) = ada {
            self.run_adaln(ada, pq)?;
        }
        if let Some(p) = &mut self.profile {
            p.tag("PackedQkv", [projected, D, D]);
        }
        if ada.is_none() {
            launch!(self, "pack16", len, pq, x, len as u32, 0u32);
        }
        // Four weights share the same input. Keep the three split-K
        // partitions for short DiT and the original K order for long DiT.
        let short = self.short_qkv
            && (193..=240).contains(&m)
            && self.velocity.as_ref().is_some_and(|lt| lt.dit(m, D, D));
        if short || (self.long_gemm && (matches!(m, 1500 | 4500) || m == 3000 && self.ada_three)) {
            let [q, k, v, g] = [q, k, v, g].map(|id| self.ptr(id, 2 * D * D));
            let (q, k, v, g) = (q?, k?, v?, g?);
            let (name, width, height) = if short {
                ("short_qkv", 64, 80)
            } else {
                ("long_qkv", 128, 128)
            };
            let cfg = LaunchConfig {
                grid_dim: if self.ada_panels && !short && matches!(projected, 1500 | 3000) {
                    (projected.div_ceil(height) as u32, (D / width) as u32, 4)
                } else {
                    ((D / width) as u32, projected.div_ceil(height) as u32, 4)
                },
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            measure!(self, name, Call::Kernel, unsafe {
                let mut call = self.stream.launch_builder(&self.f[name]);
                let (dst, count, stride) = (q0 + raw, projected as u32, m as u32);
                call.arg(&dst)
                    .arg(&pq)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&g)
                    .arg(&count);
                if !short {
                    call.arg(&stride);
                }
                call.launch(cfg)?;
            });
        } else {
            for (id, dst) in [(q, q0), (k, k0), (v, v0), (g, g0)] {
                let w = self.ptr(id, 2 * D * D)?;
                self.packed_projection("gemm_qkv", [projected, D, D], w, pq, dst + raw, work)?;
            }
        }
        let pk = pq + (op.batch * rows) as u64 * row_bytes;
        let kv_bytes = op.max_keys as u64 * row_bytes;
        let pv = pk + op.batch as u64 * kv_bytes;
        let pairs = rows * D / 2;
        for (j, branches) in op.branches.chunks(op.batch).enumerate() {
            let shift = (j * op.batch * rows) as u64 * row_bytes;
            let read = if shared { raw } else { shift };
            let mut keys = [0u32; 3];
            // Match ContextSpans in flash.cu. Unused entries have zero length.
            let mut spans = [[[0u64; 3]; 5]; 3];
            for (z, ctx) in branches.iter().enumerate() {
                keys[z] = rows as u32;
                for (slot, &(k, v, n)) in spans[z].iter_mut().zip(ctx) {
                    let len = n * D;
                    *slot = [self.fp(k, len)?, self.fp(v, len)?, (len / 2) as u64];
                    keys[z] += n as u32;
                }
            }
            let max_keys = *keys.iter().max().unwrap() as usize;
            if let Some(p) = &mut self.profile {
                p.tag("PackedAttention", [rows, max_keys, 20 * op.batch]);
            }
            let cfg = LaunchConfig {
                grid_dim: ((max_keys * D / 2).div_ceil(256) as u32, 1, op.batch as u32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let head_keys = if op.batch == 1 && self.head_layout(rows) {
                keys[0]
            } else {
                0
            };
            measure!(self, "qkv_pack", Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f["qkv_pack"])
                    .arg(&pq)
                    .arg(&pk)
                    .arg(&pv)
                    .arg(&(q0 + read))
                    .arg(&(k0 + read))
                    .arg(&(v0 + read))
                    .arg(&qw)
                    .arg(&kw)
                    .arg(&(pairs as u32))
                    .arg(&10000f32)
                    .arg(&(op.start as f32))
                    .arg(&((op.max_keys * D / 2) as u32))
                    .arg(&spans)
                    .arg(&head_keys)
                    .launch(cfg)?;
            });
            if op.batch == 1 {
                self.branch_attention(
                    if packed_out {
                        q0 + shift
                    } else {
                        y + 2 * shift
                    },
                    [pq, pk, pv],
                    rows,
                    keys[0] as usize,
                    &[],
                    Some(AttentionGate {
                        ptr: g0 + read,
                        packed: packed_out,
                        // Three branches have two spare slots before raw K/V.
                        // For two branches append state after the whole pack.
                        prefix: if extra != 0 {
                            let p = base + scratch as u64;
                            Some((p, p + (rows * D * 4) as u64, u32::from(j != 0)))
                        } else {
                            (shared && m == 4500 && packed_out && head_keys != 0 && self.prefix_k8)
                                .then_some((k0, v0, u32::from(j != 0)))
                        },
                    }),
                )?;
                continue;
            }
            // The batch contains every branch. Reserve equal K/V strides but
            // never append padding to the logical sequence.
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(64) as u32, 20, op.batch as u32),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let name = if self.short_matrix && self.gate_kernel.is_none() {
                "cfg_matrix_k8"
            } else {
                "cfg_gated_k8"
            };
            measure!(self, name, Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f[name])
                    .arg(&y)
                    .arg(&pq)
                    .arg(&pk)
                    .arg(&pv)
                    .arg(&(rows as u32))
                    .arg(&(op.max_keys as u32))
                    .arg(&g0)
                    .arg(&keys[0])
                    .arg(&keys[1])
                    .arg(&keys[2])
                    .launch(cfg)?;
            });
        }
        if packed_out {
            // qkv_pack has consumed each Q slice before attention replaces
            // it. With no Lt prefix q0 is the packed input at workspace base.
            self.packed = Some((op.out, len));
        }
        Ok(())
    }
    // The eager pass runs before capture and owns this immutable table
    // until after all graphs on the backend have been released.
    fn silu_table(&mut self) -> Result<Option<u64>> {
        if self.silu.is_none() {
            let Ok(mut table) = (unsafe { self.stream.alloc::<u16>(65536) }) else {
                self.fused_swiglu = false;
                self.short_swiglu = false;
                return Ok(None);
            };
            let cfg = LaunchConfig {
                grid_dim: (256, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.stream
                    .launch_builder(&self.f["init_silu"])
                    .arg(&mut table)
                    .launch(cfg)?;
            }
            if let Some(p) = &mut self.profile {
                p.allocations += 1;
                p.workspace += 131072;
            }
            self.silu = Some(table);
        }
        Ok(self.silu.as_ref().map(|t| t.device_ptr(&self.stream).0))
    }
    fn run_mlp(
        &mut self,
        op: PackedMlp,
        ada: Option<PackedAdaLn>,
        residual: Option<Residual>,
    ) -> Result<()> {
        const D: usize = 1280;
        const H: usize = 3680;
        let PackedMlp {
            out,
            x,
            weights,
            rows,
        } = op;
        ensure!(
            out != x && !weights.contains(&out),
            "CUDA MLP requires distinct output"
        );
        self.stream.context().bind_to_thread()?;
        let len = size(&[rows, D])?;
        let hidden = size(&[rows, H])?;
        let y = self.fp(out, len)?;
        let input = self.fp(x, len)?;
        let [w1, w3, w2] = weights.map(|id| self.ptr(id, 2 * D * H));
        let (w1, w3, w2) = (w1?, w3?, w2?);
        // Temporarily pack X into the distinct FP32 output. Once SwiGLU
        // consumes up, reuse that slot for the BF16 down projection. Both
        // hidden slots together fit 64 MiB even for three 1500-row branches.
        let branch = (2 * hidden).next_multiple_of(256);
        self.packed = None;
        let (gate, work) = self.projection_workspace(rows, 2 * branch)?;
        let up = gate + branch as u64;
        if let Some(ada) = ada {
            self.run_adaln(ada, y)?;
        }
        if let Some(p) = &mut self.profile {
            p.tag("PackedMLP", [rows, H, D]);
        }
        if ada.is_none() {
            launch!(self, "pack16", len, y, input, len as u32, 0u32);
        }
        let short = self.short_swiglu
            && (65..=80).contains(&rows)
            && self.velocity.as_ref().is_some_and(|lt| lt.dit(rows, H, D));
        let table = if short
            || self.fused_swiglu && (matches!(rows, 1500 | 4500) || rows == 3000 && self.ada_three)
        {
            self.silu_table()?
        } else {
            None
        };
        if let Some(lut) = table {
            let (name, tile, height, threads) = if short {
                ("short_swiglu", 32, 80, 64)
            } else if rows == 1500 && self.ada_swiglu_edges {
                ("ada_single_swiglu", 64, 128, 128)
            } else if rows == 3000 && self.ada_swiglu_edges {
                ("ada_dual_swiglu", 64, 128, 128)
            } else {
                ("dual_swiglu", 64, 128, 128)
            };
            let cfg = LaunchConfig {
                grid_dim: (H.div_ceil(tile) as u32, rows.div_ceil(height) as u32, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            // Both kernels round each product before the SiLU lookup and
            // emit just the BF16 input for the down projection.
            measure!(self, name, Call::Kernel, unsafe {
                let mut call = self.stream.launch_builder(&self.f[name]);
                call.arg(&gate)
                    .arg(&y)
                    .arg(&w1)
                    .arg(&w3)
                    .arg(&(rows as u32))
                    .arg(&lut)
                    .launch(cfg)?;
            });
        } else {
            self.packed_projection("gemm_up", [rows, H, D], w1, y, gate, work)?;
            self.packed_projection("gemm_up", [rows, H, D], w3, y, up, work)?;
            launch!(
                self,
                "packed_swiglu",
                hidden / 4,
                gate,
                up,
                (hidden / 4) as u32
            );
        }
        if let Some(r) = residual.as_ref().filter(|r| {
            self.long_gemm
                && (matches!(rows, 1500 | 4500) || rows == 3000 && self.ada_three)
                && r.discard
                && r.out != weights[2]
        }) {
            return self.long_residual("long_down", rows, gate, w2, r);
        }
        self.packed_projection("gemm_down", [rows, D, H], w2, gate, up, work)?;
        if let Some(r) = residual {
            let dst = self.fp(r.out, len)?;
            let x = self.fp(r.x, len)?;
            let gate = self.fp(r.table, 72 * D)? + ((r.index + 2) * D * 4) as u64;
            launch!(self, "packed_residual", len, dst, x, gate, up, len as u32);
        } else {
            launch!(self, "expand_bf16", len, y, up, 0u64, len as u32, D as u32);
        }
        Ok(())
    }
    // Both projections consume packed workspace input. Only fuse when
    // the float projection is dead and the final output cannot alias W.
    fn long_residual(
        &mut self,
        name: &'static str,
        rows: usize,
        input: u64,
        weight: u64,
        r: &Residual,
    ) -> Result<()> {
        const D: usize = 1280;
        let dst = self.fp(r.out, rows * D)?;
        let skip = self.fp(r.x, rows * D)?;
        let gate = self.fp(r.table, 72 * D)? + ((r.index + 2) * D * 4) as u64;
        // 160 CTAs fill two waves on the 80-SM device. 3000-row
        // measurements did not justify changing the 128-row tile.
        let (name, height) = match (self.ada_residual96, rows, name) {
            (true, 1500, "long_down") => ("ada_long_down96", 96),
            (true, 1500, "long_wo") => ("ada_long_wo96", 96),
            _ => (name, 128),
        };
        let cfg = LaunchConfig {
            grid_dim: if self.ada_panels
                && matches!(rows, 1500 | 3000)
                && matches!(name, "long_down" | "ada_long_down96")
            {
                (rows.div_ceil(height) as u32, (D / 128) as u32, 1)
            } else {
                ((D / 128) as u32, rows.div_ceil(height) as u32, 1)
            },
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        measure!(self, name, Call::Kernel, unsafe {
            self.stream
                .launch_builder(&self.f[name])
                .arg(&dst)
                .arg(&input)
                .arg(&weight)
                .arg(&skip)
                .arg(&gate)
                .arg(&(rows as u32))
                .launch(cfg)?;
        });
        if self.packed.is_some_and(|(id, _)| id == r.out) {
            self.packed = None;
        }
        Ok(())
    }

    fn packed_projection(
        &mut self,
        name: &'static str,
        [rows, n, k]: [usize; 3],
        w: u64,
        src: u64,
        dst: u64,
        work: u64,
    ) -> Result<()> {
        if let Some(lt) = &mut self.velocity {
            if lt.prepare_packed([rows, n, k]) {
                measure!(
                    self,
                    if n == 3680 {
                        "lt_ada_up"
                    } else if rows >= 1500 {
                        "lt_long_down"
                    } else {
                        "lt_short_packed"
                    },
                    Call::Blas,
                    unsafe {
                        lt.run(&self.stream, [rows, n, k], w, src, dst, 0, 0, 0)?;
                    }
                );
                return Ok(());
            }
        }
        let prefix = self.projection_prefix(rows);
        if prefix != 0 {
            if let Some(lt) = self.velocity.as_mut().filter(|v| v.dit(rows, n, k)) {
                measure!(self, "packed_dit", Call::Blas, unsafe {
                    lt.run(&self.stream, [rows, n, k], w, src, dst, 0, work, prefix)?;
                });
                return Ok(());
            }
        }
        measure!(self, name, Call::Blas, unsafe {
            cublas::result::gemm_ex(
                *self.blas.handle(),
                T,
                N,
                n as i32,
                rows as i32,
                k as i32,
                (&1f32 as *const f32).cast(),
                w as _,
                CUDA_R_16BF,
                k as i32,
                src as _,
                CUDA_R_16BF,
                k as i32,
                (&0f32 as *const f32).cast(),
                dst as _,
                CUDA_R_16BF,
                n as i32,
                CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn residual_conv7(
        &mut self,
        out: Id,
        x: Id,
        w: Id,
        b: Id,
        rows: usize,
        channels: usize,
        dilation: usize,
        snake: Option<[u64; 2]>,
    ) -> Result<bool> {
        // A shorter tail tile must not swap the [tap,channel] reduction
        // for im2col's [channel,tap] before subsequent TF32 roundings.
        let tf32_tail = self.decoder_tf32 != DecoderTf32::Off && matches!(channels, 96 | 192);
        if !self.conv7.unwrap_or(
            self.decoder_fp16
                || tf32_tail
                || channels <= 384 && rows.saturating_mul(channels) >= 2 * 1024 * 1024,
        ) || !matches!(channels, 96 | 192 | 384 | 768)
            || !matches!(dilation, 1 | 3 | 9)
        {
            return Ok(false);
        }
        self.recording = None;
        ensure!(
            out != x && out != w && out != b,
            "CUDA convolution requires distinct output"
        );
        self.stream.context().bind_to_thread()?;
        let len = size(&[rows, channels])?;
        let wlen = channels * channels * 7;
        let x = self.fp(x, len)?;
        let y = self.fp(out, len)?;
        let w = self.fp(w, wlen)?;
        let bias = self.fp(b, channels)?;
        // Keep the entire scratch allocation within 64 MiB including weights
        // and the six trailing lookahead rows of the final window.
        let max_pitch =
            (((64 << 20) / 4 - wlen - 6 * channels) / (2 * channels * dilation)) / 7 * 7;
        let pitch = (rows.div_ceil(dilation) + 6)
            .next_multiple_of(7)
            .min(max_pitch);
        let chunk = (pitch - 6) * dilation;
        let groups = pitch * dilation / 7;
        // Optional: round the number of SGEMM columns, not the phase
        // stride. The extra windows are never copied out. Leave room for
        // all six lookahead rows without increasing the allocated bucket.
        let groups = if self.sm120
            && channels == 96
            && snake.is_some()
            && std::env::var("IRO_CUDA_CONV7_PAD").as_deref() == Ok("1")
        {
            let elements = |n| wlen + (14 * n + 6) * channels;
            let padded = groups.next_multiple_of(16);
            if elements(padded) <= elements(groups).next_power_of_two() {
                padded
            } else {
                groups
            }
        } else {
            groups
        };
        let input = (groups * 7 + 6) * channels;
        let output = groups * 7 * channels;
        self.packed = None;
        let half = self.decoder_fp16;
        let bytes = if half { 2 } else { 4 };
        // Use the reduction order observed for each cuBLAS shape. The
        // 14400x384 window uses three 896-element FP32 partial sums.
        let tf = match (channels, rows) {
            (96, 22528 | 33280 | 48000 | 66048) | (192, 11264 | 16640 | 24000 | 33024) => {
                self.ada_conv
            }
            (384, 14400) => self.ada_split,
            _ => false,
        } && !half
            && self.reference_schedule()
            && self.decoder_tf32 == DecoderTf32::All
            && snake.is_some()
            && self.tf32_lt.is_none();
        let fused = snake.filter(|_| half && self.fused_conv7 || tf);
        let temp_bytes = if fused.is_some() { 0 } else { 4 * output };
        let weights = self.workspace(bytes * (wlen + input) + temp_bytes)?;
        let packed = weights + (wlen * bytes) as u64;
        let temp = packed + (input * bytes) as u64;
        let c = channels as i32;
        if let Some(p) = &mut self.profile {
            p.tag("Conv7", [rows, channels, dilation]);
        }
        if half {
            launch!(self, "conv7_weights_half", wlen, weights, w, wlen as u32, c);
        } else if tf {
            launch!(self, "conv7_weights_tf32", wlen, weights, w, wlen as u32, c);
        } else {
            launch!(self, "conv7_weights", wlen, weights, w, wlen as u32, c);
        }
        for start in (0..rows).step_by(chunk) {
            let n = (rows - start).min(chunk) * channels;
            if half {
                let alpha = snake.map_or(0u64, |pair| pair[0]);
                launch!(
                    self,
                    "conv7_input_half",
                    input,
                    packed,
                    x,
                    alpha,
                    input as u32,
                    rows as u32,
                    c,
                    start as u32,
                    pitch as u32,
                    dilation as u32
                );
            } else if let Some([alpha, _]) = snake {
                let pack = if tf {
                    "conv7_snake_input_tf32"
                } else {
                    "conv7_snake_input"
                };
                launch!(
                    self,
                    pack,
                    input,
                    packed,
                    x,
                    alpha,
                    input as u32,
                    rows as u32,
                    c,
                    start as u32,
                    pitch as u32,
                    dilation as u32
                );
            } else {
                launch!(
                    self,
                    "conv7_input",
                    input / 4,
                    packed,
                    x,
                    (input / 4) as u32,
                    rows as u32,
                    c / 4,
                    start as u32,
                    pitch as u32,
                    dilation as u32
                );
            }
            if let Some([_, alpha]) = fused {
                // The padded phase pack contains six additional rows, so
                // every window can read all 7*C elements without im2col.
                let cfg = LaunchConfig {
                    grid_dim: (
                        (pitch * dilation).div_ceil(64) as u32,
                        (channels / 96) as u32,
                        1,
                    ),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let target = y + (start * channels * bytes) as u64;
                let kernel = match (tf, channels) {
                    (true, 384) => "conv7_split_tf32",
                    (true, _) => "conv7_fused_tf32",
                    _ => "conv7_fused_half",
                };
                measure!(self, kernel, Call::Kernel, unsafe {
                    self.stream
                        .launch_builder(&self.f[kernel])
                        .arg(&target)
                        .arg(&packed)
                        .arg(&weights)
                        .arg(&bias)
                        .arg(&alpha)
                        .arg(&((n / channels) as u32))
                        .arg(&c)
                        .arg(&(pitch as u32))
                        .arg(&(dilation as u32))
                        .launch(cfg)?;
                });
                continue;
            }
            // Seven interleaved output columns share W. A reads [out,K,C],
            // B_k starts k rows later and advances seven at a time. C writes
            // every seventh row. Half input strides are in elements, but
            // the output byte offset is always based on FP32.
            for tap in 0..7u64 {
                let offset = tap * (channels * 4) as u64;
                if half {
                    measure!(self, "conv7_fp16_lt", Call::Blas, unsafe {
                        self.half_lt.as_mut().unwrap().run(
                            &self.stream,
                            [groups, channels, 7 * channels, 7 * channels],
                            weights,
                            packed + offset / 2,
                            temp + offset,
                        )?;
                    });
                    continue;
                }
                if self.decoder_tf32.conv7(channels) {
                    if let Some(lt) = &mut self.tf32_lt {
                        measure!(self, "conv7_tf32_lt", Call::Blas, unsafe {
                            lt.run(
                                &self.stream,
                                [groups, channels, 7 * channels, 7 * channels],
                                weights,
                                packed + offset,
                                temp + offset,
                            )?;
                        });
                        continue;
                    }
                    measure!(self, "conv7_tf32", Call::Blas, unsafe {
                        cublas::result::gemm_ex(
                            *self.blas.handle(),
                            T,
                            N,
                            c,
                            groups as i32,
                            7 * c,
                            (&1f32 as *const f32).cast(),
                            weights as _,
                            CUDA_R_32F,
                            7 * c,
                            (packed + offset) as _,
                            CUDA_R_32F,
                            7 * c,
                            (&0f32 as *const f32).cast(),
                            (temp + offset) as _,
                            CUDA_R_32F,
                            7 * c,
                            CUBLAS_COMPUTE_32F_FAST_TF32,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )?;
                    });
                    continue;
                }
                measure!(self, "sgemm", Call::Blas, unsafe {
                    cublas::result::sgemm(
                        *self.blas.handle(),
                        T,
                        N,
                        c,
                        groups as i32,
                        7 * c,
                        &1.,
                        weights as _,
                        7 * c,
                        (packed + offset) as _,
                        7 * c,
                        &0.,
                        (temp + offset) as _,
                        7 * c,
                    )?;
                });
            }
            let dest = y + (start * channels * 4) as u64;
            if let Some([_, alpha]) = snake.filter(|_| half) {
                let target = y + (start * channels * 2) as u64;
                launch!(
                    self,
                    "conv7_snake_half",
                    n,
                    target,
                    temp,
                    bias,
                    alpha,
                    n as u32,
                    c,
                    pitch as u32,
                    dilation as u32
                );
            } else if let Some([_, alpha]) = snake {
                launch!(
                    self,
                    "conv7_snake_out",
                    n,
                    dest,
                    temp,
                    bias,
                    alpha,
                    n as u32,
                    c,
                    pitch as u32,
                    dilation as u32
                );
            } else {
                launch!(
                    self,
                    "conv7_out",
                    n / 4,
                    dest,
                    temp,
                    bias,
                    (n / 4) as u32,
                    c / 4,
                    pitch as u32,
                    dilation as u32
                );
            }
        }
        Ok(true)
    }
    fn mem(&self, id: Id) -> Result<&CudaSlice<u8>> {
        self.mem
            .get(id)
            .and_then(Option::as_ref)
            .context("unknown CUDA buffer")
    }
    fn ptr(&self, id: Id, bytes: usize) -> Result<u64> {
        let m = self.mem(id)?;
        ensure!(
            m.len() >= bytes,
            "CUDA buffer {id}: {} < {bytes} bytes",
            m.len()
        );
        Ok(m.device_ptr(&self.stream).0)
    }
    fn fp(&self, id: Id, n: usize) -> Result<u64> {
        self.ptr(id, n.checked_mul(4).context("CUDA byte count overflow")?)
    }
    fn workspace(&mut self, bytes: usize) -> Result<u64> {
        if self.scratch.as_ref().is_none_or(|s| s.len() < bytes) {
            self.packed = None;
            self.graph = None;
            self.scratch = None;
            self.scratch = Some(unsafe { self.stream.alloc(bytes.next_power_of_two())? });
            if let Some(p) = &mut self.profile {
                p.allocations += 1;
                p.workspace =
                    bytes.next_power_of_two() + self.silu.as_ref().map_or(0, |t| t.len() * 2);
            }
        }
        Ok(self.scratch.as_ref().unwrap().device_ptr(&self.stream).0)
    }
    #[allow(clippy::too_many_arguments)]
    fn attn(
        &mut self,
        y: u64,
        q: u64,
        k: u64,
        v: u64,
        rows: usize,
        keys: usize,
        heads: usize,
        window: usize,
    ) -> Result<()> {
        if let Some(name) = self
            .flash
            .or_else(|| (self.reference_flash && !self.fp16).then_some("flash64_k8"))
            .or_else(|| {
                self.ada_long_flash.filter(|_| {
                    !self.fp16
                        && heads == 20
                        && window == 0
                        && (1024..=1500).contains(&rows)
                        && (rows..=2048).contains(&keys)
                })
            })
            .filter(|_| self.mixed && self.sm80 && heads <= 65535)
        {
            let name = if self.fp16 { "flash64_half" } else { name };
            let cfg = LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(64), heads as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // All four ranges were checked in run(). Each CTA stops at the
            // actual key and query counts, including non-aligned tail tiles.
            measure!(self, name, Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f[name])
                    .arg(&y)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&(rows as u32))
                    .arg(&(keys as u32))
                    .arg(&(heads as u32))
                    .arg(&(window as u32))
                    .launch(cfg)?;
            });
            return Ok(());
        }
        // [T,H,64] is a batch of H column-major matrices [64,T].
        // Keep all keys for each query. Only tile the independent query axis.
        let d = (heads * 64) as i32;
        let tile = ((64 << 20) / (4 * keys * heads)).clamp(1, rows);
        // Bound the live score matrix for the 60 s DiT. At 1610 keys,
        // 384 rows need 47.2 MiB, leaving room for other accesses in L2.
        let tile = if self.ada_tile > 0
            && self.mixed
            && !self.fp16
            && heads == 20
            && window == 0
            && rows == 1500
            && (rows..=2048).contains(&keys)
        {
            tile.min(self.ada_tile)
        } else {
            tile
        };
        self.packed = None;
        let p = self.workspace(size(&[keys, heads, tile])? * 4)?;
        for start in (0..rows).step_by(tile) {
            let m = tile.min(rows - start);
            let offset = (start * d as usize * 4) as u64;
            let stride = (m * keys) as i64;
            measure!(self, "qk", Call::Blas, unsafe {
                cublas::result::sgemm_strided_batched(
                    *self.blas.handle(),
                    T,
                    N,
                    keys as i32,
                    m as i32,
                    64,
                    &0.125,
                    k as _,
                    d,
                    64,
                    (q + offset) as _,
                    d,
                    64,
                    &0.,
                    p as _,
                    keys as i32,
                    stride,
                    heads as i32,
                )?;
            });
            if use_cached_softmax(self.cached_softmax, keys, window) {
                launch!(self, "softmax_cached", m * heads * 256, p, keys as u32);
            } else {
                launch!(
                    self,
                    "softmax",
                    m * heads * 256,
                    p,
                    m as u32,
                    keys as u32,
                    start as u32,
                    window as u32
                );
            }
            measure!(self, "pv", Call::Blas, unsafe {
                cublas::result::sgemm_strided_batched(
                    *self.blas.handle(),
                    N,
                    N,
                    64,
                    m as i32,
                    keys as i32,
                    &1.,
                    v as _,
                    d,
                    64,
                    p as _,
                    keys as i32,
                    stride,
                    &0.,
                    (y + offset) as _,
                    d,
                    64,
                    heads as i32,
                )?;
            });
        }
        Ok(())
    }
}

impl Backend for Cuda {
    fn fixed_fp16_window(&self) -> bool {
        true
    }
    fn decoder_fp16_ready(&self) -> bool {
        self.half_lt.is_some()
    }
    fn set_decoder_fp16(&mut self, enabled: bool) -> Result<()> {
        if enabled {
            ensure!(
                (self.sm120 || self.ada_half) && !self.decoder_tf32(),
                "FP16 decoder requires SM120 or a validated SM89 configuration, with TF32 off"
            );
            if self.half_lt.is_none() {
                let decoder = lt::Decoder::open(true)?;
                if self.ada_half {
                    decoder.check_ada_layouts()?;
                }
                self.half_lt = Some(decoder);
            }
        }
        if self.decoder_fp16 != enabled {
            self.graph_abort();
            self.decoder_fp16 = enabled;
        }
        Ok(())
    }
    fn supports_decoder_tf32(&self) -> bool {
        self.sm80 && std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0")
    }
    fn set_decoder_tf32_scope(&mut self, scope: &'static str) -> Result<()> {
        // Choose the default for the next enable without mutating any
        // active dispatches or a graph already captured in this scope.
        self.default_tf32 = DecoderTf32::parse(scope)?;
        Ok(())
    }
    fn decoder_tf32_scope(&self) -> &'static str {
        self.decoder_tf32.name()
    }
    fn set_decoder_tf32(&mut self, enabled: bool) -> Result<()> {
        if enabled {
            ensure!(
                self.sm80 && !self.decoder_fp16,
                "CUDA decoder TF32 requires compute capability 8.0 or newer and FP16 off"
            );
            ensure!(
                std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0"),
                "CUDA decoder TF32 disabled by NVIDIA_TF32_OVERRIDE=0"
            );
        }
        let mode = if enabled {
            match std::env::var("IRO_CUDA_TF32_OPS").as_deref() {
                Ok(scope) => DecoderTf32::parse(scope)?,
                Err(std::env::VarError::NotPresent) => self.default_tf32,
                Err(_) => anyhow::bail!("invalid IRO_CUDA_TF32_OPS"),
            }
        } else {
            DecoderTf32::Off
        };
        if enabled {
            let fixed = std::env::var("IRO_CUDA_TF32_FIXED").as_deref() == Ok("1");
            if fixed != self.tf32_lt.is_some() {
                let replacement = fixed.then(|| lt::Decoder::open(false)).transpose()?;
                self.graph_abort();
                self.tf32_lt = replacement;
            }
        }
        if self.decoder_tf32 != mode {
            // Graph nodes capture the compute type. Never reuse a recording
            // made under a different mode or change handle-wide math state.
            self.graph_abort();
            self.decoder_tf32 = mode;
        }
        Ok(())
    }
    fn decoder_tf32(&self) -> bool {
        self.decoder_tf32 != DecoderTf32::Off
    }
    fn normal(&mut self, out: Id, len: usize, seed: u64, offset: u32) -> Result<()> {
        self.packed = None;
        use driver::sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR as THREADS,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
        };
        self.recording = None;
        let ctx = self.stream.context();
        let sms = ctx.attribute(SMS)? as u32;
        let threads = ctx.attribute(THREADS)? as u32;
        let y = self.fp(out, size(&[len])?)?;
        let span = (sms * (threads / 256)).min((len as u32).div_ceil(256)) * 256;
        if let Some(p) = &mut self.profile {
            p.tag("Normal", [len, 0, 0]);
        }
        launch!(self, "gaussian", len, y, len as u32, seed, span, offset);
        Ok(())
    }
    fn timestep(&mut self, out: Id, t: Id, rows: usize) -> Result<()> {
        self.packed = None;
        self.recording = None;
        ensure!(out != t, "timestep requires distinct output");
        let n = size(&[rows, 512])?;
        let y = self.fp(out, n)?;
        let t = self.fp(t, rows)?;
        if let Some(p) = &mut self.profile {
            p.tag("Time", [rows, 0, 0]);
        }
        launch!(self, "time_embedding", n / 2, y, t, (n / 2) as u32);
        Ok(())
    }
    fn conv7(
        &mut self,
        out: Id,
        x: Id,
        w: Id,
        b: Id,
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        self.residual_conv7(out, x, w, b, rows, channels, dilation, None)
    }
    fn reuse_residual7_output(&self, rows: usize, channels: usize) -> bool {
        (self.sm120 || self.ada_half && self.decoder_fp16)
            && self.conv7 != Some(false)
            && matches!(channels, 96 | 192 | 384)
            && ((2 << 20)..=(8 << 20)).contains(&rows.saturating_mul(channels))
            && std::env::var("IRO_CUDA_RESIDUAL_REUSE").map_or(self.fast_decode, |v| v == "1")
    }
    #[allow(clippy::too_many_arguments)]
    fn residual7(
        &mut self,
        out: Id,
        temp: Id,
        x: Id,
        weights: [Id; 6],
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        if !matches!(channels, 96 | 192 | 384 | 768)
            || !self.decoder_fp16
                && (channels == 768 || rows.saturating_mul(channels) < 2 * 1024 * 1024)
        {
            return Ok(false);
        }
        ensure!(
            (temp != out || self.reuse_residual7_output(rows, channels))
                && temp != x
                && out != x
                && !weights.contains(&temp)
                && !weights.contains(&out),
            "unsupported CUDA residual buffer alias"
        );
        self.stream.context().bind_to_thread()?;
        let [a0, w1, b1, a2, w3, b3] = weights;
        let alpha = [self.fp(a0, channels)?, self.fp(a2, channels)?];
        if !self.residual_conv7(temp, x, w1, b1, rows, channels, dilation, Some(alpha))? {
            return Ok(false);
        }
        if let Some(p) = &mut self.profile {
            p.tag("Residual1x1", [rows, channels, dilation]);
        }
        let len = size(&[rows, channels])?;
        let w = self.fp(w3, channels * channels)?;
        let h = self.fp(temp, len)?;
        let y = self.fp(out, len)?;
        // The 7-tap kernel has finished using its packed windows on this
        // stream. Reuse that space for the 1x1 GEMM, keeping A/B/C disjoint.
        // Reserve the packed weights too before taking an aliased output pointer.
        let dst = if self.decoder_fp16 && temp == out {
            self.workspace(4 * len + 2 * channels * channels)?
        } else if temp == out {
            self.scratch
                .as_ref()
                .filter(|s| s.len() >= len * 4)
                .context("insufficient residual workspace")?
                .device_ptr(&self.stream)
                .0
        } else {
            y
        };
        let skip = self.fp(x, len)?;
        let bias = self.fp(b3, channels)?;
        let c = channels as i32;
        if self.ada_point
            && self.reference_schedule()
            && temp != out
            && self.decoder_tf32 == DecoderTf32::All
            && !self.decoder_fp16
            && self.tf32_lt.is_none()
            && matches!((rows, channels), (66048, 96) | (14400, 384))
        {
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(64) as u32, (channels / 96) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            measure!(self, "conv1_skip_tf32", Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f["conv1_skip_tf32"])
                    .arg(&y)
                    .arg(&h)
                    .arg(&w)
                    .arg(&bias)
                    .arg(&skip)
                    .arg(&(rows as u32))
                    .arg(&c)
                    .launch(cfg)?;
            });
            return Ok(true);
        }
        // Preserve the FP32 bias and skip order for both compute modes.
        let (name, compute) = if self.decoder_tf32.pointwise(channels) {
            ("conv1_tf32", CUBLAS_COMPUTE_32F_FAST_TF32)
        } else {
            ("gemm_ex", CUBLAS_COMPUTE_32F)
        };
        if self.decoder_fp16 {
            let count = channels * channels;
            let weight = if temp == out {
                dst + (4 * len) as u64
            } else {
                self.workspace(2 * count)?
            };
            launch!(self, "pack16", count, weight, w, count as u32, 1u32);

            measure!(self, "conv1_fp16_lt", Call::Blas, unsafe {
                self.half_lt.as_mut().unwrap().run(
                    &self.stream,
                    [rows, channels, channels, channels],
                    weight,
                    h,
                    dst,
                )?;
            });
        } else if let Some(lt) = self
            .tf32_lt
            .as_mut()
            .filter(|_| self.decoder_tf32.pointwise(channels))
        {
            measure!(self, "conv1_tf32_lt", Call::Blas, unsafe {
                lt.run(
                    &self.stream,
                    [rows, channels, channels, channels],
                    w,
                    h,
                    dst,
                )?;
            });
        } else {
            measure!(self, name, Call::Blas, unsafe {
                cublas::result::gemm_ex(
                    *self.blas.handle(),
                    T,
                    N,
                    c,
                    rows as i32,
                    c,
                    (&1f32 as *const f32).cast(),
                    w as _,
                    CUDA_R_32F,
                    c,
                    h as _,
                    CUDA_R_32F,
                    c,
                    (&0f32 as *const f32).cast(),
                    dst as _,
                    CUDA_R_32F,
                    c,
                    compute,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            });
        }
        launch!(
            self,
            "conv7_skip",
            len / 4,
            y,
            dst,
            skip,
            bias,
            (len / 4) as u32,
            c / 4
        );
        Ok(true)
    }
    fn prefer_fp16_compact_tail(&self) -> bool {
        self.fast_decode
    }
    fn prefer_compact_tail(&self) -> bool {
        self.fast_decode && self.sm120
    }
    fn prefer_residual7(&self) -> bool {
        self.fast_decode && (self.sm120 || self.decoder_fp16)
            || self.ada_decode && self.reference_schedule() && self.decoder_tf32 == DecoderTf32::All
    }
    fn reference_schedule(&self) -> bool {
        self.reference && self.mixed && !self.fp16
    }
    fn ada_reference_audio(&self) -> bool {
        self.ada_reference && self.reference_schedule()
    }
    fn packed_mlp_min_rows(&self) -> usize {
        1
    }
    fn packed_mlp_max_rows(&self) -> usize {
        4500
    }
    fn prefer_short_mlp(&self) -> bool {
        true
    }
    fn prefer_packed_mlp(&self) -> bool {
        self.packed_rf
            && self.mixed
            && !self.fp16
            && self.bf16_output
            && std::env::var("IRO_CUDA_MLP").map_or(self.reference, |v| v == "1")
    }
    fn packed_mlp(&mut self, out: Id, x: Id, weights: [Id; 3], rows: usize) -> Result<bool> {
        if !(self.packed_rf
            && self.mixed
            && !self.fp16
            && self.bf16_output
            && (1..=4500).contains(&rows))
        {
            return Ok(false);
        }
        let op = PackedMlp {
            out,
            x,
            weights,
            rows,
        };
        self.run_mlp(op, None, None)?;
        if let Some(record) = &mut self.recording {
            record
                .groups
                .push((std::mem::take(&mut record.commands), Fused::Mlp(op)));
        }
        Ok(true)
    }
    fn prefer_packed_adaln(&self) -> bool {
        self.mixed && !self.fp16 && self.fuse_adaln
    }
    fn packed_adaln(
        &mut self,
        out: Id,
        x: Id,
        table: Id,
        rows: usize,
        index: usize,
    ) -> Result<bool> {
        if !self.prefer_packed_adaln() {
            return Ok(false);
        }
        let op = PackedAdaLn {
            discard: false,
            out,
            x,
            table,
            rows,
            index,
        };
        self.run_adaln(op, 0)?;
        if let Some(record) = &mut self.recording {
            record
                .groups
                .push((std::mem::take(&mut record.commands), Fused::AdaLn(op)));
        }
        Ok(true)
    }
    fn prefer_masked_attention(&self) -> bool {
        self.supports_joint_k8() && std::env::var("IRO_CUDA_MASKED").as_deref() == Ok("1")
    }
    fn prefer_reference_cfg(&self) -> bool {
        self.ada_reference && self.supports_joint_k8()
    }
    fn prefer_condition_gaps(&self, later_keys: bool) -> bool {
        self.prefer_masked_attention()
            || later_keys
                && self.prefer_reference_cfg()
                && std::env::var_os("IRO_CUDA_MASKED").is_none()
    }
    fn prefer_encoder_attention(&self) -> bool {
        self.supports_joint_k8() && std::env::var("IRO_CUDA_ENCODER_K16").as_deref() == Ok("1")
    }
    fn prefer_encoder_linear(&self) -> bool {
        self.encoder.is_some() && (!self.ada_encoder || self.mixed && !self.fp16)
    }
    fn encoder_weight_norm(&mut self, out: Id, v: Id, g: Id, rows: usize, d: usize) -> Result<()> {
        let old = self.weight_norm;
        if self.ada_encoder
            && self.prefer_encoder_linear()
            && std::env::var_os("IRO_CUDA_WEIGHT_NORM").is_none()
        {
            self.weight_norm = true;
        }
        let result = self.run(Op::WeightNorm { rows, d }, out, v, g, 0);
        self.weight_norm = old;
        result
    }
    fn encoder_linear(
        &mut self,
        out: Id,
        x: Id,
        weight: Id,
        bias: Id,
        shape: [usize; 3],
    ) -> Result<bool> {
        if !self.prefer_encoder_linear() {
            return Ok(false);
        }
        let Some(encoder) = &self.encoder else {
            return Ok(false);
        };
        ensure!(
            ![x, weight, bias].contains(&out),
            "overlapping encoder output"
        );
        self.stream.context().bind_to_thread()?;
        let [m, n, k] = shape;
        let len = size(&[m, n])?;
        let y = self.fp(out, len)?;
        let x = self.fp(x, size(&[m, k])?)?;
        let w = self.fp(weight, size(&[n, k])?)?;
        let bias = self.fp(bias, n)?;
        // This optional pre-sampling operation is not a recorded command.
        self.recording = None;
        self.packed = None;
        if let Some(p) = &mut self.profile {
            p.tag("EncoderLinear", shape);
        }
        // Later strided convolutions use different FP32 K orders even
        // with split-K disabled. Keep the channel/tap order of DACVAE.
        if self.ada_encoder
            && self.mixed
            && !self.fp16
            && m <= 7680
            && n.is_multiple_of(64)
            && k.is_multiple_of(16)
            && (n >= 256 || k >= 1024)
            && (x | w) & 15 == 0
        {
            let grid = size(&[m.div_ceil(32), n / 64])?;
            let cfg = LaunchConfig {
                grid_dim: (grid as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            measure!(self, "ada_encoder", Call::Kernel, unsafe {
                self.stream
                    .launch_builder(&self.f["ada_encoder"])
                    .arg(&y)
                    .arg(&x)
                    .arg(&w)
                    .arg(&bias)
                    .arg(&(m as u32))
                    .arg(&(n as u32))
                    .arg(&(k as u32))
                    .launch(cfg)?;
            });
            return Ok(true);
        }
        let used;
        measure!(self, "lt_encoder", Call::Blas, unsafe {
            used = encoder.linear(&self.stream, shape, w, x, y)?;
        });
        if used {
            launch!(
                self, "point", len, y, y, bias, 0u64, len as u32, n as u32, 0u32, 1f32, 0u32, 0u32
            );
        }
        Ok(used)
    }
    #[allow(clippy::too_many_arguments)]
    fn masked_attention(
        &mut self,
        out: Id,
        q: Id,
        k: Id,
        v: Id,
        rows: usize,
        heads: usize,
        keys: usize,
        spans: &[(usize, usize)],
    ) -> Result<bool> {
        if !self.supports_joint_k8() || heads > 65535 || spans.len() > 4 {
            return Ok(false);
        }
        if spans.is_empty() && !(heads == 12 && rows == keys && self.prefer_encoder_attention()) {
            return Ok(false);
        }
        ensure!(![q, k, v].contains(&out), "masked attention alias");
        let mut packed = [0; 4];
        let mut padded = keys;
        let mut prev = 0;
        for (dst, &(offset, n)) in packed.iter_mut().zip(spans) {
            ensure!(
                offset > prev && offset < keys && n > 0,
                "invalid internal key gap"
            );
            padded = padded.checked_add(n).context("masked keys overflow")?;
            *dst = (offset as u64) | ((n as u64) << 32);
            prev = offset;
        }
        size(&[padded, heads, 64])?;
        let op = Masked {
            buffers: [out, q, k, v],
            rows,
            heads,
            keys,
            padded,
            spans: packed,
        };
        self.run_masked(op)?;
        if let Some(r) = &mut self.recording {
            r.groups
                .push((std::mem::take(&mut r.commands), Fused::Masked(op)));
        }
        Ok(true)
    }
    fn prefer_packed_attention(&self) -> bool {
        self.reference_schedule()
            && self.prefer_joint_attention()
            && self.bf16_output
            && std::env::var("IRO_CUDA_QKV").as_deref() != Ok("0")
    }
    #[allow(clippy::too_many_arguments)]
    fn packed_attention(
        &mut self,
        out: Id,
        x: Id,
        weights: [Id; 6],
        branches: &[Vec<(Id, Id, usize)>],
        rows: usize,
        start: usize,
    ) -> Result<bool> {
        if !self.prefer_packed_attention() || !(1..=4500).contains(&rows) {
            return Ok(false);
        }
        ensure!(
            !branches.is_empty() && rows.is_multiple_of(branches.len()),
            "invalid CFG branch count"
        );
        ensure!(
            out != x && !weights.contains(&out),
            "overlapping QKV output"
        );
        let branch = rows / branches.len();
        let mut max_keys = branch;
        for ctx in branches {
            if ctx.len() > 5 {
                return Ok(false);
            }
            let mut keys = branch;
            for &(k, v, n) in ctx {
                ensure!(n > 0 && k != out && v != out, "invalid QKV context");
                keys = keys.checked_add(n).context("QKV key count overflow")?;
            }
            max_keys = max_keys.max(keys);
        }
        let limit = ((64 << 20) - self.projection_prefix(rows)) / (2 * 1280);
        if max_keys > limit || 4 * rows + rows.max(branch + 2 * max_keys) > limit {
            return Ok(false);
        }
        // Batch complete short CFG requests only when all the branches fit
        // together. Preserve the single-branch workspace fallback and freeze
        // this choice for graph capture after eager execution.
        let batch = if (2..=3).contains(&branches.len())
            && branch <= 256
            && matches!(self.gate_kernel, None | Some("gated_k8"))
            && 4 * rows + branches.len() * (branch + 2 * max_keys) <= limit
            && std::env::var("IRO_CUDA_CFG_BATCH").as_deref() != Ok("0")
        {
            branches.len()
        } else {
            1
        };
        let op = PackedAttention {
            batch,
            out,
            x,
            weights,
            branches: branches.to_vec(),
            rows,
            start,
            max_keys,
        };
        self.run_qkv(&op, None, false, false)?;
        if let Some(r) = &mut self.recording {
            r.groups
                .push((std::mem::take(&mut r.commands), Fused::Qkv(op)));
        }
        Ok(true)
    }
    fn prefer_joint_attention(&self) -> bool {
        self.supports_joint_k8()
            && std::env::var("IRO_CUDA_JOINT").map_or(self.reference, |v| v == "1")
    }
    #[allow(clippy::too_many_arguments)]
    fn joint_attention(
        &mut self,
        out: Id,
        q: Id,
        k: Id,
        v: Id,
        ctx: &[(Id, Id, usize)],
        rows: usize,
        row_offset: usize,
        start: usize,
    ) -> Result<bool> {
        if !self.supports_joint_k8() {
            return Ok(false);
        }
        ensure!(
            rows > 0 && ![q, k, v].contains(&out),
            "invalid joint attention branch"
        );
        let mut keys = rows;
        for &(key, value, n) in ctx {
            ensure!(
                n > 0 && key != out && value != out,
                "invalid joint attention context"
            );
            keys = keys.checked_add(n).context("joint keys overflow")?;
        }
        // BF16 scratch is [Q,K,V] with K,V including all context rows.
        // Fall back before writing if the bounded scratch cannot fit.
        if keys > (64 << 20) / (2 * 1280 * 2) || (rows + 2 * keys) * 1280 * 2 > (64 << 20) {
            return Ok(false);
        }
        let op = Joint {
            out,
            q,
            k,
            v,
            ctx: ctx.to_vec(),
            rows,
            offset: row_offset,
            start,
            keys,
        };
        self.run_joint(&op)?;
        if let Some(record) = &mut self.recording {
            record
                .groups
                .push((std::mem::take(&mut record.commands), Fused::Attention(op)));
        }
        Ok(true)
    }
    fn conv7_mono(&mut self, out: Id, x: Id, w: Id, b: Id, rows: usize) -> Result<bool> {
        let enabled = match std::env::var("IRO_MONO7") {
            Ok(value) => value == "1",
            Err(_) => self.prefer_residual7(),
        };
        if !enabled {
            return Ok(false);
        }
        ensure!(
            out != x && out != w && out != b,
            "CUDA convolution requires distinct output"
        );
        self.recording = None;
        self.packed = None;
        self.stream.context().bind_to_thread()?;
        let x = self.fp(x, size(&[rows, 96])?)?;
        let y = self.fp(out, rows)?;
        let w = self.fp(w, 96 * 7)?;
        let bias = self.fp(b, 1)?;
        if let Some(p) = &mut self.profile {
            p.tag("Conv7Mono", [rows, 96, 7]);
        }
        launch!(self, "conv7_mono", rows * 16, y, x, w, bias, rows as u32);
        Ok(true)
    }
    fn driver_memory(&self) -> Option<(usize, usize)> {
        self.stream
            .context()
            .mem_get_info()
            .ok()
            .map(|(free, total)| (total - free, total))
    }
    fn graph_abort(&mut self) {
        self.recording = None;
        self.packed = None;
        self.graph = None;
    }
    fn prefer_first_step_capture(&self) -> bool {
        self.enable_graphs && self.mixed && !self.fp16 && (self.reference || self.ada_first_capture)
    }
    fn graph_begin(&mut self) {
        self.packed = None;
        self.graph = None;
        self.recording = self.enable_graphs.then(Recording::default);
    }
    fn graph_end(&mut self) -> Result<()> {
        self.packed = None;
        use driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        let Some(cmds) = self.recording.take() else {
            return Ok(());
        };
        if cmds.commands.is_empty() && cmds.groups.is_empty() {
            return Ok(());
        }
        // The original dispatches already ran eagerly. Only capture a second
        // submission after the exact workspaces and algorithms have warmed.
        // A capture does not execute the kernels; the Euler step runs once.
        let started = self.profile.as_deref_mut().map(Profile::capture);
        if let Err(error) = self
            .stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        {
            if let (Some(p), Some(start)) = (&mut self.profile, started) {
                p.captured(start);
            }
            eprintln!("CUDA Graph unavailable ({error}), using eager dispatch");
            self.enable_graphs = false;
            return Ok(());
        }
        let submitted = (|| {
            let mut consumed = false;
            let mut groups = cmds.groups.iter().enumerate().peekable();
            while let Some((i, (span, op))) = groups.next() {
                if !std::mem::take(&mut consumed) {
                    if let Some(r) = cmds.dead_projection(i).filter(|_| {
                        self.bf16_output && self.mixed && !self.fp16 && self.fuse_residual
                    }) {
                        self.execute(span[0], false, Some(r))?;
                    } else {
                        self.capture(span)?;
                    }
                }
                // Adjacent projections can receive AdaLN's rounded bits directly.
                // Keep the ordinary float output live for all later readers.
                // MLP borrows its output for packing, so it must not clobber
                // either AdaLN input while other warps are still reading it.
                if let (Fused::AdaLn(a), Some((_, (between, next)))) = (op, groups.peek()) {
                    if between.is_empty() {
                        let mut a = *a;
                        a.discard = match next {
                            Fused::Qkv(q) => !q.reads_context_or_weight(a.out),
                            Fused::Mlp(m) => !m.weights.contains(&a.out),
                            _ => false,
                        } && cmds.overwritten(i + 2, a.out, a.rows);
                        match next {
                            Fused::Qkv(q) if (q.x, q.rows) == (a.out, a.rows) => {
                                let packed_out = self.fuse_residual
                                    && self.reuse_input
                                    && self.bf16_output
                                    && self.mixed
                                    && !self.fp16
                                    && self.gate_kernel.is_none()
                                    && q.batch == 1
                                    && self.projection_prefix(q.rows) == 0
                                    && (q.rows / q.branches.len() >= 1024
                                        || self.ada_mid_matrix
                                            && matches!(q.rows / q.branches.len(), 375 | 750))
                                    && cmds.feeds_projection(i + 2, q.out, q.rows);
                                let shared = self.shared_qkv
                                    && (q.rows == 4500 || self.ada_three)
                                    && q.repeated_input(span, &a);
                                self.run_qkv(q, Some(a), packed_out, shared)?;
                                groups.next();
                                continue;
                            }
                            Fused::Mlp(m)
                                if (m.x, m.rows) == (a.out, a.rows)
                                    && ![a.x, a.table].contains(&m.out) =>
                            {
                                let residual = cmds.residual(i + 2, *m, self.fuse_residual);
                                consumed = residual.is_some();
                                self.run_mlp(*m, Some(a), residual)?;
                                groups.next();
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                match op {
                    Fused::Masked(op) => self.run_masked(*op)?,
                    Fused::Qkv(qkv) => self.run_qkv(qkv, None, false, false)?,
                    Fused::AdaLn(ada) => self.run_adaln(*ada, 0)?,
                    Fused::Mlp(mlp) => self.run_mlp(*mlp, None, None)?,
                    Fused::Attention(attention) => self.run_joint(attention)?,
                }
            }
            self.capture(&cmds.commands)
        })();
        // Always leave capture mode, including after a rejected operation.
        let finished = self.stream.end_capture(CUgraphInstantiate_flags(0));
        if let (Some(p), Some(start)) = (&mut self.profile, started) {
            p.captured(start);
        }
        self.packed = None;
        match submitted.and_then(|_| Ok(finished?)) {
            Ok(graph) => self.graph = graph,
            Err(error) => {
                self.enable_graphs = false;
                eprintln!("CUDA Graph capture failed ({error:#}), using eager dispatch");
            }
        }
        Ok(())
    }
    fn graph_replay(&mut self) -> Result<bool> {
        self.packed = None;
        if let Some(graph) = &self.graph {
            measure!(self, "replay", Call::Replay, graph.launch()?);
            return Ok(true);
        }
        Ok(false)
    }
    fn set_fp16(&mut self) -> Result<()> {
        ensure!(
            self.mem.iter().all(Option::is_none),
            "select FP16 before allocating CUDA buffers"
        );
        self.set_bf16(true);
        self.fp16 = true;
        Ok(())
    }
    fn mixed_dtype(&self) -> &'static str {
        if self.fp16 {
            "fp16"
        } else {
            "bf16"
        }
    }
    fn set_bf16(&mut self, enabled: bool) {
        self.packed = None;
        self.graph = None;
        self.recording = None;
        self.mixed = enabled;
    }
    fn linear_round_fused(&self) -> bool {
        self.mixed
    }
    fn alloc(&mut self, bytes: usize) -> Result<Id> {
        ensure!(
            bytes > 0 && bytes <= isize::MAX as usize,
            "invalid allocation size"
        );
        let m = self.stream.alloc_zeros(bytes)?;
        if let Some(p) = &mut self.profile {
            p.allocations += 1;
        }
        if let Some(id) = self.free.pop() {
            self.mem[id] = Some(m);
            Ok(id)
        } else {
            self.mem.push(Some(m));
            Ok(self.mem.len() - 1)
        }
    }
    fn free(&mut self, id: Id) -> Result<()> {
        self.packed = None;
        self.graph = None;
        self.recording = None;
        self.mem
            .get_mut(id)
            .and_then(Option::take)
            .context("unknown CUDA buffer")?;
        self.free.push(id);
        Ok(())
    }
    fn upload_at(&mut self, id: Id, offset: usize, data: &[u8]) -> Result<()> {
        self.packed = None;
        // A host transfer in the middle of an eager pass (e.g. lazy weight
        // loading) cannot be represented by the Op list.
        self.recording = None;
        let m = self
            .mem
            .get_mut(id)
            .and_then(Option::as_mut)
            .context("unknown CUDA buffer")?;
        ensure!(
            offset <= m.len() && data.len() <= m.len() - offset,
            "upload exceeds CUDA buffer"
        );
        measure!(
            self,
            "h2d",
            Call::H2d(data.len()),
            self.stream
                .memcpy_htod(data, &mut m.slice_mut(offset..offset + data.len()))?
        );
        self.sync()
    }
    fn download(&mut self, id: Id, data: &mut [u8]) -> Result<()> {
        self.recording = None;
        let view = self
            .mem
            .get(id)
            .and_then(Option::as_ref)
            .context("unknown CUDA buffer")?
            .try_slice(..data.len())
            .context("download exceeds CUDA buffer")?;
        measure!(
            self,
            "d2h",
            Call::D2h(data.len()),
            self.stream.memcpy_dtoh(&view, data)?
        );
        self.sync()
    }
    fn sync(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(p) = &mut self.profile {
            p.syncs += 1;
            p.collect()?;
        }
        Ok(())
    }

    fn run(&mut self, op: Op, out: Id, a: Id, b: Id, c: Id) -> Result<()> {
        self.execute((op, out, a, b, c), false, None)
    }
}

impl Cuda {
    fn capture(&mut self, mut cmds: &[Command]) -> Result<()> {
        while let Some(mut command) = cmds.first().copied() {
            if self.bf16_output && self.mixed && !self.fp16 {
                if let Some(r) = fuse::projection_residual(cmds) {
                    self.execute(command, false, Some(r))?;
                    cmds = &cmds[2..];
                    continue;
                }
            }
            let fold = self.fold_rounds && self.mixed && fuse::fold(cmds);
            if fold {
                command.1 = cmds[1].1;
                cmds = &cmds[2..];
            } else {
                cmds = &cmds[1..];
            }
            self.execute(command, fold, None)?;
        }
        Ok(())
    }

    fn execute(
        &mut self,
        (op, out, a, b, c): Command,
        round: bool,
        residual: Option<Residual>,
    ) -> Result<()> {
        let rounding = if round { 1 + self.fp16 as u32 } else { 0 };
        if self.packed.is_some_and(|(id, _)| id == out) {
            self.packed = None;
        }
        ensure!(
            out != a && out != b && out != c,
            "CUDA requires distinct output"
        );
        self.stream.context().bind_to_thread()?;
        if let Some(p) = &mut self.profile {
            p.operation(op);
        }
        match op {
            Op::Modulate { rows, index, gated } => {
                ensure!(index < 72 && index.is_multiple_of(3), "invalid AdaLN index");
                ensure!(gated == (c != 0), "invalid AdaLN gate input");
                let len = size(&[rows, 1280])?;
                let y = self.fp(out, len)?;
                let x = self.fp(a, len)?;
                let table = self.fp(b, 72 * 1280)? + (index * 1280 * 4) as u64;
                let branch = if gated { self.fp(c, len)? } else { 0 };
                let precision = if self.mixed { 1 + self.fp16 as u32 } else { 0 };
                launch!(self, "modulate", len, y, x, table, branch, len as u32, precision);
            }
            Op::Linear { m, n, k, bf16 } => {
                let len = size(&[m, n])?;
                let y = self.fp(out, len)?;
                let xlen = size(&[m, k])?;
                let mut x = self.fp(a, xlen)?;
                let w = self.ptr(b, size(&[n, k])? * if bf16 { 2 } else { 4 })?;
                let bias = if c != 0 { self.fp(c, n)? } else { 0 };
                // Only the final RF velocity projection has been validated
                // with BF16 bias added *after* the GEMM epilogue rounds.
                let rf_bias = bias != 0 && n == 32 && k == 1280;
                let projector = bias != 0
                    && matches!((n, k), (512, 768 | 1024) | (1024, 768) | (1280, 32))
                    && self.velocity.as_ref().is_some_and(|v| v.dit(m, n, k));
                let direct = self.bf16_output
                    && bf16
                    && self.mixed
                    && !self.fp16
                    && (bias == 0
                        || projector
                        || (rf_bias && (self.bf16_rf_bias || self.velocity.is_some())));
                let dit =
                    direct && bias == 0 && self.velocity.as_ref().is_some_and(|v| v.dit(m, n, k));
                let use_lt = direct && (rf_bias || projector) && self.velocity.is_some() || dit;
                let capacity = if dit {
                    self.velocity.as_ref().unwrap().dit_workspace(m)
                } else {
                    lt::WORKSPACE
                };
                let fused_bias = use_lt
                    && (projector || rf_bias && !self.velocity.as_ref().unwrap().deferred_bias(m));
                let bias_bytes = if dit {
                    0
                } else {
                    (2 * n).next_multiple_of(256)
                };
                let mut lt_bias = 0;
                let mut dst = y;
                let dt = if bf16 {
                    let tmp = if direct {
                        // Use the same scratch allocation as packed X, but
                        // disjoint storage so Q/K/V can still share that X.
                        let offset = (xlen * 2).next_multiple_of(256);
                        let used = offset + len * 2;
                        let tmp = self.workspace(if use_lt {
                            used.next_multiple_of(256) + bias_bytes + capacity
                        } else {
                            used
                        })?;
                        if use_lt {
                            lt_bias = tmp + used.next_multiple_of(256) as u64;
                        }
                        dst = tmp + offset as u64;
                        tmp
                    } else {
                        self.workspace(xlen * 2)?
                    };
                    if self.packed != Some((a, xlen)) {
                        self.packed = None;
                        launch!(self, "pack16", xlen, tmp, x, xlen as u32, self.fp16 as u32);
                        if self.reuse_input {
                            self.packed = Some((a, xlen));
                        }
                    }
                    x = tmp;
                    if self.fp16 {
                        CUDA_R_16F
                    } else {
                        CUDA_R_16BF
                    }
                } else {
                    CUDA_R_32F
                };
                if let Some(r) = residual.as_ref().filter(|r| {
                    self.long_gemm
                        && direct
                        && bias == 0
                        && (matches!((m, n, k), (1500 | 4500, 1280, 1280))
                            || (m, n, k) == (3000, 1280, 1280) && self.ada_three)
                        && r.discard
                        && r.out != b
                }) {
                    return self.long_residual("long_wo", m, x, w, r);
                }
                // Row-major x * W^T, expressed as the transposed problem.
                let half_product = self.decoder_fp16
                    && !bf16
                    && (matches!(
                        (n, k),
                        (1536, 7168) | (18432, 1536) | (7680, 768) | (3072, 384) | (384, 192)
                    ) || matches!(n, 96 | 192 | 384 | 768) && (k == n || k == 7 * n));
                let (kernel, compute) = if !bf16 && self.decoder_tf32.linear(n, k, bias != 0) {
                    ("gemm_tf32", CUBLAS_COMPUTE_32F_FAST_TF32)
                } else if direct {
                    ("gemm_bf16out", CUBLAS_COMPUTE_32F)
                } else {
                    ("gemm_ex", CUBLAS_COMPUTE_32F)
                };
                let mut ada_product = false;
                if let Some(lt) = self.ada_lt.as_mut().filter(|lt| {
                    bf16 && self.mixed
                        && !self.fp16
                        && !direct
                        && bias == 0
                        && lt.accepts([m, n, k])
                }) {
                    measure!(self, "ada_lt_attempt", Call::Blas, unsafe {
                        ada_product = lt.run(&self.stream, [m, n, k], w, x, dst)?;
                    });
                }
                if half_product {
                    self.packed = None;
                    let count = n * k;
                    let weight = self.workspace(2 * (count + xlen))?;
                    let input = weight + (2 * count) as u64;
                    launch!(self, "pack16", count, weight, w, count as u32, 1u32);
                    launch!(self, "pack16", xlen, input, x, xlen as u32, 1u32);
                    measure!(self, "gemm_fp16_lt", Call::Blas, unsafe {
                        self.half_lt.as_mut().unwrap().run(
                            &self.stream,
                            [m, n, k, n],
                            weight,
                            input,
                            dst,
                        )?;
                    });
                } else if use_lt {
                    if fused_bias {
                        launch!(self, "pack16", n, lt_bias, bias, n as u32, 0u32);
                    }
                    let name = if dit {
                        "lt_dit"
                    } else if projector {
                        "lt_projector"
                    } else {
                        "lt_velocity"
                    };
                    measure!(self, name, Call::Blas, unsafe {
                        self.velocity.as_mut().unwrap().run(
                            &self.stream,
                            [m, n, k],
                            w,
                            x,
                            dst,
                            if dit { 0 } else { lt_bias },
                            lt_bias + bias_bytes as u64,
                            capacity,
                        )?;
                    });
                } else if let Some(lt) = self
                    .tf32_lt
                    .as_mut()
                    .filter(|_| compute == CUBLAS_COMPUTE_32F_FAST_TF32)
                {
                    measure!(self, "gemm_tf32_lt", Call::Blas, unsafe {
                        lt.run(&self.stream, [m, n, k, n], w, x, dst)?;
                    });
                } else if !ada_product {
                    measure!(self, kernel, Call::Blas, unsafe {
                        cublas::result::gemm_ex(
                            *self.blas.handle(),
                            T,
                            N,
                            n as i32,
                            m as i32,
                            k as i32,
                            (&1f32 as *const f32).cast(),
                            w as _,
                            dt,
                            k as i32,
                            x as _,
                            dt,
                            k as i32,
                            (&0f32 as *const f32).cast(),
                            dst as _,
                            if direct { CUDA_R_16BF } else { CUDA_R_32F },
                            n as i32,
                            compute,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )?;
                    });
                }
                if let Some(r) = residual {
                    // The eager pair already validated the gate index and shapes.
                    ensure!(direct && bias == 0, "expected direct BF16 projection");
                    let result = self.fp(r.out, len)?;
                    let skip = self.fp(r.x, len)?;
                    let gate = self.fp(r.table, 72 * n)? + ((r.index + 2) * n * 4) as u64;
                    if r.discard {
                        launch!(
                            self,
                            "packed_residual",
                            len,
                            result,
                            skip,
                            gate,
                            dst,
                            len as u32
                        );
                    } else {
                        launch!(
                            self,
                            "projection_residual",
                            len,
                            result,
                            skip,
                            gate,
                            dst,
                            len as u32,
                            y
                        );
                    }
                    // The gate output often reuses the projection input.
                    if self.packed.is_some_and(|(id, _)| id == r.out) {
                        self.packed = None;
                    }
                } else if direct {
                    let post_bias = if fused_bias { 0 } else { bias };
                    launch!(
                        self,
                        "expand_bf16",
                        len,
                        y,
                        dst,
                        post_bias,
                        len as u32,
                        n as u32
                    );
                } else if self.mixed && bf16 {
                    launch!(
                        self,
                        "bias_round",
                        len,
                        y,
                        bias,
                        len as u32,
                        n as u32,
                        self.fp16 as u32
                    );
                } else if bias != 0 {
                    launch!(
                        self, "point", len, y, y, bias, 0u64, len as u32, n as u32, 0u32, 1f32,
                        0u32, 0u32
                    );
                }
            }
            Op::Pack { len } => {
                let x = self.fp(a, size(&[len])?)?;
                let y = self.ptr(out, len * 2)?;
                launch!(self, "pack16", len, y, x, len as u32, self.fp16 as u32);
            }
            Op::Gather { rows, d } => {
                let len = size(&[rows, d])?;
                let y = self.fp(out, len)?;
                let x = self.fp(a, d)?;
                let ids = self.fp(b, rows)?;
                let limit = self.mem(a)?.len().min(i32::MAX as usize * 4) / (d * 4);
                launch!(
                    self,
                    "gather",
                    len,
                    y,
                    x,
                    ids,
                    len as u32,
                    d as u32,
                    limit as u32
                );
            }
            Op::Slice {
                rows,
                stride,
                start,
                d,
            } => {
                let len = size(&[rows, d])?;
                let y = self.fp(out, len)?;
                let x = self.fp(a, size(&[rows, stride])?)?;
                ensure!(start <= stride && d <= stride - start, "slice outside row");
                launch!(
                    self,
                    "slice_rows",
                    len,
                    y,
                    x,
                    len as u32,
                    d as u32,
                    stride as u32,
                    start as u32
                );
            }
            Op::Copy { src, dst, len } => {
                let x = self.fp(a, src.checked_add(len).context("src overflow")?)?;
                let y = self.fp(out, dst.checked_add(len).context("dst overflow")?)?;
                measure!(self, "d2d", Call::D2d(len * 4), unsafe {
                    driver::result::memcpy_dtod_async(
                        y + dst as u64 * 4,
                        x + src as u64 * 4,
                        len * 4,
                        self.stream.cu_stream(),
                    )?;
                });
            }
            Op::Norm {
                rows,
                d,
                groups,
                layer,
            } => {
                let len = size(&[rows, d])?;
                let x = self.fp(a, len)?;
                let y = self.fp(out, len)?;
                let w = if b == 0 {
                    0
                } else {
                    self.fp(b, size(&[groups, d])?)?
                };
                if self.welford.unwrap_or_else(|| self.reference_schedule())
                    && layer
                    && d == 768
                    && groups == 1
                    && w != 0
                {
                    let ordered = u32::from(self.ada_reference && self.reference_schedule());
                    launch!(self, "layer768", rows * 256, y, x, w, rounding, ordered);
                } else {
                    launch!(
                        self,
                        "row_norm",
                        size(&[rows, 32])?,
                        y,
                        x,
                        w,
                        rows as u32,
                        d as u32,
                        groups as u32,
                        layer as u32,
                        rounding
                    );
                }
            }
            Op::WeightNorm { rows, d } => {
                let len = size(&[rows, d])?;
                let x = self.fp(a, len)?;
                let y = self.fp(out, len)?;
                let g = self.fp(b, rows)?;
                ensure!(out != b, "weight norm output overlaps gain");
                if self.weight_norm {
                    launch!(
                        self,
                        "fp32_weight_norm",
                        size(&[rows, 256])?,
                        y,
                        x,
                        g,
                        d as u32
                    );
                } else {
                    launch!(
                        self,
                        "row_norm",
                        size(&[rows, 32])?,
                        y,
                        x,
                        g,
                        rows as u32,
                        d as u32,
                        1u32,
                        2u32,
                        0u32
                    );
                }
            }
            Op::Rope {
                rows,
                heads,
                rot,
                theta,
                split,
                start,
                step,
            } => {
                let len = size(&[rows, heads, 64])?;
                let x = self.fp(a, len)?;
                let y = self.fp(out, len)?;
                launch!(
                    self,
                    "rope",
                    len / 2,
                    y,
                    x,
                    (len / 2) as u32,
                    heads as u32,
                    rot as u32,
                    theta,
                    if split && self.mixed {
                        2u32
                    } else {
                        split as u32
                    },
                    start,
                    step,
                    self.fp16 as u32,
                    rounding
                );
            }
            Op::Attn {
                rows,
                keys,
                heads,
                window,
            } => {
                let lq = size(&[rows, heads, 64])?;
                let lk = size(&[keys, heads, 64])?;
                self.attn(
                    self.fp(out, lq)?,
                    self.fp(a, lq)?,
                    self.fp(b, lk)?,
                    self.fp(c, lk)?,
                    rows,
                    keys,
                    heads,
                    window,
                )?;
            }
            Op::Map {
                len,
                d,
                kind,
                scale,
            } => {
                let y = self.fp(out, size(&[len])?)?;
                let x = self.fp(a, len)?;
                ensure!(kind <= 13, "unknown CUDA Map {kind}");
                let w = if matches!(kind, 0 | 1 | 3 | 4 | 5 | 7 | 8) {
                    self.fp(b, size(&[d])?)?
                } else {
                    0
                };
                let z = if kind == 8 { self.fp(c, d)? } else { 0 };
                let code = if self.legacy_gelu && self.mixed && !self.fp16 && kind == 4 {
                    204
                } else if self.mixed && matches!(kind, 3..=5) {
                    kind + 100
                } else {
                    kind
                };
                launch!(
                    self,
                    "point",
                    len,
                    y,
                    x,
                    w,
                    z,
                    len as u32,
                    d as u32,
                    code,
                    scale,
                    self.fp16 as u32,
                    rounding
                );
            }
            Op::Mean { rows, d } | Op::SpeakerMean { rows, d } => {
                let x = self.fp(a, size(&[rows, d])?)?;
                let y = self.fp(out, d)?;
                let speaker = matches!(op, Op::SpeakerMean { .. }) as u32;
                launch!(self, "mean", d, y, x, d as u32, rows as u32, speaker);
            }
            Op::Im2col {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
                dilation,
            } => {
                let len = size(&[rows, channels, k])?;
                let x = self.fp(a, size(&[input, channels])?)?;
                let y = self.fp(out, len)?;
                ensure!(
                    size(&[rows, stride])? + size(&[k, dilation])? <= i32::MAX as usize
                        && pad <= i32::MAX as usize,
                    "invalid conv stride or padding"
                );
                launch!(
                    self,
                    "im2col",
                    len,
                    y,
                    x,
                    len as u32,
                    input as u32,
                    channels as u32,
                    k as u32,
                    stride as u32,
                    pad as u32,
                    dilation as u32
                );
            }
            Op::Col2im {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
            } => {
                let len = size(&[rows, channels])?;
                let x = self.fp(a, size(&[input, channels, k])?)?;
                let y = self.fp(out, len)?;
                ensure!(
                    pad <= i32::MAX as usize - rows && size(&[stride])? <= i32::MAX as usize - k,
                    "invalid transpose conv stride or padding"
                );
                let tiled = self.ada_col
                    && self.reference_schedule()
                    && self.decoder_tf32 == DecoderTf32::All
                    && matches!(
                        (rows, input, channels, k, stride, pad),
                        (14400, 1440, 384, 20, 10, 5) | (1440, 120, 768, 24, 12, 6)
                    );
                let (name, grid, threads) = if tiled {
                    // Include the final half-stride from the last input.
                    (
                        "col2im_ada4",
                        ((input + 1).div_ceil(4) as u32, channels as u32 / 32, 1),
                        stride * 32,
                    )
                } else {
                    ("col2im", (len.div_ceil(256) as u32, 1, 1), 256)
                };
                let cfg = LaunchConfig {
                    grid_dim: grid,
                    block_dim: (threads as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                measure!(self, name, Call::Kernel, unsafe {
                    self.stream
                        .launch_builder(&self.f[name])
                        .arg(&y)
                        .arg(&x)
                        .arg(&(len as u32))
                        .arg(&(input as u32))
                        .arg(&(channels as u32))
                        .arg(&(k as u32))
                        .arg(&(stride as u32))
                        .arg(&(pad as u32))
                        .launch(cfg)?;
                });
            }
            Op::Transpose { rows, d } => {
                let len = size(&[rows, d])?;
                let x = self.fp(a, len)?;
                let y = self.fp(out, len)?;
                launch!(
                    self,
                    "transpose",
                    len,
                    y,
                    x,
                    len as u32,
                    d as u32,
                    rows as u32
                );
            }
        }
        if let Some(record) = &mut self.recording {
            record.commands.push((op, out, a, b, c));
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires CUDA SM89 and NVRTC"]
fn cached_softmax_bits() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9) {
        return Ok(());
    }
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(nvrtc::compile_ptx_with_opts(
        include_str!("../kernels/ops.cu"),
        nvrtc::CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let original = module.load_function("softmax")?;
    let cached = module.load_function("softmax_cached")?;
    let rows = 17u32;
    let config = LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut seed = 89u32;
    for keys in [
        1u32, 31, 32, 33, 255, 256, 257, 512, 513, 1024, 1025, 1514, 1610, 1624, 2048,
    ] {
        let input: Vec<_> = (0..rows * keys)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let scale = if i < keys { 0. } else { 1.0e-8 };
                (seed as i32 as f32 * scale).to_bits()
            })
            .collect();
        let mut expected = stream.clone_htod(&input)?;
        let mut actual = stream.clone_htod(&input)?;
        unsafe {
            stream
                .launch_builder(&original)
                .arg(&mut expected)
                .arg(&rows)
                .arg(&keys)
                .arg(&0u32)
                .arg(&0u32)
                .launch(config)?;
            stream
                .launch_builder(&cached)
                .arg(&mut actual)
                .arg(&keys)
                .launch(config)?;
        }
        ensure!(
            stream.clone_dtoh(&expected)? == stream.clone_dtoh(&actual)?,
            "softmax bits differ at {keys} keys"
        );
    }
    Ok(())
}
