//! Experimental cuBLASLt BF16 velocity and DiT projections. Reuse the backend
//! scratch instead of allocating another persistent library workspace.
use anyhow::{ensure, Result};
use cudarc::cublaslt::sys::cublasLtReductionScheme_t::{
    CUBLASLT_REDUCTION_SCHEME_INPLACE as INPLACE, CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE as OUTPUT,
};
use cudarc::cublaslt::{result as lt, sys::*};
use cudarc::driver::CudaStream;
use std::ptr::from_ref;

pub const WORKSPACE: usize = 1 << 20;
// Peak observed for the small split-K DiT products is 1,966,080 bytes.
pub const DIT_WORKSPACE: usize = 2 << 20;

#[derive(Clone, Copy)]
struct Config {
    custom: u32,
    algorithm: i32,
    tile: cublasLtMatmulTile_t,
    stages: cublasLtMatmulStages_t,
    splits: u32,
    reduction: cublasLtReductionScheme_t,
    swizzle: u32,
}

// PyTorch 2.10 + cu128, RTX 4080 SUPER, contiguous BF16 F.linear.
// Native 13.5 GEMM matched all tested bias-free shapes except the 577..640
// DiT down projection. Do not import SM120 split-K plans here (ada_lt.py).
fn ada_projection([rows, n, k]: [usize; 3]) -> Option<Config> {
    use cublasLtMatmulStages_t::*;
    use cublasLtMatmulTile_t::*;
    match (rows, n, k) {
        (577..=640, 1280, 3680) => Some(Config {
            algorithm: 6,
            custom: 0,
            tile: CUBLASLT_MATMUL_TILE_256x128,
            stages: CUBLASLT_MATMUL_STAGES_32x3,
            splits: 3,
            reduction: OUTPUT,
            swizzle: 1,
        }),
        (97..=109, 512, 1024) => Some(Config {
            algorithm: 6,
            custom: 0,
            tile: CUBLASLT_MATMUL_TILE_64x64,
            stages: CUBLASLT_MATMUL_STAGES_64x5,
            splits: 5,
            reduction: OUTPUT,
            swizzle: 1,
        }),
        (52..=576, 32, 1280) => Some(Config {
            algorithm: 21,
            custom: 0,
            tile: CUBLASLT_MATMUL_TILE_32x32,
            stages: CUBLASLT_MATMUL_STAGES_128x1,
            splits: if matches!(rows, 257..=320 | 488..=576) {
                8
            } else {
                9
            },
            reduction: OUTPUT,
            swizzle: 0,
        }),
        _ => None,
    }
}

fn projection(rows: usize, n: usize, k: usize, short: bool) -> Option<Config> {
    use cublasLtMatmulStages_t::*;
    use cublasLtMatmulTile_t::*;
    // PyTorch 2.10 + cuBLAS 12.8 on SM120. Match the contiguous split-K
    // ranges of the row-count sweep (tools/golden/probe_dit.py). Outside
    // this range use the original direct BF16 projection path.
    let (tile, stages, splits) = match (n, k, rows) {
        // Speaker and continuation encoders have a 1996-wide hidden
        // layer. These non-aligned projections use algorithm 23, with
        // BF16 split-K reduction only for the down projection.
        (768, 1996, 2..=16) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 8),
        (768, 1996, 17..=32) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 5),
        (768, 1996, 33..=64) => (CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_64x6, 5),
        (768, 1996, 65..=128) => (CUBLASLT_MATMUL_TILE_64x128, CUBLASLT_MATMUL_STAGES_64x3, 5),
        (768, 1996, 129..=160) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_64x3, 3),
        (1996, 768, 2..=16) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (1996, 768, 17..=94) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (1996, 768, 95..=160) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_64x3, 0),
        // Latent input projection. Even for K=32, adding two separately
        // rounded K16 accumulators changes the subsequent bias addition.
        // Match the small-row sweep from probe_dit.py --input.
        (1280, 32, 2..=16) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (1280, 32, 17..=51) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (1280, 32, 52..=94 | 97..=123 | 129..=160) => {
            (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0)
        }
        (1280, 32, 95..=96 | 124..=128) => {
            (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_32x1, 0)
        }
        // Conditioning keys and values are separate linear projections.
        // Use a single K accumulator as for the text tower projections.
        (1280, 512, 2..=256) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        // Non-split ModernBERT and projector shapes from probe_text.py.
        // Algorithm 21 also fixes the single-tile BF16 accumulation order.
        (2304, 768, 2..=16) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (2304, 768, 17..=32) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (2304, 768, 33..=64) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x2, 0),
        (2304, 768, 65..=128) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (2304, 768, 129..=160) => (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 0),
        (2304, 768, 161..=192) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 0),
        (2304, 768, 193..=224) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_32x1, 0),
        (2304, 768, 225..=256) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 0),
        (768, 768, 2..=3) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (768, 768, 4..=20) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (768, 768, 21..=160) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (768, 768, 161..=256) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x2, 0),
        (6144, 768, 2..=16) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (6144, 768, 17..=19) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_32x1, 0),
        (6144, 768, 20..=32) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (6144, 768, 33..=38) => (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 0),
        (6144, 768, 39..=49) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (6144, 768, 50..=64) => (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 0),
        (6144, 768, 65..=256) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 0),
        (768, 3072, 161..=256) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x2, 0),
        (512, 768, 2..=5) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (512, 768, 6..=64) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (512, 768, 65..=224) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (512, 768, 225..=256) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (1024, 768, 3..=48) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (1024, 768, 49..=96) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (1024, 768, 97..=128) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (1024, 768, 129..=192) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x2, 0),
        (1024, 768, 193..=224) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        (1024, 768, 225..=256) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 0),
        (512, 1024, 2..=3) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x1, 0),
        (512, 1024, 4..=80) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (512, 1024, 81..=224) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0),
        (512, 1024, 225..=256) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0),
        // ModernBERT MLP.Wo, with M determined by tokenizer output.
        (768, 3072, 2..=16) => (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 9),
        (768, 3072, 17..=29) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 2),
        (768, 3072, 30..=32) => (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 5),
        (768, 3072, 33..=64) => (CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_32x6, 5),
        (768, 3072, 65..=128) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 5),
        (768, 3072, 129..=160) => (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 3),
        // Additional non-split DiT intervals in the same SM120 sweep.
        // Both PyTorch and cuBLAS may report no split but use different
        // numbers of accumulators inside the kernel. Select the measured
        // algorithm 21 tiles to preserve a single K16 accumulator. M=1
        // used algorithm 13. The other ranges already have plans below.
        (1280, 1280 | 3680, 2..=16) | (3680, 1280, 2..=16) if short => {
            (CUBLASLT_MATMUL_TILE_16x16, CUBLASLT_MATMUL_STAGES_128x2, 0)
        }
        (1280, 1280 | 3680, 17..=96) | (3680, 1280, 17..=32) if short => {
            (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_128x2, 0)
        }
        (1280, 1280, 97..=160) if short => {
            (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x2, 0)
        }
        (3680, 1280, 33..=64) if short => {
            (CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_STAGES_64x1, 0)
        }
        (3680, 1280, 97..=128) if short => {
            (CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, 0)
        }
        // Just over 128 rows, two 128-wide tiles leave much of the
        // second tile idle. Keep the same 32-deep split boundaries.
        (3680, 1280, 129..=192) => (CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_32x6, 0),
        (1280, 1280 | 3680, 161..=192) => {
            (CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_32x6, 3)
        }
        (1280, 1280 | 3680, 193..=256) => {
            (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 3)
        }
        (1280, 1280 | 3680, 257..=288) | (3680, 1280, 65..=96) => {
            (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 2)
        }
        (1280, 3680, 97..=128) => (CUBLASLT_MATMUL_TILE_256x64, CUBLASLT_MATMUL_STAGES_32x4, 6),
        (1280, 3680, 129..=160) => (CUBLASLT_MATMUL_TILE_256x64, CUBLASLT_MATMUL_STAGES_32x4, 4),
        (3680, 1280, 193..=256) => (CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x3, 0),
        _ => return None,
    };
    Some(Config {
        custom: 0,
        algorithm: if n == 1996 || k == 1996 { 23 } else { 21 },
        tile,
        stages,
        splits,
        reduction: OUTPUT,
        swizzle: 0,
    })
}

macro_rules! owned {
    ($name:ident, $ty:ty, $destroy:ident) => {
        struct $name($ty);
        impl Drop for $name {
            fn drop(&mut self) {
                // Only wrap handles successfully created by cuBLASLt.
                unsafe {
                    let _ = lt::$destroy(self.0);
                }
            }
        }
    };
}
owned!(Handle, cublasLtHandle_t, destroy_handle);
owned!(Layout, cublasLtMatrixLayout_t, destroy_matrix_layout);
owned!(Desc, cublasLtMatmulDesc_t, destroy_matmul_desc);
owned!(Pref, cublasLtMatmulPreference_t, destroy_matmul_pref);

struct Plan {
    rows: usize,
    bias: u64,
    desc: Desc,
    w: Layout,
    x: Layout,
    y: Layout,
    algo: cublasLtMatmulAlgo_t,
}

/// A fixed tensor core reduction for tiled DACVAE. Changing the split count or
/// the number of MMA accumulators at a tile boundary perturbs the inputs
/// rounded by subsequent low-precision products. Bind one implementation across
/// all row counts, including the small halo-only tail.
pub struct Decoder {
    input: cudaDataType,
    compute: cublasComputeType_t,
    plans: std::collections::HashMap<[usize; 4], Plan>,
    algo: cublasLtMatmulAlgo_t,
    handle: Handle,
}

impl Decoder {
    pub fn open(half: bool) -> Result<Self> {
        use cublasLtMatmulAlgoConfigAttributes_t::*;
        use cudaDataType::CUDA_R_32F;
        ensure!(
            unsafe { is_culib_present() },
            "fixed decoder requires cuBLASLt"
        );
        let handle = Handle(lt::create_handle()?);
        let mut algo = std::mem::MaybeUninit::uninit();
        let input = if half {
            cudaDataType::CUDA_R_16F
        } else {
            CUDA_R_32F
        };
        let compute = if half {
            cublasComputeType_t::CUBLAS_COMPUTE_32F
        } else {
            cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
        };
        // CUDA 13.3 / SM120: common algorithm in the six measured
        // shapes. Validate both arithmetic and layout before execution.
        let algo = unsafe {
            cublasLtMatmulAlgoInit(
                handle.0,
                compute,
                CUDA_R_32F,
                input,
                input,
                CUDA_R_32F,
                CUDA_R_32F,
                21,
                algo.as_mut_ptr(),
            )
            .result()?;
            let mut algo = algo.assume_init();
            let mut flags = 0u64;
            let mut size = 0;
            cublasLtMatmulAlgoCapGetAttribute(
                &algo,
                cublasLtMatmulAlgoCapAttributes_t::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                std::ptr::from_mut(&mut flags).cast(),
                size_of_val(&flags),
                &mut size,
            )
            .result()?;
            // cublasLt.h: HMMA | ACCUMULATOR_32F | INPUT_16F or INPUT_TF32
            ensure!(
                size == size_of_val(&flags) && flags == if half { 0x010202 } else { 0x040202 },
                "incompatible decoder numerical implementation {flags:#x}"
            );
            for (attr, value) in [
                (
                    CUBLASLT_ALGO_CONFIG_TILE_ID,
                    cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_64x64 as u32,
                ),
                (
                    CUBLASLT_ALGO_CONFIG_STAGES_ID,
                    if half {
                        cublasLtMatmulStages_t::CUBLASLT_MATMUL_STAGES_32x6 as u32
                    } else {
                        cublasLtMatmulStages_t::CUBLASLT_MATMUL_STAGES_16x6 as u32
                    },
                ),
                (CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1),
            ] {
                cublasLtMatmulAlgoConfigSetAttribute(
                    &mut algo,
                    attr,
                    from_ref(&value).cast(),
                    size_of_val(&value),
                )
                .result()?;
            }
            algo
        };
        let decoder = Self {
            input,
            compute,
            handle,
            algo,
            plans: Default::default(),
        };
        // Reject unsupported FP16 tiles during policy selection, before inference.
        // Individual layouts are still checked when their plans are cached.
        if half {
            // Check every DACVAE projection and both the dense and interleaved
            // conv7 destinations. The same non-split HMMA plan must work
            // for short tails and for all channels on Ada and Blackwell.
            for (n, k) in [
                (1536, 7168),
                (18432, 1536),
                (7680, 768),
                (3072, 384),
                (384, 192),
            ] {
                decoder.prepare([120, n, k, n])?;
            }
            for c in [96, 192, 384, 768] {
                decoder.prepare([256, c, c, c])?;
                decoder.prepare([256, c, 7 * c, c])?;
                decoder.prepare([1, c, 7 * c, 7 * c])?;
            }
        }
        Ok(decoder)
    }

    fn prepare(&self, [rows, n, k, stride]: [usize; 4]) -> Result<Plan> {
        use cudaDataType::CUDA_R_32F;
        let make = |dt, r: usize, c: usize, ld: usize| {
            lt::create_matrix_layout(dt, r as u64, c as u64, ld as i64).map(Layout)
        };
        let w = make(self.input, k, n, k)?;
        let x = make(self.input, k, rows, k)?;
        let y = make(CUDA_R_32F, n, rows, stride)?;
        let desc = Desc(lt::create_matmul_desc(self.compute, CUDA_R_32F)?);
        let op = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                from_ref(&op).cast(),
                size_of_val(&op),
            )?;
            let mut check = std::mem::MaybeUninit::uninit();
            cublasLtMatmulAlgoCheck(
                self.handle.0,
                desc.0,
                w.0,
                x.0,
                y.0,
                y.0,
                &self.algo,
                check.as_mut_ptr(),
            )
            .result()?;
            let check = check.assume_init();
            check.state.result()?;
            ensure!(
                check.workspaceSize == 0,
                "unexpected fixed decoder workspace"
            );
        }
        Ok(Plan {
            rows,
            bias: 0,
            desc,
            w,
            x,
            y,
            algo: self.algo,
        })
    }

    /// The caller validates non-overlapping FP16 or FP32 W[n,k], X[rows,k] and
    /// Y[rows,n], with Y's row stride given in elements (n or 7*n).
    pub unsafe fn run(
        &mut self,
        stream: &CudaStream,
        shape: [usize; 4],
        w: u64,
        x: u64,
        y: u64,
    ) -> Result<()> {
        if !self.plans.contains_key(&shape) {
            let p = self.prepare(shape)?;
            // Bound descriptor count across variable-length requests.
            if self.plans.len() >= 256 {
                self.plans.clear();
            }
            self.plans.insert(shape, p);
        }
        let p = &self.plans[&shape];
        lt::matmul(
            self.handle.0,
            p.desc.0,
            from_ref(&1f32).cast(),
            from_ref(&0f32).cast(),
            w as _,
            p.w.0,
            x as _,
            p.x.0,
            y as _,
            p.y.0,
            y as _,
            p.y.0,
            &p.algo,
            std::ptr::null_mut(),
            0,
            stream.cu_stream() as _,
        )?;
        Ok(())
    }
}

/// The FP32 DACVAE encoder runs before graph capture, usually only on a
/// reference cache miss. Use temporary descriptors and no device workspace.
pub struct Encoder {
    handle: Handle,
}

impl Encoder {
    pub fn open() -> Result<Self> {
        ensure!(unsafe { is_culib_present() }, "cuBLASLt unavailable");
        Ok(Self {
            handle: Handle(lt::create_handle()?),
        })
    }

    /// Caller checks contiguous FP32 X[m,k], W[n,k], non-aliasing Y[m,n].
    /// Reject a split reduction before submitting the product. Bias is
    /// deliberately left to the usual separate FP32 addition.
    pub unsafe fn linear(
        &self,
        stream: &CudaStream,
        [m, n, k]: [usize; 3],
        w: u64,
        x: u64,
        y: u64,
    ) -> Result<bool> {
        use cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED;
        use cudaDataType::CUDA_R_32F;
        let handle = self.handle.0;
        let layout = |a: usize, b: usize| {
            lt::create_matrix_layout(CUDA_R_32F, a as u64, b as u64, a as i64).map(Layout)
        };
        let a = layout(k, n)?;
        let b = layout(k, m)?;
        let c = layout(n, m)?;
        let desc = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )?);
        let op = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        lt::set_matmul_desc_attribute(
            desc.0,
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            from_ref(&op).cast(),
            size_of_val(&op),
        )?;
        let pref = Pref(lt::create_matmul_pref()?);
        let plan = match lt::get_matmul_algo_heuristic(handle, desc.0, a.0, b.0, c.0, c.0, pref.0) {
            Ok(p) if p.workspaceSize == 0 => p,
            Ok(_) | Err(lt::CublasError(CUBLAS_STATUS_NOT_SUPPORTED)) => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        let mut splits = 0u32;
        let mut written = 0;
        cublasLtMatmulAlgoConfigGetAttribute(
            &plan.algo,
            cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            std::ptr::from_mut(&mut splits).cast(),
            size_of_val(&splits),
            &mut written,
        )
        .result()?;
        if written != size_of_val(&splits) || splits > 1 {
            return Ok(false);
        }
        match lt::matmul(
            handle,
            desc.0,
            from_ref(&1f32).cast(),
            from_ref(&0f32).cast(),
            w as _,
            a.0,
            x as _,
            b.0,
            y as _,
            c.0,
            y as _,
            c.0,
            &plan.algo,
            std::ptr::null_mut(),
            0,
            stream.cu_stream() as _,
        ) {
            Ok(()) => Ok(true),
            Err(lt::CublasError(CUBLAS_STATUS_NOT_SUPPORTED)) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

pub fn ada_version_matches() -> bool {
    unsafe { is_culib_present() && cublasLtGetVersion() == 130501 }
}

/// SM89 long DiT projections. Unlike Velocity, keep FP32 output until the
/// original rounding kernel. No addresses or scratch are bound to a plan.
pub struct AdaProjection {
    tuned: bool,
    ranks: [Option<usize>; 3],
    plans: std::collections::HashMap<[usize; 3], Option<Plan>>,
    handle: Handle,
}

impl AdaProjection {
    const LIMIT: usize = 8;

    pub fn open(tuned: bool) -> Result<Self> {
        ensure!(unsafe { is_culib_present() }, "cuBLASLt unavailable");
        if tuned {
            return Ok(Self {
                tuned,
                ranks: [Some(2), Some(3), None],
                plans: Default::default(),
                handle: Handle(lt::create_handle()?),
            });
        }
        let rank = |name: &str, default: Option<usize>| -> Result<Option<usize>> {
            let Ok(value) = std::env::var(name) else {
                return Ok(default);
            };
            if value == "off" {
                return Ok(None);
            }
            let i = value.parse::<usize>()?;
            ensure!(i < Self::LIMIT, "invalid {name} rank");
            Ok(Some(i))
        };
        let default = rank("IRO_CUDA_SM89_LT_RANK", Some(0))?;
        Ok(Self {
            tuned,
            ranks: [
                rank("IRO_CUDA_SM89_LT_SQUARE", default)?,
                rank("IRO_CUDA_SM89_LT_UP", default)?,
                rank("IRO_CUDA_SM89_LT_DOWN", default)?,
            ],
            plans: Default::default(),
            handle: Handle(lt::create_handle()?),
        })
    }

    fn prepare(&self, [rows, n, k]: [usize; 3], rank: usize) -> Result<Option<Plan>> {
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        let layout = |ty, r: usize, c: usize| {
            lt::create_matrix_layout(ty, r as u64, c as u64, r as i64).map(Layout)
        };
        let w = layout(CUDA_R_16BF, k, n)?;
        let x = layout(CUDA_R_16BF, k, rows)?;
        let y = layout(CUDA_R_32F, n, rows)?;
        let desc = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )?);
        let op = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        // Default preference requires 256-byte alignment and zero workspace.
        let pref = Pref(lt::create_matmul_pref()?);
        let mut results = [std::mem::MaybeUninit::uninit(); Self::LIMIT];
        let mut count = 0;
        unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                from_ref(&op).cast(),
                size_of_val(&op),
            )?;
            let status = cublasLtMatmulAlgoGetHeuristic(
                self.handle.0,
                desc.0,
                w.0,
                x.0,
                y.0,
                y.0,
                pref.0,
                Self::LIMIT as i32,
                results.as_mut_ptr().cast(),
                &mut count,
            );
            if status == cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED {
                return Ok(None);
            }
            status.result()?;
            if count <= rank as i32 {
                return Ok(None);
            }
            let candidate: cublasLtMatmulHeuristicResult_t = results[rank].assume_init();
            if candidate.state.result().is_err() || candidate.workspaceSize != 0 {
                return Ok(None);
            }
            let mut splits = 0u32;
            let mut written = 0;
            cublasLtMatmulAlgoConfigGetAttribute(
                &candidate.algo,
                cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                std::ptr::from_mut(&mut splits).cast(),
                size_of_val(&splits),
                &mut written,
            )
            .result()?;
            if written != size_of_val(&splits) || splits > 1 {
                return Ok(None);
            }
            Ok(Some(Plan {
                rows,
                bias: 0,
                desc,
                w,
                x,
                y,
                algo: candidate.algo,
            }))
        }
    }

    pub fn accepts(&self, [m, n, k]: [usize; 3]) -> bool {
        if self.tuned {
            return matches!((m, n, k), (1500, 1280, 1280) | (1500 | 3000, 3680, 1280));
        }
        (1024..=4500).contains(&m) && matches!((n, k), (1280, 1280 | 3680) | (3680, 1280))
    }

    /// Caller validates contiguous BF16 W[n,k], X[m,k] and distinct FP32
    /// Y[m,n]. False selects the ordinary cuBLAS path before writing Y.
    pub unsafe fn run(
        &mut self,
        stream: &CudaStream,
        shape: [usize; 3],
        w: u64,
        x: u64,
        y: u64,
    ) -> Result<bool> {
        use cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        if (w | x | y) & 255 != 0 {
            return Ok(false);
        }
        let Some(rank) = (match shape {
            [_, 1280, 1280] => self.ranks[0],
            [_, 3680, 1280] => self.ranks[1],
            [_, 1280, 3680] => self.ranks[2],
            _ => None,
        }) else {
            return Ok(false);
        };
        if !self.plans.contains_key(&shape) {
            if stream.capture_status()? != CU_STREAM_CAPTURE_STATUS_NONE {
                return Ok(false);
            }
            let plan = self.prepare(shape, rank)?;
            if self.plans.len() >= 256 {
                self.plans.clear();
            }
            self.plans.insert(shape, plan);
        }
        let Some(p) = &self.plans[&shape] else {
            return Ok(false);
        };
        match lt::matmul(
            self.handle.0,
            p.desc.0,
            from_ref(&1f32).cast(),
            from_ref(&0f32).cast(),
            w as _,
            p.w.0,
            x as _,
            p.x.0,
            y as _,
            p.y.0,
            y as _,
            p.y.0,
            &p.algo,
            std::ptr::null_mut(),
            0,
            stream.cu_stream() as _,
        ) {
            Ok(()) => Ok(true),
            Err(lt::CublasError(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED)) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

// Only shapes measured by ada_bf16_candidates against native BF16 output.
// Both SwiGLU projections consume the same packed X and need no Lt workspace.
fn ada_up_config([rows, n, k]: [usize; 3]) -> Option<Config> {
    use cublasLtMatmulStages_t::*;
    use cublasLtMatmulTile_t::*;
    let (algorithm, tile, stages) = match (rows, n, k) {
        (150 | 375, 3680, 1280) => (21, CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_32x6),
        (200 | 225 | 250, 3680, 1280) => {
            (6, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x3)
        }
        (3000, 3680, 1280) => (5, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x1),
        _ => return None,
    };
    Some(Config {
        algorithm,
        tile,
        stages,
        custom: 0,
        splits: 0,
        reduction: OUTPUT,
        swizzle: 0,
    })
}

// SM120 BF16 only. Preserve every split-K plan: the 150-row down
// projection in particular must still reduce four rounded partials.
fn packed_config([rows, n, k]: [usize; 3]) -> Option<Config> {
    use cublasLtMatmulStages_t::*;
    use cublasLtMatmulTile_t::*;
    let (algorithm, tile, stages, custom) = match (rows, n, k) {
        (50, 1280, 1280 | 3680) => (
            67,
            CUBLASLT_MATMUL_TILE_64x24,
            CUBLASLT_MATMUL_STAGES_128xAUTO,
            142,
        ),
        (150, 1280, 1280) => (
            21,
            CUBLASLT_MATMUL_TILE_64x64,
            CUBLASLT_MATMUL_STAGES_32x10,
            0,
        ),
        (150, 3680, 1280) => (
            67,
            CUBLASLT_MATMUL_TILE_128x80,
            CUBLASLT_MATMUL_STAGES_64xAUTO,
            31,
        ),
        (1500 | 4500, 1280, 3680) => (
            21,
            CUBLASLT_MATMUL_TILE_128x256,
            CUBLASLT_MATMUL_STAGES_32x3,
            0,
        ),
        _ => return None,
    };
    Some(Config {
        algorithm,
        tile,
        stages,
        custom,
        splits: 0,
        reduction: OUTPUT,
        swizzle: 0,
    })
}

pub struct Velocity {
    // Zero-workspace packed products alternate 50 and 150 rows.
    // Keep these few shapes separate from the ordinary workspace plans.
    plans: std::collections::HashMap<(usize, usize, usize), Plan>,
    ada: bool,
    ada_r4: bool,
    ada_up: bool,
    short_packed: bool,
    long_down: bool,
    dit: bool,
    text: bool,
    prefix: bool,
    short: bool,
    handle: Handle,
    reference: bool,
}

impl Velocity {
    // Try the 12.8 reference's BF16 algorithm only after checking the
    // current library and device support it within the workspace limit.
    fn candidate(
        &self,
        desc: &Desc,
        w: &Layout,
        x: &Layout,
        y: &Layout,
        config: Config,
        workspace: usize,
    ) -> Result<cublasLtMatmulAlgo_t> {
        use cublasLtMatmulAlgoConfigAttributes_t::*;
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        use std::mem::MaybeUninit;
        let mut algo = MaybeUninit::uninit();
        let mut result = MaybeUninit::uninit();
        unsafe {
            cublasLtMatmulAlgoInit(
                self.handle.0,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                CUDA_R_32F,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                config.algorithm,
                algo.as_mut_ptr(),
            )
            .result()?;
            let mut algo = algo.assume_init();
            let mut set = |attr, value: u32| {
                cublasLtMatmulAlgoConfigSetAttribute(
                    &mut algo,
                    attr,
                    from_ref(&value).cast(),
                    size_of_val(&value),
                )
                .result()
            };
            set(CUBLASLT_ALGO_CONFIG_TILE_ID, config.tile as u32)?;
            set(CUBLASLT_ALGO_CONFIG_STAGES_ID, config.stages as u32)?;
            if config.custom != 0 {
                set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, config.custom)?;
            }
            if config.swizzle != 0 {
                set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, config.swizzle)?;
            }
            if config.splits > 0 {
                set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, config.splits)?;
                set(
                    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                    config.reduction as u32,
                )?;
            }
            cublasLtMatmulAlgoCheck(
                self.handle.0,
                desc.0,
                w.0,
                x.0,
                y.0,
                y.0,
                &algo,
                result.as_mut_ptr(),
            )
            .result()?;
            let result = result.assume_init();
            result.state.result()?;
            ensure!(
                result.workspaceSize <= workspace,
                "velocity workspace limit"
            );
            Ok(algo)
        }
    }

    pub fn deferred_bias(&self, rows: usize) -> bool {
        if self.ada_r4 {
            return ada_projection([rows, 32, 1280]).is_some();
        }
        // cuBLASLt 12.8 on SM120, W[32,1280], 1 MiB, BF16 epilogue:
        // a sweep over M=1..768 shows a contiguous split-K interval.
        // Both reported split counts (8/9) reduce 192-wide BF16 partials.
        // 13.3's bias epilogue adds before the same reduction has rounded.
        self.reference && (52..=532).contains(&rows)
    }

    pub fn dit(&self, m: usize, n: usize, k: usize) -> bool {
        if self.ada_r4 {
            return n != 32 && ada_projection([m, n, k]).is_some();
        }
        self.dit
            && self.reference
            && (self.text || (n >= 1280 && k >= 1280))
            && (self.prefix || (n != 1996 && k != 1996))
            && projection(m, n, k, self.short).is_some()
    }

    pub fn with_ada_r4(mut self, tuned: bool) -> Self {
        self.ada_r4 = self.ada
            && tuned
            && self.reference
            && self.text
            && std::env::var("IRO_CUDA_SM89_PROJECTIONS").as_deref() != Ok("0");
        self.ada_up = self.ada_r4 && std::env::var("IRO_CUDA_SM89_UP").as_deref() != Ok("0");
        self
    }

    pub fn dit_workspace(&self, rows: usize) -> usize {
        // 3 BF16 partials, up to 640 * 1280 * 3 * 2 bytes. Keep this
        // prefix disjoint from packed X and Y at all graph replays.
        if self.ada_r4 && (577..=640).contains(&rows) {
            5 << 20
        } else {
            DIT_WORKSPACE
        }
    }

    pub fn new(reference: bool, mode: &str, ada: bool) -> Result<Self> {
        ensure!(unsafe { is_culib_present() }, "cuBLASLt unavailable");
        Ok(Self {
            plans: std::collections::HashMap::new(),
            dit: matches!(mode, "bf16dit" | "bf16text"),
            short_packed: std::env::var("IRO_CUDA_SHORT_PACKED").as_deref() != Ok("0"),
            long_down: std::env::var("IRO_CUDA_LONG_DOWN").as_deref() != Ok("0"),
            text: mode == "bf16text",
            prefix: std::env::var("IRO_CUDA_PREFIX_LT").as_deref() == Ok("1"),
            short: std::env::var("IRO_CUDA_SHORT_LT").as_deref() == Ok("1"),
            handle: Handle(lt::create_handle()?),
            reference,
            ada,
            ada_r4: false,
            ada_up: false,
        })
    }

    fn packed_plan(&self, shape: [usize; 3]) -> Option<Config> {
        if self.ada_r4 {
            return self.ada_up.then(|| ada_up_config(shape)).flatten();
        }
        let enabled = if shape[0] <= 150 {
            self.short_packed && !self.short
        } else {
            self.long_down
        };
        enabled.then(|| packed_config(shape)).flatten()
    }

    // Only use the measured zero-workspace algorithm. If it isn't available,
    // keep the caller's original cuBLAS GEMM rather than an arbitrary Lt plan.
    pub fn prepare_packed(&mut self, shape: [usize; 3]) -> bool {
        let [rows, n, k] = shape;
        if !self.reference || !self.dit || self.packed_plan(shape).is_none() {
            return false;
        }
        let key = (n, k, rows);
        if !self.plans.contains_key(&key) {
            let Ok(plan) = self.prepare(shape, 0, 0) else {
                if self.ada_r4 {
                    self.ada_up = false;
                } else if rows <= 150 {
                    self.short_packed = false;
                } else {
                    self.long_down = false;
                }
                return false;
            };
            self.plans.insert(key, plan);
        }
        true
    }

    fn prepare(&self, [rows, n, k]: [usize; 3], bias: u64, workspace: usize) -> Result<Plan> {
        use cublasLtMatmulDescAttributes_t::*;
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        let w = Layout(lt::create_matrix_layout(
            CUDA_R_16BF,
            k as u64,
            n as u64,
            k as i64,
        )?);
        let x = Layout(lt::create_matrix_layout(
            CUDA_R_16BF,
            k as u64,
            rows as u64,
            k as i64,
        )?);
        let y = Layout(lt::create_matrix_layout(
            CUDA_R_16BF,
            n as u64,
            rows as u64,
            n as i64,
        )?);
        let desc = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )?);
        let pref = Pref(lt::create_matmul_pref()?);
        let op = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        let epilogue = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
        let budget = workspace as u64;
        // Attribute values are copied into the descriptors. The packed bias
        // pointer is checked every time the cached plan is used.
        let split = n == 32 && self.deferred_bias(rows);
        let algo = unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                CUBLASLT_MATMUL_DESC_TRANSA,
                from_ref(&op).cast(),
                size_of_val(&op),
            )?;
            if !split && bias != 0 {
                lt::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_EPILOGUE,
                    from_ref(&epilogue).cast(),
                    size_of_val(&epilogue),
                )?;
                lt::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    from_ref(&bias).cast(),
                    size_of_val(&bias),
                )?;
            }
            lt::set_matmul_pref_attribute(
                pref.0,
                cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                from_ref(&budget).cast(),
                size_of_val(&budget),
            )?;
            let heuristic =
                lt::get_matmul_algo_heuristic(self.handle.0, desc.0, w.0, x.0, y.0, y.0, pref.0)?;
            ensure!(
                heuristic.workspaceSize <= workspace,
                "cuBLASLt heuristic exceeded workspace budget"
            );
            heuristic.algo
        };
        let algo = if workspace == 0 {
            let config = self
                .packed_plan([rows, n, k])
                .ok_or_else(|| anyhow::anyhow!("unsupported packed projection"))?;
            self.candidate(&desc, &w, &x, &y, config, 0)?
        } else if self.reference {
            use cublasLtMatmulStages_t::*;
            // SM89 torch 2.10 cu128 uses two in-place partials for this
            // ModernBERT down projection (probe_text.py).
            let config = if let Some(config) = ada_projection([rows, n, k]).filter(|_| self.ada_r4)
            {
                config
            } else if self.ada && matches!((rows, n, k), (97..=128, 768, 3072)) {
                Config {
                    custom: 0,
                    algorithm: 6,
                    tile: cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_64x64,
                    stages: CUBLASLT_MATMUL_STAGES_64x5,
                    splits: 2,
                    reduction: INPLACE,
                    swizzle: 0,
                }
            } else if n != 32 {
                projection(rows, n, k, self.short).unwrap()
            } else {
                Config {
                    custom: 0,
                    algorithm: 21,
                    tile: cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_32x32,
                    stages: if split {
                        CUBLASLT_MATMUL_STAGES_128x1
                    } else {
                        CUBLASLT_MATMUL_STAGES_128x2
                    },
                    splits: if split { 9 } else { 0 },
                    reduction: OUTPUT,
                    swizzle: 0,
                }
            };
            self.candidate(&desc, &w, &x, &y, config, workspace)
                .unwrap_or(algo)
        } else {
            algo
        };
        Ok(Plan {
            rows,
            bias,
            desc,
            w,
            x,
            y,
            algo,
        })
    }

    /// Caller validates BF16 X[m,k], W[n,k], Y[m,n], an optional n-element
    /// bias and the specified scratch capacity, live on this stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &mut self,
        stream: &CudaStream,
        shape: [usize; 3],
        w: u64,
        x: u64,
        y: u64,
        bias: u64,
        scratch: u64,
        workspace: usize,
    ) -> Result<()> {
        let [rows, n, k] = shape;
        let key = (n, k, if workspace == 0 { rows } else { 0 });
        if self
            .plans
            .get(&key)
            .is_none_or(|p| p.rows != rows || p.bias != bias)
        {
            self.plans
                .insert(key, self.prepare(shape, bias, workspace)?);
        }
        let p = &self.plans[&key];
        lt::matmul(
            self.handle.0,
            p.desc.0,
            from_ref(&1f32).cast(),
            from_ref(&0f32).cast(),
            w as _,
            p.w.0,
            x as _,
            p.x.0,
            y as _,
            p.y.0,
            y as _,
            p.y.0,
            &p.algo,
            scratch as _,
            workspace,
            stream.cu_stream() as _,
        )?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "lt_tests.rs"]
mod tests;
