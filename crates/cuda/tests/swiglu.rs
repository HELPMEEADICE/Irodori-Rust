//! Compare hidden BF16 values before a subsequent GEMM can hide differences.
use anyhow::Result;
use cudarc::{
    cublas::{
        self,
        sys::{
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t,
            cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T},
            cudaDataType::CUDA_R_16BF,
        },
        CudaBlas,
    },
    driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, DevicePtr, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
use std::ptr::from_ref;
const H: usize = 3680;
const D: usize = 1280;

#[test]
#[ignore = "requires CUDA SM89 or SM120 and NVRTC"]
fn swiglu_before_down_projection() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let cc = ctx.compute_capability()?;
    if !matches!(cc, (8, 9) | (12, 0)) {
        return Ok(());
    }
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let blas = CudaBlas::new(s.clone())?;
    let compile = |up: &str| -> Result<_> {
        let src = [
            include_str!("../kernels/ops.cu"),
            include_str!("../kernels/flash.cu"),
            up,
            r#"
KERNEL reference_silu(unsigned short *out) {
    unsigned short i=blockIdx.x*256+threadIdx.x;
    float v=unpack_value(i,0);
    out[i]=to_bf(v/(1.f+expf(-v)));
}
"#,
        ]
        .join("\n");
        Ok(ctx.load_module(compile_ptx_with_opts(
            &src,
            CompileOptions {
                arch: Some("compute_80"),
                fmad: Some(false),
                ..Default::default()
            },
        )?)?)
    };
    let module = compile(include_str!("../kernels/up.cu"))?;
    // Compare the same edge-aware entry point across revisions. Keep the
    // previous module alive until all its graph replays have completed.
    let previous = if cc == (8, 9) {
        std::env::var_os("IRO_CUDA_TEST_SWIGLU_BASE")
            .map(|path| compile(&std::fs::read_to_string(path)?))
            .transpose()?
    } else {
        None
    };
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let mut lut = s.alloc_zeros::<u16>(65536)?;
    let mut expected = s.alloc_zeros::<u16>(65536)?;
    let cfg = LaunchConfig {
        grid_dim: (256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        s.launch_builder(&module.load_function("init_silu")?)
            .arg(&mut lut)
            .launch(cfg)?;
        s.launch_builder(&module.load_function("reference_silu")?)
            .arg(&mut expected)
            .launch(cfg)?;
    }
    assert!(
        s.clone_dtoh(&lut)? == s.clone_dtoh(&expected)?,
        "SiLU table mismatch"
    );
    let base = module.load_function("packed_swiglu")?;
    let mut seed = 32545u32;
    let mut input = |len: usize, scale: f32| -> Result<_> {
        let host: Vec<_> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed as i32 as f32 * scale).to_bits()) >> 16) as u16
            })
            .collect();
        Ok(s.clone_htod(&host)?)
    };
    let w1 = input(H * D, 0.05 / 2147483648.)?;
    let w3 = input(H * D, 0.05 / 2147483648.)?;
    let g = w1.device_ptr(&s).0;
    let u = w3.device_ptr(&s).0;

    for m in [1500usize, 3000, 4500] {
        if m == 3000 && cc != (8, 9) {
            continue;
        }
        let x = input(m * D, 1. / 2147483648.)?;
        let out = s.alloc_zeros::<u16>((m + 128) * H)?;
        let up = s.alloc_zeros::<u16>(m * H)?;
        let xp = x.device_ptr(&s).0;
        let yp = out.device_ptr(&s).0;
        let tp = up.device_ptr(&s).0;
        let gemm = |w: u64, y: u64| -> Result<()> {
            unsafe {
                cublas::result::gemm_ex(
                    *blas.handle(),
                    T,
                    N,
                    H as i32,
                    m as i32,
                    D as i32,
                    from_ref(&1f32).cast(),
                    w as _,
                    CUDA_R_16BF,
                    D as i32,
                    xp as _,
                    CUDA_R_16BF,
                    D as i32,
                    from_ref(&0f32).cast(),
                    y as _,
                    CUDA_R_16BF,
                    H as i32,
                    CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
            Ok(())
        };
        // Reference is the exact unfused GPU path, including both BF16
        // GEMM epilogues and the SiLU rounding before multiplication.
        gemm(g, yp)?;
        gemm(u, tp)?;
        let n = (m * H / 4) as u32;
        unsafe {
            s.launch_builder(&base)
                .arg(&yp)
                .arg(&tp)
                .arg(&n)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let reference = s.clone_dtoh(&out)?;
        let mut graphs = Vec::new();
        let candidate = match (cc, m) {
            ((8, 9), 1500) => Some("ada_single_swiglu"),
            ((8, 9), 3000) => Some("ada_dual_swiglu"),
            _ => None,
        };
        let baseline = match (&previous, candidate) {
            (Some(old), Some(symbol)) => (old, symbol, "previous"),
            _ => (&module, "dual_swiglu", "dual_swiglu"),
        };
        for (image, symbol, name) in
            std::iter::once(baseline).chain(candidate.map(|symbol| (&module, symbol, symbol)))
        {
            // Overwrite the previous result before testing every eager launch.
            gemm(g, yp)?;
            let kernel = image.load_function(symbol)?;
            if profile {
                eprintln!(
                    "SWIGLU_RESOURCES,{name},{m},{},{},{}",
                    kernel.num_regs()?,
                    kernel.local_size_bytes()?,
                    kernel.shared_size_bytes()?
                );
            }
            let cfg = LaunchConfig {
                grid_dim: (58, m.div_ceil(128) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let launch = || -> Result<()> {
                unsafe {
                    let mut call = s.launch_builder(&kernel);
                    call.arg(&yp).arg(&xp).arg(&g);
                    call.arg(&u).arg(&(m as u32)).arg(&lut).launch(cfg)?;
                }
                Ok(())
            };
            launch()?;
            let actual = s.clone_dtoh(&out)?;
            if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                anyhow::bail!(
                    "{name} M={m}, row={} col={}, BF16 {:04x} != {:04x}",
                    i / H,
                    i % H,
                    actual[i],
                    reference[i]
                );
            }
            gemm(u, yp)?;
            s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            launch()?;
            let graph = s.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
            graph.launch()?;
            assert!(s.clone_dtoh(&out)? == reference, "{name} graph M={m}");
            graphs.push((name, graph));
        }
        if candidate.is_some() && profile {
            for round in 0..44 {
                for j in 0..2 {
                    let (name, graph) = &graphs[(round + j) % 2];
                    s.synchronize()?;
                    let start = std::time::Instant::now();
                    for _ in 0..64 {
                        graph.launch()?;
                    }
                    s.synchronize()?;
                    let us = start.elapsed().as_secs_f64() * 1e6 / 64.;
                    eprintln!("SWIGLU_US,{name},{m},{round},{us:.3}");
                }
            }
        }
    }
    Ok(())
}
