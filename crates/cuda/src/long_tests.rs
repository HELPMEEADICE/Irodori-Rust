//! Compare the long BF16 graph kernels to the original independent products.
use super::{
    cublas, cublasGemmAlgo_t, lt::Velocity, CudaBlas, CUBLAS_COMPUTE_32F, CUDA_R_16BF, N, T,
};
use anyhow::Result;
use cudarc::{
    driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, DevicePtr, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};

#[test]
#[ignore = "requires CUDA SM120 and NVRTC"]
fn long_projection_bits() -> Result<()> {
    const D: usize = 1280;
    const H: usize = 3680;
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (12, 0) {
        return Ok(());
    }
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let blas = CudaBlas::new(stream.clone())?;
    let mut lt = Velocity::new(true, "bf16text", false)?;
    let src = concat!(
        include_str!("../kernels/ops.cu"),
        "\n",
        include_str!("../kernels/flash.cu"),
        "\n",
        include_str!("../kernels/up.cu")
    );
    let module = ctx.load_module(compile_ptx_with_opts(
        src,
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let qkv = module.load_function("long_qkv")?;
    let wo = module.load_function("long_wo")?;
    let down = module.load_function("long_down")?;
    let residual = module.load_function("packed_residual")?;
    let mut seed = 0x19a34u32;
    let mut bf16 = |len: usize, scale: f32| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 * scale).to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>()
    };
    let weights = stream.clone_htod(&bf16(5 * D * D + D * H, 0.05 / 2147483648.))?;
    let wp = weights.device_ptr(&stream).0;
    let weight = |i: usize| wp + (i * D * D * 2) as u64;
    let square = |rows: usize, w: u64, x: u64, y: u64| -> Result<()> {
        unsafe {
            cublas::result::gemm_ex(
                *blas.handle(),
                T,
                N,
                D as i32,
                rows as i32,
                D as i32,
                std::ptr::from_ref(&1f32).cast(),
                w as _,
                CUDA_R_16BF,
                D as i32,
                x as _,
                CUDA_R_16BF,
                D as i32,
                std::ptr::from_ref(&0f32).cast(),
                y as _,
                CUDA_R_16BF,
                D as i32,
                CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    };

    for (rows, stride) in [(1500usize, 1500usize), (4500, 4500), (1500, 4500)] {
        let len = rows * D;
        let slot = stride * D;
        let offset = slot - len;
        // The first guided block receives three identical copies. Compare against
        // all three original 4500-row slices, including padding in the new layout.
        let x = stream.clone_htod(&bf16(len, 1. / 2147483648.).repeat(stride / rows))?;
        let xp = x.device_ptr(&stream).0;
        let reference = stream.alloc_zeros::<u16>(4 * slot)?;
        let dst = reference.device_ptr(&stream).0;
        for i in 0..4 {
            square(stride, weight(i), xp, dst + (i * slot * 2) as u64)?;
        }
        let mut expected = stream.clone_dtoh(&reference)?;
        for matrix in expected.chunks_exact_mut(slot) {
            for block in matrix.chunks_exact(len) {
                assert!(block == &matrix[offset..]);
            }
            matrix[..offset].fill(0);
        }
        let mut actual = stream.alloc_zeros::<u16>(4 * slot)?;
        let ptr = actual.device_ptr(&stream).0 + (offset * 2) as u64;
        let config = LaunchConfig {
            grid_dim: (10, rows.div_ceil(128) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut grid = config;
        grid.grid_dim.2 = 4;
        let project = || -> Result<()> {
            unsafe {
                stream
                    .launch_builder(&qkv)
                    .arg(&ptr)
                    .arg(&xp)
                    .arg(&weight(0))
                    .arg(&weight(1))
                    .arg(&weight(2))
                    .arg(&weight(3))
                    .arg(&(rows as u32))
                    .arg(&(stride as u32))
                    .launch(grid)?;
            }
            Ok(())
        };
        project()?;
        assert!(
            stream.clone_dtoh(&actual)? == expected,
            "QKV M={rows} stride={stride}"
        );
        stream.memset_zeros(&mut actual)?;
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        project()?;
        let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
        graph.launch()?;
        assert!(
            stream.clone_dtoh(&actual)? == expected,
            "replay QKV M={rows} stride={stride}"
        );
        if offset != 0 {
            continue;
        }

        let hidden = stream.clone_htod(&bf16(rows * H, 1. / 2147483648.))?;
        let hp = hidden.device_ptr(&stream).0;
        let skip = stream.clone_htod(
            &(0..len)
                .map(|i| (i % 177) as f32 / 89. - 1.)
                .collect::<Vec<_>>(),
        )?;
        let gate = stream.clone_htod(
            &(0..D)
                .map(|i| (i % 71) as f32 / 37. - 1.)
                .collect::<Vec<_>>(),
        )?;
        let sp = skip.device_ptr(&stream).0;
        let gp = gate.device_ptr(&stream).0;
        let base = stream.alloc_zeros::<u32>(len)?;
        let bp = base.device_ptr(&stream).0;
        let mut fused = stream.alloc_zeros::<u32>(len)?;
        let fp = fused.device_ptr(&stream).0;
        for (kernel, input, weight, k) in [(&wo, xp, weight(4), D), (&down, hp, weight(5), H)] {
            if k == D {
                square(rows, weight, input, dst)?;
            } else {
                let shape = [rows, D, H];
                assert!(lt.prepare_packed(shape));
                unsafe {
                    lt.run(&stream, shape, weight, input, dst, 0, 0, 0)?;
                }
            }
            unsafe {
                stream
                    .launch_builder(&residual)
                    .arg(&bp)
                    .arg(&sp)
                    .arg(&gp)
                    .arg(&dst)
                    .arg(&(len as u32))
                    .launch(LaunchConfig::for_num_elems(len as u32))?;
            }
            let expected = stream.clone_dtoh(&base)?;
            let launch = || -> Result<()> {
                unsafe {
                    stream
                        .launch_builder(kernel)
                        .arg(&fp)
                        .arg(&input)
                        .arg(&weight)
                        .arg(&sp)
                        .arg(&gp)
                        .arg(&(rows as u32))
                        .launch(config)?;
                }
                Ok(())
            };
            launch()?;
            assert!(
                stream.clone_dtoh(&fused)? == expected,
                "residual M={rows} K={k}"
            );
            stream.memset_zeros(&mut fused)?;
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            launch()?;
            let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
            graph.launch()?;
            assert!(
                stream.clone_dtoh(&fused)? == expected,
                "replay M={rows} K={k}"
            );
        }
    }
    Ok(())
}
