//! Verify projection policy and compare BF16-output plans on SM89.
use super::*;

#[test]
fn ada_bias_intervals() {
    for rows in 1..=4500 {
        let residual = ada_projection([rows, 512, 1024]);
        assert_eq!(residual.is_some(), (97..=109).contains(&rows));
        if let Some(c) = residual {
            assert_eq!(
                (c.algorithm, c.splits, c.reduction, c.swizzle),
                (6, 5, OUTPUT, 1)
            );
        }
        let velocity = ada_projection([rows, 32, 1280]);
        let splits = match rows {
            52..=256 | 321..=487 => 9,
            257..=320 | 488..=576 => 8,
            _ => 0,
        };
        assert_eq!(velocity.map_or(0, |c| c.splits), splits);
        let down = ada_projection([rows, 1280, 3680]);
        assert_eq!(down.is_some(), (577..=640).contains(&rows));
        for (n, k) in [(1280, 1280), (3680, 1280), (768, 3072)] {
            assert!(ada_projection([rows, n, k]).is_none());
        }
    }
}

// Compare true BF16 output, before unpack/bias. Rotate weights in the
// graph and rotate candidate order across rounds to limit cache bias.
#[test]
#[ignore = "requires CUDA SM89 and IRO_CUDA_PROFILE=1"]
fn ada_bf16_candidates() -> Result<()> {
    use crate::{cublas, cublasGemmAlgo_t, CudaBlas, CUBLAS_COMPUTE_32F, CUDA_R_16BF, N, T};
    use cublasLtMatmulAlgoConfigAttributes_t::*;
    use cudarc::driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, DevicePtr,
    };
    use std::{mem::MaybeUninit, time::Instant};

    if std::env::var("IRO_CUDA_PROFILE").as_deref() != Ok("1") {
        return Ok(());
    }
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9) || !ada_version_matches() {
        return Ok(());
    }
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let blas = CudaBlas::new(stream.clone())?;
    let lt = Velocity::new(false, "bf16lt", false)?;
    let pref = Pref(lt::create_matmul_pref()?);
    const LIMIT: usize = 16;
    const REPEAT: usize = 10;
    let mut seed = 72151u32;
    let mut input = |size, scale: f32| {
        let values: Vec<u16> = (0..size)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 * scale).to_bits() >> 16) as u16
            })
            .collect();
        stream.clone_htod(&values)
    };
    let x = input(3000 * 3680, 1. / 2147483648.)?;
    let w = input(REPEAT * 1280 * 3680, 0.05 / 2147483648.)?;
    let xp = x.device_ptr(&stream).0;
    let wp = w.device_ptr(&stream).0;
    for m in [25, 50, 75, 100, 125, 150, 200, 225, 250, 375, 1500, 3000] {
        for (n, k) in [(1280, 1280), (3680, 1280), (1280, 3680)] {
            let mut y = stream.alloc_zeros::<u16>(m * n)?;
            let yp = y.device_ptr(&stream).0;
            let p = lt.prepare([m, n, k], 0, WORKSPACE)?;
            let mut results = [MaybeUninit::<cublasLtMatmulHeuristicResult_t>::uninit(); LIMIT];
            let mut count = 0;
            unsafe {
                cublasLtMatmulAlgoGetHeuristic(
                    lt.handle.0,
                    p.desc.0,
                    p.w.0,
                    p.x.0,
                    p.y.0,
                    p.y.0,
                    pref.0,
                    LIMIT as i32,
                    results.as_mut_ptr().cast(),
                    &mut count,
                )
                .result()?;
            }
            let mut graphs = Vec::new();
            let mut expected = Vec::new();
            for rank in -1..count {
                let mut params = [0u32; 7];
                let algo = if rank < 0 {
                    None
                } else {
                    let r = unsafe { results[rank as usize].assume_init() };
                    if r.state.result().is_err() || r.workspaceSize != 0 {
                        continue;
                    }
                    for (dst, attr) in params.iter_mut().zip([
                        CUBLASLT_ALGO_CONFIG_ID,
                        CUBLASLT_ALGO_CONFIG_TILE_ID,
                        CUBLASLT_ALGO_CONFIG_STAGES_ID,
                        CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                        CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                        CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                    ]) {
                        let mut bytes = 0;
                        unsafe {
                            cublasLtMatmulAlgoConfigGetAttribute(
                                &r.algo,
                                attr,
                                std::ptr::from_mut(dst).cast(),
                                size_of::<u32>(),
                                &mut bytes,
                            )
                            .result()?;
                        }
                        ensure!(bytes == size_of::<u32>());
                    }
                    if params[3] > 1 {
                        continue;
                    }
                    Some(r.algo)
                };
                let run = |i| -> Result<()> {
                    let weight = wp + (i * n * k * 2) as u64;
                    unsafe {
                        if let Some(algo) = &algo {
                            lt::matmul(
                                lt.handle.0,
                                p.desc.0,
                                from_ref(&1f32).cast(),
                                from_ref(&0f32).cast(),
                                weight as _,
                                p.w.0,
                                xp as _,
                                p.x.0,
                                yp as _,
                                p.y.0,
                                yp as _,
                                p.y.0,
                                algo,
                                std::ptr::null_mut(),
                                0,
                                stream.cu_stream() as _,
                            )?;
                        } else {
                            cublas::result::gemm_ex(
                                *blas.handle(),
                                T,
                                N,
                                n as i32,
                                m as i32,
                                k as i32,
                                from_ref(&1f32).cast(),
                                weight as _,
                                CUDA_R_16BF,
                                k as i32,
                                xp as _,
                                CUDA_R_16BF,
                                k as i32,
                                from_ref(&0f32).cast(),
                                yp as _,
                                CUDA_R_16BF,
                                n as i32,
                                CUBLAS_COMPUTE_32F,
                                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                            )?;
                        }
                    }
                    Ok(())
                };
                run(REPEAT - 1)?;
                let actual = stream.clone_dtoh(&y)?;
                if rank < 0 {
                    expected.clone_from(&actual);
                }
                let exact = actual == expected;
                stream.memset_zeros(&mut y)?;
                stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                for i in 0..REPEAT {
                    run(i)?;
                }
                let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
                graph.launch()?;
                ensure!(
                    stream.clone_dtoh(&y)? == actual,
                    "replay {m}x{n}x{k} rank={rank}"
                );
                graphs.push((rank, exact, params, graph, Vec::new()));
            }
            for round in 0..11 {
                for j in 0..graphs.len() {
                    let i = (round + j) % graphs.len();
                    let (_, _, _, graph, samples) = &mut graphs[i];
                    let timer = Instant::now();
                    graph.launch()?;
                    stream.synchronize()?;
                    if round >= 2 {
                        samples.push(timer.elapsed().as_secs_f64() * 1e6 / REPEAT as f64);
                    }
                }
            }
            for (
                rank,
                exact,
                [id, tile, stages, splits, scheme, swizzle, custom],
                _,
                mut samples,
            ) in graphs
            {
                samples.sort_by(f64::total_cmp);
                eprintln!("ADA_BF16,{m},{n},{k},{rank},{exact},{id},{tile},{stages},{splits},{scheme},{swizzle},{custom},{:.3}",samples[4]);
            }
        }
    }
    Ok(())
}

#[test]
fn packed_plans_preserve_reference_splits() {
    for rows in 1..=4500 {
        for (n, k) in [(1280, 1280), (1280, 3680), (3680, 1280)] {
            if let Some(c) = packed_config([rows, n, k]) {
                assert_eq!(c.splits, 0);
                assert!(projection(rows, n, k, false).is_none_or(|p| p.splits == 0));
                assert_eq!(c.algorithm == 67, c.custom != 0);
            }
        }
    }
    assert!(packed_config([150, 1280, 3680]).is_none());
    assert_eq!(projection(150, 1280, 3680, false).unwrap().splits, 4);
}
