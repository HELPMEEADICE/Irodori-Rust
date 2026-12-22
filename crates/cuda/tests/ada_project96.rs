//! Compare the SM89 96-row residual projections to the 128-row kernels.
//! IRO_CUDA_PROFILE=1 enables interleaved, synchronized graph microbenchmarks.
use anyhow::{ensure, Result};
use cudarc::{
    driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, CudaSlice, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
use std::{env, time::Instant};

const SOURCE: &str = concat!(
    include_str!("../kernels/ops.cu"),
    "\n",
    include_str!("../kernels/flash.cu"),
    "\n",
    include_str!("../kernels/up.cu")
);

#[test]
#[ignore = "requires SM89 and NVRTC"]
fn residual_projection() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9) {
        return Ok(());
    }
    // Everything below lives on one stream, through the last replay.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let options = CompileOptions {
        arch: Some("compute_80"),
        fmad: Some(false),
        ..Default::default()
    };
    let module = ctx.load_module(compile_ptx_with_opts(SOURCE, options)?)?;
    let timed = env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let mut seed = 1234u32;
    let mut random = |count: usize| {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 / 2147483648.).to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>()
    };
    const N: usize = 1280;
    for (k, names) in [
        (3680, ["long_down", "ada_long_down96"]),
        (1280, ["long_wo", "ada_long_wo96"]),
    ] {
        let w = stream.clone_htod(&random(k * N))?;
        for rows in [95usize, 96, 97, 1500, 3000] {
            let x = stream.clone_htod(&random(rows * k))?;
            let fp = |v: Vec<u16>| v.into_iter().map(|x| (x as u32) << 16).collect::<Vec<_>>();
            let skip = stream.clone_htod(&fp(random(rows * N)))?;
            let gate = stream.clone_htod(&fp(random(N)))?;
            let guard = vec![u32::MAX; (rows + 128) * N];
            let mut y = stream.clone_htod(&guard)?;
            let mut expected = None;
            let mut graphs = vec![];
            for (name, height) in names.into_iter().zip([128, 96]) {
                let kernel = module.load_function(name)?;
                let cfg = LaunchConfig {
                    grid_dim: (10, rows.div_ceil(height) as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let launch = |y: &mut CudaSlice<u32>| unsafe {
                    stream
                        .launch_builder(&kernel)
                        .arg(y)
                        .arg(&x)
                        .arg(&w)
                        .arg(&skip)
                        .arg(&gate)
                        .arg(&(rows as u32))
                        .launch(cfg)
                };
                stream.memcpy_htod(&guard, &mut y)?;
                launch(&mut y)?;
                let out = stream.clone_dtoh(&y)?;
                ensure!(out[rows * N..] == guard[rows * N..], "{name} guard {rows}");
                ensure!(out[..rows * N]
                    .iter()
                    .all(|&a| f32::from_bits(a).is_finite()));
                let reference = expected.get_or_insert(out.clone());
                ensure!(&out == reference, "{name} eager {rows}");
                stream.memcpy_htod(&guard, &mut y)?;
                stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                for _ in 0..8 {
                    launch(&mut y)?;
                }
                let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
                graph.launch()?;
                stream.synchronize()?;
                ensure!(stream.clone_dtoh(&y)? == out, "{name} replay {rows}");
                graphs.push((name, graph));
            }
            eprintln!("ADA_PROJ_BITS,{rows},{k},{}", rows * N);
            if timed && rows >= 1500 {
                for round in 0..24 {
                    for j in 0..2 {
                        let (name, graph) = &graphs[(round + j) % 2];
                        stream.synchronize()?;
                        let start = Instant::now();
                        for _ in 0..8 {
                            graph.launch()?;
                        }
                        stream.synchronize()?;
                        let us = start.elapsed().as_secs_f64() * 1e6 / 64.;
                        eprintln!("ADA_PROJ_US,{name},{rows},{round},{us:.3}");
                    }
                }
            }
        }
    }
    Ok(())
}
