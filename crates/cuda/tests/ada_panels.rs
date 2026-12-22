//! Check that SM89 weight-panel traversal changes only CTA order.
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
fn panel_order() -> Result<()> {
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

    for name in ["long_qkv", "long_down", "ada_long_down96"] {
        let k = if name.contains("down") { 3680 } else { 1280 };
        let w = stream.clone_htod(&random(3680 * N))?;
        let w2 = stream.clone_htod(&random(3680 * N))?;
        let w3 = stream.clone_htod(&random(3680 * N))?;
        let w4 = stream.clone_htod(&random(3680 * N))?;
        for rows in [1500usize, 3000] {
            if name == "ada_long_down96" && rows != 1500 {
                continue;
            }
            let x = stream.clone_htod(&random(rows * k))?;
            let fp = |v: Vec<u16>| v.into_iter().map(|x| (x as u32) << 16).collect::<Vec<_>>();
            let skip = stream.clone_htod(&fp(random(rows * N)))?;
            let gate = stream.clone_htod(&fp(random(N)))?;
            let guard = vec![u32::MAX; (rows + 128) * N * 2];
            let mut y = stream.clone_htod(&guard)?;
            let mut expected = None;
            let mut graphs = vec![];
            for id in ["original", "panels"] {
                let height = if name.contains("96") { 96 } else { 128 };
                let kernel = module.load_function(name)?;
                let mut cfg = LaunchConfig {
                    grid_dim: (
                        10,
                        rows.div_ceil(height) as u32,
                        if name == "long_qkv" { 4 } else { 1 },
                    ),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                if id == "panels" {
                    std::mem::swap(&mut cfg.grid_dim.0, &mut cfg.grid_dim.1);
                }
                let launch = |y: &mut CudaSlice<u32>| unsafe {
                    let mut b = stream.launch_builder(&kernel);
                    b.arg(y).arg(&x).arg(&w);
                    let m = rows as u32;
                    match name {
                        "long_qkv" => b.arg(&w2).arg(&w3).arg(&w4).arg(&m).arg(&m),
                        _ => b.arg(&skip).arg(&gate).arg(&m),
                    };
                    b.launch(cfg)
                };
                stream.memcpy_htod(&guard, &mut y)?;
                launch(&mut y)?;
                let out = stream.clone_dtoh(&y)?;
                let words = match name {
                    "long_qkv" => rows * N * 2,
                    _ => rows * N,
                };
                ensure!(out[words..] == guard[words..], "{name} tail {rows}");
                let reference = expected.get_or_insert_with(|| out.clone());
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
                graphs.push((id, graph));
            }
            eprintln!("ADA_PROJ_BITS,{name},{rows},{k}");
            if timed {
                for round in 0..24 {
                    for j in 0..graphs.len() {
                        let (id, graph) = &graphs[(round + j) % graphs.len()];
                        stream.synchronize()?;
                        let start = Instant::now();
                        for _ in 0..8 {
                            graph.launch()?;
                        }
                        stream.synchronize()?;
                        let us = start.elapsed().as_secs_f64() * 1e6 / 64.;
                        eprintln!("ADA_PROJ_US,{name},{rows},{round},{us:.3},{}", id);
                    }
                }
            }
        }
    }
    Ok(())
}
