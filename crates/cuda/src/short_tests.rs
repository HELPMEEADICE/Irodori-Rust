//! Compare raw BF16 results before normalization or the MLP down projection.
use super::lt::{Velocity, DIT_WORKSPACE};
use anyhow::Result;
use cudarc::{
    driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg},
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};

#[test]
#[ignore = "requires CUDA SM120 and NVRTC"]
fn short_split_partials() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (12, 0) {
        return Ok(());
    }
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let src = concat!(
        include_str!("../kernels/ops.cu"),
        "\n",
        include_str!("../kernels/flash.cu"),
        "\n",
        include_str!("../kernels/short.cu")
    );
    let module = ctx.load_module(compile_ptx_with_opts(
        src,
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let lut = stream.alloc_zeros::<u16>(65536)?;
    let table = lut.device_ptr(&stream).0;
    unsafe {
        stream
            .launch_builder(&module.load_function("init_silu")?)
            .arg(&table)
            .launch(LaunchConfig {
                grid_dim: (256, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let mut seed = 535441u32;
    let mut input = |len: usize, scale: f32| -> Result<_> {
        let values: Vec<_> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 * scale).to_bits() >> 16) as u16
            })
            .collect();
        Ok(stream.clone_htod(&values)?)
    };
    let mut lt = Velocity::new(true, "bf16text", false)?;
    let scratch = stream.alloc_zeros::<u8>(DIT_WORKSPACE)?;
    let work = scratch.device_ptr(&stream).0;
    for (rows, n, count) in [(193usize..=240, 1280usize, 4usize), (65..=80, 3680, 2)] {
        let x = input(*rows.end() * 1280, 1. / 2147483648.)?;
        let w = input(count * n * 1280, 0.05 / 2147483648.)?;
        let src = x.device_ptr(&stream).0;
        let weights = w.device_ptr(&stream).0;
        let weight = |j: usize| weights + (j * n * 1280 * 2) as u64;
        for m in rows {
            assert!(lt.dit(m, n, 1280));
            let len = m * n;
            let y = stream.alloc_zeros::<u16>(count * len)?;
            let result_len = if count == 4 { 4 * len } else { len };
            let candidate = stream.alloc_zeros::<u16>(result_len)?;
            let base = y.device_ptr(&stream).0;
            let out = candidate.device_ptr(&stream).0;
            unsafe {
                for j in 0..count {
                    lt.run(
                        &stream,
                        [m, n, 1280],
                        weight(j),
                        src,
                        base + (j * len * 2) as u64,
                        0,
                        work,
                        DIT_WORKSPACE,
                    )?;
                }
                if count == 4 {
                    stream
                        .launch_builder(&module.load_function("short_qkv")?)
                        .arg(&out)
                        .arg(&src)
                        .arg(&weight(0))
                        .arg(&weight(1))
                        .arg(&weight(2))
                        .arg(&weight(3))
                        .arg(&(m as u32))
                        .launch(LaunchConfig {
                            grid_dim: (20, m.div_ceil(80) as u32, 4),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else {
                    let num = (len / 4) as u32;
                    stream
                        .launch_builder(&module.load_function("packed_swiglu")?)
                        .arg(&base)
                        .arg(&(base + (len * 2) as u64))
                        .arg(&num)
                        .launch(LaunchConfig::for_num_elems(num))?;
                    stream
                        .launch_builder(&module.load_function("short_swiglu")?)
                        .arg(&out)
                        .arg(&src)
                        .arg(&weight(0))
                        .arg(&weight(1))
                        .arg(&(m as u32))
                        .arg(&table)
                        .launch(LaunchConfig {
                            grid_dim: (115, m.div_ceil(80) as u32, 1),
                            block_dim: (64, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            let expected = stream.clone_dtoh(&y.slice(..result_len))?;
            let actual = stream.clone_dtoh(&candidate)?;
            assert!(
                expected == actual,
                "BF16 split projection mismatch for M={m}, N={n}"
            );
        }
    }
    Ok(())
}
