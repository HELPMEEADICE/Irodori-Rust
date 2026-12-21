//! Replay post-RoPE, concatenated 20-head Q/K/V independently of the sampler.
//! IRO_CUDA_TEST_ADA_REPLAY is an absolute path to an unmasked K8 trace.
//! Compare after the same BF16 round as joint_sdpa, including signed zero.
use anyhow::{ensure, Result};
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc,
};
use iro_gpu::{Backend, Id, Op};
use std::{env, fs, path::PathBuf};

const D: usize = 20 * 64;

fn put(g: &mut dyn Backend, data: &[u8]) -> Result<Id> {
    let id = g.alloc(data.len())?;
    g.upload(id, data)?;
    Ok(id)
}

#[test]
#[ignore = "requires SM89 and an external K8 trace"]
fn replay_flash() -> Result<()> {
    let Some(dir) = env::var_os("IRO_CUDA_TEST_ADA_REPLAY").map(PathBuf::from) else {
        return Ok(());
    };
    ensure!(CudaContext::new(0)?.compute_capability()? == (8, 9));
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let mut mismatches = 0;
    let audit_bits = env::var("IRO_CUDA_AUDIT_BITS").as_deref() == Ok("1");
    for mode in ["0", "efficient", "k8", "25", "26"] {
        if !audit_bits && matches!(mode, "25" | "26") {
            continue;
        }
        let audit = if matches!(mode, "25" | "26") {
            let source = format!(
                "#define AUDIT_BITS {mode}\n{}\n{}\n{}",
                include_str!("../kernels/ops.cu"),
                include_str!("ada_dot.cu"),
                include_str!("../kernels/flash.cu")
            );
            let module = ctx.load_module(nvrtc::compile_ptx_with_opts(
                source,
                nvrtc::CompileOptions {
                    arch: Some("compute_89"),
                    fmad: Some(false),
                    ..Default::default()
                },
            )?)?;
            Some((
                module.load_function("flash64_k8")?,
                module.load_function("round_output")?,
            ))
        } else {
            None
        };
        env::set_var("IRO_CUDA_FLASH", mode);
        let mut backend = iro_cuda::open(0)?;
        let g = &mut *backend;
        g.set_bf16(true);
        let mut layers = 0;
        for i in 0..12 {
            let path = |name: &str| dir.join(format!("attn_{name}_{i}.f32"));
            if !path("q").try_exists()? {
                continue;
            }
            ensure!(
                !path("valid").try_exists()?,
                "masked trace needs the masked attention test"
            );
            let (q, k, v, y) = (
                fs::read(path("q"))?,
                fs::read(path("k"))?,
                fs::read(path("v"))?,
                fs::read(path("y"))?,
            );
            let rows = q.len() / (4 * D);
            let keys = k.len() / (4 * D);
            ensure!(
                rows > 0
                    && keys >= rows
                    && q.len() == rows * 4 * D
                    && k.len() == keys * 4 * D
                    && v.len() == k.len()
                    && y.len() == q.len()
            );
            let mut got = vec![0; y.len()];
            if let Some((kernel, round)) = &audit {
                let q = stream.clone_htod(&q)?;
                let k = stream.clone_htod(&k)?;
                let v = stream.clone_htod(&v)?;
                let mut tmp = stream.alloc_zeros::<u8>(y.len())?;
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(64) as u32, 20, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(kernel)
                        .arg(&mut tmp)
                        .arg(&q)
                        .arg(&k)
                        .arg(&v)
                        .arg(&(rows as u32))
                        .arg(&(keys as u32))
                        .arg(&20u32)
                        .arg(&0u32)
                        .launch(cfg)?;
                    stream
                        .launch_builder(round)
                        .arg(&mut tmp)
                        .arg(&((rows * D) as i32))
                        .launch(LaunchConfig::for_num_elems((rows * D) as u32))?;
                }
                stream.memcpy_dtoh(&tmp, &mut got)?;
                stream.synchronize()?;
            } else {
                let (q, k, v) = (put(g, &q)?, put(g, &k)?, put(g, &v)?);
                let tmp = g.alloc(y.len())?;
                let out = g.alloc(y.len())?;
                g.run(
                    Op::Attn {
                        rows,
                        keys,
                        heads: 20,
                        window: 0,
                    },
                    tmp,
                    q,
                    k,
                    v,
                )?;
                g.run(
                    Op::Map {
                        kind: 11,
                        len: rows * D,
                        d: D,
                        scale: 1.,
                    },
                    out,
                    tmp,
                    0,
                    0,
                )?;
                g.download(out, &mut got)?;
                for id in [q, k, v, tmp, out] {
                    g.free(id)?;
                }
            }
            let mut different = 0;
            let mut max = 0f32;
            let (mut error, mut signal) = (0f64, 0f64);
            for (&a, &b) in y.as_chunks::<4>().0.iter().zip(got.as_chunks::<4>().0) {
                different += usize::from(a != b);
                let reference = f32::from_le_bytes(a);
                let delta = reference - f32::from_le_bytes(b);
                ensure!(delta.is_finite());
                max = max.max(delta.abs());
                error += f64::from(delta).powi(2);
                signal += f64::from(reference).powi(2);
            }
            ensure!(signal > 0.);
            let relative = (error / signal).sqrt();
            eprintln!("ADA_REPLAY,{mode},{i},{rows},{keys},{different},{max},{relative}");
            if mode == "k8" {
                mismatches += different;
            }
            layers += 1;
        }
        ensure!(layers > 0, "no attention tensors");
    }
    ensure!(mismatches == 0, "K8 differs at {mismatches} elements");
    Ok(())
}
