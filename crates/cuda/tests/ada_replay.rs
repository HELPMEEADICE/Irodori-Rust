//! Replay post-RoPE, concatenated 20-head Q/K/V independently of the sampler.
//! IRO_CUDA_TEST_ADA_REPLAY is an absolute path to an unmasked K8 trace.
//! Compare after the same BF16 round as joint_sdpa, including signed zero.
use anyhow::{ensure, Result};
use cudarc::driver::CudaContext;
use iro_gpu::{Backend, Id, Op};
use std::{env, fs, path::PathBuf};

const D: usize = 20 * 64;

fn put(g: &mut dyn Backend, data: &[u8]) -> Result<Id> {
    let id = g.alloc(data.len())?;
    g.upload(id, data)?;
    Ok(id)
}

#[test]
#[ignore = "requires SM89 and an external SM120 K8 trace"]
fn replay_flash() -> Result<()> {
    let Some(dir) = env::var_os("IRO_CUDA_TEST_ADA_REPLAY").map(PathBuf::from) else {
        return Ok(());
    };
    ensure!(CudaContext::new(0)?.compute_capability()? == (8, 9));
    let mut mismatches = 0;
    for mode in ["0", "efficient", "k8"] {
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
            let mut got = vec![0; y.len()];
            g.download(out, &mut got)?;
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
            for id in [q, k, v, tmp, out] {
                g.free(id)?;
            }
        }
        ensure!(layers > 0, "no attention tensors");
    }
    ensure!(mismatches == 0, "K8 differs at {mismatches} elements");
    Ok(())
}
