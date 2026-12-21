//! Compare long DiT projections with the stock SM89 cuBLAS path.
use anyhow::{ensure, Result};
use cudarc::driver::CudaContext;
use iro_gpu::{Backend, Id, Op};
use std::{env, time::Instant};

fn input(g: &mut dyn Backend, count: usize) -> Result<Id> {
    let bytes = (0..count)
        .flat_map(|i| {
            let v = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(13);
            (v as i32 as f32 / 2147483648.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

#[test]
#[ignore = "requires CUDA SM89"]
fn ada_projection_bits() -> Result<()> {
    if CudaContext::new(0)?.compute_capability()? != (8, 9) {
        return Ok(());
    }
    let timed = env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    for key in ["GEMM", "SM89_LT_SQUARE", "SM89_LT_DOWN", "SM89_LT_UP"] {
        env::remove_var(format!("IRO_CUDA_{key}"))
    }
    env::set_var("IRO_CUDA_SM89", "1");
    env::set_var("IRO_CUDA_GRAPHS", "1");
    let mut backends = Vec::new();
    for rank in -1..=if timed { 7 } else { 0 } {
        if rank < 0 {
            env::set_var("IRO_CUDA_SM89_LT", "0");
        } else if timed {
            env::set_var("IRO_CUDA_SM89_LT", "1");
            env::set_var("IRO_CUDA_SM89_LT_RANK", rank.to_string());
        } else {
            // Exercise production dispatch, including the original down projection.
            env::remove_var("IRO_CUDA_SM89_LT");
            env::remove_var("IRO_CUDA_SM89_LT_RANK");
        }
        let mut g = iro_cuda::open(0)?;
        g.set_bf16(true);
        backends.push(g);
    }
    for (m, n, k) in [
        (1500, 1280, 1280),
        (1500, 3680, 1280),
        (3000, 3680, 1280),
        (1500, 1280, 3680),
        (3000, 1280, 3680),
    ] {
        let mut expected = vec![0; m * n * 4];
        let mut ids = vec![];
        let mut valid = vec![];
        for (i, g) in backends.iter_mut().enumerate() {
            let x = input(&mut **g, m * k)?;
            let raw = input(&mut **g, n * k)?;
            let w = g.alloc(n * k * 2)?;
            g.run(Op::Pack { len: n * k }, w, raw, 0, 0)?;
            let y = g.alloc(m * n * 4)?;
            ids.push([x, w, y, raw]);
            let op = Op::Linear {
                m,
                n,
                k,
                bf16: true,
            };
            g.graph_begin();
            g.run(op, y, x, w, 0)?;
            g.graph_end()?;
            let mut buf = vec![0; m * n * 4];
            g.download(y, &mut buf)?;
            if i == 0 {
                expected.copy_from_slice(&buf)
            }
            valid.push(expected == buf);
            buf.fill(0);
            g.upload(y, &buf)?;
            ensure!(g.graph_replay()?);
            g.download(y, &mut buf)?;
            valid[i] &= expected == buf;
            ensure!(
                valid[i] || timed,
                "rank {} diverged {m}x{n}x{k}",
                i as i32 - 1
            );
        }
        let mut samples = vec![vec![]; backends.len()];
        if timed {
            for round in 0..24 {
                for j in 0..backends.len() {
                    let i = (round + j) % backends.len();
                    let g = &mut backends[i];
                    let start = Instant::now();
                    for _ in 0..32 {
                        ensure!(g.graph_replay()?);
                    }
                    g.sync()?;
                    if round >= 5 {
                        samples[i].push(start.elapsed().as_secs_f64() * 1e6 / 32.)
                    }
                }
            }
        }
        for (i, g) in backends.iter_mut().enumerate() {
            if timed {
                samples[i].sort_by(f64::total_cmp);
                eprintln!(
                    "ADA_LT,{m},{n},{k},{},{},{:.3}",
                    i as i32 - 1,
                    valid[i],
                    samples[i][9]
                );
            }
            g.graph_abort();
            for id in ids[i] {
                g.free(id)?;
            }
        }
    }
    Ok(())
}
