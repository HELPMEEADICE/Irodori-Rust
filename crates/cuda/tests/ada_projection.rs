//! Compare long DiT projections with the stock SM89 cuBLAS path.
use anyhow::{ensure, Result};
use cudarc::driver::CudaContext;
use iro_gpu::{Backend, Id, Op};
use std::{env, fs, io::Read, path::Path, time::Instant};

/// Replay synthetic F.linear inputs from tools/golden/ada_lt.py, with no
/// intermediate conversion of the reference weights or target BF16 bits.
fn replay_linear(dir: &Path) -> Result<()> {
    let mut g = iro_cuda::open(0)?;
    g.set_bf16(true);
    let timed = env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let mut count = 0;
    let mut failed = 0;
    let mut inputs = None;
    let fixtures = fs::read_to_string(dir.join("fixtures.csv"))?;
    for row in fixtures.lines().skip(1) {
        let fields = row
            .split(',')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let &[n, k, bias, m, ref tail @ ..] = fields.as_slice() else {
            anyhow::bail!("malformed fixture: {row}");
        };
        ensure!(m > 0 && n > 0 && k > 0 && bias <= 1);
        let stored = tail.first().copied().unwrap_or(m);
        ensure!(tail.len() <= 1 && stored >= m);
        let name = format!("{n}-{k}");
        let key = (n, k, bias);
        if inputs.is_none_or(|(last, _)| last != key) {
            if let Some((_, ids)) = inputs.take() {
                for id in ids {
                    if id != 0 {
                        g.free(id)?;
                    }
                }
            }
            let mut load = |suffix: &str| -> Result<Id> {
                let bytes = fs::read(dir.join(format!("{name}-{suffix}")))?;
                let id = g.alloc(bytes.len())?;
                g.upload(id, &bytes)?;
                Ok(id)
            };
            let x = load("x.f32")?;
            let w = load("w.bf16")?;
            let b = if bias == 1 { load("b.f32")? } else { 0 };
            inputs = Some((key, [x, w, b]));
        }
        let (_, [x, w, b]) = inputs.unwrap();
        let mut source = fs::File::open(dir.join(format!("{name}-{stored}.bf16")))?;
        ensure!(source.metadata()?.len() == (2 * stored * n) as u64);
        let mut expected = vec![0; 2 * m * n];
        source.read_exact(&mut expected)?;
        let y = g.alloc(4 * m * n)?;
        g.graph_begin();
        g.run(
            Op::Linear {
                m,
                n,
                k,
                bf16: true,
            },
            y,
            x,
            w,
            b,
        )?;
        g.graph_end()?;
        let mut out = vec![0; 4 * m * n];
        g.download(y, &mut out)?;
        let different = out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<2>().0)
            .filter(|(a, b)| a[..2] != [0, 0] || a[2..] != b[..])
            .count();
        let mut replay = vec![0; out.len()];
        g.upload(y, &replay)?;
        ensure!(g.graph_replay()?);
        g.download(y, &mut replay)?;
        ensure!(out == replay, "replay mismatch for {row}");
        let mut samples = [0.; 9];
        if timed {
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..16 {
                    ensure!(g.graph_replay()?);
                }
                g.sync()?;
                *sample = start.elapsed().as_secs_f64() * 1e6 / 16.;
            }
            samples[2..].sort_by(f64::total_cmp);
        }
        if different != 0 || timed {
            eprintln!("ADA_LINEAR,{row},{different},{:.3}", samples[5]);
        }
        count += 1;
        failed += usize::from(different != 0);
        g.graph_abort();
        g.free(y)?;
    }
    ensure!(
        count > 0 && failed == 0,
        "{failed}/{count} projections diverged"
    );
    eprintln!("verified {count} BF16 projections with eager and replay");
    Ok(())
}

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
    if let Some(dir) = env::var_os("IRO_CUDA_SM89_FIXTURES") {
        return replay_linear(Path::new(&dir));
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
