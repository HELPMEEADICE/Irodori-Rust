//! Compare the Ada sliding-window TF32 kernel with the original seven GEMMs.
//! Run this test serially. IRO_CUDA_PROFILE=1 adds synchronized timings.
use anyhow::{ensure, Result};
use cudarc::{cublaslt::sys, driver::CudaContext};
use iro_gpu::{Backend, Id, Op};
use std::{env, time::Instant};

fn upload(g: &mut dyn Backend, values: impl Iterator<Item = f32>) -> Result<Id> {
    let bytes = values.flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

// Center-only nonzero taps isolate one conversion at a time. Positive and
// negative midpoints distinguish ties-away from ties-even and truncation.
fn rounding(g: &mut dyn Backend, rows: usize, c: usize) -> Result<()> {
    let inputs = [
        0u32,
        0xfff,
        0x1000,
        0x1001,
        0x3000,
        0x8000_1000,
        0x8000_3000,
    ]
    .map(|b| 1f32.to_bits() + b);
    let x = upload(
        g,
        (0..rows * c).map(|i| f32::from_bits(inputs[i % c % inputs.len()])),
    )?;
    let w = upload(
        g,
        (0..c * c * 7).map(|i| {
            let oc = i / (c * 7);
            let ic = if oc < inputs.len() { oc } else { 0 };
            if i % (c * 7) == ic * 7 + 3 {
                f32::from_bits(inputs[oc.saturating_sub(inputs.len()) % inputs.len()])
            } else {
                0.
            }
        }),
    )?;
    let bias = upload(g, std::iter::repeat_n(0., c))?;
    let y = g.alloc(rows * c * 4)?;
    ensure!(g.conv7(y, x, w, bias, rows, c, 1)?);
    let mut bytes = vec![0u8; inputs.len() * 2 * 4];
    g.download(y, &mut bytes)?;
    let actual = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect::<Vec<_>>();
    let expected = inputs.map(|b| (b + 0x1000) & !0x1fff);
    eprintln!("TF32 C={c} x/w={actual:08x?} RNA={expected:08x?}");
    ensure!(
        actual == expected.repeat(2),
        "unexpected TF32 conversion at C={c}"
    );
    for id in [x, w, bias, y] {
        g.free(id)?;
    }
    Ok(())
}

fn upsample(g: &mut dyn Backend, input: usize, channels: usize, stride: usize) -> Result<Vec<u8>> {
    let rows = input * stride;
    let k = 2 * stride;
    let mut seed = 0x89c01u32;
    let x = upload(
        g,
        (0..input * channels * k).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216. - 0.5
        }),
    )?;
    let y = g.alloc(rows * channels * 4)?;
    g.run(
        Op::Col2im {
            rows,
            input,
            channels,
            k,
            stride,
            pad: stride / 2,
        },
        y,
        x,
        0,
        0,
    )?;
    let mut output = vec![0; rows * channels * 4];
    g.download(y, &mut output)?;
    g.free(x)?;
    g.free(y)?;
    Ok(output)
}

#[test]
#[ignore = "requires RTX 4080 SUPER"]
fn ada_tf32_windows() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9)
        || ctx.name()? != "NVIDIA GeForce RTX 4080 SUPER"
        || env::var("NVIDIA_TF32_OVERRIDE").as_deref() == Ok("0")
    {
        eprintln!("skipped: requires RTX 4080 SUPER with TF32 enabled");
        return Ok(());
    }
    // The CUDA dispatch table is qualified only for this library. Do not
    // report a successful comparison between two fallback executions.
    if !unsafe { sys::is_culib_present() && sys::cublasLtGetVersion() == 130501 } {
        eprintln!("skipped: requires cuBLASLt 130501");
        return Ok(());
    }
    ensure!(
        env::var("IRO_CUDA_TF32_FIXED").as_deref() != Ok("1"),
        "unset IRO_CUDA_TF32_FIXED to exercise the Ada TF32 kernels"
    );
    let keys = [
        "IRO_CUDA_SM89_CONV7",
        "IRO_CUDA_SM89_SPLIT_CONV7",
        "IRO_CUDA_SM89_CONV1",
        "IRO_CUDA_SM89_COL2IM",
    ];
    let gates = [
        "IRO_CUDA_SM89",
        "IRO_CUDA_SM89_RF",
        "IRO_CUDA_SM89_R4",
        "IRO_CUDA_RF",
        "IRO_CUDA_DECODE",
    ];
    let saved = gates
        .into_iter()
        .chain(keys)
        .map(|k| (k, env::var_os(k)))
        .collect::<Vec<_>>();
    for k in gates {
        env::set_var(k, "1");
    }
    let [base, fused] = ["0", "1"].map(|value| {
        for k in keys {
            env::set_var(k, value);
        }
        iro_cuda::open(0)
    });
    for (k, old) in saved {
        if let Some(value) = old {
            env::set_var(k, value);
        } else {
            env::remove_var(k);
        }
    }
    let (mut base, mut fused) = (base?, fused?);
    for g in [&mut *base, &mut *fused] {
        g.set_bf16(true);
        g.set_decoder_tf32(true)?;
        ensure!(g.decoder_tf32_scope() == "all");
        ensure!(g.prefer_residual7(), "Ada residual dispatch is disabled");
    }
    let profile = env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    for (input, c, stride) in [(120, 768, 12), (1440, 384, 10)] {
        let expected = upsample(&mut *base, input, c, stride)?;
        let actual = upsample(&mut *fused, input, c, stride)?;
        ensure!(expected == actual, "col2im input={input} channels={c}");
        eprintln!("col2im input={input} channels={c} stride={stride} bitwise equal");
    }
    // Production shapes for step 4096, 1 s, the two smaller budgets, then
    // fallback controls (uneven phase lengths and a second scratch chunk).
    for (rows, c, seed) in [
        (66048, 96, 0x89dec7u32),
        (33024, 192, 0x89dec7),
        (14400, 384, 0x89dec7),
        (14400, 384, 42),
        (14400, 384, 1500),
        (48000, 96, 42),
        (24000, 192, 42),
        (33280, 96, 2048),
        (16640, 192, 2048),
        (22528, 96, 1024),
        (11264, 192, 1024),
        (33025, 192, 0x89dec7),
        (90001, 96, 0x89dec7),
    ] {
        let main = matches!(rows, 66048 | 33024 | 14400) && seed == 0x89dec7;
        if main {
            rounding(&mut *base, rows, c)?;
        }
        let len = rows * c;
        let run = |g: &mut dyn Backend, candidate: bool| -> Result<Vec<Vec<u8>>> {
            let mut seed = seed;
            let mut random = |g: &mut dyn Backend, n| {
                upload(
                    g,
                    (0..n).map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) as f32 / 16777216. - 0.5
                    }),
                )
            };
            let x = random(g, len)?;
            let mut weights = [0; 6];
            for (id, n) in weights.iter_mut().zip([c, c * c * 7, c, c, c * c, c]) {
                *id = random(g, n)?;
            }
            let h = g.alloc(len * 4)?;
            let y = g.alloc(len * 4)?;
            let mut output = vec![];
            for dilation in [1, 3, 9] {
                ensure!(g.residual7(y, h, x, weights, rows, c, dilation)?);
                for id in [h, y] {
                    let mut data = vec![0; len * 4];
                    g.download(id, &mut data)?;
                    output.push(data);
                }
                if profile && main {
                    g.sync()?;
                    let start = Instant::now();
                    for _ in 0..30 {
                        ensure!(g.residual7(y, h, x, weights, rows, c, dilation)?);
                    }
                    g.sync()?;
                    eprintln!(
                        "TF32 fused={candidate} {rows}x{c}x{dilation} ms={:.5}",
                        start.elapsed().as_secs_f64() * 1000. / 30.
                    );
                }
            }
            for id in weights.into_iter().chain([x, h, y]) {
                g.free(id)?;
            }
            Ok(output)
        };
        let expected = run(&mut *base, false)?;
        let actual = run(&mut *fused, true)?;
        for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
            if a != b {
                let mut diff = a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0)
                    .enumerate()
                    .filter(|(_, (x, y))| x != y);
                let (idx, (x, y)) = diff.next().unwrap();
                anyhow::bail!(
                    "T={rows} C={c} seed={seed} D={} output={} different={} first={idx} base={} fused={}",
                    [1, 3, 9][i / 2],
                    i % 2,
                    diff.count() + 1,
                    f32::from_le_bytes(*x),
                    f32::from_le_bytes(*y)
                );
            }
        }
        eprintln!("TF32 T={rows} C={c} seed={seed} both outputs bitwise equal for all dilations");
    }
    Ok(())
}
