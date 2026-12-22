//! Verify ordered FP32 accumulation and the separate DACVAE encoder bias.
use anyhow::{ensure, Result};
use cudarc::{cublaslt::sys, driver::CudaContext};
use iro_gpu::{Backend, Id};
use std::env;

fn upload(g: &mut dyn Backend, x: &[f32]) -> Result<Id> {
    let bytes = x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

fn check(g: &mut dyn Backend, [m, n, k]: [usize; 3]) -> Result<()> {
    let mut seed = 0x89da_c0deu32;
    let mut data = |count| {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 14) as f32 / 262144. - 0.5
            })
            .collect::<Vec<_>>()
    };
    let x = data(m * k);
    let w = data(n * k);
    let bias = data(n);
    let a = upload(g, &x)?;
    let b = upload(g, &w)?;
    let c = upload(g, &bias)?;
    let y = g.alloc(m * n * 4)?;
    ensure!(
        g.encoder_linear(y, a, b, c, [m, n, k])?,
        "encoder unavailable"
    );
    let mut out = vec![0u8; m * n * 4];
    g.download(y, &mut out)?;
    let actual = out.as_chunks::<4>().0;
    let mut checked = 0;
    for (row, input) in x.chunks_exact(k).enumerate() {
        // Cover all threads and all row tails. For large tensors check the
        // first tile, the next tile's boundary and the final partial tile.
        if row > 32 && row + 32 < m {
            continue;
        }
        for (col, weights) in w.chunks_exact(k).enumerate() {
            if col >= 64 && col + 64 < n {
                continue;
            }
            // Multiples of 2^-18, |x| <= 0.5 and k <= 12288 keep each exact
            // product plus the rounded accumulator within 49 binary digits.
            // Round once to f32 without relying on the host CRT fmaf.
            let sum = input.iter().zip(weights).fold(0f32, |acc, (&v, &u)| {
                (f64::from(v) * f64::from(u) + f64::from(acc)) as f32
            });
            let expected = (sum + bias[col]).to_bits();
            let got = u32::from_le_bytes(actual[row * n + col]);
            ensure!(
                got == expected,
                "{m}x{n}x{k} [{row},{col}]: {got:08x} != {expected:08x}"
            );
            checked += 1;
        }
    }
    for id in [a, b, c, y] {
        g.free(id)?;
    }
    eprintln!("encoder {m}x{n}x{k}: {checked} FP32 values bitwise equal");
    Ok(())
}

#[test]
#[ignore = "requires RTX 4080 SUPER"]
fn ada_encoder_bits() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9)
        || ctx.name()? != "NVIDIA GeForce RTX 4080 SUPER"
        || !unsafe { sys::is_culib_present() && sys::cublasLtGetVersion() == 130501 }
    {
        eprintln!("skipped: requires RTX 4080 SUPER with cuBLASLt 130501");
        return Ok(());
    }
    for flag in [
        "IRO_CUDA_SM89",
        "IRO_CUDA_SM89_RF",
        "IRO_CUDA_SM89_R4",
        "IRO_CUDA_RF",
        "IRO_CUDA_SM89_ENCODER",
    ] {
        env::set_var(flag, "1");
    }
    let mut g = iro_cuda::open(0)?;
    ensure!(!g.prefer_encoder_linear(), "unexpected FP32 override");
    ensure!(!g.encoder_linear(0, 0, 0, 0, [1, 64, 1024])?);
    g.set_bf16(true);
    ensure!(g.prefer_encoder_linear(), "encoder dispatch disabled");
    for shape in [
        [1, 64, 1024],
        [31, 256, 256],
        [32, 256, 1792],
        [33, 512, 512],
        [50, 64, 1024],
        [50, 1024, 3072],
        [50, 1024, 12288],
        [600, 512, 3584],
        [600, 512, 5120],
        [6000, 256, 1792],
        [6000, 256, 2048],
        [7680, 256, 2048],
    ] {
        check(&mut *g, shape)?;
    }
    Ok(())
}
