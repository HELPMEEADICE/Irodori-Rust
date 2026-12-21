//! Check the SM89 long-only selector against explicit Flash and SGEMM.
use anyhow::{ensure, Result};
use cudarc::driver::CudaContext;
use iro_gpu::{Backend, Id, Op};
use std::env;

fn input(g: &mut dyn Backend, n: usize, seed: &mut u32) -> Result<Id> {
    // Exactly representable BF16 values with varied exponents.
    let bytes = (0..n)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = *seed as i32 as f32 / 1073741824.;
            (x.to_bits() & 0xffff0000).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

fn run(g: &mut dyn Backend, op: Op, bf16: bool, replay: bool) -> Result<Vec<u8>> {
    let Op::Attn {
        rows, keys, heads, ..
    } = op
    else {
        unreachable!()
    };
    g.set_bf16(bf16);
    let mut seed = 89;
    let n = rows * heads * 64;
    let q = input(g, n, &mut seed)?;
    let k = input(g, keys * heads * 64, &mut seed)?;
    let v = input(g, keys * heads * 64, &mut seed)?;
    let y = g.alloc(n * 4)?;
    if replay {
        g.graph_begin();
    }
    g.run(op, y, q, k, v)?;
    let mut result = vec![0; n * 4];
    if replay {
        g.graph_end()?;
        g.upload(y, &result)?;
        ensure!(g.graph_replay()?, "missing graph for {op:?}");
        g.graph_abort();
    }
    g.download(y, &mut result)?;
    for id in [q, k, v, y] {
        g.free(id)?;
    }
    Ok(result)
}

#[test]
#[ignore = "requires CUDA SM89"]
fn ada_long_flash_selection() -> Result<()> {
    if CudaContext::new(0)?.compute_capability()? != (8, 9) {
        return Ok(());
    }
    // This integration test has a dedicated process. The backend reads
    // the Flash overrides at open time, before any command is recorded.
    env::set_var("IRO_CUDA_SM89", "1");
    env::remove_var("IRO_CUDA_SM89_RF");
    env::remove_var("IRO_CUDA_RF");
    env::set_var("IRO_CUDA_GRAPHS", "1");
    env::set_var("IRO_CUDA_FLASH", "0");
    env::remove_var("IRO_CUDA_SM89_LONG_FLASH");
    let mut original = iro_cuda::open(0)?;
    for mode in ["k8", "efficient"] {
        env::set_var("IRO_CUDA_FLASH", mode);
        env::remove_var("IRO_CUDA_SM89_LONG_FLASH");
        let mut global = iro_cuda::open(0)?;
        env::remove_var("IRO_CUDA_FLASH");
        env::set_var("IRO_CUDA_SM89_LONG_FLASH", mode);
        let mut selected = iro_cuda::open(0)?;
        env::remove_var("IRO_CUDA_SM89_LONG_FLASH");
        env::set_var("IRO_CUDA_SM89_RF", "1");
        let mut reference = iro_cuda::open(0)?;
        env::remove_var("IRO_CUDA_SM89_RF");
        for (rows, keys, heads, window, bf16, eligible) in [
            (1500, 1624, 20, 0, true, true),
            (1024, 1024, 20, 0, true, true),
            (125, 235, 20, 0, true, false),
            (1024, 1024, 20, 64, true, false),
            (1024, 1024, 12, 0, true, false),
            (1024, 1024, 20, 0, false, false),
        ] {
            let op = Op::Attn {
                rows,
                keys,
                heads,
                window,
            };
            let baseline = run(&mut *original, op, bf16, false)?;
            if mode == "k8" && bf16 && heads == 20 && window == 0 {
                let expected = run(&mut *global, op, true, false)?;
                for replay in [false, true] {
                    ensure!(
                        run(&mut *reference, op, true, replay)? == expected,
                        "SM89 reference K8 {op:?} replay={replay}"
                    );
                }
            }
            let expected = if eligible {
                let flash = run(&mut *global, op, bf16, false)?;
                ensure!(flash != baseline, "inconclusive Flash input {op:?}");
                flash
            } else {
                baseline
            };
            for replay in [false, true] {
                let actual = run(&mut *selected, op, bf16, replay)?;
                ensure!(
                    actual == expected,
                    "SM89 {mode} {op:?} bf16={bf16} replay={replay}"
                );
            }
        }
    }
    Ok(())
}
