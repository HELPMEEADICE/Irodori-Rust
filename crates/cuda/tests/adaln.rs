//! Compare packed modulation with the separate RMSNorm and affine kernels.
use anyhow::Result;
use iro_gpu::{Backend, Op};

const D: usize = 1280;

#[test]
#[ignore = "requires CUDA SM89 or SM120"]
fn packed_adaln() -> Result<()> {
    std::env::set_var("IRO_CUDA_ADALN", "1");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    let ones = g.alloc(D * 4)?;
    g.upload(ones, &1f32.to_le_bytes().repeat(D))?;
    let table = g.alloc(72 * D * 4)?;
    let values = (0..3000 * D)
        .flat_map(|i| {
            let v = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(11);
            (v as f32 / 2147483648. - 1.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    g.upload(table, &values[..72 * D * 4])?;
    for (rows, index) in [
        (1, 0),
        (53, 3),
        (177, 51),
        (384, 54),
        (385, 57),
        (1500, 60),
        (3000, 69),
    ] {
        let bytes = rows * D * 4;
        let x = g.alloc(bytes)?;
        let tmp = g.alloc(bytes)?;
        let y = g.alloc(bytes)?;
        g.upload(x, &values[values.len() - bytes..])?;
        let mut expect = vec![0; bytes];
        let mut actual = expect.clone();
        let reference = |g: &mut dyn Backend| -> Result<()> {
            g.run(
                Op::Norm {
                    rows,
                    d: D,
                    groups: 1,
                    layer: false,
                },
                tmp,
                x,
                ones,
                0,
            )?;
            g.run(
                Op::Modulate {
                    rows,
                    index,
                    gated: false,
                },
                y,
                tmp,
                table,
                0,
            )
        };
        reference(g)?;
        g.download(y, &mut expect)?;
        g.upload(y, &actual)?;
        g.graph_begin();
        if !g.packed_adaln(y, x, table, rows, index)? {
            g.graph_abort();
            eprintln!("packed AdaLN unavailable on this architecture");
            return Ok(());
        }
        g.graph_end()?;
        g.download(y, &mut actual)?;
        assert!(actual == expect, "eager rows={rows}");
        // Change the table after capture to test graph input liveness.
        let start = rows * 4;
        g.upload(table, &values[start..start + 72 * D * 4])?;
        reference(g)?;
        g.download(y, &mut expect)?;
        actual.fill(0);
        g.upload(y, &actual)?;
        assert!(g.graph_replay()?);
        g.download(y, &mut actual)?;
        assert!(actual == expect, "graph rows={rows}");
        g.graph_abort();
        if std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1") {
            for packed in [false, true, true, false] {
                let run = |g: &mut dyn Backend| -> Result<()> {
                    if packed {
                        assert!(g.packed_adaln(y, x, table, rows, index)?);
                    } else {
                        reference(g)?;
                    }
                    Ok(())
                };
                for _ in 0..10 {
                    run(g)?;
                }
                g.sync()?;
                let mut times = [0.; 5];
                for t in &mut times {
                    let start = std::time::Instant::now();
                    for _ in 0..100 {
                        run(g)?;
                    }
                    g.sync()?;
                    *t = start.elapsed().as_secs_f64() * 10_000.;
                }
                times.sort_by(f64::total_cmp);
                eprintln!("rows={rows} packed={packed} us={:.3}", times[2]);
            }
        }
        assert!(g.packed_adaln(y, x, table, rows, 72).is_err());
        assert!(g.packed_adaln(x, x, table, rows, index).is_err());
        for id in [x, tmp, y] {
            g.free(id)?;
        }
    }
    Ok(())
}
