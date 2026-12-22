//! Synthetic 768-wide LayerNorm inputs that expose the last Welford merge.
use anyhow::{ensure, Result};
use cudarc::{cublaslt::sys, driver::CudaContext};
use iro_gpu::{Backend, Id, Op};
use std::env;

const WIDTH: usize = 768;
const PAIRS: [(f32, f32); 10] = [
    (71. / 64., -11. / 16.),
    (143. / 128., -81. / 256.),
    (25. / 16., 173. / 256.),
    (93. / 64., 229. / 256.),
    (207. / 128., 185. / 1024.),
    (57. / 32., 197. / 65536.),
    (233. / 128., 237. / 32768.),
    (237. / 128., -13. / 32768.),
    (15. / 8., -111. / 16384.),
    (183. / 128., 167. / 8192.),
];

// Each value fills 128 consecutive channels. Every warp sees a constant
// input, the two 384-channel groups are mirror images and the mean is zero.
fn groups(a: f32, c: f32) -> [f32; 6] {
    [a, -a, c, -c, a, -a]
}

#[test]
fn final_merge_rounding() {
    // These binary fractions have short enough significands for an exact
    // product and sum in f64. Avoid the host CRT's non-fused fmaf.
    let fma = |x: f32, y: f32, z: f32| (f64::from(x) * f64::from(y) + f64::from(z)) as f32;
    for (a, c) in PAIRS {
        let mean = fma(c, 1. / 3., a * (2. / 3.));
        let delta = mean + mean;
        let partial = (a - c) * (a - c) * (256. / 3.);
        let sum = partial + partial;
        let old = fma(delta * delta, 192., sum);
        let ordered = fma(delta * delta * 384., 0.5, sum);
        assert_eq!(old.to_bits().abs_diff(ordered.to_bits()), 1);
        // row_norm accumulates six squares per vector component, reduces
        // the four components, then combines 32 identical lanes.
        let lane: f32 = groups(a, c).into_iter().map(|x| x * x).sum();
        let rms = (lane + lane + lane + lane) * 32.;
        let expected = rms * (1. / 768.) + 1e-5;
        assert_eq!(ordered / 768. + 1e-5, expected);
        assert_ne!(old / 768. + 1e-5, expected);
    }
}

fn upload(g: &mut dyn Backend, data: impl Iterator<Item = f32>) -> Result<Id> {
    let bytes = data.flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

fn run(g: &mut dyn Backend, layer: bool) -> Result<Vec<u32>> {
    let values = PAIRS.into_iter().flat_map(|(a, c)| {
        groups(a, c)
            .into_iter()
            .flat_map(|v| std::iter::repeat_n(v, 128))
    });
    let x = upload(g, values)?;
    let w = upload(g, (0..WIDTH).map(|i| 1. + (i % 128) as f32 / 128.))?;
    let mut bytes = vec![0; 4 * WIDTH * PAIRS.len()];
    let y = g.alloc(bytes.len())?;
    g.run(
        Op::Norm {
            rows: PAIRS.len(),
            d: WIDTH,
            groups: 1,
            layer,
        },
        y,
        x,
        w,
        0,
    )?;
    g.download(y, &mut bytes)?;
    for id in [x, w, y] {
        g.free(id)?;
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

#[test]
#[ignore = "requires RTX 4080 SUPER"]
fn ada_norm_bits() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9)
        || ctx.name()? != "NVIDIA GeForce RTX 4080 SUPER"
        || !unsafe { sys::is_culib_present() && sys::cublasLtGetVersion() == 130501 }
    {
        eprintln!("skipped: requires RTX 4080 SUPER with cuBLASLt 130501");
        return Ok(());
    }
    for key in ["SM89", "SM89_RF", "RF", "WELFORD"] {
        env::set_var(format!("IRO_CUDA_{key}"), "1");
    }
    for ordered in [false, true] {
        env::set_var("IRO_CUDA_SM89_R4", if ordered { "1" } else { "0" });
        let mut g = iro_cuda::open(0)?;
        g.set_bf16(true);
        ensure!(g.reference_schedule(), "BF16 reference schedule disabled");
        // Match the on-device rsqrtf instruction, including its rounding.
        // The CPU test establishes equality of its inputs for these rows.
        let reference = run(&mut *g, false)?;
        let actual = run(&mut *g, true)?;
        let different = reference
            .iter()
            .zip(&actual)
            .filter(|(a, b)| a != b)
            .count();
        let bf16 = |bits: u32| (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        let rounded = reference
            .iter()
            .zip(&actual)
            .filter(|(a, b)| bf16(**a) != bf16(**b))
            .count();
        eprintln!(
            "ordered={ordered} differences over {} values: FP32={different} BF16={rounded}",
            actual.len()
        );
        ensure!((different == 0) == ordered, "unexpected LayerNorm merge");
    }
    Ok(())
}
