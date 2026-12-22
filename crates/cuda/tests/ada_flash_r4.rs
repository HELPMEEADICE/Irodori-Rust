//! SM89-only checks for paired BF16 MMA and graph attention. Set
//! IRO_CUDA_TEST_ADA_REPLAY to an absolute ada_sdpa.py output directory
//! (12 layers, 1500 queries). IRO_CUDA_PROFILE=1 adds synchronized timings.
use anyhow::{ensure, Result};
use cudarc::{
    driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
use std::{env, fs, path::Path, time::Instant};

const PAIRS: &str = concat!(
    include_str!("../kernels/ops.cu"),
    "\n",
    include_str!("../kernels/flash.cu"),
    r#"
__device__ __forceinline__ unsigned next_word(unsigned &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
extern "C" __global__ void paired(unsigned long long *out) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned seed = (tid + 1) * 0x9e3779b9u;
    #pragma unroll 1
    for(int mode=0; mode<4; mode++) {
        unsigned n=0, changed=0;
        #pragma unroll 1
        for(int trial=0; trial<128; trial++) {
            unsigned a[4], b[2];
            float x[4], y[4];
            #pragma unroll
            for(int i=0; i<4; i++) {
                unsigned u=next_word(seed);
                unsigned z=next_word(seed);
                // Close exponents, wide finite range, signed zeros and
                // subnormals, or equal and opposite K8 groups.
                a[i]=mode==1 ? u & 0xff7fff7fu :
                     mode==2 ? u & 0x807f807fu :
                     (u & 0x83ff83ffu) | 0x3c003c00u;
                z=mode==1 ? z & 0xff7fffffu :
                  mode==2 ? z & 0x807fffffu :
                  (z & 0x83ffffffu) | 0x3c000000u;
                x[i]=y[i]=__uint_as_float(z);
            }
            #pragma unroll
            for(int i=0; i<2; i++) {
                unsigned u=next_word(seed);
                b[i]=mode==1 ? u & 0xff7fff7fu :
                     (u & 0x83ff83ffu) | 0x3c003c00u;
            }
            if(mode==3) {
                a[2]=a[0]; a[3]=a[1]; b[1]=b[0]^0x80008000u;
            }
            mma8(x,a,b[0],b[1]);
            mma<false>(y,a,b[0],b[1]);
            #pragma unroll
            for(int i=0; i<4; i++) {
                changed+=(__float_as_uint(x[i])!=__float_as_uint(y[i]));
                n++;
            }
        }
        atomicAdd(out+2*mode,(unsigned long long)n);
        if(changed) atomicAdd(out+2*mode+1,(unsigned long long)changed);
    }
}
"#
);

fn options() -> CompileOptions {
    CompileOptions {
        arch: Some("compute_80"),
        fmad: Some(false),
        ..Default::default()
    }
}

#[test]
#[ignore = "requires SM89 and NVRTC"]
fn paired_accumulation() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9) {
        return Ok(());
    }
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(compile_ptx_with_opts(PAIRS, options())?)?;
    let mut counts = stream.alloc_zeros::<u64>(8)?;
    let cfg = LaunchConfig {
        grid_dim: (1024, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&module.load_function("paired")?)
            .arg(&mut counts)
            .launch(cfg)?;
    }
    let counts = stream.clone_dtoh(&counts)?;
    eprintln!("ADA_PAIRS {counts:?}");
    for &[n, changed] in counts.as_chunks::<2>().0 {
        ensure!(n == 1 << 26 && changed == 0);
    }
    Ok(())
}

const ROWS: usize = 1500;
const WIDTH: usize = 1280;

fn read_bf16(path: &Path, head_major: bool) -> Result<Vec<u16>> {
    let data = fs::read(path)?;
    ensure!(!data.is_empty() && data.len().is_multiple_of(WIDTH * 4));
    let rows = data.len() / (WIDTH * 4);
    let mut bits = vec![0; rows * WIDTH];
    for (i, &word) in data.as_chunks::<4>().0.iter().enumerate() {
        ensure!(word[..2] == [0, 0] && f32::from_le_bytes(word).is_finite());
        let pos = if head_major {
            (i / 64 % 20 * rows + i / WIDTH) * 64 + i % 64
        } else {
            i
        };
        bits[pos] = u16::from_le_bytes([word[2], word[3]]);
    }
    Ok(bits)
}

#[test]
#[ignore = "requires SM89 and NVRTC"]
fn packed_attention() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (8, 9) {
        return Ok(());
    }
    // The stream, all inputs and the output live through the final replay.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(compile_ptx_with_opts(PAIRS, options())?)?;
    let mut seed = 123u32;
    let mut random = |rows: usize| {
        (0..rows * WIDTH)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 / 1073741824.).to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>()
    };
    let dir = env::var_os("IRO_CUDA_TEST_ADA_REPLAY");
    let timed = env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let lengths = [
        1500, 1610, 1624, 1536, 1537, 1544, 1545, 1547, 1552, 1553, 1568, 1569, 1584, 1585,
    ];
    let long = lengths.map(|keys| (ROWS, keys));
    let medium = [257, 375, 750, 1023]
        .into_iter()
        .flat_map(|rows| [0, 13, 110].map(move |extra| (rows, rows + extra)));
    let synthetic = long.into_iter().chain(medium).map(|(r, k)| (r, k, None));
    let traces = dir
        .iter()
        .flat_map(|p| (0..12).map(move |layer| (ROWS, 0, Some((p, layer)))));
    for (case, (rows, n, trace)) in synthetic.chain(traces).enumerate() {
        let (q, k, v, gate, mut expected) = if let Some((dir, layer)) = trace {
            let read = |name: &str| {
                read_bf16(
                    &Path::new(dir).join(format!("attn_{name}_{layer}.f32")),
                    matches!(name, "k" | "v"),
                )
            };
            // A gate of +100 rounds sigmoid to exactly one. Compare the
            // actual packed output with local PyTorch Efficient SDPA.
            (
                read("q")?,
                read("k")?,
                read("v")?,
                vec![0x42c8; ROWS * WIDTH],
                Some(read("y")?),
            )
        } else {
            (random(rows), random(n), random(n), random(rows), None)
        };
        let keys = k.len() / WIDTH;
        ensure!(q.len() == rows * WIDTH && k.len() == v.len() && (rows..=2048).contains(&keys));
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(64) as u32, 20, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // Ordinary head-major kernels write BF16. Medium-length attention
        // exposes FP32, so compare both halves and guard an extra CTA.
        let (kernels, words) = if rows == ROWS {
            (["head_packed_matrix_k8", "ada_head_packed_matrix_k8"], 1)
        } else {
            (["gated_k8", "matrix_k8"], 2)
        };
        let count = rows * WIDTH * words;
        let poison = vec![u16::MAX; count + 64 * WIDTH * words];
        let mut y = stream.clone_htod(&poison)?;
        let q = stream.clone_htod(&q)?;
        let k = stream.clone_htod(&k)?;
        let v = stream.clone_htod(&v)?;
        let gate = stream.clone_htod(&gate)?;
        let mut graphs = vec![];
        for name in kernels {
            let kernel = module.load_function(name)?;
            let launch = |y: &mut cudarc::driver::CudaSlice<u16>| unsafe {
                stream
                    .launch_builder(&kernel)
                    .arg(y)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&(rows as u32))
                    .arg(&(keys as u32))
                    .arg(&gate)
                    .launch(cfg)
            };
            stream.memcpy_htod(&poison, &mut y)?;
            launch(&mut y)?;
            let out = stream.clone_dtoh(&y)?;
            ensure!(out[count..] == poison[count..]);
            let actual = &out[..count];
            let reference = expected.get_or_insert_with(|| actual.to_vec());
            ensure!(reference.len() == actual.len());
            let changed = actual
                .iter()
                .zip(reference)
                .filter(|(a, b)| **a != **b)
                .count();
            ensure!(
                changed == 0,
                "{name} case={case} keys={keys} differences={changed}"
            );
            stream.memcpy_htod(&poison, &mut y)?;
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for _ in 0..8 {
                launch(&mut y)?;
            }
            let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
            graph.launch()?;
            stream.synchronize()?;
            ensure!(stream.clone_dtoh(&y)? == out, "{name} replay case={case}");
            graphs.push((name, graph));
        }
        eprintln!("ADA_ATTN_BITS,{case},{rows},{keys},{}", rows * WIDTH);
        if timed && (case < 3 || (rows != ROWS && keys == rows + 110)) {
            for round in 0..24 {
                for j in 0..2 {
                    let (name, graph) = &graphs[(round + j) % 2];
                    stream.synchronize()?;
                    let start = Instant::now();
                    for _ in 0..8 {
                        graph.launch()?;
                    }
                    stream.synchronize()?;
                    let us = start.elapsed().as_secs_f64() * 1e6 / 64.;
                    eprintln!("ADA_ATTN_US,{name},{rows},{keys},{round},{us:.3}");
                }
            }
        }
    }
    Ok(())
}
