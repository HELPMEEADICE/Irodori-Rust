//! Optional offline PTX embedding for portable releases. The compiler runs
//! on the build host only. No CUDA driver or hardware is needed at build time.
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(embedded_ptx)");
    println!("cargo:rustc-check-cfg=cfg(embedded_sm120)");
    println!("cargo:rerun-if-env-changed=IRO_CUDA_EMBED_PTX");
    println!("cargo:rerun-if-env-changed=IRO_CUDA_EMBED_SM120");
    println!("cargo:rerun-if-changed=kernels/ops.cu");
    println!("cargo:rerun-if-changed=kernels/flash.cu");
    println!("cargo:rerun-if-changed=kernels/up.cu");
    println!("cargo:rerun-if-changed=kernels/conv7.cu");
    println!("cargo:rerun-if-changed=kernels/ada_encoder.cu");
    println!("cargo:rerun-if-changed=kernels/short.cu");
    if env::var("IRO_CUDA_EMBED_PTX").as_deref() != Ok("1") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for arch in ["compute_75", "compute_80"] {
        let image = compile_ptx_with_opts(
            concat!(
                include_str!("kernels/ops.cu"),
                "\n",
                include_str!("kernels/flash.cu"),
                "\n",
                include_str!("kernels/up.cu"),
                "\n",
                include_str!("kernels/conv7.cu"),
                "\n",
                include_str!("kernels/ada_encoder.cu"),
                "\n",
                include_str!("kernels/short.cu")
            ),
            CompileOptions {
                arch: Some(arch),
                name: Some("ops.cu".into()),
                fmad: Some(false),
                ..Default::default()
            },
        )
        .expect("compile embedded PTX");
        fs::write(out.join(format!("{arch}.ptx")), image.to_src()).expect("write embedded PTX");
    }
    println!("cargo:rustc-cfg=embedded_ptx");
    if env::var("IRO_CUDA_EMBED_SM120").as_deref() == Ok("1") {
        // The embedded PTX is also the source of the native image. No
        // extra compiler, GPU or library is required on the target host.
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        let assembler = env::var_os("CUDA_PATH")
            .map(|p| {
                PathBuf::from(p)
                    .join("bin")
                    .join(format!("ptxas{}", env::consts::EXE_SUFFIX))
            })
            .filter(|path| path.is_file())
            .unwrap_or_else(|| "ptxas".into());
        let result = std::process::Command::new(assembler)
            .args(["--gpu-name=sm_120", "--fmad=false", "-o"])
            .arg(out.join("sm_120.cubin"))
            .arg(out.join("compute_80.ptx"))
            .status();
        match result {
            Ok(status) if status.success() => println!("cargo:rustc-cfg=embedded_sm120"),
            other => {
                println!("cargo:warning=sm_120 assembly failed ({other:?}), embedding PTX only")
            }
        }
    }
}
