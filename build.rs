//! Compiles `csrc/warp_kernels.cu` plus the auxiliary CUDA kernels (`warpd_aux.cu`, `warpd_sampler.cu`, `warpd_w4_tc.cu`, `warpd_deltanet_chunk.cu`)
//! plus `csrc/warpd_aux.cu` into the static library `libwarp_kernels.a` with nvcc, then links
//! `cudart`, `cublas` and `cublasLt` dynamically.
//!
//! Environment overrides: `CUDA_HOME` (default `/opt/cuda`), `NVCC`, `WARPD_CUDA_ARCH` (default `120`).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("failed to spawn {cmd:?}: {e}"));
    if !status.success() {
        panic!("command failed ({status}): {cmd:?}");
    }
}

fn nvcc_compile(nvcc: &Path, arch: &str, src: &Path, include: &[&Path], obj: &Path, fast_math: bool) {
    let mut cmd = Command::new(nvcc);
    // Same macro/flag set torch.utils.cpp_extension used for warp_engine/build/build.ninja.
    cmd.args([
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
        "--expt-relaxed-constexpr",
        &format!("-gencode=arch=compute_{arch},code=sm_{arch}"),
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "-lineinfo",
        "-std=c++20",
    ]);
    if fast_math {
        cmd.arg("--use_fast_math");
    }
    for inc in include {
        cmd.arg("-I").arg(inc);
    }
    cmd.arg("-c").arg(src).arg("-o").arg(obj);
    run(&mut cmd);
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda_home = env::var("CUDA_HOME").map(PathBuf::from).unwrap_or_else(|_| {
        let opt = PathBuf::from("/opt/cuda");
        if opt.exists() { opt } else { PathBuf::from("/usr/local/cuda") }
    });
    let nvcc = env::var("NVCC").map(PathBuf::from).unwrap_or_else(|_| cuda_home.join("bin/nvcc"));
    let arch = env::var("WARPD_CUDA_ARCH").unwrap_or_else(|_| "120".into());

    let engine_csrc = manifest.join("csrc");
    let kernels_cu = engine_csrc.join("warp_kernels.cu");
    let aux_dir = manifest.join("csrc");
    let aux_cu = aux_dir.join("warpd_aux.cu");
    let sampler_cu = aux_dir.join("warpd_sampler.cu");
    let w4_tc_cu = aux_dir.join("warpd_w4_tc.cu");
    let dn_chunk_cu = aux_dir.join("warpd_deltanet_chunk.cu");

    for p in [
        &kernels_cu,
        &engine_csrc.join("warp_launchers.h"),
        &aux_cu,
        &aux_dir.join("warpd_aux.h"),
        &sampler_cu,
        &aux_dir.join("warpd_sampler.h"),
        &w4_tc_cu,
        &aux_dir.join("warpd_w4_tc.h"),
        &dn_chunk_cu,
        &aux_dir.join("warpd_deltanet_chunk.h"),
    ] {
        println!("cargo:rerun-if-changed={}", p.display());
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=WARPD_CUDA_ARCH");

    let obj_kernels = out.join("warp_kernels.o");
    let obj_aux = out.join("warpd_aux.o");
    let obj_sampler = out.join("warpd_sampler.o");
    let obj_w4_tc = out.join("warpd_w4_tc.o");
    let obj_dn_chunk = out.join("warpd_deltanet_chunk.o");
    // warp_kernels.cu & warpd_w4_tc.cu: --use_fast_math (W4 GEMM/GEMV parity with warp_kernels).
    nvcc_compile(&nvcc, &arch, &kernels_cu, &[&engine_csrc], &obj_kernels, true);
    nvcc_compile(&nvcc, &arch, &w4_tc_cu, &[&aux_dir], &obj_w4_tc, true);
    // Aux, sampler, and chunked WY DeltaNet keep accurate IEEE/libm (no fast-math).
    nvcc_compile(&nvcc, &arch, &aux_cu, &[&aux_dir], &obj_aux, false);
    nvcc_compile(&nvcc, &arch, &sampler_cu, &[&aux_dir], &obj_sampler, false);
    nvcc_compile(&nvcc, &arch, &dn_chunk_cu, &[&aux_dir], &obj_dn_chunk, false);

    let lib = out.join("libwarp_kernels.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj_kernels)
        .arg(&obj_aux)
        .arg(&obj_sampler)
        .arg(&obj_w4_tc)
        .arg(&obj_dn_chunk));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=warp_kernels");
    for libdir in ["lib64", "lib", "targets/x86_64-linux/lib"] {
        let p = cuda_home.join(libdir);
        if p.exists() {
            println!("cargo:rustc-link-search=native={}", p.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", p.display());
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
