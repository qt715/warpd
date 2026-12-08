//! CUDA bridge: raw FFI (`ffi`) to cudart / cuBLAS / every `warp_launchers.h` launcher and the
//! warpd auxiliary kernels, plus RAII runtime wrappers (`runtime`).

pub mod ffi;
pub mod runtime;
