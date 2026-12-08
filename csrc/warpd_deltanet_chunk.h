#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// Chunked gated DeltaNet for Qwen3.5's 32 value heads, 16 key heads, d=128.
// Same layout and state semantics as launch_deltanet_recurrent_step_bf16:
// qkv_silu [L, 8192], in_all [L, in_stride], state [32, 128, 128],
// core_out [L, 4096] (nullable). State and activations are BF16, biases FP32.
// State is maintained in FP32 across the whole call, and written only if
// write_state != 0. No external workspace or host synchronization is required.
void warpd_deltanet_chunk_prefill_bf16(
    const void* qkv_silu, const void* in_all, int in_stride,
    const float* beta_bias, const float* A_log, const float* dt_bias,
    void* state, void* core_out, int L, int write_state, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
