#pragma once
// High-throughput GPU sampling and constrained-decoding kernels for warpd (sm_120).
// Raw extern "C" launchers (zero PyTorch), CUDA Graph capture-safe (fixed device scratch,
// no per-call allocations or stream syncs).
#include <cuda_runtime.h>
#include <cstdint>

#define WARPD_SAMPLER_MAX_TOPK 128

extern "C" {

// Fused 2-stage (block-reduce -> grid-reduce) BF16 row-wise argmax across [B, V].
// Ties break toward the smallest token index (exact PyTorch / sampler.rs argmax parity).
// Writes [B] int32 token IDs to device pointer `out_ids` (4*B bytes D2H vs 497KB*B).
void warpd_gpu_argmax_bf16(
    const void* logits_bf16,
    int32_t* out_ids,
    int B,
    int V,
    cudaStream_t stream);

// Exact 2-stage (block radix-select -> grid radix-select) BF16 row-wise top-K extraction
// across [B, V] with 1 <= K <= WARPD_SAMPLER_MAX_TOPK (128).
// Outputs [B, K] FP32 values (`out_vals`) and [B, K] int32 token IDs (`out_ids`) sorted
// descending by value (ties: smaller token ID first). When K > V, slots [V..K) are padded
// with (-INFINITY, -1).
// When `top_n_sigma > 0.0f`, computes exact full-row FP64 finite mean/std (Chan's merge)
// in the same pass and sets any returned candidate with val < finite_max - top_n_sigma * std
// to -INFINITY (matching sampler.rs pre-softmax top-n-sigma semantics).
void warpd_gpu_topk_bf16(
    const void* logits_bf16,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    float top_n_sigma,
    cudaStream_t stream);

// Applies packed llguidance u32 allowed-token bitmasks in-place to [B, V] BF16 logits:
// token `t` in row `b` is kept if `(bitmask[b * bitmask_stride_u32 + (t >> 5)] >> (t & 31)) & 1`,
// and otherwise overwritten with BF16 -INFINITY (0xFF80).
// Vectorized 128-bit (uint4 / 8-token) fast path skips writes when all 8 bits are 1 and skips
// reads when all 8 bits are 0.
void warpd_gpu_apply_bitmask_bf16(
    void* logits_bf16,
    const uint32_t* bitmask,
    int B,
    int V,
    int bitmask_stride_u32,
    cudaStream_t stream);

}  // extern "C"
