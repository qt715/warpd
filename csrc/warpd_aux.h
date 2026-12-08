#pragma once
// Auxiliary CUDA kernels for warpd that replace the PyTorch tensor ops used by
// warp_engine/swarm_batcher.py around the shared `warp_kernels.cu` launchers
// (embedding gather, residual adds, LoopAttnRes mixing, NCM concept pyramid,
// paged-prefill causal attention, QSA prefill indexer write, QSA top-k select).
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// out[m, :] = table[ids[m], :]   (bf16, D % 8 == 0)
void warpd_embed_gather(const int32_t* ids, const void* table, void* out, int M, int D, cudaStream_t stream);

// a[i] = bf16(a[i] + b[i])
void warpd_add_inplace_bf16(void* a, const void* b, int64_t n, cudaStream_t stream);

// h[m, d] = bf16(h[m, d] + row[d])
void warpd_add_row_bcast_bf16(void* h, const void* row, int M, int D, cudaStream_t stream);

// LoopAttnRes depth mixing (exact port of WarpQwen35Engine._loop_attn_res_mix).
// hist: [depth, hist_stride] bf16 where row m of depth t is hist + t*hist_stride + m*D.
// bias: [depth] fp32 (device); extra_last_bias is added to bias[depth-1] (coda init bias = 3.0).
void warpd_loop_attn_res_mix(const void* hist, int64_t hist_stride, int depth, int M, int D,
                             const float* ln_w, const float* ln_b, const float* query,
                             const float* bias, float extra_last_bias, void* out, cudaStream_t stream);

// out_f32[m, :] = LayerNorm(float(x[m, :])) with fp32 weight/bias, eps.
void warpd_layernorm_bf16_to_f32(const void* x, const float* w, const float* b, float* out,
                                 int M, int D, float eps, cudaStream_t stream);

// NCM residual-VQ step on code_dim=256: target = z (+ prev_res), cosine argmax over cb_norm [K,256],
// q_out = codebook[id], next_res = target - q. prev_res may alias next_res. ids_out may be null.
void warpd_ncm_quantize(const float* z, const float* prev_res, const float* cb_norm, const float* codebook,
                        int num_codes, float* q_out, float* next_res, int32_t* ids_out, int M,
                        cudaStream_t stream);

// h[m, d] = bf16(float(h[m, d]) + delta[m, d] * gate_scale)
void warpd_ncm_apply(void* h, const float* delta, float gate_scale, int M, int D, cudaStream_t stream);

// Tensor-core causal GQA attention over rotated-basis K/V (single sequence, chunked prefill).
// q: [L(+16 pad rows), 16, 256] bf16, k_all/v_all: [pos0 + L, 4, 256] bf16, o_rot: [L, 16, 256] bf16.
void warpd_prefill_attn(const void* q, const void* k_all, const void* v_all, void* o_rot,
                        int L, int pos0, cudaStream_t stream);

// out[r, :] = bf16(bf16(bf16(FWHT256(o_rot[r, :])) * signs) * sigmoid(gate[r, :]))  for r < rows (rows = L*16)
void warpd_unrotate_gate(const void* o_rot, const void* gate, const float* signs, void* out, int rows,
                         cudaStream_t stream);

// Exact port of SwarmBatchRunner._update_qsa_k_idx_prefill (MFlashKV 4x softmax-pooled INT8 indexer).
// k_raw: [L, 64] bf16 (= norm @ w_k_idx^T); k_idx_cur: [4, 64] bf16 for (slot, f_slot);
// block_row: device pointer to block_tables[slot, :].
void warpd_qsa_kidx_prefill(const void* k_raw, const void* k_norm_w, const float* q_pool, const float* inv_freq,
                            void* k_idx_cur, const int32_t* block_row, int f_slot,
                            int8_t* k_idx_pool, float* k_idx_scale_pool, int pos0, int L, float eps,
                            cudaStream_t stream);

// Row-wise top-k selection (unsorted set) of fp32 scores [B, cap] -> out [B, k] int32 indices.
void warpd_topk_rows(const float* scores, int B, int cap, int k, int32_t* out, cudaStream_t stream);

// RoPE inverse frequencies computed on the GPU exactly like
// `1.0 / (theta ** (torch.arange(0, dim, 2, dtype=float32, device="cuda") / dim))`.
void warpd_rope_inv_freq(float* out, int n, float theta, int dim, cudaStream_t stream);

// Vectorized 128-bit W4A16 group-128 -> BF16 dequantizer (32 weights/thread, K % 128 == 0).
void warpd_w4a16_dequant_bf16_vec(const uint8_t* w_packed, const void* scales, void* out_bf16,
                                  int N, int K, cudaStream_t stream);

}  // extern "C"
