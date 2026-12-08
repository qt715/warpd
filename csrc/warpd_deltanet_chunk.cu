#include "warpd_deltanet_chunk.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

namespace {

using bf16 = __nv_bfloat16;
namespace wmma = nvcuda::wmma;
using Row = wmma::row_major;
using Col = wmma::col_major;

constexpr int C = 16;       // token chunk
constexpr int D = 128;      // head dimension
constexpr int H = 32;       // value heads, each pair shares a key/query head
constexpr int QK = 2048;     // query or key projection width
constexpr int V = H * D;
constexpr int DV = 16;      // value columns per CTA
constexpr int WARPS = 4;
constexpr int QSTR = D + 8; // padded shared strides, multiples of 8 for WMMA alignment
constexpr int SSTR = DV + 8;

using Acc = wmma::fragment<wmma::accumulator, 16, 16, 8, float>;

// TF32x3: split each FP32 operand into TF32 high and residual, preserving
// near-FP32 precision rather than repeatedly rounding the recurrent state to
// BF16. Accumulate the two cross terms separately from the main product.
// Only the second-order residual product is dropped.
template <typename Frag>
__device__ __forceinline__ void split_tf32(Frag& hi, Frag& lo) {
    #pragma unroll
    for (int i = 0; i < hi.num_elements; ++i) {
        float x = hi.x[i];
        float high = wmma::__float_to_tf32(x);
        hi.x[i] = high;
        lo.x[i] = wmma::__float_to_tf32(x - high);
    }
}

template <int K, typename LA, typename LB>
__device__ __forceinline__ Acc product(const float* a, int lda, const float* b, int ldb) {
    Acc main, cross;
    wmma::fill_fragment(main, 0.0f);
    wmma::fill_fragment(cross, 0.0f);
    #pragma unroll
    for (int i = 0; i < K; i += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, LA> ah, al;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, LB> bh, bl;
        wmma::load_matrix_sync(ah, a + (std::is_same_v<LA, Row> ? i : i * lda), lda);
        wmma::load_matrix_sync(bh, b + (std::is_same_v<LB, Row> ? i * ldb : i), ldb);
        split_tf32(ah, al);
        split_tf32(bh, bl);
        wmma::mma_sync(main, ah, bh, main);
        wmma::mma_sync(cross, ah, bl, cross);
        wmma::mma_sync(cross, al, bh, cross);
    }
    #pragma unroll
    for (int i = 0; i < main.num_elements; ++i) main.x[i] += cross.x[i];
    return main;
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) x += __shfl_xor_sync(0xffffffff, x, stride);
    return x;
}

__device__ __forceinline__ float softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// Let d_t = exp(g_t), p_t = product_{i=0..t} d_i and
// e_tj = product_{i=j+1..t} d_i. The rank-one delta update is
//   S_t = d_t S_{t-1} + k_t u_t^T,
//   u_t = beta_t(v_t - k_t^T d_t S_{t-1}).
// Eliminating the intermediate states gives the compact WY system
//   (I + tril(beta_t e_tj k_t^T k_j, -1)) U
//       = beta_t (V - diag(p) K S_initial).
// Then O = diag(p) Q S_initial + tril(e_tj q_t^T k_j) U and
// S_final = p_last S_initial + K^T diag(e_last,j) U.
// Each CTA keeps 128x16 columns of the state for all chunks in shared FP32.
// The only sequential dependency within a chunk is a 16-row triangular solve.
__global__ void deltanet_chunk_kernel(
    const bf16* __restrict__ qkv_silu, const bf16* __restrict__ in_all, int in_stride,
    const float* __restrict__ beta_bias, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, bf16* __restrict__ state,
    bf16* __restrict__ core_out, int L, int write_state) {
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int hv = blockIdx.x, hk = hv >> 1;
    const int dv0 = blockIdx.y * DV;
    bf16* state_tile = state + size_t(hv) * D * D + dv0;
    const float neg_exp_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv], b_bias = beta_bias[hv];
    constexpr float q_scale = 0.08838834764831845f; // 1/sqrt(128)

    __shared__ __align__(32) float q[C][QSTR], k[C][QSTR];
    __shared__ __align__(32) float s[D][SSTR];
    __shared__ __align__(32) float kk[C][C], qk[C][C], ks[C][DV], qs[C][DV], u[C][DV];
    __shared__ float decay[C], beta[C], prefix[C], gate[C][C];

    for (int i = tid; i < D * DV; i += WARPS * 32) {
        int row = i / DV, col = i % DV;
        s[row][col] = __bfloat162float(state_tile[row * D + col]);
    }

    for (int base = 0; base < L; base += C) {
        const int count = min(C, L - base);
        // Warp-cooperative normalization, identical epsilon and scaling to decode.
        for (int t = warp; t < C; t += WARPS) {
            float qv[4] = {}, kv[4] = {};
            if (t < count) {
                const bf16* row = qkv_silu + size_t(base + t) * (2 * QK + V);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + i * 32;
                    qv[i] = __bfloat162float(row[hk * D + d]);
                    kv[i] = __bfloat162float(row[QK + hk * D + d]);
                }
            }
            float qi = rsqrtf(warp_sum(qv[0] * qv[0] + qv[1] * qv[1]
                                        + qv[2] * qv[2] + qv[3] * qv[3]) + 1e-6f) * q_scale;
            float ki = rsqrtf(warp_sum(kv[0] * kv[0] + kv[1] * kv[1]
                                        + kv[2] * kv[2] + kv[3] * kv[3]) + 1e-6f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[t][lane + i * 32] = qv[i] * qi;
                k[t][lane + i * 32] = kv[i] * ki;
            }
            if (lane == 0) {
                // Padding is the identity state transition: no decay or update.
                float d = 1.0f, b = 0.0f;
                if (t < count) {
                    const bf16* in = in_all + size_t(base + t) * in_stride;
                    d = expf(neg_exp_A * softplus(__bfloat162float(in[12288 + hv]) + dt_b));
                    b = 1.0f / (1.0f + expf(-(__bfloat162float(in[12320 + hv]) + b_bias)));
                }
                decay[t] = d;
                beta[t] = b;
            }
        }
        __syncthreads();

        // All four products use tensor cores; warps work on distinct tiles.
        if (warp == 0) {
            if (lane < C) {
                // Evaluate exp(G_t-G_j) as products of nonnegative decays.
                // This avoids both division by underflowed prefixes and subtracting
                // nearly equal large-magnitude cumulative log decays.
                float p = 1.0f;
                for (int j = lane; j >= 0; --j) {
                    gate[lane][j] = p;
                    p *= decay[j];
                }
                prefix[lane] = p;
            }
            Acc a = product<D, Row, Col>(&k[0][0], QSTR, &k[0][0], QSTR);
            wmma::store_matrix_sync(&kk[0][0], a, C, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < C * C; i += 32) {
                int t = i / C, j = i % C;
                kk[t][j] = j < t ? kk[t][j] * beta[t] * gate[t][j] : 0.0f;
            }
        } else if (warp == 1) {
            if (core_out) {
                Acc a = product<D, Row, Col>(&q[0][0], QSTR, &k[0][0], QSTR);
                wmma::store_matrix_sync(&qk[0][0], a, C, wmma::mem_row_major);
            }
        } else if (warp == 2) {
            Acc a = product<D, Row, Row>(&k[0][0], QSTR, &s[0][0], SSTR);
            wmma::store_matrix_sync(&ks[0][0], a, DV, wmma::mem_row_major);
        } else if (core_out) {
            Acc a = product<D, Row, Row>(&q[0][0], QSTR, &s[0][0], SSTR);
            wmma::store_matrix_sync(&qs[0][0], a, DV, wmma::mem_row_major);
        }
        __syncthreads();

        if (warp == 0 && lane < DV) {
            // One independent RHS (value column) per lane, solved in FP32.
            // Fixed unrolling keeps the 16 deltas in registers.
            float delta[C];
            #pragma unroll
            for (int t = 0; t < C; ++t) {
                float v = 0.0f;
                if (t < count) {
                    v = __bfloat162float(qkv_silu[size_t(base + t) * (2 * QK + V)
                                                  + 2 * QK + hv * D + dv0 + lane]);
                }
                float rhs = beta[t] * fmaf(-prefix[t], ks[t][lane], v);
                #pragma unroll
                for (int j = 0; j < t; ++j) rhs = fmaf(-kk[t][j], delta[j], rhs);
                delta[t] = rhs;
                u[t][lane] = rhs;
            }
        } else if (warp == 1) {
            if (core_out) {
                for (int i = lane; i < C * C; i += 32) {
                    int t = i / C, j = i % C;
                    qk[t][j] = j <= t ? qk[t][j] * gate[t][j] : 0.0f;
                }
            }
        } else if (warp >= 2) {
            // Weight the keys in place for the final-state GEMM.
            for (int i = tid - 64; i < C * D; i += 64) {
                int t = i / D, d = i % D;
                k[t][d] *= gate[C - 1][t];
            }
        }
        __syncthreads();

        if (warp == 0 && core_out) {
            Acc a = product<C, Row, Row>(&qk[0][0], C, &u[0][0], DV);
            // The output tile is shared only within this warp here. Reuse qk.
            wmma::store_matrix_sync(&qk[0][0], a, C, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < count * DV; i += 32) {
                int t = i / DV, col = i % DV;
                core_out[size_t(base + t) * V + hv * D + dv0 + col] =
                    __float2bfloat16(fmaf(prefix[t], qs[t][col], qk[t][col]));
            }
        }

        // No other warp needs the old state after the projection barrier.
        // Each warp updates two disjoint state tiles directly in FP32.
        for (int row = warp * 16; row < D; row += WARPS * 16) {
            Acc a = product<C, Col, Row>(&k[0][row], QSTR, &u[0][0], DV);
            Acc old;
            wmma::load_matrix_sync(old, &s[row][0], SSTR, wmma::mem_row_major);
            #pragma unroll
            for (int i = 0; i < a.num_elements; ++i) a.x[i] = fmaf(prefix[C - 1], old.x[i], a.x[i]);
            wmma::store_matrix_sync(&s[row][0], a, SSTR, wmma::mem_row_major);
        }
        __syncthreads();
    }

    if (write_state) {
        for (int i = tid; i < D * DV; i += WARPS * 32) {
            int row = i / DV, col = i % DV;
            state_tile[row * D + col] = __float2bfloat16(s[row][col]);
        }
    }
}

} // namespace

extern "C" void warpd_deltanet_chunk_prefill_bf16(
    const void* qkv_silu, const void* in_all, int in_stride,
    const float* beta_bias, const float* A_log, const float* dt_bias,
    void* state, void* core_out, int L, int write_state, cudaStream_t stream) {
    if (L <= 0) return;
    deltanet_chunk_kernel<<<dim3(H, D / DV), WARPS * 32, 0, stream>>>(
        static_cast<const bf16*>(qkv_silu), static_cast<const bf16*>(in_all), in_stride,
        beta_bias, A_log, dt_bias, static_cast<bf16*>(state), static_cast<bf16*>(core_out),
        L, write_state);
}
