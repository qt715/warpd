// Auxiliary CUDA kernels for warpd (see warpd_aux.h). Compiled WITHOUT --use_fast_math so the
// transcendental ops match the PyTorch reference ops they replace (softmax/exp, cos/sin, rsqrt).
#include "warpd_aux.h"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

typedef __nv_bfloat16 bf16;

namespace {

// ---------------------------------------------------------------------------------------------
// Warp / block reductions & BF16x2/BF16x8 vector helpers
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }

// Pack two FP32 values into two BF16 values (lo in bits [15:0], hi in bits [31:16]), RN rounding.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
    return res;
}

// Unpack two BF16 values (lo in bits [15:0], hi in bits [31:16]) to FP32.
__device__ __forceinline__ float2 unpack_bf16x2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    const float2 f0 = unpack_bf16x2(v.x);
    const float2 f1 = unpack_bf16x2(v.y);
    const float2 f2 = unpack_bf16x2(v.z);
    const float2 f3 = unpack_bf16x2(v.w);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    return make_uint4(pack_bf16x2(in[0], in[1]), pack_bf16x2(in[2], in[3]),
                      pack_bf16x2(in[4], in[5]), pack_bf16x2(in[6], in[7]));
}

// Race-free 2-barrier block-wide sum (every thread receives the result). `sm` must hold >= 33 floats.
// Safe for back-to-back calls: sm[0..nw-1] never aliases sm[32], and barrier B completes all reads
// of sm[0..nw-1] before the next call writes sm[wid].
__device__ __forceinline__ float block_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = wsum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float r = (lane < nw) ? sm[lane] : 0.0f;
        r = wsum(r);
        if (lane == 0) sm[32] = r;
    }
    __syncthreads();
    return sm[32];
}

// ---------------------------------------------------------------------------------------------
// PTX async-copy / ldmatrix / MMA helpers for sm_80..sm_120
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1,
                                                  float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ---------------------------------------------------------------------------------------------
// Elementwise (128-bit vectorized uint4/float4)
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) embed_gather_kernel(const int32_t* __restrict__ ids,
                                                           const uint4* __restrict__ table,
                                                           uint4* __restrict__ out, int D8) {
    const int m = blockIdx.x;
    const int64_t row = ids[m];
    const uint4* src = table + row * D8;
    uint4* dst = out + (int64_t)m * D8;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) add_inplace_vec8_kernel(uint4* __restrict__ a4,
                                                               const uint4* __restrict__ b4,
                                                               bf16* __restrict__ a_tail,
                                                               const bf16* __restrict__ b_tail,
                                                               int64_t n8, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        const uint4 va = a4[idx];
        const uint4 vb = b4[idx];
        const float2 a0 = unpack_bf16x2(va.x), b0 = unpack_bf16x2(vb.x);
        const float2 a1 = unpack_bf16x2(va.y), b1 = unpack_bf16x2(vb.y);
        const float2 a2 = unpack_bf16x2(va.z), b2 = unpack_bf16x2(vb.z);
        const float2 a3 = unpack_bf16x2(va.w), b3 = unpack_bf16x2(vb.w);
        a4[idx] = make_uint4(pack_bf16x2(a0.x + b0.x, a0.y + b0.y),
                             pack_bf16x2(a1.x + b1.x, a1.y + b1.y),
                             pack_bf16x2(a2.x + b2.x, a2.y + b2.y),
                             pack_bf16x2(a3.x + b3.x, a3.y + b3.y));
    } else if (idx == n8) {
        for (int64_t i = n8 * 8; i < n; ++i) {
            a_tail[i] = __float2bfloat16(__bfloat162float(a_tail[i]) + __bfloat162float(b_tail[i]));
        }
    }
}

__global__ void __launch_bounds__(256) add_inplace_scalar_kernel(bf16* __restrict__ a,
                                                                 const bf16* __restrict__ b, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void __launch_bounds__(256) add_row_bcast_vec8_kernel(uint4* __restrict__ h4,
                                                                 const uint4* __restrict__ row4, int D8) {
    const int m = blockIdx.x;
    uint4* dst = h4 + (int64_t)m * D8;
    for (int c = threadIdx.x; c < D8; c += blockDim.x) {
        const uint4 va = dst[c];
        const uint4 vb = row4[c];
        const float2 a0 = unpack_bf16x2(va.x), b0 = unpack_bf16x2(vb.x);
        const float2 a1 = unpack_bf16x2(va.y), b1 = unpack_bf16x2(vb.y);
        const float2 a2 = unpack_bf16x2(va.z), b2 = unpack_bf16x2(vb.z);
        const float2 a3 = unpack_bf16x2(va.w), b3 = unpack_bf16x2(vb.w);
        dst[c] = make_uint4(pack_bf16x2(a0.x + b0.x, a0.y + b0.y),
                            pack_bf16x2(a1.x + b1.x, a1.y + b1.y),
                            pack_bf16x2(a2.x + b2.x, a2.y + b2.y),
                            pack_bf16x2(a3.x + b3.x, a3.y + b3.y));
    }
}

__global__ void __launch_bounds__(256) add_row_bcast_scalar_kernel(bf16* __restrict__ h,
                                                                   const bf16* __restrict__ row, int D) {
    const int m = blockIdx.x;
    bf16* dst = h + (int64_t)m * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c] = __float2bfloat16(__bfloat162float(dst[c]) + __bfloat162float(row[c]));
    }
}

// ---------------------------------------------------------------------------------------------
// LoopAttnRes depth mix: single-pass register-cached uint4 fast path + general fallback.
// ---------------------------------------------------------------------------------------------

template <int DEPTH>
__global__ void __launch_bounds__(512) loop_attn_res_mix_vec8_kernel(
    const bf16* __restrict__ hist, int64_t hist_stride, int D, const float* __restrict__ ln_w,
    const float* __restrict__ ln_b, const float* __restrict__ query, const float* __restrict__ bias,
    float extra_last_bias, bf16* __restrict__ out) {
    __shared__ float sm[33];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int D8 = D >> 3;
    const bool active = (tid < D8);
    const float inv_d = 1.0f / (float)D;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);

    float w[8], b[8], q[8];
    if (active) {
        const float4 w0 = reinterpret_cast<const float4*>(ln_w)[tid * 2];
        const float4 w1 = reinterpret_cast<const float4*>(ln_w)[tid * 2 + 1];
        const float4 b0 = reinterpret_cast<const float4*>(ln_b)[tid * 2];
        const float4 b1 = reinterpret_cast<const float4*>(ln_b)[tid * 2 + 1];
        const float4 q0 = reinterpret_cast<const float4*>(query)[tid * 2];
        const float4 q1 = reinterpret_cast<const float4*>(query)[tid * 2 + 1];
        w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
        w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
        b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
        b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w;
        q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
    }

    uint4 x_raw[DEPTH];
    float scores[DEPTH];
#pragma unroll
    for (int t = 0; t < DEPTH; ++t) {
        float xv[8];
        float s = 0.0f;
        if (active) {
            const uint4 raw = *reinterpret_cast<const uint4*>(hist + (int64_t)t * hist_stride +
                                                              (int64_t)m * D + tid * 8);
            x_raw[t] = raw;
            unpack_bf16x8(raw, xv);
#pragma unroll
            for (int k = 0; k < 8; ++k) s += xv[k];
        }
        const float mean = block_sum(s, sm) * inv_d;

        float v = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float c = xv[k] - mean;
                v += c * c;
            }
        }
        const float rstd = rsqrtf(block_sum(v, sm) * inv_d + 1e-5f);

        float dot = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float kv = (xv[k] - mean) * rstd * w[k] + b[k];
                dot += q[k] * kv;
            }
        }
        float bi = bias[t];
        if (t == DEPTH - 1) bi += extra_last_bias;
        scores[t] = block_sum(dot, sm) * inv_sqrt_d + bi;
    }

    float mx = -INFINITY;
#pragma unroll
    for (int t = 0; t < DEPTH; ++t) mx = fmaxf(mx, scores[t]);
    float den = 0.0f;
#pragma unroll
    for (int t = 0; t < DEPTH; ++t) {
        scores[t] = expf(scores[t] - mx);
        den += scores[t];
    }
#pragma unroll
    for (int t = 0; t < DEPTH; ++t) scores[t] = bf16r(scores[t] / den);

    if (active) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < DEPTH; ++t) {
            float xv[8];
            unpack_bf16x8(x_raw[t], xv);
            const float sc = scores[t];
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += sc * xv[k];
        }
        *reinterpret_cast<uint4*>(out + (int64_t)m * D + tid * 8) = pack_bf16x8(acc);
    }
}

__global__ void __launch_bounds__(256) loop_attn_res_mix_fallback_kernel(
    const bf16* __restrict__ hist, int64_t hist_stride, int depth, int D, const float* __restrict__ ln_w,
    const float* __restrict__ ln_b, const float* __restrict__ query, const float* __restrict__ bias,
    float extra_last_bias, bf16* __restrict__ out) {
    __shared__ float sm[33];
    const int m = blockIdx.x;
    const float inv_d = 1.0f / (float)D;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    float scores[8];
    for (int t = 0; t < depth; ++t) {
        const bf16* x = hist + (int64_t)t * hist_stride + (int64_t)m * D;
        float s = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) s += __bfloat162float(x[i]);
        const float mean = block_sum(s, sm) * inv_d;
        float v = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float c = __bfloat162float(x[i]) - mean;
            v += c * c;
        }
        const float rstd = rsqrtf(block_sum(v, sm) * inv_d + 1e-5f);
        float dot = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float k = (__bfloat162float(x[i]) - mean) * rstd * ln_w[i] + ln_b[i];
            dot += query[i] * k;
        }
        float b = bias[t];
        if (t == depth - 1) b += extra_last_bias;
        scores[t] = block_sum(dot, sm) * inv_sqrt_d + b;
    }
    float mx = -INFINITY;
    for (int t = 0; t < depth; ++t) mx = fmaxf(mx, scores[t]);
    float den = 0.0f;
    for (int t = 0; t < depth; ++t) {
        scores[t] = expf(scores[t] - mx);
        den += scores[t];
    }
    for (int t = 0; t < depth; ++t) scores[t] = bf16r(scores[t] / den);
    bf16* o = out + (int64_t)m * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < depth; ++t) {
            acc += scores[t] * __bfloat162float(hist[(int64_t)t * hist_stride + (int64_t)m * D + i]);
        }
        o[i] = __float2bfloat16(acc);
    }
}

// ---------------------------------------------------------------------------------------------
// NCM concept pyramid helpers
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(512) layernorm_bf16_to_f32_vec8_kernel(
    const bf16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int D, float eps) {
    __shared__ float sm[33];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int D8 = D >> 3;
    const bool active = (tid < D8);
    const float inv_d = 1.0f / (float)D;

    float xv[8];
    float s = 0.0f;
    if (active) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + (int64_t)m * D + tid * 8);
        unpack_bf16x8(raw, xv);
#pragma unroll
        for (int k = 0; k < 8; ++k) s += xv[k];
    }
    const float mean = block_sum(s, sm) * inv_d;

    float v = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float c = xv[k] - mean;
            v += c * c;
        }
    }
    const float rstd = rsqrtf(block_sum(v, sm) * inv_d + eps);

    if (active) {
        const float4 w0 = reinterpret_cast<const float4*>(w)[tid * 2];
        const float4 w1 = reinterpret_cast<const float4*>(w)[tid * 2 + 1];
        const float4 b0 = reinterpret_cast<const float4*>(b)[tid * 2];
        const float4 b1 = reinterpret_cast<const float4*>(b)[tid * 2 + 1];
        float4* yr4 = reinterpret_cast<float4*>(out + (int64_t)m * D);
        yr4[tid * 2] = make_float4((xv[0] - mean) * rstd * w0.x + b0.x,
                                   (xv[1] - mean) * rstd * w0.y + b0.y,
                                   (xv[2] - mean) * rstd * w0.z + b0.z,
                                   (xv[3] - mean) * rstd * w0.w + b0.w);
        yr4[tid * 2 + 1] = make_float4((xv[4] - mean) * rstd * w1.x + b1.x,
                                       (xv[5] - mean) * rstd * w1.y + b1.y,
                                       (xv[6] - mean) * rstd * w1.z + b1.z,
                                       (xv[7] - mean) * rstd * w1.w + b1.w);
    }
}

__global__ void __launch_bounds__(256) layernorm_bf16_to_f32_fallback_kernel(
    const bf16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int D, float eps) {
    __shared__ float sm[33];
    const int m = blockIdx.x;
    const bf16* xr = x + (int64_t)m * D;
    float* yr = out + (int64_t)m * D;
    const float inv_d = 1.0f / (float)D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += __bfloat162float(xr[i]);
    const float mean = block_sum(s, sm) * inv_d;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float c = __bfloat162float(xr[i]) - mean;
        v += c * c;
    }
    const float rstd = rsqrtf(block_sum(v, sm) * inv_d + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = (__bfloat162float(xr[i]) - mean) * rstd * w[i] + b[i];
    }
}

// One block (256 threads = 8 warps, code_dim 256) per row.
// Each warp cooperates on 1 codebook entry at a time via 100% coalesced float4 loads (eliminating
// the 32x stride-1024 memory amplification of 1-thread-per-code), keeping normalized target in regs.
__global__ void __launch_bounds__(256) ncm_quantize_kernel(const float* __restrict__ z,
                                                           const float* prev_res,
                                                           const float* __restrict__ cb_norm,
                                                           const float* __restrict__ codebook,
                                                           int num_codes, float* __restrict__ q_out,
                                                           float* next_res, int32_t* __restrict__ ids_out) {
    __shared__ float sm[33];
    __shared__ alignas(16) float s_t[256];
    __shared__ float s_best_v[8];
    __shared__ int s_best_i[8];
    const int m = blockIdx.x;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int wid = d >> 5;

    float t = z[(int64_t)m * 256 + d];
    if (prev_res != nullptr) t += prev_res[(int64_t)m * 256 + d];
    const float nrm = sqrtf(block_sum(t * t, sm));
    s_t[d] = t / fmaxf(nrm, 1e-12f);
    __syncthreads();

    // Cache normalized target in 8 registers per lane (32 lanes * 8 floats = 256 dims).
    const float4 t0 = reinterpret_cast<const float4*>(s_t)[lane];
    const float4 t1 = reinterpret_cast<const float4*>(s_t)[32 + lane];

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;

    int c = wid;
    for (; c + 8 < num_codes; c += 16) {
        const float4* cb0 = reinterpret_cast<const float4*>(cb_norm + (int64_t)c * 256);
        const float4* cb1 = reinterpret_cast<const float4*>(cb_norm + (int64_t)(c + 8) * 256);
        const float4 a0 = cb0[lane];
        const float4 a1 = cb0[32 + lane];
        const float4 b0 = cb1[lane];
        const float4 b1 = cb1[32 + lane];

        float d0 = (t0.x * a0.x + t0.y * a0.y + t0.z * a0.z + t0.w * a0.w) +
                   (t1.x * a1.x + t1.y * a1.y + t1.z * a1.z + t1.w * a1.w);
        float d1 = (t0.x * b0.x + t0.y * b0.y + t0.z * b0.z + t0.w * b0.w) +
                   (t1.x * b1.x + t1.y * b1.y + t1.z * b1.z + t1.w * b1.w);
        d0 = wsum(d0);
        d1 = wsum(d1);
        if (d0 > best_v || (d0 == best_v && c < best_i)) {
            best_v = d0;
            best_i = c;
        }
        if (d1 > best_v || (d1 == best_v && (c + 8) < best_i)) {
            best_v = d1;
            best_i = c + 8;
        }
    }
    if (c < num_codes) {
        const float4* cb0 = reinterpret_cast<const float4*>(cb_norm + (int64_t)c * 256);
        const float4 a0 = cb0[lane];
        const float4 a1 = cb0[32 + lane];
        float d0 = (t0.x * a0.x + t0.y * a0.y + t0.z * a0.z + t0.w * a0.w) +
                   (t1.x * a1.x + t1.y * a1.y + t1.z * a1.z + t1.w * a1.w);
        d0 = wsum(d0);
        if (d0 > best_v || (d0 == best_v && c < best_i)) {
            best_v = d0;
            best_i = c;
        }
    }

    if (lane == 0) {
        s_best_v[wid] = best_v;
        s_best_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_best_v[lane] : -INFINITY;
        int bi = (lane < 8) ? s_best_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) s_best_i[0] = bi;
    }
    __syncthreads();

    const int id = s_best_i[0];
    const float q = codebook[(int64_t)id * 256 + d];
    q_out[(int64_t)m * 256 + d] = q;
    next_res[(int64_t)m * 256 + d] = t - q;
    if (d == 0 && ids_out != nullptr) ids_out[m] = id;
}

__global__ void __launch_bounds__(256) ncm_apply_vec8_kernel(uint4* __restrict__ h4,
                                                             const float4* __restrict__ d4,
                                                             bf16* __restrict__ h_tail,
                                                             const float* __restrict__ d_tail,
                                                             float gate_scale, int64_t n8, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        const uint4 vh = h4[idx];
        const float4 dd0 = d4[idx * 2];
        const float4 dd1 = d4[idx * 2 + 1];
        const float2 h0 = unpack_bf16x2(vh.x);
        const float2 h1 = unpack_bf16x2(vh.y);
        const float2 h2 = unpack_bf16x2(vh.z);
        const float2 h3 = unpack_bf16x2(vh.w);
        h4[idx] = make_uint4(pack_bf16x2(h0.x + dd0.x * gate_scale, h0.y + dd0.y * gate_scale),
                             pack_bf16x2(h1.x + dd0.z * gate_scale, h1.y + dd0.w * gate_scale),
                             pack_bf16x2(h2.x + dd1.x * gate_scale, h2.y + dd1.y * gate_scale),
                             pack_bf16x2(h3.x + dd1.z * gate_scale, h3.y + dd1.w * gate_scale));
    } else if (idx == n8) {
        for (int64_t i = n8 * 8; i < n; ++i) {
            h_tail[i] = __float2bfloat16(__bfloat162float(h_tail[i]) + d_tail[i] * gate_scale);
        }
    }
}

__global__ void __launch_bounds__(256) ncm_apply_scalar_kernel(bf16* __restrict__ h,
                                                               const float* __restrict__ delta,
                                                               float gate_scale, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2bfloat16(__bfloat162float(h[i]) + delta[i] * gate_scale);
}

// ---------------------------------------------------------------------------------------------
// FlashAttention-2 PTX Tensor-Core Causal GQA Prefill Attention (head_dim=256, 16Q / 4KV, 4:1 GQA).
//
// Each warp packs 4 query tokens x 4 Q-heads (all sharing 1 KV head) = 16 Q-rows into MMA M=16.
// - Q is loaded ONCE into XOR-swizzled SMEM via cp.async (zero global Q reloads in K-loop).
// - K and V tiles [32, 256] are XOR-swizzled (zero bank conflicts) and overlapped via cp.async:
//     * sV[j0] prefetches during S = Q * sK[j0]^T + register online softmax
//     * sK[j0+32] prefetches during O += P * sV[j0]
// - S, P, m, l, alpha, and O live 100% in registers (zero SMEM for S/P/rescale!).
// - Reverse block scheduling (longest causal blocks launch first) eliminates wave tails.
// - Adaptive NUM_WARPS in {1, 2, 4} (BQ = 4, 8, 16) saturates all 170 RTX 5090 SMs for any L.
// ---------------------------------------------------------------------------------------------

constexpr int FA2_BK = 32;
constexpr int FA2_D = 256;
constexpr float FA2_SCALE_LOG2E = 0.0625f * 1.44269504088896340736f;

template <int NUM_WARPS>
constexpr int fa2_smem_bytes() {
    // sQ: [NUM_WARPS * 16, 256] bf16 + sK: [32, 256] bf16 + sV: [32, 256] bf16
    return (NUM_WARPS * 16 + FA2_BK + FA2_BK) * FA2_D * 2;
}

template <int NTHREADS>
__device__ __forceinline__ void fa2_load_kv_tile(bf16* dst_smem, const bf16* __restrict__ src_all,
                                                 int j_start, int kv_end, int kvh) {
#pragma unroll 4
    for (int i = threadIdx.x; i < FA2_BK * 32; i += NTHREADS) {
        const int kr = i >> 5;
        const int c_chunk = i & 31;
        const int j = j_start + kr;
        const bool valid = (j < kv_end);
        const int safe_j = valid ? j : 0;
        const bf16* gptr = src_all + ((int64_t)safe_j * 4 + kvh) * FA2_D + (c_chunk << 3);
        bf16* sptr = dst_smem + kr * FA2_D + ((c_chunk ^ (kr & 7)) << 3);
        cp_async_cg_16_z(sptr, gptr, valid);
    }
}

template <int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS <= 2) ? 2 : 1)
prefill_attn_fa2_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k_all,
                        const bf16* __restrict__ v_all, bf16* __restrict__ o_rot, int L, int pos0) {
    constexpr int NTHREADS = NUM_WARPS * 32;
    constexpr int BQ = NUM_WARPS * 4;
    constexpr int Q_ROWS = NUM_WARPS * 16;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    bf16* sQ = reinterpret_cast<bf16*>(smem_raw);
    bf16* sK = sQ + Q_ROWS * FA2_D;
    bf16* sV = sK + FA2_BK * FA2_D;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;

    const int kvh = blockIdx.y;
    // Reverse causal block order: heaviest (largest kv_end) blocks run first to avoid wave tail.
    const int t0 = static_cast<int>(gridDim.x - 1u - blockIdx.x) * BQ;
    const int t_hi = min(t0 + BQ, L);
    const int kv_end = pos0 + t_hi;

    // Prologue: async-load Q tile (once for entire kernel!) and first K tile (j0 = 0).
#pragma unroll 4
    for (int i = threadIdx.x; i < Q_ROWS * 32; i += NTHREADS) {
        const int r_blk = i >> 5;
        const int c_chunk = i & 31;
        const int t = t0 + (r_blk >> 2);
        const int qh = kvh * 4 + (r_blk & 3);
        const bool valid = (t < L);
        const int safe_t = valid ? t : 0;
        const bf16* gptr = q + ((int64_t)safe_t * 16 + qh) * FA2_D + (c_chunk << 3);
        bf16* sptr = sQ + r_blk * FA2_D + ((c_chunk ^ (r_blk & 7)) << 3);
        cp_async_cg_16_z(sptr, gptr, valid);
    }
    fa2_load_kv_tile<NTHREADS>(sK, k_all, 0, kv_end, kvh);
    cp_async_commit();

    // Per-lane MMA accumulator O[16, 256] (32 tiles of 16x8 = 128 FP32 registers) + softmax state.
    float o[32][4];
#pragma unroll
    for (int f = 0; f < 32; ++f) {
        o[f][0] = 0.0f;
        o[f][1] = 0.0f;
        o[f][2] = 0.0f;
        o[f][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    // Causal & L-boundary limits for the 2 rows owned by this lane (r0 = groupID, r1 = groupID + 8).
    const int t_warp = t0 + warp * 4;
    const int t_row0 = t_warp + (groupID >> 2);
    const int t_row1 = t_warp + 2 + (groupID >> 2);
    const int lim0 = (t_row0 < L) ? (pos0 + t_row0) : -1;
    const int lim1 = (t_row1 < L) ? (pos0 + t_row1) : -1;
    const bool warp_all_valid = (t_warp + 3 < L);
    const int warp_min_lim = pos0 + t_warp;

    // Precomputed per-lane ldmatrix coordinates (invariant across K-loop).
    const int q_ld_row = warp * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int q_ld_coff = (lane >> 4) & 1;
    const int k_ld_r_lo = ((lane >> 4) & 1) * 8 + (lane & 7);
    const int k_ld_coff = (lane >> 3) & 1;
    const int v_ld_r_lo = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int v_ld_coff = (lane >> 4) & 1;

    cp_async_wait<0>();
    __syncthreads();

    for (int j0 = 0; j0 < kv_end; j0 += FA2_BK) {
        // Overlap V[j0] fetch with S = Q * K[j0]^T + online softmax.
        fa2_load_kv_tile<NTHREADS>(sV, v_all, j0, kv_end, kvh);
        cp_async_commit();

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f;
            s[nt][1] = 0.0f;
            s[nt][2] = 0.0f;
            s[nt][3] = 0.0f;
        }

#pragma unroll 4
        for (int kk = 0; kk < 16; ++kk) {
            const int c0 = kk * 2;
            uint32_t qa0, qa1, qa2, qa3;
            const int qc = (c0 + q_ld_coff) ^ (q_ld_row & 7);
            ldmatrix_x4(qa0, qa1, qa2, qa3, sQ + q_ld_row * FA2_D + (qc << 3));

            uint32_t kb0, kb1, kb2, kb3;
            const int kr0 = k_ld_r_lo;
            const int kc0 = (c0 + k_ld_coff) ^ (kr0 & 7);
            ldmatrix_x4(kb0, kb1, kb2, kb3, sK + kr0 * FA2_D + (kc0 << 3));
            mma_m16n8k16_bf16(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb0, kb1,
                              s[0][0], s[0][1], s[0][2], s[0][3]);
            mma_m16n8k16_bf16(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb2, kb3,
                              s[1][0], s[1][1], s[1][2], s[1][3]);

            const int kr1 = 16 + k_ld_r_lo;
            const int kc1 = (c0 + k_ld_coff) ^ (kr1 & 7);
            ldmatrix_x4(kb0, kb1, kb2, kb3, sK + kr1 * FA2_D + (kc1 << 3));
            mma_m16n8k16_bf16(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb0, kb1,
                              s[2][0], s[2][1], s[2][2], s[2][3]);
            mma_m16n8k16_bf16(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb2, kb3,
                              s[3][0], s[3][1], s[3][2], s[3][3]);
        }

        // Scale + causal mask (unmasked fast path for 98%+ of interior K-tiles).
        const bool unmasked = warp_all_valid && (j0 + (FA2_BK - 1) <= warp_min_lim);
        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (unmasked) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= FA2_SCALE_LOG2E;
                s[nt][1] *= FA2_SCALE_LOG2E;
                s[nt][2] *= FA2_SCALE_LOG2E;
                s[nt][3] *= FA2_SCALE_LOG2E;
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j_even = j0 + nt * 8 + tid_in_group * 2;
                const int j_odd = j_even + 1;
                s[nt][0] = (j_even <= lim0) ? (s[nt][0] * FA2_SCALE_LOG2E) : -INFINITY;
                s[nt][1] = (j_odd <= lim0) ? (s[nt][1] * FA2_SCALE_LOG2E) : -INFINITY;
                s[nt][2] = (j_even <= lim1) ? (s[nt][2] * FA2_SCALE_LOG2E) : -INFINITY;
                s[nt][3] = (j_odd <= lim1) ? (s[nt][3] * FA2_SCALE_LOG2E) : -INFINITY;
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
        }

        // 4-lane quad max reduction across the 8 columns of each row.
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float m0_new = fmaxf(m0, mx0);
        const float m1_new = fmaxf(m1, mx1);
        const float alpha0 = fast_exp2f(m0 - m0_new);
        const float alpha1 = fast_exp2f(m1 - m1_new);

        float lsum0 = 0.0f, lsum1 = 0.0f;
        uint32_t p_frag[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = fast_exp2f(s[nt][0] - m0_new);
            const float p1 = fast_exp2f(s[nt][1] - m0_new);
            const float p2 = fast_exp2f(s[nt][2] - m1_new);
            const float p3 = fast_exp2f(s[nt][3] - m1_new);
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;
            const int kt = nt >> 1;
            const int hi = (nt & 1) * 2;
            p_frag[kt][hi + 0] = pack_bf16x2(p0, p1);
            p_frag[kt][hi + 1] = pack_bf16x2(p2, p3);
        }

        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);

        l0 = l0 * alpha0 + lsum0;
        l1 = l1 * alpha1 + lsum1;
        m0 = m0_new;
        m1 = m1_new;

        // Rescale O in registers (skip on j0 == 0 or when no row's max changed).
        if (j0 > 0 && __any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int f = 0; f < 32; ++f) {
                o[f][0] *= alpha0;
                o[f][1] *= alpha0;
                o[f][2] *= alpha1;
                o[f][3] *= alpha1;
            }
        }

        // Wait for V[j0] AND ensure all warps finished reading sK[j0] before prefetching sK[j0+32].
        cp_async_wait<0>();
        __syncthreads();

        const bool has_next = (j0 + FA2_BK < kv_end);
        if (has_next) {
            fa2_load_kv_tile<NTHREADS>(sK, k_all, j0 + FA2_BK, kv_end, kvh);
            cp_async_commit();
        }

#pragma unroll 4
        for (int d16 = 0; d16 < 16; ++d16) {
            const int c0 = d16 * 2;
            uint32_t vb0, vb1, vb2, vb3;

            const int vr0 = v_ld_r_lo;
            const int vc0 = (c0 + v_ld_coff) ^ (vr0 & 7);
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV + vr0 * FA2_D + (vc0 << 3));
            mma_m16n8k16_bf16(o[d16 * 2 + 0][0], o[d16 * 2 + 0][1], o[d16 * 2 + 0][2], o[d16 * 2 + 0][3],
                              p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3], vb0, vb1,
                              o[d16 * 2 + 0][0], o[d16 * 2 + 0][1], o[d16 * 2 + 0][2], o[d16 * 2 + 0][3]);
            mma_m16n8k16_bf16(o[d16 * 2 + 1][0], o[d16 * 2 + 1][1], o[d16 * 2 + 1][2], o[d16 * 2 + 1][3],
                              p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3], vb2, vb3,
                              o[d16 * 2 + 1][0], o[d16 * 2 + 1][1], o[d16 * 2 + 1][2], o[d16 * 2 + 1][3]);

            const int vr1 = 16 + v_ld_r_lo;
            const int vc1 = (c0 + v_ld_coff) ^ (vr1 & 7);
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV + vr1 * FA2_D + (vc1 << 3));
            mma_m16n8k16_bf16(o[d16 * 2 + 0][0], o[d16 * 2 + 0][1], o[d16 * 2 + 0][2], o[d16 * 2 + 0][3],
                              p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3], vb0, vb1,
                              o[d16 * 2 + 0][0], o[d16 * 2 + 0][1], o[d16 * 2 + 0][2], o[d16 * 2 + 0][3]);
            mma_m16n8k16_bf16(o[d16 * 2 + 1][0], o[d16 * 2 + 1][1], o[d16 * 2 + 1][2], o[d16 * 2 + 1][3],
                              p_frag[1][0], p_frag[1][1], p_frag[1][2], p_frag[1][3], vb2, vb3,
                              o[d16 * 2 + 1][0], o[d16 * 2 + 1][1], o[d16 * 2 + 1][2], o[d16 * 2 + 1][3]);
        }

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: normalize O and stage through this warp's private slice of sQ for 128-bit coalesced stores.
    bf16* sO = sQ + warp * 16 * FA2_D;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __syncwarp();
#pragma unroll
    for (int f = 0; f < 32; ++f) {
        const int col = f * 8 + tid_in_group * 2;
        *reinterpret_cast<uint32_t*>(sO + groupID * FA2_D + col) =
            pack_bf16x2(o[f][0] * inv_l0, o[f][1] * inv_l0);
        *reinterpret_cast<uint32_t*>(sO + (groupID + 8) * FA2_D + col) =
            pack_bf16x2(o[f][2] * inv_l1, o[f][3] * inv_l1);
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int t = t_warp + (r >> 2);
        if (t < L) {
            const int qh = kvh * 4 + (r & 3);
            const uint4 v4 = *reinterpret_cast<const uint4*>(sO + r * FA2_D + (lane << 3));
            *reinterpret_cast<uint4*>(o_rot + ((int64_t)t * 16 + qh) * FA2_D + (lane << 3)) = v4;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Register-only FWHT-256 + Rademacher sign unrotation + sigmoid gate:
// 1 warp (32 threads) per row, 4 warps (128 threads) per block.
// Zero SMEM, zero __syncthreads(), 100% 128-bit uint4/float4 loads & stores, bit-identical FWHT.
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(128) unrotate_gate_kernel(const bf16* __restrict__ o_rot,
                                                            const bf16* __restrict__ gate,
                                                            const float* __restrict__ signs,
                                                            bf16* __restrict__ out, int rows) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + wid;
    if (row >= rows) return;

    const int col8 = lane << 3;
    const uint4 o_raw = *reinterpret_cast<const uint4*>(o_rot + row * 256 + col8);
    float v[8];
    unpack_bf16x8(o_raw, v);

    // FWHT-256 stages h = 1, 2, 4 in registers (exact butterfly order).
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const float a = v[k], b = v[k + 1];
        v[k] = a + b;
        v[k + 1] = a - b;
    }
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        const float a0 = v[k], b0 = v[k + 2];
        const float a1 = v[k + 1], b1 = v[k + 3];
        v[k] = a0 + b0;
        v[k + 2] = a0 - b0;
        v[k + 1] = a1 + b1;
        v[k + 3] = a1 - b1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = v[k], b = v[k + 4];
        v[k] = a + b;
        v[k + 4] = a - b;
    }

    // FWHT-256 stages h = 8, 16, 32, 64, 128 via warp XOR shuffles.
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = v[k];
            const float b = __shfl_xor_sync(0xffffffffu, a, mask);
            v[k] = hi ? (b - a) : (a + b);
        }
    }

    const uint4 g_raw = *reinterpret_cast<const uint4*>(gate + row * 256 + col8);
    float gv[8];
    unpack_bf16x8(g_raw, gv);

    const float4 s0 = reinterpret_cast<const float4*>(signs)[lane * 2];
    const float4 s1 = reinterpret_cast<const float4*>(signs)[lane * 2 + 1];
    const float sgn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

    float res[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float u = bf16r(v[k] * 0.0625f);
        u = bf16r(u * bf16r(sgn[k]));
        res[k] = u * (1.0f / (1.0f + expf(-gv[k])));
    }
    *reinterpret_cast<uint4*>(out + row * 256 + col8) = pack_bf16x8(res);
}

// ---------------------------------------------------------------------------------------------
// QSA prefill micro-block indexer write:
// 1 warp (32 threads) per micro-block, 4 warps (128 threads) per block.
// Lane owns (d0 = lane, d1 = lane + 32) -> RoPE pairs live in the same thread's registers!
// Zero SMEM, zero __syncthreads(), 2x fewer sincos calls, bit-identical reductions.
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(128) qsa_kidx_prefill_kernel(
    const bf16* __restrict__ k_raw, const bf16* __restrict__ k_norm_w, const float* __restrict__ q_pool,
    const float* __restrict__ inv_freq, const bf16* __restrict__ k_idx_cur,
    const int32_t* __restrict__ block_row, int f_slot, int8_t* __restrict__ k_idx_pool,
    float* __restrict__ k_idx_scale_pool, int pos0, int L, float eps, int n_mb) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int mb_off = blockIdx.x * 4 + wid;
    if (mb_off >= n_mb) return;

    const int first_mb = pos0 >> 2;
    const int mb = first_mb + mb_off;

    const float kw0 = 1.0f + __bfloat162float(k_norm_w[lane]);
    const float kw1 = 1.0f + __bfloat162float(k_norm_w[lane + 32]);
    const float qp0 = q_pool[lane];
    const float qp1 = q_pool[lane + 32];
    const float invf = inv_freq[lane];

    float kt0[4], kt1[4];
    float logits[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int p = mb * 4 + s;
        float v0 = 0.0f, v1 = 0.0f;
        bool ok = true;
        if (p < pos0) {
            v0 = __bfloat162float(k_idx_cur[s * 64 + lane]);
            v1 = __bfloat162float(k_idx_cur[s * 64 + lane + 32]);
        } else if (p < pos0 + L) {
            const int tok = p - pos0;
            const float kv0 = __bfloat162float(k_raw[(int64_t)tok * 64 + lane]);
            const float kv1 = __bfloat162float(k_raw[(int64_t)tok * 64 + lane + 32]);
            // Matches 2-warp block_sum bit-identically: sum(0..31) + sum(32..63).
            const float ms = (wsum(kv0 * kv0) + wsum(kv1 * kv1)) * 0.015625f;
            const float inv = rsqrtf(ms + eps);
            v0 = bf16r(kv0 * inv * kw0);
            v1 = bf16r(kv1 * inv * kw1);
        } else {
            ok = false;
        }
        kt0[s] = v0;
        kt1[s] = v1;
        const float dot = (wsum(v0 * qp0) + wsum(v1 * qp1)) * 0.125f;
        logits[s] = ok ? dot : -1e9f;
    }

    const float mx = fmaxf(fmaxf(logits[0], logits[1]), fmaxf(logits[2], logits[3]));
    float w[4];
    float den = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        w[s] = expf(logits[s] - mx);
        den += w[s];
    }
    float kp0 = 0.0f, kp1 = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ws = w[s] / den;
        kp0 += ws * kt0[s];
        kp1 += ws * kt1[s];
    }
    kp0 = bf16r(kp0);
    kp1 = bf16r(kp1);

    const float ang = (float)(mb * 4) * invf;
    double s_d, c_d;
    sincos((double)ang, &s_d, &c_d);
    const float cs = bf16r((float)c_d);
    const float sn = bf16r((float)s_d);
    const float kr0 = bf16r(bf16r(kp0 * cs) - bf16r(kp1 * sn));
    const float kr1 = bf16r(bf16r(kp1 * cs) + bf16r(kp0 * sn));

    const float amax = wmax(fmaxf(fabsf(kr0), fabsf(kr1)));
    const float sc = fmaxf(amax / 127.0f, 1e-8f);
    const float qv0 = rintf(fminf(fmaxf(kr0 / sc, -127.0f), 127.0f));
    const float qv1 = rintf(fminf(fmaxf(kr1 / sc, -127.0f), 127.0f));

    const int phys = block_row[mb >> 2];
    const int sub = mb & 3;
    const int64_t mb_idx = ((int64_t)phys * 8 + f_slot) * 4 + sub;
    k_idx_pool[mb_idx * 64 + lane] = (int8_t)qv0;
    k_idx_pool[mb_idx * 64 + lane + 32] = (int8_t)qv1;
    if (lane == 0) k_idx_scale_pool[mb_idx] = sc;
}

// Save trailing partial micro-block tokens into k_idx_cur (1 warp, zero SMEM, zero __syncthreads).
__global__ void __launch_bounds__(32) qsa_kidx_tail_kernel(const bf16* __restrict__ k_raw,
                                                           const bf16* __restrict__ k_norm_w,
                                                           bf16* __restrict__ k_idx_cur, int pos0, int L,
                                                           float eps) {
    const int lane = threadIdx.x;
    const int last_mb = (pos0 + L - 1) >> 2;
    const int tail_valid = (pos0 + L) - last_mb * 4;  // 1..4
    if (tail_valid >= 4) return;

    const float kw0 = 1.0f + __bfloat162float(k_norm_w[lane]);
    const float kw1 = 1.0f + __bfloat162float(k_norm_w[lane + 32]);
    for (int s = 0; s < tail_valid; ++s) {
        const int p = last_mb * 4 + s;
        if (p >= pos0) {
            const int tok = p - pos0;
            const float kv0 = __bfloat162float(k_raw[(int64_t)tok * 64 + lane]);
            const float kv1 = __bfloat162float(k_raw[(int64_t)tok * 64 + lane + 32]);
            const float ms = (wsum(kv0 * kv0) + wsum(kv1 * kv1)) * 0.015625f;
            const float inv = rsqrtf(ms + eps);
            k_idx_cur[s * 64 + lane] = __float2bfloat16(bf16r(kv0 * inv * kw0));
            k_idx_cur[s * 64 + lane + 32] = __float2bfloat16(bf16r(kv1 * inv * kw1));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Row-wise radix top-k (1024 threads per row):
// - Register-caches keys for cap <= 16384 (1 global read instead of 6!)
// - Warp-aggregated histogram via __match_any_sync (up to 32x fewer SMEM atomics)
// - Parallel 256-bucket descending prefix scan + exact early exit
// - Warp-ballot emit (1 atomic per warp instead of 32) + parallel 32-warp tie-break scan
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <int MAX_ITERS>
__global__ void __launch_bounds__(1024) topk_rows_kernel(const float* __restrict__ scores, int cap, int k,
                                                         int32_t* __restrict__ out) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_scan[8];
    __shared__ uint32_t s_prefix, s_mask, s_remaining;
    __shared__ int s_done;
    __shared__ int s_count;
    __shared__ int s_warp_off[32];

    const int b = blockIdx.x;
    const float* row = scores + (int64_t)b * cap;
    int32_t* orow = out + (int64_t)b * k;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    uint32_t rkeys[MAX_ITERS > 0 ? MAX_ITERS : 1];
    if constexpr (MAX_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int i = it * 1024 + tid;
            rkeys[it] = (i < cap) ? f2key(row[i]) : 0u;
        }
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_remaining = (uint32_t)k;
        s_done = 0;
        s_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (s_done) break;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        // Snapshot shared state into registers BEFORE any thread can update it at end of pass.
        const uint32_t prefix = s_prefix, mask = s_mask, rem = s_remaining;
        if constexpr (MAX_ITERS > 0) {
#pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                if (it * 1024 >= cap) break;
                const int i = it * 1024 + tid;
                const uint32_t key = rkeys[it];
                const bool valid = (i < cap) && ((key & mask) == prefix);
                const uint32_t active = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t bkt = (key >> shift) & 255u;
                    const uint32_t peers = __match_any_sync(active, bkt);
                    if (lane == (__ffs(peers) - 1)) atomicAdd(&hist[bkt], (uint32_t)__popc(peers));
                }
            }
        } else {
            for (int base = 0; base < cap; base += 1024) {
                const int i = base + tid;
                const uint32_t key = (i < cap) ? f2key(row[i]) : 0u;
                const bool valid = (i < cap) && ((key & mask) == prefix);
                const uint32_t active = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t bkt = (key >> shift) & 255u;
                    const uint32_t peers = __match_any_sync(active, bkt);
                    if (lane == (__ffs(peers) - 1)) atomicAdd(&hist[bkt], (uint32_t)__popc(peers));
                }
            }
        }
        __syncthreads();

        // Parallel 256-bucket descending prefix sum across threads 0..255 (bkt = 255 - tid).
        uint32_t bkt_c = 0u, bkt_v = 0u;
        if (tid < 256) {
            bkt_c = hist[255 - tid];
            bkt_v = bkt_c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, bkt_v, o);
                if (lane >= o) bkt_v += n;
            }
            if (lane == 31) s_scan[wid] = bkt_v;
        }
        __syncthreads();

        if (tid < 32) {
            const uint32_t wv = (tid < 8) ? s_scan[tid] : 0u;
            uint32_t winc = wv;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, winc, o);
                if (tid >= o) winc += n;
            }
            if (tid < 8) s_scan[tid] = winc - wv;
        }
        __syncthreads();

        if (tid < 256) {
            const uint32_t incl = bkt_v + s_scan[wid];
            const uint32_t excl = incl - bkt_c;
            if (excl < rem && incl >= rem) {
                const uint32_t chosen = 255u - (uint32_t)tid;
                const uint32_t new_rem = rem - excl;
                s_remaining = new_rem;
                s_prefix = prefix | (chosen << shift);
                s_mask = mask | (255u << shift);
                if (bkt_c == new_rem) s_done = 1;
            }
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    const bool exact_ge = (s_done != 0);

    // Emit strictly-greater keys (or >= thr when exact_ge matched k exactly) via 1 atomic per warp.
    if constexpr (MAX_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            if (it * 1024 >= cap) break;
            const int i = it * 1024 + tid;
            const uint32_t key = rkeys[it];
            const bool sel = (i < cap) && (exact_ge ? (key >= thr) : (key > thr));
            const uint32_t mask_sel = __ballot_sync(0xffffffffu, sel);
            int base_pos = 0;
            if (lane == 0 && mask_sel) base_pos = atomicAdd(&s_count, __popc(mask_sel));
            base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            if (sel) orow[base_pos + __popc(mask_sel & ((1u << lane) - 1u))] = i;
        }
    } else {
        for (int base = 0; base < cap; base += 1024) {
            const int i = base + tid;
            const uint32_t key = (i < cap) ? f2key(row[i]) : 0u;
            const bool sel = (i < cap) && (exact_ge ? (key >= thr) : (key > thr));
            const uint32_t mask_sel = __ballot_sync(0xffffffffu, sel);
            int base_pos = 0;
            if (lane == 0 && mask_sel) base_pos = atomicAdd(&s_count, __popc(mask_sel));
            base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            if (sel) orow[base_pos + __popc(mask_sel & ((1u << lane) - 1u))] = i;
        }
    }
    if (exact_ge) return;

    __syncthreads();
    const int n_greater = s_count;
    const int need_eq = (int)s_remaining;

    // Deterministic tie-breaking at exact threshold: take lowest indices first via warp-shuffle scan.
    int taken = 0;
    if constexpr (MAX_ITERS > 0) {
        for (int it = 0; it < MAX_ITERS && it * 1024 < cap && taken < need_eq; ++it) {
            const int i = it * 1024 + tid;
            const bool eq = (i < cap) && (rkeys[it] == thr);
            const uint32_t ballot = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) s_warp_off[wid] = __popc(ballot);
            __syncthreads();
            if (wid == 0) {
                const int wc = s_warp_off[lane];
                int winc = wc;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += n;
                }
                s_warp_off[lane] = winc - wc;
            }
            __syncthreads();
            const int rank = taken + s_warp_off[wid] + __popc(ballot & ((1u << lane) - 1u));
            if (eq && rank < need_eq) orow[n_greater + rank] = i;
            taken += __syncthreads_count(eq);
        }
    } else {
        for (int base = 0; base < cap && taken < need_eq; base += 1024) {
            const int i = base + tid;
            const bool eq = (i < cap) && (f2key(row[i]) == thr);
            const uint32_t ballot = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) s_warp_off[wid] = __popc(ballot);
            __syncthreads();
            if (wid == 0) {
                const int wc = s_warp_off[lane];
                int winc = wc;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += n;
                }
                s_warp_off[lane] = winc - wc;
            }
            __syncthreads();
            const int rank = taken + s_warp_off[wid] + __popc(ballot & ((1u << lane) - 1u));
            if (eq && rank < need_eq) orow[n_greater + rank] = i;
            taken += __syncthreads_count(eq);
        }
    }
}

__global__ void __launch_bounds__(128) rope_inv_freq_kernel(float* __restrict__ out, int n, float theta,
                                                            int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float e = (float)(2 * i) / (float)dim;
        out[i] = 1.0f / powf(theta, e);
    }
}

}  // namespace

extern "C" {

void warpd_embed_gather(const int32_t* ids, const void* table, void* out, int M, int D, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    const int D8 = D / 8;
    int threads = ((D8 + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;
    embed_gather_kernel<<<M, threads, 0, stream>>>(ids, (const uint4*)table, (uint4*)out, D8);
}

void warpd_add_inplace_bf16(void* a, const void* b, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const bool aligned = ((((uintptr_t)a) | ((uintptr_t)b)) & 15u) == 0;
    if (aligned && n >= 8) {
        const int64_t n8 = n >> 3;
        const int64_t total_threads = n8 + ((n & 7) ? 1 : 0);
        const unsigned blocks = (unsigned)((total_threads + 255) / 256);
        add_inplace_vec8_kernel<<<blocks, 256, 0, stream>>>((uint4*)a, (const uint4*)b, (bf16*)a,
                                                            (const bf16*)b, n8, n);
    } else {
        add_inplace_scalar_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>((bf16*)a, (const bf16*)b, n);
    }
}

void warpd_add_row_bcast_bf16(void* h, const void* row, int M, int D, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    const bool aligned = ((D & 7) == 0) && (((((uintptr_t)h) | ((uintptr_t)row)) & 15u) == 0);
    if (aligned) {
        const int D8 = D >> 3;
        int threads = ((D8 + 31) / 32) * 32;
        if (threads < 32) threads = 32;
        if (threads > 256) threads = 256;
        add_row_bcast_vec8_kernel<<<M, threads, 0, stream>>>((uint4*)h, (const uint4*)row, D8);
    } else {
        add_row_bcast_scalar_kernel<<<M, 256, 0, stream>>>((bf16*)h, (const bf16*)row, D);
    }
}

void warpd_loop_attn_res_mix(const void* hist, int64_t hist_stride, int depth, int M, int D, const float* ln_w,
                             const float* ln_b, const float* query, const float* bias, float extra_last_bias,
                             void* out, cudaStream_t stream) {
    if (M <= 0 || D <= 0 || depth <= 0) return;
    const bool aligned = ((D & 7) == 0) && (D <= 4096) && ((hist_stride & 7) == 0) &&
                         (((((uintptr_t)hist) | ((uintptr_t)out) | ((uintptr_t)ln_w) | ((uintptr_t)ln_b) |
                            ((uintptr_t)query)) &
                           15u) == 0);
    if (aligned && depth >= 2 && depth <= 6) {
        const int D8 = D >> 3;
        int threads = ((D8 + 31) / 32) * 32;
        if (threads < 32) threads = 32;
        switch (depth) {
            case 2:
                loop_attn_res_mix_vec8_kernel<2><<<M, threads, 0, stream>>>(
                    (const bf16*)hist, hist_stride, D, ln_w, ln_b, query, bias, extra_last_bias, (bf16*)out);
                return;
            case 3:
                loop_attn_res_mix_vec8_kernel<3><<<M, threads, 0, stream>>>(
                    (const bf16*)hist, hist_stride, D, ln_w, ln_b, query, bias, extra_last_bias, (bf16*)out);
                return;
            case 4:
                loop_attn_res_mix_vec8_kernel<4><<<M, threads, 0, stream>>>(
                    (const bf16*)hist, hist_stride, D, ln_w, ln_b, query, bias, extra_last_bias, (bf16*)out);
                return;
            case 5:
                loop_attn_res_mix_vec8_kernel<5><<<M, threads, 0, stream>>>(
                    (const bf16*)hist, hist_stride, D, ln_w, ln_b, query, bias, extra_last_bias, (bf16*)out);
                return;
            case 6:
                loop_attn_res_mix_vec8_kernel<6><<<M, threads, 0, stream>>>(
                    (const bf16*)hist, hist_stride, D, ln_w, ln_b, query, bias, extra_last_bias, (bf16*)out);
                return;
        }
    }
    loop_attn_res_mix_fallback_kernel<<<M, 256, 0, stream>>>((const bf16*)hist, hist_stride, depth, D, ln_w,
                                                             ln_b, query, bias, extra_last_bias, (bf16*)out);
}

void warpd_layernorm_bf16_to_f32(const void* x, const float* w, const float* b, float* out, int M, int D,
                                 float eps, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    const bool aligned = ((D & 7) == 0) && (D <= 4096) &&
                         (((((uintptr_t)x) | ((uintptr_t)w) | ((uintptr_t)b) | ((uintptr_t)out)) & 15u) == 0);
    if (aligned) {
        const int D8 = D >> 3;
        int threads = ((D8 + 31) / 32) * 32;
        if (threads < 32) threads = 32;
        layernorm_bf16_to_f32_vec8_kernel<<<M, threads, 0, stream>>>((const bf16*)x, w, b, out, D, eps);
    } else {
        layernorm_bf16_to_f32_fallback_kernel<<<M, 256, 0, stream>>>((const bf16*)x, w, b, out, D, eps);
    }
}

void warpd_ncm_quantize(const float* z, const float* prev_res, const float* cb_norm, const float* codebook,
                        int num_codes, float* q_out, float* next_res, int32_t* ids_out, int M,
                        cudaStream_t stream) {
    if (M <= 0 || num_codes <= 0) return;
    ncm_quantize_kernel<<<M, 256, 0, stream>>>(z, prev_res, cb_norm, codebook, num_codes, q_out, next_res,
                                               ids_out);
}

void warpd_ncm_apply(void* h, const float* delta, float gate_scale, int M, int D, cudaStream_t stream) {
    const int64_t n = (int64_t)M * D;
    if (n <= 0) return;
    const bool aligned = ((((uintptr_t)h) | ((uintptr_t)delta)) & 15u) == 0;
    if (aligned && n >= 8) {
        const int64_t n8 = n >> 3;
        const int64_t total_threads = n8 + ((n & 7) ? 1 : 0);
        const unsigned blocks = (unsigned)((total_threads + 255) / 256);
        ncm_apply_vec8_kernel<<<blocks, 256, 0, stream>>>((uint4*)h, (const float4*)delta, (bf16*)h, delta,
                                                          gate_scale, n8, n);
    } else {
        ncm_apply_scalar_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>((bf16*)h, delta, gate_scale,
                                                                                 n);
    }
}

void warpd_prefill_attn(const void* q, const void* k_all, const void* v_all, void* o_rot, int L, int pos0,
                        cudaStream_t stream) {
    if (L <= 0) return;
    if (L <= 220) {
        constexpr int NW = 1;
        constexpr int BQ = NW * 4;
        constexpr int SMEM = fa2_smem_bytes<NW>();
        dim3 grid((L + BQ - 1) / BQ, 4);
        prefill_attn_fa2_kernel<NW><<<grid, NW * 32, SMEM, stream>>>((const bf16*)q, (const bf16*)k_all,
                                                                     (const bf16*)v_all, (bf16*)o_rot, L, pos0);
    } else if (L <= 680) {
        constexpr int NW = 2;
        constexpr int BQ = NW * 4;
        constexpr int SMEM = fa2_smem_bytes<NW>();
        static const bool attr2_set =
            (cudaFuncSetAttribute(prefill_attn_fa2_kernel<NW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  SMEM) == cudaSuccess);
        (void)attr2_set;
        dim3 grid((L + BQ - 1) / BQ, 4);
        prefill_attn_fa2_kernel<NW><<<grid, NW * 32, SMEM, stream>>>((const bf16*)q, (const bf16*)k_all,
                                                                     (const bf16*)v_all, (bf16*)o_rot, L, pos0);
    } else {
        constexpr int NW = 4;
        constexpr int BQ = NW * 4;
        constexpr int SMEM = fa2_smem_bytes<NW>();
        static const bool attr4_set =
            (cudaFuncSetAttribute(prefill_attn_fa2_kernel<NW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  SMEM) == cudaSuccess);
        (void)attr4_set;
        dim3 grid((L + BQ - 1) / BQ, 4);
        prefill_attn_fa2_kernel<NW><<<grid, NW * 32, SMEM, stream>>>((const bf16*)q, (const bf16*)k_all,
                                                                     (const bf16*)v_all, (bf16*)o_rot, L, pos0);
    }
}

void warpd_unrotate_gate(const void* o_rot, const void* gate, const float* signs, void* out, int rows,
                         cudaStream_t stream) {
    if (rows <= 0) return;
    unrotate_gate_kernel<<<(rows + 3) / 4, 128, 0, stream>>>((const bf16*)o_rot, (const bf16*)gate, signs,
                                                             (bf16*)out, rows);
}

void warpd_qsa_kidx_prefill(const void* k_raw, const void* k_norm_w, const float* q_pool, const float* inv_freq,
                            void* k_idx_cur, const int32_t* block_row, int f_slot, int8_t* k_idx_pool,
                            float* k_idx_scale_pool, int pos0, int L, float eps, cudaStream_t stream) {
    if (L <= 0) return;
    const int first_mb = pos0 >> 2;
    const int last_mb = (pos0 + L - 1) >> 2;
    const int n_mb = last_mb - first_mb + 1;
    qsa_kidx_prefill_kernel<<<(n_mb + 3) / 4, 128, 0, stream>>>(
        (const bf16*)k_raw, (const bf16*)k_norm_w, q_pool, inv_freq, (const bf16*)k_idx_cur, block_row, f_slot,
        k_idx_pool, k_idx_scale_pool, pos0, L, eps, n_mb);
    qsa_kidx_tail_kernel<<<1, 32, 0, stream>>>((const bf16*)k_raw, (const bf16*)k_norm_w, (bf16*)k_idx_cur,
                                               pos0, L, eps);
}

void warpd_topk_rows(const float* scores, int B, int cap, int k, int32_t* out, cudaStream_t stream) {
    if (B <= 0 || cap <= 0 || k <= 0) return;
    if (k > cap) k = cap;
    if (cap <= 4096) {
        topk_rows_kernel<4><<<B, 1024, 0, stream>>>(scores, cap, k, out);
    } else if (cap <= 16384) {
        topk_rows_kernel<16><<<B, 1024, 0, stream>>>(scores, cap, k, out);
    } else {
        topk_rows_kernel<0><<<B, 1024, 0, stream>>>(scores, cap, k, out);
    }
}

void warpd_rope_inv_freq(float* out, int n, float theta, int dim, cudaStream_t stream) {
    if (n <= 0) return;
    rope_inv_freq_kernel<<<(n + 127) / 128, 128, 0, stream>>>(out, n, theta, dim);
}

}  // extern "C"

namespace {

__global__ void __launch_bounds__(256) w4a16_dequant_bf16_vec_kernel(
    const uint8_t* __restrict__ w_packed,
    const bf16* __restrict__ scales,
    bf16* __restrict__ out_bf16,
    int N,
    int K) {
    // Each thread processes 32 consecutive weights (1 uint4 = 16 B packed -> 4 uint4 = 64 B BF16).
    // Since K % 128 == 0, all 32 weights share a single group-128 scale.
    const int chunks_per_row = K >> 5;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * chunks_per_row;
    if (idx >= total) return;
    const int n = (int)(idx / chunks_per_row);
    const int c = (int)(idx - (int64_t)n * chunks_per_row);
    const float sc = __bfloat162float(scales[(int64_t)n * (K >> 7) + (c >> 2)]);
    const uint4 raw = reinterpret_cast<const uint4*>(w_packed)[idx];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4* dst = reinterpret_cast<uint4*>(out_bf16) + idx * 4;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t wd = words[wi];
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = (wd >> (b * 8)) & 0xFFu;
            const float v0 = (float)((int)(bv & 0xFu) - 8) * sc;
            const float v1 = (float)((int)(bv >> 4) - 8) * sc;
            out2[b] = __floats2bfloat162_rn(v0, v1);
        }
        dst[wi] = *reinterpret_cast<const uint4*>(out2);
    }
}

}  // namespace

extern "C" {

void warpd_w4a16_dequant_bf16_vec(const uint8_t* w_packed, const void* scales, void* out_bf16,
                                  int N, int K, cudaStream_t stream) {
    const int64_t total = (int64_t)N * (K >> 5);
    if (total <= 0) return;
    const int blocks = (int)((total + 255) / 256);
    w4a16_dequant_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(
        w_packed, (const bf16*)scales, (bf16*)out_bf16, N, K);
}

}  // extern "C"
