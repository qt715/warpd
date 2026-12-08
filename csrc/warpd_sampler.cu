// High-throughput GPU sampling and bitmask kernels for warpd (see warpd_sampler.h).
// Compiled WITHOUT --use_fast_math for exact IEEE-754 comparisons, -INFINITY, and FP64 std.
// Uses explicit uint16/uint32/uint4 IEEE-754 BF16 bit conversions so it builds cleanly with
// -D__CUDA_NO_BFLOAT16_CONVERSIONS__ on sm_120 (RTX 5090).
#include "warpd_sampler.h"

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

static constexpr int kBlockSize = 256;
static constexpr int kArgmaxMaxTotalBlocks = 512;
static constexpr int kArgmaxMaxChunks = 256;

static constexpr int kTopkMaxK = WARPD_SAMPLER_MAX_TOPK;
static constexpr int kTopkMaxTotalBlocks = 512;
static constexpr int kTopkMaxChunks = 128;

static constexpr uint16_t kBf16NegInf = 0xFF80u;
static constexpr uint32_t kBf16PairNegInf = 0xFF80FF80u;
static constexpr uint32_t kBf16NegInfLo = 0x0000FF80u;
static constexpr uint32_t kBf16NegInfHi = 0xFF800000u;

// Fixed device-side staging buffers (per-GPU context, ~400 KB total):
// avoids per-step cudaMalloc and keeps every launcher 100% CUDA Graph capturable.
__device__ float g_argmax_vals[kArgmaxMaxTotalBlocks];
__device__ int32_t g_argmax_ids[kArgmaxMaxTotalBlocks];

__device__ uint16_t g_topk_k16[kTopkMaxTotalBlocks * kTopkMaxK];
__device__ int32_t g_topk_ids[kTopkMaxTotalBlocks * kTopkMaxK];

__device__ int32_t g_sigma_cnt[kTopkMaxTotalBlocks];
__device__ double g_sigma_mean[kTopkMaxTotalBlocks];
__device__ double g_sigma_m2[kTopkMaxTotalBlocks];
__device__ float g_sigma_fmax[kTopkMaxTotalBlocks];

// ---------------------------------------------------------------------------------------------
// IEEE-754 BF16 bit helpers (zero implicit __nv_bfloat16 conversions)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float2 unpack_bf16_pair(uint32_t w) {
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
}

__device__ __forceinline__ bool bf16_bits_is_finite(uint16_t u) {
    return (u & 0x7F80u) != 0x7F80u;
}

// Monotonic bijective mapping from IEEE-754 BF16 to uint16_t:
//   NaN -> 0x0000 (strictly below -INFINITY = 0x007F)
//   -0.0 -> normalized to +0.0 (0x8000) for exact tie-breaking
//   all other finite / +-Inf preserve strict total numeric order.
__device__ __forceinline__ uint16_t bf16_to_ordered_u16(uint16_t u) {
    if ((u & 0x7FFFu) > 0x7F80u) return 0u;
    if (u == 0x8000u) u = 0x0000u;
    return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

__device__ __forceinline__ float ordered_u16_to_f32(uint16_t k16) {
    if (k16 == 0u) return neg_inf_f32();
    uint16_t raw = (k16 >= 0x8000u) ? static_cast<uint16_t>(k16 ^ 0x8000u) : static_cast<uint16_t>(~k16);
    return bf16_bits_to_f32(raw);
}

__device__ __forceinline__ bool is_better_argmax(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ bool is_better_topk(uint16_t ak, int32_t ai, uint16_t bk, int32_t bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return (ak > bk) || (ak == bk && ai < bi);
}

// ---------------------------------------------------------------------------------------------
// Warp / block primitives
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (is_better_argmax(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void block_argmax_256(
    float& val,
    int32_t& idx,
    float* sm_v,
    int32_t* sm_i) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    warp_argmax(val, idx);
    if (lane == 0) {
        sm_v[wid] = val;
        sm_i[wid] = idx;
    }
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? sm_v[lane] : neg_inf_f32();
        idx = (lane < 8) ? sm_i[lane] : INT_MAX;
        warp_argmax(val, idx);
    }
}

// Warp-aggregated shared-memory histogram increment to eliminate bank conflicts on uniform bins
// (e.g. grammar-masked -INFINITY spans). All 32 lanes must call this in lockstep.
__device__ __forceinline__ void hist_add_warp(unsigned int* sm_hist, uint32_t bin, bool active) {
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (!active) return;
    uint32_t peers = __match_any_sync(active_mask, bin);
    int leader = __ffs(static_cast<int>(peers)) - 1;
    if ((static_cast<int>(threadIdx.x) & 31) == leader) {
        atomicAdd(&sm_hist[bin], static_cast<unsigned int>(__popc(peers)));
    }
}

// Inclusive prefix sum across a 256-thread block (`sm_warp` needs 8 entries).
__device__ __forceinline__ uint32_t block_inclusive_scan_256(uint32_t val, uint32_t* sm_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    uint32_t x = val;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t y = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) x += y;
    }
    if (lane == 31) sm_warp[wid] = x;
    __syncthreads();
    if (wid == 0) {
        uint32_t w = (lane < 8) ? sm_warp[lane] : 0u;
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            uint32_t y = __shfl_up_sync(0xffffffffu, w, offset);
            if (lane >= offset) w += y;
        }
        if (lane < 8) sm_warp[lane] = w;
    }
    __syncthreads();
    if (wid > 0) x += sm_warp[wid - 1];
    return x;
}

// Chan's parallel online mean/M2 merge + finite max for exact FP64 top-n-sigma statistics.
__device__ __forceinline__ void chan_merge(
    int32_t& na, double& ma, double& m2a, float& fmaxa,
    int32_t nb, double mb, double m2b, float fmaxb) {
    if (nb == 0) return;
    if (na == 0) {
        na = nb;
        ma = mb;
        m2a = m2b;
        fmaxa = fmaxb;
        return;
    }
    int32_t n = na + nb;
    double delta = mb - ma;
    ma = ma + delta * (static_cast<double>(nb) / static_cast<double>(n));
    m2a = m2a + m2b + delta * delta * (static_cast<double>(na) * static_cast<double>(nb) / static_cast<double>(n));
    na = n;
    if (fmaxb > fmaxa) fmaxa = fmaxb;
}

__device__ __forceinline__ void warp_chan_reduce_down(int32_t& cnt, double& mean, double& m2, float& fmax) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t oc = __shfl_down_sync(0xffffffffu, cnt, offset);
        double om = __shfl_down_sync(0xffffffffu, mean, offset);
        double o2 = __shfl_down_sync(0xffffffffu, m2, offset);
        float of = __shfl_down_sync(0xffffffffu, fmax, offset);
        if (lane < offset) {
            chan_merge(cnt, mean, m2, fmax, oc, om, o2, of);
        }
    }
}

__device__ __forceinline__ void block_chan_reduce_256(
    int32_t& cnt, double& mean, double& m2, float& fmax,
    int32_t* sm_cnt, double* sm_mean, double* sm_m2, float* sm_fmax) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    warp_chan_reduce_down(cnt, mean, m2, fmax);
    if (lane == 0) {
        sm_cnt[wid] = cnt;
        sm_mean[wid] = mean;
        sm_m2[wid] = m2;
        sm_fmax[wid] = fmax;
    }
    __syncthreads();
    if (wid == 0) {
        cnt = (lane < 8) ? sm_cnt[lane] : 0;
        mean = (lane < 8) ? sm_mean[lane] : 0.0;
        m2 = (lane < 8) ? sm_m2[lane] : 0.0;
        fmax = (lane < 8) ? sm_fmax[lane] : neg_inf_f32();
        warp_chan_reduce_down(cnt, mean, m2, fmax);
    }
}

template <bool Enabled>
struct SigmaShared {
    char pad;
};

template <>
struct SigmaShared<true> {
    int32_t cnt[8];
    double mean[8];
    double m2[8];
    float fmax[8];
    float thresh;
};

// Per-thread shifted accumulator (zero inner-loop division, zero cancellation).
struct ThreadSigmaAcc {
    int32_t cnt;
    double x0;
    double dsum;
    double dsum2;
    float fmax;

    __device__ __forceinline__ void init() {
        cnt = 0;
        x0 = 0.0;
        dsum = 0.0;
        dsum2 = 0.0;
        fmax = neg_inf_f32();
    }

    __device__ __forceinline__ void add_bf16(uint16_t raw_bits) {
        if (!bf16_bits_is_finite(raw_bits)) return;
        float xf = bf16_bits_to_f32(raw_bits);
        double xd = static_cast<double>(xf);
        if (cnt == 0) {
            cnt = 1;
            x0 = xd;
            dsum = 0.0;
            dsum2 = 0.0;
            fmax = xf;
        } else {
            double d = xd - x0;
            cnt += 1;
            dsum += d;
            dsum2 += d * d;
            if (xf > fmax) fmax = xf;
        }
    }

    __device__ __forceinline__ void finalize(int32_t& out_cnt, double& out_mean, double& out_m2, float& out_fmax) const {
        out_cnt = cnt;
        if (cnt == 0) {
            out_mean = 0.0;
            out_m2 = 0.0;
            out_fmax = neg_inf_f32();
        } else {
            double inv_n = 1.0 / static_cast<double>(cnt);
            double dm = dsum * inv_n;
            out_mean = x0 + dm;
            double m2 = dsum2 - dsum * dm;
            out_m2 = (m2 > 0.0) ? m2 : 0.0;
            out_fmax = fmax;
        }
    }
};

// In-place bitonic sort of `n_pad` (power of 2, <= 128) entries in shared memory,
// ordered best-first under `is_better_topk` (value DESC, token id ASC).
__device__ __forceinline__ void bitonic_sort_topk(uint16_t* sm_k16, int32_t* sm_ids, int n_pad) {
    const int tid = threadIdx.x;
    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            if (tid < n_pad) {
                int partner = tid ^ stride;
                if (partner > tid) {
                    bool best_first = ((tid & size) == 0);
                    uint16_t ka = sm_k16[tid], kb = sm_k16[partner];
                    int32_t ia = sm_ids[tid], ib = sm_ids[partner];
                    bool a_beats_b = is_better_topk(ka, ia, kb, ib);
                    if (best_first ? !a_beats_b : a_beats_b) {
                        sm_k16[tid] = kb;
                        sm_ids[tid] = ib;
                        sm_k16[partner] = ka;
                        sm_ids[partner] = ia;
                    }
                }
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// 1. warpd_gpu_argmax_bf16 (2-stage block-reduce -> grid-reduce)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void argmax_update_pair(uint32_t w, int32_t idx0, float& best_v, int32_t& best_i) {
    float2 f = unpack_bf16_pair(w);
    if (is_better_argmax(f.x, idx0, best_v, best_i)) {
        best_v = f.x;
        best_i = idx0;
    }
    if (is_better_argmax(f.y, idx0 + 1, best_v, best_i)) {
        best_v = f.y;
        best_i = idx0 + 1;
    }
}

__global__ void argmax_stage1_u4_kernel(
    const uint4* __restrict__ logits,
    int32_t* __restrict__ direct_out_ids,
    int V8,
    int num_chunks,
    int chunk_u4) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    const int b = blockIdx.y;
    const int c = blockIdx.x;
    const int start = c * chunk_u4;
    const int end = (start + chunk_u4 < V8) ? (start + chunk_u4) : V8;
    const uint4* row = logits + static_cast<int64_t>(b) * V8;

    float best_v = neg_inf_f32();
    int32_t best_i = INT_MAX;

    for (int u = start + threadIdx.x; u < end; u += kBlockSize) {
        uint4 v = row[u];
        int32_t base = u << 3;
        argmax_update_pair(v.x, base, best_v, best_i);
        argmax_update_pair(v.y, base + 2, best_v, best_i);
        argmax_update_pair(v.z, base + 4, best_v, best_i);
        argmax_update_pair(v.w, base + 6, best_v, best_i);
    }

    block_argmax_256(best_v, best_i, sm_v, sm_i);
    if (threadIdx.x == 0) {
        if (num_chunks == 1) {
            direct_out_ids[b] = (best_i == INT_MAX) ? 0 : best_i;
        } else {
            int slot = b * num_chunks + c;
            g_argmax_vals[slot] = best_v;
            g_argmax_ids[slot] = best_i;
        }
    }
}

__global__ void argmax_stage1_scalar_kernel(
    const uint16_t* __restrict__ logits,
    int32_t* __restrict__ direct_out_ids,
    int V,
    int num_chunks,
    int chunk_elems) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    const int b = blockIdx.y;
    const int c = blockIdx.x;
    const int start = c * chunk_elems;
    const int end = (start + chunk_elems < V) ? (start + chunk_elems) : V;
    const uint16_t* row = logits + static_cast<int64_t>(b) * V;

    float best_v = neg_inf_f32();
    int32_t best_i = INT_MAX;

    for (int idx = start + threadIdx.x; idx < end; idx += kBlockSize) {
        float x = bf16_bits_to_f32(row[idx]);
        if (is_better_argmax(x, idx, best_v, best_i)) {
            best_v = x;
            best_i = idx;
        }
    }

    block_argmax_256(best_v, best_i, sm_v, sm_i);
    if (threadIdx.x == 0) {
        if (num_chunks == 1) {
            direct_out_ids[b] = (best_i == INT_MAX) ? 0 : best_i;
        } else {
            int slot = b * num_chunks + c;
            g_argmax_vals[slot] = best_v;
            g_argmax_ids[slot] = best_i;
        }
    }
}

__global__ void argmax_stage2_kernel(int32_t* __restrict__ out_ids, int num_chunks) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    const int b = blockIdx.x;
    const int base = b * num_chunks;
    const int tid = threadIdx.x;

    float best_v = neg_inf_f32();
    int32_t best_i = INT_MAX;
    if (tid < num_chunks) {
        best_v = g_argmax_vals[base + tid];
        best_i = g_argmax_ids[base + tid];
    }

    block_argmax_256(best_v, best_i, sm_v, sm_i);
    if (tid == 0) {
        out_ids[b] = (best_i == INT_MAX) ? 0 : best_i;
    }
}

// ---------------------------------------------------------------------------------------------
// 2. warpd_gpu_topk_bf16 (2-stage 8-bit BF16 radix-select + bitonic sort + optional top-n-sigma)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void find_radix_pivot_256(
    const unsigned int* sm_hist,
    uint32_t* sm_warp,
    uint32_t target,
    int32_t* sm_pivot_bin,
    uint32_t* sm_gt_out,
    uint32_t* sm_bin_cnt_out) {
    const int tid = threadIdx.x;
    const int bin = 255 - tid;
    const uint32_t h = sm_hist[bin];
    const uint32_t incl = block_inclusive_scan_256(h, sm_warp);
    const uint32_t excl = incl - h;

    if (tid == 255 && incl < target) {
        *sm_pivot_bin = -1;
        *sm_gt_out = incl;
        *sm_bin_cnt_out = 0u;
    }
    if (excl < target && incl >= target) {
        *sm_pivot_bin = bin;
        *sm_gt_out = excl;
        *sm_bin_cnt_out = h;
    }
    __syncthreads();
}

template <bool COMPUTE_SIGMA>
__global__ void topk_stage1_u4_kernel(
    const uint4* __restrict__ logits,
    float* __restrict__ direct_out_vals,
    int32_t* __restrict__ direct_out_ids,
    int V8,
    int K,
    int n_pad,
    int num_chunks,
    int chunk_u4,
    float top_n_sigma) {
    __shared__ unsigned int sm_hist[256];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint16_t sm_k16[kTopkMaxK];
    __shared__ int32_t sm_ids[kTopkMaxK];
    __shared__ int32_t sm_pivot_bin;
    __shared__ uint32_t sm_gt_hi;
    __shared__ uint32_t sm_bin_cnt;
    __shared__ int32_t sm_pivot16;
    __shared__ uint32_t sm_gt_full;
    __shared__ unsigned int sm_gt_write;
    __shared__ int32_t sm_eq_done;
    __shared__ SigmaShared<COMPUTE_SIGMA> sm_sig;

    if constexpr (!COMPUTE_SIGMA) {
        (void)top_n_sigma;
        (void)sm_sig;
    }

    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int c = blockIdx.x;
    const int start = c * chunk_u4;
    const int end = (start + chunk_u4 < V8) ? (start + chunk_u4) : V8;
    const uint4* row = logits + static_cast<int64_t>(b) * V8;

    ThreadSigmaAcc sigma_acc;
    if constexpr (COMPUTE_SIGMA) {
        sigma_acc.init();
    }

    // Pass 1: high-byte histogram (+ exact FP64 sigma stats if requested).
    sm_hist[tid] = 0u;
    __syncthreads();

    for (int base = start; base < end; base += kBlockSize) {
        int u = base + tid;
        bool in_bounds = (u < end);
        uint16_t raw[8];
        if (in_bounds) {
            uint4 v = row[u];
            raw[0] = static_cast<uint16_t>(v.x & 0xFFFFu);
            raw[1] = static_cast<uint16_t>(v.x >> 16);
            raw[2] = static_cast<uint16_t>(v.y & 0xFFFFu);
            raw[3] = static_cast<uint16_t>(v.y >> 16);
            raw[4] = static_cast<uint16_t>(v.z & 0xFFFFu);
            raw[5] = static_cast<uint16_t>(v.z >> 16);
            raw[6] = static_cast<uint16_t>(v.w & 0xFFFFu);
            raw[7] = static_cast<uint16_t>(v.w >> 16);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint32_t hi = 0u;
            if (in_bounds) {
                uint16_t k16 = bf16_to_ordered_u16(raw[e]);
                hi = static_cast<uint32_t>(k16 >> 8);
                if constexpr (COMPUTE_SIGMA) {
                    sigma_acc.add_bf16(raw[e]);
                }
            }
            hist_add_warp(sm_hist, hi, in_bounds);
        }
    }
    __syncthreads();

    find_radix_pivot_256(sm_hist, sm_warp, static_cast<uint32_t>(K), &sm_pivot_bin, &sm_gt_hi, &sm_bin_cnt);

    const int32_t hi_pivot = sm_pivot_bin;
    const uint32_t gt_hi = sm_gt_hi;
    const uint32_t hi_cnt = sm_bin_cnt;

    if (hi_pivot < 0) {
        if (tid == 0) {
            sm_pivot16 = -1;
            sm_gt_full = gt_hi;
        }
        __syncthreads();
    } else if (gt_hi + hi_cnt == static_cast<uint32_t>(K)) {
        if (tid == 0) {
            sm_pivot16 = (hi_pivot << 8) - 1;
            sm_gt_full = static_cast<uint32_t>(K);
        }
        __syncthreads();
    } else {
        // Pass 2: low-byte histogram for elements whose high byte equals hi_pivot.
        sm_hist[tid] = 0u;
        __syncthreads();

        for (int base = start; base < end; base += kBlockSize) {
            int u = base + tid;
            bool in_bounds = (u < end);
            uint16_t raw[8];
            if (in_bounds) {
                uint4 v = row[u];
                raw[0] = static_cast<uint16_t>(v.x & 0xFFFFu);
                raw[1] = static_cast<uint16_t>(v.x >> 16);
                raw[2] = static_cast<uint16_t>(v.y & 0xFFFFu);
                raw[3] = static_cast<uint16_t>(v.y >> 16);
                raw[4] = static_cast<uint16_t>(v.z & 0xFFFFu);
                raw[5] = static_cast<uint16_t>(v.z >> 16);
                raw[6] = static_cast<uint16_t>(v.w & 0xFFFFu);
                raw[7] = static_cast<uint16_t>(v.w >> 16);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t lo = 0u;
                bool match = false;
                if (in_bounds) {
                    uint16_t k16 = bf16_to_ordered_u16(raw[e]);
                    if (static_cast<int32_t>(k16 >> 8) == hi_pivot) {
                        match = true;
                        lo = static_cast<uint32_t>(k16 & 0xFFu);
                    }
                }
                hist_add_warp(sm_hist, lo, match);
            }
        }
        __syncthreads();

        uint32_t target2 = static_cast<uint32_t>(K) - gt_hi;
        find_radix_pivot_256(sm_hist, sm_warp, target2, &sm_pivot_bin, &sm_gt_full, &sm_bin_cnt);
        if (tid == 0) {
            int32_t lo_pivot = sm_pivot_bin;
            sm_pivot16 = (hi_pivot << 8) | lo_pivot;
            sm_gt_full = gt_hi + sm_gt_full;
        }
        __syncthreads();
    }

    // Pass 3: exact gather with deterministic smallest-index tie breaking for k16 == pivot16.
    const int32_t pivot16 = sm_pivot16;
    const uint32_t gt_full = sm_gt_full;
    const int32_t need_eq = (pivot16 < 0 || gt_full >= static_cast<uint32_t>(K))
        ? 0
        : (K - static_cast<int32_t>(gt_full));

    if (tid < n_pad) {
        sm_k16[tid] = 0u;
        sm_ids[tid] = -1;
    }
    if (tid == 0) {
        sm_gt_write = 0u;
        sm_eq_done = 0;
    }
    __syncthreads();

    for (int base = start; base < end; base += kBlockSize) {
        int u = base + tid;
        bool in_bounds = (u < end);
        uint16_t ks[8];
        uint32_t eq_mask = 0u;

        if (in_bounds) {
            uint4 v = row[u];
            uint16_t raw[8] = {
                static_cast<uint16_t>(v.x & 0xFFFFu), static_cast<uint16_t>(v.x >> 16),
                static_cast<uint16_t>(v.y & 0xFFFFu), static_cast<uint16_t>(v.y >> 16),
                static_cast<uint16_t>(v.z & 0xFFFFu), static_cast<uint16_t>(v.z >> 16),
                static_cast<uint16_t>(v.w & 0xFFFFu), static_cast<uint16_t>(v.w >> 16),
            };
            int32_t tok0 = u << 3;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint16_t k16 = bf16_to_ordered_u16(raw[e]);
                ks[e] = k16;
                if (pivot16 < 0 || static_cast<int32_t>(k16) > pivot16) {
                    unsigned int pos = atomicAdd(&sm_gt_write, 1u);
                    sm_k16[pos] = k16;
                    sm_ids[pos] = tok0 + e;
                } else if (static_cast<int32_t>(k16) == pivot16) {
                    eq_mask |= (1u << e);
                }
            }
        }

        int32_t cur_eq = sm_eq_done;
        if (cur_eq < need_eq) {
            if (__syncthreads_or(eq_mask != 0u)) {
                uint32_t cnt_eq = static_cast<uint32_t>(__popc(eq_mask));
                uint32_t incl = block_inclusive_scan_256(cnt_eq, sm_warp);
                uint32_t excl = incl - cnt_eq;
                if (eq_mask != 0u) {
                    uint32_t slot = static_cast<uint32_t>(cur_eq) + excl;
                    int32_t tok0 = u << 3;
                    uint32_t m = eq_mask;
                    while (m != 0u && slot < static_cast<uint32_t>(need_eq)) {
                        int e = __ffs(static_cast<int>(m)) - 1;
                        m &= m - 1u;
                        uint32_t dst = gt_full + slot;
                        sm_k16[dst] = ks[e];
                        sm_ids[dst] = tok0 + e;
                        slot += 1u;
                    }
                }
                if (tid == 255) {
                    sm_eq_done = cur_eq + static_cast<int32_t>(incl);
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // Sort block top-K by (k16 DESC, id ASC) so Stage 2 preserves strict global id order on ties.
    bitonic_sort_topk(sm_k16, sm_ids, n_pad);

    if constexpr (COMPUTE_SIGMA) {
        int32_t tc;
        double tm, tm2;
        float tfmax;
        sigma_acc.finalize(tc, tm, tm2, tfmax);
        block_chan_reduce_256(tc, tm, tm2, tfmax, sm_sig.cnt, sm_sig.mean, sm_sig.m2, sm_sig.fmax);
        if (tid == 0) {
            if (num_chunks == 1) {
                float thresh = neg_inf_f32();
                if (tc > 0) {
                    float std_val = static_cast<float>(::sqrt(tm2 / static_cast<double>(tc)));
                    if (std_val > 1e-6f) {
                        thresh = tfmax - top_n_sigma * std_val;
                    }
                }
                sm_sig.thresh = thresh;
            } else {
                int slot = b * num_chunks + c;
                g_sigma_cnt[slot] = tc;
                g_sigma_mean[slot] = tm;
                g_sigma_m2[slot] = tm2;
                g_sigma_fmax[slot] = tfmax;
            }
        }
        if (num_chunks == 1) __syncthreads();
    }

    if (tid < K) {
        if (num_chunks == 1) {
            int32_t id = sm_ids[tid];
            float val = (id >= 0) ? ordered_u16_to_f32(sm_k16[tid]) : neg_inf_f32();
            if constexpr (COMPUTE_SIGMA) {
                if (val < sm_sig.thresh) val = neg_inf_f32();
            }
            direct_out_vals[b * K + tid] = val;
            direct_out_ids[b * K + tid] = id;
        } else {
            int base_out = (b * num_chunks + c) * K;
            g_topk_k16[base_out + tid] = sm_k16[tid];
            g_topk_ids[base_out + tid] = sm_ids[tid];
        }
    }
}

template <bool COMPUTE_SIGMA>
__global__ void topk_stage1_scalar_kernel(
    const uint16_t* __restrict__ logits,
    float* __restrict__ direct_out_vals,
    int32_t* __restrict__ direct_out_ids,
    int V,
    int K,
    int n_pad,
    int num_chunks,
    int chunk_elems,
    float top_n_sigma) {
    __shared__ unsigned int sm_hist[256];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint16_t sm_k16[kTopkMaxK];
    __shared__ int32_t sm_ids[kTopkMaxK];
    __shared__ int32_t sm_pivot_bin;
    __shared__ uint32_t sm_gt_hi;
    __shared__ uint32_t sm_bin_cnt;
    __shared__ int32_t sm_pivot16;
    __shared__ uint32_t sm_gt_full;
    __shared__ unsigned int sm_gt_write;
    __shared__ int32_t sm_eq_done;
    __shared__ SigmaShared<COMPUTE_SIGMA> sm_sig;

    if constexpr (!COMPUTE_SIGMA) {
        (void)top_n_sigma;
        (void)sm_sig;
    }

    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int c = blockIdx.x;
    const int start = c * chunk_elems;
    const int end = (start + chunk_elems < V) ? (start + chunk_elems) : V;
    const uint16_t* row = logits + static_cast<int64_t>(b) * V;

    ThreadSigmaAcc sigma_acc;
    if constexpr (COMPUTE_SIGMA) {
        sigma_acc.init();
    }

    // Pass 1: high byte
    sm_hist[tid] = 0u;
    __syncthreads();

    for (int base = start; base < end; base += kBlockSize) {
        int idx = base + tid;
        bool in_bounds = (idx < end);
        uint32_t hi = 0u;
        if (in_bounds) {
            uint16_t raw = row[idx];
            uint16_t k16 = bf16_to_ordered_u16(raw);
            hi = static_cast<uint32_t>(k16 >> 8);
            if constexpr (COMPUTE_SIGMA) {
                sigma_acc.add_bf16(raw);
            }
        }
        hist_add_warp(sm_hist, hi, in_bounds);
    }
    __syncthreads();

    find_radix_pivot_256(sm_hist, sm_warp, static_cast<uint32_t>(K), &sm_pivot_bin, &sm_gt_hi, &sm_bin_cnt);

    const int32_t hi_pivot = sm_pivot_bin;
    const uint32_t gt_hi = sm_gt_hi;
    const uint32_t hi_cnt = sm_bin_cnt;

    if (hi_pivot < 0) {
        if (tid == 0) {
            sm_pivot16 = -1;
            sm_gt_full = gt_hi;
        }
        __syncthreads();
    } else if (gt_hi + hi_cnt == static_cast<uint32_t>(K)) {
        if (tid == 0) {
            sm_pivot16 = (hi_pivot << 8) - 1;
            sm_gt_full = static_cast<uint32_t>(K);
        }
        __syncthreads();
    } else {
        // Pass 2: low byte
        sm_hist[tid] = 0u;
        __syncthreads();

        for (int base = start; base < end; base += kBlockSize) {
            int idx = base + tid;
            bool in_bounds = (idx < end);
            uint32_t lo = 0u;
            bool match = false;
            if (in_bounds) {
                uint16_t k16 = bf16_to_ordered_u16(row[idx]);
                if (static_cast<int32_t>(k16 >> 8) == hi_pivot) {
                    match = true;
                    lo = static_cast<uint32_t>(k16 & 0xFFu);
                }
            }
            hist_add_warp(sm_hist, lo, match);
        }
        __syncthreads();

        uint32_t target2 = static_cast<uint32_t>(K) - gt_hi;
        find_radix_pivot_256(sm_hist, sm_warp, target2, &sm_pivot_bin, &sm_gt_full, &sm_bin_cnt);
        if (tid == 0) {
            int32_t lo_pivot = sm_pivot_bin;
            sm_pivot16 = (hi_pivot << 8) | lo_pivot;
            sm_gt_full = gt_hi + sm_gt_full;
        }
        __syncthreads();
    }

    // Pass 3: gather
    const int32_t pivot16 = sm_pivot16;
    const uint32_t gt_full = sm_gt_full;
    const int32_t need_eq = (pivot16 < 0 || gt_full >= static_cast<uint32_t>(K))
        ? 0
        : (K - static_cast<int32_t>(gt_full));

    if (tid < n_pad) {
        sm_k16[tid] = 0u;
        sm_ids[tid] = -1;
    }
    if (tid == 0) {
        sm_gt_write = 0u;
        sm_eq_done = 0;
    }
    __syncthreads();

    for (int base = start; base < end; base += kBlockSize) {
        int idx = base + tid;
        bool in_bounds = (idx < end);
        uint16_t k16 = 0u;
        bool is_eq = false;
        if (in_bounds) {
            k16 = bf16_to_ordered_u16(row[idx]);
            if (pivot16 < 0 || static_cast<int32_t>(k16) > pivot16) {
                unsigned int pos = atomicAdd(&sm_gt_write, 1u);
                sm_k16[pos] = k16;
                sm_ids[pos] = idx;
            } else if (static_cast<int32_t>(k16) == pivot16) {
                is_eq = true;
            }
        }
        int32_t cur_eq = sm_eq_done;
        if (cur_eq < need_eq) {
            if (__syncthreads_or(is_eq)) {
                uint32_t c_eq = is_eq ? 1u : 0u;
                uint32_t incl = block_inclusive_scan_256(c_eq, sm_warp);
                uint32_t excl = incl - c_eq;
                if (is_eq) {
                    uint32_t slot = static_cast<uint32_t>(cur_eq) + excl;
                    if (slot < static_cast<uint32_t>(need_eq)) {
                        uint32_t dst = gt_full + slot;
                        sm_k16[dst] = k16;
                        sm_ids[dst] = idx;
                    }
                }
                if (tid == 255) {
                    sm_eq_done = cur_eq + static_cast<int32_t>(incl);
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();

    bitonic_sort_topk(sm_k16, sm_ids, n_pad);

    if constexpr (COMPUTE_SIGMA) {
        int32_t tc;
        double tm, tm2;
        float tfmax;
        sigma_acc.finalize(tc, tm, tm2, tfmax);
        block_chan_reduce_256(tc, tm, tm2, tfmax, sm_sig.cnt, sm_sig.mean, sm_sig.m2, sm_sig.fmax);
        if (tid == 0) {
            if (num_chunks == 1) {
                float thresh = neg_inf_f32();
                if (tc > 0) {
                    float std_val = static_cast<float>(::sqrt(tm2 / static_cast<double>(tc)));
                    if (std_val > 1e-6f) {
                        thresh = tfmax - top_n_sigma * std_val;
                    }
                }
                sm_sig.thresh = thresh;
            } else {
                int slot = b * num_chunks + c;
                g_sigma_cnt[slot] = tc;
                g_sigma_mean[slot] = tm;
                g_sigma_m2[slot] = tm2;
                g_sigma_fmax[slot] = tfmax;
            }
        }
        if (num_chunks == 1) __syncthreads();
    }

    if (tid < K) {
        if (num_chunks == 1) {
            int32_t id = sm_ids[tid];
            float val = (id >= 0) ? ordered_u16_to_f32(sm_k16[tid]) : neg_inf_f32();
            if constexpr (COMPUTE_SIGMA) {
                if (val < sm_sig.thresh) val = neg_inf_f32();
            }
            direct_out_vals[b * K + tid] = val;
            direct_out_ids[b * K + tid] = id;
        } else {
            int base_out = (b * num_chunks + c) * K;
            g_topk_k16[base_out + tid] = sm_k16[tid];
            g_topk_ids[base_out + tid] = sm_ids[tid];
        }
    }
}

template <bool COMPUTE_SIGMA>
__global__ void topk_stage2_kernel(
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int K,
    int n_pad,
    int num_chunks,
    float top_n_sigma) {
    __shared__ unsigned int sm_hist[256];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint16_t sm_k16[kTopkMaxK];
    __shared__ int32_t sm_ids[kTopkMaxK];
    __shared__ int32_t sm_pivot_bin;
    __shared__ uint32_t sm_gt_hi;
    __shared__ uint32_t sm_bin_cnt;
    __shared__ int32_t sm_pivot16;
    __shared__ uint32_t sm_gt_full;
    __shared__ unsigned int sm_gt_write;
    __shared__ int32_t sm_eq_done;
    __shared__ SigmaShared<COMPUTE_SIGMA> sm_sig;

    if constexpr (!COMPUTE_SIGMA) {
        (void)top_n_sigma;
        (void)sm_sig;
    }

    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const int M = num_chunks * K;
    const int row_base = b * M;

    // Pass 1: high byte over the M = num_chunks * K stage-1 candidates.
    sm_hist[tid] = 0u;
    __syncthreads();

    for (int base = 0; base < M; base += kBlockSize) {
        int p = base + tid;
        bool valid = (p < M) && (g_topk_ids[row_base + p] >= 0);
        uint32_t hi = valid ? static_cast<uint32_t>(g_topk_k16[row_base + p] >> 8) : 0u;
        hist_add_warp(sm_hist, hi, valid);
    }
    __syncthreads();

    find_radix_pivot_256(sm_hist, sm_warp, static_cast<uint32_t>(K), &sm_pivot_bin, &sm_gt_hi, &sm_bin_cnt);

    const int32_t hi_pivot = sm_pivot_bin;
    const uint32_t gt_hi = sm_gt_hi;
    const uint32_t hi_cnt = sm_bin_cnt;

    if (hi_pivot < 0) {
        if (tid == 0) {
            sm_pivot16 = -1;
            sm_gt_full = gt_hi;
        }
        __syncthreads();
    } else if (gt_hi + hi_cnt == static_cast<uint32_t>(K)) {
        if (tid == 0) {
            sm_pivot16 = (hi_pivot << 8) - 1;
            sm_gt_full = static_cast<uint32_t>(K);
        }
        __syncthreads();
    } else {
        // Pass 2: low byte
        sm_hist[tid] = 0u;
        __syncthreads();

        for (int base = 0; base < M; base += kBlockSize) {
            int p = base + tid;
            bool valid = (p < M) && (g_topk_ids[row_base + p] >= 0);
            uint32_t lo = 0u;
            bool match = false;
            if (valid) {
                uint16_t k16 = g_topk_k16[row_base + p];
                if (static_cast<int32_t>(k16 >> 8) == hi_pivot) {
                    match = true;
                    lo = static_cast<uint32_t>(k16 & 0xFFu);
                }
            }
            hist_add_warp(sm_hist, lo, match);
        }
        __syncthreads();

        uint32_t target2 = static_cast<uint32_t>(K) - gt_hi;
        find_radix_pivot_256(sm_hist, sm_warp, target2, &sm_pivot_bin, &sm_gt_full, &sm_bin_cnt);
        if (tid == 0) {
            int32_t lo_pivot = sm_pivot_bin;
            sm_pivot16 = (hi_pivot << 8) | lo_pivot;
            sm_gt_full = gt_hi + sm_gt_full;
        }
        __syncthreads();
    }

    // Pass 3: gather in flat chunk-major order (strictly increasing global token id on equal keys).
    const int32_t pivot16 = sm_pivot16;
    const uint32_t gt_full = sm_gt_full;
    const int32_t need_eq = (pivot16 < 0 || gt_full >= static_cast<uint32_t>(K))
        ? 0
        : (K - static_cast<int32_t>(gt_full));

    if (tid < n_pad) {
        sm_k16[tid] = 0u;
        sm_ids[tid] = -1;
    }
    if (tid == 0) {
        sm_gt_write = 0u;
        sm_eq_done = 0;
    }
    __syncthreads();

    for (int base = 0; base < M; base += kBlockSize) {
        int p = base + tid;
        bool valid = (p < M) && (g_topk_ids[row_base + p] >= 0);
        uint16_t k16 = 0u;
        int32_t id = -1;
        bool is_eq = false;
        if (valid) {
            k16 = g_topk_k16[row_base + p];
            id = g_topk_ids[row_base + p];
            if (pivot16 < 0 || static_cast<int32_t>(k16) > pivot16) {
                unsigned int pos = atomicAdd(&sm_gt_write, 1u);
                sm_k16[pos] = k16;
                sm_ids[pos] = id;
            } else if (static_cast<int32_t>(k16) == pivot16) {
                is_eq = true;
            }
        }
        int32_t cur_eq = sm_eq_done;
        if (cur_eq < need_eq) {
            if (__syncthreads_or(is_eq)) {
                uint32_t c_eq = is_eq ? 1u : 0u;
                uint32_t incl = block_inclusive_scan_256(c_eq, sm_warp);
                uint32_t excl = incl - c_eq;
                if (is_eq) {
                    uint32_t slot = static_cast<uint32_t>(cur_eq) + excl;
                    if (slot < static_cast<uint32_t>(need_eq)) {
                        uint32_t dst = gt_full + slot;
                        sm_k16[dst] = k16;
                        sm_ids[dst] = id;
                    }
                }
                if (tid == 255) {
                    sm_eq_done = cur_eq + static_cast<int32_t>(incl);
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();

    bitonic_sort_topk(sm_k16, sm_ids, n_pad);

    if constexpr (COMPUTE_SIGMA) {
        int32_t tc = 0;
        double tm = 0.0, tm2 = 0.0;
        float tfmax = neg_inf_f32();
        if (tid < num_chunks) {
            int s = b * num_chunks + tid;
            tc = g_sigma_cnt[s];
            tm = g_sigma_mean[s];
            tm2 = g_sigma_m2[s];
            tfmax = g_sigma_fmax[s];
        }
        block_chan_reduce_256(tc, tm, tm2, tfmax, sm_sig.cnt, sm_sig.mean, sm_sig.m2, sm_sig.fmax);
        if (tid == 0) {
            float thresh = neg_inf_f32();
            if (tc > 0) {
                float std_val = static_cast<float>(::sqrt(tm2 / static_cast<double>(tc)));
                if (std_val > 1e-6f) {
                    thresh = tfmax - top_n_sigma * std_val;
                }
            }
            sm_sig.thresh = thresh;
        }
        __syncthreads();
    }

    if (tid < K) {
        int32_t id = sm_ids[tid];
        float val = (id >= 0) ? ordered_u16_to_f32(sm_k16[tid]) : neg_inf_f32();
        if constexpr (COMPUTE_SIGMA) {
            if (val < sm_sig.thresh) val = neg_inf_f32();
        }
        out_vals[b * K + tid] = val;
        out_ids[b * K + tid] = id;
    }
}

// ---------------------------------------------------------------------------------------------
// 3. warpd_gpu_apply_bitmask_bf16 (vectorized uint4 8-token mask)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t mask_bf16_pair(uint32_t p, uint32_t m2) {
    if ((m2 & 1u) == 0u) p = (p & 0xFFFF0000u) | kBf16NegInfLo;
    if ((m2 & 2u) == 0u) p = (p & 0x0000FFFFu) | kBf16NegInfHi;
    return p;
}

__global__ void apply_bitmask_u4_kernel(
    uint4* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    int V8,
    int bitmask_stride_u32) {
    const int b = blockIdx.y;
    const int col_u4 = blockIdx.x * kBlockSize + threadIdx.x;
    if (col_u4 >= V8) return;

    const int tok0 = col_u4 << 3;
    const int word_idx = tok0 >> 5;
    const uint32_t m8 = (word_idx < bitmask_stride_u32)
        ? ((bitmask[static_cast<int64_t>(b) * bitmask_stride_u32 + word_idx] >> (tok0 & 31)) & 0xFFu)
        : 0u;

    if (m8 == 0xFFu) return;

    uint4* dst = logits + static_cast<int64_t>(b) * V8 + col_u4;
    if (m8 == 0x00u) {
        *dst = make_uint4(kBf16PairNegInf, kBf16PairNegInf, kBf16PairNegInf, kBf16PairNegInf);
        return;
    }

    uint4 v = *dst;
    v.x = mask_bf16_pair(v.x, m8 & 3u);
    v.y = mask_bf16_pair(v.y, (m8 >> 2) & 3u);
    v.z = mask_bf16_pair(v.z, (m8 >> 4) & 3u);
    v.w = mask_bf16_pair(v.w, (m8 >> 6) & 3u);
    *dst = v;
}

__global__ void apply_bitmask_scalar_kernel(
    uint16_t* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    int V,
    int bitmask_stride_u32) {
    const int b = blockIdx.y;
    const int tok = blockIdx.x * kBlockSize + threadIdx.x;
    if (tok >= V) return;

    const int word_idx = tok >> 5;
    const bool allowed = (word_idx < bitmask_stride_u32) &&
        (((bitmask[static_cast<int64_t>(b) * bitmask_stride_u32 + word_idx] >> (tok & 31)) & 1u) != 0u);
    if (!allowed) {
        logits[static_cast<int64_t>(b) * V + tok] = kBf16NegInf;
    }
}

inline int next_pow2_clamped(int k) {
    if (k <= 32) return 32;
    if (k <= 64) return 64;
    return 128;
}

template <bool COMPUTE_SIGMA>
void launch_topk_impl(
    const void* logits_bf16,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    float top_n_sigma,
    cudaStream_t stream) {
    const int n_pad = next_pow2_clamped(K);
    const bool aligned_u4 = ((V & 7) == 0) && ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u);
    const int V8 = V >> 3;

    for (int b0 = 0; b0 < B; b0 += 64) {
        const int b_chunk = (B - b0 < 64) ? (B - b0) : 64;
        const int max_chunks_by_scratch = kTopkMaxTotalBlocks / b_chunk;
        const int max_chunks_by_k = (K > 64) ? 64 : kTopkMaxChunks;

        int num_chunks = 1;
        if (V > 2048) {
            int target = 256 / b_chunk;
            if (target < 1) target = 1;
            int by_v = V / 2048;
            if (by_v < 1) by_v = 1;
            num_chunks = target;
            if (num_chunks > max_chunks_by_scratch) num_chunks = max_chunks_by_scratch;
            if (num_chunks > max_chunks_by_k) num_chunks = max_chunks_by_k;
            if (num_chunks > by_v) num_chunks = by_v;
            if (num_chunks < 1) num_chunks = 1;
        }

        const uint8_t* logits_ptr = static_cast<const uint8_t*>(logits_bf16) + static_cast<int64_t>(b0) * V * 2;
        float* vals_ptr = out_vals + static_cast<int64_t>(b0) * K;
        int32_t* ids_ptr = out_ids + static_cast<int64_t>(b0) * K;

        dim3 grid1(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(b_chunk));
        if (aligned_u4) {
            int chunk_u4 = (V8 + num_chunks - 1) / num_chunks;
            topk_stage1_u4_kernel<COMPUTE_SIGMA><<<grid1, kBlockSize, 0, stream>>>(
                reinterpret_cast<const uint4*>(logits_ptr),
                vals_ptr,
                ids_ptr,
                V8,
                K,
                n_pad,
                num_chunks,
                chunk_u4,
                top_n_sigma);
        } else {
            int chunk_elems = (V + num_chunks - 1) / num_chunks;
            topk_stage1_scalar_kernel<COMPUTE_SIGMA><<<grid1, kBlockSize, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(logits_ptr),
                vals_ptr,
                ids_ptr,
                V,
                K,
                n_pad,
                num_chunks,
                chunk_elems,
                top_n_sigma);
        }

        if (num_chunks > 1) {
            topk_stage2_kernel<COMPUTE_SIGMA><<<static_cast<unsigned int>(b_chunk), kBlockSize, 0, stream>>>(
                vals_ptr,
                ids_ptr,
                K,
                n_pad,
                num_chunks,
                top_n_sigma);
        }
    }
}

}  // namespace

extern "C" {

void warpd_gpu_argmax_bf16(
    const void* logits_bf16,
    int32_t* out_ids,
    int B,
    int V,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0 || logits_bf16 == nullptr || out_ids == nullptr) return;

    const bool aligned_u4 = ((V & 7) == 0) && ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u);
    const int V8 = V >> 3;

    for (int b0 = 0; b0 < B; b0 += 64) {
        const int b_chunk = (B - b0 < 64) ? (B - b0) : 64;
        const int max_chunks_by_scratch = kArgmaxMaxTotalBlocks / b_chunk;

        int num_chunks = 1;
        if (V > 2048) {
            int target = 256 / b_chunk;
            if (target < 1) target = 1;
            int by_v = V / 2048;
            if (by_v < 1) by_v = 1;
            num_chunks = target;
            if (num_chunks > max_chunks_by_scratch) num_chunks = max_chunks_by_scratch;
            if (num_chunks > kArgmaxMaxChunks) num_chunks = kArgmaxMaxChunks;
            if (num_chunks > by_v) num_chunks = by_v;
            if (num_chunks < 1) num_chunks = 1;
        }

        const uint8_t* logits_ptr = static_cast<const uint8_t*>(logits_bf16) + static_cast<int64_t>(b0) * V * 2;
        int32_t* ids_ptr = out_ids + b0;

        dim3 grid1(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(b_chunk));
        if (aligned_u4) {
            int chunk_u4 = (V8 + num_chunks - 1) / num_chunks;
            argmax_stage1_u4_kernel<<<grid1, kBlockSize, 0, stream>>>(
                reinterpret_cast<const uint4*>(logits_ptr),
                ids_ptr,
                V8,
                num_chunks,
                chunk_u4);
        } else {
            int chunk_elems = (V + num_chunks - 1) / num_chunks;
            argmax_stage1_scalar_kernel<<<grid1, kBlockSize, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(logits_ptr),
                ids_ptr,
                V,
                num_chunks,
                chunk_elems);
        }

        if (num_chunks > 1) {
            argmax_stage2_kernel<<<static_cast<unsigned int>(b_chunk), kBlockSize, 0, stream>>>(
                ids_ptr,
                num_chunks);
        }
    }
}

void warpd_gpu_topk_bf16(
    const void* logits_bf16,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    float top_n_sigma,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0 || K <= 0 || logits_bf16 == nullptr || out_vals == nullptr || out_ids == nullptr) return;
    if (K > kTopkMaxK) K = kTopkMaxK;

    if (top_n_sigma > 0.0f) {
        launch_topk_impl<true>(logits_bf16, out_vals, out_ids, B, V, K, top_n_sigma, stream);
    } else {
        launch_topk_impl<false>(logits_bf16, out_vals, out_ids, B, V, K, top_n_sigma, stream);
    }
}

void warpd_gpu_apply_bitmask_bf16(
    void* logits_bf16,
    const uint32_t* bitmask,
    int B,
    int V,
    int bitmask_stride_u32,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0 || logits_bf16 == nullptr || bitmask == nullptr || bitmask_stride_u32 < 0) return;

    const bool aligned_u4 = ((V & 7) == 0) && ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u);
    if (aligned_u4) {
        const int V8 = V >> 3;
        dim3 grid(static_cast<unsigned int>((V8 + kBlockSize - 1) / kBlockSize), static_cast<unsigned int>(B));
        apply_bitmask_u4_kernel<<<grid, kBlockSize, 0, stream>>>(
            reinterpret_cast<uint4*>(logits_bf16),
            bitmask,
            V8,
            bitmask_stride_u32);
    } else {
        dim3 grid(static_cast<unsigned int>((V + kBlockSize - 1) / kBlockSize), static_cast<unsigned int>(B));
        apply_bitmask_scalar_kernel<<<grid, kBlockSize, 0, stream>>>(
            reinterpret_cast<uint16_t*>(logits_bf16),
            bitmask,
            V,
            bitmask_stride_u32);
    }
}

}  // extern "C"
