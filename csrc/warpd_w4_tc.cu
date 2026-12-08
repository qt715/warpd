#include "warpd_w4_tc.h"

#include <cuda_bf16.h>
#include <stddef.h>

namespace {

using bf16 = __nv_bfloat16;

// The integer grid [0,15] is exactly representable in the mantissa of a
// BF16 number in [128,143]. Subtracting 136 gives two signed nibbles at once,
// without any scalar integer-to-float conversions.
__device__ __forceinline__ uint32_t signed_pair(uint32_t byte) {
    const uint32_t biased = 0x43004300u | (byte & 15u) | ((byte & 0xf0u) << 12);
    uint32_t q;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(q) : "r"(biased), "r"(0x43084308u));
    return q;
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t q, uint32_t sc) {
    uint32_t v;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(v) : "r"(q), "r"(sc));
    return v;
}

__device__ __forceinline__ uint32_t duplicate_scale(bf16 s) {
    const uint32_t bits = __bfloat16_as_ushort(s);
    return bits | (bits << 16);
}

template <bool Scale>
__device__ __forceinline__ uint4 expand_word(uint32_t word, uint32_t scale) {
    uint4 v = make_uint4(signed_pair(word), signed_pair(word >> 8),
                         signed_pair(word >> 16), signed_pair(word >> 24));
    if constexpr (Scale) {
        v.x = scale_pair(v.x, scale);
        v.y = scale_pair(v.y, scale);
        v.z = scale_pair(v.z, scale);
        v.w = scale_pair(v.w, scale);
    }
    return v;
}

// Accumulator operands follow the m16n8k16 mapping: lane/4 is the low row,
// 2*(lane%4) the first column; elements 2 and 3 are on row+8.
struct Acc {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
};

__device__ __forceinline__ void mma(Acc& c, uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.a), "+f"(c.b), "+f"(c.c), "+f"(c.d)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld4(const void* p) {
    uint4 r;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    return r;
}

__device__ __forceinline__ uint2 ld2(const void* p) {
    uint2 r;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

__device__ __forceinline__ void copy16(void* dest, const void* src, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dest));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void copy_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void copy_wait() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// A vector holds eight consecutive BF16 values, two per 32-bit word. Dot
// products accumulate in FP32, not BF16, and group scales are applied once
// per 32-weight chunk rather than rounding each scaled weight to BF16.
__device__ __forceinline__ float dot_word(uint32_t w, uint4 x) {
    const uint4 q = expand_word<false>(w, 0);
    const float p0 = fmaf(__uint_as_float(q.x << 16), __uint_as_float(x.x << 16),
                         __uint_as_float(q.x & 0xffff0000u) * __uint_as_float(x.x & 0xffff0000u));
    const float p1 = fmaf(__uint_as_float(q.y << 16), __uint_as_float(x.y << 16),
                         __uint_as_float(q.y & 0xffff0000u) * __uint_as_float(x.y & 0xffff0000u));
    const float p2 = fmaf(__uint_as_float(q.z << 16), __uint_as_float(x.z << 16),
                         __uint_as_float(q.z & 0xffff0000u) * __uint_as_float(x.z & 0xffff0000u));
    const float p3 = fmaf(__uint_as_float(q.w << 16), __uint_as_float(x.w << 16),
                         __uint_as_float(q.w & 0xffff0000u) * __uint_as_float(x.w & 0xffff0000u));
    return (p0 + p1) + (p2 + p3);
}

// Eight lanes per output: two adjacent 128-element groups (128B of packed
// weights) are read by one subgroup every iteration. Two warps/CTA give
// enough independent CTAs to fill the 5090 even for the narrow down-proj.
__global__ void __launch_bounds__(64) gemv(const bf16* __restrict__ x,
    const uint8_t* __restrict__ w, const bf16* __restrict__ s, bf16* __restrict__ y,
    int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 3);
    if (n >= N) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + size_t(n) * (K / 2));
    const bf16* sr = s + size_t(n) * (K / 128);
    const uint4* xr = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int j = lane & 7; j < K / 32; j += 8) {
        const uint4 q = wr[j];
        const float scale = __bfloat162float(sr[j / 4]);
        const float p0 = dot_word(q.x, xr[4*j]);
        const float p1 = dot_word(q.y, xr[4*j+1]);
        const float p2 = dot_word(q.z, xr[4*j+2]);
        const float p3 = dot_word(q.w, xr[4*j+3]);
        acc = fmaf((p0 + p1) + (p2 + p3), scale, acc);
    }
    const unsigned mask = 0xffu << (lane & ~7);
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) acc += __shfl_down_sync(mask, acc, d, 8);
    if (!(lane & 7)) y[n] = __float2bfloat16(acc);
}

// Split K within the CTA, not across CTAs. One 16x8 MMA tile per block
// supplies 320 CTAs even at N=2560. Each warp visits entire scale groups,
// MMA-ing the exactly representable integer weights then scaling the FP32
// result. This matches the unrounded-weight decode path (M <= 16).
template <int MaxM>
__global__ void __launch_bounds__(128) gemm_small(const bf16* __restrict__ x,
    const uint8_t* __restrict__ w, const bf16* __restrict__ s, bf16* __restrict__ y,
    int M, int N, int K) {
    constexpr int WP = 4, BK = 128, LD = BK + 8;
    __shared__ __align__(16) bf16 a[WP][MaxM][LD];
    __shared__ __align__(16) bf16 b[WP][8][LD];
    __shared__ Acc sums[WP][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8;
    const int ng = K / 128;
    const int out_col = (lane & 3) * 2;
    Acc total;
    for (int g = warp; g < ng; g += WP) {
        // Rows outside actual M are zero-filled into the 16-row MMA tile.
        #pragma unroll
        for (int j = lane; j < MaxM * BK / 8; j += 32) {
            const int r = j / (BK/8), c = (j % (BK/8))*8;
            const bf16* src = x + size_t(r < M ? r : 0) * K + g*BK + c;
            copy16(&a[warp][r][c], src, r < M);
        }
        copy_commit();
        // Each lane loads one contiguous uint4, collectively exactly one
        // 128-weight scale group for every one of the eight output rows.
        const int r = lane >> 2, c = (lane & 3)*32;
        uint4 v = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        if (n0 + r < N) {
            v = *reinterpret_cast<const uint4*>(w + size_t(n0+r)*(K/2) + g*64 + c/2);
        }
        *reinterpret_cast<uint4*>(&b[warp][r][c]) = expand_word<false>(v.x, 0);
        *reinterpret_cast<uint4*>(&b[warp][r][c+8]) = expand_word<false>(v.y, 0);
        *reinterpret_cast<uint4*>(&b[warp][r][c+16]) = expand_word<false>(v.z, 0);
        *reinterpret_cast<uint4*>(&b[warp][r][c+24]) = expand_word<false>(v.w, 0);
        copy_wait();
        __syncwarp();
        Acc partial;
        #pragma unroll
        for (int k = 0; k < BK; k += 16) {
            uint4 ar;
            if constexpr (MaxM == 16) {
                ar = ld4(&a[warp][lane & 15][k+(lane>>4)*8]);
            } else {
                // Two 8x8 matrices along K, with zero high-row fragments.
                const uint2 lo = ld2(&a[warp][lane&7][k+((lane>>3)&1)*8]);
                ar = make_uint4(lo.x, 0, lo.y, 0);
            }
            const uint2 br = ld2(&b[warp][lane&7][k+((lane>>3)&1)*8]);
            mma(partial, ar, br.x, br.y);
        }
        const float s0 = n0+out_col < N ? __bfloat162float(s[size_t(n0+out_col)*ng+g]) : 0.0f;
        const float s1 = n0+out_col+1 < N ? __bfloat162float(s[size_t(n0+out_col+1)*ng+g]) : 0.0f;
        total.a = fmaf(partial.a, s0, total.a);
        total.b = fmaf(partial.b, s1, total.b);
        total.c = fmaf(partial.c, s0, total.c);
        total.d = fmaf(partial.d, s1, total.d);
        __syncwarp();
    }
    sums[warp][lane] = total;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 1; i < WP; ++i) {
            const Acc z = sums[i][lane];
            total.a += z.a; total.b += z.b; total.c += z.c; total.d += z.d;
        }
        const int r = lane >> 2, col = n0 + out_col;
        if (r < M) {
            if (col < N) y[size_t(r)*N + col] = __float2bfloat16(total.a);
            if (col+1 < N) y[size_t(r)*N + col+1] = __float2bfloat16(total.b);
        }
        if constexpr (MaxM == 16) {
            if (r+8 < M) {
                if (col < N) y[size_t(r+8)*N + col] = __float2bfloat16(total.c);
                if (col+1 < N) y[size_t(r+8)*N + col+1] = __float2bfloat16(total.d);
            }
        }
    }
}

// Larger tiles reuse shared activations and dequantized BF16 weights across
// four warps. Each warp computes BM/2 by BN/2, keeping all accumulators in
// registers. Padding limits bank conflicts for both vector stores and
// ldmatrix loads; the packed matrix is read once per M tile, never expanded
// into global memory. For these M sizes, rounding the scaled weight to
// BF16 matches the dequant+cuBLAS path.
template <int BM, int BN>
__global__ void __launch_bounds__(128) gemm_tiled(const bf16* __restrict__ x,
    const uint8_t* __restrict__ w, const bf16* __restrict__ s, bf16* __restrict__ y,
    int M, int N, int K) {
    constexpr int BK = 64, LD = BK + 8;
    constexpr int WM = BM/2, WN = BN/2, TM = WM/16, TN = WN/8;
    __shared__ __align__(16) bf16 a[BM][LD];
    __shared__ __align__(16) bf16 b[BN][LD];
    const int mp = blockIdx.y * BM, np = blockIdx.x * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mr = (warp >> 1)*WM, nr = (warp & 1)*WN;
    Acc acc[TM][TN];
    const int ng = K/128;
    for (int kp = 0; kp < K; kp += BK) {
        #pragma unroll
        for (int j = threadIdx.x; j < BM*BK/8; j += 128) {
            const int r = j/(BK/8), k = (j%(BK/8))*8;
            const bool valid = mp+r < M;
            copy16(&a[r][k], x+size_t(valid ? mp+r : 0)*K+kp+k, valid);
        }
        copy_commit();
        #pragma unroll
        for (int j = threadIdx.x; j < BN*BK/8; j += 128) {
            const int r = j/(BK/8), k = (j%(BK/8))*8;
            uint4 v = make_uint4(0,0,0,0);
            if (np+r < N) {
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(w+size_t(np+r)*(K/2)+(kp+k)/2);
                const uint32_t sc = duplicate_scale(s[size_t(np+r)*ng+kp/128]);
                v = expand_word<true>(raw, sc);
            }
            *reinterpret_cast<uint4*>(&b[r][k]) = v;
        }
        copy_wait();
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; k += 16) {
            uint4 ar[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                ar[i] = ld4(&a[mr+16*i+(lane&15)][k+(lane>>4)*8]);
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint2 br = ld2(&b[nr+8*j+(lane&7)][k+((lane>>3)&1)*8]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) mma(acc[i][j], ar[i], br.x, br.y);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = mp+mr+16*i+(lane>>2);
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = np+nr+8*j+2*(lane&3);
            const Acc z = acc[i][j];
            if (r < M) {
                if (c < N) y[size_t(r)*N+c] = __float2bfloat16(z.a);
                if (c+1 < N) y[size_t(r)*N+c+1] = __float2bfloat16(z.b);
            }
            if (r+8 < M) {
                if (c < N) y[size_t(r+8)*N+c] = __float2bfloat16(z.c);
                if (c+1 < N) y[size_t(r+8)*N+c+1] = __float2bfloat16(z.d);
            }
        }
    }
}

} // namespace

extern "C" void warpd_w4_tc(const void* x, const uint8_t* w_packed, const void* scales,
                            void* out, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* a = static_cast<const bf16*>(x);
    const auto* s = static_cast<const bf16*>(scales);
    auto* y = static_cast<bf16*>(out);
    if (M == 1) {
        gemv<<<(N+7)/8, 64, 0, stream>>>(a,w_packed,s,y,N,K);
    } else if (M <= 8) {
        gemm_small<8><<<(N+7)/8, 128, 0, stream>>>(a,w_packed,s,y,M,N,K);
    } else if (M <= 16) {
        gemm_small<16><<<(N+7)/8, 128, 0, stream>>>(a,w_packed,s,y,M,N,K);
    } else if (((M+63)/64)*((N+63)/64) >= 340 && M >= 64) {
        gemm_tiled<64,64><<<dim3((N+63)/64, (M+63)/64),128,0,stream>>>(a,w_packed,s,y,M,N,K);
    } else if (((M+31)/32)*((N+31)/32) >= 340) {
        gemm_tiled<32,32><<<dim3((N+31)/32, (M+31)/32),128,0,stream>>>(a,w_packed,s,y,M,N,K);
    } else {
        gemm_tiled<32,16><<<dim3((N+15)/16, (M+31)/32),128,0,stream>>>(a,w_packed,s,y,M,N,K);
    }
}
