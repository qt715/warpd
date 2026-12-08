#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {

// X[M,K], output[M,N], scales[N,K/128] are BF16. Packed weights[N,K/2]
// contain unsigned nibbles (low nibble first), with zero point 8. K must be
// a multiple of 128. No global dequantization buffer or caller scratch.
void warpd_w4_tc(const void* x, const uint8_t* w_packed, const void* scales,
                 void* out, int M, int N, int K, cudaStream_t stream);

}
