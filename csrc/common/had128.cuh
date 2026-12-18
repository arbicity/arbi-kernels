// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Self-contained 128-point Sylvester Walsh-Hadamard warp butterfly in registers.
// Vendored directly so arbi-kernels has zero build-time dependency on turbo-attn,
// while remaining bit-exact with tkv::tq_had128_warp and exl3_had128::HAD_R_SCALE.
//
// Layout: one warp holds one 128-vector, 4 fp32 values per lane:
// element i lives in lane i / 4, register i % 4 (i = 4 * lane + j).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace arbi_kernels {

constexpr int kHad128Width = 128;
constexpr int kHad128PerLane = 4;

/// Correctly rounded fp32 1/sqrt(128) = 2^-3 * fp32(1/sqrt(2)).
constexpr float kHad128Scale = 0.70710678118654752440f * 0.125f;
static_assert(kHad128Scale == 0.088388347648f, "fp32 rsqrt(128) must be bit-exact");

/// In-place unnormalized 128-point Sylvester Hadamard over a full warp.
/// Uses __fadd_rn / __fsub_rn so --use_fast_math cannot reassociate or contract.
__device__ __forceinline__ void had128_warp(float (&x)[kHad128PerLane], int lane) {
    {
        const float a0 = __fadd_rn(x[0], x[1]);
        const float a1 = __fsub_rn(x[0], x[1]);
        const float a2 = __fadd_rn(x[2], x[3]);
        const float a3 = __fsub_rn(x[2], x[3]);
        x[0] = __fadd_rn(a0, a2);
        x[1] = __fadd_rn(a1, a3);
        x[2] = __fsub_rn(a0, a2);
        x[3] = __fsub_rn(a1, a3);
    }
#pragma unroll
    for (int partner = 1; partner < 32; partner <<= 1) {
        const unsigned long long p01 = __shfl_xor_sync(
            0xFFFFFFFFu,
            static_cast<unsigned long long>(__float_as_uint(x[0])) |
                (static_cast<unsigned long long>(__float_as_uint(x[1])) << 32),
            partner);
        const unsigned long long p23 = __shfl_xor_sync(
            0xFFFFFFFFu,
            static_cast<unsigned long long>(__float_as_uint(x[2])) |
                (static_cast<unsigned long long>(__float_as_uint(x[3])) << 32),
            partner);
        const unsigned int flip =
            static_cast<unsigned int>(-static_cast<int>(lane & partner) >> 31) & 0x80000000u;
        x[0] = __fadd_rn(__uint_as_float(__float_as_uint(x[0]) ^ flip),
                         __uint_as_float(static_cast<unsigned int>(p01)));
        x[1] = __fadd_rn(__uint_as_float(__float_as_uint(x[1]) ^ flip),
                         __uint_as_float(static_cast<unsigned int>(p01 >> 32)));
        x[2] = __fadd_rn(__uint_as_float(__float_as_uint(x[2]) ^ flip),
                         __uint_as_float(static_cast<unsigned int>(p23)));
        x[3] = __fadd_rn(__uint_as_float(__float_as_uint(x[3]) ^ flip),
                         __uint_as_float(static_cast<unsigned int>(p23 >> 32)));
    }
}

/// Normalize in-place by kHad128Scale (1/sqrt(128)).
__device__ __forceinline__ void had128_warp_normalize(float (&x)[kHad128PerLane]) {
#pragma unroll
    for (int j = 0; j < kHad128PerLane; ++j) {
        x[j] = __fmul_rn(x[j], kHad128Scale);
    }
}

}  // namespace arbi_kernels
