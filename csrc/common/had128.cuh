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

/// In-place unnormalized 128-point Sylvester Hadamard over `x[i] * u[i]`, with
/// the even element's product fused into the first butterfly stage (bit-exact
/// with `tkv::tq_had128_warp_scaled`).
__device__ __forceinline__ void had128_warp_scaled(float (&x)[kHad128PerLane],
                                                   const float (&u)[kHad128PerLane],
                                                   int lane) {
    {
        const float p1 = __fmul_rn(x[1], u[1]);
        const float p3 = __fmul_rn(x[3], u[3]);
        const float a0 = __fmaf_rn(x[0], u[0], p1);
        const float a1 = __fmaf_rn(x[0], u[0], -p1);
        const float a2 = __fmaf_rn(x[2], u[2], p3);
        const float a3 = __fmaf_rn(x[2], u[2], -p3);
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

// Compatibility helpers matching arbi-serve's exl3_had128 namespace on top of
// arbi_kernels::had128_warp (zero turbo-attn / tkv dependency, bit-exact).
namespace exl3_had128 {

constexpr int HAD_BASIS_WIDTH = arbi_kernels::kHad128Width;
constexpr float HAD_RSQRT2 = 0.70710678118654752440f;

constexpr float had_r_scale(int width) {
    return width <= 1 ? 1.0f : (width == 2 ? HAD_RSQRT2 : had_r_scale(width / 4) * 0.5f);
}

static_assert(had_r_scale(HAD_BASIS_WIDTH) == arbi_kernels::kHad128Scale,
              "had_r_scale(128) must be bit-exact with kHad128Scale");

constexpr float HAD_R_SCALE = had_r_scale(HAD_BASIS_WIDTH);

struct __align__(8) half4 {
    half2 x, y;
};

__device__ __forceinline__ void exl3_had_128_f32(float& h0, float& h1, float& h2, float& h3,
                                                 const int lane) {
    float x[arbi_kernels::kHad128PerLane] = {h0, h1, h2, h3};
    arbi_kernels::had128_warp(x, lane);
    h0 = x[0];
    h1 = x[1];
    h2 = x[2];
    h3 = x[3];
}

__device__ __forceinline__ half4 exl3_had_r_128_post(half4 v, half4 svh, const int lane) {
    float h0 = __half2float(__low2half(v.x));
    float h1 = __half2float(__high2half(v.x));
    float h2 = __half2float(__low2half(v.y));
    float h3 = __half2float(__high2half(v.y));
    exl3_had_128_f32(h0, h1, h2, h3, lane);
    half4 o;
    o.x = __floats2half2_rn(h0 * HAD_R_SCALE, h1 * HAD_R_SCALE);
    o.y = __floats2half2_rn(h2 * HAD_R_SCALE, h3 * HAD_R_SCALE);
    o.x = __hmul2(o.x, svh.x);
    o.y = __hmul2(o.y, svh.y);
    return o;
}

__device__ __forceinline__ half4 exl3_had_r_128_post_f32(float4 v, half4 svh, const int lane) {
    float h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
    exl3_had_128_f32(h0, h1, h2, h3, lane);
    half4 o;
    o.x = __floats2half2_rn(h0 * HAD_R_SCALE * __low2float(svh.x),
                            h1 * HAD_R_SCALE * __high2float(svh.x));
    o.y = __floats2half2_rn(h2 * HAD_R_SCALE * __low2float(svh.y),
                            h3 * HAD_R_SCALE * __high2float(svh.y));
    return o;
}

constexpr int exl3_had_fold_chunk(int wmt, int warps_m, int srow, int elt_bytes, int budget_bytes) {
    int best = 1;
    for (int d = 1; d <= wmt; ++d) {
        if (wmt % d == 0 && warps_m * d * 16 * srow * elt_bytes <= budget_bytes) best = d;
    }
    return best;
}

}  // namespace exl3_had128
