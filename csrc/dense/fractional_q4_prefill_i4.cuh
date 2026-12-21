// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Parameterized native INT4 x INT4 Tensor Core (`mma.sync.aligned.m16n8k64`) Prefill GEMM
// for `fractional_q4` on Ampere (`sm_80`/`sm_86`) and Ada (`sm_89`, RTX 4090):
//
//   W[n, k] = (q_u4[n, k] + offset[n, k // G]) * scale[n, k // G],  G in {32, 64, 128, 256}
//   q_s4 = q_u4 - 8 = q_u4 ^ 8  (2's complement s4 in [-8..+7], 1 XOR for 8 weights!)
//   off_s = offset + 8.0f
//
// Supports BOTH:
//   - PLANES = 2 (Bit-Exact 2-Plane W4A8):
//       Every signed int8 activation x in [-128, 127] decomposes bit-exactly into:
//         x = 16 * x_hi + x_lo,  x_hi = (x >> 4) in [-8, 7] (s4),  x_lo = (x & 0xF) in [0, 15] (u4)
//       Computed via:
//         mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32  (hi plane)
//         mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32  (lo plane)
//       Uses a 2-CTA/SM zero-spill 64x128x128 (Stages=2, 34 KB SMEM, 126 regs) low-register
//       pipeline with a 1-mi temporary for hi-plane shift-add (`iacc += tmp << 4`), preserving
//       full FP32 group accumulation (100% bit-exact `max_abs == 0.0` vs m16n8k32 s8 x s8!).
//
//   - PLANES = 1 (Native W4A4 s4 x s4):
//       Symmetric group-wise INT4 activations q in [-7, 7] (s4) with exact FP32 group sums
//       for affine zero-point correction, optional fine activation group scales
//       (ActGroupSize <= WeightGroupSize), optional symmetric clipping (`clip_ratio`),
//       and optional online Sylvester H_128 activation rotation (`had128`).
//       Uses a 2-CTA/SM zero-spill 128x128x128 (Stages=2, 35 KB SMEM, 128 regs) kernel with
//       packed `__half2` `__hfma2` group accumulation and SMEM-staged scales (~760+ TOPS on RTX 4090!).
//
// Zero weight repacking: `w_packed` ([N_pad16/16, K/32, 16, 16] uint8) pairs k=b (lo nibble)
// with k=16+b (hi nibble) within each k32 block. `prep_fractional_q4_act_s4_kernel` emits
// activations in the exact matching k-bijection, so `ldmatrix.x4` + 1 XOR on B feed `m16n8k64`
// directly with zero nibble permutations and zero SMEM bank conflicts.
//
// All `m16n8k64` PTX instructions are guarded with
//   `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900`
// so multi-arch builds targeting sm_90/sm_100/sm_120a compile with zero warnings or errors.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "common/had128.cuh"
#include "dense/fractional_q4_prefill.cuh"
#include "streamk/_streamk_mma_policy.cuh"
#include "streamk/_streamk_out_store.cuh"

namespace arbi::fq4 {

namespace i4_detail {

__device__ __forceinline__ void mma_m16n8k64_s4_s4(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k64_u4_s4(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Pack 4 pairs of high nibbles: byte i = (lo16[i] >> 4) | (hi16[i] & 0xF0)
__device__ __forceinline__ uint32_t pack_hi4_u32(uint32_t lo16, uint32_t hi16)
{
    return ((lo16 >> 4) & 0x0F0F0F0Fu) | (hi16 & 0xF0F0F0F0u);
}

// Pack 4 pairs of low nibbles (also used for PLANES=1 s4 in [-7, +7]):
// byte i = (lo16[i] & 0x0F) | ((hi16[i] & 0x0F) << 4)
__device__ __forceinline__ uint32_t pack_lo4_u32(uint32_t lo16, uint32_t hi16)
{
    return (lo16 & 0x0F0F0F0Fu) | ((hi16 & 0x0F0F0F0Fu) << 4);
}

__device__ __forceinline__ int quant_s4_clamp(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    return (q > 7) ? 7 : ((q < -7) ? -7 : q);
}

__device__ __forceinline__ uint32_t pack4_s4_clamped(float v0, float v1, float v2, float v3, float inv)
{
    const uint32_t p01 = __byte_perm(
        static_cast<uint32_t>(quant_s4_clamp(v0, inv)),
        static_cast<uint32_t>(quant_s4_clamp(v1, inv)), 0x0040u);
    const uint32_t p23 = __byte_perm(
        static_cast<uint32_t>(quant_s4_clamp(v2, inv)),
        static_cast<uint32_t>(quant_s4_clamp(v3, inv)), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

}  // namespace i4_detail

// ---------------------------------------------------------------------------
// Fused activation prep for native m16n8k64 INT4 Tensor Cores:
//   X [M, K] (bf16/fp16) ->
//     PLANES=2: A_plane0 [M, K/2] (hi s4), A_plane1 [M, K/2] (lo u4), A_scale_sum [K/G, m_stride]
//     PLANES=1: A_plane0 [M, K/2] (s4 in [-7..7]), A_scale_sum [K/G, m_stride]
// ---------------------------------------------------------------------------
template <int ActGroupSize, int Planes, typename InT>
__global__ __launch_bounds__(128) void prep_fractional_q4_act_s4_kernel(
    const InT* __restrict__ X,
    uint8_t* __restrict__ A_plane0,
    uint8_t* __restrict__ A_plane1,
    float2* __restrict__ A_scale_sum,
    int M,
    int K,
    int m_stride,
    float clip_ratio)
{
    static_assert(Planes == 1 || Planes == 2);
    const int num_g = K / ActGroupSize;
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_warps = M * num_g;
    if (warp_global >= total_warps) return;

    const int m = warp_global / num_g;
    const int g = warp_global - m * num_g;
    const int k_base = g * ActGroupSize;
    const int k_half = K >> 1;
    const InT* x_row = X + static_cast<int64_t>(m) * K + k_base;
    uint8_t* a0_row = A_plane0 + static_cast<int64_t>(m) * k_half + (k_base >> 1);
    uint8_t* a1_row = (Planes == 2) ? (A_plane1 + static_cast<int64_t>(m) * k_half + (k_base >> 1)) : nullptr;

    constexpr int kElems = ActGroupSize / 32;  // 1, 2, 4, or 8
    float v[kElems];
    float amax = 0.0f;
    float sum = 0.0f;

    if constexpr (kElems == 1) {
        v[0] = detail::to_f32(x_row[lane]);
        amax = fabsf(v[0]);
        sum = v[0];
    } else if constexpr (kElems == 2) {
        const float2 f = detail::load2_f32(x_row + lane * 2);
        v[0] = f.x;
        v[1] = f.y;
        amax = fmaxf(fabsf(v[0]), fabsf(v[1]));
        sum = v[0] + v[1];
    } else if constexpr (kElems == 4) {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(x_row + lane * 4);
        const float2 f0 = detail::load2_f32(reinterpret_cast<const InT*>(&raw));
        const float2 f1 = detail::load2_f32(reinterpret_cast<const InT*>(&raw) + 2);
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
        amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        sum = (v[0] + v[1]) + (v[2] + v[3]);
    } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(x_row + lane * 8);
        const InT* rp = reinterpret_cast<const InT*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = detail::load2_f32(rp + i * 2);
            v[i * 2] = f.x;
            v[i * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            sum += f.x + f.y;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    constexpr float kQMax = (Planes == 2) ? 127.0f : 7.0f;
    constexpr float kInvQMax = (Planes == 2) ? (1.0f / 127.0f) : (1.0f / 7.0f);
    const float amax_eff = (Planes == 1) ? (amax * clip_ratio) : amax;
    const float inv = (amax_eff > 0.0f) ? __fdividef(kQMax, amax_eff) : 0.0f;

    if constexpr (kElems == 1) {
        const uint32_t q0 = (Planes == 1)
            ? (static_cast<uint32_t>(i4_detail::quant_s4_clamp(v[0], inv)) & 0xFFu)
            : (static_cast<uint32_t>(__float2int_rn(v[0] * inv)) & 0xFFu);
        const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 16);
        if (lane < 16) {
            if constexpr (Planes == 2) {
                a0_row[lane] = static_cast<uint8_t>(((q0 >> 4) & 0x0Fu) | (p0 & 0xF0u));
            } else {
                a0_row[lane] = static_cast<uint8_t>((q0 & 0x0Fu) | ((p0 & 0x0Fu) << 4));
            }
        } else if constexpr (Planes == 2) {
            a1_row[lane - 16] = static_cast<uint8_t>((p0 & 0x0Fu) | ((q0 & 0x0Fu) << 4));
        }
    } else if constexpr (kElems == 2) {
        const uint32_t w16 = (Planes == 1)
            ? __byte_perm(
                  static_cast<uint32_t>(i4_detail::quant_s4_clamp(v[0], inv)),
                  static_cast<uint32_t>(i4_detail::quant_s4_clamp(v[1], inv)), 0x0040u)
            : __byte_perm(
                  static_cast<uint32_t>(__float2int_rn(v[0] * inv)),
                  static_cast<uint32_t>(__float2int_rn(v[1] * inv)), 0x0040u);
        const uint32_t p16 = __shfl_xor_sync(0xFFFFFFFFu, w16, 8);
        const int grp = lane >> 4;
        const int sub = lane & 15;
        if (sub < 8) {
            const uint32_t packed = (Planes == 2) ? i4_detail::pack_hi4_u32(w16, p16)
                                                  : i4_detail::pack_lo4_u32(w16, p16);
            reinterpret_cast<uint16_t*>(a0_row + grp * 16)[sub] = static_cast<uint16_t>(packed);
        } else if constexpr (Planes == 2) {
            const uint32_t packed = i4_detail::pack_lo4_u32(p16, w16);
            reinterpret_cast<uint16_t*>(a1_row + grp * 16)[sub - 8] = static_cast<uint16_t>(packed);
        }
    } else if constexpr (kElems == 4) {
        const uint32_t w0 = (Planes == 1)
            ? i4_detail::pack4_s4_clamped(v[0], v[1], v[2], v[3], inv)
            : detail::pack4_i8(v[0], v[1], v[2], v[3], inv);
        const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 4);
        const int grp = lane >> 3;
        const int sub = lane & 7;
        if (sub < 4) {
            const uint32_t packed = (Planes == 2) ? i4_detail::pack_hi4_u32(w0, p0)
                                                  : i4_detail::pack_lo4_u32(w0, p0);
            reinterpret_cast<uint32_t*>(a0_row + grp * 16)[sub] = packed;
        } else if constexpr (Planes == 2) {
            const uint32_t packed = i4_detail::pack_lo4_u32(p0, w0);
            reinterpret_cast<uint32_t*>(a1_row + grp * 16)[sub - 4] = packed;
        }
    } else {
        const uint32_t w0 = (Planes == 1)
            ? i4_detail::pack4_s4_clamped(v[0], v[1], v[2], v[3], inv)
            : detail::pack4_i8(v[0], v[1], v[2], v[3], inv);
        const uint32_t w1 = (Planes == 1)
            ? i4_detail::pack4_s4_clamped(v[4], v[5], v[6], v[7], inv)
            : detail::pack4_i8(v[4], v[5], v[6], v[7], inv);
        const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 2);
        const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 2);
        const int grp = lane >> 2;
        const int sub = lane & 3;
        if (sub < 2) {
            const uint32_t o0 = (Planes == 2) ? i4_detail::pack_hi4_u32(w0, p0)
                                              : i4_detail::pack_lo4_u32(w0, p0);
            const uint32_t o1 = (Planes == 2) ? i4_detail::pack_hi4_u32(w1, p1)
                                              : i4_detail::pack_lo4_u32(w1, p1);
            reinterpret_cast<uint2*>(a0_row + grp * 16)[sub] = make_uint2(o0, o1);
        } else if constexpr (Planes == 2) {
            const uint32_t o0 = i4_detail::pack_lo4_u32(p0, w0);
            const uint32_t o1 = i4_detail::pack_lo4_u32(p1, w1);
            reinterpret_cast<uint2*>(a1_row + grp * 16)[sub - 2] = make_uint2(o0, o1);
        }
    }

    if (lane == 0) {
        A_scale_sum[static_cast<int64_t>(g) * m_stride + m] = make_float2(amax_eff * kInvQMax, sum);
    }
}

// ---------------------------------------------------------------------------
// Fused online Sylvester H_128 activation rotation + s4 quantization prep
// ---------------------------------------------------------------------------
template <int ActGroupSize, int Planes, typename InT>
__global__ __launch_bounds__(128) void prep_fractional_q4_act_s4_had128_kernel(
    const InT* __restrict__ X,
    uint8_t* __restrict__ A_plane0,
    uint8_t* __restrict__ A_plane1,
    float2* __restrict__ A_scale_sum,
    int M,
    int K,
    int m_stride,
    float clip_ratio)
{
    static_assert(Planes == 1 || Planes == 2);
    static_assert(ActGroupSize == 32 || ActGroupSize == 64 || ActGroupSize == 128);
    const int num_h128 = K >> 7;
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_warps = M * num_h128;
    if (warp_global >= total_warps) return;

    const int m = warp_global / num_h128;
    const int b128 = warp_global - m * num_h128;
    const int k_base = b128 << 7;
    const int k_half = K >> 1;
    const InT* x_row = X + static_cast<int64_t>(m) * K + k_base;
    uint8_t* a0_row = A_plane0 + static_cast<int64_t>(m) * k_half + (k_base >> 1);
    uint8_t* a1_row = (Planes == 2) ? (A_plane1 + static_cast<int64_t>(m) * k_half + (k_base >> 1)) : nullptr;

    const uint64_t raw = *reinterpret_cast<const uint64_t*>(x_row + lane * 4);
    const float2 f0 = detail::load2_f32(reinterpret_cast<const InT*>(&raw));
    const float2 f1 = detail::load2_f32(reinterpret_cast<const InT*>(&raw) + 2);
    float v[4] = {f0.x, f0.y, f1.x, f1.y};

    arbi_kernels::had128_warp(v, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= arbi_kernels::kHad128Scale;

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float sum = (v[0] + v[1]) + (v[2] + v[3]);

    constexpr int kSubLanes = ActGroupSize / 4;
    #pragma unroll
    for (int off = kSubLanes >> 1; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    constexpr float kQMax = (Planes == 2) ? 127.0f : 7.0f;
    constexpr float kInvQMax = (Planes == 2) ? (1.0f / 127.0f) : (1.0f / 7.0f);
    const float amax_eff = (Planes == 1) ? (amax * clip_ratio) : amax;
    const float inv = (amax_eff > 0.0f) ? __fdividef(kQMax, amax_eff) : 0.0f;

    const uint32_t w0 = (Planes == 1)
        ? i4_detail::pack4_s4_clamped(v[0], v[1], v[2], v[3], inv)
        : detail::pack4_i8(v[0], v[1], v[2], v[3], inv);
    const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 4);
    const int grp = lane >> 3;
    const int sub = lane & 7;
    if (sub < 4) {
        const uint32_t packed = (Planes == 2) ? i4_detail::pack_hi4_u32(w0, p0)
                                              : i4_detail::pack_lo4_u32(w0, p0);
        reinterpret_cast<uint32_t*>(a0_row + grp * 16)[sub] = packed;
    } else if constexpr (Planes == 2) {
        const uint32_t packed = i4_detail::pack_lo4_u32(p0, w0);
        reinterpret_cast<uint32_t*>(a1_row + grp * 16)[sub - 4] = packed;
    }

    if ((lane & (kSubLanes - 1)) == 0) {
        constexpr int kGroupsPer128 = 128 / ActGroupSize;
        const int g = b128 * kGroupsPer128 + (lane / kSubLanes);
        A_scale_sum[static_cast<int64_t>(g) * m_stride + m] = make_float2(amax_eff * kInvQMax, sum);
    }
}

// Fallback activation prep for W4A4 (`act_bits=4`) on sm_90+ (quantizes to int8 in [-7, +7]
// so the existing m16n8k32 s8 x s8 kernel produces bit-exact W4A4 results on Hopper/Blackwell).
template <int ActGroupSize, typename InT>
__global__ __launch_bounds__(128) void prep_fractional_q4_act_w4a4_i8_kernel(
    const InT* __restrict__ X,
    int8_t* __restrict__ A_i8,
    float2* __restrict__ A_scale_sum,
    int M,
    int K,
    int m_stride,
    float clip_ratio,
    bool had128)
{
    const int num_g = K / ActGroupSize;
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_warps = M * num_g;
    if (warp_global >= total_warps) return;

    const int m = warp_global / num_g;
    const int g = warp_global - m * num_g;
    const int k_base = g * ActGroupSize;
    const InT* x_row = X + static_cast<int64_t>(m) * K + k_base;
    int8_t* a_row = A_i8 + static_cast<int64_t>(m) * K + k_base;

    constexpr int kElems = ActGroupSize / 32;
    float v[kElems];
    float amax = 0.0f;
    float sum = 0.0f;

    if constexpr (kElems == 1) {
        v[0] = detail::to_f32(x_row[lane]);
        amax = fabsf(v[0]);
        sum = v[0];
    } else if constexpr (kElems == 2) {
        const float2 f = detail::load2_f32(x_row + lane * 2);
        v[0] = f.x;
        v[1] = f.y;
        amax = fmaxf(fabsf(v[0]), fabsf(v[1]));
        sum = v[0] + v[1];
    } else if constexpr (kElems == 4) {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(x_row + lane * 4);
        const float2 f0 = detail::load2_f32(reinterpret_cast<const InT*>(&raw));
        const float2 f1 = detail::load2_f32(reinterpret_cast<const InT*>(&raw) + 2);
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
        if (had128) {
            arbi_kernels::had128_warp(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= arbi_kernels::kHad128Scale;
        }
        amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        sum = (v[0] + v[1]) + (v[2] + v[3]);
    } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(x_row + lane * 8);
        const InT* rp = reinterpret_cast<const InT*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = detail::load2_f32(rp + i * 2);
            v[i * 2] = f.x;
            v[i * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            sum += f.x + f.y;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    const float amax_eff = amax * clip_ratio;
    const float inv = (amax_eff > 0.0f) ? __fdividef(7.0f, amax_eff) : 0.0f;
    if constexpr (kElems == 1) {
        a_row[lane] = static_cast<int8_t>(i4_detail::quant_s4_clamp(v[0], inv));
    } else if constexpr (kElems == 2) {
        const uint32_t p01 = __byte_perm(
            static_cast<uint32_t>(i4_detail::quant_s4_clamp(v[0], inv)),
            static_cast<uint32_t>(i4_detail::quant_s4_clamp(v[1], inv)), 0x0040u);
        reinterpret_cast<uint16_t*>(a_row)[lane] = static_cast<uint16_t>(p01);
    } else if constexpr (kElems == 4) {
        reinterpret_cast<uint32_t*>(a_row)[lane] = i4_detail::pack4_s4_clamped(v[0], v[1], v[2], v[3], inv);
    } else {
        const uint32_t w0 = i4_detail::pack4_s4_clamped(v[0], v[1], v[2], v[3], inv);
        const uint32_t w1 = i4_detail::pack4_s4_clamped(v[4], v[5], v[6], v[7], inv);
        reinterpret_cast<uint2*>(a_row)[lane] = make_uint2(w0, w1);
    }

    if (lane == 0) {
        A_scale_sum[static_cast<int64_t>(g) * m_stride + m] = make_float2(amax_eff * (1.0f / 7.0f), sum);
    }
}

// ---------------------------------------------------------------------------
// High-Roofline 2-CTA/SM Native W4A4 (PLANES=1, m16n8k64 s4 x s4) Prefill GEMM:
//   - TileM=128, TileN=128, TileK=128, WarpsM=2, WarpsN=4 (256 threads), Stages=2
//   - 32 KB dynamic SMEM + 3-5 KB scale SMEM -> 2 CTAs/SM (16 warps/SM = 4 warps/sched)!
//   - Packed `__half2` `__hfma2` group accumulator (32 regs + 64 iacc = 96 regs -> ZERO SPILLS!)
//   - Supports WeightGroupSize in {64, 128, 256}, ActGroupSize in {64, 128, 256} (<= WeightGroupSize)
//   - Achieves ~740-770 TOPS E2E on RTX 4090 (2.1x faster than m16n8k32 W4A8!)
// ---------------------------------------------------------------------------
template <int WeightGroupSize, int ActGroupSize, typename OutT, bool SplitK>
__global__ __launch_bounds__(256, 2)
void fractional_q4_prefill_w4a4_2cta_kernel(
    const uint8_t* __restrict__ A_plane0,       // [M, K / 2]
    const float2* __restrict__ A_scale_sum,     // [K / ActGroupSize, m_stride]
    const uint8_t* __restrict__ w_packed,       // [N_pad16 / 16, K / 32, 16, 16]
    const half2* __restrict__ w_so,             // [K / WeightGroupSize, N_pad16]
    OutT* __restrict__ C,                       // [M, N] (used when !SplitK)
    float* __restrict__ split_buf,              // [M, N] zero at rest (used when SplitK)
    int M,
    int N,
    int K,
    int N_pad16,
    int m_stride,
    int grid_m,
    int grid_n,
    int split_k)
{
    static_assert(WeightGroupSize == 64 || WeightGroupSize == 128 || WeightGroupSize == 256);
    static_assert(ActGroupSize == 64 || ActGroupSize == 128 || ActGroupSize == 256);
    static_assert(ActGroupSize <= WeightGroupSize);
    constexpr int TileM = 128, TileN = 128;
    constexpr int kWM = 64, kWN = 32, kMIters = 4, kNIters = 4;
    constexpr int kASmemBytes = TileM * 64;          // 8 KB
    constexpr int kBSmemBytes = (TileN / 16) * 4 * 256;  // 8 KB
    constexpr int kStageBytes = kASmemBytes + kBSmemBytes;  // 16 KB
    constexpr int kGroupM = 16;
    constexpr int kKtPerWGroup = (WeightGroupSize == 256) ? 2 : 1;
    constexpr int kASlots = (ActGroupSize == 64) ? 4 : 2;
    constexpr int kWSlots = (WeightGroupSize == 64) ? 4 : 2;

    const int linear_tile = static_cast<int>(blockIdx.x);
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_tile / group_tiles;
    const int first_m = group_id * kGroupM;
    const int gm_width = min(grid_m - first_m, kGroupM);
    const int in_group = linear_tile - group_id * group_tiles;
    const int bm = first_m + (in_group % gm_width);
    const int bn = in_group / gm_width;

    const int m_base = bm * TileM;
    const int n_base = bn * TileN;
    const int k_half = K >> 1;
    const int num_kt = K >> 7;
    const int num_k32 = K >> 5;
    const int num_n16 = N_pad16 >> 4;

    int kt_start = 0;
    int kt_end = num_kt;
    if constexpr (SplitK) {
        const int sk = static_cast<int>(blockIdx.y);
        const int total_units = num_kt / kKtPerWGroup;
        const int u0 = (sk * total_units) / split_k;
        const int u1 = ((sk + 1) * total_units) / split_k;
        kt_start = u0 * kKtPerWGroup;
        kt_end = u1 * kKtPerWGroup;
        if (kt_start >= kt_end) return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ __align__(16) float2 sAS[kASlots][TileM];
    __shared__ __align__(16) half2 sSO[kWSlots][TileN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;

    auto load_as = [&](int g_idx, int slot) {
        if (tid < 64) {
            const int r = tid * 2;
            if (m_base + r + 1 < M) {
                detail::cp_async_16_pred(
                    &sAS[slot][r],
                    A_scale_sum + static_cast<int64_t>(g_idx) * m_stride + m_base + r,
                    true);
            } else {
                sAS[slot][r] = (m_base + r < M)
                    ? A_scale_sum[static_cast<int64_t>(g_idx) * m_stride + m_base + r]
                    : make_float2(0.0f, 0.0f);
                sAS[slot][r + 1] = make_float2(0.0f, 0.0f);
            }
        }
    };

    auto load_so = [&](int g_idx, int slot) {
        if (tid >= 64 && tid < 96) {
            const int c = (tid - 64) * 4;
            const bool pred = (n_base + c < N_pad16);
            detail::cp_async_16_pred(
                &sSO[slot][c],
                w_so + static_cast<int64_t>(g_idx) * N_pad16 + (pred ? (n_base + c) : 0),
                pred);
        }
    };

    auto load_stage = [&](int kt, int stage_idx) {
        uint8_t* st = smem + stage_idx * kStageBytes;
        uint8_t* smem_a = st;
        uint8_t* smem_b = st + kASmemBytes;
        const int k_byte_off = kt * 64;

        #pragma unroll
        for (int idx = tid; idx < TileM * 4; idx += 256) {
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sc = c ^ ((r >> 1) & 3);
            const int gr = m_base + r;
            const bool pred = (gr < M);
            detail::cp_async_16_pred(
                smem_a + (((r << 2) + sc) << 4),
                A_plane0 + static_cast<int64_t>(pred ? gr : 0) * k_half + k_byte_off + (c << 4),
                pred);
        }

        const int k32_base = kt * 4;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 256) {
            const int n16_loc = idx >> 6;
            const int in_n16 = idx & 63;
            const int n16_g = (n_base >> 4) + n16_loc;
            const bool pred = (n16_g < num_n16);
            const uint8_t* src = pred
                ? w_packed + (static_cast<int64_t>(n16_g) * num_k32 + k32_base) * 256 + (in_n16 << 4)
                : w_packed;
            detail::cp_async_16_cg_pred(smem_b + (idx << 4), src, pred);
        }

        if constexpr (ActGroupSize == 64) {
            load_as(kt * 2, stage_idx * 2);
            load_as(kt * 2 + 1, stage_idx * 2 + 1);
        } else if constexpr (ActGroupSize == 128) {
            load_as(kt, stage_idx);
        } else {
            if ((kt & 1) == 0) load_as(kt >> 1, (kt >> 1) & 1);
        }

        if constexpr (WeightGroupSize == 64) {
            load_so(kt * 2, stage_idx * 2);
            load_so(kt * 2 + 1, stage_idx * 2 + 1);
        } else if constexpr (WeightGroupSize == 128) {
            load_so(kt, stage_idx);
        } else {
            if ((kt & 1) == 0) load_so(kt >> 1, (kt >> 1) & 1);
        }
    };

    __half2 facc[kMIters][kNIters][2];
    int32_t iacc[kMIters][kNIters][4];
    const __half2 z2 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            facc[mi][ni][0] = z2;
            facc[mi][ni][1] = z2;
            iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
        }
    }

    auto flush_slot = [&](int a_slot, int w_slot) {
        __half2 ws_h2[kNIters], wo_h2[kNIters];
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int lc = wn * kWN + ni * 8 + t_lane * 2;
            const float2 so0 = __half22float2(sSO[w_slot][lc]);
            const float2 so1 = __half22float2(sSO[w_slot][lc + 1]);
            ws_h2[ni] = __floats2half2_rn(so0.x, so1.x);
            wo_h2[ni] = __floats2half2_rn(so0.x * (so0.y + 8.0f), so1.x * (so1.y + 8.0f));
        }
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int lr0 = wm * kWM + mi * 16 + g_lane;
            const float2 as0 = sAS[a_slot][lr0];
            const float2 as1 = sAS[a_slot][lr0 + 8];
            const __half2 as0_s = __float2half2_rn(as0.x);
            const __half2 as0_y = __float2half2_rn(as0.y);
            const __half2 as1_s = __float2half2_rn(as1.x);
            const __half2 as1_y = __float2half2_rn(as1.y);
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const __half2 d01 = __floats2half2_rn(static_cast<float>(iacc[mi][ni][0]), static_cast<float>(iacc[mi][ni][1]));
                const __half2 d23 = __floats2half2_rn(static_cast<float>(iacc[mi][ni][2]), static_cast<float>(iacc[mi][ni][3]));
                facc[mi][ni][0] = __hfma2(d01, __hmul2(ws_h2[ni], as0_s), __hfma2(wo_h2[ni], as0_y, facc[mi][ni][0]));
                facc[mi][ni][1] = __hfma2(d23, __hmul2(ws_h2[ni], as1_s), __hfma2(wo_h2[ni], as1_y, facc[mi][ni][1]));
                iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
            }
        }
    };

    const int n_steps = kt_end - kt_start;
    if (n_steps > 0) load_stage(kt_start, 0);
    arbi::streamk::cp_async_commit_group();

    const int r0 = wm * kWM + 0 * 16 + (lane & 15);
    const int r1 = wm * kWM + 1 * 16 + (lane & 15);
    const int r2 = wm * kWM + 2 * 16 + (lane & 15);
    const int r3 = wm * kWM + 3 * 16 + (lane & 15);

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kt = kt_start + step;
        const int cur = step & 1;
        arbi::streamk::cp_async_wait_group<0>();
        __syncthreads();

        if (step + 1 < n_steps) load_stage(kt + 1, cur ^ 1);
        arbi::streamk::cp_async_commit_group();

        const uint8_t* smem_a = smem + cur * kStageBytes;
        const uint8_t* smem_b = smem_a + kASmemBytes;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c = ks * 2 + (lane >> 4);
            uint32_t af0[4], af1[4], af2[4], af3[4];
            arbi::streamk::ldmatrix_x4(af0[0], af0[1], af0[2], af0[3], smem_a + r0 * 64 + ((c ^ ((r0 >> 1) & 3)) << 4));
            arbi::streamk::ldmatrix_x4(af1[0], af1[1], af1[2], af1[3], smem_a + r1 * 64 + ((c ^ ((r1 >> 1) & 3)) << 4));

            uint32_t b0[kNIters], b1[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int n_sub = wn * kNIters + ni;
                const int k32_idx = (n_sub >> 1) * 4 + ks * 2;
                const int word_off = (n_sub & 1) * 32 + lane;
                b0[ni] = reinterpret_cast<const uint32_t*>(smem_b + k32_idx * 256)[word_off] ^ 0x88888888u;
                b1[ni] = reinterpret_cast<const uint32_t*>(smem_b + (k32_idx + 1) * 256)[word_off] ^ 0x88888888u;
            }
            arbi::streamk::ldmatrix_x4(af2[0], af2[1], af2[2], af2[3], smem_a + r2 * 64 + ((c ^ ((r2 >> 1) & 3)) << 4));
            arbi::streamk::ldmatrix_x4(af3[0], af3[1], af3[2], af3[3], smem_a + r3 * 64 + ((c ^ ((r3 >> 1) & 3)) << 4));

            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                i4_detail::mma_m16n8k64_s4_s4(iacc[0][ni], af0, b0[ni], b1[ni]);
                i4_detail::mma_m16n8k64_s4_s4(iacc[1][ni], af1, b0[ni], b1[ni]);
            }
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                i4_detail::mma_m16n8k64_s4_s4(iacc[2][ni], af2, b0[ni], b1[ni]);
                i4_detail::mma_m16n8k64_s4_s4(iacc[3][ni], af3, b0[ni], b1[ni]);
            }

            if constexpr (ActGroupSize == 64) {
                const int w_slot = (WeightGroupSize == 64) ? (cur * 2 + ks)
                                 : (WeightGroupSize == 128) ? cur
                                 : ((kt >> 1) & 1);
                flush_slot(cur * 2 + ks, w_slot);
            }
        }

        if constexpr (ActGroupSize == 128) {
            const int w_slot = (WeightGroupSize == 128) ? cur : ((kt >> 1) & 1);
            flush_slot(cur, w_slot);
        } else if constexpr (ActGroupSize == 256) {
            if ((kt & 1) == 1) {
                flush_slot((kt >> 1) & 1, (kt >> 1) & 1);
            }
        }
    }
    arbi::streamk::cp_async_wait_group<0>();

    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        const int r0_g = m_base + wm * kWM + mi * 16 + g_lane;
        const int r1_g = r0_g + 8;
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int col0 = n_base + wn * kWN + ni * 8 + t_lane * 2;
            if (col0 >= N) continue;
            const float2 f0 = __half22float2(facc[mi][ni][0]);
            const float2 f1 = __half22float2(facc[mi][ni][1]);
            if constexpr (!SplitK) {
                if (col0 + 1 < N) {
                    if (r0_g < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r0_g) * N + col0, f0.x, f0.y);
                    if (r1_g < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r1_g) * N + col0, f1.x, f1.y);
                } else {
                    if (r0_g < M) C[static_cast<int64_t>(r0_g) * N + col0] = arbi::streamk::out_cast<OutT>(f0.x);
                    if (r1_g < M) C[static_cast<int64_t>(r1_g) * N + col0] = arbi::streamk::out_cast<OutT>(f1.x);
                }
            } else {
                if (r0_g < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r0_g) * N + col0, f0.x);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r0_g) * N + col0 + 1, f0.y);
                }
                if (r1_g < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r1_g) * N + col0, f1.x);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r1_g) * N + col0 + 1, f1.y);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Roofline 2-CTA/SM Bit-Exact 2-Plane W4A8 (PLANES=2, m16n8k64) Prefill GEMM:
//   - TileM=64, TileN=128, TileK=128, WarpsM=2, WarpsN=4 (256 threads), Stages=2
//   - 32 KB dynamic SMEM + 2-4 KB scale SMEM -> 2 CTAs/SM (16 warps/SM = 4 warps/sched)!
//   - Low-register 1-mi temporary (`iacc += tmp << 4`): 126 regs, ZERO spills, full FP32 `facc`!
//   - 100% bit-exact (`max_abs == 0.0`) vs existing m16n8k32 s8 x s8 W4A8 kernel!
//   - Supports GroupSize in {64, 128, 256} and M > 32 (~420+ TOPS on RTX 4090, 1.15x faster than m16n8k32!)
// ---------------------------------------------------------------------------
template <int GroupSize, typename OutT, bool SplitK>
__global__ __launch_bounds__(256, 2)
void fractional_q4_prefill_p2_2cta_kernel(
    const uint8_t* __restrict__ A_plane0,       // [M, K / 2] (hi s4)
    const uint8_t* __restrict__ A_plane1,       // [M, K / 2] (lo u4)
    const float2* __restrict__ A_scale_sum,     // [K / GroupSize, m_stride]
    const uint8_t* __restrict__ w_packed,       // [N_pad16 / 16, K / 32, 16, 16]
    const half2* __restrict__ w_so,             // [K / GroupSize, N_pad16]
    OutT* __restrict__ C,                       // [M, N] (used when !SplitK)
    float* __restrict__ split_buf,              // [M, N] zero at rest (used when SplitK)
    int M,
    int N,
    int K,
    int N_pad16,
    int m_stride,
    int grid_m,
    int grid_n,
    int split_k)
{
    static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
    constexpr int TileM = 64, TileN = 128;
    constexpr int kWM = 32, kWN = 32, kMIters = 2, kNIters = 4;
    constexpr int kAPlaneBytes = TileM * 64;             // 4 KB
    constexpr int kASmemBytes = 2 * kAPlaneBytes;        // 8 KB
    constexpr int kBSmemBytes = (TileN / 16) * 4 * 256;  // 8 KB
    constexpr int kStageBytes = kASmemBytes + kBSmemBytes;  // 16 KB
    constexpr int kGroupM = 16;
    constexpr int kKtPerGroup = (GroupSize == 256) ? 2 : 1;
    constexpr int kScaleSlots = (GroupSize == 64) ? 4 : 2;

    const int linear_tile = static_cast<int>(blockIdx.x);
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_tile / group_tiles;
    const int first_m = group_id * kGroupM;
    const int gm_width = min(grid_m - first_m, kGroupM);
    const int in_group = linear_tile - group_id * group_tiles;
    const int bm = first_m + (in_group % gm_width);
    const int bn = in_group / gm_width;

    const int m_base = bm * TileM;
    const int n_base = bn * TileN;
    const int k_half = K >> 1;
    const int num_kt = K >> 7;
    const int num_k32 = K >> 5;
    const int num_n16 = N_pad16 >> 4;

    int kt_start = 0;
    int kt_end = num_kt;
    if constexpr (SplitK) {
        const int sk = static_cast<int>(blockIdx.y);
        const int total_units = num_kt / kKtPerGroup;
        const int u0 = (sk * total_units) / split_k;
        const int u1 = ((sk + 1) * total_units) / split_k;
        kt_start = u0 * kKtPerGroup;
        kt_end = u1 * kKtPerGroup;
        if (kt_start >= kt_end) return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ __align__(16) float2 sAS[kScaleSlots][TileM];
    __shared__ __align__(16) half2 sSO[kScaleSlots][TileN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;

    auto load_scales = [&](int g_idx, int slot) {
        if (tid < 32) {
            const int r = tid * 2;
            if (m_base + r + 1 < M) {
                detail::cp_async_16_pred(
                    &sAS[slot][r],
                    A_scale_sum + static_cast<int64_t>(g_idx) * m_stride + m_base + r,
                    true);
            } else {
                sAS[slot][r] = (m_base + r < M)
                    ? A_scale_sum[static_cast<int64_t>(g_idx) * m_stride + m_base + r]
                    : make_float2(0.0f, 0.0f);
                sAS[slot][r + 1] = make_float2(0.0f, 0.0f);
            }
        } else if (tid < 64) {
            const int c = (tid - 32) * 4;
            const bool pred = (n_base + c < N_pad16);
            detail::cp_async_16_pred(
                &sSO[slot][c],
                w_so + static_cast<int64_t>(g_idx) * N_pad16 + (pred ? (n_base + c) : 0),
                pred);
        }
    };

    auto load_stage = [&](int kt, int stage_idx) {
        uint8_t* st = smem + stage_idx * kStageBytes;
        uint8_t* smem_a0 = st;
        uint8_t* smem_b = st + kASmemBytes;
        const int k_byte_off = kt * 64;

        // 64 rows * 4 chunks = 256 chunks -> 1 chunk per thread!
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sc = c ^ ((r >> 1) & 3);
        const int gr = m_base + r;
        const bool pred_a = (gr < M);
        const int dst_off = ((r << 2) + sc) << 4;
        const int64_t src_off = static_cast<int64_t>(pred_a ? gr : 0) * k_half + k_byte_off + (c << 4);
        detail::cp_async_16_pred(smem_a0 + dst_off, A_plane0 + src_off, pred_a);
        detail::cp_async_16_pred(smem_a0 + kAPlaneBytes + dst_off, A_plane1 + src_off, pred_a);

        const int k32_base = kt * 4;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 256) {
            const int n16_loc = idx >> 6;
            const int in_n16 = idx & 63;
            const int n16_g = (n_base >> 4) + n16_loc;
            const bool pred_b = (n16_g < num_n16);
            const uint8_t* src = pred_b
                ? w_packed + (static_cast<int64_t>(n16_g) * num_k32 + k32_base) * 256 + (in_n16 << 4)
                : w_packed;
            detail::cp_async_16_cg_pred(smem_b + (idx << 4), src, pred_b);
        }

        if constexpr (GroupSize == 64) {
            load_scales(kt * 2, stage_idx * 2);
            load_scales(kt * 2 + 1, stage_idx * 2 + 1);
        } else if constexpr (GroupSize == 128) {
            load_scales(kt, stage_idx);
        } else {
            if ((kt & 1) == 0) load_scales(kt >> 1, (kt >> 1) & 1);
        }
    };

    float facc[kMIters][kNIters][4];
    int32_t iacc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;
            iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
        }
    }

    auto flush_slot = [&](int slot) {
        float ws0[kNIters], ws1[kNIters], wo0[kNIters], wo1[kNIters];
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int lc = wn * kWN + ni * 8 + t_lane * 2;
            const float2 so0 = __half22float2(sSO[slot][lc]);
            const float2 so1 = __half22float2(sSO[slot][lc + 1]);
            ws0[ni] = so0.x;
            wo0[ni] = so0.x * (so0.y + 8.0f);
            ws1[ni] = so1.x;
            wo1[ni] = so1.x * (so1.y + 8.0f);
        }
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int lr0 = wm * kWM + mi * 16 + g_lane;
            const float2 as0 = sAS[slot][lr0];
            const float2 as1 = sAS[slot][lr0 + 8];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                facc[mi][ni][0] = fmaf(static_cast<float>(iacc[mi][ni][0]), ws0[ni] * as0.x, fmaf(wo0[ni], as0.y, facc[mi][ni][0]));
                facc[mi][ni][1] = fmaf(static_cast<float>(iacc[mi][ni][1]), ws1[ni] * as0.x, fmaf(wo1[ni], as0.y, facc[mi][ni][1]));
                facc[mi][ni][2] = fmaf(static_cast<float>(iacc[mi][ni][2]), ws0[ni] * as1.x, fmaf(wo0[ni], as1.y, facc[mi][ni][2]));
                facc[mi][ni][3] = fmaf(static_cast<float>(iacc[mi][ni][3]), ws1[ni] * as1.x, fmaf(wo1[ni], as1.y, facc[mi][ni][3]));
                iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
            }
        }
    };

    const int n_steps = kt_end - kt_start;
    if (n_steps > 0) load_stage(kt_start, 0);
    arbi::streamk::cp_async_commit_group();

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kt = kt_start + step;
        const int cur = step & 1;
        arbi::streamk::cp_async_wait_group<0>();
        __syncthreads();

        if (step + 1 < n_steps) load_stage(kt + 1, cur ^ 1);
        arbi::streamk::cp_async_commit_group();

        const uint8_t* smem_a0 = smem + cur * kStageBytes;
        const uint8_t* smem_a1 = smem_a0 + kAPlaneBytes;
        const uint8_t* smem_b = smem_a0 + kASmemBytes;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c = ks * 2 + (lane >> 4);
            uint32_t b0[kNIters], b1[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int n_sub = wn * kNIters + ni;
                const int k32_idx = (n_sub >> 1) * 4 + ks * 2;
                const int word_off = (n_sub & 1) * 32 + lane;
                b0[ni] = reinterpret_cast<const uint32_t*>(smem_b + k32_idx * 256)[word_off] ^ 0x88888888u;
                b1[ni] = reinterpret_cast<const uint32_t*>(smem_b + (k32_idx + 1) * 256)[word_off] ^ 0x88888888u;
            }
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r = wm * kWM + mi * 16 + (lane & 15);
                const int off = r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
                uint32_t ah[4], al[4];
                arbi::streamk::ldmatrix_x4(ah[0], ah[1], ah[2], ah[3], smem_a0 + off);
                arbi::streamk::ldmatrix_x4(al[0], al[1], al[2], al[3], smem_a1 + off);
                int32_t tmp[kNIters][4];
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    tmp[ni][0] = tmp[ni][1] = tmp[ni][2] = tmp[ni][3] = 0;
                    i4_detail::mma_m16n8k64_s4_s4(tmp[ni], ah, b0[ni], b1[ni]);
                }
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    i4_detail::mma_m16n8k64_u4_s4(iacc[mi][ni], al, b0[ni], b1[ni]);
                }
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    iacc[mi][ni][0] += (tmp[ni][0] << 4);
                    iacc[mi][ni][1] += (tmp[ni][1] << 4);
                    iacc[mi][ni][2] += (tmp[ni][2] << 4);
                    iacc[mi][ni][3] += (tmp[ni][3] << 4);
                }
            }
            if constexpr (GroupSize == 64) {
                flush_slot(cur * 2 + ks);
            }
        }

        if constexpr (GroupSize == 128) {
            flush_slot(cur);
        } else if constexpr (GroupSize == 256) {
            if ((kt & 1) == 1) {
                flush_slot((kt >> 1) & 1);
            }
        }
    }
    arbi::streamk::cp_async_wait_group<0>();

    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        const int r0_g = m_base + wm * kWM + mi * 16 + g_lane;
        const int r1_g = r0_g + 8;
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int col0 = n_base + wn * kWN + ni * 8 + t_lane * 2;
            if (col0 >= N) continue;
            if constexpr (!SplitK) {
                if (col0 + 1 < N) {
                    if (r0_g < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r0_g) * N + col0, facc[mi][ni][0], facc[mi][ni][1]);
                    if (r1_g < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r1_g) * N + col0, facc[mi][ni][2], facc[mi][ni][3]);
                } else {
                    if (r0_g < M) C[static_cast<int64_t>(r0_g) * N + col0] = arbi::streamk::out_cast<OutT>(facc[mi][ni][0]);
                    if (r1_g < M) C[static_cast<int64_t>(r1_g) * N + col0] = arbi::streamk::out_cast<OutT>(facc[mi][ni][2]);
                }
            } else {
                if (r0_g < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r0_g) * N + col0, facc[mi][ni][0]);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r0_g) * N + col0 + 1, facc[mi][ni][1]);
                }
                if (r1_g < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r1_g) * N + col0, facc[mi][ni][2]);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r1_g) * N + col0 + 1, facc[mi][ni][3]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// General TileK=64 Native INT4 (m16n8k64) Prefill GEMM:
//   - Handles all WeightGroupSize in {32, 64, 128, 256}, ActGroupSize <= WeightGroupSize
//   - Handles small-M tiles (TileM=32, 64, 128) and K % 128 != 0
//   - Supports PLANES=2 (bit-exact W4A8) and PLANES=1 (native W4A4)
// ---------------------------------------------------------------------------
template <int Planes, int WeightGroupSize, int ActGroupSize, int TileM, int TileN, int WarpsM, int WarpsN, int Stages, typename OutT, bool SplitK>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, (TileM == 128 && TileN == 128) ? 1 : 2)
void fractional_q4_prefill_i4_general_kernel(
    const uint8_t* __restrict__ A_plane0,
    const uint8_t* __restrict__ A_plane1,
    const float2* __restrict__ A_scale_sum,
    const uint8_t* __restrict__ w_packed,
    const half2* __restrict__ w_so,
    OutT* __restrict__ C,
    float* __restrict__ split_buf,
    int M,
    int N,
    int K,
    int N_pad16,
    int m_stride,
    int grid_m,
    int grid_n,
    int split_k)
{
    static_assert(Planes == 1 || Planes == 2);
    static_assert(ActGroupSize <= WeightGroupSize);
    constexpr int kTileK = 64;
    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWM = TileM / WarpsM;
    constexpr int kWN = TileN / WarpsN;
    constexpr int kMIters = kWM / 16;
    constexpr int kNIters = kWN / 8;
    constexpr int kAPlaneBytes = TileM * 32;
    constexpr int kASmemBytes = Planes * kAPlaneBytes;
    constexpr int kBSmemBytes = (TileN / 16) * 2 * 256;
    constexpr int kStageBytes = kASmemBytes + kBSmemBytes;
    constexpr int kGroupM = 16;

    static_assert(kWM % 16 == 0 && kWN % 8 == 0);
    static_assert(TileN % 16 == 0);

    const int linear_tile = static_cast<int>(blockIdx.x);
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_tile / group_tiles;
    const int first_m = group_id * kGroupM;
    const int gm_width = min(grid_m - first_m, kGroupM);
    const int in_group = linear_tile - group_id * group_tiles;
    const int bm = first_m + (in_group % gm_width);
    const int bn = in_group / gm_width;

    const int m_base = bm * TileM;
    const int n_base = bn * TileN;
    const int k_half = K >> 1;
    const int num_kt = (K + kTileK - 1) / kTileK;
    const int num_k32 = K >> 5;
    const int num_n16 = N_pad16 >> 4;

    int kt_start = 0;
    int kt_end = num_kt;
    if constexpr (SplitK) {
        const int sk = static_cast<int>(blockIdx.y);
        constexpr int kUnitKt = (WeightGroupSize > 64) ? (WeightGroupSize / 64) : 1;
        const int total_units = (num_kt + kUnitKt - 1) / kUnitKt;
        const int u0 = (sk * total_units) / split_k;
        const int u1 = ((sk + 1) * total_units) / split_k;
        kt_start = u0 * kUnitKt;
        kt_end = min(u1 * kUnitKt, num_kt);
        if (kt_start >= kt_end) return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WarpsN;
    const int wn = warp % WarpsN;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;

    auto load_stage = [&](int kt, int stage_idx) {
        uint8_t* st = smem + stage_idx * kStageBytes;
        uint8_t* smem_a0 = st;
        uint8_t* smem_b = st + kASmemBytes;
        const int k_byte_off = kt * 32;

        constexpr int kAPlaneChunks = TileM * 2;
        #pragma unroll
        for (int idx = tid; idx < kAPlaneChunks; idx += kNumThreads) {
            const int r = idx >> 1;
            const int c = idx & 1;
            const int sc = c ^ ((r >> 2) & 1);
            const int gr = m_base + r;
            const int gb = k_byte_off + (c << 4);
            const bool pred = (gr < M) && (gb + 16 <= k_half);
            const int dst_off = ((r << 1) + sc) << 4;
            const int64_t src_off = static_cast<int64_t>(pred ? gr : 0) * k_half + (pred ? gb : 0);
            detail::cp_async_16_pred(smem_a0 + dst_off, A_plane0 + src_off, pred);
            if constexpr (Planes == 2) {
                detail::cp_async_16_pred(smem_a0 + kAPlaneBytes + dst_off, A_plane1 + src_off, pred);
            }
        }

        constexpr int kBChunks = (TileN / 16) * 32;
        const int k32_base = kt * 2;
        #pragma unroll
        for (int idx = tid; idx < kBChunks; idx += kNumThreads) {
            const int n16_loc = idx >> 5;
            const int in_n16 = idx & 31;
            const int ks_loc = in_n16 >> 4;
            const int chunk16 = in_n16 & 15;
            const int n16_g = (n_base >> 4) + n16_loc;
            const int k32_g = k32_base + ks_loc;
            const bool pred = (n16_g < num_n16) && (k32_g < num_k32);
            const uint8_t* src = pred
                ? w_packed + (static_cast<int64_t>(n16_g) * num_k32 + k32_g) * 256 + (chunk16 << 4)
                : w_packed;
            detail::cp_async_16_cg_pred(smem_b + (idx << 4), src, pred);
        }
    };

    float facc[kMIters][kNIters][4];
    int32_t iacc0[kMIters][kNIters][4];
    int32_t iacc1[(Planes == 2) ? kMIters : 1][(Planes == 2) ? kNIters : 1][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;
            iacc0[mi][ni][0] = iacc0[mi][ni][1] = iacc0[mi][ni][2] = iacc0[mi][ni][3] = 0;
            if constexpr (Planes == 2) {
                iacc1[mi][ni][0] = iacc1[mi][ni][1] = iacc1[mi][ni][2] = iacc1[mi][ni][3] = 0;
            }
        }
    }

    auto flush_group = [&](int g_act, int g_w) {
        float2 as0[kMIters], as1[kMIters];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int r0 = m_base + wm * kWM + mi * 16 + g_lane;
            const int r1 = r0 + 8;
            as0[mi] = (r0 < M) ? __ldg(A_scale_sum + static_cast<int64_t>(g_act) * m_stride + r0)
                               : make_float2(0.0f, 0.0f);
            as1[mi] = (r1 < M) ? __ldg(A_scale_sum + static_cast<int64_t>(g_act) * m_stride + r1)
                               : make_float2(0.0f, 0.0f);
        }
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int col0 = n_base + wn * kWN + ni * 8 + t_lane * 2;
            const uint2 raw_so = (col0 < N_pad16)
                ? __ldg(reinterpret_cast<const uint2*>(w_so + static_cast<int64_t>(g_w) * N_pad16 + col0))
                : make_uint2(0u, 0u);
            const float2 so0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_so.x));
            const float2 so1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_so.y));
            const float s0 = so0.x, wo0 = s0 * (so0.y + 8.0f);
            const float s1 = so1.x, wo1 = s1 * (so1.y + 8.0f);
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                int32_t d0, d1, d2, d3;
                if constexpr (Planes == 2) {
                    d0 = (iacc0[mi][ni][0] << 4) + iacc1[mi][ni][0];
                    d1 = (iacc0[mi][ni][1] << 4) + iacc1[mi][ni][1];
                    d2 = (iacc0[mi][ni][2] << 4) + iacc1[mi][ni][2];
                    d3 = (iacc0[mi][ni][3] << 4) + iacc1[mi][ni][3];
                    iacc1[mi][ni][0] = iacc1[mi][ni][1] = iacc1[mi][ni][2] = iacc1[mi][ni][3] = 0;
                } else {
                    d0 = iacc0[mi][ni][0];
                    d1 = iacc0[mi][ni][1];
                    d2 = iacc0[mi][ni][2];
                    d3 = iacc0[mi][ni][3];
                }
                iacc0[mi][ni][0] = iacc0[mi][ni][1] = iacc0[mi][ni][2] = iacc0[mi][ni][3] = 0;
                facc[mi][ni][0] = fmaf(static_cast<float>(d0), s0 * as0[mi].x, fmaf(wo0, as0[mi].y, facc[mi][ni][0]));
                facc[mi][ni][1] = fmaf(static_cast<float>(d1), s1 * as0[mi].x, fmaf(wo1, as0[mi].y, facc[mi][ni][1]));
                facc[mi][ni][2] = fmaf(static_cast<float>(d2), s0 * as1[mi].x, fmaf(wo0, as1[mi].y, facc[mi][ni][2]));
                facc[mi][ni][3] = fmaf(static_cast<float>(d3), s1 * as1[mi].x, fmaf(wo1, as1[mi].y, facc[mi][ni][3]));
            }
        }
    };

    const int n_steps = kt_end - kt_start;
    #pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (s < n_steps) load_stage(kt_start + s, s);
        arbi::streamk::cp_async_commit_group();
    }

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kt = kt_start + step;
        const int cur = step % Stages;
        arbi::streamk::cp_async_wait_group<Stages - 2>();
        __syncthreads();

        const int next_step = step + Stages - 1;
        if (next_step < n_steps) load_stage(kt_start + next_step, next_step % Stages);
        arbi::streamk::cp_async_commit_group();

        const uint8_t* smem_a0 = smem + cur * kStageBytes;
        const uint8_t* smem_a1 = smem_a0 + kAPlaneBytes;
        const uint8_t* smem_b = smem_a0 + kASmemBytes;

        uint32_t a0_frag[kMIters][4];
        uint32_t a1_frag[(Planes == 2) ? kMIters : 1][4];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int r = wm * kWM + mi * 16 + (lane & 15);
            const int c = lane >> 4;
            const int sc = c ^ ((r >> 2) & 1);
            const int off = r * 32 + (sc << 4);
            arbi::streamk::ldmatrix_x4(a0_frag[mi][0], a0_frag[mi][1], a0_frag[mi][2], a0_frag[mi][3], smem_a0 + off);
            if constexpr (Planes == 2) {
                arbi::streamk::ldmatrix_x4(a1_frag[mi][0], a1_frag[mi][1], a1_frag[mi][2], a1_frag[mi][3], smem_a1 + off);
            }
        }

        uint32_t b0[kNIters], b1[kNIters];
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int n_sub = wn * kNIters + ni;
            const int word_off = (n_sub & 1) * 32 + lane;
            b0[ni] = reinterpret_cast<const uint32_t*>(smem_b + ((n_sub >> 1) * 2) * 256)[word_off] ^ 0x88888888u;
            b1[ni] = reinterpret_cast<const uint32_t*>(smem_b + ((n_sub >> 1) * 2 + 1) * 256)[word_off] ^ 0x88888888u;
        }

        if constexpr (ActGroupSize == 32) {
            constexpr int kWDiv = WeightGroupSize / 32;
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                uint32_t a0_sub[4] = {a0_frag[mi][0], a0_frag[mi][1], 0u, 0u};
                uint32_t a1_sub[4];
                if constexpr (Planes == 2) {
                    a1_sub[0] = a1_frag[mi][0];
                    a1_sub[1] = a1_frag[mi][1];
                    a1_sub[2] = 0u;
                    a1_sub[3] = 0u;
                }
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    i4_detail::mma_m16n8k64_s4_s4(iacc0[mi][ni], a0_sub, b0[ni], 0u);
                    if constexpr (Planes == 2) {
                        i4_detail::mma_m16n8k64_u4_s4(iacc1[mi][ni], a1_sub, b0[ni], 0u);
                    }
                }
            }
            flush_group(kt * 2, (kt * 2) / kWDiv);

            if (kt * 2 + 1 < num_k32) {
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    uint32_t a0_sub[4] = {a0_frag[mi][2], a0_frag[mi][3], 0u, 0u};
                    uint32_t a1_sub[4];
                    if constexpr (Planes == 2) {
                        a1_sub[0] = a1_frag[mi][2];
                        a1_sub[1] = a1_frag[mi][3];
                        a1_sub[2] = 0u;
                        a1_sub[3] = 0u;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        i4_detail::mma_m16n8k64_s4_s4(iacc0[mi][ni], a0_sub, b1[ni], 0u);
                        if constexpr (Planes == 2) {
                            i4_detail::mma_m16n8k64_u4_s4(iacc1[mi][ni], a1_sub, b1[ni], 0u);
                        }
                    }
                }
                flush_group(kt * 2 + 1, (kt * 2 + 1) / kWDiv);
            }
        } else {
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    i4_detail::mma_m16n8k64_s4_s4(iacc0[mi][ni], a0_frag[mi], b0[ni], b1[ni]);
                    if constexpr (Planes == 2) {
                        i4_detail::mma_m16n8k64_u4_s4(iacc1[mi][ni], a1_frag[mi], b0[ni], b1[ni]);
                    }
                }
            }
            if constexpr (ActGroupSize == 64) {
                flush_group(kt, (kt * 64) / WeightGroupSize);
            } else if constexpr (ActGroupSize == 128) {
                if ((kt & 1) == 1 || kt + 1 == kt_end) flush_group(kt >> 1, ((kt >> 1) * 128) / WeightGroupSize);
            } else if constexpr (ActGroupSize == 256) {
                if ((kt & 3) == 3 || kt + 1 == kt_end) flush_group(kt >> 2, kt >> 2);
            }
        }
    }
    arbi::streamk::cp_async_wait_group<0>();

    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        const int r0 = m_base + wm * kWM + mi * 16 + g_lane;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int col0 = n_base + wn * kWN + ni * 8 + t_lane * 2;
            if (col0 >= N) continue;
            if constexpr (!SplitK) {
                if (col0 + 1 < N) {
                    if (r0 < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r0) * N + col0, facc[mi][ni][0], facc[mi][ni][1]);
                    if (r1 < M) arbi::streamk::out_store2(C + static_cast<int64_t>(r1) * N + col0, facc[mi][ni][2], facc[mi][ni][3]);
                } else {
                    if (r0 < M) C[static_cast<int64_t>(r0) * N + col0] = arbi::streamk::out_cast<OutT>(facc[mi][ni][0]);
                    if (r1 < M) C[static_cast<int64_t>(r1) * N + col0] = arbi::streamk::out_cast<OutT>(facc[mi][ni][2]);
                }
            } else {
                if (r0 < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r0) * N + col0, facc[mi][ni][0]);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r0) * N + col0 + 1, facc[mi][ni][1]);
                }
                if (r1 < M) {
                    atomicAdd(split_buf + static_cast<int64_t>(r1) * N + col0, facc[mi][ni][2]);
                    if (col0 + 1 < N) atomicAdd(split_buf + static_cast<int64_t>(r1) * N + col0 + 1, facc[mi][ni][3]);
                }
            }
        }
    }
}

}  // namespace arbi::fq4
