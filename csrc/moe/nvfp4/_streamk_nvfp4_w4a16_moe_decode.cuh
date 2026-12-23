// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Blackwell (sm_120a / sm_121a) High-Throughput W4A16 NVFP4 MoE Decode &
// Small-Batch Verify Kernels (T = 1..64, zero activation quantization).
//
// Two specialized paths, both 100% CUDAGraph-safe & bit-exact deterministic:
//
// Path A (T == 1, 2 PDL-chained launches, zero route-plan, zero slot_out, zero tickets):
//   1. w4a16_moe_t1_gate_up_kernel:
//      16B coalesced L2::128B weight loads + 2B scale loads (2 blocks of 16),
//      double-buffered in registers, native cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2,
//      dual-accumulator __hfma2 contraction, fused activation.
//   2. w4a16_moe_t1_down_combine_kernel:
//      Half-warp (inter < 1024) or full-warp (inter >= 1024) per output channel,
//      zero SMEM copy of H (L1/L2 cached), pre-PDL-wait weight prefetch for q=0,
//      double-buffered across q=0..top_k-1, deterministic FP32 weighted sum +
//      optional shared residual add.
//
// Path B (T >= 2, 3 PDL-chained launches, K_CHUNK=256 full-cacheline cp.async.cg.L2::128B):
//   1. w4a16_moe_plan_kernel:
//      Single-CTA routing histogram + TT=8 tile plan + optional BF16->FP16 x cast.
//   2. w4a16_moe_gate_up_kernel<K_CHUNK, NS>:
//      When K % 256 == 0: K_CHUNK=256, NS=3 (128B = 1 full L2 cache line per row,
//      16B vectorized cp.async.cg for scales, 2x fewer __syncthreads() barriers,
//      packed (ra, rb) UE4M3 scale decode, transposed m16n8k16 FP16 MMA).
//      When K % 256 == 128: K_CHUNK=128, NS=6 fallback.
//   3. w4a16_moe_down_combine_kernel<K_CHUNK, NS, OutT, HasShared>:
//      Pre-PDL-wait weight prefetch + K_CHUNK=256/128 cp.async.cg.L2::128B +
//      compact BF16 slot_out (2x less L2 combine traffic, full FP32 dynamic range) +
//      self-resetting ticket deterministic weighted combine + optional shared add.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"

namespace arbi_streamk_nvfp4 {

constexpr int kW4A16TT = 8;
constexpr int kW4A16Rows = 64;
constexpr int kW4A16Threads = 128;
constexpr int kW4A16MaxExperts = 512;

constexpr int kActSilu = 0;
constexpr int kActSoftcap = 3;
constexpr int kActClamped = 4;
constexpr int kActClampedShifted = 5;
constexpr int kActClampedRelu2 = 6;

template <int KChunk, int NS, bool IsMxFp4 = false>
struct W4A16StageCfg {
    static constexpr int k_chunk = KChunk;
    static constexpr int ns = NS;
    static constexpr int code_b = KChunk / 2;                    // 128 (K256) or 64 (K128)
    static constexpr int scale_b = KChunk / (IsMxFp4 ? 32 : 16); // 4/8 (MX4) or 8/16 (NV4)
    static constexpr int w_code_bytes = kW4A16Rows * code_b;     // 8192 (K256) or 4096 (K128)
    static constexpr int w_scale_bytes = kW4A16Rows * scale_b;   // 256/512 (MX4) or 512/1024 (NV4)
    static constexpr int w_slot = w_code_bytes + w_scale_bytes;
    static constexpr int ast = KChunk * 2 + 16;                  // 528 (K256) or 272 (K128)
    static constexpr int a_slot = kW4A16TT * ast;                // 4224 (K256) or 2176 (K128)
    static constexpr int slot = w_slot + a_slot;
    static constexpr int smem_bytes = NS * slot;
    static_assert(w_slot % 16 == 0 && slot % 16 == 0, "stage alignment");
};

// ---------------------------------------------------------------------------
// Blackwell hardware primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t w4a16_smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void w4a16_cp_async16(void* dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(w4a16_smem_u32(dst)),
                 "l"(src)
                 : "memory");
}

__device__ __forceinline__ void w4a16_cp_async16_w(void* dst, const void* src)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(w4a16_smem_u32(dst)),
                 "l"(src)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(w4a16_smem_u32(dst)),
                 "l"(src)
                 : "memory");
#endif
}

__device__ __forceinline__ void w4a16_cp_async8(void* dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(w4a16_smem_u32(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void w4a16_cp_async4(void* dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(w4a16_smem_u32(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void w4a16_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void w4a16_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ uint4 w4a16_ldg_u4_l2_128b(const uint4* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4 w4a16_ldg_u4_evict_l2_128b(const uint4* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t w4a16_e2m1x2_f16x2(uint8_t b)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    const uint16_t in16 = static_cast<uint16_t>(b);
    asm("{"
        " .reg .b8 b_lo, b_hi;\n"
        " mov.b16 {b_lo, b_hi}, %1;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b_lo;\n"
        "}"
        : "=r"(out)
        : "h"(in16));
    return out;
#else
    const uint32_t sel = (b & 0x07u) | (((b >> 4) & 0x07u) << 4);
    const uint32_t hi2 = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    const uint32_t s_lo = (static_cast<uint32_t>(b) & 0x08u) << 12;
    const uint32_t s_hi = (static_cast<uint32_t>(b) & 0x80u) << 24;
    return (((hi2 & 0xFFu) << 8) | s_lo) | (((hi2 & 0xFF00u) << 16) | s_hi);
#endif
}

__device__ __forceinline__ uint32_t w4a16_e4m3x2_f16x2(uint16_t packed_u16)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed_u16));
    return out;
#else
    auto cvt1 = [](uint8_t b) -> __half {
        const uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
        const uint32_t e = (b >> 3) & 0x0Fu;
        const uint32_t m = b & 0x07u;
        if (e == 0) {
            const float v = static_cast<float>(m) * (1.0f / 512.0f);
            return __float2half_rn(s ? -v : v);
        }
        const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
        return __float2half_rn(__uint_as_float(bits));
    };
    const __half2 h2 = __halves2half2(
        cvt1(static_cast<uint8_t>(packed_u16 & 0xFFu)),
        cvt1(static_cast<uint8_t>(packed_u16 >> 8)));
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ float dot16_fp8_f16(
    const uint4& w16, const uint4& x0, const uint4& x1)
{
    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
    const uint32_t d0 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.x));
    const uint32_t d1 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.x >> 16));
    const uint32_t d2 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.y));
    const uint32_t d3 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.y >> 16));
    const uint32_t d4 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.z));
    const uint32_t d5 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.z >> 16));
    const uint32_t d6 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.w));
    const uint32_t d7 = w4a16_e4m3x2_f16x2(static_cast<uint16_t>(w16.w >> 16));

    __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&d0), hx0[0]);
    __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&d1), hx0[1]);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d2), hx0[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d3), hx0[3], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d4), hx1[0], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d5), hx1[1], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d6), hx1[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d7), hx1[3], a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}

__device__ __forceinline__ uint32_t w4a16_ue4m3x2_f16x2(uint16_t packed_u16)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("{"
        " .reg .b32 z;\n"
        " cvt.rn.f16x2.e4m3x2 %0, %1;\n"
        " and.b32 %0, %0, 0x7FFF7FFF;\n"
        " mov.b32 z, 0;\n"
        " max.f16x2 %0, %0, z;\n"
        "}"
        : "=r"(out)
        : "h"(packed_u16));
    return out;
#else
    (void)packed_u16;
    return 0x3C003C00u;
#endif
}

__device__ __forceinline__ float w4a16_ue8m0_f32(uint8_t e)
{
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ uint32_t w4a16_ue8m0_f16x2(uint8_t e)
{
    const __half2 h2 = __float2half2_rn(w4a16_ue8m0_f32(e));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t w4a16_hmul2_u32(uint32_t a, uint32_t b)
{
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ void w4a16_mma_m16n8k16_f16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ float w4a16_activation(
    float g, float u, int act, float p0, float p1, float inv_p0, float inv_p1)
{
    if (act == kActSoftcap) {
        const float sg = p0 * tanhf(g * inv_p0);
        const float sig = 1.0f / (1.0f + expf(-g));
        const float su = p1 * tanhf(u * inv_p1);
        return __fmul_rn(__fmul_rn(sg, sig), su);
    }
    if (act == kActClampedRelu2) {
        const float cs = p0 > 0.0f ? p0 : 16.0f;
        const float clamped = __bfloat162float(__float2bfloat16_rn(cs * tanhf(g * inv_p0)));
        const float r = clamped > 0.0f ? clamped : 0.0f;
        return r * r;
    }
    if (act == kActClamped || act == kActClampedShifted) {
        const float gc = g > p0 ? p0 : g;
        const float uc = u > p0 ? p0 : (u < -p0 ? -p0 : u);
        return gc * (1.0f / (1.0f + expf(-p1 * gc))) *
               (uc + (act == kActClampedShifted ? 1.0f : 0.0f));
    }
    return g * (1.0f / (1.0f + expf(-g))) * u;
}

template <typename T>
__device__ __forceinline__ float w4a16_load_scalar_f32(const T* ptr);

template <>
__device__ __forceinline__ float w4a16_load_scalar_f32<__nv_bfloat16>(const __nv_bfloat16* ptr)
{
    return __bfloat162float(*ptr);
}

template <>
__device__ __forceinline__ float w4a16_load_scalar_f32<__half>(const __half* ptr)
{
    return __half2float(*ptr);
}

template <>
__device__ __forceinline__ float w4a16_load_scalar_f32<float>(const float* ptr)
{
    return *ptr;
}

template <typename T>
__device__ __forceinline__ void w4a16_store_scalar_f32(T* ptr, float v);

template <>
__device__ __forceinline__ void w4a16_store_scalar_f32<__nv_bfloat16>(__nv_bfloat16* ptr, float v)
{
    *ptr = __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ void w4a16_store_scalar_f32<__half>(__half* ptr, float v)
{
    *ptr = __float2half_rn(v);
}

template <>
__device__ __forceinline__ void w4a16_store_scalar_f32<float>(float* ptr, float v)
{
    *ptr = v;
}

// ---------------------------------------------------------------------------
// Path A helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dot8_e2m1_f32(uint32_t w4, const uint4& x_u4)
{
    const __half2* hx = reinterpret_cast<const __half2*>(&x_u4);
    float acc = 0.0f;
    {
        const uint32_t d = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w4));
        const float2 p = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d), hx[0]));
        acc += p.x + p.y;
    }
    {
        const uint32_t d = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w4 >> 8));
        const float2 p = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d), hx[1]));
        acc += p.x + p.y;
    }
    {
        const uint32_t d = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w4 >> 16));
        const float2 p = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d), hx[2]));
        acc += p.x + p.y;
    }
    {
        const uint32_t d = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w4 >> 24));
        const float2 p = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d), hx[3]));
        acc += p.x + p.y;
    }
    return acc;
}

__device__ __forceinline__ float dot32_nvfp4_f16_fast_regs(
    const uint4& w16, uint16_t sc2,
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3)
{
    const uint32_t sc_h2_u = w4a16_ue4m3x2_f16x2(sc2);
    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2_u));

    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);

    const uint32_t d0 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x));
    const uint32_t d1 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 8));
    const uint32_t d2 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 16));
    const uint32_t d3 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 24));
    const uint32_t d4 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y));
    const uint32_t d5 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 8));
    const uint32_t d6 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 16));
    const uint32_t d7 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 24));

    __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&d0), hx0[0]);
    __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&d1), hx0[1]);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d2), hx0[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d3), hx0[3], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d4), hx1[0], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d5), hx1[1], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d6), hx1[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d7), hx1[3], a1);
    const float2 f0 = __half22float2(__hadd2(a0, a1));

    const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
    const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

    const uint32_t e0 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z));
    const uint32_t e1 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 8));
    const uint32_t e2 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 16));
    const uint32_t e3 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 24));
    const uint32_t e4 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w));
    const uint32_t e5 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 8));
    const uint32_t e6 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 16));
    const uint32_t e7 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 24));

    __half2 b0 = __hmul2(*reinterpret_cast<const __half2*>(&e0), hx2[0]);
    __half2 b1 = __hmul2(*reinterpret_cast<const __half2*>(&e1), hx2[1]);
    b0 = __hfma2(*reinterpret_cast<const __half2*>(&e2), hx2[2], b0);
    b1 = __hfma2(*reinterpret_cast<const __half2*>(&e3), hx2[3], b1);
    b0 = __hfma2(*reinterpret_cast<const __half2*>(&e4), hx3[0], b0);
    b1 = __hfma2(*reinterpret_cast<const __half2*>(&e5), hx3[1], b1);
    b0 = __hfma2(*reinterpret_cast<const __half2*>(&e6), hx3[2], b0);
    b1 = __hfma2(*reinterpret_cast<const __half2*>(&e7), hx3[3], b1);
    const float2 f1 = __half22float2(__hadd2(b0, b1));

    return fmaf(f0.x + f0.y, sf.x, (f1.x + f1.y) * sf.y);
}

__device__ __forceinline__ float dot32_nvfp4_f16_fast(
    const uint4& w16, uint16_t sc2, const uint4* __restrict__ x_u4)
{
    return dot32_nvfp4_f16_fast_regs(w16, sc2, x_u4[0], x_u4[1], x_u4[2], x_u4[3]);
}

__device__ __forceinline__ float dot32_nvfp4_f16_f32acc_regs(
    const uint4& w16, uint16_t sc2,
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3)
{
    const uint32_t sc_h2_u = w4a16_ue4m3x2_f16x2(sc2);
    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2_u));
    const float b0 = dot8_e2m1_f32(w16.x, x0) + dot8_e2m1_f32(w16.y, x1);
    const float b1 = dot8_e2m1_f32(w16.z, x2) + dot8_e2m1_f32(w16.w, x3);
    return fmaf(b0, sf.x, b1 * sf.y);
}

__device__ __forceinline__ float dot32_nvfp4_f16_f32acc(
    const uint4& w16, uint16_t sc2, const uint4* __restrict__ x_u4)
{
    return dot32_nvfp4_f16_f32acc_regs(w16, sc2, x_u4[0], x_u4[1], x_u4[2], x_u4[3]);
}

__device__ __forceinline__ float dot32_mxfp4_f16_fast_regs(
    const uint4& w16, uint8_t sc_ue8m0,
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3)
{
    const float sf = w4a16_ue8m0_f32(sc_ue8m0);
    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
    const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
    const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

    const uint32_t d0 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x));
    const uint32_t d1 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 8));
    const uint32_t d2 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 16));
    const uint32_t d3 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 24));
    const uint32_t d4 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y));
    const uint32_t d5 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 8));
    const uint32_t d6 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 16));
    const uint32_t d7 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 24));
    const uint32_t e0 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z));
    const uint32_t e1 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 8));
    const uint32_t e2 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 16));
    const uint32_t e3 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 24));
    const uint32_t e4 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w));
    const uint32_t e5 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 8));
    const uint32_t e6 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 16));
    const uint32_t e7 = w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 24));

    __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&d0), hx0[0]);
    __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&d1), hx0[1]);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d2), hx0[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d3), hx0[3], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d4), hx1[0], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d5), hx1[1], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&d6), hx1[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&d7), hx1[3], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&e0), hx2[0], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&e1), hx2[1], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&e2), hx2[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&e3), hx2[3], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&e4), hx3[0], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&e5), hx3[1], a1);
    a0 = __hfma2(*reinterpret_cast<const __half2*>(&e6), hx3[2], a0);
    a1 = __hfma2(*reinterpret_cast<const __half2*>(&e7), hx3[3], a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return (f.x + f.y) * sf;
}

__device__ __forceinline__ float dot32_mxfp4_f16_fast(
    const uint4& w16, uint8_t sc_ue8m0, const uint4* __restrict__ x_u4)
{
    return dot32_mxfp4_f16_fast_regs(w16, sc_ue8m0, x_u4[0], x_u4[1], x_u4[2], x_u4[3]);
}

__device__ __forceinline__ float dot32_mxfp4_f16_f32acc_regs(
    const uint4& w16, uint8_t sc_ue8m0,
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3)
{
    const float sf = w4a16_ue8m0_f32(sc_ue8m0);
    const float b0 = dot8_e2m1_f32(w16.x, x0) + dot8_e2m1_f32(w16.y, x1);
    const float b1 = dot8_e2m1_f32(w16.z, x2) + dot8_e2m1_f32(w16.w, x3);
    return (b0 + b1) * sf;
}

__device__ __forceinline__ float dot32_mxfp4_f16_f32acc(
    const uint4& w16, uint8_t sc_ue8m0, const uint4* __restrict__ x_u4)
{
    return dot32_mxfp4_f16_f32acc_regs(w16, sc_ue8m0, x_u4[0], x_u4[1], x_u4[2], x_u4[3]);
}

// ---------------------------------------------------------------------------
// Path A1: Small-Batch (T = 1..2) Gate/Up (or NonGated w1) + Fused Activation
//          + Optional Fused Shared Expert (blockIdx.y == top_k) + Shared Gate
// ---------------------------------------------------------------------------
constexpr int kShFmtFp4 = 0;  // NVFP4 / MXFP4 (matches kernel IsMxFp4)
constexpr int kShFmtF16 = 1;  // Dense FP16
constexpr int kShFmtFp8 = 2;  // Dense FP8 E4M3FN (optional per-row or block-128 fp32 scale)

struct W4A16SharedParams {
    const uint8_t* w13_code;
    const uint8_t* w13_scale;
    const float* w13_gs;
    int w13_groups;
    const float* w13_fp8_scale;  // optional fp32 [rows] (k_blocks==1) or [rows, K/128] (>1)
    int w13_fp8_k_blocks;
    const uint8_t* w2_code;
    const uint8_t* w2_scale;
    const float* w2_gs;
    int w2_groups;
    const float* w2_fp8_scale;   // optional fp32 [H] (k_blocks==1) or [H, sh_inter/128] (>1)
    int w2_fp8_k_blocks;
    const void* gate_w;          // optional [K] bf16/fp16 vector
    bool gate_bf16;
    int sh_fmt;                  // kShFmtFp4, kShFmtF16, or kShFmtFp8
    int sh_inter;
    __half* sh_h;                // [T, sh_inter]
    float* sh_gate_val;          // [T]
    __nv_bfloat16* sh_out;       // [T, H] (Path B fused shared_expert down output)
};

template <bool IsBf16, bool IsMxFp4 = false, bool NonGated = false>
__global__ __launch_bounds__(128, 6) void w4a16_moe_t1_gate_up_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const uint16_t* __restrict__ X,
    __half* __restrict__ H,
    int K,
    int inter,
    int top_k,
    int n_experts,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1,
    W4A16SharedParams sh,
    int sh_ctas,
    int routed_ctas_per_e)
{
    extern __shared__ __align__(16) uint8_t smem[];
    __half2* s_xh2 = reinterpret_cast<__half2*>(smem);
    const uint4* s_xu4 = reinterpret_cast<const uint4*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u = static_cast<int>(blockIdx.x);
    const int t_idx = static_cast<int>(blockIdx.y);
    const bool is_shared = (u < sh_ctas);
    int q = top_k;
    int ch = 0;
    if (is_shared) {
        ch = u * 4 + warp;
    } else {
        const int ru = u - sh_ctas;
        q = ru / routed_ctas_per_e;
        const int ch_blk = ru - q * routed_ctas_per_e;
        ch = ch_blk * 4 + warp;
    }
    const int cur_inter = is_shared ? sh.sh_inter : inter;

    arbi_pdl_wait();

    const uint16_t* x_row = X + static_cast<size_t>(t_idx) * K;
    const int slot = t_idx * top_k + q;
    const int e = is_shared ? 0 : topk_ids[slot];

    if (is_shared && u == 0 && sh.gate_w != nullptr && warp == 0) {
        float gsum = 0.0f;
        for (int col = lane * 2; col < K; col += 64) {
            float x0, x1, w0, w1;
            if constexpr (IsBf16) {
                const float2 xf = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(x_row + col));
                x0 = xf.x; x1 = xf.y;
            } else {
                const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(x_row + col));
                x0 = xf.x; x1 = xf.y;
            }
            if (sh.gate_bf16) {
                const float2 wf = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(
                        reinterpret_cast<const uint16_t*>(sh.gate_w) + col));
                w0 = wf.x; w1 = wf.y;
            } else {
                const float2 wf = __half22float2(
                    *reinterpret_cast<const __half2*>(
                        reinterpret_cast<const uint16_t*>(sh.gate_w) + col));
                w0 = wf.x; w1 = wf.y;
            }
            gsum = fmaf(x0, w0, fmaf(x1, w1, gsum));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
        }
        if (lane == 0) {
            sh.sh_gate_val[t_idx] = __fdividef(1.0f, 1.0f + __expf(-gsum));
        }
    }

    if (ch >= cur_inter) {
        arbi_pdl_release();
        return;
    }

    __half* h_out = is_shared ? (sh.sh_h + static_cast<size_t>(t_idx) * sh.sh_inter)
                              : (H + static_cast<size_t>(slot) * inter);
    if (!is_shared && (e < 0 || e >= n_experts)) {
        if (lane == 0) {
            h_out[ch] = __float2half_rn(0.0f);
        }
        arbi_pdl_release();
        return;
    }

    const int k2 = K >> 1;
    if constexpr (IsBf16) {
        const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x_row);
        for (int i = tid; i < k2; i += 128) {
            const float2 f = __bfloat1622float2(x_bf2[i]);
            s_xh2[i] = __floats2half2_rn(f.x, f.y);
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
        uint4* s_u4 = reinterpret_cast<uint4*>(smem);
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += 128) {
            s_u4[i] = x_u4[i];
        }
    }
    __syncthreads();

    const size_t code_row_b = static_cast<size_t>(K >> 1);
    const size_t scale_row_b = static_cast<size_t>(K >> (IsMxFp4 ? 5 : 4));
    const size_t n_rows_e = static_cast<size_t>(NonGated ? cur_inter : (2 * cur_inter));
    const uint8_t* wc = is_shared
                            ? sh.w13_code
                            : (w_code + static_cast<size_t>(e) * n_rows_e * code_row_b);
    const uint8_t* ws = is_shared
                            ? sh.w13_scale
                            : (w_scale + static_cast<size_t>(e) * n_rows_e * scale_row_b);

    const int n_blk32 = K >> 5;
    const float* cur_gs = is_shared ? sh.w13_gs : w_gs;
    const int cur_groups = is_shared ? sh.w13_groups : w_groups;
    const float sg = cur_gs != nullptr ? cur_gs[static_cast<size_t>(e) * cur_groups] : 1.0f;
    const float su =
        cur_gs != nullptr ? cur_gs[static_cast<size_t>(e) * cur_groups + (cur_groups > 1 ? 1 : 0)]
                          : 1.0f;

    using ScElemT = std::conditional_t<IsMxFp4, uint8_t, uint16_t>;
    float out_hv = 0.0f;
    if (is_shared && sh.sh_fmt == kShFmtF16) {
        const int k_u4 = K >> 3;
        const uint4* wc_f16 = reinterpret_cast<const uint4*>(sh.w13_code);
        const uint4* wcg = wc_f16 + static_cast<size_t>(ch) * k_u4;
        const uint4* wcu =
            NonGated ? nullptr : (wc_f16 + static_cast<size_t>(cur_inter + ch) * k_u4);
        __half2 ag0 = __float2half2_rn(0.0f);
        __half2 ag1 = __float2half2_rn(0.0f);
        __half2 au0 = __float2half2_rn(0.0f);
        __half2 au1 = __float2half2_rn(0.0f);
#pragma unroll 2
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 xv = s_xu4[i];
            const __half2* hx = reinterpret_cast<const __half2*>(&xv);
            const uint4 wg = w4a16_ldg_u4_evict_l2_128b(wcg + i);
            const __half2* hwg = reinterpret_cast<const __half2*>(&wg);
            ag0 = __hfma2(hwg[0], hx[0], ag0);
            ag1 = __hfma2(hwg[1], hx[1], ag1);
            ag0 = __hfma2(hwg[2], hx[2], ag0);
            ag1 = __hfma2(hwg[3], hx[3], ag1);
            if constexpr (!NonGated) {
                const uint4 wu = w4a16_ldg_u4_evict_l2_128b(wcu + i);
                const __half2* hwu = reinterpret_cast<const __half2*>(&wu);
                au0 = __hfma2(hwu[0], hx[0], au0);
                au1 = __hfma2(hwu[1], hx[1], au1);
                au0 = __hfma2(hwu[2], hx[2], au0);
                au1 = __hfma2(hwu[3], hx[3], au1);
            }
        }
        const float2 fg = __half22float2(__hadd2(ag0, ag1));
        float acc_g = fg.x + fg.y;
        float acc_u = 0.0f;
        if constexpr (!NonGated) {
            const float2 fu = __half22float2(__hadd2(au0, au1));
            acc_u = fu.x + fu.y;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            if constexpr (!NonGated) {
                acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
            }
        }
        out_hv =
            w4a16_activation(acc_g, NonGated ? 0.0f : acc_u, act, p0, p1, inv_p0, inv_p1);
    } else if (is_shared && sh.sh_fmt == kShFmtFp8) {
        const int k_u4 = K >> 4;  // 16 FP8 weights per uint4
        const uint4* wc_fp8 = reinterpret_cast<const uint4*>(sh.w13_code);
        const bool has_blk_sc = (sh.w13_fp8_scale != nullptr && sh.w13_fp8_k_blocks > 1);
        const bool has_row_sc = (sh.w13_fp8_scale != nullptr && sh.w13_fp8_k_blocks == 1);
        const uint4* wcg = wc_fp8 + static_cast<size_t>(ch) * k_u4;
        const uint4* wcu =
            NonGated ? nullptr : (wc_fp8 + static_cast<size_t>(cur_inter + ch) * k_u4);
        const float* scg_row =
            has_blk_sc ? (sh.w13_fp8_scale + static_cast<size_t>(ch) * sh.w13_fp8_k_blocks)
                       : nullptr;
        const float* scu_row =
            (has_blk_sc && !NonGated)
                ? (sh.w13_fp8_scale + static_cast<size_t>(cur_inter + ch) * sh.w13_fp8_k_blocks)
                : nullptr;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        if (lane < k_u4) {
            uint4 wg_cur = w4a16_ldg_u4_evict_l2_128b(wcg + lane);
            uint4 wu_cur = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!NonGated) {
                wu_cur = w4a16_ldg_u4_evict_l2_128b(wcu + lane);
            }
            #pragma unroll 1
            for (int i = lane; i < k_u4; i += 32) {
                uint4 wg_nxt, wu_nxt;
                if (i + 32 < k_u4) {
                    wg_nxt = w4a16_ldg_u4_evict_l2_128b(wcg + i + 32);
                    if constexpr (!NonGated) {
                        wu_nxt = w4a16_ldg_u4_evict_l2_128b(wcu + i + 32);
                    }
                }
                const uint4 x0 = s_xu4[2 * i];
                const uint4 x1 = s_xu4[2 * i + 1];
                const float dg = dot16_fp8_f16(wg_cur, x0, x1);
                acc_g += has_blk_sc ? (dg * __ldg(scg_row + (i >> 3))) : dg;
                if constexpr (!NonGated) {
                    const float du = dot16_fp8_f16(wu_cur, x0, x1);
                    acc_u += has_blk_sc ? (du * __ldg(scu_row + (i >> 3))) : du;
                }
                if (i + 32 < k_u4) {
                    wg_cur = wg_nxt;
                    if constexpr (!NonGated) {
                        wu_cur = wu_nxt;
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            if constexpr (!NonGated) {
                acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
            }
        }
        const float rg = has_row_sc ? __ldg(sh.w13_fp8_scale + ch) : 1.0f;
        const float ru =
            (has_row_sc && !NonGated) ? __ldg(sh.w13_fp8_scale + cur_inter + ch) : 1.0f;
        out_hv = w4a16_activation(
            __fmul_rn(acc_g, sg * rg), NonGated ? 0.0f : __fmul_rn(acc_u, su * ru), act, p0, p1,
            inv_p0, inv_p1);
    } else {
        // Zero-spill 1-channel-per-warp (4 ch/CTA) double-buffered K-loop:
        // doubles CTA occupancy (e.g. 1024 CTAs = 6 CTAs/SM on 170-SM sm_120)
        // with <48 regs/thread and zero local-memory spills.
        const uint4* wcg =
            reinterpret_cast<const uint4*>(wc + static_cast<size_t>(ch) * code_row_b);
        const ScElemT* wsg =
            reinterpret_cast<const ScElemT*>(ws + static_cast<size_t>(ch) * scale_row_b);
        const uint4* wcu =
            NonGated ? nullptr
                     : reinterpret_cast<const uint4*>(
                           wc + static_cast<size_t>(cur_inter + ch) * code_row_b);
        const ScElemT* wsu =
            NonGated ? nullptr
                     : reinterpret_cast<const ScElemT*>(
                           ws + static_cast<size_t>(cur_inter + ch) * scale_row_b);

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        if (lane < n_blk32) {
            uint4 wg_cur = w4a16_ldg_u4_evict_l2_128b(wcg + lane);
            ScElemT sg_cur = __ldg(wsg + lane);
            uint4 wu_cur = make_uint4(0u, 0u, 0u, 0u);
            ScElemT su_cur = 0;
            if constexpr (!NonGated) {
                wu_cur = w4a16_ldg_u4_evict_l2_128b(wcu + lane);
                su_cur = __ldg(wsu + lane);
            }

            #pragma unroll 1
            for (int b = lane; b < n_blk32; b += 32) {
                uint4 wg_nxt, wu_nxt;
                ScElemT sg_nxt, su_nxt;
                if (b + 32 < n_blk32) {
                    wg_nxt = w4a16_ldg_u4_evict_l2_128b(wcg + b + 32);
                    sg_nxt = __ldg(wsg + b + 32);
                    if constexpr (!NonGated) {
                        wu_nxt = w4a16_ldg_u4_evict_l2_128b(wcu + b + 32);
                        su_nxt = __ldg(wsu + b + 32);
                    }
                }
                const uint4* xb = s_xu4 + b * 4;
                if constexpr (IsMxFp4) {
                    acc_g += dot32_mxfp4_f16_fast(wg_cur, sg_cur, xb);
                    if constexpr (!NonGated) {
                        acc_u += dot32_mxfp4_f16_fast(wu_cur, su_cur, xb);
                    }
                } else {
                    acc_g += dot32_nvfp4_f16_fast(wg_cur, sg_cur, xb);
                    if constexpr (!NonGated) {
                        acc_u += dot32_nvfp4_f16_fast(wu_cur, su_cur, xb);
                    }
                }
                if (b + 32 < n_blk32) {
                    wg_cur = wg_nxt;
                    sg_cur = sg_nxt;
                    if constexpr (!NonGated) {
                        wu_cur = wu_nxt;
                        su_cur = su_nxt;
                    }
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            if constexpr (!NonGated) {
                acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
            }
        }
        out_hv = w4a16_activation(
            __fmul_rn(acc_g, sg), NonGated ? 0.0f : __fmul_rn(acc_u, su), act, p0, p1, inv_p0,
            inv_p1);
    }

    if (lane == 0) {
        h_out[ch] = __float2half_rn(out_hv);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path A2: Small-Batch (T = 1..2) Down + Deterministic Weighted Combine
//          + Optional Fused Shared Expert Down (in registers!)
//          1D grid balanced across exact sm_count (contiguous channel slices per CTA)
//          to eliminate multi-wave SM load imbalance (e.g. 256 CTAs on 170-SM RTX 5090).
// ---------------------------------------------------------------------------
template <typename OutT, bool HalfWarp, bool HasShared, bool FastF16Acc, bool IsMxFp4 = false>
__global__ __launch_bounds__(128, 6) void w4a16_moe_t1_down_combine_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ H,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int inter,
    int H_dim,
    int T,
    W4A16SharedParams sh)
{
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kGroupLanes = HalfWarp ? 16 : 32;
    constexpr int kChPerCta = 128 / kGroupLanes;
    const int grp = tid / kGroupLanes;
    const int lane = tid & (kGroupLanes - 1);

    const int total_ch = T * H_dim;
    const int G = static_cast<int>(gridDim.x);
    const int b = static_cast<int>(blockIdx.x);
    const int base_per_cta = total_ch / G;
    const int rem = total_ch - base_per_cta * G;
    const int ch_start = b * base_per_cta + (b < rem ? b : rem);
    const int ch_end = ch_start + base_per_cta + (b < rem ? 1 : 0);

    const size_t code_row_b = static_cast<size_t>(inter >> 1);
    const size_t scale_row_b = static_cast<size_t>(inter >> (IsMxFp4 ? 5 : 4));
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_row_b;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_row_b;
    const int n_blk32 = inter >> 5;
    const int h_u4_stride = inter >> 3;
    const int per_group = H_dim / w_groups;

    using ScElemT = std::conditional_t<IsMxFp4, uint8_t, uint16_t>;

    // Pre-PDL-wait prefetch of e0 for the first channel assigned to this half-warp/warp.
    const int idx0 = ch_start + grp;
    const bool has_idx0 = (idx0 < ch_end);
    int t_idx0 = 0;
    int ch0 = 0;
    int e0_pref = -1;
    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
    ScElemT s_pref = 0;
    if (has_idx0) {
        t_idx0 = (idx0 >= H_dim) ? 1 : 0;
        ch0 = idx0 - t_idx0 * H_dim;
        const int32_t* ids_row0 = topk_ids + static_cast<size_t>(t_idx0) * top_k;
        e0_pref = top_k > 0 ? ids_row0[0] : -1;
        if (e0_pref >= 0 && e0_pref < n_experts && lane < n_blk32) {
            const uint4* wc0 = reinterpret_cast<const uint4*>(
                w_code + static_cast<size_t>(e0_pref) * exp_code_stride +
                static_cast<size_t>(ch0) * code_row_b);
            const ScElemT* ws0 = reinterpret_cast<const ScElemT*>(
                w_scale + static_cast<size_t>(e0_pref) * exp_scale_stride +
                static_cast<size_t>(ch0) * scale_row_b);
            w_pref = w4a16_ldg_u4_l2_128b(wc0 + lane);
            s_pref = __ldg(ws0 + lane);
        }
    }

    arbi_pdl_wait();

    auto dot32 = [](const uint4& w16, ScElemT sc, const uint4* xu4) -> float {
        if constexpr (IsMxFp4) {
            if constexpr (FastF16Acc) {
                return dot32_mxfp4_f16_fast(w16, sc, xu4);
            } else {
                return dot32_mxfp4_f16_f32acc(w16, sc, xu4);
            }
        } else {
            if constexpr (FastF16Acc) {
                return dot32_nvfp4_f16_fast(w16, sc, xu4);
            } else {
                return dot32_nvfp4_f16_f32acc(w16, sc, xu4);
            }
        }
    };

    for (int idx = idx0; idx < ch_end; idx += kChPerCta) {
        const bool is_first = (idx == idx0);
        const int t_idx = is_first ? t_idx0 : ((idx >= H_dim) ? 1 : 0);
        const int ch = is_first ? ch0 : (idx - t_idx * H_dim);
        const int32_t* ids_row = topk_ids + static_cast<size_t>(t_idx) * top_k;
        const float* w_row = weights + static_cast<size_t>(t_idx) * top_k;
        const int g_off = w_groups > 1 ? (ch / per_group) : 0;

        int e0 = is_first ? e0_pref : (top_k > 0 ? ids_row[0] : -1);
        uint4 w_cur = w_pref;
        ScElemT s_cur = s_pref;
        if (!is_first) {
            w_cur = make_uint4(0u, 0u, 0u, 0u);
            s_cur = 0;
            if (e0 >= 0 && e0 < n_experts && lane < n_blk32) {
                const uint4* wc0 = reinterpret_cast<const uint4*>(
                    w_code + static_cast<size_t>(e0) * exp_code_stride +
                    static_cast<size_t>(ch) * code_row_b);
                const ScElemT* ws0 = reinterpret_cast<const ScElemT*>(
                    w_scale + static_cast<size_t>(e0) * exp_scale_stride +
                    static_cast<size_t>(ch) * scale_row_b);
                w_cur = w4a16_ldg_u4_l2_128b(wc0 + lane);
                s_cur = __ldg(ws0 + lane);
            }
        }

        const uint4* h_u4_base =
            reinterpret_cast<const uint4*>(H + static_cast<size_t>(t_idx * top_k) * inter);
        float sum = 0.0f;

        for (int q = 0; q < top_k; ++q) {
            const int e = (q == 0) ? e0 : ids_row[q];
            const int e_nxt = (q + 1 < top_k) ? ids_row[q + 1] : -1;

            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            ScElemT s_nxt = 0;
            if (e_nxt >= 0 && e_nxt < n_experts && lane < n_blk32) {
                const uint4* wcn = reinterpret_cast<const uint4*>(
                    w_code + static_cast<size_t>(e_nxt) * exp_code_stride +
                    static_cast<size_t>(ch) * code_row_b);
                const ScElemT* wsn = reinterpret_cast<const ScElemT*>(
                    w_scale + static_cast<size_t>(e_nxt) * exp_scale_stride +
                    static_cast<size_t>(ch) * scale_row_b);
                w_nxt = w4a16_ldg_u4_l2_128b(wcn + lane);
                s_nxt = __ldg(wsn + lane);
            }

            if (e >= 0 && e < n_experts) {
                const float sd =
                    w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + g_off] : 1.0f;
                const float coeff = w_row[q] * sd;
                const uint4* h_q = h_u4_base + static_cast<size_t>(q) * h_u4_stride;

                float dot_e = 0.0f;
                if (lane < n_blk32) {
                    dot_e += dot32(w_cur, s_cur, h_q + lane * 4);
                    if (lane + kGroupLanes < n_blk32) {
                        const uint4* wc_row = reinterpret_cast<const uint4*>(
                            w_code + static_cast<size_t>(e) * exp_code_stride +
                            static_cast<size_t>(ch) * code_row_b);
                        const ScElemT* ws_row = reinterpret_cast<const ScElemT*>(
                            w_scale + static_cast<size_t>(e) * exp_scale_stride +
                            static_cast<size_t>(ch) * scale_row_b);
                        for (int blk = lane + kGroupLanes; blk < n_blk32; blk += kGroupLanes) {
                            const uint4 wb = w4a16_ldg_u4_l2_128b(wc_row + blk);
                            const ScElemT sb = __ldg(ws_row + blk);
                            dot_e += dot32(wb, sb, h_q + blk * 4);
                        }
                    }
                }
                sum = fmaf(coeff, dot_e, sum);
            }

            w_cur = w_nxt;
            s_cur = s_nxt;
        }

        // Optional fused shared expert down projection (zero extra launches!)
        if (sh.w2_code != nullptr) {
            const uint4* h_sh = reinterpret_cast<const uint4*>(
                sh.sh_h + static_cast<size_t>(t_idx) * sh.sh_inter);
            if (sh.sh_fmt == kShFmtF16) {
                const int sh_u4 = sh.sh_inter >> 3;
                const uint4* wc_sh =
                    reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
                const float sh_coeff = (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f);
                __half2 a0 = __float2half2_rn(0.0f);
                __half2 a1 = __float2half2_rn(0.0f);
#pragma unroll 2
                for (int i = lane; i < sh_u4; i += kGroupLanes) {
                    const uint4 xv = h_sh[i];
                    const uint4 wv = w4a16_ldg_u4_l2_128b(wc_sh + i);
                    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
                    const __half2* hw = reinterpret_cast<const __half2*>(&wv);
                    a0 = __hfma2(hw[0], hx[0], a0);
                    a1 = __hfma2(hw[1], hx[1], a1);
                    a0 = __hfma2(hw[2], hx[2], a0);
                    a1 = __hfma2(hw[3], hx[3], a1);
                }
                const float2 f = __half22float2(__hadd2(a0, a1));
                sum = fmaf(sh_coeff, f.x + f.y, sum);
            } else if (sh.sh_fmt == kShFmtFp8) {
                const int sh_u4 = sh.sh_inter >> 4;  // 16 FP8 weights per uint4
                const uint4* wc_sh =
                    reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
                const bool has_blk_sc =
                    (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks > 1);
                const bool has_row_sc =
                    (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks == 1);
                const float* sc_row =
                    has_blk_sc
                        ? (sh.w2_fp8_scale + static_cast<size_t>(ch) * sh.w2_fp8_k_blocks)
                        : nullptr;
                const int sh_per_g = H_dim / sh.w2_groups;
                const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
                const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
                const float sh_rs = has_row_sc ? __ldg(sh.w2_fp8_scale + ch) : 1.0f;
                const float sh_coeff =
                    (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f) * sh_sd * sh_rs;
                float dot_sh = 0.0f;
#pragma unroll 2
                for (int i = lane; i < sh_u4; i += kGroupLanes) {
                    const uint4 wv = w4a16_ldg_u4_l2_128b(wc_sh + i);
                    const float d = dot16_fp8_f16(wv, h_sh[2 * i], h_sh[2 * i + 1]);
                    dot_sh += has_blk_sc ? (d * __ldg(sc_row + (i >> 3))) : d;
                }
                sum = fmaf(sh_coeff, dot_sh, sum);
            } else {
                const int sh_blk32 = sh.sh_inter >> 5;
                const size_t sh_code_b = static_cast<size_t>(sh.sh_inter >> 1);
                const size_t sh_scale_b =
                    static_cast<size_t>(sh.sh_inter >> (IsMxFp4 ? 5 : 4));
                const uint4* wc_sh = reinterpret_cast<const uint4*>(
                    sh.w2_code + static_cast<size_t>(ch) * sh_code_b);
                const ScElemT* ws_sh = reinterpret_cast<const ScElemT*>(
                    sh.w2_scale + static_cast<size_t>(ch) * sh_scale_b);
                const int sh_per_g = H_dim / sh.w2_groups;
                const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
                const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
                const float sh_coeff =
                    (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f) * sh_sd;
                float dot_sh = 0.0f;
                for (int blk = lane; blk < sh_blk32; blk += kGroupLanes) {
                    const uint4 wb = w4a16_ldg_u4_l2_128b(wc_sh + blk);
                    const ScElemT sb = __ldg(ws_sh + blk);
                    dot_sh += dot32(wb, sb, h_sh + blk * 4);
                }
                sum = fmaf(sh_coeff, dot_sh, sum);
            }
        }

#pragma unroll
        for (int off = kGroupLanes >> 1; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }

        if (lane == 0) {
            const size_t out_pos = static_cast<size_t>(t_idx) * H_dim + ch;
            if constexpr (HasShared) {
                if (sh.w2_code == nullptr) {
                    sum += w4a16_load_scalar_f32<OutT>(shared + out_pos);
                }
            }
            w4a16_store_scalar_f32<OutT>(out + out_pos, sum);
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path A2-KS8: High-Throughput KSplit=8 Down + Deterministic Weighted Combine
//              (HalfWarp, top_k >= 4, T = 1..2)
//   - 8 half-warps per 128-thread CTA split top_k experts in parallel (KSplit=8)
//   - Each CTA owns up to 4 contiguous output channels (zero dead threads,
//     H[q] loaded ONCE into registers & reused across all channels in the CTA)
//   - Streaming L1::evict_first.L2::128B weight loads prevent evicting hot H/scales
//   - Pre-PDL-wait prefetch of q=hw across all CTA channels + late arbi_pdl_release()
//   - Fused shared expert parallelized across channels (half-warp c -> channel c)
//   - Zero atomics, 100% bit-exact deterministic SMEM reduction
// ---------------------------------------------------------------------------
template <typename OutT, bool HasShared, bool FastF16Acc, bool IsMxFp4 = false>
__global__ __launch_bounds__(128, 6) void w4a16_moe_t1_down_combine_ks8_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ H,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int inter,
    int H_dim,
    int T,
    W4A16SharedParams sh)
{
    constexpr int kMaxCh = 4;
    __shared__ float s_part[kMaxCh][8];
    __shared__ float s_sh[kMaxCh];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;    // 0..7 (expert split)
    const int lane = tid & 15;  // 0..15 (K-block lane)

    const int total_ch = T * H_dim;
    const int G = static_cast<int>(gridDim.x);
    const int b = static_cast<int>(blockIdx.x);
    const int base = total_ch / G;
    const int rem = total_ch - base * G;
    const int idx_start = b * base + (b < rem ? b : rem);
    const int ch_cnt = base + (b < rem ? 1 : 0);

    const size_t code_row_b = static_cast<size_t>(inter >> 1);
    const size_t scale_row_b = static_cast<size_t>(inter >> (IsMxFp4 ? 5 : 4));
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_row_b;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_row_b;
    const int n_blk32 = inter >> 5;
    const int h_u4_stride = inter >> 3;
    const int per_group = H_dim / w_groups;

    using ScElemT = std::conditional_t<IsMxFp4, uint8_t, uint16_t>;

    const int t0 = idx_start / H_dim;
    const int ch0 = idx_start - t0 * H_dim;
    const bool same_tok = (ch0 + ch_cnt <= H_dim);

    // Pre-PDL-wait prefetch of first expert q=hw across all ch_cnt channels!
    int e_pref = -1;
    uint4 w_pref[kMaxCh];
    ScElemT s_pref[kMaxCh];
    #pragma unroll
    for (int c = 0; c < kMaxCh; ++c) {
        w_pref[c] = make_uint4(0u, 0u, 0u, 0u);
        s_pref[c] = 0;
    }
    if (same_tok && hw < top_k && lane < n_blk32) {
        e_pref = topk_ids[static_cast<size_t>(t0) * top_k + hw];
        if (e_pref >= 0 && e_pref < n_experts) {
            const uint8_t* wc_e = w_code + static_cast<size_t>(e_pref) * exp_code_stride;
            const uint8_t* ws_e = w_scale + static_cast<size_t>(e_pref) * exp_scale_stride;
            #pragma unroll
            for (int c = 0; c < kMaxCh; ++c) {
                if (c < ch_cnt) {
                    const int ch = ch0 + c;
                    w_pref[c] = w4a16_ldg_u4_evict_l2_128b(
                        reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch) * code_row_b) + lane);
                    s_pref[c] = __ldg(
                        reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch) * scale_row_b) + lane);
                }
            }
        }
    }

    arbi_pdl_wait();

    auto dot32_regs = [](const uint4& w16, ScElemT sc,
                         const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3) -> float {
        if constexpr (IsMxFp4) {
            if constexpr (FastF16Acc) {
                return dot32_mxfp4_f16_fast_regs(w16, sc, x0, x1, x2, x3);
            } else {
                return dot32_mxfp4_f16_f32acc_regs(w16, sc, x0, x1, x2, x3);
            }
        } else {
            if constexpr (FastF16Acc) {
                return dot32_nvfp4_f16_fast_regs(w16, sc, x0, x1, x2, x3);
            } else {
                return dot32_nvfp4_f16_f32acc_regs(w16, sc, x0, x1, x2, x3);
            }
        }
    };

    float sum[kMaxCh];
    #pragma unroll
    for (int c = 0; c < kMaxCh; ++c) sum[c] = 0.0f;

    if (same_tok) {
        const int32_t* ids_row = topk_ids + static_cast<size_t>(t0) * top_k;
        const float* w_row = weights + static_cast<size_t>(t0) * top_k;
        const uint4* h_u4_base = reinterpret_cast<const uint4*>(
            H + static_cast<size_t>(t0 * top_k) * inter);

        // First expert q = hw (uses pre-PDL-wait prefetched w_pref / s_pref for blk = lane)
        if (hw < top_k && e_pref >= 0 && e_pref < n_experts) {
            const float wq = w_row[hw];
            const uint4* h_q = h_u4_base + static_cast<size_t>(hw) * h_u4_stride;
            if (lane < n_blk32) {
                const uint4 x0 = __ldg(h_q + lane * 4 + 0);
                const uint4 x1 = __ldg(h_q + lane * 4 + 1);
                const uint4 x2 = __ldg(h_q + lane * 4 + 2);
                const uint4 x3 = __ldg(h_q + lane * 4 + 3);
                #pragma unroll
                for (int c = 0; c < kMaxCh; ++c) {
                    if (c < ch_cnt) {
                        const int g_off = w_groups > 1 ? ((ch0 + c) / per_group) : 0;
                        const float sd =
                            w_gs != nullptr ? w_gs[static_cast<size_t>(e_pref) * w_groups + g_off] : 1.0f;
                        sum[c] = fmaf(wq * sd, dot32_regs(w_pref[c], s_pref[c], x0, x1, x2, x3), sum[c]);
                    }
                }
                if (lane + 16 < n_blk32) {
                    const uint8_t* wc_e = w_code + static_cast<size_t>(e_pref) * exp_code_stride;
                    const uint8_t* ws_e = w_scale + static_cast<size_t>(e_pref) * exp_scale_stride;
                    for (int blk = lane + 16; blk < n_blk32; blk += 16) {
                        uint4 w_reg[kMaxCh];
                        ScElemT s_reg[kMaxCh];
                        #pragma unroll
                        for (int c = 0; c < kMaxCh; ++c) {
                            if (c < ch_cnt) {
                                const int ch = ch0 + c;
                                w_reg[c] = w4a16_ldg_u4_evict_l2_128b(
                                    reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch) * code_row_b) + blk);
                                s_reg[c] = __ldg(
                                    reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch) * scale_row_b) + blk);
                            }
                        }
                        const uint4 bx0 = __ldg(h_q + blk * 4 + 0);
                        const uint4 bx1 = __ldg(h_q + blk * 4 + 1);
                        const uint4 bx2 = __ldg(h_q + blk * 4 + 2);
                        const uint4 bx3 = __ldg(h_q + blk * 4 + 3);
                        #pragma unroll
                        for (int c = 0; c < kMaxCh; ++c) {
                            if (c < ch_cnt) {
                                const int g_off = w_groups > 1 ? ((ch0 + c) / per_group) : 0;
                                const float sd =
                                    w_gs != nullptr ? w_gs[static_cast<size_t>(e_pref) * w_groups + g_off] : 1.0f;
                                sum[c] = fmaf(wq * sd, dot32_regs(w_reg[c], s_reg[c], bx0, bx1, bx2, bx3), sum[c]);
                            }
                        }
                    }
                }
            }
        }

        // Remaining experts when top_k > 8
        for (int q = hw + 8; q < top_k; q += 8) {
            const int e = ids_row[q];
            if (e < 0 || e >= n_experts) continue;
            const float wq = w_row[q];
            const uint4* h_q = h_u4_base + static_cast<size_t>(q) * h_u4_stride;
            const uint8_t* wc_e = w_code + static_cast<size_t>(e) * exp_code_stride;
            const uint8_t* ws_e = w_scale + static_cast<size_t>(e) * exp_scale_stride;
            for (int blk = lane; blk < n_blk32; blk += 16) {
                uint4 w_reg[kMaxCh];
                ScElemT s_reg[kMaxCh];
                #pragma unroll
                for (int c = 0; c < kMaxCh; ++c) {
                    if (c < ch_cnt) {
                        const int ch = ch0 + c;
                        w_reg[c] = w4a16_ldg_u4_evict_l2_128b(
                            reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch) * code_row_b) + blk);
                        s_reg[c] = __ldg(
                            reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch) * scale_row_b) + blk);
                    }
                }
                const uint4 bx0 = __ldg(h_q + blk * 4 + 0);
                const uint4 bx1 = __ldg(h_q + blk * 4 + 1);
                const uint4 bx2 = __ldg(h_q + blk * 4 + 2);
                const uint4 bx3 = __ldg(h_q + blk * 4 + 3);
                #pragma unroll
                for (int c = 0; c < kMaxCh; ++c) {
                    if (c < ch_cnt) {
                        const int g_off = w_groups > 1 ? ((ch0 + c) / per_group) : 0;
                        const float sd =
                            w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + g_off] : 1.0f;
                        sum[c] = fmaf(wq * sd, dot32_regs(w_reg[c], s_reg[c], bx0, bx1, bx2, bx3), sum[c]);
                    }
                }
            }
        }
    } else {
        // Rare boundary CTA straddling token 0 -> token 1 (T == 2)
        for (int c = 0; c < ch_cnt; ++c) {
            const int idx = idx_start + c;
            const int t_idx = idx / H_dim;
            const int ch = idx - t_idx * H_dim;
            const int32_t* ids_row = topk_ids + static_cast<size_t>(t_idx) * top_k;
            const float* w_row = weights + static_cast<size_t>(t_idx) * top_k;
            const int g_off = w_groups > 1 ? (ch / per_group) : 0;
            const uint4* h_u4_base = reinterpret_cast<const uint4*>(
                H + static_cast<size_t>(t_idx * top_k) * inter);
            for (int q = hw; q < top_k; q += 8) {
                const int e = ids_row[q];
                if (e < 0 || e >= n_experts) continue;
                const float sd =
                    w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + g_off] : 1.0f;
                const float coeff = w_row[q] * sd;
                const uint4* h_q = h_u4_base + static_cast<size_t>(q) * h_u4_stride;
                const uint4* wc_ptr = reinterpret_cast<const uint4*>(
                    w_code + static_cast<size_t>(e) * exp_code_stride +
                    static_cast<size_t>(ch) * code_row_b);
                const ScElemT* ws_ptr = reinterpret_cast<const ScElemT*>(
                    w_scale + static_cast<size_t>(e) * exp_scale_stride +
                    static_cast<size_t>(ch) * scale_row_b);
                for (int blk = lane; blk < n_blk32; blk += 16) {
                    const uint4 wv = w4a16_ldg_u4_evict_l2_128b(wc_ptr + blk);
                    const ScElemT sv = __ldg(ws_ptr + blk);
                    sum[c] = fmaf(
                        coeff,
                        dot32_regs(wv, sv, __ldg(h_q + blk * 4 + 0), __ldg(h_q + blk * 4 + 1),
                                   __ldg(h_q + blk * 4 + 2), __ldg(h_q + blk * 4 + 3)),
                        sum[c]);
                }
            }
        }
    }

    // Optional fused shared expert down projection: parallelized across channels!
    // Half-warp c (c = hw < ch_cnt) handles channel idx_start + c concurrently.
    if (sh.w2_code != nullptr && hw < ch_cnt) {
        const int idx = idx_start + hw;
        const int t_idx = same_tok ? t0 : (idx / H_dim);
        const int ch = same_tok ? (ch0 + hw) : (idx - t_idx * H_dim);
        const uint4* h_sh = reinterpret_cast<const uint4*>(
            sh.sh_h + static_cast<size_t>(t_idx) * sh.sh_inter);
        float sh_acc = 0.0f;
        if (sh.sh_fmt == kShFmtF16) {
            const int sh_u4 = sh.sh_inter >> 3;
            const uint4* wc_sh =
                reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
            const float sh_coeff = (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f);
            __half2 a0 = __float2half2_rn(0.0f);
            __half2 a1 = __float2half2_rn(0.0f);
#pragma unroll 2
            for (int i = lane; i < sh_u4; i += 16) {
                const uint4 xv = __ldg(h_sh + i);
                const uint4 wv = w4a16_ldg_u4_evict_l2_128b(wc_sh + i);
                const __half2* hx = reinterpret_cast<const __half2*>(&xv);
                const __half2* hwv = reinterpret_cast<const __half2*>(&wv);
                a0 = __hfma2(hwv[0], hx[0], a0);
                a1 = __hfma2(hwv[1], hx[1], a1);
                a0 = __hfma2(hwv[2], hx[2], a0);
                a1 = __hfma2(hwv[3], hx[3], a1);
            }
            const float2 f = __half22float2(__hadd2(a0, a1));
            sh_acc = sh_coeff * (f.x + f.y);
        } else if (sh.sh_fmt == kShFmtFp8) {
            const int sh_u4 = sh.sh_inter >> 4;
            const uint4* wc_sh =
                reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
            const bool has_blk_sc = (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks > 1);
            const bool has_row_sc = (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks == 1);
            const float* sc_row =
                has_blk_sc ? (sh.w2_fp8_scale + static_cast<size_t>(ch) * sh.w2_fp8_k_blocks)
                           : nullptr;
            const int sh_per_g = H_dim / sh.w2_groups;
            const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
            const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
            const float sh_rs = has_row_sc ? __ldg(sh.w2_fp8_scale + ch) : 1.0f;
            const float sh_coeff =
                (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f) * sh_sd * sh_rs;
            float dot_sh = 0.0f;
#pragma unroll 2
            for (int i = lane; i < sh_u4; i += 16) {
                const uint4 wv = w4a16_ldg_u4_evict_l2_128b(wc_sh + i);
                const float d = dot16_fp8_f16(wv, __ldg(h_sh + 2 * i), __ldg(h_sh + 2 * i + 1));
                dot_sh += has_blk_sc ? (d * __ldg(sc_row + (i >> 3))) : d;
            }
            sh_acc = sh_coeff * dot_sh;
        } else {
            const int sh_blk32 = sh.sh_inter >> 5;
            const size_t sh_code_b = static_cast<size_t>(sh.sh_inter >> 1);
            const size_t sh_scale_b = static_cast<size_t>(sh.sh_inter >> (IsMxFp4 ? 5 : 4));
            const uint4* wc_sh = reinterpret_cast<const uint4*>(
                sh.w2_code + static_cast<size_t>(ch) * sh_code_b);
            const ScElemT* ws_sh = reinterpret_cast<const ScElemT*>(
                sh.w2_scale + static_cast<size_t>(ch) * sh_scale_b);
            const int sh_per_g = H_dim / sh.w2_groups;
            const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
            const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
            const float sh_coeff =
                (sh.gate_w != nullptr ? sh.sh_gate_val[t_idx] : 1.0f) * sh_sd;
            float dot_sh = 0.0f;
            for (int blk = lane; blk < sh_blk32; blk += 16) {
                const uint4 wb = w4a16_ldg_u4_evict_l2_128b(wc_sh + blk);
                const ScElemT sb = __ldg(ws_sh + blk);
                dot_sh += dot32_regs(wb, sb, __ldg(h_sh + blk * 4 + 0), __ldg(h_sh + blk * 4 + 1),
                                     __ldg(h_sh + blk * 4 + 2), __ldg(h_sh + blk * 4 + 3));
            }
            sh_acc = sh_coeff * dot_sh;
        }
        const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sh_acc += __shfl_xor_sync(hw_mask, sh_acc, off);
        }
        if (lane == 0) {
            s_sh[hw] = sh_acc;
        }
    }

    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int c = 0; c < kMaxCh; ++c) {
        if (c < ch_cnt) {
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum[c] += __shfl_xor_sync(hw_mask, sum[c], off);
            }
            if (lane == 0) {
                s_part[c][hw] = sum[c];
            }
        }
    }
    __syncthreads();

    if (tid < ch_cnt) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            tot += s_part[tid][k];
        }
        if (sh.w2_code != nullptr) {
            tot += s_sh[tid];
        } else if constexpr (HasShared) {
            tot += w4a16_load_scalar_f32<OutT>(shared + static_cast<size_t>(idx_start + tid));
        }
        w4a16_store_scalar_f32<OutT>(out + static_cast<size_t>(idx_start + tid), tot);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path A2-KS8-2CH: Zero-Spill High-Occupancy T == 1 KSplit=8 Down + Combine
//   - Exact 2 contiguous channels per CTA (grid = H_dim / 2, e.g. 1024 CTAs
//     = 6.02 CTAs/SM on 170-SM sm_120 and exact 8.00 CTAs/SM on 128-SM sm_89)
//   - Half the register footprint of kMaxCh=4 -> zero local-memory spills,
//     8+ CTAs/SM occupancy (all 1024 CTAs resident in 1 wave on sm_120)
//   - Pre-PDL-wait prefetch of BOTH routed experts (hw < top_k) AND fused
//     shared expert (hw < 2) so shared expert HBM latency is 100% hidden!
//   - Zero runtime ch_cnt / same_tok / T==2 branches; hoisted w_gs scales
// ---------------------------------------------------------------------------
template <typename OutT, bool HasShared, bool FastF16Acc, bool IsMxFp4 = false>
__global__ __launch_bounds__(128, 8) void w4a16_moe_t1_down_combine_ks8_2ch_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ H,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int inter,
    int H_dim,
    W4A16SharedParams sh)
{
    __shared__ float s_part[2][8];
    __shared__ float s_sh[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;    // 0..7 (expert split)
    const int lane = tid & 15;  // 0..15 (K-block lane)

    const int ch0 = static_cast<int>(blockIdx.x) << 1;
    const int ch1 = ch0 + 1;

    const size_t code_row_b = static_cast<size_t>(inter >> 1);
    const size_t scale_row_b = static_cast<size_t>(inter >> (IsMxFp4 ? 5 : 4));
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_row_b;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_row_b;
    const int n_blk32 = inter >> 5;
    const int h_u4_stride = inter >> 3;
    const int per_group = H_dim / w_groups;
    const int g_off0 = w_groups > 1 ? (ch0 / per_group) : 0;
    const int g_off1 = w_groups > 1 ? (ch1 / per_group) : 0;

    using ScElemT = std::conditional_t<IsMxFp4, uint8_t, uint16_t>;

    // Pre-PDL-wait prefetch of routed expert q=hw (both channels) AND shared expert (hw < 2).
    int e_pref = -1;
    uint4 w_pref0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_pref1 = make_uint4(0u, 0u, 0u, 0u);
    ScElemT s_pref0 = 0;
    ScElemT s_pref1 = 0;
    if (hw < top_k && lane < n_blk32) {
        e_pref = topk_ids[hw];
        if (e_pref >= 0 && e_pref < n_experts) {
            const uint8_t* wc_e = w_code + static_cast<size_t>(e_pref) * exp_code_stride;
            const uint8_t* ws_e = w_scale + static_cast<size_t>(e_pref) * exp_scale_stride;
            w_pref0 = w4a16_ldg_u4_evict_l2_128b(
                reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch0) * code_row_b) +
                lane);
            w_pref1 = w4a16_ldg_u4_evict_l2_128b(
                reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch1) * code_row_b) +
                lane);
            s_pref0 = __ldg(
                reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch0) * scale_row_b) +
                lane);
            s_pref1 = __ldg(
                reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch1) * scale_row_b) +
                lane);
        }
    }

    // Overlap shared expert first-block weight prefetch with routed expert prefetch!
    uint4 sh_w_pref = make_uint4(0u, 0u, 0u, 0u);
    ScElemT sh_s_pref = 0;
    if (sh.w2_code != nullptr && hw < 2) {
        const int ch = ch0 + hw;
        if (sh.sh_fmt == kShFmtFp4) {
            const int sh_blk32 = sh.sh_inter >> 5;
            if (lane < sh_blk32) {
                const size_t sh_code_b = static_cast<size_t>(sh.sh_inter >> 1);
                const size_t sh_scale_b = static_cast<size_t>(sh.sh_inter >> (IsMxFp4 ? 5 : 4));
                sh_w_pref = w4a16_ldg_u4_evict_l2_128b(
                    reinterpret_cast<const uint4*>(
                        sh.w2_code + static_cast<size_t>(ch) * sh_code_b) +
                    lane);
                sh_s_pref = __ldg(
                    reinterpret_cast<const ScElemT*>(
                        sh.w2_scale + static_cast<size_t>(ch) * sh_scale_b) +
                    lane);
            }
        } else if (sh.sh_fmt == kShFmtFp8) {
            const int sh_u4 = sh.sh_inter >> 4;
            if (lane < sh_u4) {
                sh_w_pref = w4a16_ldg_u4_evict_l2_128b(
                    reinterpret_cast<const uint4*>(sh.w2_code) +
                    static_cast<size_t>(ch) * sh_u4 + lane);
            }
        } else {
            const int sh_u4 = sh.sh_inter >> 3;
            if (lane < sh_u4) {
                sh_w_pref = w4a16_ldg_u4_evict_l2_128b(
                    reinterpret_cast<const uint4*>(sh.w2_code) +
                    static_cast<size_t>(ch) * sh_u4 + lane);
            }
        }
    }

    arbi_pdl_wait();

    auto dot32_regs = [](const uint4& w16, ScElemT sc, const uint4& x0, const uint4& x1,
                         const uint4& x2, const uint4& x3) -> float {
        if constexpr (IsMxFp4) {
            if constexpr (FastF16Acc) {
                return dot32_mxfp4_f16_fast_regs(w16, sc, x0, x1, x2, x3);
            } else {
                return dot32_mxfp4_f16_f32acc_regs(w16, sc, x0, x1, x2, x3);
            }
        } else {
            if constexpr (FastF16Acc) {
                return dot32_nvfp4_f16_fast_regs(w16, sc, x0, x1, x2, x3);
            } else {
                return dot32_nvfp4_f16_f32acc_regs(w16, sc, x0, x1, x2, x3);
            }
        }
    };

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const uint4* h_u4_base = reinterpret_cast<const uint4*>(H);

    // First expert q = hw (uses pre-PDL-wait prefetched w_pref0/1 & s_pref0/1 for blk = lane)
    if (hw < top_k && e_pref >= 0 && e_pref < n_experts && lane < n_blk32) {
        const float wq = weights[hw];
        const float sd0 =
            w_gs != nullptr ? w_gs[static_cast<size_t>(e_pref) * w_groups + g_off0] : 1.0f;
        const float sd1 =
            (w_gs != nullptr && g_off1 != g_off0)
                ? w_gs[static_cast<size_t>(e_pref) * w_groups + g_off1]
                : sd0;
        const float coeff0 = wq * sd0;
        const float coeff1 = wq * sd1;
        const uint4* h_q = h_u4_base + static_cast<size_t>(hw) * h_u4_stride;
        const uint4 x0 = __ldg(h_q + lane * 4 + 0);
        const uint4 x1 = __ldg(h_q + lane * 4 + 1);
        const uint4 x2 = __ldg(h_q + lane * 4 + 2);
        const uint4 x3 = __ldg(h_q + lane * 4 + 3);
        sum0 = fmaf(coeff0, dot32_regs(w_pref0, s_pref0, x0, x1, x2, x3), sum0);
        sum1 = fmaf(coeff1, dot32_regs(w_pref1, s_pref1, x0, x1, x2, x3), sum1);

        if (lane + 16 < n_blk32) {
            const uint8_t* wc_e = w_code + static_cast<size_t>(e_pref) * exp_code_stride;
            const uint8_t* ws_e = w_scale + static_cast<size_t>(e_pref) * exp_scale_stride;
            const uint4* wc0 =
                reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch0) * code_row_b);
            const uint4* wc1 =
                reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch1) * code_row_b);
            const ScElemT* ws0 =
                reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch0) * scale_row_b);
            const ScElemT* ws1 =
                reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch1) * scale_row_b);
            for (int blk = lane + 16; blk < n_blk32; blk += 16) {
                const uint4 bx0 = __ldg(h_q + blk * 4 + 0);
                const uint4 bx1 = __ldg(h_q + blk * 4 + 1);
                const uint4 bx2 = __ldg(h_q + blk * 4 + 2);
                const uint4 bx3 = __ldg(h_q + blk * 4 + 3);
                const uint4 wv0 = w4a16_ldg_u4_evict_l2_128b(wc0 + blk);
                const ScElemT sv0 = __ldg(ws0 + blk);
                const uint4 wv1 = w4a16_ldg_u4_evict_l2_128b(wc1 + blk);
                const ScElemT sv1 = __ldg(ws1 + blk);
                sum0 = fmaf(coeff0, dot32_regs(wv0, sv0, bx0, bx1, bx2, bx3), sum0);
                sum1 = fmaf(coeff1, dot32_regs(wv1, sv1, bx0, bx1, bx2, bx3), sum1);
            }
        }
    }

    // Remaining experts when top_k > 8
    for (int q = hw + 8; q < top_k; q += 8) {
        const int e = topk_ids[q];
        if (e < 0 || e >= n_experts) continue;
        const float wq = weights[q];
        const float sd0 =
            w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + g_off0] : 1.0f;
        const float sd1 =
            (w_gs != nullptr && g_off1 != g_off0)
                ? w_gs[static_cast<size_t>(e) * w_groups + g_off1]
                : sd0;
        const float coeff0 = wq * sd0;
        const float coeff1 = wq * sd1;
        const uint4* h_q = h_u4_base + static_cast<size_t>(q) * h_u4_stride;
        const uint8_t* wc_e = w_code + static_cast<size_t>(e) * exp_code_stride;
        const uint8_t* ws_e = w_scale + static_cast<size_t>(e) * exp_scale_stride;
        const uint4* wc0 =
            reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch0) * code_row_b);
        const uint4* wc1 =
            reinterpret_cast<const uint4*>(wc_e + static_cast<size_t>(ch1) * code_row_b);
        const ScElemT* ws0 =
            reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch0) * scale_row_b);
        const ScElemT* ws1 =
            reinterpret_cast<const ScElemT*>(ws_e + static_cast<size_t>(ch1) * scale_row_b);
        for (int blk = lane; blk < n_blk32; blk += 16) {
            const uint4 bx0 = __ldg(h_q + blk * 4 + 0);
            const uint4 bx1 = __ldg(h_q + blk * 4 + 1);
            const uint4 bx2 = __ldg(h_q + blk * 4 + 2);
            const uint4 bx3 = __ldg(h_q + blk * 4 + 3);
            const uint4 wv0 = w4a16_ldg_u4_evict_l2_128b(wc0 + blk);
            const ScElemT sv0 = __ldg(ws0 + blk);
            const uint4 wv1 = w4a16_ldg_u4_evict_l2_128b(wc1 + blk);
            const ScElemT sv1 = __ldg(ws1 + blk);
            sum0 = fmaf(coeff0, dot32_regs(wv0, sv0, bx0, bx1, bx2, bx3), sum0);
            sum1 = fmaf(coeff1, dot32_regs(wv1, sv1, bx0, bx1, bx2, bx3), sum1);
        }
    }

    // Optional fused shared expert down projection (first block already prefetched!)
    if (sh.w2_code != nullptr && hw < 2) {
        const int ch = ch0 + hw;
        const uint4* h_sh = reinterpret_cast<const uint4*>(sh.sh_h);
        float sh_acc = 0.0f;
        if (sh.sh_fmt == kShFmtF16) {
            const int sh_u4 = sh.sh_inter >> 3;
            const uint4* wc_sh =
                reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
            const float sh_coeff = (sh.gate_w != nullptr ? sh.sh_gate_val[0] : 1.0f);
            __half2 a0 = __float2half2_rn(0.0f);
            __half2 a1 = __float2half2_rn(0.0f);
            if (lane < sh_u4) {
                const uint4 xv = __ldg(h_sh + lane);
                const __half2* hx = reinterpret_cast<const __half2*>(&xv);
                const __half2* hwv = reinterpret_cast<const __half2*>(&sh_w_pref);
                a0 = __hfma2(hwv[0], hx[0], a0);
                a1 = __hfma2(hwv[1], hx[1], a1);
                a0 = __hfma2(hwv[2], hx[2], a0);
                a1 = __hfma2(hwv[3], hx[3], a1);
                for (int i = lane + 16; i < sh_u4; i += 16) {
                    const uint4 xv_i = __ldg(h_sh + i);
                    const uint4 wv_i = w4a16_ldg_u4_evict_l2_128b(wc_sh + i);
                    const __half2* hx_i = reinterpret_cast<const __half2*>(&xv_i);
                    const __half2* hwv_i = reinterpret_cast<const __half2*>(&wv_i);
                    a0 = __hfma2(hwv_i[0], hx_i[0], a0);
                    a1 = __hfma2(hwv_i[1], hx_i[1], a1);
                    a0 = __hfma2(hwv_i[2], hx_i[2], a0);
                    a1 = __hfma2(hwv_i[3], hx_i[3], a1);
                }
            }
            const float2 f = __half22float2(__hadd2(a0, a1));
            sh_acc = sh_coeff * (f.x + f.y);
        } else if (sh.sh_fmt == kShFmtFp8) {
            const int sh_u4 = sh.sh_inter >> 4;
            const uint4* wc_sh =
                reinterpret_cast<const uint4*>(sh.w2_code) + static_cast<size_t>(ch) * sh_u4;
            const bool has_blk_sc = (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks > 1);
            const bool has_row_sc = (sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks == 1);
            const float* sc_row =
                has_blk_sc ? (sh.w2_fp8_scale + static_cast<size_t>(ch) * sh.w2_fp8_k_blocks)
                           : nullptr;
            const int sh_per_g = H_dim / sh.w2_groups;
            const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
            const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
            const float sh_rs = has_row_sc ? __ldg(sh.w2_fp8_scale + ch) : 1.0f;
            const float sh_coeff =
                (sh.gate_w != nullptr ? sh.sh_gate_val[0] : 1.0f) * sh_sd * sh_rs;
            float dot_sh = 0.0f;
            if (lane < sh_u4) {
                const float d0 =
                    dot16_fp8_f16(sh_w_pref, __ldg(h_sh + 2 * lane), __ldg(h_sh + 2 * lane + 1));
                dot_sh += has_blk_sc ? (d0 * __ldg(sc_row + (lane >> 3))) : d0;
                for (int i = lane + 16; i < sh_u4; i += 16) {
                    const uint4 wv = w4a16_ldg_u4_evict_l2_128b(wc_sh + i);
                    const float d =
                        dot16_fp8_f16(wv, __ldg(h_sh + 2 * i), __ldg(h_sh + 2 * i + 1));
                    dot_sh += has_blk_sc ? (d * __ldg(sc_row + (i >> 3))) : d;
                }
            }
            sh_acc = sh_coeff * dot_sh;
        } else {
            const int sh_blk32 = sh.sh_inter >> 5;
            const size_t sh_code_b = static_cast<size_t>(sh.sh_inter >> 1);
            const size_t sh_scale_b = static_cast<size_t>(sh.sh_inter >> (IsMxFp4 ? 5 : 4));
            const uint4* wc_sh = reinterpret_cast<const uint4*>(
                sh.w2_code + static_cast<size_t>(ch) * sh_code_b);
            const ScElemT* ws_sh = reinterpret_cast<const ScElemT*>(
                sh.w2_scale + static_cast<size_t>(ch) * sh_scale_b);
            const int sh_per_g = H_dim / sh.w2_groups;
            const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
            const float sh_sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
            const float sh_coeff =
                (sh.gate_w != nullptr ? sh.sh_gate_val[0] : 1.0f) * sh_sd;
            float dot_sh = 0.0f;
            if (lane < sh_blk32) {
                dot_sh += dot32_regs(
                    sh_w_pref, sh_s_pref, __ldg(h_sh + lane * 4 + 0), __ldg(h_sh + lane * 4 + 1),
                    __ldg(h_sh + lane * 4 + 2), __ldg(h_sh + lane * 4 + 3));
                for (int blk = lane + 16; blk < sh_blk32; blk += 16) {
                    const uint4 wb = w4a16_ldg_u4_evict_l2_128b(wc_sh + blk);
                    const ScElemT sb = __ldg(ws_sh + blk);
                    dot_sh += dot32_regs(
                        wb, sb, __ldg(h_sh + blk * 4 + 0), __ldg(h_sh + blk * 4 + 1),
                        __ldg(h_sh + blk * 4 + 2), __ldg(h_sh + blk * 4 + 3));
                }
            }
            sh_acc = sh_coeff * dot_sh;
        }
        const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sh_acc += __shfl_xor_sync(hw_mask, sh_acc, off);
        }
        if (lane == 0) {
            s_sh[hw] = sh_acc;
        }
    }

    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum0 += __shfl_xor_sync(hw_mask, sum0, off);
        sum1 += __shfl_xor_sync(hw_mask, sum1, off);
    }
    if (lane == 0) {
        s_part[0][hw] = sum0;
        s_part[1][hw] = sum1;
    }
    __syncthreads();

    if (tid < 2) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            tot += s_part[tid][k];
        }
        if (sh.w2_code != nullptr) {
            tot += s_sh[tid];
        } else if constexpr (HasShared) {
            tot += w4a16_load_scalar_f32<OutT>(shared + static_cast<size_t>(ch0 + tid));
        }
        w4a16_store_scalar_f32<OutT>(out + static_cast<size_t>(ch0 + tid), tot);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path B1: Single-CTA Routing Plan + optional BF16->FP16 cast (T = 2..64)
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void w4a16_moe_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    int slots,
    int top_k,
    int n_experts,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ tok,
    int32_t* __restrict__ dst,
    int32_t* __restrict__ total_tiles_out,
    const __nv_bfloat16* __restrict__ x_bf16,
    __half* __restrict__ x_f16,
    int x_pairs,
    const void* __restrict__ x_in_raw,
    bool x_is_bf16,
    const void* __restrict__ sh_gate_w,
    bool sh_gate_bf16,
    float* __restrict__ sh_gate_val,
    int T,
    int H_dim)
{
    __shared__ int count[kW4A16MaxExperts];
    __shared__ int next_pos[kW4A16MaxExperts];
    __shared__ int wsum[8][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < n_experts; e += 256) {
        count[e] = 0;
    }
    arbi_pdl_wait();
    arbi_pdl_release();
    __syncthreads();

    if (x_f16 != nullptr) {
        const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16);
        uint4* dst4 = reinterpret_cast<uint4*>(x_f16);
        const int x_u4 = x_pairs >> 2;
        for (int i = tid; i < x_u4; i += 256) {
            const uint4 v = src4[i];
            uint4 o;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            *reinterpret_cast<__half2*>(&o.x) = __floats2half2_rn(f0.x, f0.y);
            *reinterpret_cast<__half2*>(&o.y) = __floats2half2_rn(f1.x, f1.y);
            *reinterpret_cast<__half2*>(&o.z) = __floats2half2_rn(f2.x, f2.y);
            *reinterpret_cast<__half2*>(&o.w) = __floats2half2_rn(f3.x, f3.y);
            dst4[i] = o;
        }
    }

    if (sh_gate_w != nullptr) {
        const uint16_t* gw_u16 = reinterpret_cast<const uint16_t*>(sh_gate_w);
        const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_in_raw);
        for (int t = warp; t < T; t += 8) {
            const uint16_t* x_row = x_u16 + static_cast<size_t>(t) * H_dim;
            float gsum = 0.0f;
            for (int col = lane * 2; col < H_dim; col += 64) {
                float2 xf, wf;
                if (x_is_bf16) {
                    xf = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(x_row + col));
                } else {
                    xf = __half22float2(*reinterpret_cast<const __half2*>(x_row + col));
                }
                if (sh_gate_bf16) {
                    wf = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(gw_u16 + col));
                } else {
                    wf = __half22float2(*reinterpret_cast<const __half2*>(gw_u16 + col));
                }
                gsum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, gsum));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
            }
            if (lane == 0) {
                sh_gate_val[t] = __fdividef(1.0f, 1.0f + __expf(-gsum));
            }
        }
    }

    for (int i = tid; i < slots; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&count[e], 1);
        }
    }
    __syncthreads();

    const int e0 = 2 * tid;
    const int e1 = 2 * tid + 1;
    const int c0 = e0 < n_experts ? count[e0] : 0;
    const int c1 = e1 < n_experts ? count[e1] : 0;
    const int t0 = (c0 + kW4A16TT - 1) / kW4A16TT;
    const int t1 = (c1 + kW4A16TT - 1) / kW4A16TT;

    int cs = c0 + c1;
    int ts = t0 + t1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, cs, off);
        const int vt = __shfl_up_sync(0xffffffffu, ts, off);
        if (lane >= off) {
            cs += vc;
            ts += vt;
        }
    }
    if (lane == 31) {
        wsum[warp][0] = cs;
        wsum[warp][1] = ts;
    }
    __syncthreads();

    int base_c = cs - (c0 + c1);
    int base_t = ts - (t0 + t1);
    for (int w = 0; w < warp; ++w) {
        base_c += wsum[w][0];
        base_t += wsum[w][1];
    }

    if (e0 < n_experts) {
        next_pos[e0] = base_c;
        for (int u = 0; u < t0; ++u) {
            const int tile = base_t + u;
            tile_expert[tile] = e0;
            tile_start[tile] = base_c + u * kW4A16TT;
            tile_count[tile] = min(kW4A16TT, c0 - u * kW4A16TT);
        }
    }
    if (e1 < n_experts) {
        next_pos[e1] = base_c + c0;
        for (int u = 0; u < t1; ++u) {
            const int tile = base_t + t0 + u;
            tile_expert[tile] = e1;
            tile_start[tile] = base_c + c0 + u * kW4A16TT;
            tile_count[tile] = min(kW4A16TT, c1 - u * kW4A16TT);
        }
    }

    if (tid == 255) {
        *total_tiles_out = base_t + t0 + t1;
    }
    __syncthreads();

    for (int i = tid; i < slots; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&next_pos[e], 1);
            tok[pos] = i / top_k;
            dst[pos] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// Path B shared K-loop: KChunk in {128, 256}, ROWS=64, 128 threads
// KChunk=256 (NS=3): 128B full L2 cache line per row, 16B vectorized scale cp.async.cg,
//                    2x fewer __syncthreads() barriers, packed (ra, rb) scale decode!
// ---------------------------------------------------------------------------
template <int KChunk, int NS, bool GU, bool PdlWaitAfterPrefetch, bool IsMxFp4 = false>
__device__ __forceinline__ void w4a16_moe_smem_k_loop(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ w_code_base,
    const uint8_t* __restrict__ w_scale_base,
    int row_off0,
    int row_off1,
    int K,
    int n,
    const int* __restrict__ s_arow,
    const __half* __restrict__ X,
    float (&acc)[4])
{
    static_assert(KChunk == 128 || KChunk == 256);
    using C = W4A16StageCfg<KChunk, NS, IsMxFp4>;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kc = K / KChunk;
    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t scale_stride = static_cast<size_t>(K >> (IsMxFp4 ? 5 : 4));

    auto w_row_idx = [&](int r) -> int {
        if constexpr (GU) {
            return r < 32 ? (row_off0 + r) : (row_off1 + (r - 32));
        } else {
            return row_off0 + r;
        }
    };

    constexpr int kWCopies = C::w_code_bytes / (kW4A16Threads * 16);  // 4 (K256) or 2 (K128)
    constexpr int kCol16Shift = (KChunk == 256) ? 3 : 2;
    constexpr int kCol16Mask = (1 << kCol16Shift) - 1;
    const uint8_t* wc_src[kWCopies];
    uint32_t wc_dst_off[kWCopies];
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
        const int id = tid + kW4A16Threads * j;
        const int r = id >> kCol16Shift;
        const int col16 = id & kCol16Mask;
        wc_src[j] = w_code_base + static_cast<size_t>(w_row_idx(r)) * code_stride + col16 * 16;
        wc_dst_off[j] = static_cast<uint32_t>(r * C::code_b + col16 * 16);
    }

    const uint8_t* ws_src =
        tid < kW4A16Rows ? (w_scale_base + static_cast<size_t>(w_row_idx(tid)) * scale_stride)
                         : nullptr;

    const int a_t = tid >> 4;
    const int a_col16 = tid & 15;
    const uint16_t* a_src =
        a_t < n ? (reinterpret_cast<const uint16_t*>(X) + static_cast<size_t>(s_arow[a_t]) * K +
                   a_col16 * 8)
                : nullptr;
    const uint32_t a_dst_off = static_cast<uint32_t>(C::w_slot + a_t * C::ast + a_col16 * 16);

    auto load_w = [&](int q, int s) {
        uint8_t* st = smem + s * C::slot;
#pragma unroll
        for (int j = 0; j < kWCopies; ++j) {
            w4a16_cp_async16_w(st + wc_dst_off[j], wc_src[j] + static_cast<size_t>(q) * C::code_b);
        }
        if (tid < kW4A16Rows) {
            if constexpr (IsMxFp4) {
                if constexpr (KChunk == 256) {
                    w4a16_cp_async8(
                        st + C::w_code_bytes + tid * 8, ws_src + static_cast<size_t>(q) * 8);
                } else {
                    w4a16_cp_async4(
                        st + C::w_code_bytes + tid * 4, ws_src + static_cast<size_t>(q) * 4);
                }
            } else {
                if constexpr (KChunk == 256) {
                    w4a16_cp_async16_w(
                        st + C::w_code_bytes + tid * 16, ws_src + static_cast<size_t>(q) * 16);
                } else {
                    w4a16_cp_async8(
                        st + C::w_code_bytes + tid * 8, ws_src + static_cast<size_t>(q) * 8);
                }
            }
        }
    };

    auto load_a = [&](int q, int s) {
        uint8_t* st = smem + s * C::slot;
        if (a_src != nullptr) {
            w4a16_cp_async16(st + a_dst_off, a_src + static_cast<size_t>(q) * KChunk);
            if constexpr (KChunk == 256) {
                w4a16_cp_async16(
                    st + a_dst_off + 256, a_src + static_cast<size_t>(q) * KChunk + 128);
            }
        } else {
            *reinterpret_cast<uint4*>(st + a_dst_off) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KChunk == 256) {
                *reinterpret_cast<uint4*>(st + a_dst_off + 256) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if constexpr (PdlWaitAfterPrefetch) {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
            }
        }
        arbi_pdl_wait();
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    } else {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    }

    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    const int ra = GU ? (8 * warp + g) : (16 * warp + 2 * g);
    const int rb = GU ? (32 + 8 * warp + g) : (16 * warp + 2 * g + 1);
    constexpr int kSteps = KChunk / 16;  // 16 (K256) or 8 (K128)

    int stage = 0;
#pragma unroll 1
    for (int q = 0; q < kc; ++q) {
        w4a16_cp_wait<NS - 2>();
        __syncthreads();
        const int next_q = q + NS - 1;
        if (next_q < kc) {
            const int next_s = (stage + NS - 1) % NS;
            load_w(next_q, next_s);
            load_a(next_q, next_s);
        }
        w4a16_cp_commit();

        const uint8_t* st = smem + stage * C::slot;
        const uint8_t* wc_ra = st + ra * C::code_b;
        const uint8_t* wc_rb = st + rb * C::code_b;
        const uint8_t* ws_ra = st + C::w_code_bytes + ra * C::scale_b;
        const uint8_t* ws_rb = st + C::w_code_bytes + rb * C::scale_b;
        const uint8_t* a_row = st + C::w_slot + g * C::ast + 4 * c;

        uint64_t sca0 = 0ull, scb0 = 0ull, sca1 = 0ull, scb1 = 0ull;
        if constexpr (!IsMxFp4) {
            sca0 = *reinterpret_cast<const uint64_t*>(ws_ra);
            scb0 = *reinterpret_cast<const uint64_t*>(ws_rb);
            if constexpr (KChunk == 256) {
                sca1 = *reinterpret_cast<const uint64_t*>(ws_ra + 8);
                scb1 = *reinterpret_cast<const uint64_t*>(ws_rb + 8);
            }
        }

#pragma unroll
        for (int m = 0; m < kSteps; ++m) {
            uint32_t sc0_h2, sc1_h2;
            if constexpr (IsMxFp4) {
                sc0_h2 = w4a16_ue8m0_f16x2(ws_ra[m >> 1]);
                sc1_h2 = w4a16_ue8m0_f16x2(ws_rb[m >> 1]);
            } else {
                const uint8_t sa =
                    (m < 8) ? static_cast<uint8_t>(sca0 >> (m * 8))
                            : static_cast<uint8_t>(sca1 >> ((m - 8) * 8));
                const uint8_t sb =
                    (m < 8) ? static_cast<uint8_t>(scb0 >> (m * 8))
                            : static_cast<uint8_t>(scb1 >> ((m - 8) * 8));
                const uint16_t sc_u16 =
                    static_cast<uint16_t>(sa) | (static_cast<uint16_t>(sb) << 8);
                const uint32_t sc_pair = w4a16_ue4m3x2_f16x2(sc_u16);
                sc0_h2 = __byte_perm(sc_pair, sc_pair, 0x1010u);
                sc1_h2 = __byte_perm(sc_pair, sc_pair, 0x3232u);
            }

            uint32_t a_frag[4];
            a_frag[0] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(wc_ra[8 * m + c]), sc0_h2);
            a_frag[2] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(wc_ra[8 * m + c + 4]), sc0_h2);
            a_frag[1] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(wc_rb[8 * m + c]), sc1_h2);
            a_frag[3] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(wc_rb[8 * m + c + 4]), sc1_h2);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m + 16);

            w4a16_mma_m16n8k16_f16(acc, a_frag, b0, b1);
        }
        stage = (stage + 1 == NS) ? 0 : (stage + 1);
    }
    w4a16_cp_wait<0>();
}

// ---------------------------------------------------------------------------
// Path B shared-expert FP8 E4M3FN K-loop (KChunk=64, NS=4 -> 20,992 B <= kSmem128)
// Supports tensor/row scales (applied in epilogue) and block-128 scales (in-loop).
// ---------------------------------------------------------------------------
template <int NS, bool GU, bool PdlWaitAfterPrefetch>
__device__ __forceinline__ void w4a16_moe_smem_k_loop_fp8(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ w_code_base,
    const float* __restrict__ fp8_scale,
    int fp8_k_blocks,
    int row_off0,
    int row_off1,
    int K,
    int n,
    const int* __restrict__ s_arow,
    const __half* __restrict__ X,
    float (&acc)[4])
{
    constexpr int kChunk = 64;
    constexpr int kCodeB = 64;
    constexpr int kWSlot = kW4A16Rows * kCodeB;  // 4096 B
    constexpr int kAst = kChunk * 2 + 16;        // 144 B
    constexpr int kASlot = kW4A16TT * kAst;      // 1152 B
    constexpr int kSlot = kWSlot + kASlot;       // 5248 B (4 * 5248 = 20992 B <= kSmem128)
    constexpr int kWCopies = kWSlot / (kW4A16Threads * 16);  // 2

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kc = K / kChunk;
    const size_t code_stride = static_cast<size_t>(K);
    const bool has_blk_sc = (fp8_scale != nullptr && fp8_k_blocks > 1);

    auto w_row_idx = [&](int r) -> int {
        if constexpr (GU) {
            return r < 32 ? (row_off0 + r) : (row_off1 + (r - 32));
        } else {
            return row_off0 + r;
        }
    };

    const uint8_t* wc_src[kWCopies];
    uint32_t wc_dst_off[kWCopies];
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
        const int id = tid + kW4A16Threads * j;
        const int r = id >> 2;
        const int col16 = id & 3;
        wc_src[j] = w_code_base + static_cast<size_t>(w_row_idx(r)) * code_stride + col16 * 16;
        wc_dst_off[j] = static_cast<uint32_t>(r * kCodeB + col16 * 16);
    }

    const int a_t = tid >> 3;
    const int a_col16 = tid & 7;
    const uint16_t* a_src =
        a_t < n ? (reinterpret_cast<const uint16_t*>(X) + static_cast<size_t>(s_arow[a_t]) * K +
                   a_col16 * 8)
                : nullptr;
    const uint32_t a_dst_off = static_cast<uint32_t>(kWSlot + a_t * kAst + a_col16 * 16);

    auto load_w = [&](int q, int s) {
        uint8_t* st = smem + s * kSlot;
#pragma unroll
        for (int j = 0; j < kWCopies; ++j) {
            w4a16_cp_async16_w(st + wc_dst_off[j], wc_src[j] + static_cast<size_t>(q) * kCodeB);
        }
    };

    auto load_a = [&](int q, int s) {
        if (a_t < kW4A16TT) {
            uint8_t* st = smem + s * kSlot;
            if (a_src != nullptr) {
                w4a16_cp_async16(st + a_dst_off, a_src + static_cast<size_t>(q) * kChunk);
            } else {
                *reinterpret_cast<uint4*>(st + a_dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if constexpr (PdlWaitAfterPrefetch) {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
            }
        }
        arbi_pdl_wait();
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    } else {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    }

    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ra = GU ? (8 * warp + g) : (16 * warp + 2 * g);
    const int rb = GU ? (32 + 8 * warp + g) : (16 * warp + 2 * g + 1);
    const int g_ra = w_row_idx(ra);
    const int g_rb = w_row_idx(rb);
    constexpr int kSteps = kChunk / 16;  // 4

    int stage = 0;
#pragma unroll 1
    for (int q = 0; q < kc; ++q) {
        w4a16_cp_wait<NS - 2>();
        __syncthreads();
        const int next_q = q + NS - 1;
        if (next_q < kc) {
            const int next_s = (stage + NS - 1) % NS;
            load_w(next_q, next_s);
            load_a(next_q, next_s);
        }
        w4a16_cp_commit();

        const uint8_t* st = smem + stage * kSlot;
        const uint8_t* wc_ra = st + ra * kCodeB;
        const uint8_t* wc_rb = st + rb * kCodeB;
        const uint8_t* a_row = st + kWSlot + g * kAst + 4 * c;

#pragma unroll
        for (int m = 0; m < kSteps; ++m) {
            uint32_t a_frag[4];
            a_frag[0] =
                w4a16_e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(wc_ra + 16 * m + 2 * c));
            a_frag[2] =
                w4a16_e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(wc_ra + 16 * m + 8 + 2 * c));
            a_frag[1] =
                w4a16_e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(wc_rb + 16 * m + 2 * c));
            a_frag[3] =
                w4a16_e4m3x2_f16x2(*reinterpret_cast<const uint16_t*>(wc_rb + 16 * m + 8 + 2 * c));

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m + 16);

            if (has_blk_sc) {
                w4a16_mma_m16n8k16_f16(blk_acc, a_frag, b0, b1);
            } else {
                w4a16_mma_m16n8k16_f16(acc, a_frag, b0, b1);
            }
        }
        if (has_blk_sc && (q & 1) == 1) {
            const int blk128 = q >> 1;
            const float sc_ra =
                __ldg(fp8_scale + static_cast<size_t>(g_ra) * fp8_k_blocks + blk128);
            const float sc_rb =
                __ldg(fp8_scale + static_cast<size_t>(g_rb) * fp8_k_blocks + blk128);
            acc[0] = fmaf(blk_acc[0], sc_ra, acc[0]);
            acc[1] = fmaf(blk_acc[1], sc_ra, acc[1]);
            acc[2] = fmaf(blk_acc[2], sc_rb, acc[2]);
            acc[3] = fmaf(blk_acc[3], sc_rb, acc[3]);
            blk_acc[0] = blk_acc[1] = blk_acc[2] = blk_acc[3] = 0.0f;
        }
        stage = (stage + 1 == NS) ? 0 : (stage + 1);
    }
    w4a16_cp_wait<0>();
}

// ---------------------------------------------------------------------------
// Path B shared-expert FP16 K-loop (KChunk=32, NS=4 -> 18,944 B <= kSmem128)
// ---------------------------------------------------------------------------
template <int NS, bool GU, bool PdlWaitAfterPrefetch>
__device__ __forceinline__ void w4a16_moe_smem_k_loop_f16(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ w_code_base,
    int row_off0,
    int row_off1,
    int K,
    int n,
    const int* __restrict__ s_arow,
    const __half* __restrict__ X,
    float (&acc)[4])
{
    constexpr int kChunk = 32;
    constexpr int kCodeB = 64;
    constexpr int kWSlot = kW4A16Rows * kCodeB;  // 4096 B
    constexpr int kAst = kChunk * 2 + 16;        // 80 B
    constexpr int kASlot = kW4A16TT * kAst;      // 640 B
    constexpr int kSlot = kWSlot + kASlot;       // 4736 B (4 * 4736 = 18944 B <= kSmem128)
    constexpr int kWCopies = kWSlot / (kW4A16Threads * 16);  // 2

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kc = K / kChunk;
    const size_t code_stride = static_cast<size_t>(K) * 2;

    auto w_row_idx = [&](int r) -> int {
        if constexpr (GU) {
            return r < 32 ? (row_off0 + r) : (row_off1 + (r - 32));
        } else {
            return row_off0 + r;
        }
    };

    const uint8_t* wc_src[kWCopies];
    uint32_t wc_dst_off[kWCopies];
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
        const int id = tid + kW4A16Threads * j;
        const int r = id >> 2;
        const int col16 = id & 3;
        wc_src[j] = w_code_base + static_cast<size_t>(w_row_idx(r)) * code_stride + col16 * 16;
        wc_dst_off[j] = static_cast<uint32_t>(r * kCodeB + col16 * 16);
    }

    const int a_t = tid >> 2;
    const int a_col16 = tid & 3;
    const uint16_t* a_src =
        a_t < n ? (reinterpret_cast<const uint16_t*>(X) + static_cast<size_t>(s_arow[a_t]) * K +
                   a_col16 * 8)
                : nullptr;
    const uint32_t a_dst_off = static_cast<uint32_t>(kWSlot + a_t * kAst + a_col16 * 16);

    auto load_w = [&](int q, int s) {
        uint8_t* st = smem + s * kSlot;
#pragma unroll
        for (int j = 0; j < kWCopies; ++j) {
            w4a16_cp_async16_w(st + wc_dst_off[j], wc_src[j] + static_cast<size_t>(q) * kCodeB);
        }
    };

    auto load_a = [&](int q, int s) {
        if (a_t < kW4A16TT) {
            uint8_t* st = smem + s * kSlot;
            if (a_src != nullptr) {
                w4a16_cp_async16(st + a_dst_off, a_src + static_cast<size_t>(q) * kChunk);
            } else {
                *reinterpret_cast<uint4*>(st + a_dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if constexpr (PdlWaitAfterPrefetch) {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
            }
        }
        arbi_pdl_wait();
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    } else {
#pragma unroll
        for (int q = 0; q < NS - 1; ++q) {
            if (q < kc) {
                load_w(q, q);
                load_a(q, q);
            }
            w4a16_cp_commit();
        }
    }

    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    const int ra = GU ? (8 * warp + g) : (16 * warp + 2 * g);
    const int rb = GU ? (32 + 8 * warp + g) : (16 * warp + 2 * g + 1);
    constexpr int kSteps = kChunk / 16;  // 2

    int stage = 0;
#pragma unroll 1
    for (int q = 0; q < kc; ++q) {
        w4a16_cp_wait<NS - 2>();
        __syncthreads();
        const int next_q = q + NS - 1;
        if (next_q < kc) {
            const int next_s = (stage + NS - 1) % NS;
            load_w(next_q, next_s);
            load_a(next_q, next_s);
        }
        w4a16_cp_commit();

        const uint8_t* st = smem + stage * kSlot;
        const uint8_t* wc_ra = st + ra * kCodeB;
        const uint8_t* wc_rb = st + rb * kCodeB;
        const uint8_t* a_row = st + kWSlot + g * kAst + 4 * c;

#pragma unroll
        for (int m = 0; m < kSteps; ++m) {
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(wc_ra + 32 * m + 4 * c);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(wc_ra + 32 * m + 16 + 4 * c);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(wc_rb + 32 * m + 4 * c);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(wc_rb + 32 * m + 16 + 4 * c);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m + 16);

            w4a16_mma_m16n8k16_f16(acc, a_frag, b0, b1);
        }
        stage = (stage + 1 == NS) ? 0 : (stage + 1);
    }
    w4a16_cp_wait<0>();
}

// ---------------------------------------------------------------------------
// Path B2: Gate/Up + Fused Activation (KChunk=128, NS=4 -> 27.1 KiB -> 3 CTAs/SM)
//          + Optional Fused Shared Expert FIRST (blockIdx.x < sh_ctas)
// ---------------------------------------------------------------------------
template <int KChunk, int NS, bool IsMxFp4 = false, bool NonGated = false>
__global__ __launch_bounds__(kW4A16Threads, (NS <= 3) ? 4 : 3) void w4a16_moe_gate_up_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tok,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ X_f16,
    __half* __restrict__ H,
    int K,
    int inter,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1,
    int T,
    int max_tiles,
    W4A16SharedParams sh,
    int sh_ctas)
{
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[kW4A16TT];
    arbi_pdl_wait();

    const int nblk = (NonGated ? inter : (2 * inter)) / kW4A16Rows;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    // Compute sh_gate_val in parallel inside CTA 0 (hidden behind 400-1200 routed CTAs).
    if (bid == 0 && sh_ctas > 0 && sh.gate_w != nullptr) {
        const uint16_t* gw_u16 = reinterpret_cast<const uint16_t*>(sh.gate_w);
        const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(X_f16);
        for (int t = warp; t < T; t += 4) {
            const uint16_t* x_row = x_u16 + static_cast<size_t>(t) * K;
            float gsum = 0.0f;
            for (int col = lane * 2; col < K; col += 64) {
                const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(x_row + col));
                float2 wf;
                if (sh.gate_bf16) {
                    wf = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(gw_u16 + col));
                } else {
                    wf = __half22float2(*reinterpret_cast<const __half2*>(gw_u16 + col));
                }
                gsum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, gsum));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
            }
            if (lane == 0) {
                sh.sh_gate_val[t] = __fdividef(1.0f, 1.0f + __expf(-gsum));
            }
        }
    }

    if (bid < sh_ctas) {
        const int sh_nblk = (NonGated ? sh.sh_inter : (2 * sh.sh_inter)) / kW4A16Rows;
        const int sh_bid = bid;
        const int sh_t_tile = sh_bid / sh_nblk;
        const int sh_rblk = sh_bid - sh_t_tile * sh_nblk;
        const int t0 = sh_t_tile * kW4A16TT;
        const int n = min(kW4A16TT, T - t0);
        if (n <= 0) {
            arbi_pdl_release();
            return;
        }

        const int i0 = sh_rblk * (NonGated ? kW4A16Rows : 32);
        const int ch = NonGated ? (i0 + warp * 16 + 2 * g) : (i0 + warp * 8 + g);
        if (tid < kW4A16TT) {
            s_arow[tid] = tid < n ? (t0 + tid) : 0;
        }
        __syncthreads();

        float acc[4];
        if (sh.sh_fmt == kShFmtF16) {
            w4a16_moe_smem_k_loop_f16<NS, !NonGated, false>(
                smem, sh.w13_code, i0, NonGated ? 0 : (sh.sh_inter + i0), K, n, s_arow, X_f16,
                acc);
        } else if (sh.sh_fmt == kShFmtFp8) {
            w4a16_moe_smem_k_loop_fp8<NS, !NonGated, false>(
                smem, sh.w13_code, sh.w13_fp8_scale, sh.w13_fp8_k_blocks, i0,
                NonGated ? 0 : (sh.sh_inter + i0), K, n, s_arow, X_f16, acc);
        } else {
            w4a16_moe_smem_k_loop<KChunk, NS, !NonGated, false, IsMxFp4>(
                smem, sh.w13_code, sh.w13_scale, i0, NonGated ? 0 : (sh.sh_inter + i0), K, n,
                s_arow, X_f16, acc);
        }

        const float sg_base = sh.w13_gs != nullptr ? sh.w13_gs[0] : 1.0f;
        const float su_base =
            sh.w13_gs != nullptr ? sh.w13_gs[sh.w13_groups > 1 ? 1 : 0] : 1.0f;
        const bool has_row_sc =
            (sh.sh_fmt == kShFmtFp8 && sh.w13_fp8_scale != nullptr && sh.w13_fp8_k_blocks == 1);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * c + p;
            if (t < n) {
                if constexpr (NonGated) {
                    const float sg0 = sg_base * (has_row_sc ? __ldg(sh.w13_fp8_scale + ch) : 1.0f);
                    const float sg1 =
                        sg_base * (has_row_sc ? __ldg(sh.w13_fp8_scale + ch + 1) : 1.0f);
                    const float h0 = w4a16_activation(
                        __fmul_rn(acc[p], sg0), 0.0f, act, p0, p1, inv_p0, inv_p1);
                    const float h1 = w4a16_activation(
                        __fmul_rn(acc[2 + p], sg1), 0.0f, act, p0, p1, inv_p0, inv_p1);
                    *reinterpret_cast<__half2*>(
                        sh.sh_h + static_cast<size_t>(t0 + t) * sh.sh_inter + ch) =
                        __floats2half2_rn(h0, h1);
                } else {
                    const float sg = sg_base * (has_row_sc ? __ldg(sh.w13_fp8_scale + ch) : 1.0f);
                    const float su =
                        su_base * (has_row_sc ? __ldg(sh.w13_fp8_scale + sh.sh_inter + ch) : 1.0f);
                    const float hv = w4a16_activation(
                        __fmul_rn(acc[p], sg), __fmul_rn(acc[2 + p], su), act, p0, p1, inv_p0,
                        inv_p1);
                    sh.sh_h[static_cast<size_t>(t0 + t) * sh.sh_inter + ch] = __float2half_rn(hv);
                }
            }
        }
        arbi_pdl_release();
        return;
    }

    const int total_tiles = *total_tiles_ptr;
    const int routed_bid = bid - sh_ctas;
    const int tile0 = routed_bid / nblk;
    const int rblk = routed_bid - tile0 * nblk;
    if (tile0 >= total_tiles) {
        arbi_pdl_release();
        return;
    }

    const int i0 = rblk * (NonGated ? kW4A16Rows : 32);
    const int ch = NonGated ? (i0 + warp * 16 + 2 * g) : (i0 + warp * 8 + g);

    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t scale_stride = static_cast<size_t>(K >> (IsMxFp4 ? 5 : 4));
    const size_t n_rows_e = static_cast<size_t>(NonGated ? inter : (2 * inter));
    const size_t exp_code_stride = n_rows_e * code_stride;
    const size_t exp_scale_stride = n_rows_e * scale_stride;

    const int e = tile_expert[tile0];
    const int e0 = tile_start[tile0];
    const int n = tile_count[tile0];
    if (tid < kW4A16TT) {
        s_arow[tid] = tid < n ? tok[e0 + tid] : 0;
    }
    __syncthreads();

    const uint8_t* wc_e = w_code + static_cast<size_t>(e) * exp_code_stride;
    const uint8_t* ws_e = w_scale + static_cast<size_t>(e) * exp_scale_stride;

    float acc[4];
    w4a16_moe_smem_k_loop<KChunk, NS, !NonGated, false, IsMxFp4>(
        smem, wc_e, ws_e, i0, NonGated ? 0 : (inter + i0), K, n, s_arow, X_f16, acc);

    const float sg = w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups] : 1.0f;
    const float su =
        w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + (w_groups > 1 ? 1 : 0)] : 1.0f;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * c + p;
        if (t < n) {
            if constexpr (NonGated) {
                const float h0 = w4a16_activation(
                    __fmul_rn(acc[p], sg), 0.0f, act, p0, p1, inv_p0, inv_p1);
                const float h1 = w4a16_activation(
                    __fmul_rn(acc[2 + p], sg), 0.0f, act, p0, p1, inv_p0, inv_p1);
                *reinterpret_cast<__half2*>(H + static_cast<size_t>(e0 + t) * inter + ch) =
                    __floats2half2_rn(h0, h1);
            } else {
                const float hv = w4a16_activation(
                    __fmul_rn(acc[p], sg), __fmul_rn(acc[2 + p], su), act, p0, p1, inv_p0, inv_p1);
                H[static_cast<size_t>(e0 + t) * inter + ch] = __float2half_rn(hv);
            }
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path B3: Down Projection ONLY (zero __threadfence, zero ticket atomics!)
//          + Optional Fused Shared Expert Down FIRST (blockIdx.x < sh_ctas)
// Writes compact BF16 slot_out [slots, H], pre-PDL-wait prefetches w2 weights,
// 20.3 KiB SMEM (NS=3, sm_120+ -> 4 CTAs/SM = 16 warps/SM) or 27.1 KiB (NS=4).
// ---------------------------------------------------------------------------
template <int KChunk, int NS, bool IsMxFp4 = false>
__global__ __launch_bounds__(kW4A16Threads, (KChunk == 256) ? 3 : ((NS <= 3) ? 4 : 3))
void w4a16_moe_down_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ dst,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ H,
    __nv_bfloat16* __restrict__ slot_out,
    int inter,
    int H_dim,
    int T,
    int max_tiles,
    W4A16SharedParams sh,
    int sh_ctas)
{
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[kW4A16TT];

    const int nblk = H_dim / kW4A16Rows;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    if (bid < sh_ctas) {
        const int sh_bid = bid;
        const int sh_t_tile = sh_bid / nblk;
        const int sh_rblk = sh_bid - sh_t_tile * nblk;
        const int t0 = sh_t_tile * kW4A16TT;
        const int n = min(kW4A16TT, T - t0);
        if (n <= 0) {
            arbi_pdl_wait();
            arbi_pdl_release();
            return;
        }

        const int n0 = sh_rblk * kW4A16Rows;
        const int ch = n0 + warp * 16 + 2 * g;
        if (tid < kW4A16TT) {
            s_arow[tid] = t0 + tid;
        }
        __syncthreads();

        float acc[4];
        if (sh.sh_fmt == kShFmtF16) {
            w4a16_moe_smem_k_loop_f16<NS, false, true>(
                smem, sh.w2_code, n0, 0, sh.sh_inter, n, s_arow, sh.sh_h, acc);
        } else if (sh.sh_fmt == kShFmtFp8) {
            w4a16_moe_smem_k_loop_fp8<NS, false, true>(
                smem, sh.w2_code, sh.w2_fp8_scale, sh.w2_fp8_k_blocks, n0, 0, sh.sh_inter, n,
                s_arow, sh.sh_h, acc);
        } else {
            w4a16_moe_smem_k_loop<KChunk, NS, false, true, IsMxFp4>(
                smem, sh.w2_code, sh.w2_scale, n0, 0, sh.sh_inter, n, s_arow, sh.sh_h, acc);
        }

        const int sh_per_g = H_dim / sh.w2_groups;
        const int sh_goff = sh.w2_groups > 1 ? (ch / sh_per_g) : 0;
        const float sd = sh.w2_gs != nullptr ? sh.w2_gs[sh_goff] : 1.0f;
        const bool has_row_sc =
            (sh.sh_fmt == kShFmtFp8 && sh.w2_fp8_scale != nullptr && sh.w2_fp8_k_blocks == 1);
        const float s0 = sd * (has_row_sc ? __ldg(sh.w2_fp8_scale + ch) : 1.0f);
        const float s1 = sd * (has_row_sc ? __ldg(sh.w2_fp8_scale + ch + 1) : 1.0f);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * c + p;
            if (t < n) {
                const float gv = sh.gate_w != nullptr ? sh.sh_gate_val[t0 + t] : 1.0f;
                const __nv_bfloat162 v = __floats2bfloat162_rn(
                    __fmul_rn(acc[p], s0 * gv), __fmul_rn(acc[2 + p], s1 * gv));
                *reinterpret_cast<__nv_bfloat162*>(
                    sh.sh_out + static_cast<size_t>(t0 + t) * H_dim + ch) = v;
            }
        }
        arbi_pdl_release();
        return;
    }

    const int routed_bid = bid - sh_ctas;
    const int tile = routed_bid / nblk;
    const int rblk = routed_bid - tile * nblk;
    const int total_tiles = *total_tiles_ptr;
    if (tile >= total_tiles) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    const int n0 = rblk * kW4A16Rows;
    const int ch = n0 + warp * 16 + 2 * g;

    const int e = tile_expert[tile];
    const int e0 = tile_start[tile];
    const int n = tile_count[tile];
    if (tid < kW4A16TT) {
        s_arow[tid] = e0 + tid;
    }
    __syncthreads();

    const size_t code_stride = static_cast<size_t>(inter >> 1);
    const size_t scale_stride = static_cast<size_t>(inter >> (IsMxFp4 ? 5 : 4));
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_stride;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_stride;
    const uint8_t* wc_e = w_code + static_cast<size_t>(e) * exp_code_stride;
    const uint8_t* ws_e = w_scale + static_cast<size_t>(e) * exp_scale_stride;

    float acc[4];
    w4a16_moe_smem_k_loop<KChunk, NS, false, true, IsMxFp4>(
        smem, wc_e, ws_e, n0, 0, inter, n, s_arow, H, acc);

    const int per_group = H_dim / w_groups;
    const int g_off = w_groups > 1 ? (ch / per_group) : 0;
    const float sd = w_gs != nullptr ? w_gs[static_cast<size_t>(e) * w_groups + g_off] : 1.0f;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * c + p;
        if (t < n) {
            const __nv_bfloat162 v =
                __floats2bfloat162_rn(__fmul_rn(acc[p], sd), __fmul_rn(acc[2 + p], sd));
            *reinterpret_cast<__nv_bfloat162*>(
                slot_out + static_cast<size_t>(dst[e0 + t]) * H_dim + ch) = v;
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path B4: Multi-CTA 1-Warp Zero-SMEM Zero-Barrier Vectorized PDL Combine
// Grid: dim3(H_dim / 128, T), Block: 32 (1 warp, 4 consecutive elems/lane = 128/CTA)
// Saturates SMs even at T=4 (72 CTAs for H=2304), vectorized uint2/float4 stores!
// ---------------------------------------------------------------------------
template <typename OutT, bool HasShared>
__global__ __launch_bounds__(32) void w4a16_moe_vec_combine_kernel(
    const __nv_bfloat16* __restrict__ slot_out,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const OutT* __restrict__ shared,
    const __nv_bfloat16* __restrict__ sh_out,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int H_dim)
{
    const int lane = static_cast<int>(threadIdx.x);
    const int col4 = static_cast<int>(blockIdx.x) * 32 + lane;
    const int r = static_cast<int>(blockIdx.y);
    const int h4 = H_dim >> 2;

    // Pre-PDL-wait: load routing metadata into warp registers (topk_ids & weights are ready!).
    int my_valid = 0;
    float my_w = 0.0f;
    if (lane < top_k) {
        const int slot = r * top_k + lane;
        const int eid = topk_ids[slot];
        my_valid = (eid >= 0 && eid < n_experts) ? 1 : 0;
        my_w = weights[slot];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (HasShared) {
        if (sh_out == nullptr) {
            const OutT* sh_p = shared + static_cast<size_t>(r) * H_dim + col4 * 4;
            a0 = w4a16_load_scalar_f32<OutT>(sh_p + 0);
            a1 = w4a16_load_scalar_f32<OutT>(sh_p + 1);
            a2 = w4a16_load_scalar_f32<OutT>(sh_p + 2);
            a3 = w4a16_load_scalar_f32<OutT>(sh_p + 3);
        }
    }

    arbi_pdl_wait();

    const uint2* slot_u2 = reinterpret_cast<const uint2*>(slot_out);
    for (int q = 0; q < top_k; ++q) {
        const int valid = __shfl_sync(0xffffffffu, my_valid, q);
        if (!valid) {
            continue;
        }
        const float wq = __shfl_sync(0xffffffffu, my_w, q);
        const size_t slot = static_cast<size_t>(r * top_k + q);
        const uint2 v = slot_u2[slot * h4 + col4];
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        a0 = fmaf(wq, f01.x, a0);
        a1 = fmaf(wq, f01.y, a1);
        a2 = fmaf(wq, f23.x, a2);
        a3 = fmaf(wq, f23.y, a3);
    }

    if (sh_out != nullptr) {
        const uint2 sv =
            reinterpret_cast<const uint2*>(sh_out)[static_cast<size_t>(r) * h4 + col4];
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        a0 += f01.x;
        a1 += f01.y;
        a2 += f23.x;
        a3 += f23.y;
    }

    OutT* out_p = out + static_cast<size_t>(r) * H_dim + col4 * 4;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        uint2 ov;
        *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(a2, a3);
        *reinterpret_cast<uint2*>(out_p) = ov;
    } else if constexpr (std::is_same_v<OutT, __half>) {
        uint2 ov;
        *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(a0, a1);
        *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(a2, a3);
        *reinterpret_cast<uint2*>(out_p) = ov;
    } else {
        *reinterpret_cast<float4*>(out_p) = make_float4(a0, a1, a2, a3);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path B-Small (sm_120+, T >= 3, slots <= 32, NVFP4 gated):
//   Zero-SMEM Register-Pipelined 4-warp (64 rows/CTA, 6 CTAs/SM, 0 barriers,
//   0 B SMEM, 0 B spills) Gate/Up + Down kernels.
//   Reaches 83.2-83.5% GDDR7 on gate_up and 74.5-76.9% GDDR7 on down at M=4
//   (-0.31 to -0.52 ms/40L vs SMEM Path B).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w4a16_reg_load_k128_nvfp4(
    const uint8_t* __restrict__ wc_r0,
    const uint8_t* __restrict__ wc_r1,
    const uint8_t* __restrict__ ws_r0,
    const uint8_t* __restrict__ ws_r1,
    int ks,
    int t4,
    uint4& r0,
    uint4& r1,
    uint64_t& sc0,
    uint64_t& sc1)
{
    const int code_off = ks * 64 + t4 * 16;
    r0 = w4a16_ldg_u4_evict_l2_128b(reinterpret_cast<const uint4*>(wc_r0 + code_off));
    r1 = w4a16_ldg_u4_evict_l2_128b(reinterpret_cast<const uint4*>(wc_r1 + code_off));
    const int sc_off = ks * 8;
    sc0 = __ldg(reinterpret_cast<const uint64_t*>(ws_r0 + sc_off));
    sc1 = __ldg(reinterpret_cast<const uint64_t*>(ws_r1 + sc_off));
}

__device__ __forceinline__ void w4a16_reg_mma_step_nvfp4(
    float (&c)[4],
    uint32_t w00_word,
    uint32_t w01_word,
    uint32_t w10_word,
    uint32_t w11_word,
    uint8_t sc0,
    uint8_t sc1,
    const __half* __restrict__ xg,
    bool g_ok,
    int k_off,
    int t4)
{
    const int shft = t4 * 8;
    const uint16_t sc_pair_u16 = static_cast<uint16_t>(sc0) | (static_cast<uint16_t>(sc1) << 8);
    const uint32_t sc_pair = w4a16_ue4m3x2_f16x2(sc_pair_u16);
    const uint32_t sc0_h2 = __byte_perm(sc_pair, sc_pair, 0x1010u);
    const uint32_t sc1_h2 = __byte_perm(sc_pair, sc_pair, 0x3232u);

    uint32_t a_frag[4];
    a_frag[0] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w00_word >> shft)), sc0_h2);
    a_frag[1] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w10_word >> shft)), sc1_h2);
    a_frag[2] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w01_word >> shft)), sc0_h2);
    a_frag[3] = w4a16_hmul2_u32(w4a16_e2m1x2_f16x2(static_cast<uint8_t>(w11_word >> shft)), sc1_h2);

    const int x_col = k_off + 2 * t4;
    const uint32_t b0 = g_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col)) : 0u;
    const uint32_t b1 = g_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col + 8)) : 0u;
    w4a16_mma_m16n8k16_f16(c, a_frag, b0, b1);
}

__device__ __forceinline__ void w4a16_reg_k_loop_nvfp4(
    const uint8_t* __restrict__ wc_r0,
    const uint8_t* __restrict__ wc_r1,
    const uint8_t* __restrict__ ws_r0,
    const uint8_t* __restrict__ ws_r1,
    const __half* __restrict__ xg,
    bool g_ok,
    int k_tiles,
    int g,
    int t4,
    bool has_pre,
    uint4 r0_pre,
    uint4 r1_pre,
    uint64_t sc0_pre,
    uint64_t sc1_pre,
    float (&acc)[4])
{
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    if (k_tiles <= 0) return;

    uint4 r0_cur, r1_cur;
    uint64_t sc0_cur, sc1_cur;
    if (has_pre) {
        r0_cur = r0_pre;
        r1_cur = r1_pre;
        sc0_cur = sc0_pre;
        sc1_cur = sc1_pre;
    } else {
        w4a16_reg_load_k128_nvfp4(
            wc_r0, wc_r1, ws_r0, ws_r1, 0, t4, r0_cur, r1_cur, sc0_cur, sc1_cur);
    }

    #pragma unroll 1
    for (int ks = 0; ks < k_tiles; ++ks) {
        uint4 r0_nxt, r1_nxt;
        uint64_t sc0_nxt, sc1_nxt;
        if (ks + 1 < k_tiles) {
            w4a16_reg_load_k128_nvfp4(
                wc_r0, wc_r1, ws_r0, ws_r1, ks + 1, t4, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt);
        }

        const int k_base = ks * 128;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src_lane = (g << 2) | s;
            {
                const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                const int step = 2 * s;
                w4a16_reg_mma_step_nvfp4(
                    acc, w00, w01, w10, w11,
                    static_cast<uint8_t>(sc0_cur >> (step * 8)),
                    static_cast<uint8_t>(sc1_cur >> (step * 8)),
                    xg, g_ok, k_base + step * 16, t4);
            }
            {
                const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);
                const int step = 2 * s + 1;
                w4a16_reg_mma_step_nvfp4(
                    acc, w00, w01, w10, w11,
                    static_cast<uint8_t>(sc0_cur >> (step * 8)),
                    static_cast<uint8_t>(sc1_cur >> (step * 8)),
                    xg, g_ok, k_base + step * 16, t4);
            }
        }

        if (ks + 1 < k_tiles) {
            r0_cur = r0_nxt;
            r1_cur = r1_nxt;
            sc0_cur = sc0_nxt;
            sc1_cur = sc1_nxt;
        }
    }
}

static __global__ __launch_bounds__(kW4A16Threads, 6) void w4a16_moe_gate_up_reg_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tok,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ X_f16,
    __half* __restrict__ H,
    int K,
    int inter,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1,
    int T,
    W4A16SharedParams sh,
    int sh_ctas)
{
    constexpr int kChPerCta = 32;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int k_tiles = K >> 7;
    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t scale_stride = static_cast<size_t>(K >> 4);

    arbi_pdl_wait();

    if (bid == 0 && sh_ctas > 0 && sh.gate_w != nullptr) {
        const uint16_t* gw_u16 = reinterpret_cast<const uint16_t*>(sh.gate_w);
        const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(X_f16);
        for (int t = warp; t < T; t += 4) {
            const uint16_t* x_row = x_u16 + static_cast<size_t>(t) * K;
            float gsum = 0.0f;
            for (int col = lane * 2; col < K; col += 64) {
                const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(x_row + col));
                float2 wf;
                if (sh.gate_bf16) {
                    wf = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(gw_u16 + col));
                } else {
                    wf = __half22float2(*reinterpret_cast<const __half2*>(gw_u16 + col));
                }
                gsum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, gsum));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
            }
            if (lane == 0) {
                sh.sh_gate_val[t] = __fdividef(1.0f, 1.0f + __expf(-gsum));
            }
        }
    }

    const int nblk = inter / kChPerCta;
    const bool is_shared = (bid < sh_ctas);
    int e = 0, e0 = 0, n = 0, ch = 0, cur_inter = inter, t_row = 0;
    const uint8_t* wc_base = nullptr;
    const uint8_t* ws_base = nullptr;
    const float* cur_gs = nullptr;
    int cur_groups = 1;
    __half* h_out = nullptr;

    if (is_shared) {
        const int sh_nblk = sh.sh_inter / kChPerCta;
        const int sh_t_tile = bid / sh_nblk;
        const int sh_rblk = bid - sh_t_tile * sh_nblk;
        const int t0 = sh_t_tile * kW4A16TT;
        n = min(kW4A16TT, T - t0);
        if (n <= 0) {
            arbi_pdl_release();
            return;
        }
        cur_inter = sh.sh_inter;
        ch = sh_rblk * kChPerCta + warp * 8 + g;
        t_row = (g < n) ? (t0 + g) : 0;
        e0 = t0;
        wc_base = sh.w13_code;
        ws_base = sh.w13_scale;
        cur_gs = sh.w13_gs;
        cur_groups = sh.w13_groups;
        h_out = sh.sh_h;
    } else {
        const int total_tiles = *total_tiles_ptr;
        const int routed_bid = bid - sh_ctas;
        const int tile0 = routed_bid / nblk;
        const int rblk = routed_bid - tile0 * nblk;
        if (tile0 >= total_tiles) {
            arbi_pdl_release();
            return;
        }
        e = tile_expert[tile0];
        e0 = tile_start[tile0];
        n = tile_count[tile0];
        ch = rblk * kChPerCta + warp * 8 + g;
        t_row = (g < n) ? tok[e0 + g] : 0;
        const size_t n_rows_e = static_cast<size_t>(2 * inter);
        wc_base = w_code + static_cast<size_t>(e) * n_rows_e * code_stride;
        ws_base = w_scale + static_cast<size_t>(e) * n_rows_e * scale_stride;
        cur_gs = w_gs;
        cur_groups = w_groups;
        h_out = H;
    }

    const uint8_t* wc_r0 = wc_base + static_cast<size_t>(ch) * code_stride;
    const uint8_t* wc_r1 = wc_base + static_cast<size_t>(cur_inter + ch) * code_stride;
    const uint8_t* ws_r0 = ws_base + static_cast<size_t>(ch) * scale_stride;
    const uint8_t* ws_r1 = ws_base + static_cast<size_t>(cur_inter + ch) * scale_stride;
    const bool g_ok = (g < n);
    const __half* xg = g_ok ? (X_f16 + static_cast<size_t>(t_row) * K) : nullptr;

    float acc[4];
    w4a16_reg_k_loop_nvfp4(
        wc_r0, wc_r1, ws_r0, ws_r1, xg, g_ok, k_tiles, g, t4,
        false, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0ull, 0ull, acc);

    const float sg = cur_gs != nullptr ? cur_gs[static_cast<size_t>(e) * cur_groups] : 1.0f;
    const float su =
        cur_gs != nullptr
            ? cur_gs[static_cast<size_t>(e) * cur_groups + (cur_groups > 1 ? 1 : 0)]
            : 1.0f;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * t4 + p;
        if (t < n) {
            const float hv = w4a16_activation(
                __fmul_rn(acc[p], sg), __fmul_rn(acc[2 + p], su), act, p0, p1, inv_p0, inv_p1);
            h_out[static_cast<size_t>(e0 + t) * cur_inter + ch] = __float2half_rn(hv);
        }
    }
    arbi_pdl_release();
}

static __global__ __launch_bounds__(kW4A16Threads, 6) void w4a16_moe_down_reg_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ dst,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    int w_groups,
    const __half* __restrict__ H,
    __nv_bfloat16* __restrict__ slot_out,
    int inter,
    int H_dim,
    int T,
    W4A16SharedParams sh,
    int sh_ctas)
{
    const int nblk = H_dim / kW4A16Rows;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const bool is_shared = (bid < sh_ctas);
    int e = 0, e0 = 0, n = 0, ch = 0, cur_inter = inter;
    const uint8_t* wc_r0 = nullptr;
    const uint8_t* wc_r1 = nullptr;
    const uint8_t* ws_r0 = nullptr;
    const uint8_t* ws_r1 = nullptr;
    const float* cur_gs = nullptr;
    int cur_groups = 1;
    const __half* h_in = nullptr;

    bool active = true;
    if (is_shared) {
        const int sh_t_tile = bid / nblk;
        const int sh_rblk = bid - sh_t_tile * nblk;
        const int t0 = sh_t_tile * kW4A16TT;
        n = min(kW4A16TT, T - t0);
        if (n <= 0) {
            active = false;
        } else {
            cur_inter = sh.sh_inter;
            ch = sh_rblk * kW4A16Rows + warp * 16 + 2 * g;
            e0 = t0;
            const size_t code_stride = static_cast<size_t>(cur_inter >> 1);
            const size_t scale_stride = static_cast<size_t>(cur_inter >> 4);
            wc_r0 = sh.w2_code + static_cast<size_t>(ch) * code_stride;
            wc_r1 = wc_r0 + code_stride;
            ws_r0 = sh.w2_scale + static_cast<size_t>(ch) * scale_stride;
            ws_r1 = ws_r0 + scale_stride;
            cur_gs = sh.w2_gs;
            cur_groups = sh.w2_groups;
            h_in = sh.sh_h;
        }
    } else {
        const int total_tiles = *total_tiles_ptr;
        const int routed_bid = bid - sh_ctas;
        const int tile = routed_bid / nblk;
        const int rblk = routed_bid - tile * nblk;
        if (tile >= total_tiles) {
            active = false;
        } else {
            e = tile_expert[tile];
            e0 = tile_start[tile];
            n = tile_count[tile];
            ch = rblk * kW4A16Rows + warp * 16 + 2 * g;
            const size_t code_stride = static_cast<size_t>(inter >> 1);
            const size_t scale_stride = static_cast<size_t>(inter >> 4);
            const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_stride;
            const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_stride;
            wc_r0 = w_code + static_cast<size_t>(e) * exp_code_stride +
                    static_cast<size_t>(ch) * code_stride;
            wc_r1 = wc_r0 + code_stride;
            ws_r0 = w_scale + static_cast<size_t>(e) * exp_scale_stride +
                    static_cast<size_t>(ch) * scale_stride;
            ws_r1 = ws_r0 + scale_stride;
            cur_gs = w_gs;
            cur_groups = w_groups;
            h_in = H;
        }
    }

    if (!active) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    uint4 r0_pre, r1_pre;
    uint64_t sc0_pre, sc1_pre;
    w4a16_reg_load_k128_nvfp4(wc_r0, wc_r1, ws_r0, ws_r1, 0, t4, r0_pre, r1_pre, sc0_pre, sc1_pre);

    arbi_pdl_wait();

    const int k_tiles = cur_inter >> 7;
    const bool g_ok = (g < n);
    const __half* xg = g_ok ? (h_in + static_cast<size_t>(e0 + g) * cur_inter) : nullptr;

    float acc[4];
    w4a16_reg_k_loop_nvfp4(
        wc_r0, wc_r1, ws_r0, ws_r1, xg, g_ok, k_tiles, g, t4,
        true, r0_pre, r1_pre, sc0_pre, sc1_pre, acc);

    const int per_group = H_dim / cur_groups;
    const int g_off = cur_groups > 1 ? (ch / per_group) : 0;
    const float sd = cur_gs != nullptr ? cur_gs[static_cast<size_t>(e) * cur_groups + g_off] : 1.0f;

    if (is_shared) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * t4 + p;
            if (t < n) {
                const float gv = sh.gate_w != nullptr ? sh.sh_gate_val[e0 + t] : 1.0f;
                const __nv_bfloat162 v = __floats2bfloat162_rn(
                    __fmul_rn(acc[p], sd * gv), __fmul_rn(acc[2 + p], sd * gv));
                *reinterpret_cast<__nv_bfloat162*>(
                    sh.sh_out + static_cast<size_t>(e0 + t) * H_dim + ch) = v;
            }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * t4 + p;
            if (t < n) {
                const __nv_bfloat162 v =
                    __floats2bfloat162_rn(__fmul_rn(acc[p], sd), __fmul_rn(acc[2 + p], sd));
                *reinterpret_cast<__nv_bfloat162*>(
                    slot_out + static_cast<size_t>(dst[e0 + t]) * H_dim + ch) = v;
            }
        }
    }
    arbi_pdl_release();
}

}  // namespace arbi_streamk_nvfp4
