// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Blackwell (sm_120a) + Ada (sm_89) + Ampere/Hopper (sm_80..sm_90)
// High-Throughput NVFP4 W4A16 Dense Decode Kernels (M = 1..8, BF16/FP16).
//
// Two specialized CUDAGraph-safe paths:
//
// 1. M == 1 (`nvfp4_w4a16_dense_m1_kernel`):
//    - Zero-sync, zero-atomic, zero-workspace persistent warp-local GEMV.
//    - Stages x [1, K] (converted to FP16 once per CTA if BF16, with optional
//      fused RMSNorm in-place during SMEM staging) in SMEM once, then each warp
//      walks its contiguous row slice 2 rows at a time with double-buffered 16B
//      coalesced L2::128B weight loads (`uint4`) + 2B UE4M3/E4M3FN scale loads
//      (`uint16_t`), reusing x from registers across both rows.
//    - In-register unpack via PTX `cvt.rn.f16x2.e2m1x2` (sm_120+) or 3-op
//      `__byte_perm` LUT (sm_80..sm_90), `cvt.rn.f16x2.e4m3x2` (sm_89+) or
//      exact software E4M3FN unpack (sm_80..sm_86), dual-accumulator `__hfma2`
//      dot32 contraction, warp-shuffle reduction, and direct epilogue store.
//
// 2. M = 2..16 (`nvfp4_w4a16_dense_m_kernel<ActT, TileM>`, also M == 1 fallback):
//    - 1-Wave Stream-K Transposed Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//      decode kernel with 2 KiB (`TileM=8`, M=1..8) or 4 KiB (`TileM=16`, M=9..16,
//      2 MMA-N=8 tiles sharing 100% of weight loads and E2M1/E4M3 unpack ALU) SMEM,
//      zero K-loop `__syncthreads()`, double-buffered L2::128B `uint4` weight loads,
//      pre-PDL-wait cold-start weight prefetch, optional fused RMSNorm (per-row inv_rms
//      computed once per CTA in SMEM + on-the-fly norm_weight multiply), and FP16-operand
//      MMA (casting only 2 activation pairs when x is BF16 instead of 4 weight pairs).
//    - Deterministic arrival-ordered fan-in-8 reduction into a preallocated
//      self-resetting StreamkWorkspace (zero memset, zero spin-wait).
//
// Supports K divisible by 128, N divisible by 16 (including non-128-multiple
// lm_head shapes such as 202048 and 248320), BF16/FP16 activations & output,
// row-major (and padded row-major via ld_scale) E4M3FN scales, optional scalar
// or per-group FP32 global scale, and optional bias.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"
#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi_kernels::nvfp4_dense {

using arbi::streamk::DenseUnit;
using arbi::streamk::StreamkWorkspace;
using arbi::streamk::cta_start;
using arbi::streamk::kDefaultFanIn;
using arbi::streamk::streamk_dense_drive;

// ---------------------------------------------------------------------------
// Hardware & Portable E2M1 / E4M3FN Unpack + Load Primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 dense_ldg_u4_l2_128b(const uint4* ptr)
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

__device__ __forceinline__ uint4 dense_ldg_u4_evict_l2_128b(const uint4* ptr)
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

__device__ __forceinline__ uint32_t dense_e2m1x2_f16x2(uint8_t b)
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

__device__ __forceinline__ uint32_t dense_e4m3x2_f16x2(uint16_t packed_u16)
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
        if (e == 0u) {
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

__device__ __forceinline__ uint32_t dense_hmul2_u32(uint32_t a, uint32_t b)
{
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ uint32_t dense_bf16x2_to_f16x2(uint32_t bf2_bits)
{
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
    const float2 f2 = __bfloat1622float2(b2);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void dense_mma_m16n8k16_f16(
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

// ---------------------------------------------------------------------------
// Path 1: M == 1 Persistent Zero-Sync Warp-Local 2-Row Vectorized GEMV
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dot32_nvfp4_f16_regs(
    const uint4& w16,
    uint16_t sc2,
    const uint4& x0,
    const uint4& x1,
    const uint4& x2,
    const uint4& x3)
{
    const uint32_t sc_h2_u = dense_e4m3x2_f16x2(sc2);
    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2_u));

    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);

    const uint32_t d0 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x));
    const uint32_t d1 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 8));
    const uint32_t d2 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 16));
    const uint32_t d3 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 24));
    const uint32_t d4 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y));
    const uint32_t d5 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 8));
    const uint32_t d6 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 16));
    const uint32_t d7 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 24));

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

    const uint32_t e0 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z));
    const uint32_t e1 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 8));
    const uint32_t e2 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 16));
    const uint32_t e3 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 24));
    const uint32_t e4 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w));
    const uint32_t e5 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 8));
    const uint32_t e6 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 16));
    const uint32_t e7 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 24));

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

template <typename ActT>
__device__ __forceinline__ void dense_store_epilogue_row(
    ActT* __restrict__ out,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    int row,
    int per_group,
    int w_groups,
    float wg_single,
    float alpha,
    float acc)
{
    const float scale =
        (w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[row / per_group]) : (alpha * wg_single);
    float v = acc * scale;
    if (bias != nullptr) {
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            v += __bfloat162float(bias[row]);
        } else {
            v += __half2float(bias[row]);
        }
    }
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        out[row] = __float2bfloat16_rn(v);
    } else {
        out[row] = __float2half_rn(v);
    }
}

template <typename ActT, int BlockThreads = 128, bool HasNorm = false>
__global__ __launch_bounds__(BlockThreads, BlockThreads <= 128 ? 6 : 2) void nvfp4_w4a16_dense_m1_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    const ActT* __restrict__ norm_weight,
    ActT* __restrict__ out,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    float rms_eps)
{
    constexpr int kWarps = BlockThreads / 32;
    extern __shared__ __align__(16) uint8_t smem[];
    __half2* s_xh2 = reinterpret_cast<__half2*>(smem);
    const uint4* s_xu4 = reinterpret_cast<const uint4*>(smem);
    __shared__ float s_warp_sq[kWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int cta = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    const int r_start = static_cast<int>((static_cast<int64_t>(cta) * N) / grid);
    const int r_end = static_cast<int>((static_cast<int64_t>(cta + 1) * N) / grid);
    if (r_start >= r_end) return;

    const int n_blk32 = K >> 5;
    const size_t ld_code_u4 = static_cast<size_t>(K >> 5);    // K / 32 uint4s per row
    const size_t ld_scale_u16 = static_cast<size_t>(ld_scale >> 1);  // ld_scale / 2 uint16s per row
    const uint4* wc_u4 = reinterpret_cast<const uint4*>(w_code);
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(w_scale);

    // Pre-PDL-wait cold-start prefetch of the first 2 rows' first uint4 chunk.
    const int first_r0 = r_start + warp;
    const int first_r1 = first_r0 + kWarps;
    uint4 w0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc0_pre = 0u;
    uint16_t sc1_pre = 0u;
    bool has_pre = false;
    if (first_r0 < r_end && lane < n_blk32) {
        w0_pre =
            dense_ldg_u4_evict_l2_128b(wc_u4 + static_cast<size_t>(first_r0) * ld_code_u4 + lane);
        sc0_pre = __ldg(ws_u16 + static_cast<size_t>(first_r0) * ld_scale_u16 + lane);
        if (first_r1 < r_end) {
            w1_pre = dense_ldg_u4_evict_l2_128b(
                wc_u4 + static_cast<size_t>(first_r1) * ld_code_u4 + lane);
            sc1_pre = __ldg(ws_u16 + static_cast<size_t>(first_r1) * ld_scale_u16 + lane);
        }
        has_pre = true;
    }

    arbi_pdl_wait();

    // Stage x [1, K] into SMEM as FP16 once per CTA (with optional fused RMSNorm).
    if constexpr (HasNorm) {
        const int k2 = K >> 1;
        float sq = 0.0f;
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x);
            for (int i = tid; i < k2; i += BlockThreads) {
                const float2 f = __bfloat1622float2(x_bf2[i]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        } else {
            const __half2* x_h2 = reinterpret_cast<const __half2*>(x);
            for (int i = tid; i < k2; i += BlockThreads) {
                const float2 f = __half22float2(x_h2[i]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        if (lane == 0) {
            s_warp_sq[warp] = sq;
        }
        __syncthreads();
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total_sq += s_warp_sq[w];
        }
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + rms_eps);
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x);
            const __nv_bfloat162* nw_bf2 = reinterpret_cast<const __nv_bfloat162*>(norm_weight);
            for (int i = tid; i < k2; i += BlockThreads) {
                const float2 xf = __bfloat1622float2(x_bf2[i]);
                const float2 wf = __bfloat1622float2(__ldg(nw_bf2 + i));
                s_xh2[i] = __floats2half2_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            }
        } else {
            const __half2* x_h2 = reinterpret_cast<const __half2*>(x);
            const __half2* nw_h2 = reinterpret_cast<const __half2*>(norm_weight);
            for (int i = tid; i < k2; i += BlockThreads) {
                const float2 xf = __half22float2(x_h2[i]);
                const float2 wf = __half22float2(__ldg(nw_h2 + i));
                s_xh2[i] = __floats2half2_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            }
        }
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        uint4* s_u4 = reinterpret_cast<uint4*>(smem);
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += BlockThreads) {
            const uint4 xv = x_u4[i];
            uint4 sv;
            sv.x = dense_bf16x2_to_f16x2(xv.x);
            sv.y = dense_bf16x2_to_f16x2(xv.y);
            sv.z = dense_bf16x2_to_f16x2(xv.z);
            sv.w = dense_bf16x2_to_f16x2(xv.w);
            s_u4[i] = sv;
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        uint4* s_u4 = reinterpret_cast<uint4*>(smem);
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += BlockThreads) {
            s_u4[i] = x_u4[i];
        }
    }
    __syncthreads();

    const int per_group = (w_groups > 1) ? (N / w_groups) : N;
    const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;

    // Walk 2 rows at a time per warp (reusing x from registers across both rows).
    int r = first_r0;
    for (; r + kWarps < r_end; r += 2 * kWarps) {
        const int r0 = r;
        const int r1 = r + kWarps;
        const uint4* wc0 = wc_u4 + static_cast<size_t>(r0) * ld_code_u4;
        const uint4* wc1 = wc_u4 + static_cast<size_t>(r1) * ld_code_u4;
        const uint16_t* ws0 = ws_u16 + static_cast<size_t>(r0) * ld_scale_u16;
        const uint16_t* ws1 = ws_u16 + static_cast<size_t>(r1) * ld_scale_u16;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (lane < n_blk32) {
            uint4 w0_cur, w1_cur;
            uint16_t sc0_cur, sc1_cur;
            if (has_pre) {
                w0_cur = w0_pre;
                w1_cur = w1_pre;
                sc0_cur = sc0_pre;
                sc1_cur = sc1_pre;
                has_pre = false;
            } else {
                w0_cur = dense_ldg_u4_evict_l2_128b(wc0 + lane);
                w1_cur = dense_ldg_u4_evict_l2_128b(wc1 + lane);
                sc0_cur = __ldg(ws0 + lane);
                sc1_cur = __ldg(ws1 + lane);
            }

            #pragma unroll 1
            for (int kb = lane; kb < n_blk32; kb += 32) {
                uint4 w0_nxt, w1_nxt;
                uint16_t sc0_nxt, sc1_nxt;
                const int kb_nxt = kb + 32;
                if (kb_nxt < n_blk32) {
                    w0_nxt = dense_ldg_u4_evict_l2_128b(wc0 + kb_nxt);
                    w1_nxt = dense_ldg_u4_evict_l2_128b(wc1 + kb_nxt);
                    sc0_nxt = __ldg(ws0 + kb_nxt);
                    sc1_nxt = __ldg(ws1 + kb_nxt);
                }

                const uint4* xp = s_xu4 + kb * 4;
                const uint4 x0 = xp[0];
                const uint4 x1 = xp[1];
                const uint4 x2 = xp[2];
                const uint4 x3 = xp[3];

                acc0 += dot32_nvfp4_f16_regs(w0_cur, sc0_cur, x0, x1, x2, x3);
                acc1 += dot32_nvfp4_f16_regs(w1_cur, sc1_cur, x0, x1, x2, x3);

                if (kb_nxt < n_blk32) {
                    w0_cur = w0_nxt;
                    w1_cur = w1_nxt;
                    sc0_cur = sc0_nxt;
                    sc1_cur = sc1_nxt;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            dense_store_epilogue_row(out, w_gs, bias, r0, per_group, w_groups, wg_single, alpha,
                                     acc0);
            dense_store_epilogue_row(out, w_gs, bias, r1, per_group, w_groups, wg_single, alpha,
                                     acc1);
        }
    }

    // Handle final odd row for this warp, if any.
    if (r < r_end) {
        const uint4* wc0 = wc_u4 + static_cast<size_t>(r) * ld_code_u4;
        const uint16_t* ws0 = ws_u16 + static_cast<size_t>(r) * ld_scale_u16;
        float acc0 = 0.0f;

        if (lane < n_blk32) {
            uint4 w0_cur;
            uint16_t sc0_cur;
            if (has_pre) {
                w0_cur = w0_pre;
                sc0_cur = sc0_pre;
                has_pre = false;
            } else {
                w0_cur = dense_ldg_u4_evict_l2_128b(wc0 + lane);
                sc0_cur = __ldg(ws0 + lane);
            }

            #pragma unroll 1
            for (int kb = lane; kb < n_blk32; kb += 32) {
                uint4 w0_nxt;
                uint16_t sc0_nxt;
                const int kb_nxt = kb + 32;
                if (kb_nxt < n_blk32) {
                    w0_nxt = dense_ldg_u4_evict_l2_128b(wc0 + kb_nxt);
                    sc0_nxt = __ldg(ws0 + kb_nxt);
                }
                const uint4* xp = s_xu4 + kb * 4;
                acc0 += dot32_nvfp4_f16_regs(w0_cur, sc0_cur, xp[0], xp[1], xp[2], xp[3]);
                if (kb_nxt < n_blk32) {
                    w0_cur = w0_nxt;
                    sc0_cur = sc0_nxt;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        }
        if (lane == 0) {
            dense_store_epilogue_row(out, w_gs, bias, r, per_group, w_groups, wg_single, alpha,
                                     acc0);
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path 1B: M == 1 Zero-SMEM KSplit=4 Half-Warp GEMV (2 rows/CTA, 128 threads)
//   - Designed for narrow-to-medium N (e.g. N=512..4096, K>=2048) where 8-row
//     CTAs under-fill high-SM GPUs (sm_120 170 SMs, sm_89 128 SMs).
//   - 8 half-warps per CTA: 4 half-warps split K on row 0, 4 on row 1.
//   - Zero SMEM staging of x (direct L1/L2 __ldg), zero initial __syncthreads,
//     pre-PDL-wait prefetch, L1::evict_first.L2::128B streaming weight loads,
//     late arbi_pdl_release(), bit-exact deterministic 4-way SMEM reduction.
// ---------------------------------------------------------------------------
template <typename ActT>
__device__ __forceinline__ void dense_load_x32_f16(
    const ActT* __restrict__ x, int kb, uint4& x0, uint4& x1, uint4& x2, uint4& x3)
{
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(kb) * 4;
    const uint4 r0 = __ldg(x_u4 + 0);
    const uint4 r1 = __ldg(x_u4 + 1);
    const uint4 r2 = __ldg(x_u4 + 2);
    const uint4 r3 = __ldg(x_u4 + 3);
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        x0 = make_uint4(dense_bf16x2_to_f16x2(r0.x), dense_bf16x2_to_f16x2(r0.y),
                        dense_bf16x2_to_f16x2(r0.z), dense_bf16x2_to_f16x2(r0.w));
        x1 = make_uint4(dense_bf16x2_to_f16x2(r1.x), dense_bf16x2_to_f16x2(r1.y),
                        dense_bf16x2_to_f16x2(r1.z), dense_bf16x2_to_f16x2(r1.w));
        x2 = make_uint4(dense_bf16x2_to_f16x2(r2.x), dense_bf16x2_to_f16x2(r2.y),
                        dense_bf16x2_to_f16x2(r2.z), dense_bf16x2_to_f16x2(r2.w));
        x3 = make_uint4(dense_bf16x2_to_f16x2(r3.x), dense_bf16x2_to_f16x2(r3.y),
                        dense_bf16x2_to_f16x2(r3.z), dense_bf16x2_to_f16x2(r3.w));
    } else {
        x0 = r0;
        x1 = r1;
        x2 = r2;
        x3 = r3;
    }
}

template <typename ActT>
__global__ __launch_bounds__(128, 6) void nvfp4_w4a16_dense_m1_ks4_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha)
{
    __shared__ float s_part[2][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;       // 0..7
    const int lane = tid & 15;     // 0..15
    const int row_local = hw >> 2; // 0 or 1
    const int k_grp = hw & 3;      // 0..3
    const int row = static_cast<int>(blockIdx.x) * 2 + row_local;

    const int n_blk32 = K >> 5;
    const size_t ld_code_u4 = static_cast<size_t>(K >> 5);
    const size_t ld_scale_u16 = static_cast<size_t>(ld_scale >> 1);
    const uint4* wc_row =
        reinterpret_cast<const uint4*>(w_code) + static_cast<size_t>(row) * ld_code_u4;
    const uint16_t* ws_row =
        reinterpret_cast<const uint16_t*>(w_scale) + static_cast<size_t>(row) * ld_scale_u16;

    const int kb0 = k_grp * 16 + lane;
    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_cur = 0u;
    if (kb0 < n_blk32) {
        w_cur = dense_ldg_u4_evict_l2_128b(wc_row + kb0);
        sc_cur = __ldg(ws_row + kb0);
    }

    arbi_pdl_wait();

    float acc = 0.0f;
    if (kb0 < n_blk32) {
        #pragma unroll 1
        for (int kb = kb0; kb < n_blk32; kb += 64) {
            uint4 w_nxt;
            uint16_t sc_nxt;
            const int kb_nxt = kb + 64;
            if (kb_nxt < n_blk32) {
                w_nxt = dense_ldg_u4_evict_l2_128b(wc_row + kb_nxt);
                sc_nxt = __ldg(ws_row + kb_nxt);
            }
            uint4 x0, x1, x2, x3;
            dense_load_x32_f16<ActT>(x, kb, x0, x1, x2, x3);
            acc += dot32_nvfp4_f16_regs(w_cur, sc_cur, x0, x1, x2, x3);
            if (kb_nxt < n_blk32) {
                w_cur = w_nxt;
                sc_cur = sc_nxt;
            }
        }
    }

    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(hw_mask, acc, off);
    }
    if (lane == 0) {
        s_part[row_local][k_grp] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const int r_out = static_cast<int>(blockIdx.x) * 2 + tid;
        const float total =
            (s_part[tid][0] + s_part[tid][1]) + (s_part[tid][2] + s_part[tid][3]);
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;
        dense_store_epilogue_row(out, w_gs, bias, r_out, per_group, w_groups, wg_single, alpha,
                                 total);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path 2: M = 2..8 (and M == 1 fallback) 1-Wave Stream-K Transposed FP16 MMA
// ---------------------------------------------------------------------------
template <typename ActT, int TileM, int TileN>
struct DenseW4A16StoreEpilogue {
    ActT* out = nullptr;
    const float* w_gs = nullptr;
    const ActT* bias = nullptr;
    int N = 0;
    int w_groups = 1;
    float alpha = 1.0f;

    __device__ __forceinline__ void operator()(
        const DenseUnit& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int num_threads = static_cast<int>(blockDim.x);
        const int m_valid = unit.m_end - unit.m_start;
        const int n_valid = unit.n_end - unit.n_start;
        if (m_valid <= 0 || n_valid <= 0) return;

        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;
        const int total = m_valid * n_valid;
        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const int col = unit.n_start + c;
            const float scale = (w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[col / per_group])
                                                                  : (alpha * wg_single);
            float v = acc_smem[r * TileN + c] * scale;
            if (bias != nullptr) {
                if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                    v += __bfloat162float(bias[col]);
                } else {
                    v += __half2float(bias[col]);
                }
            }
            const int64_t out_off = static_cast<int64_t>(unit.m_start + r) * N + col;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                out[out_off] = __float2bfloat16_rn(v);
            } else {
                out[out_off] = __float2half_rn(v);
            }
        }
    }
};

template <int TileM>
struct alignas(16) DenseW4A16Shared {
    alignas(16) float acc_smem[TileM * 64];  // 2 KiB (TileM=8) or 4 KiB (TileM=16)
    alignas(16) float inv_rms[TileM];        // 32 B / 64 B (only used when HasNorm=true)
};

__device__ __forceinline__ void dense_load_k128(
    const uint8_t* __restrict__ wc_r0,
    const uint8_t* __restrict__ wc_r1,
    const uint8_t* __restrict__ ws_r0,
    const uint8_t* __restrict__ ws_r1,
    bool r0_ok,
    bool r1_ok,
    int ks,
    int ld_code,
    int ld_scale_valid,
    int t4,
    uint4& r0,
    uint4& r1,
    uint64_t& sc0,
    uint64_t& sc1)
{
    const int code_off = ks * 64 + t4 * 16;
    const bool k_code_ok = code_off < ld_code;
    r0 = (r0_ok && k_code_ok)
             ? dense_ldg_u4_evict_l2_128b(reinterpret_cast<const uint4*>(wc_r0 + code_off))
             : make_uint4(0u, 0u, 0u, 0u);
    r1 = (r1_ok && k_code_ok)
             ? dense_ldg_u4_evict_l2_128b(reinterpret_cast<const uint4*>(wc_r1 + code_off))
             : make_uint4(0u, 0u, 0u, 0u);

    const int sc_off = ks * 8;
    if (sc_off + 8 <= ld_scale_valid) {
        sc0 = r0_ok ? __ldg(reinterpret_cast<const uint64_t*>(ws_r0 + sc_off)) : 0ull;
        sc1 = r1_ok ? __ldg(reinterpret_cast<const uint64_t*>(ws_r1 + sc_off)) : 0ull;
    } else {
        const uint32_t lo0 =
            (r0_ok && sc_off + 4 <= ld_scale_valid)
                ? __ldg(reinterpret_cast<const uint32_t*>(ws_r0 + sc_off))
                : 0u;
        const uint32_t lo1 =
            (r1_ok && sc_off + 4 <= ld_scale_valid)
                ? __ldg(reinterpret_cast<const uint32_t*>(ws_r1 + sc_off))
                : 0u;
        sc0 = static_cast<uint64_t>(lo0);
        sc1 = static_cast<uint64_t>(lo1);
    }
}

template <typename ActT>
__device__ __forceinline__ float2 dense_act2_to_float2(uint32_t bits)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
    } else {
        return __half22float2(*reinterpret_cast<const __half2*>(&bits));
    }
}

template <typename ActT, bool HasNorm>
__device__ __forceinline__ void dense_load_b_pair(
    const ActT* __restrict__ xg,
    bool g_ok,
    int x_col,
    int K,
    float inv_rms_g,
    float2 nw0_f,
    float2 nw1_f,
    uint32_t& b0,
    uint32_t& b1)
{
    const bool x_ok = g_ok && (x_col < K);
    b0 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col)) : 0u;
    b1 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col + 8)) : 0u;
    if constexpr (HasNorm) {
        if (x_ok) {
            const float2 f0 = dense_act2_to_float2<ActT>(b0);
            const float2 f1 = dense_act2_to_float2<ActT>(b1);
            const __half2 h0 = __floats2half2_rn(
                f0.x * inv_rms_g * nw0_f.x, f0.y * inv_rms_g * nw0_f.y);
            const __half2 h1 = __floats2half2_rn(
                f1.x * inv_rms_g * nw1_f.x, f1.y * inv_rms_g * nw1_f.y);
            b0 = *reinterpret_cast<const uint32_t*>(&h0);
            b1 = *reinterpret_cast<const uint32_t*>(&h1);
        }
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        if (x_ok) {
            b0 = dense_bf16x2_to_f16x2(b0);
            b1 = dense_bf16x2_to_f16x2(b1);
        }
    }
}

template <typename ActT, int TileM, bool HasNorm>
__device__ __forceinline__ void dense_mma_step_f16(
    float (&c0)[4],
    float (&c1)[4],
    uint32_t w00_word,
    uint32_t w01_word,
    uint32_t w10_word,
    uint32_t w11_word,
    uint8_t sc0,
    uint8_t sc1,
    const ActT* __restrict__ xg0,
    bool g0_ok,
    float inv_rms0,
    const ActT* __restrict__ xg1,
    bool g1_ok,
    float inv_rms1,
    const ActT* __restrict__ norm_weight,
    int k_off,
    int K,
    int t4)
{
    const int shft = t4 * 8;
    const uint16_t sc_pair_u16 = static_cast<uint16_t>(sc0) | (static_cast<uint16_t>(sc1) << 8);
    const uint32_t sc_pair = dense_e4m3x2_f16x2(sc_pair_u16);
    const uint32_t sc0_h2 = __byte_perm(sc_pair, sc_pair, 0x1010u);
    const uint32_t sc1_h2 = __byte_perm(sc_pair, sc_pair, 0x3232u);

    uint32_t a_frag[4];
    a_frag[0] = dense_hmul2_u32(dense_e2m1x2_f16x2(static_cast<uint8_t>(w00_word >> shft)), sc0_h2);
    a_frag[1] = dense_hmul2_u32(dense_e2m1x2_f16x2(static_cast<uint8_t>(w10_word >> shft)), sc1_h2);
    a_frag[2] = dense_hmul2_u32(dense_e2m1x2_f16x2(static_cast<uint8_t>(w01_word >> shft)), sc0_h2);
    a_frag[3] = dense_hmul2_u32(dense_e2m1x2_f16x2(static_cast<uint8_t>(w11_word >> shft)), sc1_h2);

    const int x_col = k_off + 2 * t4;
    float2 nw0_f = make_float2(1.0f, 1.0f);
    float2 nw1_f = make_float2(1.0f, 1.0f);
    if constexpr (HasNorm) {
        if (x_col < K) {
            nw0_f = dense_act2_to_float2<ActT>(
                __ldg(reinterpret_cast<const uint32_t*>(norm_weight + x_col)));
            nw1_f = dense_act2_to_float2<ActT>(
                __ldg(reinterpret_cast<const uint32_t*>(norm_weight + x_col + 8)));
        }
    }

    uint32_t b0, b1;
    dense_load_b_pair<ActT, HasNorm>(xg0, g0_ok, x_col, K, inv_rms0, nw0_f, nw1_f, b0, b1);
    dense_mma_m16n8k16_f16(c0, a_frag, b0, b1);

    if constexpr (TileM == 16) {
        uint32_t b0_hi, b1_hi;
        dense_load_b_pair<ActT, HasNorm>(
            xg1, g1_ok, x_col, K, inv_rms1, nw0_f, nw1_f, b0_hi, b1_hi);
        dense_mma_m16n8k16_f16(c1, a_frag, b0_hi, b1_hi);
    }
}

template <typename ActT, int TileM = 8, bool HasNorm = false>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a16_dense_m_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    const ActT* __restrict__ norm_weight,
    ActT* __restrict__ out,
    int M,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    float rms_eps,
    StreamkWorkspace ws)
{
    static_assert(TileM == 8 || TileM == 16, "TileM must be 8 or 16");
    constexpr int kTileM = TileM;
    constexpr int kTileN = 64;
    constexpr int kTileK = 128;

    extern __shared__ __align__(16) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<DenseW4A16Shared<TileM>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_warp = warp & 3;   // 0..3: 16 N-rows each (4 x 16 = 64)
    const int k_warp = warp >> 2;  // 0..1: 2-way in-CTA K-parallelism
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int t4 = lane & 3;       // 0..3
    const int row0_local = n_warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int ld_code = K >> 1;
    const int ld_scale_valid = K >> 4;
    const bool g0_ok = (g < M);
    const ActT* xg0 = g0_ok ? (x + static_cast<int64_t>(g) * K) : nullptr;
    const bool g1_ok = (TileM == 16) && ((g + 8) < M);
    const ActT* xg1 = g1_ok ? (x + static_cast<int64_t>(g + 8) * K) : nullptr;

    // Pre-PDL-wait cold-start weight prefetch for this CTA's first Stream-K unit.
    uint4 r0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint64_t sc0_pre = 0ull;
    uint64_t sc1_pre = 0ull;
    bool has_prefetch = false;
    if (M > 0 && N > 0 && K > 0) {
        const int n_tiles = (N + kTileN - 1) / kTileN;
        const int k_tiles = (K + kTileK - 1) / kTileK;
        const int64_t W = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(k_tiles);
        const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                              ? static_cast<int>(gridDim.x)
                              : ws.max_ctas;
        const int P = static_cast<int>((static_cast<int64_t>(max_p) < W) ? max_p : W);
        const int cta = static_cast<int>(blockIdx.x);
        if (P > 0 && cta < P) {
            const int64_t a0 = cta_start(cta, W, P);
            const int64_t a1 = cta_start(cta + 1, W, P);
            if (a0 < a1) {
                const int64_t unit_idx = a0 / k_tiles;
                const int64_t p_u = unit_idx * k_tiles;
                const int first_k0 = static_cast<int>(a0 - p_u);
                const int64_t rem = a1 - p_u;
                const int first_k1 = (rem < k_tiles) ? static_cast<int>(rem) : k_tiles;
                const int first_ks = first_k0 + k_warp;
                if (first_ks < first_k1) {
                    const int first_n_start = static_cast<int>(unit_idx) * kTileN;
                    const int gn0 = first_n_start + row0_local;
                    const int gn1 = first_n_start + row1_local;
                    const bool r0_ok = (gn0 < N);
                    const bool r1_ok = (gn1 < N);
                    const uint8_t* wc_r0 =
                        r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr;
                    const uint8_t* wc_r1 =
                        r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr;
                    const uint8_t* ws_r0 =
                        r0_ok ? (w_scale + static_cast<int64_t>(gn0) * ld_scale) : nullptr;
                    const uint8_t* ws_r1 =
                        r1_ok ? (w_scale + static_cast<int64_t>(gn1) * ld_scale) : nullptr;
                    dense_load_k128(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, first_ks, ld_code,
                        ld_scale_valid, t4, r0_pre, r1_pre, sc0_pre, sc1_pre);
                    has_prefetch = true;
                }
            }
        }
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    // Optional fused RMSNorm: compute inv_rms[0..M-1] once per CTA in SMEM (8 warps, 16B loads).
    float inv_rms0 = 1.0f;
    float inv_rms1 = 1.0f;
    if constexpr (HasNorm) {
        const int k8 = K >> 3;
        for (int m = warp; m < M; m += 8) {
            const uint4* xm_u4 =
                reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
            float sq = 0.0f;
            for (int i = lane; i < k8; i += 32) {
                const uint4 v = __ldg(xm_u4 + i);
                const float2 f0 = dense_act2_to_float2<ActT>(v.x);
                const float2 f1 = dense_act2_to_float2<ActT>(v.y);
                const float2 f2 = dense_act2_to_float2<ActT>(v.z);
                const float2 f3 = dense_act2_to_float2<ActT>(v.w);
                sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
                sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
                sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
                sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            }
            if (lane == 0) {
                sh.inv_rms[m] = rsqrtf(sq / static_cast<float>(K) + rms_eps);
            }
        }
        __syncthreads();
        inv_rms0 = g0_ok ? sh.inv_rms[g] : 0.0f;
        if constexpr (TileM == 16) {
            inv_rms1 = g1_ok ? sh.inv_rms[g + 8] : 0.0f;
        }
    }

    DenseW4A16StoreEpilogue<ActT, kTileM, kTileN> epilogue{out, w_gs, bias, N, w_groups, alpha};

    streamk_dense_drive<kTileM, kTileN, kTileK, kDefaultFanIn>(
        M, N, K, ws, sh.acc_smem,
        [&](const DenseUnit& unit, int k0, int k1, float* acc_smem) {
            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int gn0 = unit.n_start + row0_local;
            const int gn1 = unit.n_start + row1_local;
            const bool r0_ok = (gn0 < N);
            const bool r1_ok = (gn1 < N);
            const uint8_t* wc_r0 =
                r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr;
            const uint8_t* wc_r1 =
                r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr;
            const uint8_t* ws_r0 =
                r0_ok ? (w_scale + static_cast<int64_t>(gn0) * ld_scale) : nullptr;
            const uint8_t* ws_r1 =
                r1_ok ? (w_scale + static_cast<int64_t>(gn1) * ld_scale) : nullptr;

            const int ks_start = k0 + k_warp;
            if (ks_start < k1) {
                uint4 r0_cur, r1_cur;
                uint64_t sc0_cur, sc1_cur;
                if (has_prefetch) {
                    r0_cur = r0_pre;
                    r1_cur = r1_pre;
                    sc0_cur = sc0_pre;
                    sc1_cur = sc1_pre;
                    has_prefetch = false;
                } else {
                    dense_load_k128(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks_start, ld_code,
                        ld_scale_valid, t4, r0_cur, r1_cur, sc0_cur, sc1_cur);
                }

                #pragma unroll 1
                for (int ks = ks_start; ks < k1; ks += 2) {
                    uint4 r0_nxt, r1_nxt;
                    uint64_t sc0_nxt, sc1_nxt;
                    if (ks + 2 < k1) {
                        dense_load_k128(
                            wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks + 2, ld_code,
                            ld_scale_valid, t4, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt);
                    }

                    const int k_base = ks * kTileK;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int src_lane = (g << 2) | s;
                        {
                            const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                            const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                            const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                            const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                            const int step = 2 * s;
                            dense_mma_step_f16<ActT, TileM, HasNorm>(
                                c0, c1, w00, w01, w10, w11,
                                static_cast<uint8_t>(sc0_cur >> (step * 8)),
                                static_cast<uint8_t>(sc1_cur >> (step * 8)),
                                xg0, g0_ok, inv_rms0, xg1, g1_ok, inv_rms1, norm_weight,
                                k_base + step * 16, K, t4);
                        }
                        {
                            const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                            const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                            const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                            const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);
                            const int step = 2 * s + 1;
                            dense_mma_step_f16<ActT, TileM, HasNorm>(
                                c0, c1, w00, w01, w10, w11,
                                static_cast<uint8_t>(sc0_cur >> (step * 8)),
                                static_cast<uint8_t>(sc1_cur >> (step * 8)),
                                xg0, g0_ok, inv_rms0, xg1, g1_ok, inv_rms1, norm_weight,
                                k_base + step * 16, K, t4);
                        }
                    }

                    if (ks + 2 < k1) {
                        r0_cur = r0_nxt;
                        r1_cur = r1_nxt;
                        sc0_cur = sc0_nxt;
                        sc1_cur = sc1_nxt;
                    }
                }
            }

            const int m0 = 2 * t4;
            const int m1 = m0 + 1;
            if (k_warp == 0) {
                acc_smem[m0 * kTileN + row0_local] = c0[0];
                acc_smem[m1 * kTileN + row0_local] = c0[1];
                acc_smem[m0 * kTileN + row1_local] = c0[2];
                acc_smem[m1 * kTileN + row1_local] = c0[3];
                if constexpr (TileM == 16) {
                    acc_smem[(m0 + 8) * kTileN + row0_local] = c1[0];
                    acc_smem[(m1 + 8) * kTileN + row0_local] = c1[1];
                    acc_smem[(m0 + 8) * kTileN + row1_local] = c1[2];
                    acc_smem[(m1 + 8) * kTileN + row1_local] = c1[3];
                }
            }
            __syncthreads();
            if (k_warp == 1) {
                acc_smem[m0 * kTileN + row0_local] += c0[0];
                acc_smem[m1 * kTileN + row0_local] += c0[1];
                acc_smem[m0 * kTileN + row1_local] += c0[2];
                acc_smem[m1 * kTileN + row1_local] += c0[3];
                if constexpr (TileM == 16) {
                    acc_smem[(m0 + 8) * kTileN + row0_local] += c1[0];
                    acc_smem[(m1 + 8) * kTileN + row0_local] += c1[1];
                    acc_smem[(m0 + 8) * kTileN + row1_local] += c1[2];
                    acc_smem[(m1 + 8) * kTileN + row1_local] += c1[3];
                }
            }
        },
        epilogue);
}

// ---------------------------------------------------------------------------
// Path 2B: M = 2..32 Zero-Atomic N-Tiled High-Occupancy Verify Kernel
//   - 128 threads (4 warps x 16 N-rows = 64 N-rows/CTA), 6 CTAs/SM = 24 warps/SM
//     on sm_120+ (3x CTA occupancy vs Stream-K, zero atomics, zero partial_acc).
//   - Loops over M in TileM (=8 or 16) chunks so M = 17..32 (--spec 32!) stays
//     on zero-quant W4A16.
//   - L1::evict_first.L2::128B weight streaming + pre-PDL-wait prefetch + late PDL.
// ---------------------------------------------------------------------------
template <typename ActT, int TileM, bool HasNorm>
__global__ __launch_bounds__(128, (TileM == 16) ? 4 : 6) void nvfp4_w4a16_dense_m_ntiled_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    const ActT* __restrict__ norm_weight,
    ActT* __restrict__ out,
    int M,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    float rms_eps)
{
    static_assert(TileM == 8 || TileM == 16, "TileM must be 8 or 16");
    constexpr int kTileN = 64;
    constexpr int kTileK = 128;

    __shared__ float s_inv_rms[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3: 16 N-rows each (4 x 16 = 64)
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t4 = lane & 3;     // 0..3
    const int row0_local = warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int ld_code = K >> 1;
    const int ld_scale_valid = K >> 4;
    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = (K + kTileK - 1) / kTileK;

    // Pre-PDL-wait cold-start prefetch for the first N-tile, ks = 0.
    const int first_tile = static_cast<int>(blockIdx.x);
    uint4 r0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint64_t sc0_pre = 0ull;
    uint64_t sc1_pre = 0ull;
    bool has_pre = false;
    if (first_tile < n_tiles && k_tiles > 0) {
        const int gn0 = first_tile * kTileN + row0_local;
        const int gn1 = first_tile * kTileN + row1_local;
        const bool r0_ok = (gn0 < N);
        const bool r1_ok = (gn1 < N);
        dense_load_k128(
            r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr,
            r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr,
            r0_ok ? (w_scale + static_cast<int64_t>(gn0) * ld_scale) : nullptr,
            r1_ok ? (w_scale + static_cast<int64_t>(gn1) * ld_scale) : nullptr,
            r0_ok, r1_ok, 0, ld_code, ld_scale_valid, t4,
            r0_pre, r1_pre, sc0_pre, sc1_pre);
        has_pre = true;
    }

    arbi_pdl_wait();

    if constexpr (HasNorm) {
        const int k8 = K >> 3;
        for (int m = warp; m < M; m += 4) {
            const uint4* xm_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
            float sq = 0.0f;
            for (int i = lane; i < k8; i += 32) {
                const uint4 v = __ldg(xm_u4 + i);
                const float2 f0 = dense_act2_to_float2<ActT>(v.x);
                const float2 f1 = dense_act2_to_float2<ActT>(v.y);
                const float2 f2 = dense_act2_to_float2<ActT>(v.z);
                const float2 f3 = dense_act2_to_float2<ActT>(v.w);
                sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
                sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
                sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
                sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            }
            if (lane == 0) {
                s_inv_rms[m] = rsqrtf(sq / static_cast<float>(K) + rms_eps);
            }
        }
        __syncthreads();
    }

    const int per_group = (w_groups > 1) ? (N / w_groups) : N;
    const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;
    const int m0 = 2 * t4;
    const int m1 = m0 + 1;

    for (int tile = first_tile; tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
        const int gn0 = tile * kTileN + row0_local;
        const int gn1 = tile * kTileN + row1_local;
        const bool r0_ok = (gn0 < N);
        const bool r1_ok = (gn1 < N);
        const uint8_t* wc_r0 = r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr;
        const uint8_t* wc_r1 = r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr;
        const uint8_t* ws_r0 = r0_ok ? (w_scale + static_cast<int64_t>(gn0) * ld_scale) : nullptr;
        const uint8_t* ws_r1 = r1_ok ? (w_scale + static_cast<int64_t>(gn1) * ld_scale) : nullptr;

        const float scale0 =
            (r0_ok && w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[gn0 / per_group])
                                                       : (alpha * wg_single);
        const float scale1 =
            (r1_ok && w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[gn1 / per_group])
                                                       : (alpha * wg_single);
        float b0_f = 0.0f;
        float b1_f = 0.0f;
        if (bias != nullptr) {
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                b0_f = r0_ok ? __bfloat162float(__ldg(bias + gn0)) : 0.0f;
                b1_f = r1_ok ? __bfloat162float(__ldg(bias + gn1)) : 0.0f;
            } else {
                b0_f = r0_ok ? __half2float(__ldg(bias + gn0)) : 0.0f;
                b1_f = r1_ok ? __half2float(__ldg(bias + gn1)) : 0.0f;
            }
        }

        for (int m_base = 0; m_base < M; m_base += TileM) {
            const int g0_idx = m_base + g;
            const bool g0_ok = (g0_idx < M);
            const ActT* xg0 = g0_ok ? (x + static_cast<int64_t>(g0_idx) * K) : nullptr;
            const float inv_rms0 = (HasNorm && g0_ok) ? s_inv_rms[g0_idx] : 1.0f;

            const int g1_idx = m_base + g + 8;
            const bool g1_ok = (TileM == 16) && (g1_idx < M);
            const ActT* xg1 = g1_ok ? (x + static_cast<int64_t>(g1_idx) * K) : nullptr;
            const float inv_rms1 = (HasNorm && g1_ok) ? s_inv_rms[g1_idx] : 1.0f;

            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint4 r0_cur, r1_cur;
            uint64_t sc0_cur, sc1_cur;
            if (has_pre) {
                r0_cur = r0_pre;
                r1_cur = r1_pre;
                sc0_cur = sc0_pre;
                sc1_cur = sc1_pre;
                has_pre = false;
            } else {
                dense_load_k128(
                    wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, 0, ld_code, ld_scale_valid, t4,
                    r0_cur, r1_cur, sc0_cur, sc1_cur);
            }

            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                uint4 r0_nxt, r1_nxt;
                uint64_t sc0_nxt, sc1_nxt;
                if (ks + 1 < k_tiles) {
                    dense_load_k128(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks + 1, ld_code, ld_scale_valid,
                        t4, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt);
                }

                const int k_base = ks * kTileK;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = (g << 2) | s;
                    {
                        const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                        const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                        const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                        const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                        const int step = 2 * s;
                        dense_mma_step_f16<ActT, TileM, HasNorm>(
                            c0, c1, w00, w01, w10, w11,
                            static_cast<uint8_t>(sc0_cur >> (step * 8)),
                            static_cast<uint8_t>(sc1_cur >> (step * 8)),
                            xg0, g0_ok, inv_rms0, xg1, g1_ok, inv_rms1, norm_weight,
                            k_base + step * 16, K, t4);
                    }
                    {
                        const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                        const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                        const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                        const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);
                        const int step = 2 * s + 1;
                        dense_mma_step_f16<ActT, TileM, HasNorm>(
                            c0, c1, w00, w01, w10, w11,
                            static_cast<uint8_t>(sc0_cur >> (step * 8)),
                            static_cast<uint8_t>(sc1_cur >> (step * 8)),
                            xg0, g0_ok, inv_rms0, xg1, g1_ok, inv_rms1, norm_weight,
                            k_base + step * 16, K, t4);
                    }
                }

                if (ks + 1 < k_tiles) {
                    r0_cur = r0_nxt;
                    r1_cur = r1_nxt;
                    sc0_cur = sc0_nxt;
                    sc1_cur = sc1_nxt;
                }
            }

            auto store_val = [&](int row_m, int col_n, float val) {
                if (row_m < M && col_n < N) {
                    const int64_t off = static_cast<int64_t>(row_m) * N + col_n;
                    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                        out[off] = __float2bfloat16_rn(val);
                    } else {
                        out[off] = __float2half_rn(val);
                    }
                }
            };
            if (r0_ok) {
                store_val(m_base + m0, gn0, fmaf(c0[0], scale0, b0_f));
                store_val(m_base + m1, gn0, fmaf(c0[1], scale0, b0_f));
                if constexpr (TileM == 16) {
                    store_val(m_base + m0 + 8, gn0, fmaf(c1[0], scale0, b0_f));
                    store_val(m_base + m1 + 8, gn0, fmaf(c1[1], scale0, b0_f));
                }
            }
            if (r1_ok) {
                store_val(m_base + m0, gn1, fmaf(c0[2], scale1, b1_f));
                store_val(m_base + m1, gn1, fmaf(c0[3], scale1, b1_f));
                if constexpr (TileM == 16) {
                    store_val(m_base + m0 + 8, gn1, fmaf(c1[2], scale1, b1_f));
                    store_val(m_base + m1 + 8, gn1, fmaf(c1[3], scale1, b1_f));
                }
            }
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Path 3: Fused NVFP4 lm_head + Argmax (M = 1..32, zero [M, V] HBM write!)
//   - Keeps per-row (best_val, best_idx) in registers across all N-tiles of a CTA,
//     reduces within CTA to write only [M, grid] (val, idx) pairs (~64 KiB vs 8-16 MiB),
//     followed by a 1-CTA final reduce kernel (< 2 us).
//   - Exact tie-breaking: strictly greater OR (equal && lower index), matching torch.argmax.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void argmax_update(float& bv, int32_t& bi, float v, int32_t idx)
{
    if (v > bv || (v == bv && idx < bi)) {
        bv = v;
        bi = idx;
    }
}

template <typename ActT, int TileM>
__global__ __launch_bounds__(128, 6) void nvfp4_w4a16_dense_argmax_stage1_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    float* __restrict__ block_vals,    // [M, gridDim.x]
    int32_t* __restrict__ block_idxs,  // [M, gridDim.x]
    int M,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha)
{
    static_assert(TileM == 8 || TileM == 16, "TileM must be 8 or 16");
    constexpr int kTileN = 64;
    constexpr int kTileK = 128;

    __shared__ float s_val[4][16];
    __shared__ int32_t s_idx[4][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int row0_local = warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int ld_code = K >> 1;
    const int ld_scale_valid = K >> 4;
    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = (K + kTileK - 1) / kTileK;
    const int per_group = (w_groups > 1) ? (N / w_groups) : N;
    const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;

    arbi_pdl_wait();

    // Process M in TileM chunks (1 chunk for M<=16, 2 chunks for M=17..32).
    for (int m_base = 0; m_base < M; m_base += TileM) {
        const int g0_idx = m_base + g;
        const bool g0_ok = (g0_idx < M);
        const ActT* xg0 = g0_ok ? (x + static_cast<int64_t>(g0_idx) * K) : nullptr;
        const int g1_idx = m_base + g + 8;
        const bool g1_ok = (TileM == 16) && (g1_idx < M);
        const ActT* xg1 = g1_ok ? (x + static_cast<int64_t>(g1_idx) * K) : nullptr;

        // Each lane holds running best for m0 = 2*t4, m1 = 2*t4+1 (and +8 when TileM==16)
        // across all N-rows (gn0, gn1) it touches in this CTA.
        float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
        int32_t bi0 = INT32_MAX, bi1 = INT32_MAX, bi2 = INT32_MAX, bi3 = INT32_MAX;

        for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles;
             tile += static_cast<int>(gridDim.x)) {
            const int gn0 = tile * kTileN + row0_local;
            const int gn1 = tile * kTileN + row1_local;
            const bool r0_ok = (gn0 < N);
            const bool r1_ok = (gn1 < N);
            const uint8_t* wc_r0 =
                r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr;
            const uint8_t* wc_r1 =
                r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr;
            const uint8_t* ws_r0 =
                r0_ok ? (w_scale + static_cast<int64_t>(gn0) * ld_scale) : nullptr;
            const uint8_t* ws_r1 =
                r1_ok ? (w_scale + static_cast<int64_t>(gn1) * ld_scale) : nullptr;

            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint4 r0_cur, r1_cur;
            uint64_t sc0_cur, sc1_cur;
            dense_load_k128(
                wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, 0, ld_code, ld_scale_valid, t4,
                r0_cur, r1_cur, sc0_cur, sc1_cur);

            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                uint4 r0_nxt, r1_nxt;
                uint64_t sc0_nxt, sc1_nxt;
                if (ks + 1 < k_tiles) {
                    dense_load_k128(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks + 1, ld_code, ld_scale_valid,
                        t4, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt);
                }
                const int k_base = ks * kTileK;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = (g << 2) | s;
                    {
                        const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                        const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                        const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                        const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                        const int step = 2 * s;
                        dense_mma_step_f16<ActT, TileM, false>(
                            c0, c1, w00, w01, w10, w11,
                            static_cast<uint8_t>(sc0_cur >> (step * 8)),
                            static_cast<uint8_t>(sc1_cur >> (step * 8)),
                            xg0, g0_ok, 1.0f, xg1, g1_ok, 1.0f, nullptr,
                            k_base + step * 16, K, t4);
                    }
                    {
                        const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                        const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                        const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                        const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);
                        const int step = 2 * s + 1;
                        dense_mma_step_f16<ActT, TileM, false>(
                            c0, c1, w00, w01, w10, w11,
                            static_cast<uint8_t>(sc0_cur >> (step * 8)),
                            static_cast<uint8_t>(sc1_cur >> (step * 8)),
                            xg0, g0_ok, 1.0f, xg1, g1_ok, 1.0f, nullptr,
                            k_base + step * 16, K, t4);
                    }
                }
                if (ks + 1 < k_tiles) {
                    r0_cur = r0_nxt;
                    r1_cur = r1_nxt;
                    sc0_cur = sc0_nxt;
                    sc1_cur = sc1_nxt;
                }
            }

            const float scale0 =
                (r0_ok && w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[gn0 / per_group])
                                                           : (alpha * wg_single);
            const float scale1 =
                (r1_ok && w_gs != nullptr && w_groups > 1) ? (alpha * w_gs[gn1 / per_group])
                                                           : (alpha * wg_single);
            float b0_f = 0.0f, b1_f = 0.0f;
            if (bias != nullptr) {
                if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                    b0_f = r0_ok ? __bfloat162float(__ldg(bias + gn0)) : 0.0f;
                    b1_f = r1_ok ? __bfloat162float(__ldg(bias + gn1)) : 0.0f;
                } else {
                    b0_f = r0_ok ? __half2float(__ldg(bias + gn0)) : 0.0f;
                    b1_f = r1_ok ? __half2float(__ldg(bias + gn1)) : 0.0f;
                }
            }
            if (r0_ok) {
                argmax_update(bv0, bi0, fmaf(c0[0], scale0, b0_f), gn0);
                argmax_update(bv1, bi1, fmaf(c0[1], scale0, b0_f), gn0);
                if constexpr (TileM == 16) {
                    argmax_update(bv2, bi2, fmaf(c1[0], scale0, b0_f), gn0);
                    argmax_update(bv3, bi3, fmaf(c1[1], scale0, b0_f), gn0);
                }
            }
            if (r1_ok) {
                argmax_update(bv0, bi0, fmaf(c0[2], scale1, b1_f), gn1);
                argmax_update(bv1, bi1, fmaf(c0[3], scale1, b1_f), gn1);
                if constexpr (TileM == 16) {
                    argmax_update(bv2, bi2, fmaf(c1[2], scale1, b1_f), gn1);
                    argmax_update(bv3, bi3, fmaf(c1[3], scale1, b1_f), gn1);
                }
            }
        }

        // Reduce across g = 0..7 (same t4) within each warp via butterfly shuffles (+4, +8, +16).
        auto warp_reduce_g = [&](float& v, int32_t& idx) {
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                argmax_update(v, idx, ov, oi);
            }
        };
        warp_reduce_g(bv0, bi0);
        warp_reduce_g(bv1, bi1);
        if constexpr (TileM == 16) {
            warp_reduce_g(bv2, bi2);
            warp_reduce_g(bv3, bi3);
        }

        if (g == 0) {
            s_val[warp][2 * t4] = bv0;
            s_idx[warp][2 * t4] = bi0;
            s_val[warp][2 * t4 + 1] = bv1;
            s_idx[warp][2 * t4 + 1] = bi1;
            if constexpr (TileM == 16) {
                s_val[warp][2 * t4 + 8] = bv2;
                s_idx[warp][2 * t4 + 8] = bi2;
                s_val[warp][2 * t4 + 9] = bv3;
                s_idx[warp][2 * t4 + 9] = bi3;
            }
        }
        __syncthreads();

        if (tid < TileM) {
            const int row_m = m_base + tid;
            if (row_m < M) {
                float fv = s_val[0][tid];
                int32_t fi = s_idx[0][tid];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    argmax_update(fv, fi, s_val[w][tid], s_idx[w][tid]);
                }
                const int64_t out_off = static_cast<int64_t>(row_m) * gridDim.x + blockIdx.x;
                block_vals[out_off] = fv;
                block_idxs[out_off] = fi;
            }
        }
        __syncthreads();
    }
    arbi_pdl_release();
}

static __global__ __launch_bounds__(256) void lmhead_argmax_stage2_kernel(
    const float* __restrict__ block_vals,    // [M, num_blocks]
    const int32_t* __restrict__ block_idxs,  // [M, num_blocks]
    int64_t* __restrict__ out_ids,           // [M]
    float* __restrict__ out_vals,            // [M]
    int M,
    int num_blocks)
{
    arbi_pdl_wait();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        arbi_pdl_release();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* bv_row = block_vals + static_cast<int64_t>(m) * num_blocks;
    const int32_t* bi_row = block_idxs + static_cast<int64_t>(m) * num_blocks;

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = tid; i < num_blocks; i += 256) {
        argmax_update(best_v, best_i, bv_row[i], bi_row[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        argmax_update(best_v, best_i, ov, oi);
    }
    __shared__ float sw_v[8];
    __shared__ int32_t sw_i[8];
    if (lane == 0) {
        sw_v[warp] = best_v;
        sw_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? sw_v[lane] : -INFINITY;
        int32_t fi = (lane < 8) ? sw_i[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            argmax_update(fv, fi, ov, oi);
        }
        if (lane == 0) {
            out_ids[m] = static_cast<int64_t>(fi);
            out_vals[m] = fv;
        }
    }
    arbi_pdl_release();
}

}  // namespace arbi_kernels::nvfp4_dense
