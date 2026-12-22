// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Blackwell (sm_120a) + Ada (sm_89) + Ampere/Hopper (sm_80..sm_90)
// High-Throughput FP8 E4M3FN W8A16 Dense Decode Kernels (M = 1..16, BF16/FP16).
//
// Two specialized CUDAGraph-safe paths:
//
// 1. M == 1 (`fp8_w8a16_dense_m1_kernel`):
//    - Zero-sync, zero-atomic, zero-workspace persistent warp-local 2-row GEMV.
//    - Stages x [1, K] (converted to FP16 once per CTA if BF16) in SMEM once,
//      then each warp walks its contiguous row slice 2 rows at a time with
//      double-buffered 16B coalesced L2::128B weight loads (`uint4`), hardware
//      `cvt.rn.f16x2.e4m3x2` (sm_89+/sm_120a) or exact software E4M3FN unpack
//      (sm_80..sm_86), dual-accumulator `__hfma2` dot16 contraction, warp-shuffle
//      reduction, and direct epilogue store.
//
// 2. M = 2..16 (`fp8_w8a16_dense_tc_kernel`, also M == 1 fallback for tiny N / huge K):
//    - 1-Wave Stream-K Transposed Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//      decode ring with 2 KiB (TileM=8, M=2..8) or 4 KiB (TileM=16, M=9..16) SMEM,
//      zero K-loop `__syncthreads()`, double-buffered L2::128B `uint4` weight loads,
//      pre-PDL-wait cold-start weight prefetch, and hardware `cvt.rn.f16x2.e4m3x2`.
//    - Deterministic arrival-ordered fan-in-8 reduction into a preallocated
//      self-resetting StreamkWorkspace (zero memset, zero spin-wait).
//
// Scale modes (`ScaleMode`):
//   - 0: Per-tensor scalar FP32 `w_scale[0]` (applied once in epilogue -> 0 K-loop scale ops).
//   - 1: Per-channel FP32 `w_scale[N]` (applied once in epilogue -> 0 K-loop scale ops).
//   - 2: Block-wise FP32 `w_scale[ceil(N/block_n), ceil(K/block_k)]` (`block_k % 128 == 0`,
//        applied in FP32 once per TileK=128 step -> exact FP32 block scaling).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"
#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi_kernels::fp8_dense {

using arbi::streamk::DenseUnit;
using arbi::streamk::StreamkWorkspace;
using arbi::streamk::cta_start;
using arbi::streamk::kDefaultFanIn;
using arbi::streamk::streamk_dense_drive;

__device__ __forceinline__ uint4 fp8_ldg_u4_l2_128b(const uint4* ptr)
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

__device__ __forceinline__ uint32_t fp8_e4m3x2_f16x2(uint16_t packed_u16)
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

__device__ __forceinline__ uint32_t fp8_bf16x2_to_f16x2(uint32_t bf2_bits)
{
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
    const float2 f2 = __bfloat1622float2(b2);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void fp8_mma_m16n8k16_f16(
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
__device__ __forceinline__ float dot16_fp8_f16_regs(
    const uint4& w16, const uint4& x0, const uint4& x1)
{
    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);

    const uint32_t d0 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.x));
    const uint32_t d1 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.x >> 16));
    const uint32_t d2 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.y));
    const uint32_t d3 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.y >> 16));
    const uint32_t d4 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.z));
    const uint32_t d5 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.z >> 16));
    const uint32_t d6 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.w));
    const uint32_t d7 = fp8_e4m3x2_f16x2(static_cast<uint16_t>(w16.w >> 16));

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

template <typename ActT, int ScaleMode>
__device__ __forceinline__ void fp8_store_epilogue_row(
    ActT* __restrict__ out,
    const float* __restrict__ w_scale,
    const ActT* __restrict__ bias,
    int row,
    float sc_scalar,
    float alpha,
    float acc)
{
    float v = acc * alpha;
    if constexpr (ScaleMode == 0) {
        v *= sc_scalar;
    } else if constexpr (ScaleMode == 1) {
        v *= __ldg(w_scale + row);
    }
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

template <typename ActT, int ScaleMode, int BlockThreads = 256>
__global__ __launch_bounds__(BlockThreads, 2) void fp8_w8a16_dense_m1_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int N,
    int K,
    int block_n,
    int block_k,
    int ld_scale,
    float alpha)
{
    constexpr int kWarps = BlockThreads / 32;
    extern __shared__ __align__(16) uint8_t smem[];
    __half2* s_xh2 = reinterpret_cast<__half2*>(smem);
    const uint4* s_xu4 = reinterpret_cast<const uint4*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int cta = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    const int r_start = static_cast<int>((static_cast<int64_t>(cta) * N) / grid);
    const int r_end = static_cast<int>((static_cast<int64_t>(cta + 1) * N) / grid);
    if (r_start >= r_end) return;

    const int n_blk16 = K >> 4;
    const size_t ld_u4 = static_cast<size_t>(n_blk16);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8);

    // Pre-PDL-wait cold-start prefetch of the first 2 rows' first uint4 chunk.
    const int first_r0 = r_start + warp;
    const int first_r1 = first_r0 + kWarps;
    uint4 w0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_pre = make_uint4(0u, 0u, 0u, 0u);
    bool has_pre = false;
    if (first_r0 < r_end && lane < n_blk16) {
        w0_pre = fp8_ldg_u4_l2_128b(w_u4 + static_cast<size_t>(first_r0) * ld_u4 + lane);
        if (first_r1 < r_end) {
            w1_pre = fp8_ldg_u4_l2_128b(w_u4 + static_cast<size_t>(first_r1) * ld_u4 + lane);
        }
        has_pre = true;
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    // Stage x [1, K] into SMEM as FP16 once per CTA.
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x);
        const int k2 = K >> 1;
        for (int i = tid; i < k2; i += BlockThreads) {
            const float2 f = __bfloat1622float2(x_bf2[i]);
            s_xh2[i] = __floats2half2_rn(f.x, f.y);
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

    const float sc_scalar = (ScaleMode == 0) ? w_scale[0] : 1.0f;
    const int blk_k_div16 = (ScaleMode == 2) ? (block_k >> 4) : 1;

    int r = first_r0;
    for (; r + kWarps < r_end; r += 2 * kWarps) {
        const int r0 = r;
        const int r1 = r + kWarps;
        const uint4* wc0 = w_u4 + static_cast<size_t>(r0) * ld_u4;
        const uint4* wc1 = w_u4 + static_cast<size_t>(r1) * ld_u4;
        const float* sc_row0 =
            (ScaleMode == 2) ? (w_scale + static_cast<int64_t>(r0 / block_n) * ld_scale) : nullptr;
        const float* sc_row1 =
            (ScaleMode == 2) ? (w_scale + static_cast<int64_t>(r1 / block_n) * ld_scale) : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (lane < n_blk16) {
            uint4 w0_cur, w1_cur;
            if (has_pre) {
                w0_cur = w0_pre;
                w1_cur = w1_pre;
                has_pre = false;
            } else {
                w0_cur = fp8_ldg_u4_l2_128b(wc0 + lane);
                w1_cur = fp8_ldg_u4_l2_128b(wc1 + lane);
            }

            #pragma unroll 1
            for (int kb = lane; kb < n_blk16; kb += 32) {
                uint4 w0_nxt, w1_nxt;
                const int kb_nxt = kb + 32;
                if (kb_nxt < n_blk16) {
                    w0_nxt = fp8_ldg_u4_l2_128b(wc0 + kb_nxt);
                    w1_nxt = fp8_ldg_u4_l2_128b(wc1 + kb_nxt);
                }

                const uint4* xp = s_xu4 + kb * 2;
                const uint4 x0 = xp[0];
                const uint4 x1 = xp[1];

                const float d0 = dot16_fp8_f16_regs(w0_cur, x0, x1);
                const float d1 = dot16_fp8_f16_regs(w1_cur, x0, x1);
                if constexpr (ScaleMode == 2) {
                    const int gk = kb / blk_k_div16;
                    acc0 = fmaf(d0, __ldg(sc_row0 + gk), acc0);
                    acc1 = fmaf(d1, __ldg(sc_row1 + gk), acc1);
                } else {
                    acc0 += d0;
                    acc1 += d1;
                }

                if (kb_nxt < n_blk16) {
                    w0_cur = w0_nxt;
                    w1_cur = w1_nxt;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            fp8_store_epilogue_row<ActT, ScaleMode>(out, w_scale, bias, r0, sc_scalar, alpha, acc0);
            fp8_store_epilogue_row<ActT, ScaleMode>(out, w_scale, bias, r1, sc_scalar, alpha, acc1);
        }
    }

    if (r < r_end) {
        const uint4* wc0 = w_u4 + static_cast<size_t>(r) * ld_u4;
        const float* sc_row0 =
            (ScaleMode == 2) ? (w_scale + static_cast<int64_t>(r / block_n) * ld_scale) : nullptr;
        float acc0 = 0.0f;

        if (lane < n_blk16) {
            uint4 w0_cur;
            if (has_pre) {
                w0_cur = w0_pre;
                has_pre = false;
            } else {
                w0_cur = fp8_ldg_u4_l2_128b(wc0 + lane);
            }

            #pragma unroll 1
            for (int kb = lane; kb < n_blk16; kb += 32) {
                uint4 w0_nxt;
                const int kb_nxt = kb + 32;
                if (kb_nxt < n_blk16) {
                    w0_nxt = fp8_ldg_u4_l2_128b(wc0 + kb_nxt);
                }
                const uint4* xp = s_xu4 + kb * 2;
                const float d0 = dot16_fp8_f16_regs(w0_cur, xp[0], xp[1]);
                if constexpr (ScaleMode == 2) {
                    const int gk = kb / blk_k_div16;
                    acc0 = fmaf(d0, __ldg(sc_row0 + gk), acc0);
                } else {
                    acc0 += d0;
                }
                if (kb_nxt < n_blk16) {
                    w0_cur = w0_nxt;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        }
        if (lane == 0) {
            fp8_store_epilogue_row<ActT, ScaleMode>(out, w_scale, bias, r, sc_scalar, alpha, acc0);
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: M = 2..16 (and M == 1 fallback) 1-Wave Stream-K Transposed FP16 MMA
// ---------------------------------------------------------------------------
template <typename ActT, int ScaleMode, int TileM, int TileN>
struct DenseFp8StoreEpilogue {
    ActT* out = nullptr;
    const float* w_scale = nullptr;
    const ActT* bias = nullptr;
    int N = 0;
    float alpha = 1.0f;

    __device__ __forceinline__ void operator()(
        const DenseUnit& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int num_threads = static_cast<int>(blockDim.x);
        const int m_valid = unit.m_end - unit.m_start;
        const int n_valid = unit.n_end - unit.n_start;
        if (m_valid <= 0 || n_valid <= 0) return;

        const float sc_scalar = (ScaleMode == 0) ? w_scale[0] : 1.0f;
        const int total = m_valid * n_valid;
        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const int col = unit.n_start + c;
            float v = acc_smem[r * TileN + c] * alpha;
            if constexpr (ScaleMode == 0) {
                v *= sc_scalar;
            } else if constexpr (ScaleMode == 1) {
                v *= __ldg(w_scale + col);
            }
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
struct alignas(16) DenseFp8Shared {
    alignas(16) float acc_smem[TileM * 64];  // 2 KiB (TileM=8) or 4 KiB (TileM=16)
};

__device__ __forceinline__ void fp8_load_k128(
    const uint8_t* __restrict__ w_r0,
    const uint8_t* __restrict__ w_r1,
    bool r0_ok,
    bool r1_ok,
    int ks,
    int K,
    int t4,
    uint4& r0_a,
    uint4& r0_b,
    uint4& r1_a,
    uint4& r1_b)
{
    const int off_a = ks * 128 + t4 * 16;
    const int off_b = off_a + 64;
    const bool ok_a = off_a < K;
    const bool ok_b = off_b < K;
    r0_a = (r0_ok && ok_a) ? fp8_ldg_u4_l2_128b(reinterpret_cast<const uint4*>(w_r0 + off_a))
                           : make_uint4(0u, 0u, 0u, 0u);
    r0_b = (r0_ok && ok_b) ? fp8_ldg_u4_l2_128b(reinterpret_cast<const uint4*>(w_r0 + off_b))
                           : make_uint4(0u, 0u, 0u, 0u);
    r1_a = (r1_ok && ok_a) ? fp8_ldg_u4_l2_128b(reinterpret_cast<const uint4*>(w_r1 + off_a))
                           : make_uint4(0u, 0u, 0u, 0u);
    r1_b = (r1_ok && ok_b) ? fp8_ldg_u4_l2_128b(reinterpret_cast<const uint4*>(w_r1 + off_b))
                           : make_uint4(0u, 0u, 0u, 0u);
}

template <typename ActT, int kNT>
__device__ __forceinline__ void fp8_mma_k64_half(
    float (&c)[kNT][4],
    const uint4& r0,
    const uint4& r1,
    const ActT* const (&xg)[kNT],
    const bool (&g_ok)[kNT],
    int k_base,
    int K,
    int g,
    int t4)
{
    const int sh = (t4 & 1) * 16;
    const bool hi_w = (t4 & 2) != 0;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src_lane = (g << 2) | s;
        const uint32_t w0_x = __shfl_sync(0xFFFFFFFFu, r0.x, src_lane);
        const uint32_t w0_y = __shfl_sync(0xFFFFFFFFu, r0.y, src_lane);
        const uint32_t w0_z = __shfl_sync(0xFFFFFFFFu, r0.z, src_lane);
        const uint32_t w0_w = __shfl_sync(0xFFFFFFFFu, r0.w, src_lane);
        const uint32_t w1_x = __shfl_sync(0xFFFFFFFFu, r1.x, src_lane);
        const uint32_t w1_y = __shfl_sync(0xFFFFFFFFu, r1.y, src_lane);
        const uint32_t w1_z = __shfl_sync(0xFFFFFFFFu, r1.z, src_lane);
        const uint32_t w1_w = __shfl_sync(0xFFFFFFFFu, r1.w, src_lane);

        uint32_t a_frag[4];
        a_frag[0] = fp8_e4m3x2_f16x2(static_cast<uint16_t>((hi_w ? w0_y : w0_x) >> sh));
        a_frag[1] = fp8_e4m3x2_f16x2(static_cast<uint16_t>((hi_w ? w1_y : w1_x) >> sh));
        a_frag[2] = fp8_e4m3x2_f16x2(static_cast<uint16_t>((hi_w ? w0_w : w0_z) >> sh));
        a_frag[3] = fp8_e4m3x2_f16x2(static_cast<uint16_t>((hi_w ? w1_w : w1_z) >> sh));

        const int x_col = k_base + s * 16 + 2 * t4;
        const bool k_ok = (x_col < K);
        #pragma unroll
        for (int t = 0; t < kNT; ++t) {
            const bool x_ok = g_ok[t] && k_ok;
            uint32_t b0 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg[t] + x_col)) : 0u;
            uint32_t b1 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg[t] + x_col + 8)) : 0u;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                if (x_ok) {
                    b0 = fp8_bf16x2_to_f16x2(b0);
                    b1 = fp8_bf16x2_to_f16x2(b1);
                }
            }
            fp8_mma_m16n8k16_f16(c[t], a_frag, b0, b1);
        }
    }
}

template <typename ActT, int ScaleMode, int TileM>
__global__ __launch_bounds__(256, 2) void fp8_w8a16_dense_tc_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int M,
    int N,
    int K,
    int block_n,
    int block_k,
    int ld_scale,
    float alpha,
    StreamkWorkspace ws)
{
    static_assert(TileM == 8 || TileM == 16);
    constexpr int kTileN = 64;
    constexpr int kTileK = 128;
    constexpr int kNT = TileM / 8;

    extern __shared__ __align__(16) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<DenseFp8Shared<TileM>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_warp = warp & 3;   // 0..3: 16 N-rows each (4 x 16 = 64)
    const int k_warp = warp >> 2;  // 0..1: 2-way in-CTA K-parallelism
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int t4 = lane & 3;       // 0..3
    const int row0_local = n_warp * 16 + g;
    const int row1_local = row0_local + 8;

    bool g_ok[kNT];
    const ActT* xg[kNT];
    #pragma unroll
    for (int t = 0; t < kNT; ++t) {
        const int r = t * 8 + g;
        g_ok[t] = (r < M);
        xg[t] = g_ok[t] ? (x + static_cast<int64_t>(r) * K) : nullptr;
    }

    // Pre-PDL-wait cold-start weight prefetch for this CTA's first Stream-K unit.
    uint4 r0a_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r0b_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1a_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1b_pre = make_uint4(0u, 0u, 0u, 0u);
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
                    const uint8_t* w_r0 = r0_ok ? (w_fp8 + static_cast<int64_t>(gn0) * K) : nullptr;
                    const uint8_t* w_r1 = r1_ok ? (w_fp8 + static_cast<int64_t>(gn1) * K) : nullptr;
                    fp8_load_k128(
                        w_r0, w_r1, r0_ok, r1_ok, first_ks, K, t4,
                        r0a_pre, r0b_pre, r1a_pre, r1b_pre);
                    has_prefetch = true;
                }
            }
        }
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    DenseFp8StoreEpilogue<ActT, ScaleMode, TileM, kTileN> epilogue{out, w_scale, bias, N, alpha};
    const int blk_k_div128 = (ScaleMode == 2) ? (block_k >> 7) : 1;

    streamk_dense_drive<TileM, kTileN, kTileK, kDefaultFanIn>(
        M, N, K, ws, sh.acc_smem,
        [&](const DenseUnit& unit, int k0, int k1, float* acc_smem) {
            float c[kNT][4];
            #pragma unroll
            for (int t = 0; t < kNT; ++t) {
                c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
            }

            const int gn0 = unit.n_start + row0_local;
            const int gn1 = unit.n_start + row1_local;
            const bool r0_ok = (gn0 < N);
            const bool r1_ok = (gn1 < N);
            const uint8_t* w_r0 = r0_ok ? (w_fp8 + static_cast<int64_t>(gn0) * K) : nullptr;
            const uint8_t* w_r1 = r1_ok ? (w_fp8 + static_cast<int64_t>(gn1) * K) : nullptr;
            const float* sc_r0 = (ScaleMode == 2 && r0_ok)
                                     ? (w_scale + static_cast<int64_t>(gn0 / block_n) * ld_scale)
                                     : nullptr;
            const float* sc_r1 = (ScaleMode == 2 && r1_ok)
                                     ? (w_scale + static_cast<int64_t>(gn1 / block_n) * ld_scale)
                                     : nullptr;

            const int ks_start = k0 + k_warp;
            if (ks_start < k1) {
                uint4 r0a_cur, r0b_cur, r1a_cur, r1b_cur;
                if (has_prefetch) {
                    r0a_cur = r0a_pre;
                    r0b_cur = r0b_pre;
                    r1a_cur = r1a_pre;
                    r1b_cur = r1b_pre;
                    has_prefetch = false;
                } else {
                    fp8_load_k128(
                        w_r0, w_r1, r0_ok, r1_ok, ks_start, K, t4,
                        r0a_cur, r0b_cur, r1a_cur, r1b_cur);
                }

                #pragma unroll 1
                for (int ks = ks_start; ks < k1; ks += 2) {
                    uint4 r0a_nxt, r0b_nxt, r1a_nxt, r1b_nxt;
                    if (ks + 2 < k1) {
                        fp8_load_k128(
                            w_r0, w_r1, r0_ok, r1_ok, ks + 2, K, t4,
                            r0a_nxt, r0b_nxt, r1a_nxt, r1b_nxt);
                    }

                    const int k_base = ks * kTileK;
                    if constexpr (ScaleMode == 2) {
                        float step_c[kNT][4];
                        #pragma unroll
                        for (int t = 0; t < kNT; ++t) {
                            step_c[t][0] = step_c[t][1] = step_c[t][2] = step_c[t][3] = 0.0f;
                        }
                        fp8_mma_k64_half<ActT, kNT>(
                            step_c, r0a_cur, r1a_cur, xg, g_ok, k_base, K, g, t4);
                        fp8_mma_k64_half<ActT, kNT>(
                            step_c, r0b_cur, r1b_cur, xg, g_ok, k_base + 64, K, g, t4);
                        const int gk = ks / blk_k_div128;
                        const float s0 = r0_ok ? __ldg(sc_r0 + gk) : 0.0f;
                        const float s1 = r1_ok ? __ldg(sc_r1 + gk) : 0.0f;
                        #pragma unroll
                        for (int t = 0; t < kNT; ++t) {
                            c[t][0] = fmaf(step_c[t][0], s0, c[t][0]);
                            c[t][1] = fmaf(step_c[t][1], s0, c[t][1]);
                            c[t][2] = fmaf(step_c[t][2], s1, c[t][2]);
                            c[t][3] = fmaf(step_c[t][3], s1, c[t][3]);
                        }
                    } else {
                        fp8_mma_k64_half<ActT, kNT>(
                            c, r0a_cur, r1a_cur, xg, g_ok, k_base, K, g, t4);
                        fp8_mma_k64_half<ActT, kNT>(
                            c, r0b_cur, r1b_cur, xg, g_ok, k_base + 64, K, g, t4);
                    }

                    if (ks + 2 < k1) {
                        r0a_cur = r0a_nxt;
                        r0b_cur = r0b_nxt;
                        r1a_cur = r1a_nxt;
                        r1b_cur = r1b_nxt;
                    }
                }
            }

            if (k_warp == 0) {
                #pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int m0 = t * 8 + 2 * t4;
                    const int m1 = m0 + 1;
                    acc_smem[m0 * kTileN + row0_local] = c[t][0];
                    acc_smem[m1 * kTileN + row0_local] = c[t][1];
                    acc_smem[m0 * kTileN + row1_local] = c[t][2];
                    acc_smem[m1 * kTileN + row1_local] = c[t][3];
                }
            }
            __syncthreads();
            if (k_warp == 1) {
                #pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int m0 = t * 8 + 2 * t4;
                    const int m1 = m0 + 1;
                    acc_smem[m0 * kTileN + row0_local] += c[t][0];
                    acc_smem[m1 * kTileN + row0_local] += c[t][1];
                    acc_smem[m0 * kTileN + row1_local] += c[t][2];
                    acc_smem[m1 * kTileN + row1_local] += c[t][3];
                }
            }
        },
        epilogue);
}

}  // namespace arbi_kernels::fp8_dense
