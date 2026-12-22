// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Grammar-Masked Sparse LM-Head Projection Kernels (CUDAGraph-safe, zero host sync).
//
// When structured-output / tool-call decoding is active (xgrammar / llguidance),
// the grammar bitmask typically allows only K = 10..5,000 tokens out of a
// V = 248,320-row vocabulary (0.01%..2% of rows). Computing the full V-row
// lm_head only to overwrite 99% of logits with -inf wastes >90% of HBM bandwidth.
//
// This header provides three 100% CUDAGraph-safe, zero-host-sync primitives:
//   1. `bitmask_to_allowed_ids_kernel`: 1-CTA zero-atomic prefix-sum compaction
//      of the union of active grammar bitmask rows into `allowed_ids[max_allowed]`
//      + device scalar `num_allowed[1]` (with early abort if count > max_allowed,
//      and optional `active_flag[1]` device gate).
//   2. `fill_neg_inf_predicated_kernel`: vectorized 128-bit `-inf` fill of
//      `out[M, V]`, predicated on `0 <= num_allowed[0] <= max_allowed`.
//   3. `sparse_lmhead_bf16_kernel` and `sparse_lmhead_nvfp4_kernel`:
//      persistent warp-per-row sparse GEMV/GEMM for M = 1..16 that stages
//      `x[0..M-1, 0..K-1]` in SMEM once per active CTA, exits idle CTAs before
//      touching SMEM, reads each allowed weight row ONCE via coalesced 128-bit
//      L2::128B loads, and scatters exact FP32-accumulated logits into
//      `out[m, tok]`.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <type_traits>

#include "dense/nvfp4_w4a16_dense_decode.cuh"

namespace arbi_kernels::sparse_lmhead {

using nvfp4_dense::dense_bf16x2_to_f16x2;
using nvfp4_dense::dense_e2m1x2_f16x2;
using nvfp4_dense::dense_e4m3x2_f16x2;
using nvfp4_dense::dense_ldg_u4_l2_128b;
using nvfp4_dense::dot32_nvfp4_f16_regs;

// ---------------------------------------------------------------------------
// 1. 1-CTA Zero-Atomic Bitmask-to-Allowed-IDs Compaction
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1) void bitmask_to_allowed_ids_kernel(
    const int32_t* __restrict__ bitmask,
    int32_t* __restrict__ allowed_ids,
    int32_t* __restrict__ num_allowed,
    const int32_t* __restrict__ active_flag,
    int M,
    int vocab_size,
    int ld_words,
    int max_allowed)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (active_flag != nullptr && __ldg(active_flag) == 0) {
        if (tid == 0) {
            num_allowed[0] = -1;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_words = (vocab_size + 31) >> 5;
    const int rem_bits = vocab_size & 31;
    const uint32_t last_mask = (rem_bits == 0) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);

    __shared__ int s_warp_offsets[8];
    __shared__ int s_base_offset;
    __shared__ int s_next_base;
    __shared__ int s_overflow;

    if (tid == 0) {
        s_base_offset = 0;
        s_overflow = 0;
    }
    __syncthreads();

    for (int w_base = 0; w_base < num_words; w_base += 256) {
        const int w = w_base + tid;
        uint32_t mask = 0u;
        if (w < num_words) {
            for (int m = 0; m < M; ++m) {
                mask |= static_cast<uint32_t>(
                    __ldg(bitmask + static_cast<size_t>(m) * ld_words + w));
            }
            if (w == num_words - 1) {
                mask &= last_mask;
            }
        }

        const int cnt = __popc(mask);
        int scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) {
                scan += prev;
            }
        }
        if (lane == 31) {
            s_warp_offsets[warp] = scan;
        }
        __syncthreads();

        if (tid == 0) {
            int run = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = s_warp_offsets[i];
                s_warp_offsets[i] = run;
                run += t;
            }
            const int next_base = s_base_offset + run;
            if (next_base > max_allowed) {
                s_overflow = 1;
                num_allowed[0] = max_allowed + 1;
            }
            s_next_base = next_base;
        }
        __syncthreads();

        if (s_overflow) {
            return;
        }

        if (mask != 0u) {
            int pos = s_base_offset + s_warp_offsets[warp] + (scan - cnt);
            const int tok_base = w << 5;
            while (mask != 0u) {
                const int b = __ffs(mask) - 1;
                allowed_ids[pos++] = tok_base + b;
                mask &= (mask - 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_base_offset = s_next_base;
        }
        __syncthreads();
    }

    if (tid == 0) {
        num_allowed[0] = s_base_offset;
    }
}

// ---------------------------------------------------------------------------
// 2. Predicated Vectorized -inf Fill
// ---------------------------------------------------------------------------
template <typename OutT>
__device__ __forceinline__ uint4 neg_inf_u4()
{
    if constexpr (std::is_same_v<OutT, float>) {
        constexpr uint32_t kBits = 0xFF800000u;
        return make_uint4(kBits, kBits, kBits, kBits);
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        constexpr uint32_t kBits = 0xFF80FF80u;
        return make_uint4(kBits, kBits, kBits, kBits);
    } else {
        constexpr uint32_t kBits = 0xFC00FC00u;
        return make_uint4(kBits, kBits, kBits, kBits);
    }
}

template <typename OutT>
__device__ __forceinline__ OutT neg_inf_scalar()
{
    if constexpr (std::is_same_v<OutT, float>) {
        return -INFINITY;
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        const uint16_t bits = 0xFF80u;
        return *reinterpret_cast<const __nv_bfloat16*>(&bits);
    } else {
        const uint16_t bits = 0xFC00u;
        return *reinterpret_cast<const __half*>(&bits);
    }
}

template <typename OutT>
__global__ __launch_bounds__(256, 2) void fill_neg_inf_predicated_kernel(
    OutT* __restrict__ out,
    const int32_t* __restrict__ num_allowed,
    int64_t total_elems,
    int max_allowed)
{
    const int n_allowed = __ldg(num_allowed);
    if (n_allowed < 0 || n_allowed > max_allowed) {
        return;
    }

    constexpr int kElemsPerVec = static_cast<int>(sizeof(uint4) / sizeof(OutT));
    const int64_t vec_count = total_elems / kElemsPerVec;
    const uint4 fill_v = neg_inf_u4<OutT>();
    uint4* out_v = reinterpret_cast<uint4*>(out);

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < vec_count; i += stride) {
        out_v[i] = fill_v;
    }

    const int64_t tail_start = vec_count * kElemsPerVec;
    for (int64_t i = tail_start + tid; i < total_elems; i += stride) {
        out[i] = neg_inf_scalar<OutT>();
    }
}

// ---------------------------------------------------------------------------
// Helpers for BF16/FP16/FP32 Store
// ---------------------------------------------------------------------------
template <typename OutT>
__device__ __forceinline__ void store_logit(OutT* ptr, float val)
{
    if constexpr (std::is_same_v<OutT, float>) {
        *ptr = val;
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *ptr = __float2bfloat16_rn(val);
    } else {
        *ptr = __float2half_rn(val);
    }
}

template <typename ActT>
__device__ __forceinline__ float load_bias_f32(const ActT* bias, int tok)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __bfloat162float(__ldg(bias + tok));
    } else {
        return __half2float(__ldg(bias + tok));
    }
}

template <typename ActT>
__device__ __forceinline__ float dot8_act_u4(const uint4& wv, const uint4& xv)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(wb[j]);
            const float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        return acc;
    } else {
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(wh[j]);
            const float2 xf = __half22float2(xh[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        return acc;
    }
}

// ---------------------------------------------------------------------------
// 3. Sparse BF16 / FP16 LM-Head Kernel (M = 1..16, Persistent Warp-Per-Row)
// ---------------------------------------------------------------------------
template <typename ActT, typename OutT, int MaxM, int BlockThreads = 256>
__global__ __launch_bounds__(BlockThreads, 2) void sparse_lmhead_bf16_kernel(
    const ActT* __restrict__ x,
    const ActT* __restrict__ weight,
    const ActT* __restrict__ bias,
    const int32_t* __restrict__ allowed_ids,
    const int32_t* __restrict__ num_allowed,
    OutT* __restrict__ out,
    int M,
    int V,
    int K,
    int max_allowed)
{
    constexpr int kWarps = BlockThreads / 32;
    const int n_allowed = __ldg(num_allowed);
    if (n_allowed <= 0 || n_allowed > max_allowed) {
        return;
    }
    const int cta_warp_base = static_cast<int>(blockIdx.x) * kWarps;
    if (cta_warp_base >= n_allowed) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint4* s_x_u4 = reinterpret_cast<uint4*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8 = K >> 3;  // 8 BF16/FP16 elements per uint4

    // Stage x [M, K] into SMEM once per active CTA.
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int total_x_u4 = M * k8;
    for (int i = tid; i < total_x_u4; i += BlockThreads) {
        s_x_u4[i] = x_u4[i];
    }
    __syncthreads();

    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int g_warp = cta_warp_base + warp;

    for (int idx = g_warp; idx < n_allowed; idx += total_warps) {
        const int tok = __ldg(allowed_ids + idx);
        const uint4* w_row = w_u4 + static_cast<size_t>(tok) * k8;

        float acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            acc[m] = 0.0f;
        }

        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = dense_ldg_u4_l2_128b(w_row + i);
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const uint4 xv = s_x_u4[m * k8 + i];
                    acc[m] += dot8_act_u4<ActT>(wv, xv);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
                }
            }
        }

        if (lane == 0) {
            const float b_val = (bias != nullptr) ? load_bias_f32(bias, tok) : 0.0f;
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    store_logit(out + static_cast<size_t>(m) * V + tok, acc[m] + b_val);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Sparse NVFP4 W4A16 LM-Head Kernel (M = 1..16, Persistent Warp-Per-Row)
// ---------------------------------------------------------------------------
template <typename ActT, typename OutT, int MaxM, int BlockThreads = 256>
__global__ __launch_bounds__(BlockThreads, 2) void sparse_lmhead_nvfp4_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    const int32_t* __restrict__ allowed_ids,
    const int32_t* __restrict__ num_allowed,
    OutT* __restrict__ out,
    int M,
    int V,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    int max_allowed)
{
    constexpr int kWarps = BlockThreads / 32;
    const int n_allowed = __ldg(num_allowed);
    if (n_allowed <= 0 || n_allowed > max_allowed) {
        return;
    }
    const int cta_warp_base = static_cast<int>(blockIdx.x) * kWarps;
    if (cta_warp_base >= n_allowed) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint4* s_x_u4 = reinterpret_cast<uint4*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8 = K >> 3;       // 8 half elements per uint4
    const int n_blk32 = K >> 5;  // K / 32 blocks of 32 FP4 weights

    // Stage x [M, K] into SMEM as FP16 once per active CTA.
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int total_x_u4 = M * k8;
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        for (int i = tid; i < total_x_u4; i += BlockThreads) {
            const uint4 xv = x_u4[i];
            uint4 sv;
            sv.x = dense_bf16x2_to_f16x2(xv.x);
            sv.y = dense_bf16x2_to_f16x2(xv.y);
            sv.z = dense_bf16x2_to_f16x2(xv.z);
            sv.w = dense_bf16x2_to_f16x2(xv.w);
            s_x_u4[i] = sv;
        }
    } else {
        for (int i = tid; i < total_x_u4; i += BlockThreads) {
            s_x_u4[i] = x_u4[i];
        }
    }
    __syncthreads();

    const size_t ld_code_u4 = static_cast<size_t>(K >> 5);
    const size_t ld_scale_u16 = static_cast<size_t>(ld_scale >> 1);
    const uint4* wc_u4 = reinterpret_cast<const uint4*>(w_code);
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(w_scale);

    const int per_group = (w_groups > 1) ? (V / w_groups) : V;
    const float wg_single = (w_gs != nullptr && w_groups <= 1) ? __ldg(w_gs) : 1.0f;

    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int g_warp = cta_warp_base + warp;

    for (int idx = g_warp; idx < n_allowed; idx += total_warps) {
        const int tok = __ldg(allowed_ids + idx);
        const uint4* wc_row = wc_u4 + static_cast<size_t>(tok) * ld_code_u4;
        const uint16_t* ws_row = ws_u16 + static_cast<size_t>(tok) * ld_scale_u16;

        float acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            acc[m] = 0.0f;
        }

        if constexpr (MaxM == 1) {
            for (int kb = lane; kb < n_blk32; kb += 32) {
                const uint4 w16 = dense_ldg_u4_l2_128b(wc_row + kb);
                const uint16_t sc2 = __ldg(ws_row + kb);
                const uint4* xp = s_x_u4 + kb * 4;
                acc[0] += dot32_nvfp4_f16_regs(w16, sc2, xp[0], xp[1], xp[2], xp[3]);
            }
        } else {
            // Unpack each 32-element NVFP4 weight chunk ONCE, reuse across all M rows in SMEM.
            for (int kb = lane; kb < n_blk32; kb += 32) {
                const uint4 w16 = dense_ldg_u4_l2_128b(wc_row + kb);
                const uint16_t sc2 = __ldg(ws_row + kb);
                const uint32_t sc_h2_u = dense_e4m3x2_f16x2(sc2);
                const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2_u));

                const uint32_t d0 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x));
                const uint32_t d1 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 8));
                const uint32_t d2 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 16));
                const uint32_t d3 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.x >> 24));
                const uint32_t d4 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y));
                const uint32_t d5 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 8));
                const uint32_t d6 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 16));
                const uint32_t d7 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.y >> 24));

                const uint32_t e0 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z));
                const uint32_t e1 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 8));
                const uint32_t e2 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 16));
                const uint32_t e3 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.z >> 24));
                const uint32_t e4 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w));
                const uint32_t e5 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 8));
                const uint32_t e6 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 16));
                const uint32_t e7 = dense_e2m1x2_f16x2(static_cast<uint8_t>(w16.w >> 24));

                #pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < M) {
                        const uint4* xp = s_x_u4 + m * k8 + kb * 4;
                        const uint4 x0 = xp[0];
                        const uint4 x1 = xp[1];
                        const uint4 x2 = xp[2];
                        const uint4 x3 = xp[3];

                        const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
                        const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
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
                        __half2 b0 = __hmul2(*reinterpret_cast<const __half2*>(&e0), hx2[0]);
                        __half2 b1 = __hmul2(*reinterpret_cast<const __half2*>(&e1), hx2[1]);
                        b0 = __hfma2(*reinterpret_cast<const __half2*>(&e2), hx2[2], b0);
                        b1 = __hfma2(*reinterpret_cast<const __half2*>(&e3), hx2[3], b1);
                        b0 = __hfma2(*reinterpret_cast<const __half2*>(&e4), hx3[0], b0);
                        b1 = __hfma2(*reinterpret_cast<const __half2*>(&e5), hx3[1], b1);
                        b0 = __hfma2(*reinterpret_cast<const __half2*>(&e6), hx3[2], b0);
                        b1 = __hfma2(*reinterpret_cast<const __half2*>(&e7), hx3[3], b1);
                        const float2 f1 = __half22float2(__hadd2(b0, b1));

                        acc[m] += fmaf(f0.x + f0.y, sf.x, (f1.x + f1.y) * sf.y);
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
                }
            }
        }

        if (lane == 0) {
            const float scale = (w_gs != nullptr && w_groups > 1)
                ? (alpha * __ldg(w_gs + tok / per_group))
                : (alpha * wg_single);
            const float b_val = (bias != nullptr) ? load_bias_f32(bias, tok) : 0.0f;
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    store_logit(out + static_cast<size_t>(m) * V + tok,
                                fmaf(acc[m], scale, b_val));
                }
            }
        }
    }
}

}  // namespace arbi_kernels::sparse_lmhead
