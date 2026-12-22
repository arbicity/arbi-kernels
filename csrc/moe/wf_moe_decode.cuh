// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Unified `arbi::wf::WeightFormat`-Parameterized Fused MoE Decode & Prefill Kernels
// (sm_80 .. sm_89 Ada RTX 4090 .. sm_120a Blackwell; BF16 / FP16 / FP8 E4M3FN).
//
// Parameterized directly on `arbi::wf::Bf16Policy`, `arbi::wf::Fp16Policy`, and
// `arbi::wf::Fp8Policy<ScaleMode>` (Mode 0 = per-tensor, 1 = per-channel, 2 = block-128x128).
//
// Consumes standard row-major `[E, 2*I, H]` and `[E, H, I]` expert stacks directly
// (zero weight repacking), supports optional `w13_bias`, `w2_bias`, and fused `shared`
// residual addition, and is 100% CUDAGraph-safe and bit-exact deterministic.
//
// Path A (T == 1, 2 launches, zero plan, zero slot_out):
//   1. wf_moe_t1_gate_up_kernel:   SMEM-cached x + double-buffered 16B coalesced W loads
//   2. wf_moe_t1_down_combine_kernel: double-buffered 16B W2 + deterministic FP32 combine
//
// Path B (T >= 2, 4 launches, templated tile size TT in {8, 16, 32}):
//   1. wf_moe_plan_kernel<TT>:     single-CTA routing histogram + TT-token tile plan
//   2. wf_moe_gate_up_kernel:      XOR-swizzled 128B cp.async + m16n8k16 TC MMA + act
//   3. wf_moe_down_kernel:         XOR-swizzled 128B cp.async + m16n8k16 TC MMA + bias
//   4. wf_moe_vec_combine_kernel:  multi-CTA 1-warp zero-SMEM vectorized FP32 combine
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"
#include "format/bf16_fp8_policy.cuh"
#include "moe/nvfp4/_streamk_nvfp4_w4a16_moe_decode.cuh"

namespace arbi_kernels::wf_moe {

using arbi_streamk_nvfp4::kActClamped;
using arbi_streamk_nvfp4::kActClampedRelu2;
using arbi_streamk_nvfp4::kActClampedShifted;
using arbi_streamk_nvfp4::kActSilu;
using arbi_streamk_nvfp4::kActSoftcap;
using arbi_streamk_nvfp4::w4a16_activation;
using arbi_streamk_nvfp4::w4a16_cp_async16;
using arbi_streamk_nvfp4::w4a16_cp_async16_w;
using arbi_streamk_nvfp4::w4a16_cp_commit;
using arbi_streamk_nvfp4::w4a16_cp_wait;
using arbi_streamk_nvfp4::w4a16_ldg_u4_l2_128b;
using arbi_streamk_nvfp4::w4a16_load_scalar_f32;
using arbi_streamk_nvfp4::w4a16_store_scalar_f32;

constexpr int kWfMoeRows = 64;
constexpr int kWfMoeThreads = 128;
constexpr int kWfMoeMaxExperts = 512;

// ---------------------------------------------------------------------------
// Policy traits bridging `arbi::wf::WeightFormat` policies to MoE mainloops
// ---------------------------------------------------------------------------
template <class P>
struct WfMoeTraits;

template <>
struct WfMoeTraits<arbi::wf::Bf16Policy> {
    using Policy = arbi::wf::Bf16Policy;
    using WeightT = uint16_t;
    using ActT = __nv_bfloat16;
    static constexpr bool kIsFp8 = false;
    static constexpr bool kIsBf16 = true;
    static constexpr int kScaleMode = -1;
    static constexpr int kElemBytes = 2;
    static constexpr int kKChunk = 64;  // 64 * 2B = 128B/row = 1 full L2 cache line
};

template <>
struct WfMoeTraits<arbi::wf::Fp16Policy> {
    using Policy = arbi::wf::Fp16Policy;
    using WeightT = uint16_t;
    using ActT = __half;
    static constexpr bool kIsFp8 = false;
    static constexpr bool kIsBf16 = false;
    static constexpr int kScaleMode = -1;
    static constexpr int kElemBytes = 2;
    static constexpr int kKChunk = 64;
};

template <int ScaleMode>
struct WfMoeTraits<arbi::wf::Fp8Policy<ScaleMode>> {
    using Policy = arbi::wf::Fp8Policy<ScaleMode>;
    using WeightT = uint8_t;
    using ActT = __half;
    static constexpr bool kIsFp8 = true;
    static constexpr bool kIsBf16 = false;
    static constexpr int kScaleMode = ScaleMode;
    static constexpr int kElemBytes = 1;
    static constexpr int kKChunk = 128;  // 128 * 1B = 128B/row = 1 full L2 cache line
};

struct WfScaleArgs {
    const float* ptr;     // [E] / [E, N] / [E, ceil(N/bn), ceil(K/bk)] or nullptr
    size_t exp_stride;    // elements per expert in scale tensor
    int block_n;          // block_n for ScaleMode == 2 (e.g. 128)
    int block_k;          // block_k for ScaleMode == 2 (e.g. 128)
    int ld_scale;         // ceil(K / block_k) for ScaleMode == 2
};

template <int TT, int KChunk, int NS>
struct WfStageCfg {
    static constexpr int tt = TT;
    static constexpr int nt = TT / 8;
    static constexpr int k_chunk = KChunk;
    static constexpr int ns = NS;
    static constexpr int code_b = 128;                          // always 128 B/row!
    static constexpr int w_slot = kWfMoeRows * code_b;          // 8192 B
    static constexpr int ast = KChunk * 2 + 16;                 // 144 B (K64) or 272 B (K128)
    static constexpr int a_slot = TT * ast;
    static constexpr int slot = w_slot + a_slot;
    static constexpr int smem_bytes = NS * slot;
    static_assert(w_slot % 16 == 0 && slot % 16 == 0, "WfStageCfg alignment");
};

// ---------------------------------------------------------------------------
// Low-level MMA and conversion helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void wf_mma_m16n8k16_bf16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

__device__ __forceinline__ void wf_mma_m16n8k16_f16(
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

template <class P>
__device__ __forceinline__ void wf_mma_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    if constexpr (WfMoeTraits<P>::kIsBf16) {
        wf_mma_m16n8k16_bf16(c, a, b0, b1);
    } else {
        wf_mma_m16n8k16_f16(c, a, b0, b1);
    }
}

__device__ __forceinline__ float wf_load_bias_f32(
    const void* bias, size_t idx, int bias_dtype)
{
    if (bias == nullptr) {
        return 0.0f;
    }
    if (bias_dtype == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(bias)[idx]);
    }
    if (bias_dtype == 2) {
        return reinterpret_cast<const float*>(bias)[idx];
    }
    return __half2float(reinterpret_cast<const __half*>(bias)[idx]);
}

template <typename ActT>
__device__ __forceinline__ ActT wf_f32_to_act(float v)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __float2bfloat16_rn(v);
    } else {
        return __float2half_rn(v);
    }
}

// ---------------------------------------------------------------------------
// Path A dot-product primitives (T == 1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wf_dot8_bf16_f32(const uint4& w, const uint4& x)
{
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&w);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&x);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fw = __bfloat1622float2(bw[i]);
        const float2 fx = __bfloat1622float2(bx[i]);
        acc = fmaf(fw.x, fx.x, acc);
        acc = fmaf(fw.y, fx.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float wf_dot8_fp16_f32(const uint4& w, const uint4& x)
{
    const __half2* hw = reinterpret_cast<const __half2*>(&w);
    const __half2* hx = reinterpret_cast<const __half2*>(&x);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fw = __half22float2(hw[i]);
        const float2 fx = __half22float2(hx[i]);
        acc = fmaf(fw.x, fx.x, acc);
        acc = fmaf(fw.y, fx.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float wf_dot16_fp8_f16(
    const uint4& w16, const uint4& x0, const uint4& x1)
{
    using arbi::wf::bf16_fp8_detail::e4m3x2_to_fp16x2;
    const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);

    const uint32_t d0 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.x));
    const uint32_t d1 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.x >> 16));
    const uint32_t d2 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.y));
    const uint32_t d3 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.y >> 16));
    const uint32_t d4 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.z));
    const uint32_t d5 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.z >> 16));
    const uint32_t d6 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.w));
    const uint32_t d7 = e4m3x2_to_fp16x2(static_cast<uint16_t>(w16.w >> 16));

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

// ---------------------------------------------------------------------------
// Path A1: T == 1 Unified Gate/Up + Fused Activation
// Grid: dim3(inter / 8, top_k), Block: 128 (4 warps, 2 (gate,up) pairs/warp)
// ---------------------------------------------------------------------------
template <class P, bool InputIsBf16>
__global__ __launch_bounds__(128, 4) void wf_moe_t1_gate_up_kernel(
    const int32_t* __restrict__ topk_ids,
    const typename WfMoeTraits<P>::WeightT* __restrict__ w13,
    WfScaleArgs w13_sc,
    const void* __restrict__ w13_bias,
    int bias_dtype,
    const uint16_t* __restrict__ X,
    typename WfMoeTraits<P>::ActT* __restrict__ H,
    int K,
    int inter,
    int n_experts,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1)
{
    using Tr = WfMoeTraits<P>;
    using ActT = typename Tr::ActT;

    extern __shared__ __align__(128) uint8_t smem[];
    const uint4* s_xu4 = reinterpret_cast<const uint4*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = static_cast<int>(blockIdx.y);
    const int ch0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    const int ch1 = ch0 + 1;

    arbi_pdl_wait();
    arbi_pdl_release();

    const int e = topk_ids[q];
    if (e < 0 || e >= n_experts) {
        if (lane == 0) {
            if (ch0 < inter) {
                H[static_cast<size_t>(q) * inter + ch0] = wf_f32_to_act<ActT>(0.0f);
            }
            if (ch1 < inter) {
                H[static_cast<size_t>(q) * inter + ch1] = wf_f32_to_act<ActT>(0.0f);
            }
        }
        return;
    }

    // Stage X[0, K] into SMEM once per CTA (converted to FP16 when FP8 + BF16 input).
    if constexpr (Tr::kIsFp8 && InputIsBf16) {
        const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(X);
        __half2* s_h2 = reinterpret_cast<__half2*>(smem);
        const int k2 = K >> 1;
        for (int i = tid; i < k2; i += 128) {
            const float2 f = __bfloat1622float2(x_bf2[i]);
            s_h2[i] = __floats2half2_rn(f.x, f.y);
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
        uint4* dst_u4 = reinterpret_cast<uint4*>(smem);
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += 128) {
            dst_u4[i] = x_u4[i];
        }
    }
    __syncthreads();

    const size_t row_elems = static_cast<size_t>(K);
    const size_t exp_stride = static_cast<size_t>(2 * inter) * row_elems;
    const typename Tr::WeightT* we = w13 + static_cast<size_t>(e) * exp_stride;
    const float* sc_e =
        (Tr::kIsFp8 && w13_sc.ptr != nullptr) ? (w13_sc.ptr + static_cast<size_t>(e) * w13_sc.exp_stride) : nullptr;

    const uint4* wg0 = reinterpret_cast<const uint4*>(we + static_cast<size_t>(ch0) * row_elems);
    const uint4* wu0 = reinterpret_cast<const uint4*>(we + static_cast<size_t>(inter + ch0) * row_elems);
    const uint4* wg1 = reinterpret_cast<const uint4*>(we + static_cast<size_t>(ch1) * row_elems);
    const uint4* wu1 = reinterpret_cast<const uint4*>(we + static_cast<size_t>(inter + ch1) * row_elems);

    float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;

    if constexpr (Tr::kIsFp8) {
        const int n_blk16 = K >> 4;
        const int bk_div16 = (Tr::kScaleMode == 2) ? (w13_sc.block_k >> 4) : 1;
        const float* sc_g0 = (Tr::kScaleMode == 2) ? (sc_e + static_cast<size_t>(ch0 / w13_sc.block_n) * w13_sc.ld_scale) : nullptr;
        const float* sc_u0 = (Tr::kScaleMode == 2) ? (sc_e + static_cast<size_t>((inter + ch0) / w13_sc.block_n) * w13_sc.ld_scale) : nullptr;
        const float* sc_g1 = (Tr::kScaleMode == 2) ? (sc_e + static_cast<size_t>(ch1 / w13_sc.block_n) * w13_sc.ld_scale) : nullptr;
        const float* sc_u1 = (Tr::kScaleMode == 2) ? (sc_e + static_cast<size_t>((inter + ch1) / w13_sc.block_n) * w13_sc.ld_scale) : nullptr;

        if (lane < n_blk16) {
            uint4 g0_c = w4a16_ldg_u4_l2_128b(wg0 + lane);
            uint4 u0_c = w4a16_ldg_u4_l2_128b(wu0 + lane);
            uint4 g1_c = w4a16_ldg_u4_l2_128b(wg1 + lane);
            uint4 u1_c = w4a16_ldg_u4_l2_128b(wu1 + lane);

            #pragma unroll 1
            for (int b = lane; b < n_blk16; b += 32) {
                uint4 g0_n, u0_n, g1_n, u1_n;
                if (b + 32 < n_blk16) {
                    g0_n = w4a16_ldg_u4_l2_128b(wg0 + b + 32);
                    u0_n = w4a16_ldg_u4_l2_128b(wu0 + b + 32);
                    g1_n = w4a16_ldg_u4_l2_128b(wg1 + b + 32);
                    u1_n = w4a16_ldg_u4_l2_128b(wu1 + b + 32);
                }
                const uint4 x0 = s_xu4[2 * b];
                const uint4 x1 = s_xu4[2 * b + 1];
                if constexpr (Tr::kScaleMode == 2) {
                    const int kb = b / bk_div16;
                    acc_g0 = fmaf(wf_dot16_fp8_f16(g0_c, x0, x1), __ldg(sc_g0 + kb), acc_g0);
                    acc_u0 = fmaf(wf_dot16_fp8_f16(u0_c, x0, x1), __ldg(sc_u0 + kb), acc_u0);
                    acc_g1 = fmaf(wf_dot16_fp8_f16(g1_c, x0, x1), __ldg(sc_g1 + kb), acc_g1);
                    acc_u1 = fmaf(wf_dot16_fp8_f16(u1_c, x0, x1), __ldg(sc_u1 + kb), acc_u1);
                } else {
                    acc_g0 += wf_dot16_fp8_f16(g0_c, x0, x1);
                    acc_u0 += wf_dot16_fp8_f16(u0_c, x0, x1);
                    acc_g1 += wf_dot16_fp8_f16(g1_c, x0, x1);
                    acc_u1 += wf_dot16_fp8_f16(u1_c, x0, x1);
                }
                if (b + 32 < n_blk16) {
                    g0_c = g0_n;
                    u0_c = u0_n;
                    g1_c = g1_n;
                    u1_c = u1_n;
                }
            }
        }
    } else {
        const int n_blk8 = K >> 3;
        if (lane < n_blk8) {
            uint4 g0_c = w4a16_ldg_u4_l2_128b(wg0 + lane);
            uint4 u0_c = w4a16_ldg_u4_l2_128b(wu0 + lane);
            uint4 g1_c = w4a16_ldg_u4_l2_128b(wg1 + lane);
            uint4 u1_c = w4a16_ldg_u4_l2_128b(wu1 + lane);

            #pragma unroll 1
            for (int b = lane; b < n_blk8; b += 32) {
                uint4 g0_n, u0_n, g1_n, u1_n;
                if (b + 32 < n_blk8) {
                    g0_n = w4a16_ldg_u4_l2_128b(wg0 + b + 32);
                    u0_n = w4a16_ldg_u4_l2_128b(wu0 + b + 32);
                    g1_n = w4a16_ldg_u4_l2_128b(wg1 + b + 32);
                    u1_n = w4a16_ldg_u4_l2_128b(wu1 + b + 32);
                }
                const uint4 xv = s_xu4[b];
                if constexpr (Tr::kIsBf16) {
                    acc_g0 += wf_dot8_bf16_f32(g0_c, xv);
                    acc_u0 += wf_dot8_bf16_f32(u0_c, xv);
                    acc_g1 += wf_dot8_bf16_f32(g1_c, xv);
                    acc_u1 += wf_dot8_bf16_f32(u1_c, xv);
                } else {
                    acc_g0 += wf_dot8_fp16_f32(g0_c, xv);
                    acc_u0 += wf_dot8_fp16_f32(u0_c, xv);
                    acc_g1 += wf_dot8_fp16_f32(g1_c, xv);
                    acc_u1 += wf_dot8_fp16_f32(u1_c, xv);
                }
                if (b + 32 < n_blk8) {
                    g0_c = g0_n;
                    u0_c = u0_n;
                    g1_c = g1_n;
                    u1_c = u1_n;
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g0 += __shfl_xor_sync(0xffffffffu, acc_g0, off);
        acc_u0 += __shfl_xor_sync(0xffffffffu, acc_u0, off);
        acc_g1 += __shfl_xor_sync(0xffffffffu, acc_g1, off);
        acc_u1 += __shfl_xor_sync(0xffffffffu, acc_u1, off);
    }

    if (lane == 0) {
        if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 0) {
            const float s = sc_e[0];
            acc_g0 *= s;
            acc_u0 *= s;
            acc_g1 *= s;
            acc_u1 *= s;
        } else if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 1) {
            acc_g0 *= sc_e[ch0];
            acc_u0 *= sc_e[inter + ch0];
            acc_g1 *= sc_e[ch1];
            acc_u1 *= sc_e[inter + ch1];
        }
        if (w13_bias != nullptr) {
            const size_t b_base = static_cast<size_t>(e) * (2 * inter);
            acc_g0 += wf_load_bias_f32(w13_bias, b_base + ch0, bias_dtype);
            acc_u0 += wf_load_bias_f32(w13_bias, b_base + inter + ch0, bias_dtype);
            acc_g1 += wf_load_bias_f32(w13_bias, b_base + ch1, bias_dtype);
            acc_u1 += wf_load_bias_f32(w13_bias, b_base + inter + ch1, bias_dtype);
        }
        H[static_cast<size_t>(q) * inter + ch0] =
            wf_f32_to_act<ActT>(w4a16_activation(acc_g0, acc_u0, act, p0, p1, inv_p0, inv_p1));
        H[static_cast<size_t>(q) * inter + ch1] =
            wf_f32_to_act<ActT>(w4a16_activation(acc_g1, acc_u1, act, p0, p1, inv_p0, inv_p1));
    }
}

// ---------------------------------------------------------------------------
// Path A2: T == 1 Unified Down + Deterministic Weighted Combine (+ optional shared)
// Grid: dim3(H_dim / 2), Block: 64 (2 warps, 1 channel/warp)
// ---------------------------------------------------------------------------
template <class P, typename OutT, bool HasShared>
__global__ __launch_bounds__(64, 8) void wf_moe_t1_down_combine_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const typename WfMoeTraits<P>::WeightT* __restrict__ w2,
    WfScaleArgs w2_sc,
    const void* __restrict__ w2_bias,
    int bias_dtype,
    const typename WfMoeTraits<P>::ActT* __restrict__ H,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int inter,
    int H_dim)
{
    using Tr = WfMoeTraits<P>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ch = static_cast<int>(blockIdx.x) * 2 + warp;

    const size_t row_elems = static_cast<size_t>(inter);
    const size_t exp_stride = static_cast<size_t>(H_dim) * row_elems;
    const size_t row_bytes = row_elems * Tr::kElemBytes;

    // Pre-PDL-wait L2 prefetch of W2[e0..2] while gate_up finishes H.
    if (ch < H_dim) {
        const size_t off0 = static_cast<size_t>(lane) * 16;
        const size_t off1 = static_cast<size_t>(lane + 32) * 16;
#pragma unroll
        for (int pq = 0; pq < 3; ++pq) {
            if (pq < top_k) {
                const int ep = __ldg(topk_ids + pq);
                if (ep >= 0 && ep < n_experts) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(
                        w2 + static_cast<size_t>(ep) * exp_stride +
                        static_cast<size_t>(ch) * row_elems);
                    if (off0 < row_bytes) {
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off0));
                    }
                    if (pq == 0 && off1 < row_bytes) {
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off1));
                    }
                }
            }
        }
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    if (ch >= H_dim) {
        return;
    }

    const int h_u4_stride = inter >> 3;
    const uint4* h_u4_base = reinterpret_cast<const uint4*>(H);
    const int bk_div16 = (Tr::kIsFp8 && Tr::kScaleMode == 2) ? (w2_sc.block_k >> 4) : 1;
    float sum = 0.0f;

    for (int q = 0; q < top_k; ++q) {
        const int e = __ldg(topk_ids + q);
        if (e < 0 || e >= n_experts) {
            continue;
        }
        const uint4* we = reinterpret_cast<const uint4*>(
            w2 + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(ch) * row_elems);
        const float* sc_e =
            (Tr::kIsFp8 && w2_sc.ptr != nullptr) ? (w2_sc.ptr + static_cast<size_t>(e) * w2_sc.exp_stride) : nullptr;
        const uint4* hq = h_u4_base + static_cast<size_t>(q) * h_u4_stride;

        float acc = 0.0f;
        if constexpr (Tr::kIsFp8) {
            const int n_blk16 = inter >> 4;
            const float* sc_row = (Tr::kScaleMode == 2)
                                      ? (sc_e + static_cast<size_t>(ch / w2_sc.block_n) * w2_sc.ld_scale)
                                      : nullptr;
            if (lane < n_blk16) {
                uint4 w_c = w4a16_ldg_u4_l2_128b(we + lane);
                #pragma unroll 1
                for (int b = lane; b < n_blk16; b += 32) {
                    uint4 w_n;
                    if (b + 32 < n_blk16) {
                        w_n = w4a16_ldg_u4_l2_128b(we + b + 32);
                    }
                    const uint4 h0 = __ldg(hq + 2 * b);
                    const uint4 h1 = __ldg(hq + 2 * b + 1);
                    if constexpr (Tr::kScaleMode == 2) {
                        acc = fmaf(wf_dot16_fp8_f16(w_c, h0, h1), __ldg(sc_row + b / bk_div16), acc);
                    } else {
                        acc += wf_dot16_fp8_f16(w_c, h0, h1);
                    }
                    if (b + 32 < n_blk16) {
                        w_c = w_n;
                    }
                }
            }
        } else {
            const int n_blk8 = inter >> 3;
            if (lane < n_blk8) {
                uint4 w_c = w4a16_ldg_u4_l2_128b(we + lane);
                #pragma unroll 1
                for (int b = lane; b < n_blk8; b += 32) {
                    uint4 w_n;
                    if (b + 32 < n_blk8) {
                        w_n = w4a16_ldg_u4_l2_128b(we + b + 32);
                    }
                    const uint4 hv = __ldg(hq + b);
                    if constexpr (Tr::kIsBf16) {
                        acc += wf_dot8_bf16_f32(w_c, hv);
                    } else {
                        acc += wf_dot8_fp16_f32(w_c, hv);
                    }
                    if (b + 32 < n_blk8) {
                        w_c = w_n;
                    }
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }

        if (lane == 0) {
            if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 0) {
                acc *= sc_e[0];
            } else if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 1) {
                acc *= sc_e[ch];
            }
            if (w2_bias != nullptr) {
                acc += wf_load_bias_f32(w2_bias, static_cast<size_t>(e) * H_dim + ch, bias_dtype);
            }
            sum = fmaf(__ldg(weights + q), acc, sum);
        }
    }

    if (lane == 0) {
        if constexpr (HasShared) {
            sum += w4a16_load_scalar_f32<OutT>(shared + ch);
        }
        w4a16_store_scalar_f32<OutT>(out + ch, sum);
    }
}

// ---------------------------------------------------------------------------
// Path B1: Single-CTA Routing Histogram + TT-Token Tile Plan (+ optional BF16->FP16 X cast)
// ---------------------------------------------------------------------------
template <int TT>
__global__ __launch_bounds__(256) void wf_moe_plan_kernel(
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
    int T,
    int H)
{
    __shared__ int count[kWfMoeMaxExperts];
    __shared__ int next_pos[kWfMoeMaxExperts];
    __shared__ int wsum[8][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    arbi_pdl_wait();
    arbi_pdl_release();

    // Optional BF16 -> FP16 activation conversion for FP8 W8A16 MMA path.
    if (x_bf16 != nullptr && x_f16 != nullptr) {
        const int total_pairs = (T * H) >> 1;
        const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(x_bf16);
        __half2* dst2 = reinterpret_cast<__half2*>(x_f16);
        for (int i = tid; i < total_pairs; i += 256) {
            const float2 f = __bfloat1622float2(src2[i]);
            dst2[i] = __floats2half2_rn(f.x, f.y);
        }
    }

    for (int i = tid; i < kWfMoeMaxExperts; i += 256) {
        count[i] = 0;
    }
    __syncthreads();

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
    const int t0 = (c0 + TT - 1) / TT;
    const int t1 = (c1 + TT - 1) / TT;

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
            tile_start[tile] = base_c + u * TT;
            tile_count[tile] = min(TT, c0 - u * TT);
        }
    }
    if (e1 < n_experts) {
        next_pos[e1] = base_c + c0;
        for (int u = 0; u < t1; ++u) {
            const int tile = base_t + t0 + u;
            tile_expert[tile] = e1;
            tile_start[tile] = base_c + c0 + u * TT;
            tile_count[tile] = min(TT, c1 - u * TT);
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
// Path B shared K-loop: Unified WeightFormat XOR-swizzled 128B cp.async + m16n8k16 MMA
// Supports TT in {8, 16, 32} (NT in {1, 2, 4}), BF16/FP16 (KChunk=64) and FP8 (KChunk=128).
// ---------------------------------------------------------------------------
template <class P, int TT, int KChunk, int NS, bool GU, bool PdlWaitAfterPrefetch>
__device__ __forceinline__ void wf_moe_smem_k_loop(
    uint8_t* __restrict__ smem,
    const typename WfMoeTraits<P>::WeightT* __restrict__ w_base,
    const float* __restrict__ sc_e,
    int block_n,
    int block_k,
    int ld_scale,
    int row_off0,
    int row_off1,
    int K,
    int n,
    const int* __restrict__ s_arow,
    const typename WfMoeTraits<P>::ActT* __restrict__ X,
    float (&acc)[TT / 8][4])
{
    using Tr = WfMoeTraits<P>;
    using C = WfStageCfg<TT, KChunk, NS>;
    constexpr int NT = C::nt;
    static_assert(KChunk == Tr::kKChunk, "KChunk must match Policy kKChunk");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kc = K / KChunk;
    const size_t row_bytes = static_cast<size_t>(K) * Tr::kElemBytes;
    const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_base);

    auto w_row_idx = [&](int r) -> int {
        if constexpr (GU) {
            return r < 32 ? (row_off0 + r) : (row_off1 + (r - 32));
        } else {
            return row_off0 + r;
        }
    };

    // Weight staging: 64 rows x 128 B = 8192 B = 512 copies of 16B -> 4 copies/thread.
    constexpr int kWCopies = C::w_slot / (kWfMoeThreads * 16);  // 4
    const uint8_t* wc_src[kWCopies];
    uint32_t wc_dst_off[kWCopies];
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
        const int id = tid + kWfMoeThreads * j;
        const int r = id >> 3;
        const int col16 = id & 7;
        wc_src[j] = w_bytes + static_cast<size_t>(w_row_idx(r)) * row_bytes + col16 * 16;
        wc_dst_off[j] = static_cast<uint32_t>(r * C::code_b + ((col16 ^ (r & 7)) << 4));
    }

    // Activation staging: TT tokens x (KChunk * 2 B) in 16B copies.
    constexpr int kACols16 = (KChunk * 2) / 16;        // 8 (K64) or 16 (K128)
    constexpr int kTotalACopies = TT * kACols16;       // 64..512
    constexpr int kACopiesPerThread = (kTotalACopies + kWfMoeThreads - 1) / kWfMoeThreads;
    const uint16_t* a_src[kACopiesPerThread];
    uint32_t a_dst_off[kACopiesPerThread];
#pragma unroll
    for (int j = 0; j < kACopiesPerThread; ++j) {
        const int id = tid + kWfMoeThreads * j;
        if (id < kTotalACopies) {
            const int a_t = id / kACols16;
            const int a_col16 = id - a_t * kACols16;
            a_src[j] = (a_t < n)
                           ? (reinterpret_cast<const uint16_t*>(X) +
                              static_cast<size_t>(s_arow[a_t]) * K + a_col16 * 8)
                           : nullptr;
            a_dst_off[j] = static_cast<uint32_t>(C::w_slot + a_t * C::ast + a_col16 * 16);
        } else {
            a_src[j] = nullptr;
            a_dst_off[j] = 0u;
        }
    }

    auto load_w = [&](int q, int s) {
        uint8_t* st = smem + s * C::slot;
#pragma unroll
        for (int j = 0; j < kWCopies; ++j) {
            w4a16_cp_async16_w(st + wc_dst_off[j], wc_src[j] + static_cast<size_t>(q) * C::code_b);
        }
    };

    auto load_a = [&](int q, int s) {
        uint8_t* st = smem + s * C::slot;
#pragma unroll
        for (int j = 0; j < kACopiesPerThread; ++j) {
            const int id = tid + kWfMoeThreads * j;
            if (id < kTotalACopies) {
                if (a_src[j] != nullptr) {
                    w4a16_cp_async16(st + a_dst_off[j], a_src[j] + static_cast<size_t>(q) * KChunk);
                } else {
                    *reinterpret_cast<uint4*>(st + a_dst_off[j]) = make_uint4(0u, 0u, 0u, 0u);
                }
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
        arbi_pdl_release();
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

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const int ra = GU ? (8 * warp + g) : (16 * warp + g);
    const int rb = GU ? (32 + 8 * warp + g) : (16 * warp + 8 + g);
    const int ra_swz = ra & 7;
    const int rb_swz = rb & 7;

    const float* sc_ra = nullptr;
    const float* sc_rb = nullptr;
    int bk_div128 = 1;
    if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 2) {
        const int row_a_glob = w_row_idx(ra);
        const int row_b_glob = w_row_idx(rb);
        sc_ra = sc_e + static_cast<size_t>(row_a_glob / block_n) * ld_scale;
        sc_rb = sc_e + static_cast<size_t>(row_b_glob / block_n) * ld_scale;
        bk_div128 = block_k >> 7;
    }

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
        const uint8_t* a_base = st + C::w_slot + g * C::ast + 4 * c;

        if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 2) {
            float tile_acc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                tile_acc[nt][0] = tile_acc[nt][1] = tile_acc[nt][2] = tile_acc[nt][3] = 0.0f;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                using arbi::wf::bf16_fp8_detail::e4m3x2_to_fp16x2;
                const uint8_t* pa = wc_ra + ((m ^ ra_swz) << 4);
                const uint8_t* pb = wc_rb + ((m ^ rb_swz) << 4);
                uint32_t a_frag[4];
                a_frag[0] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pa + 2 * c));
                a_frag[2] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pa + 8 + 2 * c));
                a_frag[1] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pb + 2 * c));
                a_frag[3] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pb + 8 + 2 * c));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* a_row = a_base + (8 * nt) * C::ast + 32 * m;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 16);
                    wf_mma_m16n8k16_f16(tile_acc[nt], a_frag, b0, b1);
                }
            }
            const int kb = q / bk_div128;
            const float sa = __ldg(sc_ra + kb);
            const float sb = __ldg(sc_rb + kb);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[nt][0] = fmaf(sa, tile_acc[nt][0], acc[nt][0]);
                acc[nt][1] = fmaf(sa, tile_acc[nt][1], acc[nt][1]);
                acc[nt][2] = fmaf(sb, tile_acc[nt][2], acc[nt][2]);
                acc[nt][3] = fmaf(sb, tile_acc[nt][3], acc[nt][3]);
            }
        } else if constexpr (Tr::kIsFp8) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                using arbi::wf::bf16_fp8_detail::e4m3x2_to_fp16x2;
                const uint8_t* pa = wc_ra + ((m ^ ra_swz) << 4);
                const uint8_t* pb = wc_rb + ((m ^ rb_swz) << 4);
                uint32_t a_frag[4];
                a_frag[0] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pa + 2 * c));
                a_frag[2] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pa + 8 + 2 * c));
                a_frag[1] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pb + 2 * c));
                a_frag[3] = e4m3x2_to_fp16x2(*reinterpret_cast<const uint16_t*>(pb + 8 + 2 * c));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* a_row = a_base + (8 * nt) * C::ast + 32 * m;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 16);
                    wf_mma_m16n8k16_f16(acc[nt], a_frag, b0, b1);
                }
            }
        } else {
            // Dense BF16 / FP16: KChunk = 64 -> 4 k16 steps, each k16 = 2x 16B chunks.
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint8_t* pa_lo = wc_ra + (((2 * m) ^ ra_swz) << 4);
                const uint8_t* pa_hi = wc_ra + (((2 * m + 1) ^ ra_swz) << 4);
                const uint8_t* pb_lo = wc_rb + (((2 * m) ^ rb_swz) << 4);
                const uint8_t* pb_hi = wc_rb + (((2 * m + 1) ^ rb_swz) << 4);
                uint32_t a_frag[4];
                a_frag[0] = *reinterpret_cast<const uint32_t*>(pa_lo + 4 * c);
                a_frag[2] = *reinterpret_cast<const uint32_t*>(pa_hi + 4 * c);
                a_frag[1] = *reinterpret_cast<const uint32_t*>(pb_lo + 4 * c);
                a_frag[3] = *reinterpret_cast<const uint32_t*>(pb_hi + 4 * c);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* a_row = a_base + (8 * nt) * C::ast + 32 * m;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 16);
                    wf_mma_m16n8k16<P>(acc[nt], a_frag, b0, b1);
                }
            }
        }
        stage = (stage + 1 == NS) ? 0 : (stage + 1);
    }
    w4a16_cp_wait<0>();
}

// ---------------------------------------------------------------------------
// Path B2: Unified Gate/Up + Fused Activation
// ---------------------------------------------------------------------------
template <class P, int TT, int KChunk, int NS>
__global__ __launch_bounds__(kWfMoeThreads, 2) void wf_moe_gate_up_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tok,
    const int32_t* __restrict__ total_tiles_ptr,
    const typename WfMoeTraits<P>::WeightT* __restrict__ w13,
    WfScaleArgs w13_sc,
    const void* __restrict__ w13_bias,
    int bias_dtype,
    const typename WfMoeTraits<P>::ActT* __restrict__ X,
    typename WfMoeTraits<P>::ActT* __restrict__ H,
    int K,
    int inter,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1)
{
    using Tr = WfMoeTraits<P>;
    using ActT = typename Tr::ActT;
    constexpr int NT = TT / 8;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[TT];
    arbi_pdl_wait();
    arbi_pdl_release();

    const int total_tiles = *total_tiles_ptr;
    const int nblk = (2 * inter) / kWfMoeRows;
    const int tile0 = static_cast<int>(blockIdx.x) / nblk;
    const int rblk = static_cast<int>(blockIdx.x) - tile0 * nblk;
    if (tile0 >= total_tiles) {
        return;
    }

    const int i0 = rblk * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int ch = i0 + warp * 8 + g;

    const int e = tile_expert[tile0];
    const int e0 = tile_start[tile0];
    const int n = tile_count[tile0];
    if (tid < TT) {
        s_arow[tid] = tid < n ? tok[e0 + tid] : 0;
    }
    __syncthreads();

    const size_t exp_stride = static_cast<size_t>(2 * inter) * static_cast<size_t>(K);
    const typename Tr::WeightT* we = w13 + static_cast<size_t>(e) * exp_stride;
    const float* sc_e =
        (Tr::kIsFp8 && w13_sc.ptr != nullptr) ? (w13_sc.ptr + static_cast<size_t>(e) * w13_sc.exp_stride) : nullptr;

    float acc[NT][4];
    wf_moe_smem_k_loop<P, TT, KChunk, NS, true, false>(
        smem, we, sc_e, w13_sc.block_n, w13_sc.block_k, w13_sc.ld_scale, i0, inter + i0, K, n,
        s_arow, X, acc);

    float sc_g = 1.0f, sc_u = 1.0f;
    if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 0) {
        sc_g = sc_u = sc_e[0];
    } else if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 1) {
        sc_g = sc_e[ch];
        sc_u = sc_e[inter + ch];
    }
    const float bg = w13_bias != nullptr
                         ? wf_load_bias_f32(w13_bias, static_cast<size_t>(e) * (2 * inter) + ch,
                                            bias_dtype)
                         : 0.0f;
    const float bu = w13_bias != nullptr
                         ? wf_load_bias_f32(w13_bias,
                                            static_cast<size_t>(e) * (2 * inter) + inter + ch,
                                            bias_dtype)
                         : 0.0f;

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 8 * nt + 2 * c + p;
            if (t < n) {
                const float gv = acc[nt][p] * sc_g + bg;
                const float uv = acc[nt][2 + p] * sc_u + bu;
                const float hv = w4a16_activation(gv, uv, act, p0, p1, inv_p0, inv_p1);
                H[static_cast<size_t>(e0 + t) * inter + ch] = wf_f32_to_act<ActT>(hv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Path B3: Unified Down Projection
// ---------------------------------------------------------------------------
template <class P, int TT, int KChunk, int NS>
__global__ __launch_bounds__(kWfMoeThreads, 2) void wf_moe_down_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ dst,
    const int32_t* __restrict__ total_tiles_ptr,
    const typename WfMoeTraits<P>::WeightT* __restrict__ w2,
    WfScaleArgs w2_sc,
    const void* __restrict__ w2_bias,
    int bias_dtype,
    const typename WfMoeTraits<P>::ActT* __restrict__ H,
    __nv_bfloat16* __restrict__ slot_out,
    int inter,
    int H_dim)
{
    using Tr = WfMoeTraits<P>;
    constexpr int NT = TT / 8;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[TT];

    const int nblk = H_dim / kWfMoeRows;
    const int tile = static_cast<int>(blockIdx.x) / nblk;
    const int rblk = static_cast<int>(blockIdx.x) - tile * nblk;
    const int total_tiles = *total_tiles_ptr;
    if (tile >= total_tiles) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    const int n0 = rblk * kWfMoeRows;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int ch_a = n0 + warp * 16 + g;
    const int ch_b = ch_a + 8;

    const int e = tile_expert[tile];
    const int e0 = tile_start[tile];
    const int n = tile_count[tile];
    if (tid < TT) {
        s_arow[tid] = e0 + tid;
    }
    __syncthreads();

    const size_t exp_stride = static_cast<size_t>(H_dim) * static_cast<size_t>(inter);
    const typename Tr::WeightT* we = w2 + static_cast<size_t>(e) * exp_stride;
    const float* sc_e =
        (Tr::kIsFp8 && w2_sc.ptr != nullptr) ? (w2_sc.ptr + static_cast<size_t>(e) * w2_sc.exp_stride) : nullptr;

    float acc[NT][4];
    wf_moe_smem_k_loop<P, TT, KChunk, NS, false, true>(
        smem, we, sc_e, w2_sc.block_n, w2_sc.block_k, w2_sc.ld_scale, n0, 0, inter, n, s_arow, H,
        acc);

    float sc_a = 1.0f, sc_b = 1.0f;
    if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 0) {
        sc_a = sc_b = sc_e[0];
    } else if constexpr (Tr::kIsFp8 && Tr::kScaleMode == 1) {
        sc_a = sc_e[ch_a];
        sc_b = sc_e[ch_b];
    }
    const float ba = w2_bias != nullptr
                         ? wf_load_bias_f32(w2_bias, static_cast<size_t>(e) * H_dim + ch_a,
                                            bias_dtype)
                         : 0.0f;
    const float bb = w2_bias != nullptr
                         ? wf_load_bias_f32(w2_bias, static_cast<size_t>(e) * H_dim + ch_b,
                                            bias_dtype)
                         : 0.0f;

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 8 * nt + 2 * c + p;
            if (t < n) {
                const size_t base = static_cast<size_t>(dst[e0 + t]) * H_dim;
                slot_out[base + ch_a] = __float2bfloat16_rn(acc[nt][p] * sc_a + ba);
                slot_out[base + ch_b] = __float2bfloat16_rn(acc[nt][2 + p] * sc_b + bb);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Path B4: Multi-CTA 1-Warp Zero-SMEM Vectorized PDL Combine (any H % 4 == 0)
// Grid: dim3((H_dim + 127) / 128, T), Block: 32
// ---------------------------------------------------------------------------
template <typename OutT, bool HasShared>
__global__ __launch_bounds__(32) void wf_moe_vec_combine_kernel(
    const __nv_bfloat16* __restrict__ slot_out,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int H_dim)
{
    const int lane = static_cast<int>(threadIdx.x);
    const int col4 = static_cast<int>(blockIdx.x) * 32 + lane;
    const int r = static_cast<int>(blockIdx.y);
    const int h4 = H_dim >> 2;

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
        if (col4 < h4) {
            const OutT* sh_p = shared + static_cast<size_t>(r) * H_dim + col4 * 4;
            a0 = w4a16_load_scalar_f32<OutT>(sh_p + 0);
            a1 = w4a16_load_scalar_f32<OutT>(sh_p + 1);
            a2 = w4a16_load_scalar_f32<OutT>(sh_p + 2);
            a3 = w4a16_load_scalar_f32<OutT>(sh_p + 3);
        }
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    if (col4 >= h4) {
        return;
    }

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
}

}  // namespace arbi_kernels::wf_moe
