// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Blackwell (sm_120a / sm_121a) High-Throughput W8A16 MXFP8 MoE Decode &
// Small-Batch Verify Kernels (T = 1..64, zero activation quantization).
//
// Reuses `w4a16_moe_plan_kernel`, `w4a16_moe_vec_combine_kernel`, and
// `w4a16_activation` from `_streamk_nvfp4_w4a16_moe_decode.cuh`.
//
// Path A (T == 1, 2 PDL-chained launches, zero plan, zero slot_out, zero tickets):
//   1. w8a16_moe_t1_gate_up_kernel:
//      16B coalesced L2::128B E4M3 weight loads (2x uint4 = 32 weights/lane) +
//      1B UE8M0 scale loads, double-buffered in registers, native
//      cvt.rn.f16x2.e4m3x2 -> FP32 dot product + UE8M0 scale + fused activation.
//   2. w8a16_moe_t1_down_combine_kernel:
//      Pre-PDL-wait weight prefetch for q=0, double-buffered across q=0..top_k-1,
//      deterministic FP32 weighted sum + optional shared residual add.
//
// Path B (T = 2..64, 4 PDL-chained launches, 0-bank-conflict XOR-swizzled 128B SMEM):
//   1. w4a16_moe_plan_kernel (reused verbatim; zero BF16->FP16 cast when x is BF16)
//   2. w8a16_moe_gate_up_kernel<128, 3>:
//      32,640 B SMEM -> 3 CTAs/SM = 12 warps/SM, XOR-swizzled 128B code tiles,
//      native cvt.rn.f16x2.e4m3x2 + 1-inst mul.rn.bf16x2 UE8M0 scaling (full 8-bit
//      exponent range, bit-exact!), transposed m16n8k16 BF16 Tensor Core MMA.
//   3. w8a16_moe_down_kernel<128, 3>:
//      Pre-PDL-wait w2 prefetch + compact BF16 slot_out (zero __threadfence/tickets).
//   4. w4a16_moe_vec_combine_kernel (reused verbatim).
#pragma once

#include "moe/nvfp4/_streamk_nvfp4_w4a16_moe_decode.cuh"

namespace arbi_streamk_nvfp4 {

template <int KChunk, int NS>
struct W8A16StageCfg {
    static constexpr int k_chunk = KChunk;
    static constexpr int ns = NS;
    static constexpr int code_b = KChunk;                         // 128 B/row (E4M3 = 1B/elem)
    static constexpr int scale_b = 8;                             // 8B-aligned slot (4B used)
    static constexpr int w_code_bytes = kW4A16Rows * code_b;      // 8192
    static constexpr int w_scale_bytes = kW4A16Rows * scale_b;    // 512
    static constexpr int w_slot = w_code_bytes + w_scale_bytes;   // 8704
    static constexpr int ast = KChunk * 2 + 16;                   // 272
    static constexpr int a_slot = kW4A16TT * ast;                 // 2176
    static constexpr int slot = w_slot + a_slot;                  // 10880
    static constexpr int smem_bytes = NS * slot;                  // 32640 (NS=3 -> 3 CTAs/SM)
    static_assert(w_slot % 16 == 0 && slot % 16 == 0, "stage alignment");
};

__device__ __forceinline__ void w8a16_cp_async4(void* dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(w4a16_smem_u32(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ uint32_t w8a16_e4m3x2_f16x2(uint16_t raw)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
    return out;
#else
    (void)raw;
    return 0u;
#endif
}

__device__ __forceinline__ float w8a16_ue8m0_f32(uint32_t u)
{
    return u == 0xFFu ? 0.0f : (u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23));
}

// Bit-exact power-of-two UE8M0 -> duplicated __nv_bfloat162 (preserves full 8-bit exponent!).
__device__ __forceinline__ uint32_t w8a16_ue8m0_bf16x2(uint32_t u)
{
    if (u == 0xFFu) {
        return 0u;
    }
    const uint32_t b16 = (u == 0u) ? 0x0040u : (u << 7);
    return b16 | (b16 << 16);
}

__device__ __forceinline__ uint32_t w8a16_e4m3x2_scaled_bf16x2(uint16_t raw, uint32_t sc_bf2)
{
    const uint32_t h2 = w8a16_e4m3x2_f16x2(raw);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&sc_bf2);
    const __nv_bfloat162 r = __hmul2(b, s);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void w8a16_mma_m16n8k16_bf16(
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

// ---------------------------------------------------------------------------
// Path A helpers: 16-element coalesced MXFP8 x BF16 dot product (full FP32 acc)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dot16_e4m3_f32_vals(
    const uint4* __restrict__ wc,
    const uint8_t* __restrict__ ws,
    int b,
    const float2 (&xf)[8])
{
    const uint4 w16 = w4a16_ldg_u4_l2_128b(wc + b);
    const float sf = w8a16_ue8m0_f32(static_cast<uint32_t>(__ldg(ws + (b >> 1))));
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w16);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t d = w8a16_e4m3x2_f16x2(wp[i]);
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&d));
        acc = fmaf(wf.x, xf[i].x, acc);
        acc = fmaf(wf.y, xf[i].y, acc);
    }
    return acc * sf;
}

// ---------------------------------------------------------------------------
// Path A1: T = 1 MXFP8 Gate/Up + Fused Activation (ZERO SMEM, 100% coalesced 16B/lane)
// Grid: dim3(inter / 8, top_k), Block: 128 (4 warps, 2 (gate,up) channel pairs/warp)
// ---------------------------------------------------------------------------
template <bool IsBf16>
__global__ __launch_bounds__(128, 4) void w8a16_moe_t1_gate_up_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const uint16_t* __restrict__ X,
    __nv_bfloat16* __restrict__ H,
    int K,
    int inter,
    int n_experts,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1)
{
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
                H[static_cast<size_t>(q) * inter + ch0] = __float2bfloat16_rn(0.0f);
            }
            if (ch1 < inter) {
                H[static_cast<size_t>(q) * inter + ch1] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const size_t code_row_b = static_cast<size_t>(K);
    const size_t scale_row_b = static_cast<size_t>(K >> 5);
    const size_t exp_code_stride = static_cast<size_t>(2 * inter) * code_row_b;
    const size_t exp_scale_stride = static_cast<size_t>(2 * inter) * scale_row_b;
    const uint8_t* wc = w_code + static_cast<size_t>(e) * exp_code_stride;
    const uint8_t* ws = w_scale + static_cast<size_t>(e) * exp_scale_stride;

    const uint4* wcg0 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(ch0) * code_row_b);
    const uint8_t* wsg0 = ws + static_cast<size_t>(ch0) * scale_row_b;
    const uint4* wcu0 =
        reinterpret_cast<const uint4*>(wc + static_cast<size_t>(inter + ch0) * code_row_b);
    const uint8_t* wsu0 = ws + static_cast<size_t>(inter + ch0) * scale_row_b;
    const uint4* wcg1 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(ch1) * code_row_b);
    const uint8_t* wsg1 = ws + static_cast<size_t>(ch1) * scale_row_b;
    const uint4* wcu1 =
        reinterpret_cast<const uint4*>(wc + static_cast<size_t>(inter + ch1) * code_row_b);
    const uint8_t* wsu1 = ws + static_cast<size_t>(inter + ch1) * scale_row_b;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const int n_blk16 = K >> 4;
    float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;

    #pragma unroll 1
    for (int b = lane; b < n_blk16; b += 32) {
        const uint4 x0 = __ldg(x_u4 + 2 * b);
        const uint4 x1 = __ldg(x_u4 + 2 * b + 1);
        float2 xf[8];
        if constexpr (IsBf16) {
            const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xf[i] = __bfloat1622float2(bx0[i]);
                xf[4 + i] = __bfloat1622float2(bx1[i]);
            }
        } else {
            const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
            const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xf[i] = __half22float2(hx0[i]);
                xf[4 + i] = __half22float2(hx1[i]);
            }
        }
        acc_g0 += dot16_e4m3_f32_vals(wcg0, wsg0, b, xf);
        acc_u0 += dot16_e4m3_f32_vals(wcu0, wsu0, b, xf);
        acc_g1 += dot16_e4m3_f32_vals(wcg1, wsg1, b, xf);
        acc_u1 += dot16_e4m3_f32_vals(wcu1, wsu1, b, xf);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g0 += __shfl_xor_sync(0xffffffffu, acc_g0, off);
        acc_u0 += __shfl_xor_sync(0xffffffffu, acc_u0, off);
        acc_g1 += __shfl_xor_sync(0xffffffffu, acc_g1, off);
        acc_u1 += __shfl_xor_sync(0xffffffffu, acc_u1, off);
    }

    if (lane == 0) {
        H[static_cast<size_t>(q) * inter + ch0] =
            __float2bfloat16_rn(w4a16_activation(acc_g0, acc_u0, act, p0, p1, inv_p0, inv_p1));
        H[static_cast<size_t>(q) * inter + ch1] =
            __float2bfloat16_rn(w4a16_activation(acc_g1, acc_u1, act, p0, p1, inv_p0, inv_p1));
    }
}

// ---------------------------------------------------------------------------
// Path A2: T = 1 MXFP8 Down + Deterministic Weighted Combine (+ optional shared)
// Grid: dim3(H_dim / 2), Block: 64 (2 warps, 1 channel/warp, L2 prefetch q=0..2)
// ---------------------------------------------------------------------------
template <typename OutT, bool HasShared>
__global__ __launch_bounds__(64, 8) void w8a16_moe_t1_down_combine_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ H,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int top_k,
    int n_experts,
    int inter,
    int H_dim)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ch = static_cast<int>(blockIdx.x) * 2 + warp;

    const size_t code_row_b = static_cast<size_t>(inter);
    const size_t scale_row_b = static_cast<size_t>(inter >> 5);
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_row_b;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_row_b;

    // Pre-PDL-wait L2 prefetch of W2[e0..2] while gate_up is still finishing H!
    if (ch < H_dim) {
        const size_t off0 = static_cast<size_t>(lane) * 16;
        const size_t off1 = static_cast<size_t>(lane + 32) * 16;
        #pragma unroll
        for (int pq = 0; pq < 3; ++pq) {
            if (pq < top_k) {
                const int ep = __ldg(topk_ids + pq);
                if (ep >= 0 && ep < n_experts) {
                    const uint8_t* p =
                        w_code + static_cast<size_t>(ep) * exp_code_stride +
                        static_cast<size_t>(ch) * code_row_b;
                    if (off0 < code_row_b) {
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off0));
                    }
                    if (pq == 0 && off1 < code_row_b) {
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

    const int n_blk16 = inter >> 4;
    const int h_u4_stride = inter >> 3;
    const uint4* h_u4_base = reinterpret_cast<const uint4*>(H);
    float sum = 0.0f;

    for (int q = 0; q < top_k; ++q) {
        const int e = __ldg(topk_ids + q);
        if (e < 0 || e >= n_experts) {
            continue;
        }
        const uint4* wce = reinterpret_cast<const uint4*>(
            w_code + static_cast<size_t>(e) * exp_code_stride +
            static_cast<size_t>(ch) * code_row_b);
        const uint8_t* wse =
            w_scale + static_cast<size_t>(e) * exp_scale_stride +
            static_cast<size_t>(ch) * scale_row_b;
        const uint4* hq = h_u4_base + static_cast<size_t>(q) * h_u4_stride;

        float acc = 0.0f;
        #pragma unroll 1
        for (int b = lane; b < n_blk16; b += 32) {
            const uint4 h0 = __ldg(hq + 2 * b);
            const uint4 h1 = __ldg(hq + 2 * b + 1);
            const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
            const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
            float2 hf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hf[i] = __bfloat1622float2(bh0[i]);
                hf[4 + i] = __bfloat1622float2(bh1[i]);
            }
            acc += dot16_e4m3_f32_vals(wce, wse, b, hf);
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        sum = fmaf(__ldg(weights + q), acc, sum);
    }

    if (lane == 0) {
        if constexpr (HasShared) {
            sum += w4a16_load_scalar_f32<OutT>(shared + ch);
        }
        w4a16_store_scalar_f32<OutT>(out + ch, sum);
    }
}

// ---------------------------------------------------------------------------
// Path B shared K-loop: XOR-swizzled 128B MXFP8 + BF16 m16n8k16 MMA (3 CTAs/SM)
// ---------------------------------------------------------------------------
template <int KChunk, int NS, bool GU, bool PdlWaitAfterPrefetch>
__device__ __forceinline__ void w8a16_moe_smem_k_loop(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ w_code_base,
    const uint8_t* __restrict__ w_scale_base,
    int row_off0,
    int row_off1,
    int K,
    int n,
    const int* __restrict__ s_arow,
    const __nv_bfloat16* __restrict__ X,
    float (&acc)[4])
{
    static_assert(KChunk == 128, "W8A16 MoE Path B uses KChunk=128");
    using C = W8A16StageCfg<KChunk, NS>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kc = K / KChunk;
    const size_t code_stride = static_cast<size_t>(K);
    const size_t scale_stride = static_cast<size_t>(K >> 5);

    auto w_row_idx = [&](int r) -> int {
        if constexpr (GU) {
            return r < 32 ? (row_off0 + r) : (row_off1 + (r - 32));
        } else {
            return row_off0 + r;
        }
    };

    constexpr int kWCopies = C::w_code_bytes / (kW4A16Threads * 16);  // 4
    const uint8_t* wc_src[kWCopies];
    uint32_t wc_dst_off[kWCopies];
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
        const int id = tid + kW4A16Threads * j;
        const int r = id >> 3;
        const int col16 = id & 7;
        wc_src[j] = w_code_base + static_cast<size_t>(w_row_idx(r)) * code_stride + col16 * 16;
        wc_dst_off[j] = static_cast<uint32_t>(r * C::code_b + ((col16 ^ (r & 7)) << 4));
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
            w8a16_cp_async4(st + C::w_code_bytes + tid * 8, ws_src + static_cast<size_t>(q) * 4);
        }
    };

    auto load_a = [&](int q, int s) {
        uint8_t* st = smem + s * C::slot;
        if (a_src != nullptr) {
            w4a16_cp_async16(st + a_dst_off, a_src + static_cast<size_t>(q) * KChunk);
        } else {
            *reinterpret_cast<uint4*>(st + a_dst_off) = make_uint4(0u, 0u, 0u, 0u);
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

    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    // Consecutive g = 0..7 rows for both GU and down -> 0 smem bank conflicts with XOR swizzle!
    const int ra = GU ? (8 * warp + g) : (16 * warp + g);
    const int rb = GU ? (32 + 8 * warp + g) : (16 * warp + 8 + g);
    const int ra_swz = ra & 7;
    const int rb_swz = rb & 7;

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
        const uint32_t sa_raw = *reinterpret_cast<const uint32_t*>(st + C::w_code_bytes + ra * 8);
        const uint32_t sb_raw = *reinterpret_cast<const uint32_t*>(st + C::w_code_bytes + rb * 8);
        const uint8_t* a_row = st + C::w_slot + g * C::ast + 4 * c;

#pragma unroll
        for (int mp = 0; mp < 4; ++mp) {
            const uint32_t sa_bf2 = w8a16_ue8m0_bf16x2((sa_raw >> (mp * 8)) & 0xFFu);
            const uint32_t sb_bf2 = w8a16_ue8m0_bf16x2((sb_raw >> (mp * 8)) & 0xFFu);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int m = 2 * mp + sub;
                const uint8_t* pa = wc_ra + ((m ^ ra_swz) << 4);
                const uint8_t* pb = wc_rb + ((m ^ rb_swz) << 4);

                uint32_t a_frag[4];
                a_frag[0] = w8a16_e4m3x2_scaled_bf16x2(
                    *reinterpret_cast<const uint16_t*>(pa + 2 * c), sa_bf2);
                a_frag[2] = w8a16_e4m3x2_scaled_bf16x2(
                    *reinterpret_cast<const uint16_t*>(pa + 8 + 2 * c), sa_bf2);
                a_frag[1] = w8a16_e4m3x2_scaled_bf16x2(
                    *reinterpret_cast<const uint16_t*>(pb + 2 * c), sb_bf2);
                a_frag[3] = w8a16_e4m3x2_scaled_bf16x2(
                    *reinterpret_cast<const uint16_t*>(pb + 8 + 2 * c), sb_bf2);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(a_row + 32 * m + 16);

                w8a16_mma_m16n8k16_bf16(acc, a_frag, b0, b1);
            }
        }
        stage = (stage + 1 == NS) ? 0 : (stage + 1);
    }
    w4a16_cp_wait<0>();
}

// ---------------------------------------------------------------------------
// Path B2: MXFP8 Gate/Up + Fused Activation (KChunk=128, NS=3 -> 3 CTAs/SM)
// ---------------------------------------------------------------------------
template <int KChunk, int NS>
__global__ __launch_bounds__(kW4A16Threads, 3) void w8a16_moe_gate_up_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tok,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ H,
    int K,
    int inter,
    int act,
    float p0,
    float p1,
    float inv_p0,
    float inv_p1)
{
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[kW4A16TT];
    arbi_pdl_wait();
    arbi_pdl_release();

    const int total_tiles = *total_tiles_ptr;
    const int nblk = (2 * inter) / kW4A16Rows;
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

    const size_t code_stride = static_cast<size_t>(K);
    const size_t scale_stride = static_cast<size_t>(K >> 5);
    const size_t exp_code_stride = static_cast<size_t>(2 * inter) * code_stride;
    const size_t exp_scale_stride = static_cast<size_t>(2 * inter) * scale_stride;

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
    w8a16_moe_smem_k_loop<KChunk, NS, true, false>(
        smem, wc_e, ws_e, i0, inter + i0, K, n, s_arow, X_bf16, acc);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * c + p;
        if (t < n) {
            const float hv = w4a16_activation(acc[p], acc[2 + p], act, p0, p1, inv_p0, inv_p1);
            H[static_cast<size_t>(e0 + t) * inter + ch] = __float2bfloat16_rn(hv);
        }
    }
}

// ---------------------------------------------------------------------------
// Path B3: MXFP8 Down Projection ONLY (pre-PDL-wait w2 prefetch, 3 CTAs/SM)
// ---------------------------------------------------------------------------
template <int KChunk, int NS>
__global__ __launch_bounds__(kW4A16Threads, 3) void w8a16_moe_down_kernel(
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ dst,
    const int32_t* __restrict__ total_tiles_ptr,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ H,
    __nv_bfloat16* __restrict__ slot_out,
    int inter,
    int H_dim)
{
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_arow[kW4A16TT];

    const int nblk = H_dim / kW4A16Rows;
    const int tile = static_cast<int>(blockIdx.x) / nblk;
    const int rblk = static_cast<int>(blockIdx.x) - tile * nblk;
    const int total_tiles = *total_tiles_ptr;
    if (tile >= total_tiles) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    const int n0 = rblk * kW4A16Rows;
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
    if (tid < kW4A16TT) {
        s_arow[tid] = e0 + tid;
    }
    __syncthreads();

    const size_t code_stride = static_cast<size_t>(inter);
    const size_t scale_stride = static_cast<size_t>(inter >> 5);
    const size_t exp_code_stride = static_cast<size_t>(H_dim) * code_stride;
    const size_t exp_scale_stride = static_cast<size_t>(H_dim) * scale_stride;
    const uint8_t* wc_e = w_code + static_cast<size_t>(e) * exp_code_stride;
    const uint8_t* ws_e = w_scale + static_cast<size_t>(e) * exp_scale_stride;

    float acc[4];
    w8a16_moe_smem_k_loop<KChunk, NS, false, true>(
        smem, wc_e, ws_e, n0, 0, inter, n, s_arow, H, acc);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * c + p;
        if (t < n) {
            const size_t base = static_cast<size_t>(dst[e0 + t]) * H_dim;
            slot_out[base + ch_a] = __float2bfloat16_rn(acc[p]);
            slot_out[base + ch_b] = __float2bfloat16_rn(acc[2 + p]);
        }
    }
}

}  // namespace arbi_streamk_nvfp4
