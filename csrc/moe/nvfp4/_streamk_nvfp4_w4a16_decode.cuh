// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Blackwell (sm_120a / sm_121a) 1-Wave Stream-K W4A16 Transposed Tensor Core
// Decode Kernel for NVFP4 weights (M <= 8, BF16 or FP16 activations).
//
// SOTA Zero-Barrier Warp-Independent Architecture:
// - Takes BF16/FP16 x [M, K] + linear [N, K/2] uint8 E2M1 weights +
//   linear [N, K/16] uint8 UE4M3 block scales + optional fp32 w_gs & bias.
// - Transposed m16n8k16 Tensor Core MMA:
//     MMA-M=16 maps to N (16 weight rows/warp),
//     MMA-N=8  maps to M <= 8 (all batch rows fit in 1 MMA N-tile),
//     MMA-K=16 maps to K (exact 1:1 match with NVFP4 block_scale_k=16).
// - Since all M <= 8 activations are contracted in a single MMA instruction,
//   weight reuse across warps is 1x -> zero SMEM staging for weights!
//   Each warp streams 16B coalesced uint4 loads directly into double-buffered
//   registers via __ldg and exchanges bytes across t4=0..3 via __shfl_sync,
//   eliminating ALL __syncthreads() barriers from the K-loop and cutting SMEM
//   to just 2 KiB (acc_smem only) for maximum SM occupancy.
// - In-register hardware unpack via PTX cvt.rn.f16x2.e2m1x2 +
//   cvt.rn.f16x2.e4m3x2 + __hmul2 (bit-exact in FP16).
// - Deterministic 1-Wave Stream-K arrival-ordered fan-in-8 reduction into the
//   preallocated CUDAGraph-safe StreamkWorkspace (zero spin-wait, zero memset).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "moe/nvfp4/_streamk_drive.cuh"
#include "moe/nvfp4/_streamk_nvfp4_loader.cuh"

namespace arbi::streamk {

__device__ __forceinline__ void w4a16_pdl_wait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void w4a16_pdl_release()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Hardware E2M1 / UE4M3 unpack helpers for Blackwell sm_120a / sm_121a
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint8_t packed_byte)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    uint32_t out;
    const uint16_t in16 = static_cast<uint16_t>(packed_byte);
    asm volatile(
        "{ .reg .b8 b_lo, b_hi;\n"
        "  mov.b16 {b_lo, b_hi}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b_lo; }\n"
        : "=r"(out)
        : "h"(in16));
    return out;
#else
    // Portable zero-gmem fallback for non-sm12xa compilation checks.
    const uint32_t sel = (packed_byte & 0x07u) | (((packed_byte >> 4) & 0x07u) << 4);
    const uint32_t hi2 = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    const uint32_t s_lo = (static_cast<uint32_t>(packed_byte) & 0x08u) << 12;
    const uint32_t s_hi = (static_cast<uint32_t>(packed_byte) & 0x80u) << 24;
    return (((hi2 & 0xFFu) << 8) | s_lo) | (((hi2 & 0xFF00u) << 16) | s_hi);
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint8_t s0, uint8_t s1)
{
    const uint16_t in16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(in16));
    return out;
#else
    (void)in16;
    return 0x3C003C00u;
#endif
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b)
{
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ uint32_t f16x2_to_bf16x2(uint32_t h2_bits)
{
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t bfmul2_u32(uint32_t a, uint32_t b)
{
    const __nv_bfloat162 ba = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 bb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 bc = __hmul2(ba, bb);
    return *reinterpret_cast<const uint32_t*>(&bc);
}

template <typename ActT>
__device__ __forceinline__ uint32_t ue8m0_to_act2_u32(uint8_t e)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        const uint32_t bf = static_cast<uint32_t>(e) << 7;
        return bf | (bf << 16);
    } else {
        const float f = __uint_as_float(static_cast<uint32_t>(e) << 23);
        const __half2 h2 = __float2half2_rn(f);
        return *reinterpret_cast<const uint32_t*>(&h2);
    }
}

template <typename ActT>
__device__ __forceinline__ uint32_t unpack_e2m1x2_scaled(uint8_t packed_byte, uint32_t sc_h2)
{
    const uint32_t h2 = hmul2_u32(cvt_e2m1x2_to_f16x2(packed_byte), sc_h2);
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return f16x2_to_bf16x2(h2);
    } else {
        return h2;
    }
}

template <typename ActT>
__device__ __forceinline__ uint32_t unpack_e2m1x2_scaled_mx(uint8_t packed_byte, uint32_t sc_act2)
{
    const uint32_t h2 = cvt_e2m1x2_to_f16x2(packed_byte);
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return bfmul2_u32(f16x2_to_bf16x2(h2), sc_act2);
    } else {
        return hmul2_u32(h2, sc_act2);
    }
}

template <typename ActT>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// ---------------------------------------------------------------------------
// Epilogue: FP32 acc_smem [TileM=8, TileN=64] -> BF16/FP16 out [M, N]
// Applies alpha, optional w_gs (scalar or per-group), and optional bias.
// ---------------------------------------------------------------------------
template <typename ActT, int TileM, int TileN>
struct W4A16StoreEpilogue {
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
        if (m_valid <= 0 || n_valid <= 0) {
            return;
        }
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single = (w_gs != nullptr && w_groups <= 1) ? w_gs[0] : 1.0f;
        const int total = m_valid * n_valid;
        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const int col = unit.n_start + c;
            float scale = alpha * wg_single;
            if (w_gs != nullptr && w_groups > 1) {
                scale = alpha * w_gs[col / per_group];
            }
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

// ---------------------------------------------------------------------------
// Minimal shared memory: ONLY acc_smem [8, 64] = 2,048 B -> max SM occupancy!
// ---------------------------------------------------------------------------
template <typename ActT, int TileN, int TileK, int Stages>
struct alignas(16) W4A16DecodeShared {
    static_assert(TileN == 64, "W4A16DecodeShared expects TileN == 64 (4 warps x 16)");
    static_assert(TileK == 128, "W4A16DecodeShared expects TileK == 128");
    alignas(16) float acc_smem[8 * TileN];  // 2,048 B
};

// ---------------------------------------------------------------------------
// Helper: load one TileK=128 chunk of (w_code, w_scale) into registers via __ldg
// ---------------------------------------------------------------------------
template <bool IsMxFp4 = false>
__device__ __forceinline__ void w4a16_load_k128(
    const uint8_t* __restrict__ w_code_r0,
    const uint8_t* __restrict__ w_code_r1,
    const uint8_t* __restrict__ w_scale_r0,
    const uint8_t* __restrict__ w_scale_r1,
    bool r0_ok,
    bool r1_ok,
    int ks,
    int ld_code,
    int ld_scale,
    int t4,
    uint4& r0,
    uint4& r1,
    uint64_t& sc0,
    uint64_t& sc1)
{
    const int code_off = ks * 64 + t4 * 16;
    const bool k_code_ok = code_off < ld_code;
    r0 = (r0_ok && k_code_ok)
             ? __ldg(reinterpret_cast<const uint4*>(w_code_r0 + code_off))
             : make_uint4(0u, 0u, 0u, 0u);
    r1 = (r1_ok && k_code_ok)
             ? __ldg(reinterpret_cast<const uint4*>(w_code_r1 + code_off))
             : make_uint4(0u, 0u, 0u, 0u);

    if constexpr (IsMxFp4) {
        const int sc_off = ks * 4;
        if (sc_off + 4 <= ld_scale) {
            sc0 = r0_ok ? static_cast<uint64_t>(
                              __ldg(reinterpret_cast<const uint32_t*>(w_scale_r0 + sc_off)))
                        : 0ull;
            sc1 = r1_ok ? static_cast<uint64_t>(
                              __ldg(reinterpret_cast<const uint32_t*>(w_scale_r1 + sc_off)))
                        : 0ull;
        } else {
            const uint16_t lo0 =
                (r0_ok && sc_off + 2 <= ld_scale)
                    ? __ldg(reinterpret_cast<const uint16_t*>(w_scale_r0 + sc_off))
                    : 0u;
            const uint16_t lo1 =
                (r1_ok && sc_off + 2 <= ld_scale)
                    ? __ldg(reinterpret_cast<const uint16_t*>(w_scale_r1 + sc_off))
                    : 0u;
            sc0 = static_cast<uint64_t>(lo0);
            sc1 = static_cast<uint64_t>(lo1);
        }
    } else {
        const int sc_off = ks * 8;
        if (sc_off + 8 <= ld_scale) {
            sc0 = r0_ok ? __ldg(reinterpret_cast<const uint64_t*>(w_scale_r0 + sc_off)) : 0ull;
            sc1 = r1_ok ? __ldg(reinterpret_cast<const uint64_t*>(w_scale_r1 + sc_off)) : 0ull;
        } else {
            const uint32_t lo0 =
                (r0_ok && sc_off + 4 <= ld_scale)
                    ? __ldg(reinterpret_cast<const uint32_t*>(w_scale_r0 + sc_off))
                    : 0u;
            const uint32_t lo1 =
                (r1_ok && sc_off + 4 <= ld_scale)
                    ? __ldg(reinterpret_cast<const uint32_t*>(w_scale_r1 + sc_off))
                    : 0u;
            sc0 = static_cast<uint64_t>(lo0);
            sc1 = static_cast<uint64_t>(lo1);
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: compute one m16n8k16 step from 4 broadcast u32 code words + scales
// ---------------------------------------------------------------------------
template <typename ActT, bool IsMxFp4 = false>
__device__ __forceinline__ void w4a16_mma_step(
    float (&c)[4],
    uint32_t w00_word,
    uint32_t w01_word,
    uint32_t w10_word,
    uint32_t w11_word,
    uint8_t sc0,
    uint8_t sc1,
    const ActT* __restrict__ xg,
    bool g_ok,
    int k_off,
    int K,
    int t4)
{
    const int shft = t4 * 8;
    uint32_t a_frag[4];
    if constexpr (IsMxFp4) {
        const uint32_t sc0_a2 = ue8m0_to_act2_u32<ActT>(sc0);
        const uint32_t sc1_a2 = ue8m0_to_act2_u32<ActT>(sc1);
        a_frag[0] = unpack_e2m1x2_scaled_mx<ActT>(static_cast<uint8_t>(w00_word >> shft), sc0_a2);
        a_frag[1] = unpack_e2m1x2_scaled_mx<ActT>(static_cast<uint8_t>(w10_word >> shft), sc1_a2);
        a_frag[2] = unpack_e2m1x2_scaled_mx<ActT>(static_cast<uint8_t>(w01_word >> shft), sc0_a2);
        a_frag[3] = unpack_e2m1x2_scaled_mx<ActT>(static_cast<uint8_t>(w11_word >> shft), sc1_a2);
    } else {
        const uint32_t sc_pair = cvt_e4m3x2_to_f16x2(sc0, sc1);
        const uint32_t sc0_h2 = __byte_perm(sc_pair, sc_pair, 0x1010u);
        const uint32_t sc1_h2 = __byte_perm(sc_pair, sc_pair, 0x3232u);
        a_frag[0] = unpack_e2m1x2_scaled<ActT>(static_cast<uint8_t>(w00_word >> shft), sc0_h2);
        a_frag[1] = unpack_e2m1x2_scaled<ActT>(static_cast<uint8_t>(w10_word >> shft), sc1_h2);
        a_frag[2] = unpack_e2m1x2_scaled<ActT>(static_cast<uint8_t>(w01_word >> shft), sc0_h2);
        a_frag[3] = unpack_e2m1x2_scaled<ActT>(static_cast<uint8_t>(w11_word >> shft), sc1_h2);
    }

    const int x_col = k_off + 2 * t4;
    const bool x_ok = g_ok && (x_col < K);
    const uint32_t b0 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col)) : 0u;
    const uint32_t b1 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg + x_col + 8)) : 0u;

    mma_m16n8k16_f32<ActT>(c, a_frag, b0, b1);
}

// ---------------------------------------------------------------------------
// 1-Wave Stream-K W4A16 Transposed Tensor Core Decode Kernel (M <= 8)
// Supports both FMT_NVFP4 (IsMxFp4=false, UE4M3/16) and FMT_MXFP4 (IsMxFp4=true, UE8M0/32).
// ---------------------------------------------------------------------------
template <typename ActT, int TileN = 64, int TileK = 128, int Stages = 3, bool IsMxFp4 = false>
__global__ void __launch_bounds__(256, 2) streamk_nvfp4_w4a16_decode_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int M,
    int N,
    int K,
    int w_groups,
    float alpha,
    StreamkWorkspace ws)
{
    static_assert(TileN == 64 && TileK == 128);
    constexpr int kTileM = 8;

    extern __shared__ __align__(16) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<W4A16DecodeShared<ActT, TileN, TileK, Stages>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_warp = warp & 3;  // 0..3: owns 16 N-rows each (4 x 16 = 64)
    const int k_warp = warp >> 2; // 0..1: 2-way in-CTA K-parallelism (8 warps/CTA = 16 warps/SM)
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t4 = lane & 3;      // 0..3
    const int row0_local = n_warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int ld_code = K >> 1;
    const int ld_scale = K >> (IsMxFp4 ? 5 : 4);
    const bool g_ok = (g < M);
    const ActT* xg = g_ok ? (x + static_cast<int64_t>(g) * K) : nullptr;

    // Pre-PDL-wait cold-start weight prefetch for this CTA's first Stream-K unit.
    // Weights (w_code, w_scale) are constant read-only inputs, so loading the first
    // TileK=128 chunk before arbi_pdl_wait() overlaps DRAM/L2 fetch with the prior
    // kernel's epilogue tail.
    uint4 r0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint64_t sc0_pre = 0ull;
    uint64_t sc1_pre = 0ull;
    bool has_prefetch = false;
    if (M > 0 && N > 0 && K > 0) {
        const int n_tiles = (N + TileN - 1) / TileN;
        const int k_tiles = (K + TileK - 1) / TileK;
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
                    const int first_n_start = static_cast<int>(unit_idx) * TileN;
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
                    w4a16_load_k128<IsMxFp4>(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, first_ks, ld_code, ld_scale, t4,
                        r0_pre, r1_pre, sc0_pre, sc1_pre);
                    has_prefetch = true;
                }
            }
        }
    }

    // Wait for prior kernel's activation writes before reading x, and release
    // dependents early so the next kernel's CTAs launch on freed SMs during our
    // Stream-K reduction/epilogue tail and prefetch their weights before waiting.
    w4a16_pdl_wait();
    w4a16_pdl_release();

    W4A16StoreEpilogue<ActT, kTileM, TileN> epilogue{out, w_gs, bias, N, w_groups, alpha};

    streamk_dense_drive<kTileM, TileN, TileK, kDefaultFanIn>(
        M, N, K, ws, sh.acc_smem,
        [&](const DenseUnit& unit, int k0, int k1, float* acc_smem) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int gn0 = unit.n_start + row0_local;
            const int gn1 = unit.n_start + row1_local;
            const bool r0_ok = (gn0 < N);
            const bool r1_ok = (gn1 < N);
            const uint8_t* wc_r0 = r0_ok ? (w_code + static_cast<int64_t>(gn0) * ld_code) : nullptr;
            const uint8_t* wc_r1 = r1_ok ? (w_code + static_cast<int64_t>(gn1) * ld_code) : nullptr;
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
                    w4a16_load_k128<IsMxFp4>(
                        wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks_start, ld_code, ld_scale, t4,
                        r0_cur, r1_cur, sc0_cur, sc1_cur);
                }

                #pragma unroll 1
                for (int ks = ks_start; ks < k1; ks += 2) {
                    uint4 r0_nxt, r1_nxt;
                    uint64_t sc0_nxt, sc1_nxt;
                    if (ks + 2 < k1) {
                        w4a16_load_k128<IsMxFp4>(
                            wc_r0, wc_r1, ws_r0, ws_r1, r0_ok, r1_ok, ks + 2, ld_code, ld_scale, t4,
                            r0_nxt, r1_nxt, sc0_nxt, sc1_nxt);
                    }

                    const int k_base = ks * TileK;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int src_lane = (g << 2) | s;
                        // Step 2*s (first 16 K-elements from lane s)
                        {
                            const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                            const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                            const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                            const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                            const int step = 2 * s;
                            const int sc_idx = IsMxFp4 ? s : step;
                            w4a16_mma_step<ActT, IsMxFp4>(
                                c, w00, w01, w10, w11,
                                static_cast<uint8_t>(sc0_cur >> (sc_idx * 8)),
                                static_cast<uint8_t>(sc1_cur >> (sc_idx * 8)),
                                xg, g_ok, k_base + step * 16, K, t4);
                        }
                        // Step 2*s + 1 (second 16 K-elements from lane s)
                        {
                            const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                            const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                            const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                            const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);
                            const int step = 2 * s + 1;
                            const int sc_idx = IsMxFp4 ? s : step;
                            w4a16_mma_step<ActT, IsMxFp4>(
                                c, w00, w01, w10, w11,
                                static_cast<uint8_t>(sc0_cur >> (sc_idx * 8)),
                                static_cast<uint8_t>(sc1_cur >> (sc_idx * 8)),
                                xg, g_ok, k_base + step * 16, K, t4);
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

            // Deterministically reduce k_warp=0 and k_warp=1 into acc_smem [8, 64] (row-major).
            const int m0 = 2 * t4;
            const int m1 = m0 + 1;
            if (k_warp == 0) {
                acc_smem[m0 * TileN + row0_local] = c[0];
                acc_smem[m1 * TileN + row0_local] = c[1];
                acc_smem[m0 * TileN + row1_local] = c[2];
                acc_smem[m1 * TileN + row1_local] = c[3];
            }
            __syncthreads();
            if (k_warp == 1) {
                acc_smem[m0 * TileN + row0_local] += c[0];
                acc_smem[m1 * TileN + row0_local] += c[1];
                acc_smem[m0 * TileN + row1_local] += c[2];
                acc_smem[m1 * TileN + row1_local] += c[3];
            }
        },
        epilogue);
}

}  // namespace arbi::streamk
