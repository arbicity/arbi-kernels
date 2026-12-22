// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// 1-Wave Stream-K Transposed FP16 Tensor Core (`mma.sync.aligned.m16n8k16`)
// Decode Ring for `fractional_q4` (INT4 weights with fractional FP16 zero-point),
// covering M = 2..16 (TileM = 8 for M = 2..8, TileM = 16 for M = 9..16) across
// Ampere/Ada (sm_80..sm_89), Hopper (sm_90), and Blackwell (sm_120a).
//
// Design (mirrors nvfp4_w4a16_dense_decode.cuh Path 2):
//   - 2 KiB (TileM=8) or 4 KiB (TileM=16) SMEM (`acc_smem` only) -> max SM occupancy.
//   - Zero K-loop `__syncthreads()`.
//   - Double-buffered L2::128B `uint4` weight loads directly from `pack_fractional_q4`
//     layout `[N_pad16/16, K/32, 16, 16]` (exact 128B cache-line coalescing per k32).
//   - Pre-PDL-wait cold-start weight prefetch.
//   - Exact 3-op in-register INT4 -> FP16 affine dequant (`__byte_perm` magic 0x6400,
//     `__hsub2`, `__hfma2`) with `(scale, offset * scale)` precomputed once per group.
//   - Self-resetting CUDAGraph-safe StreamkWorkspace (zero memset, zero spin-wait).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"
#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi::fq4_tc {

using arbi::streamk::DenseUnit;
using arbi::streamk::StreamkWorkspace;
using arbi::streamk::cta_start;
using arbi::streamk::kDefaultFanIn;
using arbi::streamk::streamk_dense_drive;

__device__ __forceinline__ uint4 fq4_ldg_u4_l2_128b(const uint4* ptr)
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

__device__ __forceinline__ uint32_t fq4_bf16x2_to_f16x2(uint32_t bf2_bits)
{
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
    const float2 f2 = __bfloat1622float2(b2);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Convert 2 unsigned 4-bit integers (in low nibbles of bytes 0..1 of `pair_u16`)
// to exact FP16 `(q + offset) * scale = q * scale + (offset * scale)` in 3 ALU ops.
__device__ __forceinline__ uint32_t fq4_lo_u4x2_to_f16x2(
    uint32_t pair_u16, __half2 sc_h2, __half2 os_h2)
{
    constexpr uint32_t kMagic1024 = 0x64006400u;
    const uint32_t lo_nibs = pair_u16 & 0x0F0Fu;
    const uint32_t q_magic = __byte_perm(lo_nibs, 0x00006400u, 0x5150u);
    const __half2 h_q = __hsub2(
        *reinterpret_cast<const __half2*>(&q_magic),
        *reinterpret_cast<const __half2*>(&kMagic1024));
    const __half2 h_w = __hfma2(h_q, sc_h2, os_h2);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Same for high nibbles of bytes 0..1 of `pair_u16`.
__device__ __forceinline__ uint32_t fq4_hi_u4x2_to_f16x2(
    uint32_t pair_u16, __half2 sc_h2, __half2 os_h2)
{
    constexpr uint32_t kMagic1024 = 0x64006400u;
    const uint32_t hi_nibs = (pair_u16 >> 4) & 0x0F0Fu;
    const uint32_t q_magic = __byte_perm(hi_nibs, 0x00006400u, 0x5150u);
    const __half2 h_q = __hsub2(
        *reinterpret_cast<const __half2*>(&q_magic),
        *reinterpret_cast<const __half2*>(&kMagic1024));
    const __half2 h_w = __hfma2(h_q, sc_h2, os_h2);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void fq4_mma_m16n8k16_f16(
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

template <typename OutT, int TileM, int TileN>
struct Fq4StoreEpilogue {
    OutT* out = nullptr;
    int N = 0;

    __device__ __forceinline__ void operator()(
        const DenseUnit& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int num_threads = static_cast<int>(blockDim.x);
        const int m_valid = unit.m_end - unit.m_start;
        const int n_valid = unit.n_end - unit.n_start;
        if (m_valid <= 0 || n_valid <= 0) return;

        const int total = m_valid * n_valid;
        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const float v = acc_smem[r * TileN + c];
            const int64_t out_off = static_cast<int64_t>(unit.m_start + r) * N + (unit.n_start + c);
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[out_off] = __float2bfloat16_rn(v);
            } else {
                out[out_off] = __float2half_rn(v);
            }
        }
    }
};

template <int TileM>
struct alignas(16) Fq4DecodeTcShared {
    alignas(16) float acc_smem[TileM * 64];  // 2 KiB (TileM=8) or 4 KiB (TileM=16)
};

template <bool HasZp>
__device__ __forceinline__ void fq4_load_so_pair(
    const half2* __restrict__ w_so,
    const __half* __restrict__ w_zp,
    int g_idx,
    int N_pad16,
    int gn0,
    int gn1,
    bool r0_ok,
    bool r1_ok,
    __half2& sc0_h2,
    __half2& os0_h2,
    __half2& sc1_h2,
    __half2& os1_h2)
{
    const half2* grp_base = w_so + static_cast<int64_t>(g_idx) * N_pad16;
    const __half* zp_base = HasZp ? (w_zp + static_cast<int64_t>(g_idx) * N_pad16) : nullptr;
    if (r0_ok) {
        const __half2 so0 = __ldg(grp_base + gn0);
        sc0_h2 = __half2half2(so0.x);
        const __half off0 = HasZp ? __hneg(__ldg(zp_base + gn0)) : so0.y;
        os0_h2 = __hmul2(__half2half2(off0), sc0_h2);
    } else {
        sc0_h2 = __float2half2_rn(0.0f);
        os0_h2 = __float2half2_rn(0.0f);
    }
    if (r1_ok) {
        const __half2 so1 = __ldg(grp_base + gn1);
        sc1_h2 = __half2half2(so1.x);
        const __half off1 = HasZp ? __hneg(__ldg(zp_base + gn1)) : so1.y;
        os1_h2 = __hmul2(__half2half2(off1), sc1_h2);
    } else {
        sc1_h2 = __float2half2_rn(0.0f);
        os1_h2 = __float2half2_rn(0.0f);
    }
}

template <typename ActT, int kNT>
__device__ __forceinline__ void fq4_issue_mma_tiles(
    float (&c)[kNT][4],
    const uint32_t (&a_frag)[4],
    const ActT* const (&xg)[kNT],
    const bool (&g_ok)[kNT],
    int k_off,
    int K,
    int t4)
{
    const int x_col = k_off + 2 * t4;
    const bool k_ok = (x_col < K);
    #pragma unroll
    for (int t = 0; t < kNT; ++t) {
        const bool x_ok = g_ok[t] && k_ok;
        uint32_t b0 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg[t] + x_col)) : 0u;
        uint32_t b1 = x_ok ? __ldg(reinterpret_cast<const uint32_t*>(xg[t] + x_col + 8)) : 0u;
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            if (x_ok) {
                b0 = fq4_bf16x2_to_f16x2(b0);
                b1 = fq4_bf16x2_to_f16x2(b1);
            }
        }
        fq4_mma_m16n8k16_f16(c[t], a_frag, b0, b1);
    }
}

template <int GroupSize, typename ActT, typename OutT, int TileM, bool HasZp = false>
__global__ __launch_bounds__(256, 2) void fractional_q4_decode_tc_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const half2* __restrict__ w_so,
    const __half* __restrict__ w_zp,
    OutT* __restrict__ out,
    int M,
    int N,
    int K,
    int N_pad16,
    StreamkWorkspace ws)
{
    static_assert(GroupSize == 32 || GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
    static_assert(TileM == 8 || TileM == 16);
    constexpr int kTileN = 64;
    constexpr int kTileK = 128;
    constexpr int kNT = TileM / 8;

    extern __shared__ __align__(16) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<Fq4DecodeTcShared<TileM>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_warp = warp & 3;   // 0..3: 16 N-rows each (4 x 16 = 64)
    const int k_warp = warp >> 2;  // 0..1: 2-way in-CTA K-parallelism
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int t4 = lane & 3;       // 0..3
    const int row0_local = n_warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int num_k32 = K >> 5;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(w_packed);

    bool g_ok[kNT];
    const ActT* xg[kNT];
    #pragma unroll
    for (int t = 0; t < kNT; ++t) {
        const int r = t * 8 + g;
        g_ok[t] = (r < M);
        xg[t] = g_ok[t] ? (x + static_cast<int64_t>(r) * K) : nullptr;
    }

    // Pre-PDL-wait cold-start weight prefetch for this CTA's first Stream-K unit.
    uint4 r0_pre = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_pre = make_uint4(0u, 0u, 0u, 0u);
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
                    const int n_blk = (first_n_start >> 4) + n_warp;
                    const int64_t blk_base =
                        (static_cast<int64_t>(n_blk) * num_k32 + first_ks * 4 + t4) * 16;
                    if (gn0 < N_pad16) r0_pre = fq4_ldg_u4_l2_128b(wp_u4 + blk_base + g);
                    if (gn1 < N_pad16) r1_pre = fq4_ldg_u4_l2_128b(wp_u4 + blk_base + g + 8);
                    has_prefetch = true;
                }
            }
        }
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    Fq4StoreEpilogue<OutT, TileM, kTileN> epilogue{out, N};
    const int sh_pair = (t4 & 1) * 16;
    const bool pick_hi_word = (t4 & 2) != 0;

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
            const bool r0_ok = (gn0 < N_pad16);
            const bool r1_ok = (gn1 < N_pad16);
            const int n_blk = (unit.n_start >> 4) + n_warp;
            const uint4* wp_strip = wp_u4 + static_cast<int64_t>(n_blk) * num_k32 * 16;

            const int ks_start = k0 + k_warp;
            if (ks_start < k1) {
                uint4 r0_cur, r1_cur;
                if (has_prefetch) {
                    r0_cur = r0_pre;
                    r1_cur = r1_pre;
                    has_prefetch = false;
                } else {
                    const int64_t off = static_cast<int64_t>(ks_start * 4 + t4) * 16;
                    r0_cur = r0_ok ? fq4_ldg_u4_l2_128b(wp_strip + off + g)
                                   : make_uint4(0u, 0u, 0u, 0u);
                    r1_cur = r1_ok ? fq4_ldg_u4_l2_128b(wp_strip + off + g + 8)
                                   : make_uint4(0u, 0u, 0u, 0u);
                }

                #pragma unroll 1
                for (int ks = ks_start; ks < k1; ks += 2) {
                    uint4 r0_nxt, r1_nxt;
                    if (ks + 2 < k1) {
                        const int64_t off_nxt = static_cast<int64_t>((ks + 2) * 4 + t4) * 16;
                        r0_nxt = r0_ok ? fq4_ldg_u4_l2_128b(wp_strip + off_nxt + g)
                                       : make_uint4(0u, 0u, 0u, 0u);
                        r1_nxt = r1_ok ? fq4_ldg_u4_l2_128b(wp_strip + off_nxt + g + 8)
                                       : make_uint4(0u, 0u, 0u, 0u);
                    }

                    __half2 sc0_h2, os0_h2, sc1_h2, os1_h2;
                    if constexpr (GroupSize >= 128) {
                        const int g_idx = (GroupSize == 256) ? (ks >> 1) : ks;
                        fq4_load_so_pair<HasZp>(
                            w_so, w_zp, g_idx, N_pad16, gn0, gn1, r0_ok, r1_ok,
                            sc0_h2, os0_h2, sc1_h2, os1_h2);
                    }

                    const int k_base = ks * kTileK;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if constexpr (GroupSize == 64) {
                            if (s == 0 || s == 2) {
                                const int g_idx = ks * 2 + (s >> 1);
                                fq4_load_so_pair<HasZp>(
                                    w_so, w_zp, g_idx, N_pad16, gn0, gn1, r0_ok, r1_ok,
                                    sc0_h2, os0_h2, sc1_h2, os1_h2);
                            }
                        } else if constexpr (GroupSize == 32) {
                            const int g_idx = ks * 4 + s;
                            fq4_load_so_pair<HasZp>(
                                w_so, w_zp, g_idx, N_pad16, gn0, gn1, r0_ok, r1_ok,
                                sc0_h2, os0_h2, sc1_h2, os1_h2);
                        }

                        const int src_lane = (g << 2) | s;
                        const uint32_t w0_x = __shfl_sync(0xFFFFFFFFu, r0_cur.x, src_lane);
                        const uint32_t w0_y = __shfl_sync(0xFFFFFFFFu, r0_cur.y, src_lane);
                        const uint32_t w0_z = __shfl_sync(0xFFFFFFFFu, r0_cur.z, src_lane);
                        const uint32_t w0_w = __shfl_sync(0xFFFFFFFFu, r0_cur.w, src_lane);
                        const uint32_t w1_x = __shfl_sync(0xFFFFFFFFu, r1_cur.x, src_lane);
                        const uint32_t w1_y = __shfl_sync(0xFFFFFFFFu, r1_cur.y, src_lane);
                        const uint32_t w1_z = __shfl_sync(0xFFFFFFFFu, r1_cur.z, src_lane);
                        const uint32_t w1_w = __shfl_sync(0xFFFFFFFFu, r1_cur.w, src_lane);

                        const uint32_t p00 = (pick_hi_word ? w0_y : w0_x) >> sh_pair;
                        const uint32_t p01 = (pick_hi_word ? w0_w : w0_z) >> sh_pair;
                        const uint32_t p10 = (pick_hi_word ? w1_y : w1_x) >> sh_pair;
                        const uint32_t p11 = (pick_hi_word ? w1_w : w1_z) >> sh_pair;

                        // Low nibbles: k_in_32 = 0..15
                        {
                            uint32_t a_frag[4];
                            a_frag[0] = fq4_lo_u4x2_to_f16x2(p00, sc0_h2, os0_h2);
                            a_frag[1] = fq4_lo_u4x2_to_f16x2(p10, sc1_h2, os1_h2);
                            a_frag[2] = fq4_lo_u4x2_to_f16x2(p01, sc0_h2, os0_h2);
                            a_frag[3] = fq4_lo_u4x2_to_f16x2(p11, sc1_h2, os1_h2);
                            fq4_issue_mma_tiles<ActT, kNT>(
                                c, a_frag, xg, g_ok, k_base + s * 32, K, t4);
                        }
                        // High nibbles: k_in_32 = 16..31
                        {
                            uint32_t a_frag[4];
                            a_frag[0] = fq4_hi_u4x2_to_f16x2(p00, sc0_h2, os0_h2);
                            a_frag[1] = fq4_hi_u4x2_to_f16x2(p10, sc1_h2, os1_h2);
                            a_frag[2] = fq4_hi_u4x2_to_f16x2(p01, sc0_h2, os0_h2);
                            a_frag[3] = fq4_hi_u4x2_to_f16x2(p11, sc1_h2, os1_h2);
                            fq4_issue_mma_tiles<ActT, kNT>(
                                c, a_frag, xg, g_ok, k_base + s * 32 + 16, K, t4);
                        }
                    }

                    if (ks + 2 < k1) {
                        r0_cur = r0_nxt;
                        r1_cur = r1_nxt;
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

}  // namespace arbi::fq4_tc
