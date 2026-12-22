// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// High-Throughput AWQ/GPTQ INT4 W4A16 Dense Decode Ring (M = 1..16, G in {32, 64, 128, 256},
// symmetric & asymmetric zero-points, BF16 & FP16).
//
// Packed weight layout `w_ring`: int32 [N_pad16 / 16, K / 64, 32, 4] (uint4 per lane).
// For each (n_blk, k64_blk, lane) where g = lane >> 2 (0..7), t4 = lane & 3 (0..3),
// word s in 0..3 covers k_base = k64_blk * 64 + s * 16 and packs 8 nibbles in exact
// `lop3` + `m16n8k16` MMA fragment order:
//   bits  0..3,  16..19 -> row g,   k_base + 2*t4,     k_base + 2*t4 + 1  (a[0])
//   bits  4..7,  20..23 -> row g,   k_base + 2*t4 + 8, k_base + 2*t4 + 9  (a[2])
//   bits  8..11, 24..27 -> row g+8, k_base + 2*t4,     k_base + 2*t4 + 1  (a[1])
//   bits 12..15, 28..31 -> row g+8, k_base + 2*t4 + 8, k_base + 2*t4 + 9  (a[3])
//
// Two specialized CUDAGraph-safe paths sharing the exact same packed weight buffer (0% extra VRAM):
//   1. M == 1 (`int4_ring_w4a16_m1_kernel`):
//      Zero-sync, zero-atomic, zero-workspace persistent W4A16 GEMV with SMEM x staging,
//      precomputed per-k16 xsum, 512B coalesced double-buffered `uint4` loads, and 1-op `lop3`
//      nibble unpack.
//   2. M == 2..16 (`int4_ring_w4a16_tc_kernel`):
//      1-Wave Stream-K Transposed `m16n8k16` (native BF16 or FP16 MMA) ring with 512B coalesced
//      double-buffered `uint4` loads, ZERO `__shfl_sync` in the K-loop, ZERO BF16->FP16
//      activation conversions, 1-op `lop3` nibble unpack, and 4 warps/CTA (zero epilogue sync).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/pdl.cuh"
#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi::int4_ring {

using arbi::streamk::DenseUnit;
using arbi::streamk::StreamkWorkspace;
using arbi::streamk::kDefaultFanIn;
using arbi::streamk::streamk_dense_drive;

__device__ __forceinline__ uint4 ring_ldg_u4_l2_128b(const uint4* ptr)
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

__device__ __forceinline__ uint32_t ring_lop3_and_or(uint32_t a, uint32_t mask, uint32_t magic)
{
    uint32_t out;
    // (a & mask) | magic : (0xF0 & 0xCC) | 0xAA = 0xEA
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(a), "r"(mask), "r"(magic));
    return out;
}

template <typename ActT>
__device__ __forceinline__ uint32_t ring_u4x2_to_act2(
    uint32_t shifted_w, uint32_t sc_bits, uint32_t os_bits)
{
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        constexpr uint32_t kMagic128 = 0x43004300u;
        const uint32_t q_magic = ring_lop3_and_or(shifted_w, 0x000F000Fu, kMagic128);
        const __nv_bfloat162 h_q = __hsub2(
            *reinterpret_cast<const __nv_bfloat162*>(&q_magic),
            *reinterpret_cast<const __nv_bfloat162*>(&kMagic128));
        const __nv_bfloat162 h_w = __hfma2(
            h_q,
            *reinterpret_cast<const __nv_bfloat162*>(&sc_bits),
            *reinterpret_cast<const __nv_bfloat162*>(&os_bits));
        return *reinterpret_cast<const uint32_t*>(&h_w);
#else
        (void)shifted_w;
        (void)sc_bits;
        (void)os_bits;
        return 0u;
#endif
    } else {
        constexpr uint32_t kMagic1024 = 0x64006400u;
        const uint32_t q_magic = ring_lop3_and_or(shifted_w, 0x000F000Fu, kMagic1024);
        const __half2 h_q = __hsub2(
            *reinterpret_cast<const __half2*>(&q_magic),
            *reinterpret_cast<const __half2*>(&kMagic1024));
        const __half2 h_w = __hfma2(
            h_q,
            *reinterpret_cast<const __half2*>(&sc_bits),
            *reinterpret_cast<const __half2*>(&os_bits));
        return *reinterpret_cast<const uint32_t*>(&h_w);
    }
}

__device__ __forceinline__ __half2 ring_u4x2_to_s4_f16x2(uint32_t shifted_w)
{
    constexpr uint32_t kMagic1024 = 0x64006400u;
    constexpr uint32_t kMagic1032 = 0x64086408u;
    const uint32_t q_magic = ring_lop3_and_or(shifted_w, 0x000F000Fu, kMagic1024);
    return __hsub2(
        *reinterpret_cast<const __half2*>(&q_magic),
        *reinterpret_cast<const __half2*>(&kMagic1032));
}

template <typename ActT>
__device__ __forceinline__ void ring_mma_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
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
// Path 1: M = 1..2 Zero-Sync Persistent W4A16 GEMV on MMA-Interleaved Ring Layout
// ---------------------------------------------------------------------------
template <int GroupSize, typename ActT, typename OutT, int Rows>
__global__ __launch_bounds__(128, 4) void int4_ring_w4a16_m1_kernel(
    const ActT* __restrict__ x,
    const int32_t* __restrict__ w_ring,
    const half2* __restrict__ w_so,
    OutT* __restrict__ out,
    int N,
    int K,
    int N_pad16)
{
    static_assert(GroupSize == 32 || GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
    static_assert(Rows == 1 || Rows == 2);
    constexpr int kWarps = 4;
    constexpr int kBlockThreads = kWarps * 32;

    extern __shared__ __align__(16) uint8_t smem[];
    __half2* s_xh2 = reinterpret_cast<__half2*>(smem);
    __shared__ float s_acc[kWarps][Rows][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7 -> rows g and g+8
    const int t4 = lane & 3;   // 0..3 -> k pairs (2*t4, 2*t4+1) and (2*t4+8, 2*t4+9)
    const int num_k64 = K >> 6;
    const int num_n_blks = N_pad16 >> 4;
    const int cta = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    if (cta >= num_n_blks) return;

    const int k2 = K >> 1;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(w_ring);

    // Pre-PDL-wait cold-start prefetch of the first n_blk's first uint4 chunk.
    uint4 w_pre = make_uint4(0u, 0u, 0u, 0u);
    bool has_pre = false;
    if (warp < num_k64) {
        const int64_t off0 = (static_cast<int64_t>(cta) * num_k64 + warp) * 32 + lane;
        w_pre = ring_ldg_u4_l2_128b(wp_u4 + off0);
        has_pre = true;
    }

    arbi_pdl_wait();
    arbi_pdl_release();

    // Stage x [Rows, K] into SMEM as FP16 once per CTA.
    if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x);
        const int total_k2 = Rows * k2;
        for (int i = tid; i < total_k2; i += kBlockThreads) {
            const float2 f = __bfloat1622float2(x_bf2[i]);
            s_xh2[i] = __floats2half2_rn(f.x, f.y);
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        uint4* s_u4 = reinterpret_cast<uint4*>(smem);
        const int total_k8 = Rows * (K >> 3);
        for (int i = tid; i < total_k8; i += kBlockThreads) {
            s_u4[i] = x_u4[i];
        }
    }
    __syncthreads();

    for (int n_blk = cta; n_blk < num_n_blks; n_blk += grid) {
        const int gn0 = n_blk * 16 + g;
        const int gn1 = gn0 + 8;
        const uint4* wp_strip = wp_u4 + static_cast<int64_t>(n_blk) * num_k64 * 32;
        float acc0[Rows];
        float acc1[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        if (warp < num_k64) {
            uint4 w_cur;
            if (has_pre) {
                w_cur = w_pre;
                has_pre = false;
            } else {
                w_cur = ring_ldg_u4_l2_128b(wp_strip + static_cast<int64_t>(warp) * 32 + lane);
            }

            #pragma unroll 1
            for (int kb = warp; kb < num_k64; kb += kWarps) {
                uint4 w_nxt;
                const int kb_nxt = kb + kWarps;
                if (kb_nxt < num_k64) {
                    w_nxt = ring_ldg_u4_l2_128b(
                        wp_strip + static_cast<int64_t>(kb_nxt) * 32 + lane);
                }

                const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                const int k_base = kb * 64;

                if constexpr (GroupSize >= 64) {
                    constexpr int kShift = (GroupSize == 64) ? 0 : (GroupSize == 128) ? 1 : 2;
                    const int g_idx = kb >> kShift;
                    const half2* grp = w_so + static_cast<int64_t>(g_idx) * N_pad16;
                    const __half2 so0 = __ldg(grp + gn0);
                    const __half2 so1 = __ldg(grp + gn1);
                    const float sc0 = __half2float(so0.x);
                    const float off0 = __half2float(so0.y) + 8.0f;
                    const float sc1 = __half2float(so1.x);
                    const float off1 = __half2float(so1.y) + 8.0f;

                    __half2 d0[Rows], d1[Rows], xs[Rows];
                    #pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        d0[r] = __float2half2_rn(0.0f);
                        d1[r] = __float2half2_rn(0.0f);
                        xs[r] = __float2half2_rn(0.0f);
                    }
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t w = words[s];
                        const __half2 q00 = ring_u4x2_to_s4_f16x2(w);
                        const __half2 q01 = ring_u4x2_to_s4_f16x2(w >> 4);
                        const __half2 q10 = ring_u4x2_to_s4_f16x2(w >> 8);
                        const __half2 q11 = ring_u4x2_to_s4_f16x2(w >> 12);
                        const int x_idx = (k_base + s * 16) >> 1;
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            const __half2 x0 = s_xh2[r * k2 + x_idx + t4];
                            const __half2 x1 = s_xh2[r * k2 + x_idx + t4 + 4];
                            xs[r] = __hadd2(xs[r], __hadd2(x0, x1));
                            d0[r] = __hfma2(q00, x0, d0[r]);
                            d0[r] = __hfma2(q01, x1, d0[r]);
                            d1[r] = __hfma2(q10, x0, d1[r]);
                            d1[r] = __hfma2(q11, x1, d1[r]);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const float2 f0 = __half22float2(d0[r]);
                        const float2 f1 = __half22float2(d1[r]);
                        const float2 fx = __half22float2(xs[r]);
                        const float xsum = fx.x + fx.y;
                        acc0[r] = fmaf(fmaf(off0, xsum, f0.x + f0.y), sc0, acc0[r]);
                        acc1[r] = fmaf(fmaf(off1, xsum, f1.x + f1.y), sc1, acc1[r]);
                    }
                } else {
                    #pragma unroll
                    for (int half_g = 0; half_g < 2; ++half_g) {
                        const int g_idx = kb * 2 + half_g;
                        const half2* grp = w_so + static_cast<int64_t>(g_idx) * N_pad16;
                        const __half2 so0 = __ldg(grp + gn0);
                        const __half2 so1 = __ldg(grp + gn1);
                        const float sc0 = __half2float(so0.x);
                        const float off0 = __half2float(so0.y) + 8.0f;
                        const float sc1 = __half2float(so1.x);
                        const float off1 = __half2float(so1.y) + 8.0f;

                        __half2 d0[Rows], d1[Rows], xs[Rows];
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            d0[r] = __float2half2_rn(0.0f);
                            d1[r] = __float2half2_rn(0.0f);
                            xs[r] = __float2half2_rn(0.0f);
                        }
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int s = half_g * 2 + j;
                            const uint32_t w = words[s];
                            const __half2 q00 = ring_u4x2_to_s4_f16x2(w);
                            const __half2 q01 = ring_u4x2_to_s4_f16x2(w >> 4);
                            const __half2 q10 = ring_u4x2_to_s4_f16x2(w >> 8);
                            const __half2 q11 = ring_u4x2_to_s4_f16x2(w >> 12);
                            const int x_idx = (k_base + s * 16) >> 1;
                            #pragma unroll
                            for (int r = 0; r < Rows; ++r) {
                                const __half2 x0 = s_xh2[r * k2 + x_idx + t4];
                                const __half2 x1 = s_xh2[r * k2 + x_idx + t4 + 4];
                                xs[r] = __hadd2(xs[r], __hadd2(x0, x1));
                                d0[r] = __hfma2(q00, x0, d0[r]);
                                d0[r] = __hfma2(q01, x1, d0[r]);
                                d1[r] = __hfma2(q10, x0, d1[r]);
                                d1[r] = __hfma2(q11, x1, d1[r]);
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            const float2 f0 = __half22float2(d0[r]);
                            const float2 f1 = __half22float2(d1[r]);
                            const float2 fx = __half22float2(xs[r]);
                            const float xsum = fx.x + fx.y;
                            acc0[r] = fmaf(fmaf(off0, xsum, f0.x + f0.y), sc0, acc0[r]);
                            acc1[r] = fmaf(fmaf(off1, xsum, f1.x + f1.y), sc1, acc1[r]);
                        }
                    }
                }

                if (kb_nxt < num_k64) {
                    w_cur = w_nxt;
                }
            }
        }

        // Reduce across t4 = 0..3 within each 4-lane group.
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc0[r] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r], 1);
            acc0[r] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r], 2);
            acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], 1);
            acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], 2);
            if (t4 == 0) {
                s_acc[warp][r][g] = acc0[r];
                s_acc[warp][r][g + 8] = acc1[r];
            }
        }
        __syncthreads();

        if (tid < 16) {
            const int out_col = n_blk * 16 + tid;
            if (out_col < N) {
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const float v = s_acc[0][r][tid] + s_acc[1][r][tid] + s_acc[2][r][tid] +
                                    s_acc[3][r][tid];
                    const int64_t off = static_cast<int64_t>(r) * N + out_col;
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        out[off] = __float2bfloat16_rn(v);
                    } else {
                        out[off] = __float2half_rn(v);
                    }
                }
            }
        }
        if (n_blk + grid < num_n_blks) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: M = 2..16 1-Wave Stream-K Transposed `m16n8k16` Ring (0 shfl, uint4 loads)
// ---------------------------------------------------------------------------
template <typename OutT, int TileM, int TileN>
struct RingStoreEpilogue {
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

__device__ __forceinline__ void ring_cp_async16_z(
    void* smem_dst, const void* gmem_src, bool pred)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(dst_u32), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) =
        pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void ring_cp_async_commit()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ring_cp_async_wait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

template <int TileM>
union alignas(16) Int4RingTcShared {
    // 2-stage double-buffered s_x: 136 elems (272B, 16B-aligned) per row -> stride 68 u32s ->
    // 68 % 32 == 4 -> (g*4 + t4) is a bijection onto SMEM banks 0..31 (0 bank conflicts).
    alignas(16) uint16_t s_x[2][TileM][136];
    alignas(16) float acc_smem[TileM * 64];  // 2 KiB (TileM=8) or 4 KiB (TileM=16)
};

template <typename ActT>
__device__ __forceinline__ void ring_load_so_pair(
    const half2* __restrict__ w_so,
    int g_idx,
    int N_pad16,
    int gn0,
    int gn1,
    bool r0_ok,
    bool r1_ok,
    uint32_t& sc0_bits,
    uint32_t& os0_bits,
    uint32_t& sc1_bits,
    uint32_t& os1_bits)
{
    const half2* grp = w_so + static_cast<int64_t>(g_idx) * N_pad16;
    auto pack_one = [&](int gn, bool ok, uint32_t& sc_out, uint32_t& os_out) {
        if (!ok) {
            sc_out = 0u;
            os_out = 0u;
            return;
        }
        const __half2 so = __ldg(grp + gn);
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            const float sc_f = __half2float(so.x);
            const float off_f = __half2float(so.y);
            const __nv_bfloat162 sc2 = __bfloat162bfloat162(__float2bfloat16_rn(sc_f));
            const __nv_bfloat162 os2 = __bfloat162bfloat162(__float2bfloat16_rn(off_f * sc_f));
            sc_out = *reinterpret_cast<const uint32_t*>(&sc2);
            os_out = *reinterpret_cast<const uint32_t*>(&os2);
        } else {
            const __half2 sc2 = __half2half2(so.x);
            const __half2 os2 = __hmul2(__half2half2(so.y), sc2);
            sc_out = *reinterpret_cast<const uint32_t*>(&sc2);
            os_out = *reinterpret_cast<const uint32_t*>(&os2);
        }
    };
    pack_one(gn0, r0_ok, sc0_bits, os0_bits);
    pack_one(gn1, r1_ok, sc1_bits, os1_bits);
}

template <typename ActT, int TileM, int kNT>
__device__ __forceinline__ void ring_issue_mma_word_smem(
    float (&c)[kNT][4],
    uint32_t w,
    uint32_t sc0_bits,
    uint32_t os0_bits,
    uint32_t sc1_bits,
    uint32_t os1_bits,
    const uint16_t (&s_x)[TileM][136],
    int k_in_128,
    int g,
    int t4)
{
    uint32_t a_frag[4];
    a_frag[0] = ring_u4x2_to_act2<ActT>(w, sc0_bits, os0_bits);
    a_frag[1] = ring_u4x2_to_act2<ActT>(w >> 8, sc1_bits, os1_bits);
    a_frag[2] = ring_u4x2_to_act2<ActT>(w >> 4, sc0_bits, os0_bits);
    a_frag[3] = ring_u4x2_to_act2<ActT>(w >> 12, sc1_bits, os1_bits);

    const int col_u32 = (k_in_128 >> 1) + t4;
    #pragma unroll
    for (int t = 0; t < kNT; ++t) {
        const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_x[t * 8 + g]);
        const uint32_t b0 = row_u32[col_u32];
        const uint32_t b1 = row_u32[col_u32 + 4];
        ring_mma_m16n8k16<ActT>(c[t], a_frag, b0, b1);
    }
}

template <int GroupSize, typename ActT, typename OutT, int TileM>
__global__ __launch_bounds__(128, 4) void int4_ring_w4a16_tc_kernel(
    const ActT* __restrict__ x,
    const int32_t* __restrict__ w_ring,
    const half2* __restrict__ w_so,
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
    auto& sh = *reinterpret_cast<Int4RingTcShared<TileM>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;   // 0..3: 16 N-rows each (4 x 16 = 64)
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int t4 = lane & 3;       // 0..3
    const int row0_local = n_warp * 16 + g;
    const int row1_local = row0_local + 8;
    const int num_k64 = K >> 6;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(w_ring);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int k_u4 = K >> 3;

    const int x_load_c = tid & 15;   // 0..15 (16 uint4s = 128 elems)
    const int x_load_r0 = tid >> 4;  // 0..7

    auto stage_x_async = [&](int stage, int ks) {
        const int k_u4_off = ks * 16 + x_load_c;
        ring_cp_async16_z(
            reinterpret_cast<uint4*>(sh.s_x[stage][x_load_r0]) + x_load_c,
            x_u4 + static_cast<int64_t>(x_load_r0) * k_u4 + k_u4_off,
            x_load_r0 < M);
        if constexpr (TileM == 16) {
            const int r1 = x_load_r0 + 8;
            ring_cp_async16_z(
                reinterpret_cast<uint4*>(sh.s_x[stage][r1]) + x_load_c,
                x_u4 + static_cast<int64_t>(r1) * k_u4 + k_u4_off,
                r1 < M);
        }
        ring_cp_async_commit();
    };

    arbi_pdl_wait();
    arbi_pdl_release();

    RingStoreEpilogue<OutT, TileM, kTileN> epilogue{out, N};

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
            const bool blk_ok = r0_ok || r1_ok;
            const int n_blk = (unit.n_start >> 4) + n_warp;
            const uint4* wp_strip = wp_u4 + static_cast<int64_t>(n_blk) * num_k64 * 32;

            if (k0 < k1) {
                stage_x_async(0, k0);
                uint4 w0_cur = blk_ok
                                   ? ring_ldg_u4_l2_128b(
                                         wp_strip + static_cast<int64_t>(k0 * 2) * 32 + lane)
                                   : make_uint4(0u, 0u, 0u, 0u);
                ring_cp_async_wait<0>();
                __syncthreads();

                uint32_t sc0_bits = 0u, os0_bits = 0u, sc1_bits = 0u, os1_bits = 0u;
                int cur_g = -1;

                #pragma unroll 1
                for (int ks = k0; ks < k1; ++ks) {
                    const int stage = (ks - k0) & 1;
                    const int next_stage = stage ^ 1;
                    if (ks + 1 < k1) {
                        stage_x_async(next_stage, ks + 1);
                    }

                    uint4 w1_cur = blk_ok
                                       ? ring_ldg_u4_l2_128b(
                                             wp_strip + static_cast<int64_t>(ks * 2 + 1) * 32 + lane)
                                       : make_uint4(0u, 0u, 0u, 0u);

                    if constexpr (GroupSize >= 128) {
                        const int g_idx = (GroupSize == 256) ? (ks >> 1) : ks;
                        if (g_idx != cur_g) {
                            cur_g = g_idx;
                            ring_load_so_pair<ActT>(
                                w_so, g_idx, N_pad16, gn0, gn1, r0_ok, r1_ok,
                                sc0_bits, os0_bits, sc1_bits, os1_bits);
                        }
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.x, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 0, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.y, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 16, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.z, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 32, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.w, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 48, g, t4);

                        if (ks + 1 < k1) {
                            w0_cur = blk_ok
                                         ? ring_ldg_u4_l2_128b(
                                               wp_strip + static_cast<int64_t>((ks + 1) * 2) * 32 + lane)
                                         : make_uint4(0u, 0u, 0u, 0u);
                        }

                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.x, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 64, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.y, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 80, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.z, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 96, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.w, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 112, g, t4);
                    } else if constexpr (GroupSize == 64) {
                        ring_load_so_pair<ActT>(
                            w_so, ks * 2, N_pad16, gn0, gn1, r0_ok, r1_ok,
                            sc0_bits, os0_bits, sc1_bits, os1_bits);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.x, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 0, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.y, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 16, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.z, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 32, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w0_cur.w, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 48, g, t4);

                        if (ks + 1 < k1) {
                            w0_cur = blk_ok
                                         ? ring_ldg_u4_l2_128b(
                                               wp_strip + static_cast<int64_t>((ks + 1) * 2) * 32 + lane)
                                         : make_uint4(0u, 0u, 0u, 0u);
                        }

                        ring_load_so_pair<ActT>(
                            w_so, ks * 2 + 1, N_pad16, gn0, gn1, r0_ok, r1_ok,
                            sc0_bits, os0_bits, sc1_bits, os1_bits);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.x, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 64, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.y, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 80, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.z, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 96, g, t4);
                        ring_issue_mma_word_smem<ActT, TileM, kNT>(
                            c, w1_cur.w, sc0_bits, os0_bits, sc1_bits, os1_bits, sh.s_x[stage], 112, g, t4);
                    } else {
                        const uint32_t ws_arr[8] = {
                            w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w,
                            w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w};
                        if (ks + 1 < k1) {
                            w0_cur = blk_ok
                                         ? ring_ldg_u4_l2_128b(
                                               wp_strip + static_cast<int64_t>((ks + 1) * 2) * 32 + lane)
                                         : make_uint4(0u, 0u, 0u, 0u);
                        }
                        #pragma unroll
                        for (int sg = 0; sg < 4; ++sg) {
                            ring_load_so_pair<ActT>(
                                w_so, ks * 4 + sg, N_pad16, gn0, gn1, r0_ok, r1_ok,
                                sc0_bits, os0_bits, sc1_bits, os1_bits);
                            ring_issue_mma_word_smem<ActT, TileM, kNT>(
                                c, ws_arr[sg * 2], sc0_bits, os0_bits, sc1_bits, os1_bits,
                                sh.s_x[stage], sg * 32, g, t4);
                            ring_issue_mma_word_smem<ActT, TileM, kNT>(
                                c, ws_arr[sg * 2 + 1], sc0_bits, os0_bits, sc1_bits, os1_bits,
                                sh.s_x[stage], sg * 32 + 16, g, t4);
                        }
                    }

                    if (ks + 1 < k1) {
                        ring_cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            }

            // Ensure all warps finish reading s_x before writing acc_smem (union).
            __syncthreads();
            #pragma unroll
            for (int t = 0; t < kNT; ++t) {
                const int m0 = t * 8 + 2 * t4;
                const int m1 = m0 + 1;
                acc_smem[m0 * kTileN + row0_local] = c[t][0];
                acc_smem[m1 * kTileN + row0_local] = c[t][1];
                acc_smem[m0 * kTileN + row1_local] = c[t][2];
                acc_smem[m1 * kTileN + row1_local] = c[t][3];
            }
        },
        epilogue);
}

}  // namespace arbi::int4_ring
