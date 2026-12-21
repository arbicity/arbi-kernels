// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Generalized W4A8 INT8 Tensor Core Prefill GEMM for fractional_q4:
//   W[n, k] = (q_u4[n, k] + offset[n, k // G]) * scale[n, k // G],  G in {32, 64, 128, 256}
//   q_s = q_u4 - 8  (signed int8 in [-8..+7]),  off_s = offset + 8.0f
//   Y[m, n] = sum_g scale[n, g] * ( s_X[m, g] * sum_{k in g}(X_i8[m, k] * q_s[n, k])
//                                 + off_s[n, g] * sum_{k in g}(X[m, k]) )
//
// Runs at full 2x INT8 Tensor Core peak (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
// on sm_80, sm_86, sm_89, sm_90, and sm_120:
//   - Fused activation prep (`prep_fractional_q4_act_kernel`): quantizes X -> A_i8 [M, K]
//     and computes exact FP32 group sums + INT8 scales into A_scale_sum [K/G, M_stride] float2.
//   - Pipelined `cp.async` A (XOR-swizzled, read via `ldmatrix.x4`) + packed INT4 B
//     (zero-bank-conflict identity lane map, 1 SMEM load + 7 ALU ops -> BFrag).
//   - SMEM-staged `A_scale_sum` + `w_so` and `TileK=128` (4 k32 steps per barrier) for G>=128,
//     with overlapped `ldmatrix.x4` and `kGroupM=16` L2-swizzled CTA rasterization.
//   - Optional Split-K for small M (`grid_m * grid_n < sms`).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "streamk/_streamk_mma_policy.cuh"
#include "streamk/_streamk_out_store.cuh"

namespace arbi::fq4 {

namespace detail {

__device__ __forceinline__ uint32_t unpack_lo_s8x4(uint32_t w)
{
    return ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t unpack_hi_s8x4(uint32_t w)
{
    return (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

template <typename InT>
__device__ __forceinline__ float to_f32(InT v)
{
    if constexpr (std::is_same_v<InT, __half>) return __half2float(v);
    else return __bfloat162float(v);
}

template <typename InT>
__device__ __forceinline__ float2 load2_f32(const InT* p)
{
    if constexpr (std::is_same_v<InT, __half>) return __half22float2(*reinterpret_cast<const __half2*>(p));
    else return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

__device__ __forceinline__ uint32_t pack4_i8(float v0, float v1, float v2, float v3, float inv)
{
    const uint32_t p01 = __byte_perm(
        static_cast<uint32_t>(__float2int_rn(v0 * inv)),
        static_cast<uint32_t>(__float2int_rn(v1 * inv)), 0x0040u);
    const uint32_t p23 = __byte_perm(
        static_cast<uint32_t>(__float2int_rn(v2 * inv)),
        static_cast<uint32_t>(__float2int_rn(v3 * inv)), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ void cp_async_16_pred(void* smem_dst, const void* gmem_src, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_16_cg_pred(void* smem_dst, const void* gmem_src, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Fused activation prep: X [M, K] (bf16/fp16) -> A_i8 [M, K] (int8) + A_scale_sum [K/G, M_stride] (float2)
// 4 warps (128 threads) per CTA, 1 warp per (m, g) group.
// ---------------------------------------------------------------------------
template <int GroupSize, typename InT>
__global__ __launch_bounds__(128) void prep_fractional_q4_act_kernel(
    const InT* __restrict__ X,
    int8_t* __restrict__ A_i8,
    float2* __restrict__ A_scale_sum,
    int M,
    int K,
    int m_stride)
{
    const int num_g = K / GroupSize;
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_warps = M * num_g;
    if (warp_global >= total_warps) return;

    const int m = warp_global / num_g;
    const int g = warp_global - m * num_g;
    const int k_base = g * GroupSize;
    const InT* x_row = X + static_cast<int64_t>(m) * K + k_base;
    int8_t* a_row = A_i8 + static_cast<int64_t>(m) * K + k_base;

    constexpr int kElems = GroupSize / 32;  // 1, 2, 4, or 8
    float v[kElems];
    float amax = 0.0f;
    float sum = 0.0f;

    if constexpr (kElems == 1) {
        v[0] = detail::to_f32(x_row[lane]);
        amax = fabsf(v[0]);
        sum = v[0];
    } else if constexpr (kElems == 2) {
        const float2 f = detail::load2_f32(x_row + lane * 2);
        v[0] = f.x; v[1] = f.y;
        amax = fmaxf(fabsf(v[0]), fabsf(v[1]));
        sum = v[0] + v[1];
    } else if constexpr (kElems == 4) {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(x_row + lane * 4);
        const float2 f0 = detail::load2_f32(reinterpret_cast<const InT*>(&raw));
        const float2 f1 = detail::load2_f32(reinterpret_cast<const InT*>(&raw) + 2);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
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

    const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
    if constexpr (kElems == 1) {
        a_row[lane] = static_cast<int8_t>(__float2int_rn(v[0] * inv));
    } else if constexpr (kElems == 2) {
        const uint32_t p01 = __byte_perm(
            static_cast<uint32_t>(__float2int_rn(v[0] * inv)),
            static_cast<uint32_t>(__float2int_rn(v[1] * inv)), 0x0040u);
        reinterpret_cast<uint16_t*>(a_row)[lane] = static_cast<uint16_t>(p01);
    } else if constexpr (kElems == 4) {
        reinterpret_cast<uint32_t*>(a_row)[lane] = detail::pack4_i8(v[0], v[1], v[2], v[3], inv);
    } else {
        const uint32_t w0 = detail::pack4_i8(v[0], v[1], v[2], v[3], inv);
        const uint32_t w1 = detail::pack4_i8(v[4], v[5], v[6], v[7], inv);
        reinterpret_cast<uint2*>(a_row)[lane] = make_uint2(w0, w1);
    }

    if (lane == 0) {
        A_scale_sum[static_cast<int64_t>(g) * m_stride + m] = make_float2(amax * (1.0f / 127.0f), sum);
    }
}

// ---------------------------------------------------------------------------
// Cast + zero-reset kernel for Split-K FP32 workspace -> OutT [M, N]
// ---------------------------------------------------------------------------
template <typename OutT>
__global__ __launch_bounds__(256) void fq4_splitk_epilogue_kernel(
    float* __restrict__ split_buf,
    OutT* __restrict__ C,
    int64_t total_elems)
{
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (idx + 3 < total_elems) {
        float4 v = *reinterpret_cast<const float4*>(split_buf + idx);
        *reinterpret_cast<float4*>(split_buf + idx) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        arbi::streamk::out_store4(C + idx, v.x, v.y, v.z, v.w);
    } else {
        for (int64_t i = idx; i < total_elems && i < idx + 4; ++i) {
            const float v = split_buf[i];
            split_buf[i] = 0.0f;
            C[i] = arbi::streamk::out_cast<OutT>(v);
        }
    }
}

// ---------------------------------------------------------------------------
// High-Roofline TileK=128 W4A8 Prefill GEMM (G in {128, 256}, M > 64)
//   - TileM=128, TileN=128, TileK=128, WarpsM=2, WarpsN=4, Stages=3
//   - SMEM-staged A_scale_sum and w_so (zero GMEM stalls in flush!)
//   - Overlapped ldmatrix.x4 + B unpack + streaming mi pairs
//   - kGroupM=16 L2-swizzled CTA rasterization
// ---------------------------------------------------------------------------
template <int GroupSize, int Stages, typename OutT, bool SplitK>
__global__ __launch_bounds__(256, 1)
void fractional_q4_prefill_k128_kernel(
    const int8_t* __restrict__ A,               // [M, K]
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
    static_assert(GroupSize == 128 || GroupSize == 256);
    constexpr int TileM = 128, TileN = 128, TileK = 128;
    constexpr int WarpsM = 2, WarpsN = 4;
    constexpr int kNumThreads = 256;
    constexpr int kWM = TileM / WarpsM;  // 64
    constexpr int kWN = TileN / WarpsN;  // 32
    constexpr int kMIters = kWM / 16;    // 4
    constexpr int kNIters = kWN / 8;     // 4
    constexpr int kASmemBytes = TileM * TileK;          // 16 KB
    constexpr int kBSmemBytes = (TileN / 16) * 4 * 256; // 8 KB
    constexpr int kStageBytes = kASmemBytes + kBSmemBytes;
    constexpr int kGroupM = 16;
    constexpr int kKtPerGroup = GroupSize / TileK;  // 1 (G=128) or 2 (G=256)
    constexpr int kScaleSlots = (GroupSize == 128) ? Stages : 2;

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
    const int wm = warp / WarpsN;
    const int wn = warp % WarpsN;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;

    auto load_scales = [&](int g_idx, int slot) {
        constexpr int kASChunks = TileM / 2;  // 64
        if (tid < kASChunks) {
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
        constexpr int kSOChunks = TileN / 4;  // 32
        if (tid >= kASChunks && tid < kASChunks + kSOChunks) {
            const int c = (tid - kASChunks) * 4;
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
        const int k_off = kt * TileK;

        constexpr int kAChunks = TileM * 8;
        #pragma unroll
        for (int idx = tid; idx < kAChunks; idx += kNumThreads) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int sc = c ^ (r & 7);
            const int gr = m_base + r;
            const bool pred = (gr < M);
            detail::cp_async_16_pred(
                smem_a + (((r << 3) + sc) << 4),
                A + static_cast<int64_t>(pred ? gr : 0) * K + k_off + (c << 4),
                pred);
        }

        constexpr int kBChunks = (TileN / 16) * 64;
        const int k32_base = kt * 4;
        #pragma unroll
        for (int idx = tid; idx < kBChunks; idx += kNumThreads) {
            const int n16_loc = idx >> 6;
            const int in_n16 = idx & 63;
            const int n16_g = (n_base >> 4) + n16_loc;
            const bool pred = (n16_g < num_n16);
            const uint8_t* src = pred
                ? w_packed + (static_cast<int64_t>(n16_g) * num_k32 + k32_base) * 256 + (in_n16 << 4)
                : w_packed;
            detail::cp_async_16_cg_pred(smem_b + (idx << 4), src, pred);
        }

        if ((kt % kKtPerGroup) == 0) {
            const int g = kt / kKtPerGroup;
            const int slot = (GroupSize == 128) ? stage_idx : (g & 1);
            load_scales(g, slot);
        }
    };

    float facc[kMIters][kNIters][4];
    int iacc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi)
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;
            iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
        }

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

        const uint8_t* smem_a = smem + cur * kStageBytes;
        const uint8_t* smem_b = smem_a + kASmemBytes;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            // Overlap ldmatrix.x4 for mb=0 with B SMEM loads & unpack!
            uint32_t af0[4], af1[4];
            const int r0 = wm * kWM + 0 * 16 + (lane & 15);
            const int r1 = wm * kWM + 1 * 16 + (lane & 15);
            const int c = ks * 2 + (lane >> 4);
            arbi::streamk::ldmatrix_x4(af0[0], af0[1], af0[2], af0[3], smem_a + r0 * TileK + ((c ^ (r0 & 7)) << 4));
            arbi::streamk::ldmatrix_x4(af1[0], af1[1], af1[2], af1[3], smem_a + r1 * TileK + ((c ^ (r1 & 7)) << 4));

            uint32_t b0[kNIters], b1[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int n_sub = wn * kNIters + ni;
                const uint32_t w = reinterpret_cast<const uint32_t*>(smem_b + ((n_sub >> 1) * 4 + ks) * 256)[(n_sub & 1) * 32 + lane];
                b0[ni] = detail::unpack_lo_s8x4(w);
                b1[ni] = detail::unpack_hi_s8x4(w);
            }

            // Preload mb=2 A fragments while mb=0 MMAs execute
            uint32_t af2[4], af3[4];
            const int r2 = wm * kWM + 2 * 16 + (lane & 15);
            const int r3 = wm * kWM + 3 * 16 + (lane & 15);
            arbi::streamk::ldmatrix_x4(af2[0], af2[1], af2[2], af2[3], smem_a + r2 * TileK + ((c ^ (r2 & 7)) << 4));
            arbi::streamk::ldmatrix_x4(af3[0], af3[1], af3[2], af3[3], smem_a + r3 * TileK + ((c ^ (r3 & 7)) << 4));

            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(iacc[0][ni][0]), "+r"(iacc[0][ni][1]),
                      "+r"(iacc[0][ni][2]), "+r"(iacc[0][ni][3])
                    : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(b0[ni]), "r"(b1[ni]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(iacc[1][ni][0]), "+r"(iacc[1][ni][1]),
                      "+r"(iacc[1][ni][2]), "+r"(iacc[1][ni][3])
                    : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(b0[ni]), "r"(b1[ni]));
            }
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(iacc[2][ni][0]), "+r"(iacc[2][ni][1]),
                      "+r"(iacc[2][ni][2]), "+r"(iacc[2][ni][3])
                    : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(b0[ni]), "r"(b1[ni]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(iacc[3][ni][0]), "+r"(iacc[3][ni][1]),
                      "+r"(iacc[3][ni][2]), "+r"(iacc[3][ni][3])
                    : "r"(af3[0]), "r"(af3[1]), "r"(af3[2]), "r"(af3[3]), "r"(b0[ni]), "r"(b1[ni]));
            }
        }

        if ((kt % kKtPerGroup) == kKtPerGroup - 1) {
            const int g = kt / kKtPerGroup;
            const int slot = (GroupSize == 128) ? cur : (g & 1);
            float ws0[kNIters], ws1[kNIters], wo0[kNIters], wo1[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int lc = wn * kWN + ni * 8 + t_lane * 2;
                const float2 so0 = __half22float2(sSO[slot][lc]);
                const float2 so1 = __half22float2(sSO[slot][lc + 1]);
                ws0[ni] = so0.x; wo0[ni] = so0.x * (so0.y + 8.0f);
                ws1[ni] = so1.x; wo1[ni] = so1.x * (so1.y + 8.0f);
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

// ---------------------------------------------------------------------------
// General TileK=64 W4A8 Prefill GEMM (all GroupSize in {32, 64, 128, 256},
// and small-M tiles TileM=32 / 64 / 128)
// ---------------------------------------------------------------------------
template <int GroupSize, int TileM, int TileN, int WarpsM, int WarpsN, int Stages, typename OutT, bool SplitK>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, (TileM == 128 && TileN == 128) ? 1 : 2)
void fractional_q4_prefill_gemm_kernel(
    const int8_t* __restrict__ A,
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
    constexpr int kTileK = 64;
    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWM = TileM / WarpsM;
    constexpr int kWN = TileN / WarpsN;
    constexpr int kMIters = kWM / 16;
    constexpr int kNIters = kWN / 8;
    constexpr int kASmemBytes = TileM * kTileK;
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

    const int num_kt = (K + kTileK - 1) / kTileK;
    const int num_k32 = K >> 5;
    const int num_n16 = N_pad16 >> 4;

    int kt_start = 0;
    int kt_end = num_kt;
    if constexpr (SplitK) {
        const int sk = static_cast<int>(blockIdx.y);
        constexpr int kUnitKt = (GroupSize > 64) ? (GroupSize / 64) : 1;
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
        uint8_t* smem_a = st;
        uint8_t* smem_b = st + kASmemBytes;
        const int k_off = kt * kTileK;

        constexpr int kAChunks = TileM * 4;
        #pragma unroll
        for (int idx = tid; idx < kAChunks; idx += kNumThreads) {
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sc = c ^ ((r >> 1) & 3);
            const int gr = m_base + r;
            const int gk = k_off + (c << 4);
            const bool pred = (gr < M) && (gk + 16 <= K);
            detail::cp_async_16_pred(
                smem_a + (((r << 2) + sc) << 4),
                A + static_cast<int64_t>(pred ? gr : 0) * K + (pred ? gk : 0),
                pred);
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
    int iacc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;
            iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
        }
    }

    auto flush_group = [&](int g_idx) {
        float2 as0[kMIters], as1[kMIters];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int r0 = m_base + wm * kWM + mi * 16 + g_lane;
            const int r1 = r0 + 8;
            as0[mi] = (r0 < M) ? __ldg(A_scale_sum + static_cast<int64_t>(g_idx) * m_stride + r0)
                               : make_float2(0.0f, 0.0f);
            as1[mi] = (r1 < M) ? __ldg(A_scale_sum + static_cast<int64_t>(g_idx) * m_stride + r1)
                               : make_float2(0.0f, 0.0f);
        }
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int col0 = n_base + wn * kWN + ni * 8 + t_lane * 2;
            const uint2 raw_so = (col0 < N_pad16)
                ? __ldg(reinterpret_cast<const uint2*>(w_so + static_cast<int64_t>(g_idx) * N_pad16 + col0))
                : make_uint2(0u, 0u);
            const float2 so0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_so.x));
            const float2 so1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_so.y));
            const float s0 = so0.x, wo0 = s0 * (so0.y + 8.0f);
            const float s1 = so1.x, wo1 = s1 * (so1.y + 8.0f);
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                facc[mi][ni][0] = fmaf(static_cast<float>(iacc[mi][ni][0]), s0 * as0[mi].x, fmaf(wo0, as0[mi].y, facc[mi][ni][0]));
                facc[mi][ni][1] = fmaf(static_cast<float>(iacc[mi][ni][1]), s1 * as0[mi].x, fmaf(wo1, as0[mi].y, facc[mi][ni][1]));
                facc[mi][ni][2] = fmaf(static_cast<float>(iacc[mi][ni][2]), s0 * as1[mi].x, fmaf(wo0, as1[mi].y, facc[mi][ni][2]));
                facc[mi][ni][3] = fmaf(static_cast<float>(iacc[mi][ni][3]), s1 * as1[mi].x, fmaf(wo1, as1[mi].y, facc[mi][ni][3]));
                iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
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

        const uint8_t* smem_a = smem + cur * kStageBytes;
        const uint8_t* smem_b = smem_a + kASmemBytes;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[kMIters][4];
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r = wm * kWM + mi * 16 + (lane & 15);
                const int c = ks * 2 + (lane >> 4);
                const int sc = c ^ ((r >> 1) & 3);
                arbi::streamk::ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    smem_a + r * 64 + (sc << 4));
            }
            uint32_t b0[kNIters], b1[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int n_sub = wn * (kWN / 8) + ni;
                const uint32_t w = reinterpret_cast<const uint32_t*>(smem_b + ((n_sub >> 1) * 2 + ks) * 256)[(n_sub & 1) * 32 + lane];
                b0[ni] = detail::unpack_lo_s8x4(w);
                b1[ni] = detail::unpack_hi_s8x4(w);
            }
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(iacc[mi][ni][0]), "+r"(iacc[mi][ni][1]),
                          "+r"(iacc[mi][ni][2]), "+r"(iacc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                          "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0[ni]), "r"(b1[ni]));
                }
            }
            if constexpr (GroupSize == 32) {
                const int g_idx = kt * 2 + ks;
                if (g_idx < num_k32) flush_group(g_idx);
            }
        }
        if constexpr (GroupSize == 64) {
            flush_group(kt);
        } else if constexpr (GroupSize == 128) {
            if ((kt & 1) == 1 || kt + 1 == kt_end) flush_group(kt >> 1);
        } else if constexpr (GroupSize == 256) {
            if ((kt & 3) == 3 || kt + 1 == kt_end) flush_group(kt >> 2);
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
