// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// C++20 WeightLoader concept & reference BF16 / INT8 weight loaders for the
// weight-agnostic 1-Wave Stream-K Tensor Core GEMM & Grouped-MoE engine.
//
// Any quantized or dense weight format (BF16, FP16, INT8, MXFP4, EXL3, GGUF,
// Casper, etc.) plugs into the same Stream-K driver by implementing:
//   - using MmaPolicy = ...;
//   - static constexpr int kTileN, kTileK, kSmemBytes;
//   - load_tile_async(void* smem_stage, int expert_id, int n_start, int k_start,
//                     int N, int K, int tid, int num_threads) const
//   - unpack_to_mma_b(BFrag& b_frag, const void* smem_stage,
//                     int n_sub, int k_sub, int lane_id) const
//   - apply_k_scale(float (&acc_f32)[4], const AccFrag& frag,
//                   int expert_id, int m_row0, int m_row1,
//                   int n_col0, int k_tile_idx) const
#pragma once

#include <concepts>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "_streamk_mma_policy.cuh"

namespace arbi::streamk {

// ---------------------------------------------------------------------------
// C++20 WeightLoader Concept
// ---------------------------------------------------------------------------
template <typename Loader>
concept WeightLoader = requires(
    const Loader loader,
    void* smem_stage,
    const void* const_smem_stage,
    typename Loader::MmaPolicy::BFrag& b_frag,
    const typename Loader::MmaPolicy::AccFrag& acc_frag,
    float (&acc_f32)[4],
    int i) {
    typename Loader::MmaPolicy;
    { Loader::kTileN } -> std::convertible_to<int>;
    { Loader::kTileK } -> std::convertible_to<int>;
    { Loader::kSmemBytes } -> std::convertible_to<int>;
    { loader.load_tile_async(smem_stage, i, i, i, i, i, i, i) } -> std::same_as<void>;
    { loader.unpack_to_mma_b(b_frag, const_smem_stage, i, i, i) } -> std::same_as<void>;
    { loader.apply_k_scale(acc_f32, acc_frag, i, i, i, i, i) } -> std::same_as<void>;
};

// ---------------------------------------------------------------------------
// The same concept, extended for the Stream-K decode ring (_streamk_decode_ring.cuh): row fragments for dp4a
// instead of MMA B fragments. A warp owns one 16-column strip of a 128-column tile and walks 128-deep steps;
// the loader says where a step's bytes are and copies them into the warp's ring, then unpacks them per lane:
//   - kStripStepBytes: one strip's bytes at one step (a multiple of 16)
//   - StripCursor strip_cursor(tile, strip, kt, K); cursor.advance(K / 128): the next step, wrapping onto the
//     same strip of the next tile; load_strip_step(dst, cursor, lane, policy): the warp's cp.async copy
//   - Tables, init_tables(tables, tid): per-CTA shared tables the unpack reads (a codebook)
//   - stage_act_i8(raw 4 x bf16, kt, lane, q_out, s_out): one row's 128-point block, a lane's 4 points: the
//     format's rotation and pre-scales, then int8 words (placed where its unpack expects them) and the scale
//   - unpack_strip_i8(step, tables, lane, half, q0[4], q1[4]): int8 words of columns strip_col(lane) and
//     strip_col(lane) + kColStride that pair with the four staged words from act_word(lane, half) on
//   - kSumXor0, kSumXor1: the lane bits along which one column's sums are spread
//   - finish4(v0..v3, col, lane): a finished row's columns col..col+3 (lane = col % 128 / 4): output scales and
//     rotation
// for the int8 MMA body (m16n8k32 on the same staged int8 words):
//   - i8mma_b_word(t, h): where lane (g, t)'s h-th four words of a row's staged block start; the eight words are
//     its n8 operand, MMA p taking words 2p and 2p + 1
//   - unpack_strip_i8mma(step, tables, lane, p, a[4]): MMA p's int8 A operand, A row r being strip column r, its
//     k slots the k of the n8 words it meets
// and for the exact (16-bit) body:
//   - stage_act_f16(raw 4 x bf16, kt, lane, block): one row's 128-point block, a lane's 4 points: the format's
//     rotation and pre-scales in fp32, then fp16, each k at the slot word (ring::f16_word) its unpack pairs it with
//   - unpack_strip_f16(step, tables, lane, j, a[4]): k16 tile j of the step as the fp16 A operand of an m16n8k16
//     MMA, A row r being strip column r, k slot s holding the k stage_act_f16 put in slot s
// ---------------------------------------------------------------------------
template <typename Loader>
concept DecodeWeightLoader = WeightLoader<Loader> && requires(
    const Loader loader,
    typename Loader::StripCursor cursor,
    const typename Loader::StripCursor& const_cursor,
    typename Loader::Tables& tables,
    const typename Loader::Tables& const_tables,
    uint8_t* dst,
    const uint8_t* src,
    uint32_t* q_out,
    float* s_out,
    uint32_t (&q)[4],
    float& v,
    uint64_t u64,
    int i) {
    { Loader::kStripStepBytes } -> std::convertible_to<int>;
    { Loader::kSumXor0 } -> std::convertible_to<int>;
    { Loader::kSumXor1 } -> std::convertible_to<int>;
    { loader.strip_cursor(i, i, i, i) } -> std::same_as<typename Loader::StripCursor>;
    { cursor.advance(i) } -> std::same_as<void>;
    { loader.load_strip_step(dst, const_cursor, i, u64) } -> std::same_as<void>;
    { loader.init_tables(tables, i) } -> std::same_as<void>;
    { loader.stage_act_i8(u64, i, i, q_out, s_out) } -> std::same_as<void>;
    { loader.unpack_strip_i8(src, const_tables, i, i, q, q) } -> std::same_as<void>;
    { Loader::kColStride } -> std::convertible_to<int>;
    { Loader::strip_col(i) } -> std::convertible_to<int>;
    { Loader::act_word(i, i) } -> std::convertible_to<int>;
    { loader.finish4(v, v, v, v, i, i) } -> std::same_as<void>;
    { loader.stage_act_f16(u64, i, i, q_out) } -> std::same_as<void>;
    { Loader::i8mma_b_word(i, i) } -> std::convertible_to<int>;
    { loader.unpack_strip_i8mma(src, const_tables, i, i, q) } -> std::same_as<void>;
    { loader.unpack_strip_f16(src, const_tables, i, i, q) } -> std::same_as<void>;
};

// ---------------------------------------------------------------------------
// Reference Bf16WeightLoader<TileN, TileK>
// Weight layout: [E, N, K] row-major __nv_bfloat16 (contiguous along K,
// i.e. column-major [K, N] for mma.sync.aligned.m16n8k16.row.col).
// ---------------------------------------------------------------------------
template <int TileN, int TileK>
struct Bf16WeightLoader {
    using MmaPolicy = MmaPolicyBf16;
    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static constexpr int kSmemBytes = TileN * TileK * static_cast<int>(sizeof(__nv_bfloat16));
    static_assert(TileN % MmaPolicy::kN == 0, "TileN must be a multiple of 8");
    static_assert(TileK % MmaPolicy::kK == 0, "TileK must be a multiple of 16");
    static_assert((TileK * sizeof(__nv_bfloat16)) % 16 == 0, "TileK row must be 16B aligned");

    const __nv_bfloat16* weight = nullptr;  // [E, N, K] or [N, K]
    int64_t expert_stride = 0;              // N * K (0 for dense)
    int ld_k = 0;                           // K

    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        constexpr int kChunksPerRow = (TileK * static_cast<int>(sizeof(__nv_bfloat16))) / 16;
        constexpr int kTotalChunks = TileN * kChunksPerRow;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_stage);
        const __nv_bfloat16* e_base = weight + static_cast<int64_t>(expert_id) * expert_stride;

        for (int c = tid; c < kTotalChunks; c += num_threads) {
            const int r = c / kChunksPerRow;
            const int k_off = (c % kChunksPerRow) * 8;  // 8 bf16 = 16 bytes
            const int gn = n_start + r;
            const int gk = k_start + k_off;
            void* dst = dst_base + static_cast<size_t>(c) * 16u;
            const bool full_chunk = (gn < N) && (gk + 8 <= K);
            if (full_chunk) {
                cp_async_16(dst, e_base + static_cast<int64_t>(gn) * ld_k + gk, true);
            } else {
                // Tail-safe fallback for non-multiple-of-8 K or partial N edge.
                __nv_bfloat16* d16 = reinterpret_cast<__nv_bfloat16*>(dst);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d16[i] = (gn < N && (gk + i) < K)
                           ? e_base[static_cast<int64_t>(gn) * ld_k + gk + i]
                           : __float2bfloat16(0.0f);
                }
            }
        }
    }

    __device__ __forceinline__ void unpack_to_mma_b(
        MmaPolicy::BFrag& b_frag, const void* smem_stage,
        int n_sub, int k_sub, int lane_id) const
    {
        const __nv_bfloat16* smem_b = reinterpret_cast<const __nv_bfloat16*>(smem_stage);
        const int g = lane_id >> 2;  // 0..7 -> col within 8-col N sub-tile
        const int t = lane_id & 3;   // 0..3 -> 2*t and 2*t + 8 along K=16
        const int col = n_sub * MmaPolicy::kN + g;
        const int k0 = k_sub * MmaPolicy::kK + t * 2;
        b_frag.r[0] = *reinterpret_cast<const uint32_t*>(smem_b + col * TileK + k0);
        b_frag.r[1] = *reinterpret_cast<const uint32_t*>(smem_b + col * TileK + k0 + 8);
    }

    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const MmaPolicy::AccFrag& frag,
        int /*expert_id*/, int /*m_row0*/, int /*m_row1*/,
        int /*n_col0*/, int /*k_tile_idx*/) const
    {
        acc_f32[0] += frag.r[0];
        acc_f32[1] += frag.r[1];
        acc_f32[2] += frag.r[2];
        acc_f32[3] += frag.r[3];
    }
};

namespace detail {

//: the 16B chunk `c` of shared-memory row `r` (rows of RowBytes), XOR'd by the row's
//: 128B-line group: the eight consecutive rows one mma fragment load reads then sit in
//: eight distinct bank groups instead of two to eight rows per group
template <int RowBytes>
__device__ __forceinline__ int swizzle_chunk(int r, int c)
{
    constexpr int kChunks = RowBytes / 16;
    constexpr int kRowsPerLine = RowBytes >= 128 ? 1 : 128 / RowBytes;
    if constexpr (kChunks <= 1) {
        return c;
    } else {
        return c ^ ((r / kRowsPerLine) & (kChunks - 1));
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Reference Int8WeightLoader<TileN, TileK>
// Weight layout: [E, N, K] row-major int8_t (contiguous along K, i.e.
// column-major [K, N] for mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32).
// Per-channel weight scales [E, N] (or [N]) and optional per-token activation
// scales [total_rows] (unit scale 1.0f if nullptr).
// Both scales are constant along K, so the runner keeps int32 sums over the whole slice
// and scales once (kScaleOncePerSlice; |sum| <= K * 127^2 fits int32 for K < 133144);
// both operands' tiles are chunk-swizzled (kSwizzled) and pipelined kStages deep.
// ScaleGroupK > 0: the activation scale is per (row, ScaleGroupK-wide K group),
// a_scale[(k / ScaleGroupK) * M_total + m] -- an A formed tile by tile (a GEMM epilogue
// quantising its own output) has no per-row scale over all of K. The runner then sums
// int32 within a group and scales once per group (kScaleGroupK).
// ---------------------------------------------------------------------------
template <int TileN, int TileK, int Stages = 4, int ScaleGroupK = 0>
struct Int8WeightLoader {
    using MmaPolicy = MmaPolicyInt8;
    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static constexpr int kSmemBytes = TileN * TileK * static_cast<int>(sizeof(int8_t));
    static constexpr int kStages = Stages;
    static constexpr bool kScaleOncePerSlice = ScaleGroupK == 0;
    static constexpr int kScaleGroupK = ScaleGroupK;
    static constexpr bool kSwizzled = true;
    static_assert(ScaleGroupK == 0 || ScaleGroupK % TileK == 0,
                  "a K group is whole K tiles");
    static_assert(TileN % MmaPolicy::kN == 0, "TileN must be a multiple of 8");
    static_assert(TileK % MmaPolicy::kK == 0, "TileK must be a multiple of 32");
    static_assert(TileK % 16 == 0, "TileK row must be 16B aligned");

    const int8_t* weight = nullptr;   // [E, N, K] or [N, K]
    const float* w_scale = nullptr;   // [E, N] or [N], optional (1.0f if null)
    const float* a_scale = nullptr;   // [M_total], optional (1.0f if null)
    int64_t expert_stride = 0;        // N * K (0 for dense)
    int scale_stride = 0;             // N (0 for dense)
    int ld_k = 0;                     // K
    int N_dim = 0;                    // N (for bounds-safe scale loads)
    int M_total = 0;                  // total rows (for bounds-safe a_scale loads)

    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        constexpr int kChunksPerRow = TileK / 16;
        constexpr int kTotalChunks = TileN * kChunksPerRow;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_stage);
        const int8_t* e_base = weight + static_cast<int64_t>(expert_id) * expert_stride;

        for (int c = tid; c < kTotalChunks; c += num_threads) {
            const int r = c / kChunksPerRow;
            const int k_off = (c % kChunksPerRow) * 16;  // 16 int8 = 16 bytes
            const int gn = n_start + r;
            const int gk = k_start + k_off;
            void* dst = dst_base
                      + static_cast<size_t>(r * kChunksPerRow
                                            + detail::swizzle_chunk<TileK>(r, c % kChunksPerRow))
                      * 16u;
            const bool full_chunk = (gn < N) && (gk + 16 <= K);
            if (full_chunk) {
                cp_async_16(dst, e_base + static_cast<int64_t>(gn) * ld_k + gk, true);
            } else {
                int8_t* d8 = reinterpret_cast<int8_t*>(dst);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    d8[i] = (gn < N && (gk + i) < K)
                          ? e_base[static_cast<int64_t>(gn) * ld_k + gk + i]
                          : static_cast<int8_t>(0);
                }
            }
        }
    }

    __device__ __forceinline__ void unpack_to_mma_b(
        MmaPolicy::BFrag& b_frag, const void* smem_stage,
        int n_sub, int k_sub, int lane_id) const
    {
        const int8_t* smem_b = reinterpret_cast<const int8_t*>(smem_stage);
        const int g = lane_id >> 2;  // 0..7 -> col within 8-col N sub-tile
        const int t = lane_id & 3;   // 0..3 -> 4*t and 4*t + 16 along K=32
        const int col = n_sub * MmaPolicy::kN + g;
        const int c0 = k_sub * 2;  // the 32-wide k step's two 16B chunks
        const int8_t* row = smem_b + col * TileK + t * 4;
        b_frag.r[0] = *reinterpret_cast<const uint32_t*>(row + detail::swizzle_chunk<TileK>(col, c0) * 16);
        b_frag.r[1] = *reinterpret_cast<const uint32_t*>(row + detail::swizzle_chunk<TileK>(col, c0 + 1) * 16);
    }

    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const MmaPolicy::AccFrag& frag,
        int expert_id, int m_row0, int m_row1,
        int n_col0, int k_tile_idx) const
    {
        const float ws0 = (w_scale != nullptr && n_col0 < N_dim)
                        ? w_scale[static_cast<int64_t>(expert_id) * scale_stride + n_col0]
                        : 1.0f;
        const float ws1 = (w_scale != nullptr && (n_col0 + 1) < N_dim)
                        ? w_scale[static_cast<int64_t>(expert_id) * scale_stride + n_col0 + 1]
                        : 1.0f;
        int64_t a_base = 0;
        if constexpr (ScaleGroupK > 0) {
            a_base = static_cast<int64_t>(k_tile_idx * TileK / ScaleGroupK) * M_total;
        } else {
            (void) k_tile_idx;
        }
        const float as0 = (a_scale != nullptr && m_row0 < M_total) ? a_scale[a_base + m_row0] : 1.0f;
        const float as1 = (a_scale != nullptr && m_row1 < M_total) ? a_scale[a_base + m_row1] : 1.0f;
        acc_f32[0] += static_cast<float>(frag.r[0]) * (as0 * ws0);
        acc_f32[1] += static_cast<float>(frag.r[1]) * (as0 * ws1);
        acc_f32[2] += static_cast<float>(frag.r[2]) * (as1 * ws0);
        acc_f32[3] += static_cast<float>(frag.r[3]) * (as1 * ws1);
    }
};

// Compile-time verification that both reference loaders satisfy WeightLoader.
static_assert(WeightLoader<Bf16WeightLoader<64, 32>>, "Bf16WeightLoader must satisfy WeightLoader");
static_assert(WeightLoader<Int8WeightLoader<64, 64>>, "Int8WeightLoader must satisfy WeightLoader");
static_assert(WeightLoader<Int8WeightLoader<64, 64, 4, 128>>,
              "a K-group Int8WeightLoader must satisfy WeightLoader");

namespace detail {

template <typename T>
__device__ __forceinline__ T zero_elem()
{
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2bfloat16(0.0f);
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half(0.0f);
    } else {
        return static_cast<T>(0);
    }
}

}  // namespace detail

namespace detail {

template <typename L>
__host__ __device__ constexpr int loader_stages()
{
    if constexpr (requires { L::kStages; }) {
        return L::kStages;
    } else {
        return 2;
    }
}

template <typename L>
__host__ __device__ constexpr bool loader_flag_scale_once()
{
    if constexpr (requires { L::kScaleOncePerSlice; }) {
        return L::kScaleOncePerSlice;
    } else {
        return false;
    }
}

//: the K width one activation scale covers (0: the whole slice, or every K tile for a
//: loader that is not scale-once)
template <typename L>
__host__ __device__ constexpr int loader_scale_group_k()
{
    if constexpr (requires { L::kScaleGroupK; }) {
        return L::kScaleGroupK;
    } else {
        return 0;
    }
}

template <typename L>
__host__ __device__ constexpr bool loader_flag_swizzled()
{
    if constexpr (requires { L::kSwizzled; }) {
        return L::kSwizzled;
    } else {
        return false;
    }
}

//: the warp grid's rows: of every split of the warps over (m subtiles x n subtiles), the
//: one whose warp tile reads the fewest fragment bytes per mma (an A fragment is twice a B)
template <int MSub, int NSub, int NumWarps>
__host__ __device__ constexpr int warp_grid_rows()
{
    int best = 0;
    int best_cost = 0;
    for (int wm = 1; wm <= NumWarps; ++wm) {
        if (NumWarps % wm != 0 || MSub % wm != 0 || NSub % (NumWarps / wm) != 0) {
            continue;
        }
        const int mw = MSub / wm;
        const int nw = NSub / (NumWarps / wm);
        // cost per mma = (2 mw + nw) / (mw nw), compared without division
        const int cost = (2 * mw + nw) * 1024 / (mw * nw);
        if (best == 0 || cost < best_cost) {
            best = wm;
            best_cost = cost;
        }
    }
    return best;
}

template <int TileK>
__device__ __forceinline__ void load_a_int8_swizzled(
    MmaPolicyInt8::AFrag& a, const int8_t* smem_a, int m_sub, int k_sub, int lane_id)
{
    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int row0 = m_sub * MmaPolicyInt8::kM + g;
    const int row1 = row0 + 8;
    const int c0 = k_sub * 2;
    auto at = [&](int r, int c) {
        return *reinterpret_cast<const uint32_t*>(
            smem_a + r * TileK + swizzle_chunk<TileK>(r, c) * 16 + t * 4);
    };
    a.r[0] = at(row0, c0);
    a.r[1] = at(row1, c0);
    a.r[2] = at(row0, c0 + 1);
    a.r[3] = at(row1, c0 + 1);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Generic Tensor Core K-slice runner for any WeightLoader.
// Executes K-tiles [k_tile_start, k_tile_end) through a Loader::kStages-deep (default 2)
// cp.async ring and writes the FP32 [TileM, TileN] tile into acc_smem. Each warp owns one
// block of the warp grid (detail::warp_grid_rows), so it loads each A and B fragment once
// per k step for all its subtiles. acc_smem may alias stage_smem: it is written only
// after the ring drains, and the ring is not refilled before every thread is past the
// previous unit's epilogue.
// ---------------------------------------------------------------------------
template <int TileM, int TileN, int TileK, int NumWarps, typename Loader>
    requires WeightLoader<Loader>
__device__ __forceinline__ void streamk_run_mma_k_slice(
    const typename Loader::MmaPolicy::AType* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int expert_id,
    int n_start,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const Loader& loader,
    void* __restrict__ stage_smem,
    float* __restrict__ acc_smem,
    const int32_t* __restrict__ a_rows = nullptr)
{
    using Policy = typename Loader::MmaPolicy;
    using AType = typename Policy::AType;
    constexpr int kMSub = TileM / Policy::kM;
    constexpr int kNSub = TileN / Policy::kN;
    constexpr int kKSub = TileK / Policy::kK;
    constexpr int kWM = detail::warp_grid_rows<kMSub, kNSub, NumWarps>();
    static_assert(kWM > 0, "no warp grid divides this tile's subtiles");
    constexpr int kWN = NumWarps / kWM;
    constexpr int kMW = kMSub / kWM;
    constexpr int kNW = kNSub / kWN;
    constexpr int kStages = detail::loader_stages<Loader>();
    constexpr bool kScaleOnce = detail::loader_flag_scale_once<Loader>();
    constexpr bool kSwizzled = detail::loader_flag_swizzled<Loader>();
    constexpr int kGroupK = detail::loader_scale_group_k<Loader>();
    static_assert(kGroupK == 0 || (!kScaleOnce && kGroupK % TileK == 0),
                  "a K-group scale is applied per group of whole K tiles, not once per slice");
    static_assert(kStages >= 2, "the ring needs two stages");
    static_assert(!kSwizzled || std::is_same_v<Policy, MmaPolicyInt8>,
                  "the swizzled A tile is the int8 policy's fragment");
    constexpr int kNumThreads = NumWarps * 32;
    constexpr int kASmemBytes = TileM * TileK * static_cast<int>(sizeof(AType));
    constexpr int kBSmemBytes = Loader::kSmemBytes;
    constexpr int kBOffset = (kASmemBytes + 15) & ~15;
    constexpr int kStageBytes = kBOffset + ((kBSmemBytes + 15) & ~15);

    const int tid = static_cast<int>(
        threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / kWN;
    const int wn = warp % kWN;

    uint8_t* stage_base = reinterpret_cast<uint8_t*>(stage_smem);

    auto load_a_stage = [&](void* smem_a_ptr, int k_start) {
        constexpr int kRowBytes = TileK * static_cast<int>(sizeof(AType));
        constexpr int kChunksPerRow = kRowBytes / 16;
        constexpr int kElemsPerChunk = 16 / static_cast<int>(sizeof(AType));
        constexpr int kTotalChunks = TileM * kChunksPerRow;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_a_ptr);
        for (int c = tid; c < kTotalChunks; c += kNumThreads) {
            const int r = c / kChunksPerRow;
            const int cc = c % kChunksPerRow;
            const int k_off = cc * kElemsPerChunk;
            const int gk = k_start + k_off;
            const int sc = kSwizzled ? detail::swizzle_chunk<kRowBytes>(r, cc) : cc;
            void* dst = dst_base + static_cast<size_t>(r * kChunksPerRow + sc) * 16u;
            //: a gathered tile (`a_rows`) reads its rows where they sit, so rows grouped by
            //: expert need no copy of A in that order
            const int64_t ar = (r >= m_valid) ? 0
                             : (a_rows != nullptr) ? static_cast<int64_t>(a_rows[row_base + r])
                                                   : static_cast<int64_t>(row_base + r);
            if (r < m_valid && (gk + kElemsPerChunk) <= K) {
                cp_async_16(dst, A + ar * ld_a + gk, true);
            } else {
                AType* d_el = reinterpret_cast<AType*>(dst);
                #pragma unroll
                for (int i = 0; i < kElemsPerChunk; ++i) {
                    if (r < m_valid && (gk + i) < K) {
                        d_el[i] = A[ar * ld_a + gk + i];
                    } else {
                        d_el[i] = detail::zero_elem<AType>();
                    }
                }
            }
        }
    };

    if (k_tile_start >= k_tile_end) {
        __syncthreads();
        for (int e = tid; e < TileM * TileN; e += kNumThreads) {
            acc_smem[e] = 0.0f;
        }
        __syncthreads();
        return;
    }

    auto issue = [&](int kt) {
        uint8_t* st = stage_base + ((kt - k_tile_start) % kStages) * kStageBytes;
        load_a_stage(st, kt * TileK);
        loader.load_tile_async(st + kBOffset, expert_id, n_start, kt * TileK, N, K, tid, kNumThreads);
    };

    // The previous unit's epilogue may still read acc_smem, which may alias the ring.
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (k_tile_start + s < k_tile_end) {
            issue(k_tile_start + s);
        }
        cp_async_commit_group();
    }

    typename Policy::AccFrag acc_i[kMW][kNW];
    float acc_f[kScaleOnce ? 1 : kMW][kScaleOnce ? 1 : kNW][4];
    #pragma unroll
    for (int i = 0; i < kMW; ++i) {
        #pragma unroll
        for (int j = 0; j < kNW; ++j) {
            Policy::clear_acc(acc_i[i][j]);
            if constexpr (!kScaleOnce) {
                acc_f[i][j][0] = acc_f[i][j][1] = acc_f[i][j][2] = acc_f[i][j][3] = 0.0f;
            }
        }
    }

    const Mma16x8Coords coords = mma_16x8_coords(lane);
    auto row_of = [&](int i, int r) { return row_base + (wm * kMW + i) * Policy::kM + r; };
    auto col_of = [&](int j) { return n_start + (wn * kNW + j) * Policy::kN + coords.col0; };

    for (int kt = k_tile_start; kt < k_tile_end; ++kt) {
        cp_async_wait_group<kStages - 2>();
        __syncthreads();
        if (kt + kStages - 1 < k_tile_end) {
            issue(kt + kStages - 1);
        }
        cp_async_commit_group();

        const uint8_t* st = stage_base + ((kt - k_tile_start) % kStages) * kStageBytes;
        const AType* smem_a = reinterpret_cast<const AType*>(st);
        const void* smem_b = st + kBOffset;

        #pragma unroll
        for (int ks = 0; ks < kKSub; ++ks) {
            typename Policy::AFrag a_frag[kMW];
            typename Policy::BFrag b_frag[kNW];
            #pragma unroll
            for (int i = 0; i < kMW; ++i) {
                if constexpr (kSwizzled) {
                    detail::load_a_int8_swizzled<TileK>(a_frag[i], smem_a, wm * kMW + i, ks, lane);
                } else {
                    Policy::load_a_from_smem(a_frag[i], smem_a, TileK, wm * kMW + i, ks, lane);
                }
            }
            #pragma unroll
            for (int j = 0; j < kNW; ++j) {
                loader.unpack_to_mma_b(b_frag[j], smem_b, wn * kNW + j, ks, lane);
            }
            #pragma unroll
            for (int i = 0; i < kMW; ++i) {
                #pragma unroll
                for (int j = 0; j < kNW; ++j) {
                    Policy::mma(acc_i[i][j], a_frag[i], b_frag[j], acc_i[i][j]);
                }
            }
        }
        //: a K-group loader flushes at its group's last tile or the slice's end (a Stream-K
        //: slice may start or stop inside a group; the group's scale holds for any part of it)
        bool flush = true;
        if constexpr (kGroupK > 0) {
            flush = ((kt + 1) * TileK) % kGroupK == 0 || kt + 1 == k_tile_end;
        }
        if constexpr (!kScaleOnce) {
            if (flush) {
                #pragma unroll
                for (int i = 0; i < kMW; ++i) {
                    #pragma unroll
                    for (int j = 0; j < kNW; ++j) {
                        loader.apply_k_scale(acc_f[i][j], acc_i[i][j], expert_id,
                                             row_of(i, coords.row0), row_of(i, coords.row1),
                                             col_of(j), kt);
                        Policy::clear_acc(acc_i[i][j]);
                    }
                }
            }
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < kMW; ++i) {
        #pragma unroll
        for (int j = 0; j < kNW; ++j) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (kScaleOnce) {
                loader.apply_k_scale(v, acc_i[i][j], expert_id, row_of(i, coords.row0),
                                     row_of(i, coords.row1), col_of(j), k_tile_start);
            } else {
                v[0] = acc_f[i][j][0];
                v[1] = acc_f[i][j][1];
                v[2] = acc_f[i][j][2];
                v[3] = acc_f[i][j][3];
            }
            const int r0 = (wm * kMW + i) * Policy::kM + coords.row0;
            const int r1 = (wm * kMW + i) * Policy::kM + coords.row1;
            const int c0 = (wn * kNW + j) * Policy::kN + coords.col0;
            const int c1 = (wn * kNW + j) * Policy::kN + coords.col1;
            acc_smem[r0 * TileN + c0] = v[0];
            acc_smem[r0 * TileN + c1] = v[1];
            acc_smem[r1 * TileN + c0] = v[2];
            acc_smem[r1 * TileN + c1] = v[3];
        }
    }
    __syncthreads();
}

}  // namespace arbi::streamk
