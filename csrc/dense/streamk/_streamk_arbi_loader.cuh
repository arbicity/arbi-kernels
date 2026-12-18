// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// ArbiWeightLoader<MODE, Policy, TileN, TileK> conforming to the C++20
// WeightLoader concept for 1-Wave Stream-K GEMM & Grouped-MoE, plus
// high-roofline register-tiled K-slice runners:
//   - Skinny verify (M <= 16): BF16 m16n8k16 (MmaPolicyBf16), TILE_M = 16,
//     register-only INT8->BF16 unpack, zero activation quant error, flat latency.
//   - Wide verify & prefill (M > 16): INT8 m16n8k32 (MmaPolicyInt8),
//     TILE_M = 32 / 64 / 128 (up to 4x weight-unpack reuse per warp),
//     XOR-swizzled SMEM + ldmatrix.x4 for A, double/triple-buffered cp.async
//     for A & packed B, full K=128 int32 accumulation before single rescale.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "_streamk_mma_policy.cuh"
#include "_streamk_weight_concept.cuh"

namespace arbi::streamk {

enum ArbiMode : int {
    MODE_PRMT_3B = 0,       // 3b Lloyd-Max LUT + K=128 FP16 scale (3.125 bpw)
    MODE_VQ4D_512 = 1,      // 4D VQ 512-entry (2 KB SMEM) + 4 signs + K=128 FP16 (3.375 bpw)
    MODE_VQ4D_1024 = 2,     // 4D VQ 1024-entry (4 KB SMEM) + 4 signs + K=128 FP16 (3.625 bpw)
    MODE_PRMT_4B = 3,       // 4b Lloyd-Max LUT + K=128 FP16 scale (4.125 bpw)
    MODE_SB256_K32_4B = 4,  // 4b Lloyd-Max LUT + SB256 K=32 q6 sub-scales (4.3125 bpw)
    MODE_SB256_K32_5B = 5,  // 5b Lloyd-Max LUT + SB256 K=32 q6 sub-scales (5.3125 bpw)
};

namespace detail {

// 4-byte / 8-byte cp.async helpers (used for 52B/56B VQ4D rows).
__device__ __forceinline__ void cp_async_4(void* smem_dst, const void* gmem_src, bool pred = true)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    *reinterpret_cast<uint32_t*>(smem_dst) = pred ? *reinterpret_cast<const uint32_t*>(gmem_src) : 0u;
#endif
}

__device__ __forceinline__ void cp_async_8(void* smem_dst, const void* gmem_src, bool pred = true)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    *reinterpret_cast<uint64_t*>(smem_dst) = pred ? *reinterpret_cast<const uint64_t*>(gmem_src) : 0ull;
#endif
}

// Branchless PRMT / VQ4D unpackers (4 int8 weights packed into 1 uint32_t).
__device__ __forceinline__ uint32_t iq3_lut8_four(uint32_t sel4, uint32_t L0, uint32_t L1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(L0), "r"(L1), "r"(sel4));
    return d;
#else
    return __byte_perm(L0, L1, sel4);
#endif
}

__device__ __forceinline__ uint32_t iq4_lut16_four(
    uint32_t sel4, uint32_t L0, uint32_t L1, uint32_t L2, uint32_t L3)
{
    const uint32_t s = sel4 & 0x7777u;
    const uint32_t a = __byte_perm(L0, L1, s);
    const uint32_t b = __byte_perm(L2, L3, s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t mb;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mb) : "r"(sel4 << 4), "r"(sel4), "n"(0xD9C8u));
    return (a & ~mb) | (b & mb);
#else
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t bit = (sel4 >> (i * 4 + 3)) & 1u;
        const uint32_t byte_v = bit ? ((b >> (i * 8)) & 0xFFu) : ((a >> (i * 8)) & 0xFFu);
        out |= byte_v << (i * 8);
    }
    return out;
#endif
}

// Branchless zero-carry two's-complement negation of 4 positive magnitudes in [1..127]^4.
__device__ __forceinline__ uint32_t vq4d_apply_signs(uint32_t mag4, uint32_t signs4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t msbs = signs4 * 0x10204080u;
    uint32_t mask;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mask) : "r"(msbs), "r"(0u), "n"(0xBA98u));
    return (mag4 ^ mask) + (mask & 0x01010101u);
#else
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        int8_t v = static_cast<int8_t>((mag4 >> (i * 8)) & 0xFFu);
        if ((signs4 >> i) & 1u) v = static_cast<int8_t>(-v);
        out |= static_cast<uint32_t>(static_cast<uint8_t>(v)) << (i * 8);
    }
    return out;
#endif
}

// Convert low 2 signed int8 bytes in `u` into packed __nv_bfloat162 (uint32_t).
__device__ __forceinline__ uint32_t i8x2_to_bf16x2(uint32_t u)
{
    const float f0 = __int2float_rn(static_cast<int>(static_cast<int8_t>(u & 0xFFu)));
    const float f1 = __int2float_rn(static_cast<int>(static_cast<int8_t>((u >> 8) & 0xFFu)));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

template <int MODE>
__host__ __device__ constexpr int arbi_row_bytes_k128()
{
    if constexpr (MODE == MODE_PRMT_3B) {
        return 48;
    } else if constexpr (MODE == MODE_VQ4D_512) {
        return 52;
    } else if constexpr (MODE == MODE_VQ4D_1024) {
        return 56;
    } else if constexpr (MODE == MODE_PRMT_4B || MODE == MODE_SB256_K32_4B) {
        return 64;
    } else {
        // MODE_SB256_K32_5B: 64B w_main + 16B w_aux1
        return 80;
    }
}

template <int MODE>
__host__ __device__ constexpr int arbi_cb_words()
{
    if constexpr (MODE == MODE_VQ4D_512) {
        return 512;
    } else if constexpr (MODE == MODE_VQ4D_1024) {
        return 1024;
    } else if constexpr (MODE == MODE_SB256_K32_5B) {
        return 8;
    } else {
        return 0;
    }
}

template <int MODE>
__host__ __device__ constexpr bool arbi_has_sub()
{
    return (MODE == MODE_SB256_K32_4B || MODE == MODE_SB256_K32_5B);
}

// XOR-swizzled SMEM load of AFrag via ldmatrix.x4 (zero bank conflicts).
// Works identically for MmaPolicyInt8 (TileK=128 -> 128B/row, 8 chunks of 16B)
// and MmaPolicyBf16 (TileK=128 -> 256B/row, 16 chunks of 16B).
template <typename Policy, int TileK>
__device__ __forceinline__ void load_a_frag_swizzled(
    typename Policy::AFrag& a_frag,
    const uint8_t* __restrict__ smem_a_bytes,
    int m_sub,
    int k_sub,
    int lane_id)
{
    constexpr int kRowBytes = TileK * static_cast<int>(sizeof(typename Policy::AType));
    const int r = m_sub * 16 + (lane_id & 15);
    const int c = k_sub * 2 + (lane_id >> 4);
    const int sc = c ^ (r & 7);
    const void* ptr = smem_a_bytes + r * kRowBytes + sc * 16;
    ldmatrix_x4(a_frag.r[0], a_frag.r[1], a_frag.r[2], a_frag.r[3], ptr);
}

// Cooperative cp.async load of A [TileM, TileK] into XOR-swizzled SMEM.
template <typename AType, int TileM, int TileK, int NumThreads>
__device__ __forceinline__ void load_a_tile_swizzled_async(
    uint8_t* __restrict__ smem_a_bytes,
    const AType* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int k_start,
    int K,
    int tid)
{
    constexpr int kRowBytes = TileK * static_cast<int>(sizeof(AType));
    constexpr int kChunksPerRow = kRowBytes / 16;
    constexpr int kElemsPerChunk = 16 / static_cast<int>(sizeof(AType));
    constexpr int kTotalChunks = TileM * kChunksPerRow;
    #pragma unroll
    for (int idx = tid; idx < kTotalChunks; idx += NumThreads) {
        const int r = idx / kChunksPerRow;
        const int c = idx % kChunksPerRow;
        const int sc = c ^ (r & 7);
        const int gk = k_start + c * kElemsPerChunk;
        void* dst = smem_a_bytes + r * kRowBytes + sc * 16;
        const bool pred = (r < m_valid) && ((gk + kElemsPerChunk) <= K);
        cp_async_16(dst, A + static_cast<int64_t>(row_base + r) * ld_a + gk, pred);
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// ArbiWeightLoader<MODE, Policy, TileN, TileK>
// Conforms to WeightLoader concept for all 6 Arbi compact modes and both
// MmaPolicyBf16 (skinny verify M <= 16) and MmaPolicyInt8 (wide/prefill M > 16).
// ---------------------------------------------------------------------------
template <int MODE, typename Policy, int TileN, int TileK = 128>
struct ArbiWeightLoader {
    using MmaPolicy = Policy;
    static constexpr int kMode = MODE;
    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static constexpr int kRowBytes = detail::arbi_row_bytes_k128<MODE>();
    static constexpr int kSmemBytes = (TileN * kRowBytes + 15) & ~15;
    static constexpr int kCbWords = detail::arbi_cb_words<MODE>();
    static constexpr bool kHasSub = detail::arbi_has_sub<MODE>();

    static_assert(TileK == 128, "ArbiWeightLoader operates on H_128 K=128 blocks");
    static_assert(TileN % Policy::kN == 0, "TileN must be a multiple of 8");
    static_assert(
        std::is_same_v<Policy, MmaPolicyBf16> || std::is_same_v<Policy, MmaPolicyInt8>,
        "ArbiWeightLoader supports MmaPolicyBf16 and MmaPolicyInt8");

    const uint8_t* w_main = nullptr;
    const uint8_t* w_aux1 = nullptr;   // SB256_K32_5B hi-bit plane
    const uint8_t* w_aux2 = nullptr;   // reserved
    const half* w_scale = nullptr;     // K=128: [E, N, K/128]; SB256: [E, N, K/256]
    const uint8_t* w_sub = nullptr;    // SB256 only: [E, N, K/32]
    const float* a_scale = nullptr;    // INT8 only: [K/128, M_total] or [K/32, M_total]
    const uint32_t* cb_gmem = nullptr; // VQ4D / SB256_5B codebook in GMEM
    const uint32_t* sCB = nullptr;     // VQ4D / SB256_5B codebook in SMEM
    uint32_t L0 = 0;
    uint32_t L1 = 0;
    uint32_t L2 = 0;
    uint32_t L3 = 0;
    int N_dim = 0;
    int K_dim = 0;
    int M_total = 0;

    __device__ __forceinline__ void load_codebook(
        uint32_t* __restrict__ dst_cb, int tid, int num_threads) const
    {
        if constexpr (kCbWords > 0) {
            for (int i = tid; i < kCbWords; i += num_threads) {
                dst_cb[i] = cb_gmem[i];
            }
        }
    }

    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_stage);
        const int64_t expert_row_off = static_cast<int64_t>(expert_id) * N;
        const int kt = k_start >> 7;
        const int n_k128 = K >> 7;

        if constexpr (MODE == MODE_PRMT_4B || MODE == MODE_SB256_K32_4B) {
            // 64 bytes per N-row = 4 x 16B chunks, XOR-swizzled by ((r >> 1) & 3)
            // so 8 consecutive rows land on 8 disjoint 4-bank groups (0 bank conflicts).
            constexpr int kChunksPerRow = 4;
            constexpr int kTotalChunks = TileN * kChunksPerRow;
            const int64_t row_stride_b = static_cast<int64_t>(K) >> 1;
            const int64_t k_off_b = static_cast<int64_t>(k_start) >> 1;
            #pragma unroll
            for (int idx = tid; idx < kTotalChunks; idx += num_threads) {
                const int r = idx >> 2;
                const int c = idx & 3;
                const int sc = c ^ ((r >> 1) & 3);
                const int gn = n_start + r;
                const uint8_t* src = w_main + (expert_row_off + gn) * row_stride_b + k_off_b + (c << 4);
                cp_async_16(dst_base + (((r << 2) + sc) << 4), src, gn < N);
            }
        } else if constexpr (MODE == MODE_PRMT_3B) {
            // 48 bytes per N-row = 3 x 16B chunks (16B aligned when K % 128 == 0).
            constexpr int kChunksPerRow = 3;
            constexpr int kTotalChunks = TileN * kChunksPerRow;
            const int64_t row_stride_b = static_cast<int64_t>(n_k128) * 48;
            const int64_t k_off_b = static_cast<int64_t>(kt) * 48;
            for (int idx = tid; idx < kTotalChunks; idx += num_threads) {
                const int r = idx / 3;
                const int c = idx % 3;
                const int gn = n_start + r;
                const uint8_t* src = w_main + (expert_row_off + gn) * row_stride_b + k_off_b + (c << 4);
                cp_async_16(dst_base + (idx << 4), src, gn < N);
            }
        } else if constexpr (MODE == MODE_SB256_K32_5B) {
            // 64B w_main (4 x 16B) + 16B w_aux1 (1 x 16B) per N-row.
            constexpr int kMainChunks = TileN * 4;
            const int64_t main_stride = static_cast<int64_t>(K) >> 1;
            const int64_t main_k_off = static_cast<int64_t>(k_start) >> 1;
            for (int idx = tid; idx < kMainChunks; idx += num_threads) {
                const int r = idx >> 2;
                const int c = idx & 3;
                const int gn = n_start + r;
                const uint8_t* src = w_main + (expert_row_off + gn) * main_stride + main_k_off + (c << 4);
                cp_async_16(dst_base + (idx << 4), src, gn < N);
            }
            uint8_t* aux_dst = dst_base + TileN * 64;
            const int64_t aux_stride = static_cast<int64_t>(K) >> 3;
            const int64_t aux_k_off = static_cast<int64_t>(k_start) >> 3;
            for (int r = tid; r < TileN; r += num_threads) {
                const int gn = n_start + r;
                const uint8_t* src = w_aux1 + (expert_row_off + gn) * aux_stride + aux_k_off;
                cp_async_16(aux_dst + (r << 4), src, gn < N);
            }
        } else if constexpr (MODE == MODE_VQ4D_512) {
            // 52 bytes per N-row = 13 x 4B chunks (4B aligned).
            constexpr int kWordsPerRow = 13;
            constexpr int kTotalWords = TileN * kWordsPerRow;
            const int64_t row_stride_b = static_cast<int64_t>(n_k128) * 52;
            const int64_t k_off_b = static_cast<int64_t>(kt) * 52;
            for (int idx = tid; idx < kTotalWords; idx += num_threads) {
                const int r = idx / kWordsPerRow;
                const int c = idx % kWordsPerRow;
                const int gn = n_start + r;
                const uint8_t* src = w_main + (expert_row_off + gn) * row_stride_b + k_off_b + (c << 2);
                detail::cp_async_4(dst_base + r * 52 + (c << 2), src, gn < N);
            }
        } else {
            // MODE_VQ4D_1024: 56 bytes per N-row = 7 x 8B chunks (8B aligned).
            constexpr int kChunksPerRow = 7;
            constexpr int kTotalChunks = TileN * kChunksPerRow;
            const int64_t row_stride_b = static_cast<int64_t>(n_k128) * 56;
            const int64_t k_off_b = static_cast<int64_t>(kt) * 56;
            for (int idx = tid; idx < kTotalChunks; idx += num_threads) {
                const int r = idx / kChunksPerRow;
                const int c = idx % kChunksPerRow;
                const int gn = n_start + r;
                const uint8_t* src = w_main + (expert_row_off + gn) * row_stride_b + k_off_b + (c << 3);
                detail::cp_async_8(dst_base + r * 56 + (c << 3), src, gn < N);
            }
        }
    }

    __device__ __forceinline__ uint32_t unpack_4_from_smem(
        const void* smem_stage, int n_local, int k4_local) const
    {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(smem_stage);
        if constexpr (MODE == MODE_PRMT_4B || MODE == MODE_SB256_K32_4B) {
            const int chunk = k4_local >> 3;
            const int in_chunk = k4_local & 7;
            const int swz_chunk = chunk ^ ((n_local >> 1) & 3);
            const uint16_t* row16 = reinterpret_cast<const uint16_t*>(
                base + n_local * 64 + (swz_chunk << 4));
            const uint32_t sel4 = static_cast<uint32_t>(row16[in_chunk]);
            return detail::iq4_lut16_four(sel4, L0, L1, L2, L3);
        } else if constexpr (MODE == MODE_PRMT_3B) {
            const uint8_t* p = base + n_local * 48 + (k4_local >> 1) * 3;
            const uint32_t v24 = static_cast<uint32_t>(p[0])
                               | (static_cast<uint32_t>(p[1]) << 8)
                               | (static_cast<uint32_t>(p[2]) << 16);
            const uint32_t bits12 = (k4_local & 1) ? (v24 >> 12) : (v24 & 0xFFFu);
            const uint32_t sel4 = (bits12 & 0x7u)
                                | (((bits12 >> 3) & 0x7u) << 4)
                                | (((bits12 >> 6) & 0x7u) << 8)
                                | (((bits12 >> 9) & 0x7u) << 12);
            return detail::iq3_lut8_four(sel4, L0, L1);
        } else if constexpr (MODE == MODE_SB256_K32_5B) {
            const uint8_t* row_lo = base + n_local * 64;
            const uint8_t* row_hi = base + TileN * 64 + n_local * 16;
            const uint32_t b0 = row_lo[k4_local * 2];
            const uint32_t b1 = row_lo[k4_local * 2 + 1];
            const uint32_t hb = row_hi[k4_local >> 1];
            const uint32_t hi4 = (k4_local & 1) ? (hb >> 4) : (hb & 0xFu);
            const uint32_t i0 = (b0 & 0xFu) | ((hi4 & 1u) << 4);
            const uint32_t i1 = (b0 >> 4)   | (((hi4 >> 1) & 1u) << 4);
            const uint32_t i2 = (b1 & 0xFu) | (((hi4 >> 2) & 1u) << 4);
            const uint32_t i3 = (b1 >> 4)   | (((hi4 >> 3) & 1u) << 4);
            const int8_t* lut32 = reinterpret_cast<const int8_t*>(sCB);
            const uint32_t w0 = static_cast<uint8_t>(lut32[i0]);
            const uint32_t w1 = static_cast<uint8_t>(lut32[i1]);
            const uint32_t w2 = static_cast<uint8_t>(lut32[i2]);
            const uint32_t w3 = static_cast<uint8_t>(lut32[i3]);
            return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
        } else if constexpr (MODE == MODE_VQ4D_512) {
            const uint8_t* tp = base + n_local * 52;
            const uint32_t idx_lo = tp[k4_local];
            const uint32_t s_byte = tp[32 + (k4_local >> 1)];
            const uint32_t signs4 = (k4_local & 1) ? (s_byte >> 4) : (s_byte & 0xFu);
            const uint32_t hi_byte = tp[48 + (k4_local >> 3)];
            const uint32_t idx_hi = (hi_byte >> (k4_local & 7)) & 1u;
            const uint32_t mag4 = sCB[idx_lo | (idx_hi << 8)];
            return detail::vq4d_apply_signs(mag4, signs4);
        } else {
            // MODE_VQ4D_1024
            const uint8_t* tp = base + n_local * 56;
            const uint32_t idx_lo = tp[k4_local];
            const uint32_t s_byte = tp[32 + (k4_local >> 1)];
            const uint32_t signs4 = (k4_local & 1) ? (s_byte >> 4) : (s_byte & 0xFu);
            const uint32_t hi_byte = tp[48 + (k4_local >> 2)];
            const uint32_t idx_hi = (hi_byte >> ((k4_local & 3) << 1)) & 3u;
            const uint32_t mag4 = sCB[idx_lo | (idx_hi << 8)];
            return detail::vq4d_apply_signs(mag4, signs4);
        }
    }

    __device__ __forceinline__ void unpack_to_mma_b(
        typename Policy::BFrag& b_frag, const void* smem_stage,
        int n_sub, int k_sub, int lane_id) const
    {
        const int g = lane_id >> 2;  // 0..7 -> col within 8-col N sub-tile
        const int t = lane_id & 3;   // 0..3
        const int n_local = n_sub * Policy::kN + g;
        if constexpr (std::is_same_v<Policy, MmaPolicyInt8>) {
            const int k4_0 = k_sub * 8 + t;
            const int k4_1 = k4_0 + 4;
            b_frag.r[0] = unpack_4_from_smem(smem_stage, n_local, k4_0);
            b_frag.r[1] = unpack_4_from_smem(smem_stage, n_local, k4_1);
        } else {
            // MmaPolicyBf16: k_sub in 0..7 (each covers 16 K elements).
            const int k4_0 = k_sub * 4 + (t >> 1);
            const int k4_1 = k4_0 + 2;
            const int shift = (t & 1) << 4;
            const uint32_t w4_0 = unpack_4_from_smem(smem_stage, n_local, k4_0);
            const uint32_t w4_1 = unpack_4_from_smem(smem_stage, n_local, k4_1);
            b_frag.r[0] = detail::i8x2_to_bf16x2(w4_0 >> shift);
            b_frag.r[1] = detail::i8x2_to_bf16x2(w4_1 >> shift);
        }
    }

    __device__ __forceinline__ float load_w_scale_k128(int expert_id, int col, int kt) const
    {
        if (col >= N_dim) return 0.0f;
        const int64_t row = static_cast<int64_t>(expert_id) * N_dim + col;
        if constexpr (kHasSub) {
            const int n_k256 = K_dim >> 8;
            return __half2float(w_scale[row * n_k256 + (kt >> 1)]);
        } else {
            const int n_k128 = K_dim >> 7;
            return __half2float(w_scale[row * n_k128 + kt]);
        }
    }

    __device__ __forceinline__ float load_w_sub_k32(int expert_id, int col, int k32_idx) const
    {
        if constexpr (!kHasSub) {
            return 1.0f;
        } else {
            if (col >= N_dim) return 0.0f;
            const int64_t row = static_cast<int64_t>(expert_id) * N_dim + col;
            const int n_k32 = K_dim >> 5;
            return static_cast<float>(w_sub[row * n_k32 + k32_idx]);
        }
    }

    // WeightLoader concept method: K=128 scale application (for K=128 modes).
    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const typename Policy::AccFrag& frag,
        int expert_id, int m_row0, int m_row1,
        int n_col0, int k_tile_idx) const
    {
        const float ws0 = load_w_scale_k128(expert_id, n_col0, k_tile_idx);
        const float ws1 = load_w_scale_k128(expert_id, n_col0 + 1, k_tile_idx);
        if constexpr (std::is_same_v<Policy, MmaPolicyBf16>) {
            acc_f32[0] += frag.r[0] * ws0;
            acc_f32[1] += frag.r[1] * ws1;
            acc_f32[2] += frag.r[2] * ws0;
            acc_f32[3] += frag.r[3] * ws1;
        } else {
            const float as0 = (a_scale != nullptr && m_row0 < M_total)
                            ? a_scale[static_cast<int64_t>(k_tile_idx) * M_total + m_row0]
                            : 0.0f;
            const float as1 = (a_scale != nullptr && m_row1 < M_total)
                            ? a_scale[static_cast<int64_t>(k_tile_idx) * M_total + m_row1]
                            : 0.0f;
            acc_f32[0] += static_cast<float>(frag.r[0]) * (as0 * ws0);
            acc_f32[1] += static_cast<float>(frag.r[1]) * (as0 * ws1);
            acc_f32[2] += static_cast<float>(frag.r[2]) * (as1 * ws0);
            acc_f32[3] += static_cast<float>(frag.r[3]) * (as1 * ws1);
        }
    }

    // K=32 scale application (for SB256 K=32 modes and K=32 a_scale).
    __device__ __forceinline__ void apply_k32_scale(
        float (&acc_f32)[4], const typename Policy::AccFrag& frag,
        int expert_id, int m_row0, int m_row1,
        int n_col0, int k32_idx, float ws0, float ws1) const
    {
        float eff0 = ws0;
        float eff1 = ws1;
        if constexpr (kHasSub) {
            eff0 *= load_w_sub_k32(expert_id, n_col0, k32_idx);
            eff1 *= load_w_sub_k32(expert_id, n_col0 + 1, k32_idx);
        }
        if constexpr (std::is_same_v<Policy, MmaPolicyBf16>) {
            acc_f32[0] += frag.r[0] * eff0;
            acc_f32[1] += frag.r[1] * eff1;
            acc_f32[2] += frag.r[2] * eff0;
            acc_f32[3] += frag.r[3] * eff1;
        } else {
            const float as0 = (a_scale != nullptr && m_row0 < M_total)
                            ? a_scale[static_cast<int64_t>(k32_idx) * M_total + m_row0]
                            : 0.0f;
            const float as1 = (a_scale != nullptr && m_row1 < M_total)
                            ? a_scale[static_cast<int64_t>(k32_idx) * M_total + m_row1]
                            : 0.0f;
            acc_f32[0] += static_cast<float>(frag.r[0]) * (as0 * eff0);
            acc_f32[1] += static_cast<float>(frag.r[1]) * (as0 * eff1);
            acc_f32[2] += static_cast<float>(frag.r[2]) * (as1 * eff0);
            acc_f32[3] += static_cast<float>(frag.r[3]) * (as1 * eff1);
        }
    }
};

// Compile-time verification that all 6 modes x both policies satisfy WeightLoader.
static_assert(WeightLoader<ArbiWeightLoader<MODE_PRMT_3B, MmaPolicyBf16, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_VQ4D_512, MmaPolicyBf16, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_VQ4D_1024, MmaPolicyBf16, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_PRMT_4B, MmaPolicyBf16, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_SB256_K32_4B, MmaPolicyBf16, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_SB256_K32_5B, MmaPolicyBf16, 64, 128>>);

static_assert(WeightLoader<ArbiWeightLoader<MODE_PRMT_3B, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_VQ4D_512, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_VQ4D_1024, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_PRMT_4B, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_SB256_K32_4B, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<ArbiWeightLoader<MODE_SB256_K32_5B, MmaPolicyInt8, 64, 128>>);

// ---------------------------------------------------------------------------
// SMEM sizing helper (stage_smem aliases acc_smem; sCB persists at the end).
// ---------------------------------------------------------------------------
template <int MODE, typename Policy, int TileM, int TileN, int Stages>
__host__ __device__ constexpr int arbi_streamk_cb_offset()
{
    constexpr int kTileK = 128;
    constexpr int kASmem = TileM * kTileK * static_cast<int>(sizeof(typename Policy::AType));
    constexpr int kBSmem = ArbiWeightLoader<MODE, Policy, TileN, kTileK>::kSmemBytes;
    constexpr int kStageBytes = ((kASmem + 15) & ~15) + kBSmem;
    constexpr int kPipeBytes = Stages * kStageBytes;
    constexpr int kAccBytes = TileM * TileN * static_cast<int>(sizeof(float));
    constexpr int kWorkBytes = (kPipeBytes > kAccBytes) ? kPipeBytes : kAccBytes;
    return (kWorkBytes + 15) & ~15;
}

template <int MODE, typename Policy, int TileM, int TileN, int Stages>
__host__ __device__ constexpr int arbi_streamk_smem_bytes()
{
    constexpr int kWorkAligned = arbi_streamk_cb_offset<MODE, Policy, TileM, TileN, Stages>();
    constexpr int kCbBytes = detail::arbi_cb_words<MODE>() * static_cast<int>(sizeof(uint32_t));
    return kWorkAligned + kCbBytes;
}

// SMEM sizing for zero-acc_smem register-epilogue INT8 prefill kernel
// (stages A + packed B + optional SMEM a_scale; fits 2 CTAs/SM on 64x128s3 & 128x128s2!).
template <int MODE, int TileM, int TileN, int Stages>
__host__ __device__ constexpr int arbi_streamk_reg_smem_bytes()
{
    constexpr int kTileK = 128;
    constexpr int kASmem = TileM * kTileK;
    constexpr int kBSmem = ArbiWeightLoader<MODE, MmaPolicyInt8, TileN, kTileK>::kSmemBytes;
    constexpr int kAScaleSmem = (TileM <= 128) ? (TileM * static_cast<int>(sizeof(float))) : 0;
    constexpr int kStageBytes = ((kASmem + 15) & ~15) + kBSmem + kAScaleSmem;
    constexpr int kPipeAligned = (Stages * kStageBytes + 15) & ~15;
    constexpr int kCbBytes = detail::arbi_cb_words<MODE>() * static_cast<int>(sizeof(uint32_t));
    return kPipeAligned + kCbBytes;
}

template <int MODE, int TileM, int TileN, int Stages>
__host__ __device__ constexpr int arbi_streamk_reg_cb_offset()
{
    constexpr int kTileK = 128;
    constexpr int kASmem = TileM * kTileK;
    constexpr int kBSmem = ArbiWeightLoader<MODE, MmaPolicyInt8, TileN, kTileK>::kSmemBytes;
    constexpr int kAScaleSmem = (TileM <= 128) ? (TileM * static_cast<int>(sizeof(float))) : 0;
    constexpr int kStageBytes = ((kASmem + 15) & ~15) + kBSmem + kAScaleSmem;
    return (Stages * kStageBytes + 15) & ~15;
}

// ---------------------------------------------------------------------------
// Skinny Verify BF16 K-slice Runner (M <= 16, TileM = 16, TileK = 128)
// ---------------------------------------------------------------------------
// Uses XOR-swizzled SMEM + ldmatrix.x4 for BF16 A, cp.async double-buffered
// packed B, register-only INT8->BF16 unpack, and FP32 accumulation.
// stage_smem and acc_smem may alias the same SMEM buffer.
template <int TileN, int NumWarps, int Stages, int MODE>
__device__ __forceinline__ void streamk_arbi_run_bf16_k_slice(
    const __nv_bfloat16* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int expert_id,
    int n_start,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const ArbiWeightLoader<MODE, MmaPolicyBf16, TileN, 128>& loader,
    uint8_t* __restrict__ stage_smem,
    float* __restrict__ acc_smem)
{
    using Policy = MmaPolicyBf16;
    using Loader = ArbiWeightLoader<MODE, Policy, TileN, 128>;
    constexpr int TileM = 16;
    constexpr int TileK = 128;
    constexpr int kNumThreads = NumWarps * 32;
    constexpr int kASmemBytes = TileM * TileK * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kBOffset = (kASmemBytes + 15) & ~15;
    constexpr int kStageBytes = kBOffset + Loader::kSmemBytes;
    static_assert(
        Stages * kStageBytes <= arbi_streamk_cb_offset<MODE, Policy, TileM, TileN, Stages>(),
        "bf16 stage pipeline overlaps sCB");
    constexpr int kNSub = TileN / Policy::kN;  // 4 (TileN=32) or 8 (TileN=64)
    static_assert(kNSub % NumWarps == 0, "kNSub must be divisible by NumWarps");
    constexpr int kNIters = kNSub / NumWarps;  // 1 or 2

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Mma16x8Coords coords = mma_16x8_coords(lane);

    if (k_tile_start >= k_tile_end) {
        for (int e = tid; e < TileM * TileN; e += kNumThreads) {
            acc_smem[e] = 0.0f;
        }
        __syncthreads();
        return;
    }

    float f_acc[kNIters][4];
    #pragma unroll
    for (int ni = 0; ni < kNIters; ++ni) {
        f_acc[ni][0] = 0.0f;
        f_acc[ni][1] = 0.0f;
        f_acc[ni][2] = 0.0f;
        f_acc[ni][3] = 0.0f;
    }

    // Prologue: fill up to (Stages - 1) pipeline stages.
    const int num_kt = k_tile_end - k_tile_start;
    const int prefetch_cnt = (num_kt < Stages) ? num_kt : (Stages - 1);
    for (int p = 0; p < prefetch_cnt; ++p) {
        uint8_t* st = stage_smem + p * kStageBytes;
        const int k_off = (k_tile_start + p) * TileK;
        detail::load_a_tile_swizzled_async<__nv_bfloat16, TileM, TileK, kNumThreads>(
            st, A, ld_a, row_base, m_valid, k_off, K, tid);
        loader.load_tile_async(st + kBOffset, expert_id, n_start, k_off, N, K, tid, kNumThreads);
        cp_async_commit_group();
    }

    for (int step = 0; step < num_kt; ++step) {
        const int kt = k_tile_start + step;
        const int cur = step % Stages;
        const int next_step = step + prefetch_cnt;
        if (next_step < num_kt) {
            const int nxt = next_step % Stages;
            uint8_t* sn = stage_smem + nxt * kStageBytes;
            const int k_off = (k_tile_start + next_step) * TileK;
            detail::load_a_tile_swizzled_async<__nv_bfloat16, TileM, TileK, kNumThreads>(
                sn, A, ld_a, row_base, m_valid, k_off, K, tid);
            loader.load_tile_async(sn + kBOffset, expert_id, n_start, k_off, N, K, tid, kNumThreads);
            cp_async_commit_group();
            cp_async_wait_group<Stages - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const uint8_t* smem_a = stage_smem + cur * kStageBytes;
        const void* smem_b = smem_a + kBOffset;

        // Preload w_scale for this K=128 block.
        float ws0[kNIters], ws1[kNIters];
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int n_sub = warp * kNIters + ni;
            const int col0 = n_start + n_sub * 8 + coords.col0;
            ws0[ni] = loader.load_w_scale_k128(expert_id, col0, kt);
            ws1[ni] = loader.load_w_scale_k128(expert_id, col0 + 1, kt);
        }

        if constexpr (!Loader::kHasSub) {
            Policy::AccFrag frag[kNIters];
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                Policy::clear_acc(frag[ni]);
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                Policy::AFrag a_frag;
                detail::load_a_frag_swizzled<Policy, TileK>(a_frag, smem_a, 0, ks, lane);
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const int n_sub = warp * kNIters + ni;
                    Policy::BFrag b_frag;
                    loader.unpack_to_mma_b(b_frag, smem_b, n_sub, ks, lane);
                    Policy::mma(frag[ni], a_frag, b_frag, frag[ni]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                f_acc[ni][0] += frag[ni].r[0] * ws0[ni];
                f_acc[ni][1] += frag[ni].r[1] * ws1[ni];
                f_acc[ni][2] += frag[ni].r[2] * ws0[ni];
                f_acc[ni][3] += frag[ni].r[3] * ws1[ni];
            }
        } else {
            // SB256 K=32 modes: 4 K=32 sub-blocks, each = 2 m16n8k16 steps.
            #pragma unroll 1
            for (int k32 = 0; k32 < 4; ++k32) {
                Policy::AccFrag frag[kNIters];
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    Policy::clear_acc(frag[ni]);
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ks = k32 * 2 + h;
                    Policy::AFrag a_frag;
                    detail::load_a_frag_swizzled<Policy, TileK>(a_frag, smem_a, 0, ks, lane);
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        const int n_sub = warp * kNIters + ni;
                        Policy::BFrag b_frag;
                        loader.unpack_to_mma_b(b_frag, smem_b, n_sub, ks, lane);
                        Policy::mma(frag[ni], a_frag, b_frag, frag[ni]);
                    }
                }
                const int k32_idx = kt * 4 + k32;
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const int n_sub = warp * kNIters + ni;
                    const int col0 = n_start + n_sub * 8 + coords.col0;
                    loader.apply_k32_scale(
                        f_acc[ni], frag[ni], expert_id, 0, 0, col0, k32_idx, ws0[ni], ws1[ni]);
                }
            }
        }
        __syncthreads();
    }

    // Store register accumulators to acc_smem [16, TileN] (safe to alias stage_smem).
    #pragma unroll
    for (int ni = 0; ni < kNIters; ++ni) {
        const int n_sub = warp * kNIters + ni;
        const int c0 = n_sub * 8 + coords.col0;
        const int c1 = n_sub * 8 + coords.col1;
        acc_smem[coords.row0 * TileN + c0] = f_acc[ni][0];
        acc_smem[coords.row0 * TileN + c1] = f_acc[ni][1];
        acc_smem[coords.row1 * TileN + c0] = f_acc[ni][2];
        acc_smem[coords.row1 * TileN + c1] = f_acc[ni][3];
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Wide Verify & High-Roofline Prefill INT8 K-slice Runner (M > 16, TileK = 128)
// ---------------------------------------------------------------------------
// Register-tiled 2D warp decomposition (WarpsM x WarpsN):
//   - TileM=32,  TileN=64:  WarpsM=1, WarpsN=4 (128T) -> M_ITERS=2, N_ITERS=2
//   - TileM=64,  TileN=64:  WarpsM=2, WarpsN=4 (256T) -> M_ITERS=2, N_ITERS=2
//   - TileM=128, TileN=64:  WarpsM=2, WarpsN=4 (256T) -> M_ITERS=4, N_ITERS=2 (4x B reuse!)
//   - TileM=128, TileN=128: WarpsM=2, WarpsN=4 (256T) -> M_ITERS=4, N_ITERS=4 (4x B + 4x A reuse!)
// Uses XOR-swizzled SMEM + ldmatrix.x4 for A, double/triple-buffered cp.async
// for A & packed B, and full K=128 int32 accumulation when A_K128 && !HAS_SUB.
// stage_smem and acc_smem may alias the same SMEM buffer.
template <
    int TileM,
    int TileN,
    int WarpsM,
    int WarpsN,
    int Stages,
    int MODE,
    bool A_K128>
__device__ __forceinline__ void streamk_arbi_run_int8_k_slice(
    const int8_t* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int expert_id,
    int n_start,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const ArbiWeightLoader<MODE, MmaPolicyInt8, TileN, 128>& loader,
    uint8_t* __restrict__ stage_smem,
    float* __restrict__ acc_smem)
{
    using Policy = MmaPolicyInt8;
    using Loader = ArbiWeightLoader<MODE, Policy, TileN, 128>;
    constexpr int TileK = 128;
    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWM = TileM / WarpsM;
    constexpr int kWN = TileN / WarpsN;
    constexpr int kMIters = kWM / Policy::kM;
    constexpr int kNIters = kWN / Policy::kN;
    constexpr int kASmemBytes = TileM * TileK;
    constexpr int kBOffset = (kASmemBytes + 15) & ~15;
    constexpr int kStageBytes = kBOffset + Loader::kSmemBytes;
    static_assert(
        Stages * kStageBytes <= arbi_streamk_cb_offset<MODE, Policy, TileM, TileN, Stages>(),
        "int8 stage pipeline overlaps sCB");

    static_assert(TileM % (WarpsM * Policy::kM) == 0, "TileM must divide by WarpsM*16");
    static_assert(TileN % (WarpsN * Policy::kN) == 0, "TileN must divide by WarpsN*8");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WarpsN;
    const int wn = warp % WarpsN;
    const Mma16x8Coords coords = mma_16x8_coords(lane);

    if (k_tile_start >= k_tile_end) {
        for (int e = tid; e < TileM * TileN; e += kNumThreads) {
            acc_smem[e] = 0.0f;
        }
        __syncthreads();
        return;
    }

    float f_acc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            f_acc[mi][ni][0] = 0.0f;
            f_acc[mi][ni][1] = 0.0f;
            f_acc[mi][ni][2] = 0.0f;
            f_acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_kt = k_tile_end - k_tile_start;

    // Compile-time unrolled stage issuer (zero runtime loop, zero signed div/mod,
    // zero extra live pointer registers across the K-loop).
    constexpr int kAChunks = TileM * (TileK / 16);
    constexpr int kAIters = (kAChunks + kNumThreads - 1) / kNumThreads;
    constexpr bool kFastB4 = (MODE == MODE_PRMT_4B || MODE == MODE_SB256_K32_4B);
    constexpr int kBChunks = TileN * 4;
    constexpr int kBIters = kFastB4 ? ((kBChunks + kNumThreads - 1) / kNumThreads) : 1;

    const int64_t b_expert_row_off = static_cast<int64_t>(expert_id) * N;
    const int64_t b_row_stride = static_cast<int64_t>(K) >> 1;

    auto issue_stage = [&](uint8_t* stage_ptr, int rel_step) {
        const int k_off = (k_tile_start + rel_step) * TileK;
        #pragma unroll
        for (int it = 0; it < kAIters; ++it) {
            const uint32_t idx = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it * kNumThreads);
            if constexpr (kAChunks % kNumThreads != 0) {
                if (idx >= static_cast<uint32_t>(kAChunks)) break;
            }
            const uint32_t r = idx >> 3;  // TileK = 128 -> 8 x 16B chunks/row
            const uint32_t c = idx & 7u;
            const uint32_t sc = c ^ (r & 7u);
            const bool pred = (static_cast<int>(r) < m_valid);
            const int8_t* src = A + static_cast<int64_t>(row_base + static_cast<int>(r)) * ld_a
                              + k_off + (c << 4);
            cp_async_16(stage_ptr + (r << 7) + (sc << 4), src, pred);
        }
        if constexpr (kFastB4) {
            const int64_t k_off_b = static_cast<int64_t>(k_off) >> 1;
            uint8_t* b_dst_base = stage_ptr + kBOffset;
            #pragma unroll
            for (int it = 0; it < kBIters; ++it) {
                const uint32_t idx = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it * kNumThreads);
                if constexpr (kBChunks % kNumThreads != 0) {
                    if (idx >= static_cast<uint32_t>(kBChunks)) break;
                }
                const uint32_t r = idx >> 2;
                const uint32_t c = idx & 3u;
                const uint32_t sc = c ^ ((r >> 1) & 3u);
                const int gn = n_start + static_cast<int>(r);
                const uint8_t* src = loader.w_main + (b_expert_row_off + gn) * b_row_stride
                                   + k_off_b + (c << 4);
                cp_async_16(b_dst_base + (((r << 2) + sc) << 4), src, gn < N);
            }
        } else {
            loader.load_tile_async(
                stage_ptr + kBOffset, expert_id, n_start, k_off, N, K, tid, kNumThreads);
        }
    };

    const int prefetch_cnt = (num_kt < Stages) ? num_kt : (Stages - 1);
    for (int p = 0; p < prefetch_cnt; ++p) {
        issue_stage(stage_smem + p * kStageBytes, p);
        cp_async_commit_group();
    }

    // Biased int32->fp32 reinterpret constants (bit-exact for |sum| < 2^22;
    // max K=128 int8*int8 sum is 127*127*128 = 2,064,512 < 4,194,304).
    // Replaces quarter-rate I2F.F32.S32 with full-rate FADD on Ada & Blackwell.
    constexpr int32_t kI2fBiasBits = static_cast<int32_t>(0x4B400000u);
    constexpr float kI2fBias = 12582912.0f;

    // Single-bank m-outer walk when WarpsM == 1 and kMIters >= 4 (saves
    // (kMIters - 1) * kNIters * 4 registers so 1x8 / 1x4 tiles fit with 0 spills).
    constexpr bool kUseMSerial = (WarpsM == 1 && kMIters >= 4);

    #pragma unroll 1
    for (int step = 0; step < num_kt; ++step) {
        const int kt = k_tile_start + step;
        const int cur = step % Stages;
        const int next_step = step + (Stages - 1);

        if constexpr (Stages >= 3) {
            if (step + (Stages - 1) <= num_kt) {
                cp_async_wait_group<Stages - 2>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            if (next_step < num_kt) {
                issue_stage(stage_smem + (next_step % Stages) * kStageBytes, next_step);
                cp_async_commit_group();
            }
        } else {
            if (next_step < num_kt) {
                issue_stage(stage_smem + (next_step % Stages) * kStageBytes, next_step);
                cp_async_commit_group();
                cp_async_wait_group<Stages - 1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        const uint8_t* smem_a = stage_smem + cur * kStageBytes;
        const void* smem_b = smem_a + kBOffset;

        // Hoist w_scale loads BEFORE the MMA loop so global memory latency
        // hides 100% behind Tensor Core execution.
        float ws0[kNIters], ws1[kNIters];
        if constexpr (!Loader::kHasSub) {
            const int64_t n_k128 = static_cast<int64_t>(loader.K_dim >> 7);
            const half* ws_base = loader.w_scale + b_expert_row_off * n_k128 + kt;
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int col0 = n_start + (wn * kNIters + ni) * 8 + coords.col0;
                ws0[ni] = (col0 < loader.N_dim) ? __half2float(ws_base[col0 * n_k128]) : 0.0f;
                ws1[ni] = (col0 + 1 < loader.N_dim) ? __half2float(ws_base[(col0 + 1) * n_k128]) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int col0 = n_start + (wn * kNIters + ni) * 8 + coords.col0;
                ws0[ni] = loader.load_w_scale_k128(expert_id, col0, kt);
                ws1[ni] = loader.load_w_scale_k128(expert_id, col0 + 1, kt);
            }
        }

        if constexpr (A_K128 && !Loader::kHasSub) {
            const int m_warp_base = row_base + wm * kWM;
            const float* as_base = loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + m_warp_base;

            if constexpr (kUseMSerial) {
                // Single-bank M-outer walk: decode all 4 ks steps of B once,
                // reuse across all kMIters (8x B reuse!) processing 2 m-tiles
                // at a time (4 independent accumulators -> zero MMA RAW stalls!).
                Policy::BFrag bfk[4][kNIters];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        loader.unpack_to_mma_b(bfk[ks][ni], smem_b, wn * kNIters + ni, ks, lane);
                    }
                }

                constexpr int kMg = (kMIters % 2 == 0) ? 2 : 1;
                #pragma unroll
                for (int mi0 = 0; mi0 < kMIters; mi0 += kMg) {
                    float as0_g[kMg], as1_g[kMg];
                    Policy::AFrag a_frag[2][kMg];
                    #pragma unroll
                    for (int g = 0; g < kMg; ++g) {
                        const int mi = mi0 + g;
                        const int r0 = mi * 16 + coords.row0;
                        const int r1 = mi * 16 + coords.row1;
                        as0_g[g] = (m_warp_base + r0 < loader.M_total) ? as_base[r0] : 0.0f;
                        as1_g[g] = (m_warp_base + r1 < loader.M_total) ? as_base[r1] : 0.0f;
                        detail::load_a_frag_swizzled<Policy, TileK>(
                            a_frag[0][g], smem_a, wm * kMIters + mi, 0, lane);
                    }

                    Policy::AccFrag i_acc[kMg][kNIters];
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int cb = ks & 1;
                        const int nb = cb ^ 1;
                        #pragma unroll
                        for (int g = 0; g < kMg; ++g) {
                            if (ks < 3) {
                                detail::load_a_frag_swizzled<Policy, TileK>(
                                    a_frag[nb][g], smem_a, wm * kMIters + mi0 + g, ks + 1, lane);
                            }
                            #pragma unroll
                            for (int ni = 0; ni < kNIters; ++ni) {
                                if (ks == 0) {
                                    Policy::mma_c(i_acc[g][ni], a_frag[cb][g], bfk[0][ni], kI2fBiasBits);
                                } else {
                                    Policy::mma(i_acc[g][ni], a_frag[cb][g], bfk[ks][ni], i_acc[g][ni]);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int g = 0; g < kMg; ++g) {
                        const int mi = mi0 + g;
                        const float as0 = as0_g[g];
                        const float as1 = as1_g[g];
                        #pragma unroll
                        for (int ni = 0; ni < kNIters; ++ni) {
                            const float s00 = as0 * ws0[ni];
                            const float s01 = as0 * ws1[ni];
                            const float s10 = as1 * ws0[ni];
                            const float s11 = as1 * ws1[ni];
                            const float v0 = __uint_as_float(static_cast<uint32_t>(i_acc[g][ni].r[0])) - kI2fBias;
                            const float v1 = __uint_as_float(static_cast<uint32_t>(i_acc[g][ni].r[1])) - kI2fBias;
                            const float v2 = __uint_as_float(static_cast<uint32_t>(i_acc[g][ni].r[2])) - kI2fBias;
                            const float v3 = __uint_as_float(static_cast<uint32_t>(i_acc[g][ni].r[3])) - kI2fBias;
                            f_acc[mi][ni][0] = fmaf(v0, s00, f_acc[mi][ni][0]);
                            f_acc[mi][ni][1] = fmaf(v1, s01, f_acc[mi][ni][1]);
                            f_acc[mi][ni][2] = fmaf(v2, s10, f_acc[mi][ni][2]);
                            f_acc[mi][ni][3] = fmaf(v3, s11, f_acc[mi][ni][3]);
                        }
                    }
                }
            } else {
                // Hoist a_scale loads BEFORE the MMA loop (1 base ptr + constant offsets).
                float as0_arr[kMIters], as1_arr[kMIters];
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    const int r0 = mi * 16 + coords.row0;
                    const int r1 = mi * 16 + coords.row1;
                    as0_arr[mi] = (m_warp_base + r0 < loader.M_total) ? as_base[r0] : 0.0f;
                    as1_arr[mi] = (m_warp_base + r1 < loader.M_total) ? as_base[r1] : 0.0f;
                }
                // Software-pipelined DBUF K-outer path:
                // Double-buffer a_frag[2][kMIters] and b_frag[2][kNIters], preload ks=0,
                // then interleave ldmatrix + B-unpack for ks+1 with MMA for ks!
                Policy::AccFrag i_acc[kMIters][kNIters];
                Policy::AFrag a_frag[2][kMIters];
                Policy::BFrag b_frag[2][kNIters];

                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    detail::load_a_frag_swizzled<Policy, TileK>(
                        a_frag[0][mi], smem_a, wm * kMIters + mi, 0, lane);
                }
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    loader.unpack_to_mma_b(b_frag[0][ni], smem_b, wn * kNIters + ni, 0, lane);
                }

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int cb = ks & 1;
                    const int nb = cb ^ 1;
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        if (ks < 3) {
                            loader.unpack_to_mma_b(
                                b_frag[nb][ni], smem_b, wn * kNIters + ni, ks + 1, lane);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < kMIters; ++mi) {
                            if (ks == 0) {
                                Policy::mma_c(
                                    i_acc[mi][ni], a_frag[cb][mi], b_frag[cb][ni], kI2fBiasBits);
                            } else {
                                Policy::mma(
                                    i_acc[mi][ni], a_frag[cb][mi], b_frag[cb][ni], i_acc[mi][ni]);
                            }
                            if (ks < 3 && ni == 0) {
                                detail::load_a_frag_swizzled<Policy, TileK>(
                                    a_frag[nb][mi], smem_a, wm * kMIters + mi, ks + 1, lane);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    const float as0 = as0_arr[mi];
                    const float as1 = as1_arr[mi];
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        const float s00 = as0 * ws0[ni];
                        const float s01 = as0 * ws1[ni];
                        const float s10 = as1 * ws0[ni];
                        const float s11 = as1 * ws1[ni];
                        const float v0 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[0])) - kI2fBias;
                        const float v1 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[1])) - kI2fBias;
                        const float v2 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[2])) - kI2fBias;
                        const float v3 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[3])) - kI2fBias;
                        f_acc[mi][ni][0] = fmaf(v0, s00, f_acc[mi][ni][0]);
                        f_acc[mi][ni][1] = fmaf(v1, s01, f_acc[mi][ni][1]);
                        f_acc[mi][ni][2] = fmaf(v2, s10, f_acc[mi][ni][2]);
                        f_acc[mi][ni][3] = fmaf(v3, s11, f_acc[mi][ni][3]);
                    }
                }
            }
        } else {
            // Exact K=32 activation scale & SB256 sub-scale path (with biased drain).
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k32_idx = kt * 4 + ks;
                Policy::AFrag a_frag[kMIters];
                float as0_arr[kMIters], as1_arr[kMIters];
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    const int m_sub = wm * kMIters + mi;
                    detail::load_a_frag_swizzled<Policy, TileK>(a_frag[mi], smem_a, m_sub, ks, lane);
                    const int gr0 = row_base + wm * kWM + mi * 16 + coords.row0;
                    const int gr1 = row_base + wm * kWM + mi * 16 + coords.row1;
                    as0_arr[mi] = (gr0 < loader.M_total)
                                ? loader.a_scale[static_cast<int64_t>(k32_idx) * loader.M_total + gr0]
                                : 0.0f;
                    as1_arr[mi] = (gr1 < loader.M_total)
                                ? loader.a_scale[static_cast<int64_t>(k32_idx) * loader.M_total + gr1]
                                : 0.0f;
                }
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const int n_sub = wn * kNIters + ni;
                    Policy::BFrag b_frag;
                    loader.unpack_to_mma_b(b_frag, smem_b, n_sub, ks, lane);
                    float eff0 = ws0[ni];
                    float eff1 = ws1[ni];
                    if constexpr (Loader::kHasSub) {
                        const int col0 = n_start + n_sub * 8 + coords.col0;
                        eff0 *= loader.load_w_sub_k32(expert_id, col0, k32_idx);
                        eff1 *= loader.load_w_sub_k32(expert_id, col0 + 1, k32_idx);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < kMIters; ++mi) {
                        Policy::AccFrag frag;
                        Policy::mma_c(frag, a_frag[mi], b_frag, kI2fBiasBits);
                        const float v0 = __uint_as_float(static_cast<uint32_t>(frag.r[0])) - kI2fBias;
                        const float v1 = __uint_as_float(static_cast<uint32_t>(frag.r[1])) - kI2fBias;
                        const float v2 = __uint_as_float(static_cast<uint32_t>(frag.r[2])) - kI2fBias;
                        const float v3 = __uint_as_float(static_cast<uint32_t>(frag.r[3])) - kI2fBias;
                        f_acc[mi][ni][0] = fmaf(v0, as0_arr[mi] * eff0, f_acc[mi][ni][0]);
                        f_acc[mi][ni][1] = fmaf(v1, as0_arr[mi] * eff1, f_acc[mi][ni][1]);
                        f_acc[mi][ni][2] = fmaf(v2, as1_arr[mi] * eff0, f_acc[mi][ni][2]);
                        f_acc[mi][ni][3] = fmaf(v3, as1_arr[mi] * eff1, f_acc[mi][ni][3]);
                    }
                }
            }
        }
        if constexpr (Stages < 3) {
            __syncthreads();
        }
    }

    if constexpr (Stages >= 3) {
        // Ensure all warps finish reading the final stage_smem before acc_smem aliases it.
        __syncthreads();
    }

    // Store register accumulators to acc_smem [TileM, TileN] (safe to alias stage_smem).
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        const int r0 = wm * kWM + mi * 16 + coords.row0;
        const int r1 = wm * kWM + mi * 16 + coords.row1;
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            const int n_sub = wn * kNIters + ni;
            const int c0 = n_sub * 8 + coords.col0;
            const int c1 = n_sub * 8 + coords.col1;
            acc_smem[r0 * TileN + c0] = f_acc[mi][ni][0];
            acc_smem[r0 * TileN + c1] = f_acc[mi][ni][1];
            acc_smem[r1 * TileN + c0] = f_acc[mi][ni][2];
            acc_smem[r1 * TileN + c1] = f_acc[mi][ni][3];
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// High-Roofline 2-CTA/SM Register-Epilogue INT8 K-slice Runner (TileM=128, TileN=128)
// ---------------------------------------------------------------------------
// Designed specifically to achieve 2 CTAs/SM on sm_89 (4090) & sm_120 (5090):
// - WarpsM = 1, WarpsN = 4 (128 threads/CTA -> up to 255 regs/thread at 2 CTAs/SM!)
// - Stages = 2 with SMEM-staged a_scale (49.0 KiB/CTA <= 49.5 KiB -> 2 CTAs/SM!)
// - Zero 64 KiB acc_smem: whole units write directly from registers to BF16 C,
//   cut units spill directly from registers to ws.partial_acc via __stcg.
// - Single-bank MSERIAL walk: decodes B once per CTA (8x B reuse across 8 m-tiles)
//   with 4 independent int32 accumulators (kNIters = 4 -> zero MMA RAW stalls!)
//   and biased int32->fp32 reinterpret drain (0 quarter-rate I2F).
template <
    int TileM,
    int TileN,
    int WarpsM,
    int WarpsN,
    int Stages,
    int MODE>
__device__ __forceinline__ void streamk_arbi_run_int8_k_slice_reg(
    const int8_t* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int expert_id,
    int n_start,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const ArbiWeightLoader<MODE, MmaPolicyInt8, TileN, 128>& loader,
    uint8_t* __restrict__ stage_smem,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ partial_dst)
{
    using Policy = MmaPolicyInt8;
    using Loader = ArbiWeightLoader<MODE, Policy, TileN, 128>;
    static_assert(!Loader::kHasSub, "Register-epilogue runner is for K=128 modes");
    constexpr int TileK = 128;
    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWM = TileM / WarpsM;
    constexpr int kWN = TileN / WarpsN;
    constexpr int kMIters = kWM / Policy::kM;
    constexpr int kNIters = kWN / Policy::kN;
    constexpr int kASmemBytes = TileM * TileK;
    constexpr int kBOffset = (kASmemBytes + 15) & ~15;
    constexpr bool kStageAScale = (TileM <= 128);
    constexpr int kSOffset = kBOffset + Loader::kSmemBytes;
    constexpr int kAScaleBytes = kStageAScale ? (TileM * static_cast<int>(sizeof(float))) : 0;
    constexpr int kStageBytes = kSOffset + kAScaleBytes;
    static_assert(
        Stages * kStageBytes <= arbi_streamk_reg_cb_offset<MODE, TileM, TileN, Stages>(),
        "reg int8 stage pipeline overlaps sCB");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WarpsN;
    const int wn = warp % WarpsN;
    const Mma16x8Coords coords = mma_16x8_coords(lane);

    const int num_kt = k_tile_end - k_tile_start;
    constexpr int kAChunks = TileM * (TileK / 16);
    constexpr int kAIters = (kAChunks + kNumThreads - 1) / kNumThreads;
    constexpr bool kFastB4 = (MODE == MODE_PRMT_4B);
    constexpr int kBChunks = TileN * 4;
    constexpr int kBIters = kFastB4 ? ((kBChunks + kNumThreads - 1) / kNumThreads) : 1;

    const int64_t b_expert_row_off = static_cast<int64_t>(expert_id) * N;
    const int64_t b_row_stride = static_cast<int64_t>(K) >> 1;
    const int8_t* const a_tile_base = A + static_cast<int64_t>(row_base) * ld_a;
    const uint8_t* const b_tile_base = loader.w_main + (b_expert_row_off + n_start) * b_row_stride;

    auto issue_stage = [&](uint8_t* stage_ptr, int rel_step) {
        const int kt_cur = k_tile_start + rel_step;
        const int k_off = kt_cur * TileK;
        const int8_t* const a_k_base = a_tile_base + k_off;
        #pragma unroll 1
        for (int it = 0; it < kAIters; ++it) {
            const uint32_t idx = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it * kNumThreads);
            if constexpr (kAChunks % kNumThreads != 0) {
                if (idx >= static_cast<uint32_t>(kAChunks)) break;
            }
            const uint32_t r = idx >> 3;
            const uint32_t c = idx & 7u;
            const uint32_t sc = c ^ (r & 7u);
            const bool pred = (static_cast<int>(r) < m_valid);
            const int8_t* src = a_k_base + static_cast<int64_t>(r) * ld_a + (c << 4);
            cp_async_16(stage_ptr + (r << 7) + (sc << 4), src, pred);
        }
        if constexpr (kFastB4) {
            const uint8_t* const b_k_base = b_tile_base + (static_cast<int64_t>(k_off) >> 1);
            uint8_t* b_dst_base = stage_ptr + kBOffset;
            #pragma unroll
            for (int it = 0; it < kBIters; ++it) {
                const uint32_t idx = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it * kNumThreads);
                if constexpr (kBChunks % kNumThreads != 0) {
                    if (idx >= static_cast<uint32_t>(kBChunks)) break;
                }
                const uint32_t r = idx >> 2;
                const uint32_t c = idx & 3u;
                const uint32_t sc = c ^ ((r >> 1) & 3u);
                const bool pred = (n_start + static_cast<int>(r) < N);
                const uint8_t* src = b_k_base + static_cast<int64_t>(r) * b_row_stride + (c << 4);
                cp_async_16(b_dst_base + (((r << 2) + sc) << 4), src, pred);
            }
        } else {
            loader.load_tile_async(
                stage_ptr + kBOffset, expert_id, n_start, k_off, N, K, tid, kNumThreads);
        }
        if constexpr (kStageAScale) {
            if (tid < TileM) {
                const int gr = row_base + tid;
                const float* src_s = loader.a_scale + static_cast<int64_t>(kt_cur) * loader.M_total + gr;
                detail::cp_async_4(stage_ptr + kSOffset + (tid << 2), src_s, gr < loader.M_total);
            }
        }
    };

    const int prefetch_cnt = (num_kt < Stages) ? num_kt : (Stages - 1);
    #pragma unroll 1
    for (int p = 0; p < prefetch_cnt; ++p) {
        issue_stage(stage_smem + p * kStageBytes, p);
        cp_async_commit_group();
    }

    float f_acc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) {
            f_acc[mi][ni][0] = 0.0f;
            f_acc[mi][ni][1] = 0.0f;
            f_acc[mi][ni][2] = 0.0f;
            f_acc[mi][ni][3] = 0.0f;
        }
    }

    constexpr int32_t kI2fBiasBits = static_cast<int32_t>(0x4B400000u);
    constexpr float kI2fBias = 12582912.0f;
    const int64_t n_k128 = static_cast<int64_t>(loader.K_dim >> 7);

    // Software-pipeline w_scale across K-tiles (when kWN == 32, 1 LDG.U16 per lane):
    // preload step=0 w_scale before the K-loop, then prefetch step+1 right after mi==0
    // consumes step's w_scale -> hides 100% of GMEM/L2 latency behind 112 MMAs!
    const int my_col_32 = n_start + wn * 32 + lane;
    const bool my_col_valid = (my_col_32 < loader.N_dim);
    const half* const my_ws_row =
        loader.w_scale + (b_expert_row_off + (my_col_valid ? my_col_32 : 0)) * n_k128;
    float my_ws_pipe = (kWN == 32 && my_col_valid && num_kt > 0)
        ? __half2float(my_ws_row[k_tile_start])
        : 0.0f;

    #pragma unroll 1
    for (int step = 0; step < num_kt; ++step) {
        const int kt = k_tile_start + step;
        const int cur = step % Stages;
        const int next_step = step + (Stages - 1);

        if constexpr (Stages >= 3) {
            if (step + (Stages - 1) <= num_kt) {
                cp_async_wait_group<Stages - 2>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            if (next_step < num_kt) {
                issue_stage(stage_smem + (next_step % Stages) * kStageBytes, next_step);
                cp_async_commit_group();
            }
        } else {
            if (next_step < num_kt) {
                issue_stage(stage_smem + (next_step % Stages) * kStageBytes, next_step);
                cp_async_commit_group();
                cp_async_wait_group<Stages - 1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        const uint8_t* smem_a = stage_smem + cur * kStageBytes;
        const void* smem_b = smem_a + kBOffset;
        const float* smem_s = reinterpret_cast<const float*>(smem_a + kSOffset);
        const int m_warp_base = row_base + wm * kWM;
        const float* as_base = loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + m_warp_base;

        float my_ws = my_ws_pipe;
        float ws0[kNIters], ws1[kNIters];
        if constexpr (kWN != 32) {
            const half* ws_base = loader.w_scale + b_expert_row_off * n_k128 + kt;
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int col0 = n_start + (wn * kNIters + ni) * 8 + coords.col0;
                ws0[ni] = (col0 < loader.N_dim) ? __half2float(ws_base[static_cast<int64_t>(col0) * n_k128]) : 0.0f;
                ws1[ni] = (col0 + 1 < loader.N_dim) ? __half2float(ws_base[static_cast<int64_t>(col0 + 1) * n_k128]) : 0.0f;
            }
        } else if (step + 1 < num_kt && my_col_valid) {
            // Prefetch next K-tile's w_scale right now (hidden behind ALL 128 MMAs!).
            my_ws_pipe = __half2float(my_ws_row[kt + 1]);
        }

        if constexpr (kMIters <= 2) {
            // K-outer DBUF path (for 256T / 512T 16-warps/SM configs like 64x128 2x4 s3):
            // Double-buffers A across ks and B across ni, interleaving unpack_to_mma_b +
            // ldmatrix with mma.sync.aligned.m16n8k32 so ALU/SMEM latency hides behind TC!
            Policy::AccFrag i_acc[kMIters][kNIters];
            Policy::AFrag a_frag[2][kMIters];
            Policy::BFrag b_frag[2];

            // Preload ks=0 A fragments and (ks=0, ni=0) B fragment.
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                detail::load_a_frag_swizzled<Policy, TileK>(
                    a_frag[0][mi], smem_a, wm * kMIters + mi, 0, lane);
            }
            loader.unpack_to_mma_b(b_frag[0], smem_b, wn * kNIters, 0, lane);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ca = ks & 1;
                const int na = ca ^ 1;
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const int cb = ni & 1;
                    const int nb = cb ^ 1;
                    // Prefetch next B fragment before issuing current MMAs.
                    if (ni + 1 < kNIters) {
                        loader.unpack_to_mma_b(b_frag[nb], smem_b, wn * kNIters + ni + 1, ks, lane);
                    } else if (ks + 1 < 4) {
                        loader.unpack_to_mma_b(b_frag[nb], smem_b, wn * kNIters, ks + 1, lane);
                    }
                    // Prefetch next ks A fragments during ni == 0 (hidden behind MMAs).
                    if (ni == 0 && ks + 1 < 4) {
                        #pragma unroll
                        for (int mi = 0; mi < kMIters; ++mi) {
                            detail::load_a_frag_swizzled<Policy, TileK>(
                                a_frag[na][mi], smem_a, wm * kMIters + mi, ks + 1, lane);
                        }
                    }
                    #pragma unroll
                    for (int mi = 0; mi < kMIters; ++mi) {
                        if (ks == 0) {
                            Policy::mma_c(i_acc[mi][ni], a_frag[ca][mi], b_frag[cb], kI2fBiasBits);
                        } else {
                            Policy::mma(i_acc[mi][ni], a_frag[ca][mi], b_frag[cb], i_acc[mi][ni]);
                        }
                    }
                }
            }

            if constexpr (kWN == 32) {
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const int src_lane = ni * 8 + coords.col0;
                    ws0[ni] = __shfl_sync(0xffffffffu, my_ws, src_lane);
                    ws1[ni] = __shfl_sync(0xffffffffu, my_ws, src_lane + 1);
                }
            }

            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r0 = mi * 16 + coords.row0;
                const int r1 = mi * 16 + coords.row1;
                const float as0 = kStageAScale
                    ? smem_s[wm * kWM + r0]
                    : ((m_warp_base + r0 < loader.M_total) ? as_base[r0] : 0.0f);
                const float as1 = kStageAScale
                    ? smem_s[wm * kWM + r1]
                    : ((m_warp_base + r1 < loader.M_total) ? as_base[r1] : 0.0f);
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const float s00 = as0 * ws0[ni];
                    const float s01 = as0 * ws1[ni];
                    const float s10 = as1 * ws0[ni];
                    const float s11 = as1 * ws1[ni];
                    const float v0 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[0])) - kI2fBias;
                    const float v1 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[1])) - kI2fBias;
                    const float v2 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[2])) - kI2fBias;
                    const float v3 = __uint_as_float(static_cast<uint32_t>(i_acc[mi][ni].r[3])) - kI2fBias;
                    f_acc[mi][ni][0] = fmaf(v0, s00, f_acc[mi][ni][0]);
                    f_acc[mi][ni][1] = fmaf(v1, s01, f_acc[mi][ni][1]);
                    f_acc[mi][ni][2] = fmaf(v2, s10, f_acc[mi][ni][2]);
                    f_acc[mi][ni][3] = fmaf(v3, s11, f_acc[mi][ni][3]);
                }
            }
        } else {
            // M-outer MSERIAL path (for kMIters >= 4):
            // - Decode B lazily during mi == 0 (interleaved with mi == 0 MMAs) and reuse
            //   bfk[4][kNIters] across all kMIters (8x B-unpack amortization on 128x128!).
            // - Double-buffer a_frag[2] across ks so ldmatrix.x4 (~25-cycle SMEM latency)
            //   hides 100% behind the 4 MMAs of the current ks step.
            // - Use I2FP (int->float on ALU/XU pipe) + FMUL + FFMA (FMA pipe) instead of
            //   biased FADD + FMUL + FFMA, relieving 33% of FMA-pipe saturation.
            Policy::BFrag bfk[4][kNIters];

            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r0 = mi * 16 + coords.row0;
                const int r1 = mi * 16 + coords.row1;
                const float as0 = kStageAScale
                    ? smem_s[wm * kWM + r0]
                    : ((m_warp_base + r0 < loader.M_total) ? as_base[r0] : 0.0f);
                const float as1 = kStageAScale
                    ? smem_s[wm * kWM + r1]
                    : ((m_warp_base + r1 < loader.M_total) ? as_base[r1] : 0.0f);

                const int m_sub = wm * kMIters + mi;
                Policy::AccFrag i_acc[kNIters];
                Policy::AFrag a_frag[2];
                detail::load_a_frag_swizzled<Policy, TileK>(a_frag[0], smem_a, m_sub, 0, lane);

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ca = ks & 1;
                    const int na = ca ^ 1;
                    if (ks + 1 < 4) {
                        detail::load_a_frag_swizzled<Policy, TileK>(
                            a_frag[na], smem_a, m_sub, ks + 1, lane);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        if (mi == 0) {
                            loader.unpack_to_mma_b(bfk[ks][ni], smem_b, wn * kNIters + ni, ks, lane);
                        }
                        if (ks == 0) {
                            Policy::mma_c(i_acc[ni], a_frag[ca], bfk[0][ni], kI2fBiasBits);
                        } else {
                            Policy::mma(i_acc[ni], a_frag[ca], bfk[ks][ni], i_acc[ni]);
                        }
                    }
                }

                if constexpr (kWN == 32) {
                    if (mi == 0) {
                        #pragma unroll
                        for (int ni = 0; ni < kNIters; ++ni) {
                            const int src_lane = ni * 8 + coords.col0;
                            ws0[ni] = __shfl_sync(0xffffffffu, my_ws, src_lane);
                            ws1[ni] = __shfl_sync(0xffffffffu, my_ws, src_lane + 1);
                        }
                    }
                }

                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    const float s00 = as0 * ws0[ni];
                    const float s01 = as0 * ws1[ni];
                    const float s10 = as1 * ws0[ni];
                    const float s11 = as1 * ws1[ni];
                    const float v0 = __uint_as_float(static_cast<uint32_t>(i_acc[ni].r[0])) - kI2fBias;
                    const float v1 = __uint_as_float(static_cast<uint32_t>(i_acc[ni].r[1])) - kI2fBias;
                    const float v2 = __uint_as_float(static_cast<uint32_t>(i_acc[ni].r[2])) - kI2fBias;
                    const float v3 = __uint_as_float(static_cast<uint32_t>(i_acc[ni].r[3])) - kI2fBias;
                    f_acc[mi][ni][0] = fmaf(v0, s00, f_acc[mi][ni][0]);
                    f_acc[mi][ni][1] = fmaf(v1, s01, f_acc[mi][ni][1]);
                    f_acc[mi][ni][2] = fmaf(v2, s10, f_acc[mi][ni][2]);
                    f_acc[mi][ni][3] = fmaf(v3, s11, f_acc[mi][ni][3]);
                }
            }
        }
        if constexpr (Stages < 3) {
            __syncthreads();
        }
    }

    // Direct register epilogue (ZERO acc_smem!):
    if (partial_dst == nullptr) {
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int gr0 = row_base + wm * kWM + mi * 16 + coords.row0;
            const int gr1 = row_base + wm * kWM + mi * 16 + coords.row1;
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int c0 = n_start + (wn * kNIters + ni) * 8 + coords.col0;
                if (c0 + 1 < N) {
                    if (gr0 < loader.M_total) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C + static_cast<int64_t>(gr0) * N + c0) =
                            __floats2bfloat162_rn(f_acc[mi][ni][0], f_acc[mi][ni][1]);
                    }
                    if (gr1 < loader.M_total) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C + static_cast<int64_t>(gr1) * N + c0) =
                            __floats2bfloat162_rn(f_acc[mi][ni][2], f_acc[mi][ni][3]);
                    }
                } else if (c0 < N) {
                    if (gr0 < loader.M_total) {
                        C[static_cast<int64_t>(gr0) * N + c0] = __float2bfloat16_rn(f_acc[mi][ni][0]);
                    }
                    if (gr1 < loader.M_total) {
                        C[static_cast<int64_t>(gr1) * N + c0] = __float2bfloat16_rn(f_acc[mi][ni][2]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int r0 = wm * kWM + mi * 16 + coords.row0;
            const int r1 = wm * kWM + mi * 16 + coords.row1;
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                const int c0 = (wn * kNIters + ni) * 8 + coords.col0;
                __stcg(
                    reinterpret_cast<float2*>(partial_dst + r0 * TileN + c0),
                    make_float2(f_acc[mi][ni][0], f_acc[mi][ni][1]));
                __stcg(
                    reinterpret_cast<float2*>(partial_dst + r1 * TileN + c0),
                    make_float2(f_acc[mi][ni][2], f_acc[mi][ni][3]));
            }
        }
    }
}

}  // namespace arbi::streamk
