// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Reading the trellis windows of a 16x16 tile at any rate.
//
// A step stores R bits for two weights, and its window is the WINDOW stored bits that end with them.
// Before the tile's first bit come zeros, or with RING (a tail-biting codebook) the tile's own last
// bits: its 4R words read circularly. A row of 16 weights is 8 steps, so it starts on a whole byte
// at every R: one shift puts the row's bits at a fixed place, and each of its windows is then a
// shift by a constant.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace trellis_window {

// The windows of steps ``step`` and ``step + 1``, each in its word's low WINDOW bits.
template <int R_BITS, int WINDOW, bool RING = false>
__device__ __forceinline__ void pair(
    const uint32_t* __restrict__ tile_u32, int step, uint32_t& s0, uint32_t& s1)
{
    constexpr uint32_t kMask = (1u << WINDOW) - 1u;
    const int bit = (step + 1) * R_BITS - WINDOW;
    const int w = bit >> 5;
    const uint32_t shift = static_cast<uint32_t>(bit) & 31u;
    const uint32_t lo = (w < 0) ? (RING ? tile_u32[w + 4 * R_BITS] : 0u) : tile_u32[w];
    const uint32_t hi = tile_u32[min(w + 1, 4 * R_BITS - 1)];
    const uint32_t x = __funnelshift_r(lo, hi, shift);
    s0 = x & kMask;
    if constexpr (R_BITS + WINDOW <= 32) {
        s1 = (x >> R_BITS) & kMask;
    } else {
        // The second window may reach past ``hi``: it is read from the two words it starts in.
        const int bit1 = bit + R_BITS;
        const int w1 = bit1 >> 5;
        // A window starting before the tile starts in the same word as the first one.
        const uint32_t lo1 = (w1 < 0) ? (RING ? lo : 0u) : ((w1 == w) ? lo : hi);
        const uint32_t hi1 = (w1 == w) ? hi : tile_u32[min(w1 + 1, 4 * R_BITS - 1)];
        s1 = __funnelshift_r(lo1, hi1, static_cast<uint32_t>(bit1) & 31u) & kMask;
    }
}

// The bits of one row's 8 windows, shifted so that window ``I`` starts at the same bit in every row.
template <int R_BITS, int WINDOW, bool RING = false>
struct Row {
    static constexpr int kLead = (WINDOW > R_BITS) ? ((WINDOW - R_BITS + 7) & ~7) : 0;
    static constexpr int kWords = (kLead + 8 * R_BITS + 31) >> 5;
    uint32_t bits[kWords];

    __device__ __forceinline__ Row(const uint32_t* __restrict__ tile_u32, int row) { load<RING>(tile_u32, row); }

    // The bits before the tile read as zeros whatever RING says: a tail-biting row 0 read so takes its lead from
    // the caller (RowDecoder::LeadOr).
    struct LeadZero {};
    __device__ __forceinline__ Row(const uint32_t* __restrict__ tile_u32, int row, LeadZero) { load<false>(tile_u32, row); }

    // Precomputed base-pointer addressing for K-loops where row (dec_sub / dec_sub+8) is loop-invariant:
    // base = tile_u32 + ((row * 8 * R_BITS - kLead) >> 5), shift = (row * 8 * R_BITS - kLead) & 31.
    // Plain C++ shared loads allow ptxas to vectorize (LDS.64) and schedule freely while eliminating
    // per-iteration row*8*R_BITS and min() IMADs.
    struct SmemR0 {};
    struct SmemR1 {};
    __device__ __forceinline__ Row(const uint32_t* __restrict__ base, uint32_t shift, bool is_row0, SmemR0)
    {
        uint32_t lo = (kLead > 0 && is_row0) ? 0u : base[0];
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            const uint32_t hi = base[1 + i];
            bits[i] = __funnelshift_r(lo, hi, shift);
            lo = hi;
        }
    }
    __device__ __forceinline__ Row(const uint32_t* __restrict__ base, uint32_t shift, bool last_in, SmemR1)
    {
        uint32_t lo = base[0];
        load_ptr_r1_step<0>(base, shift, last_in, lo);
    }

  private:
    template <int I>
    __device__ __forceinline__ void load_ptr_r1_step(
        const uint32_t* __restrict__ base, uint32_t shift, bool last_in, uint32_t lo)
    {
        if constexpr (I < kWords) {
            uint32_t hi;
            if constexpr (I + 1 < kWords) {
                hi = base[1 + I];
            } else {
                hi = last_in ? base[1 + I] : 0u;
            }
            bits[I] = __funnelshift_r(lo, hi, shift);
            load_ptr_r1_step<I + 1>(base, shift, last_in, hi);
        }
    }
    template <bool WRAP>
    __device__ __forceinline__ void load(const uint32_t* __restrict__ tile_u32, int row)
    {
        const int bit = row * 8 * R_BITS - kLead;
        const int w = bit >> 5;
        const uint32_t shift = static_cast<uint32_t>(bit) & 31u;
        const uint32_t* base = tile_u32 + w;
        uint32_t lo = (w < 0) ? (WRAP ? tile_u32[w + 4 * R_BITS] : 0u) : base[0];
        load_step<0>(base, w, shift, lo);
    }
    template <int I>
    __device__ __forceinline__ void load_step(const uint32_t* __restrict__ base, int w, uint32_t shift, uint32_t lo)
    {
        if constexpr (I < kWords) {
            // Only the last word can lie past the tile, and then none of its bits are in a window.
            uint32_t hi;
            if constexpr (I + 1 < kWords) {
                hi = base[1 + I];
            } else {
                hi = (w + kWords < 4 * R_BITS) ? base[kWords] : 0u;
            }
            bits[I] = __funnelshift_r(lo, hi, shift);
            load_step<I + 1>(base, w, shift, hi);
        }
    }

  public:
    template <int I>
    __device__ __forceinline__ uint32_t window() const
    {
        constexpr int kAt = kLead + (I + 1) * R_BITS - WINDOW;
        constexpr int kWord = kAt >> 5;
        constexpr int kShift = kAt & 31;
        constexpr uint32_t kMask = (1u << WINDOW) - 1u;
        if constexpr (kShift + WINDOW <= 32) {
            return (bits[kWord] >> kShift) & kMask;
        } else {
            return __funnelshift_r(bits[kWord], bits[kWord + 1], kShift) & kMask;
        }
    }
};

}  // namespace trellis_window
