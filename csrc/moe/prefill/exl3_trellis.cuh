// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// The EXL3 trellis bitstream: which 16-bit STATE stands for each weight of a tile.
//
// The format is exllamav3's (turboderp, MIT; see NOTICE and
// arbi_serve/weight_quant/skinny_gemm/csrc/exl3_moe/LICENSE.upstream), whose trellis coding builds on
// QTIP (Tseng et al., 2024). This file states it once, as a function of position, rather than
// as the per-K unrolled extractors of exllamav3's `quant/exl3_dq.cuh` (`dq8`, `dq4`, `dq2x2`,
// `dq8_aligned_*`, `dq8_half`), which are all optimised forms of the same windows. A kernel
// family may keep its own fast extractor; `window()` is the reference it must agree with
// (tests/test_exl3_codec_reconstruct_bitident_gpu.py), and the slow-but-plain form here is what
// the native reconstruct uses.
//
// THE TILE. A 16x16 tile of weights is ONE tail-biting ring of `tile_bits` bits, stored as
// `tile_words16` uint16 words (read as `tile_words32` uint32, little-endian pairs). Position
// p = 0..255 consumes `step_bits(p)` bits: K for an integer rate K = 1..8; for a half-integer
// rate KA + 0.5 (mul1 only, KA = 1..3), KA on even positions and KA + 1 on odd ones (mask
// 0xAAAA, the only pattern exllamav3 instantiates). The state of position p is the 16 bits
// that END where p's bits end, read most-significant-first across the 32-bit words, wrapping
// around the ring (hence "tail-biting": the first positions' states reach back into the end
// of the tile).
//
// Which position lands where in the 16x16 tile is `tile.cuh`'s business.
//
// THE LANE EXTRACTOR (`lane_windows`, the second half of this file) is the fast form every
// GEMM-shaped kernel reads: the eight states lane l of a decoding warp owns, positions
// 8l .. 8l + 7, cut with as few loads and shifts as each width allows. It is exllamav3's
// `dq_dispatch<bits, cb>` window selection (`dq8_aligned_{1bit,2bits,4bits}`, `dq8<3, ., 4>`,
// `dq4`, `dq2x2`) without the codebook, so the int8 GEMM family (which projects a state to
// int8) and the coop2 MoE kernel (which decodes it to fp16) read the SAME extractor and differ
// only in the codebook call after it. `window()` above is the reference it must agree with.
#pragma once

#include <cstdint>

namespace exl3_codec {

//: A trellis rate: K_WHOLE bits per weight, plus a half step when HALF (KA + 0.5).
template <int K_WHOLE, bool HALF>
struct Rate
{
    static_assert(K_WHOLE >= 1 && K_WHOLE <= 8, "EXL3 rates are 1..8 bits");
    // the ceiling is upstream's instantiation (exllamav3 v1.6.7 `HALF_RATES`), see format/rate.py
    static_assert(!HALF || K_WHOLE <= 3, "half-integer EXL3 rates are 1.5, 2.5 and 3.5");
    static constexpr int k_whole = K_WHOLE;
    static constexpr bool half = HALF;
    //: Bits of one 256-weight tile, and its size in uint16 / uint32 words.
    static constexpr int tile_bits = 256 * K_WHOLE + (HALF ? 128 : 0);
    static constexpr int tile_words16 = tile_bits / 16;  // == 16 * K, or 16 * KA + 8
    static constexpr int tile_words32 = tile_bits / 32;

    //: The bit (exclusive) at which position p's bits end, counted from the tile start.
    __host__ __device__ static constexpr int end_bit(int p)
    {
        return HALF ? (p + 1) * K_WHOLE + ((p + 1) >> 1) : (p + 1) * K_WHOLE;
    }
};

//: Low 32 bits of (hi:lo) >> shift, shift in 0..32 -- exllamav3's `fshift`.
__device__ __forceinline__ uint32_t funnel_r(uint32_t lo, uint32_t hi, int shift)
{
    const uint64_t merged = ((uint64_t) hi << 32) | (uint64_t) lo;
    return (uint32_t) (merged >> shift);
}

//: The 16-bit state of position p (0..255) of the tile at `tile` (uint32 view).
//:
//: The window [e - 16, e) with e = end_bit(p) + tile_bits (one extra lap so the reach-back of
//: the first positions stays non-negative). A 16-bit window spans at most two 32-bit words.
template <typename R>
__device__ __forceinline__ uint32_t window(const uint32_t* __restrict__ tile, int p)
{
    const int e = R::end_bit(p) + R::tile_bits;
    const int i_lo = (e - 16) / 32;            // word holding the window's first bit
    const int i_hi = (e - 1) / 32;             // word holding its last bit (may equal i_lo)
    const int s = (i_hi + 1) * 32 - e;         // shift that aligns the window's end
    const uint32_t a = tile[i_lo % R::tile_words32];
    const uint32_t b = tile[i_hi % R::tile_words32];
    return funnel_r(b, a, s) & 0xFFFFu;
}

// ---- the lane extractor ----------------------------------------------------------------------
//
// Integer rates through `lane_windows<BITS>`; the half rates (KA + 0.5) through
// `lane_windows_half<KA>` below, and both behind `lane_windows_x2<R2>`, the one spelling a
// kernel templated on the rate code `R2 = 2K` (3 = 1.5, 5 = 2.5, 6 = 3, 7 = 3.5) reads. The
// integer widths take different shortcuts because a 16-bit window at stride K straddles a different
// number of words: measured over all eight widths and all 32 lanes against exllamav3's own choice
// (tools/int8_gemm/gate_bitwidth_windows.py),
//
//     extractor   span        widths it reproduces bit-for-bit
//     win8        16 + 7*K    1, 2, 3, 4
//     win4 x2     16 + 3*K    1, 2, 3, 4, 5, 6, 8      (not 7)
//     win2x2 x2   16 + 1*K    1..8                      (universal)
//
// and `lane_windows` mirrors exllamav3's dispatch rather than taking the universal form
// everywhere: that is the choice that has been measured.

//: `shf.r.wrap` and `bfe.u32 ., ., IMM, 16` with the shift as an immediate, which is what lets
//: the 4-bit path issue one instruction per window.
template <int IMM>
__device__ __forceinline__ uint32_t shf_r_wrap_imm(uint32_t lo, uint32_t hi)
{
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "n"(IMM));
    return d;
}

template <int IMM>
__device__ __forceinline__ uint32_t bfe16_imm(uint32_t src)
{
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(d) : "r"(src), "n"(IMM));
    return d;
}

namespace lane_detail {

template <int BITS>
constexpr int words()
{
    return Rate<BITS, false>::tile_words32;
}

//: exllamav3's `dq4`: four windows from one funnel pair.
template <int BITS, typename TileT>
__device__ __forceinline__ void win4(TileT tile, int t_off,
                                     uint32_t* __restrict__ out)
{
    constexpr int W = words<BITS>();
    int b0 = (t_off + 257) * BITS - 16;
    int b2 = b0 + 3 * BITS + 16;
    int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = tile[i0 % W], b = tile[i2 % W];
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = funnel_r(b, a, s2 + BITS * (3 - j)) & 0xffffu;
}

//: exllamav3's `dq2x2`: two windows at a time. The universal form -- its span is 16 + BITS,
//: which two words reach at every width.
template <int BITS, typename TileT>
__device__ __forceinline__ void win2x2(TileT tile, int t_off,
                                       uint32_t* __restrict__ out)
{
    constexpr int W = words<BITS>();
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int b0 = (t_off + 2 * i + 257) * BITS - 16;
        int b2 = b0 + BITS + 16;
        int i0 = b0 / 32, i2 = (b2 - 1) / 32;
        int s2 = (i2 + 1) * 32 - b2;
        uint32_t a = tile[i0 % W], b = tile[i2 % W];
        out[2 * i]     = funnel_r(b, a, s2 + BITS) & 0xffffu;
        out[2 * i + 1] = funnel_r(b, a, s2)        & 0xffffu;
    }
}

//: exllamav3's `dq8<BITS, 4>`: eight windows from one funnel pair. Correct only while
//: 16 + 7*BITS fits what two words reach; exllamav3 instantiates it at BITS=3 only.
template <int BITS, typename TileT>
__device__ __forceinline__ void win8(TileT tile, int t_off,
                                     uint32_t* __restrict__ out)
{
    constexpr int W = words<BITS>();
    int b1 = (t_off + 257) * BITS;
    int b0 = b1 - 16;
    int b2 = b1 + BITS * 7;
    int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = tile[i0 % W], b = tile[i2 % W];
    #pragma unroll
    for (int group = 0; group < 8; group += 4)
    {
        uint32_t cur = funnel_r(b, a, s2 + BITS * group);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            out[7 - group - j] = cur & 0xffffu;
            cur >>= BITS;
        }
    }
}

//: exllamav3's `dq8_aligned_*` at 1, 2 and 4 bits: the tile's word index falls out of the lane,
//: so no bit arithmetic and no 64-bit shift.
//:
//: SHFL_NEIGHBOUR (4 bits only) reads the second word from lane - 1's register instead of
//: memory: at 4 bits one word serves exactly one lane, so `(lane + 31) & 31` of the same tile
//: IS lane - 1's word. DIET bit 0 (4 bits only) is a ten-op form of the same eight windows.
template <int BITS, bool SHFL_NEIGHBOUR, int DIET, typename TileT>
__device__ __forceinline__ void win8_aligned(TileT tile, int lane,
                                             uint32_t* __restrict__ out)
{
    static_assert(BITS == 1 || BITS == 2 || BITS == 4,
                  "win8_aligned needs the eight windows to start on a word boundary, "
                  "which only 1, 2 and 4 bits do");
    constexpr int W = words<BITS>();
    // The word holding lane's first window: t_off*BITS/32 with t_off = lane*8, i.e.
    // lane*BITS/4. Written as a right SHIFT rather than the division it is, because at BITS=4
    // the shift is zero and `i1` is `lane`. A signed `(lane << 3) / (32 / BITS)` costs a
    // shl/shr pair at every width.
    constexpr int SHIFT = (BITS == 1) ? 2 : (BITS == 2) ? 1 : 0;
    uint32_t i1 = (uint32_t) lane >> SHIFT;
    uint32_t i0 = (i1 + (W - 1)) & (W - 1);
    uint32_t b = tile[i1];
    uint32_t a;
    if constexpr (SHFL_NEIGHBOUR && BITS == 4)
        a = __shfl_sync(0xffffffffu, b, (int) i0, 32);
    else
        a = tile[i0];
    if constexpr (BITS == 4 && (DIET & 1))
    {
        // Ten ops, not twelve: every window is read off a register already zero above it, so a
        // byte-aligned one is one PRMT and only offset 4 pays a shift and a mask. Offset 24 is
        // byte 1 of the offset-16 window beside a's byte 0, with that window's zero bytes on top.
        const uint32_t f12 = shf_r_wrap_imm<12>(b, a);
        out[7] = b & 0xffffu;
        out[6] = (b >> 4) & 0xffffu;
        out[5] = __byte_perm(b, 0u, 0x4421u);
        out[3] = b >> 16;
        out[1] = __byte_perm(out[3], a, 0x3241u);
        out[4] = f12 & 0xffffu;
        out[2] = __byte_perm(f12, 0u, 0x4421u);
        out[0] = f12 >> 16;
    }
    else if constexpr (BITS == 4)
    {
        // The emission ORDER is the one the int8 family's 4 bpw receipt
        // (`receipt_sass_4bpw.txt`) pinned: ptxas schedules from it.
        const uint32_t s = shf_r_wrap_imm<20>(b, a);
        out[7] = b & 0xffffu;
        out[2] = s & 0xffffu;
        out[6] = bfe16_imm<4>(b);
        out[5] = bfe16_imm<8>(b);
        out[4] = bfe16_imm<12>(b);
        out[3] = bfe16_imm<16>(b);
        out[1] = bfe16_imm<4>(s);
        out[0] = bfe16_imm<8>(s);
    }
    else
    {
        const int t_off = lane << 3;
        uint32_t w = funnel_r(b, a, (BITS == 2) ? (((~t_off) & 8) << 1) : ((~t_off) & 24));
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (w >> (BITS * (7 - j))) & 0xffffu;
    }
}

}  // namespace lane_detail

//: The eight 16-bit states lane `lane` owns in the K = BITS tile at `tile` (uint32 view):
//: `w[j]` is position 8 * lane + j, the same value `window<Rate<BITS, false>>(tile, 8 * lane + j)`
//: returns. exllamav3's `dq_dispatch<bits, cb>` window selection, without the codebook.
template <int BITS, bool SHFL_NEIGHBOUR = false, int DIET = 0, typename TileT = const uint32_t*>
__device__ __forceinline__ void lane_windows(TileT tile, int lane,
                                             uint32_t* __restrict__ w)
{
    static_assert(BITS >= 1 && BITS <= 8, "EXL3 integer rates are 1..8 bits");
    const int t_off = lane << 3;
    if constexpr (BITS == 1 || BITS == 2 || BITS == 4)
        lane_detail::win8_aligned<BITS, SHFL_NEIGHBOUR, DIET>(tile, lane, w);
    else if constexpr (BITS == 3)
        lane_detail::win8<BITS>(tile, t_off, w);
    else if constexpr (BITS == 7)
    {
        lane_detail::win2x2<BITS>(tile, t_off, w);
        lane_detail::win2x2<BITS>(tile, t_off + 4, w + 4);
    }
    else
    {
        lane_detail::win4<BITS>(tile, t_off, w);
        lane_detail::win4<BITS>(tile, t_off + 4, w + 4);
    }
}

//: The eight 16-bit states lane `lane` owns in the half-integer tile (K = KA + 0.5) at `tile`
//: (uint32 view): `w[j]` is position 8 * lane + j, the same value
//: `window<Rate<KA, true>>(tile, 8 * lane + j)` returns.
//:
//: Positions alternate KA bits (even) and KA + 1 bits (odd), so the eight positions of a lane,
//: which start on an even index for every lane, take 8 * KA + 4 bits, and the end of window j
//: relative to the end of window 7 is the same for every lane. Two groups of four windows, each
//: reaching back 16 + 3 * KA + 2 bits (<= 27 at KA = 3), which two adjacent 32-bit words cover: one
//: funnel shift per group puts the group's LAST window at the bottom, and the other three are
//: that value shifted down by the widths of the positions after them (an odd position took
//: KA + 1 bits, an even one KA).
template <int KA>
__device__ __forceinline__ void lane_windows_half(const uint32_t* __restrict__ tile, int lane,
                                                  uint32_t* __restrict__ w)
{
    using R = Rate<KA, true>;
    constexpr int BITS2 = 2 * KA + 1;       // bits of two consecutive positions
    constexpr int WORDS = R::tile_words32;  // == 4 * BITS2
    constexpr int GSPAN = 18 + 3 * KA;      // bits four consecutive windows reach back over
    // End of position 8 * lane + 7, plus one lap so the reach-back of lane 0 stays non-negative.
    const int e7 = ((lane << 2) + 4) * BITS2 + R::tile_bits;
    #pragma unroll
    for (int g = 0; g < 2; ++g)
    {
        const int e = e7 - (1 - g) * 2 * BITS2;  // g = 0: end of position 3, g = 1: of position 7
        const int hi = (e - 1) / 32, lo = (e - GSPAN) / 32;
        const int s = (hi + 1) * 32 - e;
        const uint32_t a = tile[lo % WORDS], b = tile[hi % WORDS];
        uint32_t cur = funnel_r(b, a, s);
        w[4 * g + 3] = cur & 0xffffu;  // an odd position: its bits are the low KA + 1
        cur >>= KA + 1;
        w[4 * g + 2] = cur & 0xffffu;  // an even position: KA bits
        cur >>= KA;
        w[4 * g + 1] = cur & 0xffffu;
        cur >>= KA + 1;
        w[4 * g] = cur & 0xffffu;
    }
}

//: `lane_windows` for a kernel templated on the rate code R2 = 2K: even is the integer rate
//: R2 / 2, odd the half rate (R2 - 1) / 2 + 0.5. SHFL_NEIGHBOUR and DIET are the integer 4-bit
//: path's and mean nothing to a half rate.
template <int R2, bool SHFL_NEIGHBOUR = false, int DIET = 0>
__device__ __forceinline__ void lane_windows_x2(const uint32_t* __restrict__ tile, int lane,
                                                uint32_t* __restrict__ w)
{
    static_assert(R2 >= 2 && R2 <= 16, "EXL3 rates are 1..8 bits, in half steps");
    if constexpr (R2 % 2 == 0)
        lane_windows<R2 / 2, SHFL_NEIGHBOUR, DIET>(tile, lane, w);
    else
        lane_windows_half<R2 / 2>(tile, lane, w);
}

}  // namespace exl3_codec
