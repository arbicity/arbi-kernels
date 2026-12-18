// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE BITSTREAM READER, which is the half of the decode that knows the WIDTH
// and not the codebook. `exl3_codec::lane_windows<BITS>` cuts eight 16-bit indices out of a
// packed exl3 tile at any K, and `dq8_i8` hands them to `i8_decode`. The two
// axes are independent here for the same reason they are independent in
// exl3's own `dq_dispatch<bits, cb>`.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "arbi_i8_decode.cuh"
// The grid gather's body, which the one-row skinny GEMM decodes the same tile with.
// It is ONE header because the two kernels read the same bytes in the same lane
// map, and a second copy of a decode diverges without raising anything. It sits
// in THIS directory so the prebake digest's include closure stays exact; that
// header says why.
#include "gguf_grid_gather.cuh"
// The bitstream reader is the codec core's: `exl3_codec::lane_windows` cuts
// the eight 16-bit states a lane owns, at any K (`codec/trellis.cuh`).
#include "exl3_trellis.cuh"

//: THE WIDTH TEMPLATE ARGUMENT. `BITS` is the whole-number rate K (1..8) -- or, for a HALF-INTEGER
//: rate KA + 0.5 (routed experts' grouped launch, mul1 only), the NEGATIVE of its rate code
//: R2 = 2K = 2 * KA + 1 (-3, -5, -7). A half rate shares no integer with a whole width, so the sign
//: carries the distinction and the magnitude IS the rate code every other layer (the coop launcher,
//: `exl3_codec::lane_windows_x2`, the Python `rate_code_of`) already speaks; nothing is added to it.
__device__ __host__ constexpr bool i8_half_rate(int bits) { return bits < 0; }
__device__ __host__ constexpr int i8_rate_code(int bits) { return bits < 0 ? -bits : 2 * bits; }

//: uint32 words in one 16x16 tile: `8 * K` at K bits per weight for the
//: bitstream and nibble tilings (`4 * 2K`: a half rate KA + 0.5 is `8 * KA + 4`),
//: and the CODEBOOK'S OWN bytes for a grid codebook (`gguf_grid_tile_bytes`),
//: whose `BITS` is only the label the tile is compiled under. The codebook
//: defaults to "none" so every reader of the trellis tilings keeps its
//: one-argument spelling.
template <int BITS, int CB = EXL3_I8_CB_UNSET>
__device__ __forceinline__ constexpr int tile_words()
{
    return is_gguf_grid_cb(CB) ? gguf_grid_tile_bytes(CB) / 4 : 4 * i8_rate_code(BITS);
}

//: The eight 16-bit trellis windows lane `lane` owns, at a whole or a half rate: the codec
//: core's `lane_windows_x2` on the rate code (the whole rates are `lane_windows<BITS>`).
template <int BITS, bool SHFL_NB = false, int DIET = 0>
__device__ __forceinline__ void trellis_windows(const uint32_t* __restrict__ tile, int lane,
                                                uint32_t* __restrict__ w)
{
    exl3_codec::lane_windows_x2<i8_rate_code(BITS), SHFL_NB, DIET>(tile, lane, w);
}

//: eight sign bits -> bit 3 of eight nibbles, which is where every GGUF LUT
//: keeps the sign (`IQ3S_VALUES` and its siblings put the negatives at 8..15).
__device__ __forceinline__ uint32_t spread8_to_nib3(uint32_t x)
{
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    x = (x | (x << 3)) & 0x11111111u;
    return x << 3;
}

//: eight sign bits -> bit 2 of eight nibbles, which is where the RECODE class
//: keeps the sign (`gguf_oct_lut`, index `rank | (sign << 2)`). One shift
//: apart from `spread8_to_nib3`; the interleave is the same three steps.
__device__ __forceinline__ uint32_t spread8_to_nib2(uint32_t x)
{
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    x = (x | (x << 3)) & 0x11111111u;
    return x << 2;
}

//: eight 2-bit ranks at stride 2 -> the same eight at stride 4, which is a
//: `prmt` selector's nibbles. Three power-of-two interleaves, each a shift
//: folded with the OR and the mask into one LOP3-class op -- no table, no
//: variable shift, and nothing lane-dependent.
__device__ __forceinline__ uint32_t spread2_to_nib(uint32_t x)
{
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    return x;
}

//: The eight FIELDS one lane owns, one per element: bits [p*BITS, (p+1)*BITS)
//: of the stream for p = lane*8 + j, out of the two words the run spans
//: (every width but 7, whose run can reach a third).
template <int BITS>
__device__ __forceinline__ void win8_ident(const uint32_t* __restrict__ tile, int lane,
                                           uint32_t* __restrict__ out)
{
    static_assert(BITS != 7, "BITS==7's field span can reach a third word");
    constexpr uint32_t FIELD = (1u << BITS) - 1u;
    const int t_off = lane << 3;
    const int b0 = t_off * BITS;
    const int b2 = b0 + 8 * BITS;
    const int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = tile[i0], b = tile[i2];
    #pragma unroll
    for (int group = 0; group < 8; group += 4)
    {
        uint32_t cur = exl3_codec::funnel_r(b, a, s2 + BITS * group);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            out[7 - group - j] = cur & FIELD;
            cur >>= BITS;
        }
    }
}

// The identity mapping's PER-FIELD reader, and the one every arm takes unless
// its ladder entry opts into `ident_frag` (`EXL3_I8_IDV2`). `win8_ident`
// wherever its span is provably two words (every width but 7); `lane_windows<BITS>`
// -- the trellis reader, still correct here since a field is a window's own low
// BITS bits -- at BITS==1, 2 and 4, which have a cheaper word-aligned path of
// their own, and at BITS==7, which `win8_ident` refuses.
template <int BITS, bool SHFL_NEIGHBOUR>
__device__ __forceinline__ void windows_ident(const uint32_t* __restrict__ tile, int lane,
                                              uint32_t* __restrict__ w)
{
    if constexpr (BITS == 3 || BITS == 5 || BITS == 6 || BITS == 8)
        win8_ident<BITS>(tile, lane, w);
    else
        exl3_codec::lane_windows<BITS, SHFL_NEIGHBOUR>(tile, lane, w);
}

//: Four BITS-wide fields, MSB-first in the low 4*BITS bits of `x` (f0 at the
//: top), spread to the four bytes of an mma operand with f0 in byte 0. Two
//: halving steps, each a shift pair folded into a masked OR; the halves never
//: overlap because 2*BITS <= 16.
template <int BITS>
__device__ __forceinline__ uint32_t ident_spread4(uint32_t x)
{
    static_assert(BITS >= 2 && BITS <= 8, "four fields of 2..8 bits");
    constexpr uint32_t M2 = (1u << (2 * BITS)) - 1u;
    constexpr uint32_t F2 = ((1u << BITS) - 1u) * 0x00010001u;
    const uint32_t t = (x >> (2 * BITS)) | ((x << 16) & (M2 << 16));
    return ((t >> BITS) & F2) | ((t << 8) & (F2 << 8));
}

// THE IDENTITY FIELDS, STRAIGHT TO THE MMA OPERAND.
//
// An identity mapping (`is_gguf_ident_cb`) never reads a neighbour's bits:
// position p's FIELD is exactly bits [p*BITS, (p+1)*BITS) of `pack_fields`'
// bitstream, MSB-first, so a lane's eight fields are one contiguous run of
// 8*BITS bits starting at bit lane*8*BITS. The decode is a byte SPREAD of that
// run. Eight per-field extracts and a `pack4` cost ~20 instructions per B
// register at eight bits -- a third of the Q8_0 mainloop's instructions, in a
// burst at the head of every k-tile that no MMA covers.
//
//   8 bits   the run is two whole words, each its operand byte-reversed: one
//            8-byte load and one `prmt` per register.
//   4 bits   the run is one word: two nibble masks and one `prmt` per register.
//   2/3/5/6  the run fits two words (8*BITS plus its offset in the first word
//            stays within 64 at these widths); one funnel shift left-aligns
//            it and `ident_spread4` does each four fields.
//   7        the run can reach a third word (`lane*56 mod 32` reaches 24, and
//            24 + 56 = 80), so it keeps the general window reader. No in-scope
//            type carries a 7-bit field.
//
// The symmetric mapping's midpoint comes off all four bytes at once: a field
// is below 2^BITS, so adding 128 - 2^(BITS-1) carries out of no byte, and the
// XOR on bit 7 turns that excess-128 byte into two's complement.
// `tests/test_gguf_ident_window_reader.py` holds a transcription of this to the
// per-field reader over every lane and width.
//
// `SPREAD` false keeps the per-field reader at 2, 5 and 6 bits, which is what
// a TALL warp tile wants: it decodes once per many m-tiles at the register
// ceiling, where the spread's extra live words cost more than its saved
// instructions, while a short tile's decode is a large share of its issue and
// the spread wins there. The mainloop picks it from the warp tile
// (`IDENT_SPREAD`); `tools/int8_gemm/gguf_cublas_gap.py` across builds is the
// instrument.
template <int BITS, int BIAS, bool SHFL_NEIGHBOUR, bool SPREAD = true>
__device__ __forceinline__ void ident_frag(const uint32_t* __restrict__ tile, int lane,
                                           uint32_t& p_lo, uint32_t& p_hi)
{
    if constexpr (!SPREAD && (BITS == 2 || BITS == 5 || BITS == 6))
    {
        constexpr uint32_t FIELD = (1u << BITS) - 1u;
        uint32_t w[8];
        if constexpr (BITS == 2)
            exl3_codec::lane_windows<BITS, SHFL_NEIGHBOUR>(tile, lane, w);
        else
            win8_ident<BITS>(tile, lane, w);
        p_lo = pack4((int) (w[0] & FIELD) - BIAS, (int) (w[1] & FIELD) - BIAS,
                     (int) (w[2] & FIELD) - BIAS, (int) (w[3] & FIELD) - BIAS);
        p_hi = pack4((int) (w[4] & FIELD) - BIAS, (int) (w[5] & FIELD) - BIAS,
                     (int) (w[6] & FIELD) - BIAS, (int) (w[7] & FIELD) - BIAS);
        return;
    }
    else if constexpr (BITS == 8)
    {
        const uint2 v = *((const uint2*) (tile + 2 * lane));
        p_lo = __byte_perm(v.x, 0u, 0x0123);
        p_hi = __byte_perm(v.y, 0u, 0x0123);
    }
    else if constexpr (BITS == 4)
    {
        const uint32_t b = tile[lane];
        const uint32_t lo = b & 0x0F0F0F0Fu;          // n0 n2 n4 n6
        const uint32_t hi = (b >> 4) & 0x0F0F0F0Fu;   // n1 n3 n5 n7
        p_lo = __byte_perm(hi, lo, 0x6273);           // n7 n6 n5 n4
        p_hi = __byte_perm(hi, lo, 0x4051);           // n3 n2 n1 n0
    }
    else if constexpr (BITS == 2 || BITS == 3 || BITS == 5 || BITS == 6)
    {
        constexpr int SPAN = 8 * BITS;
        constexpr uint32_t M4 = (1u << (4 * BITS)) - 1u;
        const int s = lane * SPAN;
        const int off = s & 31;
        const uint32_t a = tile[s >> 5];
        const uint32_t b = tile[(s + SPAN - 1) >> 5];
        //: the run's first 32 bits, left-aligned. When the run sits inside one
        //: word `b` is `a`, and only the top SPAN <= 32 bits are read.
        const uint32_t hi = __funnelshift_l(b, a, off);
        uint32_t x_hi;
        if constexpr (SPAN <= 32)
            x_hi = (hi >> (32 - SPAN)) & M4;
        else
            x_hi = __funnelshift_l(b << off, hi, SPAN - 32) & M4;
        p_lo = ident_spread4<BITS>(hi >> (32 - 4 * BITS));
        p_hi = ident_spread4<BITS>(x_hi);
    }
    else
    {
        constexpr uint32_t FIELD = (1u << BITS) - 1u;
        uint32_t w[8];
        exl3_codec::lane_windows<BITS, SHFL_NEIGHBOUR>(tile, lane, w);
        p_lo = pack4((int) (w[0] & FIELD), (int) (w[1] & FIELD), (int) (w[2] & FIELD),
                     (int) (w[3] & FIELD));
        p_hi = pack4((int) (w[4] & FIELD), (int) (w[5] & FIELD), (int) (w[6] & FIELD),
                     (int) (w[7] & FIELD));
    }
    if constexpr (BIAS == 128)
    {
        p_lo ^= 0x80808080u;
        p_hi ^= 0x80808080u;
    }
    else if constexpr (BIAS != 0)
    {
        constexpr uint32_t EXCESS = (uint32_t) (128 - BIAS) * 0x01010101u;
        p_lo = (p_lo + EXCESS) ^ 0x80808080u;
        p_hi = (p_hi + EXCESS) ^ 0x80808080u;
    }
}

// The tile decode, general over BOTH axes.  BITS governs the UNPACK and CB
// governs the DECODE, and neither knows about the other -- exl3's own
// `dq_dispatch<int bits, int cb>` is written the same way, and it is what makes
// the mul1 full-domain proof and the mcg one each cover all eight widths with
// nothing to re-derive.
//: `grid` is the gather table a GRID codebook reads -- the CTA's shared-memory
//: copy in the mainloop, the generated global in the dense instrument -- and
//: is unused by every other codebook, which is why it defaults to null.
template <int BITS, int CB, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, int DIET = 0, bool IDENT_V2 = false,
          bool IDENT_SPREAD = true>
__device__ __forceinline__ void dq8_i8(const uint32_t* __restrict__ tile, int lane,
                                       uint32_t& p_lo, uint32_t& p_hi,
                                       const uint32_t* __restrict__ grid = nullptr)
{
    if constexpr (is_arbi_trellis_cb(CB))
    {
        // ARBI 2D L=16 trellis: delegates directly to `arbi_trellis_codec.cuh` (one shared
        // decode body for every mainloop), reading the 256-byte Lloyd LUT staged in `grid` (`sGrid`).
        uint32_t v[2];
        arbi::wf::arbi_trellis_w20_decode_gather<i8_rate_code(BITS)>(
            lane, [&](int j) { return tile[j]; }, grid, v);
        p_lo = v[0];
        p_hi = v[1];
    }
    else if constexpr (CB == EXL3_I8_CB_GGUF_IQ2_OCT)
    {
        // THE NIBBLE TILE'S GEOMETRY, THE RECODE'S CODE. One uint32 per lane,
        // eight weights as eight nibbles in element order -- byte for byte the
        // shipped tile's shape and density -- but each nibble is the three-bit
        // `rank | (sign << 2)` rather than ggml's `rank | (sign << 3)`. That
        // relabel is the whole difference: the code is 0..6, so the value set
        // fits the eight bytes one `prmt` selects from and the decode is ONE
        // instruction per four weights instead of two `prmt`, a mask and a
        // blend. Same bytes read, same weights out; this is the arm that
        // separates the decode axis from the byte axis.
        static_assert(tile_words<BITS, CB>() == 32,
                      "the OCT tile is the nibble tile's 128 bytes, one word per lane");
        const uint32_t nib = tile[lane];
        using L = gguf_oct_lut<CB>;
        p_lo = gguf_lut8_four(nib, L::L0, L::L1);
        p_hi = gguf_lut8_four(nib >> 16, L::L0, L::L1);
    }
    else if constexpr (CB == EXL3_I8_CB_GGUF_IQ2_TRI)
    {
        // THREE BITS A WEIGHT, IN TWO PLANES, DECODED IN REGISTERS. 96 bytes
        // to a 16x16 tile against the nibble tile's 128: words 0..15 are the
        // RANK plane, lane `l`'s eight 2-bit ranks in half `l & 1` of word
        // `l >> 1`; words 16..23 are the SIGN plane, lane `l`'s eight bits in
        // byte `l & 3` of word `16 + (l >> 2)`.
        //
        // WHY THE PLANES AND NOT A 24-BIT RUN PER LANE. Both are three bits a
        // weight. A run would need a 64-bit funnel shift by a lane-dependent
        // amount and a stride-3 spread whose steps are not powers of two; the
        // planes cost two aligned `LDS.32`, one shift and mask each, and two
        // interleaves that ARE powers of two. Two lanes share a rank word and
        // four share a sign word, so both reads are broadcasts and the tile's
        // 24 words land on 24 distinct banks.
        static_assert(tile_words<BITS, CB>() == 24,
                      "the TRI tile is 96 bytes: sixteen rank words and eight sign words");
        const uint32_t r = tile[lane >> 1];
        const uint32_t s = tile[16 + (lane >> 2)];
        const uint32_t r16 = (r >> (16 * (lane & 1))) & 0xFFFFu;
        const uint32_t s8 = (s >> (8 * (lane & 3))) & 0xFFu;
        const uint32_t sel = spread2_to_nib(r16) | spread8_to_nib2(s8);
        using L = gguf_oct_lut<CB>;
        p_lo = gguf_lut8_four(sel, L::L0, L::L1);
        p_hi = gguf_lut8_four(sel >> 16, L::L0, L::L1);
    }
    else if constexpr (CB == EXL3_I8_CB_GGUF_IQ2_TRI_PRE)
    {
        // THE SAME 96 BYTES, WITH THE INTERLEAVES ALREADY DONE. Each step of
        // `spread2_to_nib` and `spread8_to_nib2` is a fixed permutation of bit
        // POSITIONS -- it depends on nothing the weights carry -- so a repack
        // can apply it once, offline, and the kernel need not. Two of the
        // three steps per plane come out of the decode for no bytes at all,
        // which is the recode's whole thesis applied to its own decode.
        //
        // The words are still sixteen rank and eight sign, read at the same
        // addresses, so the load pattern and the banking are TRI's exactly.
        // What changed is what a word holds: a rank word is the two lanes'
        // step-2 state interleaved by nibble, and a sign word is the four
        // lanes' step-2 state interleaved by bit pair -- so a shift and a
        // mask land on the state TRI takes two interleaves to reach.
        static_assert(tile_words<BITS, CB>() == 24,
                      "the TRI_PRE tile is TRI's 96 bytes, permuted and not resized");
        const uint32_t r = tile[lane >> 1];
        const uint32_t s = tile[16 + (lane >> 2)];
        uint32_t rx = (r >> (4 * (lane & 1))) & 0x0F0F0F0Fu;
        rx = (rx | (rx << 2)) & 0x33333333u;
        uint32_t sy = (s >> (2 * (lane & 3))) & 0x03030303u;
        sy = (sy | (sy << 3)) & 0x11111111u;
        const uint32_t sel = rx | (sy << 2);
        using L = gguf_oct_lut<CB>;
        p_lo = gguf_lut8_four(sel, L::L0, L::L1);
        p_hi = gguf_lut8_four(sel >> 16, L::L0, L::L1);
    }
    else if constexpr (CB == EXL3_I8_CB_GGUF_IQ1M_GRID)
    {
        // THE GATHER, IQ1_M's shape, and its body is `gguf_grid_gather.cuh`
        // beside this file for the reason every other grid's is: the one-row
        // Skinny GEMM decodes the same tile in the same lane map, and a decode
        // written twice diverges without raising anything.
        //
        // THE INDEX IS THREE BITS, SO THE LUT CALL IS ONE `prmt`. The gather
        // hands back `2*code + delta` per nibble, which spans 0..5 -- six
        // values, and six are bytes 0..5 of the pair `{L0, L1}`, exactly what
        // one `prmt` selector reaches. `L2` and `L3` are zero and the general
        // sixteen-entry call's masking, bit-3 spread, byte-mask build and
        // blend all resolve to the same bytes this one selects directly.
        static_assert(BITS == gguf_grid_bits_label(CB),
                      "a grid tile is compiled under one width label and no other");
        static_assert(tile_words<BITS, CB>() == 12, "the IQ1_M tile is 48 bytes");
        using L = typename gguf_grid<CB>::lut;
        static_assert(L::L2 == 0u && L::L3 == 0u,
                      "the one-`prmt` call reaches bytes 0..7 of {L0, L1} alone, so a "
                      "live entry at 8..15 would decode to whatever L0 holds there");
        const uint32_t sel = gguf_grid_sel_iq1m(tile, lane, grid);
        p_lo = gguf_lut8_four(sel & 0xffffu, L::L0, L::L1);
        p_hi = gguf_lut8_four(sel >> 16, L::L0, L::L1);
    }
    else if constexpr (is_gguf_grid_cb(CB))
    {
        // THE GATHER, whose body is `gguf_grid_gather.cuh` beside this file,
        // because the one-row skinny GEMM decodes the same tile in the same lane map and a
        // second copy of a decode diverges without raising anything. What it
        // hands back is the eight LUT indices the collapsed nibble tile would
        // have stored, in the same nibble order, so the codebook call below is
        // the LUT branch's own.
        static_assert(BITS == gguf_grid_bits_label(CB),
                      "a grid tile is compiled under one width label and no other");
        using L = typename gguf_grid<CB>::lut;
        if constexpr (EXL3_I8_CB_IS_GGUF_GRID_QUAD(CB))
        {
            //: THE FOUR-WEIGHT RECORD, in its two spellings. IQ3_S's index is
            //: nine bits and rides a ninth-bit plane between the index and the
            //: sign planes; IQ3_XXS's is eight and fills the record's byte, so
            //: its tile is that plane shorter. One gather body, one flag.
            constexpr bool HAS_HI = (CB == EXL3_I8_CB_GGUF_IQ3S_GRID);
            static_assert(tile_words<BITS, CB>() == (HAS_HI ? 26 : 24),
                          "the IQ3_S tile is 104 bytes -- an index plane, a ninth-bit "
                          "plane and a sign plane -- and the IQ3_XXS tile is 96, the "
                          "same two outer planes with nothing between them");
            //: EIGHT MAGNITUDES, SO THE ONE-`prmt` CALL IS UNAVAILABLE -- all
            //: four LUT registers are live and no selector reaches sixteen
            //: bytes. What replaces it is not a table call at all: with the
            //: sign as a byte mask the weight is a `prmt` and two's complement
            //: per byte -- one `lop3` when the magnitudes are odd (IQ3_S), an
            //: xor and an add when they are not (IQ3_XXS). `ODD` is read off
            //: the table's own bytes, so neither type can take the other's
            //: finish (`gguf_grid_iq3s_four`).
            static_assert(!gguf_lut_is_signed8<L>(),
                          "IQ3_S's and IQ3_XXS's sixteen values fill all four registers; "
                          "a LUT that fit one prmt pair would want the IQ2_XXS decode "
                          "instead");
            uint32_t sgn = 0;
            const uint32_t sel = gguf_grid_sel_iq3<HAS_HI>(tile, lane, grid, sgn);
#if EXL3_I8_GRID_LUT16_CONTROL
            //: THE NULL CONTROL: the general sixteen-entry call on the same
            //: gather, which costs the sign spread the arithmetic decode never
            //: owes. Required to be bit-identical, and it is what prices the
            //: reduction on a card rather than by counting instructions.
            const uint32_t ix = sel | gguf_grid_spread8_to_nib3(sgn);
            p_lo = gguf_lut16_four(ix & 0xffffu, L::L0, L::L1, L::L2, L::L3);
            p_hi = gguf_lut16_four(ix >> 16, L::L0, L::L1, L::L2, L::L3);
#else
            constexpr bool ODD = gguf_grid_mags_odd(L::L0, L::L1);
            p_lo = gguf_grid_iq3s_four<0, ODD>(sel, sgn, L::L0, L::L1);
            p_hi = gguf_grid_iq3s_four<1, ODD>(sel >> 16, sgn, L::L0, L::L1);
#endif
        }
        else
        {
            //: WHICH GATHER IS THE TILE'S, and the tile's shape is what says so.
            //: IQ2_XXS's index is the record's byte; IQ2_XS's and IQ2_S's spill
            //: into a high-bit plane, so their tile is eighteen words and theirs
            //: is the gather that reads it.
            constexpr int HI = gguf_grid_index_hi_bits(CB);
            static_assert(tile_words<BITS, CB>() == (HI ? 18 : 16),
                          "the IQ2_XXS tile is 64 bytes -- eight quad records of two words -- "
                          "and the IQ2_XS/IQ2_S tile is those records plus an 8-byte high "
                          "plane");
            uint32_t sel;
            if constexpr (HI)
                sel = gguf_grid_sel_iq2hi<HI>(tile, lane, grid);
            else
                sel = gguf_grid_sel_iq2xxs(tile, lane, grid);
            //: THE SIGN IS THE SELECTOR'S SECOND REGISTER, not a bit the LUT
            //: has to split back out -- the gather already holds rank and sign
            //: apart, so an index that never merges them costs one `prmt` per
            //: four weights (`gguf_grid_lut8s_four`).
            static_assert(gguf_lut_is_signed8<L>(),
                          "the grid gather's LUT must fit one prmt pair");
            p_lo = gguf_grid_lut8s_four(sel, L::L0, L::L2);
            p_hi = gguf_grid_lut8s_four(sel >> 16, L::L0, L::L2);
        }
    }
    else if constexpr (CB == EXL3_I8_CB_DENSE_FRAG)
    {
        // ALREADY THE OPERAND.  The decode-once prototype's first phase wrote
        // this tile as exactly what every other branch below computes: lane's
        // `(p_lo, p_hi)` at words `2*lane` and `2*lane+1`, 64 words to the
        // tile.  One 8-byte load -- 32 lanes read 256 contiguous bytes, so it
        // is bank-conflict-free by construction -- and no window, no pack, no
        // codebook arithmetic.  This branch is the whole point of that
        // prototype: the mainloop around it is byte-for-byte the served one.
        static_assert(BITS == 8, "a pre-decoded fragment tile is two words per lane, "
                                 "which is tile_words<8>(); another width would not be");
        const uint2 v = *((const uint2*) (tile + 2 * lane));
        p_lo = v.x;
        p_hi = v.y;
    }
    else if constexpr (is_gguf_lut_cb(CB))
    {
        // A GGUF LUT tile holds NIBBLES, not a trellis bitstream, so there is
        // no window extraction at all: at BITS=4 a 16x16 tile is
        // `tile_words<4>() == 32` words, one per lane, holding that lane's
        // eight weights as eight 4-bit indices. e=0..3 in nibbles 0..3 and
        // e=4..7 in nibbles 4..7 -- the repack owes exactly that order.
        static_assert(!is_gguf_lut_cb(CB) || BITS == 4,
                      "a GGUF LUT tile is one uint32 per lane, which is "
                      "tile_words<4>(); another width would not be one word");
        const uint32_t nib = tile[lane];
        using L = gguf_lut<CB>;
        p_lo = gguf_lut16_four(nib & 0xffffu, L::L0, L::L1, L::L2, L::L3);
        p_hi = gguf_lut16_four(nib >> 16, L::L0, L::L1, L::L2, L::L3);
    }
    else if constexpr (is_gguf_nib_ident_cb(CB))
    {
        static_assert(BITS == 4, "a nibble tile is one uint32 per lane, which is "
                                 "tile_words<4>(); another width would not be one word");
        // ONE READ, TWO SPREADS. Nibble e of the lane's word is element e, and
        // the mma wants elements 0..3 as the bytes of p_lo and 4..7 as p_hi.
        // Spreading four nibbles to four bytes is two shift-and-mask steps:
        // (n3 n2 n1 n0) -> (n3 n2 . . n1 n0) -> (n3 . n2 . n1 . n0), each a
        // shift folded with the OR and the mask into one LOP3-class op.
        const uint32_t w = tile[lane];
        auto spread = [](uint32_t x) -> uint32_t {
            x = (x | (x << 8)) & 0x00FF00FFu;
            x = (x | (x << 4)) & 0x0F0F0F0Fu;
            return x;
        };
        p_lo = spread(w & 0xffffu);
        p_hi = spread(w >> 16);
    }
    else if constexpr (is_gguf_ident_cb(CB))
    {
        // NO DECODE. The repack writes a K-quant's fields with `pack_fields`,
        // the trellis bitstream, and a field is its own BITS bits of it with no
        // neighbour's context, so `ident_frag` spreads the lane's run straight
        // into the operand bytes; what is left is the symmetric mapping's
        // constant subtract, which it applies to all four bytes at once.
        //: the midpoint, or nothing -- see EXL3_I8_CB_GGUF_SYM.
        constexpr int BIAS = (CB == EXL3_I8_CB_GGUF_SYM) ? (1 << (BITS - 1)) : 0;
        // int8 HAS TO HOLD THE RESULT, and for the raw mapping that is a
        // statement about the width: an unbiased field is [0, 2^B - 1], which
        // leaves int8 at B = 8. The symmetric one is [-2^(B-1), 2^(B-1) - 1]
        // and fits at every width. A type that wanted an unbiased 8-bit field
        // would need the mma's operand to be something other than s8, so this
        // refuses to compile rather than to wrap.
        static_assert(CB != EXL3_I8_CB_GGUF_RAW || BITS <= 7,
                      "an unbiased field is [0, 2^BITS - 1], which does not fit "
                      "int8 at BITS == 8; no in-scope type asks for that");
        //: OPT-IN, PER LADDER ENTRY. `ident_frag` saves issue slots but moves
        //: ptxas's budget, and on a register-bound arm it moved it into spill
        //: (#4533: 163/167 at 3/4/8 bits, 274, 182, ...). So only the entries
        //: whose budget it was measured not to cost take it (`EXL3_I8_IDV2`);
        //: every other arm compiles the per-field reader it was recorded with.
        if constexpr (IDENT_V2)
        {
            ident_frag<BITS, BIAS, SHFL_NB, IDENT_SPREAD>(tile, lane, p_lo, p_hi);
        }
        else
        {
            constexpr uint32_t FIELD = (1u << BITS) - 1u;
            uint32_t w[8];
            windows_ident<BITS, SHFL_NB>(tile, lane, w);
            p_lo = pack4((int) (w[0] & FIELD) - BIAS, (int) (w[1] & FIELD) - BIAS,
                         (int) (w[2] & FIELD) - BIAS, (int) (w[3] & FIELD) - BIAS);
            p_hi = pack4((int) (w[4] & FIELD) - BIAS, (int) (w[5] & FIELD) - BIAS,
                         (int) (w[6] & FIELD) - BIAS, (int) (w[7] & FIELD) - BIAS);
        }
    }
    else
    {
        // AN `else`, NOT AN EARLY RETURN. `if constexpr` discards only the
        // branch it does not take; whatever follows the block is still
        // instantiated, so a `return` above left `i8_decode<CB>` -- which has
        // no definition for a GGUF codebook, by design -- being named for one.
        uint32_t w[8];
        trellis_windows<BITS, SHFL_NB, DIET>(tile, lane, w);
        if constexpr (NULL_DECODE)
        {
            p_lo = pack4((int) (w[0] & 0xff), (int) (w[1] & 0xff),
                         (int) (w[2] & 0xff), (int) (w[3] & 0xff));
            p_hi = pack4((int) (w[4] & 0xff), (int) (w[5] & 0xff),
                         (int) (w[6] & 0xff), (int) (w[7] & 0xff));
        }
        else if constexpr ((DIET & 4) != 0 && CB == EXL3_I8_CB_MUL1 && ELIDE_CLAMP)
        {
            //: DIET bit 2: the byte-aligned mul1 decode without dp4a (`swar_mul1_four`), the same
            //: bytes. Another codebook's arm under the bit decodes as it would without it.
            p_lo = swar_mul1_four(w);
            p_hi = swar_mul1_four(w + 4);
        }
        else
        {
            p_lo = i8_decode<CB, ELIDE_CLAMP>::four(w);
            p_hi = i8_decode<CB, ELIDE_CLAMP>::four(w + 4);
        }
    }
}

//: The SPLIT decode of one tile: `dq8_i8`'s two words per lane, for each of the
//: two planes (`i8_split`). Trellis codebooks only; the unpack is the same.
template <int BITS, int CB, bool SHFL_NB = false>
__device__ __forceinline__ void dq8_i8_split(const uint32_t* __restrict__ tile, int lane,
                                             uint32_t& h_lo, uint32_t& h_hi, uint32_t& l_lo,
                                             uint32_t& l_hi)
{
    uint32_t w[8];
    trellis_windows<BITS, SHFL_NB, 0>(tile, lane, w);
    i8_split<CB>::four(w, h_lo, l_lo);
    i8_split<CB>::four(w + 4, h_hi, l_hi);
}

// NOTE: the hand-written 4 bpw routine `dq8_i8_4bit` lived here.  It is gone,
// not because a test suite stayed green over its removal -- that would prove
// nothing about a hot mainloop -- but because `sass_4bpw_identity.py` shows
// `dq8_i8<4>` emits its instructions, in its order, with its register
// allocation, across all 138 ladder instantiations.  `receipt_sass_4bpw.txt`.
//
// What it knew that is worth keeping written down: p_lo packs the e=0..3
// weights (column `grp`, permuted rows 4*tid..4*tid+3) and p_hi packs e=4..7
// (column `grp+8`, the same rows); and SHFL_NEIGHBOUR is a 4 bpw-only lever
// because the second word the extractor reads is (lane+31)&31 of the SAME
// 32-word tile -- lane-1's word, inside the same warp -- only when one word
// serves exactly one lane.  `win8_aligned` carries that guard as `BITS == 4`.

