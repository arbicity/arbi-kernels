// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// ONE CODEBOOK INDEX -> ONE int8, for every codebook the kernel carries.
// `i8_decode<CB, ELIDE_CLAMP>` has no primary definition, so a codebook with
// no int8 decode cannot be instantiated: this file is the complete list of
// what the mainloop can be built for, and adding one here is what makes it
// reachable at all.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "arbi_i8_constants.cuh"
#include "arbi_i8_grid_tables.cuh"
#include "format/trellis_codec.cuh"
#include "exl3_codebook.cuh"

//: ARBI w20lloyd-tb's 256-byte LUT exposed through the same `gguf_grid_ranks` hook the mainloop
//: already uses to stage shared-memory tables once per CTA into `sGrid`.
template <>
struct gguf_grid_ranks<EXL3_I8_CB_ARBI_W20TB>
{
    static __device__ __forceinline__ const uint32_t* table()
    {
        return reinterpret_cast<const uint32_t*>(arbi::wf::kArbiLloydW20LutDev);
    }
};

//: The sixteen int8 values each LUT codebook stands for, as four packed words.
//: `tools/int8_gemm/gguf_lut_tables.py` derives and round-trips these from the
//: format's own tables; they are transcribed here so the kernel carries no
//: table lookup at runtime.
template <int CB>
struct gguf_lut;

template <>
struct gguf_lut<EXL3_I8_CB_GGUF_IQ4>
{
    //: llama.cpp `kvalues_iq4nl`, shared by IQ4_NL and IQ4_XS.
    static constexpr uint32_t L0 = 0xbfad9881u;  // -127 -104  -83  -65
    static constexpr uint32_t L1 = 0xf6eaddcfu;  //  -49  -35  -22  -10
    static constexpr uint32_t L2 = 0x26190d01u;  //    1   13   25   38
    static constexpr uint32_t L3 = 0x71594535u;  //   53   69   89  113
};

template <>
struct gguf_lut<EXL3_I8_CB_GGUF_IQ3S>
{
    //: IQ3_S's reachable weights: the grid's eight magnitudes with the sign
    //: plane folded in, so index bit 3 IS the sign. The repack owes this
    //: ordering.
    static constexpr uint32_t L0 = 0x07050301u;  //   1   3   5   7
    static constexpr uint32_t L1 = 0x0f0d0b09u;  //   9  11  13  15
    static constexpr uint32_t L2 = 0xf9fbfdffu;  //  -1  -3  -5  -7
    static constexpr uint32_t L3 = 0xf1f3f5f7u;  //  -9 -11 -13 -15
};

template <>
struct gguf_lut<EXL3_I8_CB_GGUF_IQ2>
{
    //: IQ2_XXS/IQ2_XS/IQ2_S's shared reachable weights: three magnitude bytes
    //: with sign folded in (`tools/int8_gemm/
    //: iq2_and_iq3xxs_collapse_to_lut.py`), six of the sixteen slots used.
    //: Index bit 3 is the sign, ranks 0..2 (and 8..10) ascending -- the same
    //: shape IQ3_S's own table uses, just narrower.
    static constexpr uint32_t L0 = 0x002b1908u;  //    8   25   43    0
    static constexpr uint32_t L1 = 0x00000000u;  //    0    0    0    0
    static constexpr uint32_t L2 = 0x00d5e7f8u;  //   -8  -25  -43    0
    static constexpr uint32_t L3 = 0x00000000u;  //    0    0    0    0
};

template <>
struct gguf_lut<EXL3_I8_CB_GGUF_IQ3XXS>
{
    //: IQ3_XXS's own reachable weights: eight magnitude bytes with sign
    //: folded in (`tools/int8_gemm/iq2_and_iq3xxs_collapse_to_lut.py`) --
    //: IQ3_S's exact shape, all sixteen slots used, but a DIFFERENT sixteen.
    static constexpr uint32_t L0 = 0x1c140c04u;  //    4   12   20   28
    static constexpr uint32_t L1 = 0x3e342c24u;  //   36   44   52   62
    static constexpr uint32_t L2 = 0xe4ecf4fcu;  //   -4  -12  -20  -28
    static constexpr uint32_t L3 = 0xc2ccd4dcu;  //  -36  -44  -52  -62
};

template <>
struct gguf_lut<EXL3_I8_CB_GGUF_IQ1M>
{
    //: IQ1_M's reachable weights, in EIGHTHS: `grid + delta` (`grid` in
    //: {-1,0,1}, `delta` in +-1/8) times eight is exactly {-9,-7,-1,1,7,9},
    //: six of sixteen slots used (`tools/int8_gemm/iq1m_collapses_to_lut.py`).
    //: The block's own `d` carries the matching `/8` -- this table stays
    //: plain integers like every other codebook here.
    static constexpr uint32_t L0 = 0x00090701u;  //    1    7    9    0
    static constexpr uint32_t L1 = 0x00000000u;  //    0    0    0    0
    static constexpr uint32_t L2 = 0x00f7f9ffu;  //   -1   -7   -9    0
    static constexpr uint32_t L3 = 0x00000000u;  //    0    0    0    0
};

//: THE RECODE CLASS'S TABLE: the SAME six weights `gguf_lut<IQ2>` carries,
//: relabelled so the code is three bits and the eight bytes `prmt` selects
//: from hold the whole set. Index is `rank | (sign << 2)`, ranks 0..2, so a
//: selector nibble is 0..6 -- never 8..15 and never bit 3, which is what
//: takes the sixteen-entry table's mask and blend out of the decode.
template <int CB>
struct gguf_oct_lut;

template <>
struct gguf_oct_lut<EXL3_I8_CB_GGUF_IQ2_OCT>
{
    static constexpr uint32_t L0 = 0x002b1908u;  //    8   25   43    0
    static constexpr uint32_t L1 = 0x00d5e7f8u;  //   -8  -25  -43    0
};

template <>
struct gguf_oct_lut<EXL3_I8_CB_GGUF_IQ2_TRI>
{
    static constexpr uint32_t L0 = 0x002b1908u;
    static constexpr uint32_t L1 = 0x00d5e7f8u;
};

template <>
struct gguf_oct_lut<EXL3_I8_CB_GGUF_IQ2_TRI_PRE>
{
    static constexpr uint32_t L0 = 0x002b1908u;
    static constexpr uint32_t L1 = 0x00d5e7f8u;
};

//: four 3-bit codes, in nibbles 0..3 of `sel4`, to four packed int8. ONE
//: instruction, because the value set fits the eight bytes `prmt` reaches.
__device__ __forceinline__ uint32_t gguf_lut8_four(uint32_t sel4, uint32_t L0, uint32_t L1)
{
    return __byte_perm(L0, L1, sel4);
}

//: THE GRID CLASS'S VALUE SET, one per grid codebook: which LUT the gathered
//: ranks index. WHICH TABLE the gather reads is not here: it is
//: `gguf_grid_ranks<CB>`, generated beside the arrays it names
//: (`arbi_i8_grid_tables.cuh`) and read by the one-row skinny GEMM too, so the two
//: kernels cannot stage different tables for one codebook. A codebook with no
//: specialisation cannot be instantiated as a grid decode, which is how the
//: list here stays the complete one.
template <int CB>
struct gguf_grid;

template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ2XXS_GRID>
{
    //: the value set the ranks index.
    using lut = gguf_lut<EXL3_I8_CB_GGUF_IQ2>;
};

//: IQ1_M's six weights ORDERED BY THE GATHER, which is the one place a GGUF
//: value set is not magnitude-and-sign. The gathered code is `grid + 1` in
//: {0, 1, 2}; the kernel doubles it and ORs the lane's delta bit in, so the
//: index is `2*(grid + 1) + dneg` and the value is `8*grid - (2*dneg - 1)`.
//: Its own struct rather than a `gguf_lut` specialisation, because
//: `gguf_lut<CB>` is the LUT-COLLAPSE family's table and this is not one --
//: the collapsed spelling of the same weights is `gguf_lut<..._IQ1M>`, in
//: IQ1M_VALUES' order, and the two must not be confusable.
struct arbi_i8_iq1m_grid_lut
{
    static constexpr uint32_t L0 = 0xff01f7f9u;  //   -7   -9    1   -1
    static constexpr uint32_t L1 = 0x00000709u;  //    9    7    0    0
    static constexpr uint32_t L2 = 0x00000000u;  //    0    0    0    0
    static constexpr uint32_t L3 = 0x00000000u;  //    0    0    0    0
};

template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ1M_GRID>
{
    using lut = arbi_i8_iq1m_grid_lut;
};

template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ3S_GRID>
{
    //: the value set the ranks index -- the collapse's own sixteen.
    using lut = gguf_lut<EXL3_I8_CB_GGUF_IQ3S>;
};

//: THE SAME VALUE SET, A LONGER TABLE. IQ2_XS's grid is 512 entries and IQ2_S's
//: 1024, and both rank into IQ2's six values exactly as IQ2_XXS's 256 do --
//: which `tools/int8_gemm/gguf_grid_tables.py` CHECKS when it renders each
//: table rather than assuming from the family name.
template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ2XS_GRID>
{
    using lut = gguf_lut<EXL3_I8_CB_GGUF_IQ2>;
};

template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ2S_GRID>
{
    using lut = gguf_lut<EXL3_I8_CB_GGUF_IQ2>;
};

//: IQ3_S'S RECORD, HALF THE ENTRIES, AND A DIFFERENT VALUE SET. IQ3_XXS's grid
//: is 256 entries of four nibble ranks, two to a word -- 128 words of shared
//: memory, the smallest table the gather class carries. Its magnitudes are
//: `{4,12,20,28,36,44,52,62}` where IQ3_S's are the odd integers, so it ranks
//: into its OWN sixteen and the two tables cannot be shared.
template <>
struct gguf_grid<EXL3_I8_CB_GGUF_IQ3XXS_GRID>
{
    using lut = gguf_lut<EXL3_I8_CB_GGUF_IQ3XXS>;
};

// THE TRELLIS CODEBOOKS' int8 PROJECTION is the codec core's
// (`codec/codebook.cuh`: `mul1_i8`, `mul1_i8_bytealigned`, `mcg_i8_pair`,
// `mcg_i8_pack4`, `mcg_i8_sat_one`, `mcg_i8_int`, `mcg_i8_split_pair`), with
// the proofs of their ranges beside them. This file keeps only the dispatch:
// which projection each codebook id compiles to, the packing, and the GGUF
// tables above, which are not EXL3's.

__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d)
{
    return ((uint32_t) (a & 0xff)) | (((uint32_t) (b & 0xff)) << 8) |
           (((uint32_t) (c & 0xff)) << 16) | (((uint32_t) (d & 0xff)) << 24);
}

__device__ __forceinline__ uint32_t byte_aligned_mul1_four(const uint32_t* __restrict__ w)
{
    const uint32_t r0 = exl3_codec::mul1_i8_bytealigned(w[0]);
    const uint32_t r1 = exl3_codec::mul1_i8_bytealigned(w[1]);
    const uint32_t r2 = exl3_codec::mul1_i8_bytealigned(w[2]);
    const uint32_t r3 = exl3_codec::mul1_i8_bytealigned(w[3]);
    // Byte 1 of each, in pack4's order: two prmt to pair them, one to join.
    const uint32_t t0 = __byte_perm(r0, r1, 0x5151u);
    const uint32_t t1 = __byte_perm(r2, r3, 0x5151u);
    return __byte_perm(t0, t1, 0x5410u);
}

//: `byte_aligned_mul1_four`'s bytes from the dp4a-free projection (`mul1_i8_swar`, byte 3).
__device__ __forceinline__ uint32_t swar_mul1_four(const uint32_t* __restrict__ w)
{
    const uint32_t r0 = exl3_codec::mul1_i8_swar(w[0]);
    const uint32_t r1 = exl3_codec::mul1_i8_swar(w[1]);
    const uint32_t r2 = exl3_codec::mul1_i8_swar(w[2]);
    const uint32_t r3 = exl3_codec::mul1_i8_swar(w[3]);
    return __byte_perm(__byte_perm(r0, r1, 0x7373u), __byte_perm(r2, r3, 0x7373u), 0x5410u);
}

// ---------------------------------------------------------------------------
// The codebook axis.  One primary template with NO definition, so a codebook
// that has no int8 decode -- exl3's `default` (cb 0), and the refusing
// sentinel -- cannot be instantiated at all rather than silently picking one.
// ---------------------------------------------------------------------------
template <int CB, bool ELIDE_CLAMP>
struct i8_decode;

//: `gguf_lut16_four` -- the sixteen-entry LUT both kernels call -- lives in
//: `gguf_grid_gather.cuh`, beside the one-`prmt` IQ2 call, so the one-row
//: skinny GEMM reads the same body rather than a transcription of it.

//: does this codebook's LUT fit in ONE `prmt` pair? `L1` and `L3` unused means
//: every live entry is a byte of `{L0, L2}`, which is exactly the eight bytes a
//: `prmt` selector reaches -- so the sixteen-entry blend has nothing to do and
//: the index is three bits, rank at 0..1 and SIGN AT BIT 2 rather than bit 3.
//: IQ2 and IQ1_M are three magnitudes and their negatives; IQ3_S and IQ3_XXS
//: are eight magnitudes and spill into `L1`, and IQ4_NL is not sign-symmetric
//: at all, so both keep `gguf_lut16_four`.
template <class L>
__device__ __host__ __forceinline__ constexpr bool gguf_lut_is_signed8()
{
    return L::L1 == 0u && L::L3 == 0u;
}

template <bool ELIDE_CLAMP>
struct i8_decode<EXL3_I8_CB_MUL1, ELIDE_CLAMP>
{
    static __device__ __forceinline__ uint32_t four(const uint32_t* __restrict__ w)
    {
        if constexpr (ELIDE_CLAMP)
        {
            // Same value, one fewer instruction per weight.
            return byte_aligned_mul1_four(w);
        }
        else
        {
            // The saturating path needs the shifted value back to compare
            // against +-127, which is the shift the fold removes.
            return pack4(exl3_codec::mul1_i8<false>(w[0]), exl3_codec::mul1_i8<false>(w[1]),
                         exl3_codec::mul1_i8<false>(w[2]), exl3_codec::mul1_i8<false>(w[3]));
        }
    }
};

template <bool ELIDE_CLAMP>
struct i8_decode<EXL3_I8_CB_MCG, ELIDE_CLAMP>
{
    static __device__ __forceinline__ uint32_t four(const uint32_t* __restrict__ w)
    {
        uint32_t r0 = exl3_codec::mcg_i8_pair(w[0], w[1]);
        uint32_t r1 = exl3_codec::mcg_i8_pair(w[2], w[3]);
        if constexpr (ELIDE_CLAMP) return exl3_codec::mcg_i8_pack4(r0, r1);
        return pack4(exl3_codec::mcg_i8_sat_one(r0), exl3_codec::mcg_i8_sat_one(r0 >> 16),
                     exl3_codec::mcg_i8_sat_one(r1), exl3_codec::mcg_i8_sat_one(r1 >> 16));
    }
};

// ---------------------------------------------------------------------------
// THE SPLIT DECODE: each weight as two int8 planes, w = (hi + lo / 256) * W_SCALE,
// for the mainloop's SPLIT operands. Both trellis codebooks reach this EXACTLY
// on the weight exl3 decodes, and the reason is a property of each codebook:
//
// mul1. exl3 decodes (1024 + bytesum) * K_INV + BIAS in one hfma2 (0x1eee,
// 0xc931; `decode_pair_cb2_dp4a_`), i.e. (bytesum - 510.2683) K_INV, and
// W_SCALE is 4 K_INV, so the int8 grid is every fourth codebook level and the
// residual is one of four values, each off the level grid by the same 0.2683.
// The hi plane is the served byte-aligned decode, q = floor((bytesum - 509) / 4)
// in byte 1 of the dp4a; with bytesum - 509 = 4q + m, the residual is
// (m - 1.2683) levels = 64 m - 81.17 at W_SCALE / 256, and byte 0 of the same
// dp4a already holds 64 m. 64 m - 81 as a byte is 64 (m ^ 2) + 47, so the whole
// lo plane is one lop3 on the gathered byte 0s: (P ^ 0x80..) | 0x2f... The
// plane sits within 0.17/64 of a level of the unrounded weight -- inside the
// fp16 rounding of the served decode itself. Ranges: hi [-128, 124], lo
// [-81, 111].
//
// mcg. The fp16 weight v is |v| < 4, so 32 v + 1152 sits in [1024, 2048) where
// the fp16 ulp is 1 and the fma's rounding IS the int8 grid (`mcg_i8_pair`).
// Taking that integer back out (one hsub2) leaves the residual d = 32 v - q
// exactly (Sterbenz: |d| <= 1/2 and d is on v's own grid), and 256 d + 1152 is
// the lo plane biased into the same binade -- exact wherever v's ulp is at
// least 2^-13 (|v| >= 1/8), rounded to 2^-13 below that. A tie rounds q to
// even and can leave d = +1/2, i.e. lo = +128, which saturates to 127.
// ---------------------------------------------------------------------------
template <int CB>
struct i8_split;

template <>
struct i8_split<EXL3_I8_CB_MUL1>
{
    static __device__ __forceinline__ void four(const uint32_t* __restrict__ w, uint32_t& hi,
                                                uint32_t& lo)
    {
        const uint32_t r0 = exl3_codec::mul1_i8_bytealigned(w[0]);
        const uint32_t r1 = exl3_codec::mul1_i8_bytealigned(w[1]);
        const uint32_t r2 = exl3_codec::mul1_i8_bytealigned(w[2]);
        const uint32_t r3 = exl3_codec::mul1_i8_bytealigned(w[3]);
        hi = __byte_perm(__byte_perm(r0, r1, 0x5151u), __byte_perm(r2, r3, 0x5151u), 0x5410u);
        const uint32_t p =
            __byte_perm(__byte_perm(r0, r1, 0x4040u), __byte_perm(r2, r3, 0x4040u), 0x5410u);
        // 64 m - 81 per byte (see above); one lop3.
        lo = (p ^ 0x80808080u) | 0x2f2f2f2fu;
    }
};

template <>
struct i8_split<EXL3_I8_CB_MCG>
{
    static __device__ __forceinline__ void two(uint32_t i0, uint32_t i1, uint32_t& rq, uint32_t& rl)
    {
        exl3_codec::mcg_i8_split_pair(i0, i1, rq, rl);
    }
    static __device__ __forceinline__ void four(const uint32_t* __restrict__ w, uint32_t& hi,
                                                uint32_t& lo)
    {
        uint32_t q0, l0, q1, l1;
        two(w[0], w[1], q0, l0);
        two(w[2], w[3], q1, l1);
        hi = exl3_codec::mcg_i8_pack4(q0, q1);
        lo = exl3_codec::mcg_i8_pack4(l0, l1);
    }
};

//: The mcg integer form, as a codebook so it reaches the mainloop through the
//: SAME dispatch and the same tile shapes.  A micro-benchmark of the decode
//: alone would be decode-bound, and the NULL_DECODE control says deleting the
//: whole mul1 decode is worth only 1.086x -- so the difference between two
//: decodes has to be measured where the loads and the MMAs are, not beside
//: them.
template <bool ELIDE_CLAMP>
struct i8_decode<EXL3_I8_CB_MCG_INT, ELIDE_CLAMP>
{
    static __device__ __forceinline__ uint32_t four(const uint32_t* __restrict__ w)
    {
        int q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int v = exl3_codec::mcg_i8_int(w[j]);
            q[j] = ELIDE_CLAMP ? v : (v > 127 ? 127 : (v < -128 ? -128 : v));
        }
        return pack4(q[0], q[1], q[2], q[3]);
    }
};

// ---------------------------------------------------------------------------
// K governs the UNPACK; it does not govern the DECODE. The trellis state is 16
// bits at every K -- K is only how many NEW bits shift in per weight -- so the
// codebook domain is the same 65536 values at 1 bpw as at 8, and the
// projections' full-domain proofs (tests/test_exl3_mul1_int8_grid.py,
// tests/test_exl3_mcg_int8_grid.py) carry over UNCHANGED. The unpack is the
// codec core's lane extractor (`exl3_codec::lane_windows`, `codec/trellis.cuh`),
// the same one the coop2 MoE kernel reads.
