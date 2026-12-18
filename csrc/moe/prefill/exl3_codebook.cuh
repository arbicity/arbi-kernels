// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// EXL3 trellis codebooks: ONE table of constants and ONE decode, for every kernel family.
//
// The codebooks and every constant below are exllamav3's (turboderp, MIT; see NOTICE and
// arbi_serve/weight_quant/skinny_gemm/csrc/exl3_moe/LICENSE.upstream). This file restates
// exllamav3's `quant/codebook.cuh` (`decode_3inst<cb>`, `decode_3inst_2<cb>`) operation for
// operation, so a value decoded here is bit-identical to one decoded there; the native
// reconstruct is held bit for bit to the CPU decoders of tests/_exl3_cpu_reference.py
// (tests/test_exl3_codec_reconstruct_bitident_gpu.py). It is the codec core of
// docs/design/exl3-native.md §4.2: SIMT, MMA, int8 and coop2 move onto it in stage 2, and a
// constant spelled anywhere else is a second copy to retire.
//
// A codebook maps a 16-bit trellis STATE (the window `trellis.cuh` extracts) to one fp16 weight
// in the rotated basis. The id `CB` is exllamav3's numbering, mirrored by
// `weight_quant/exl3/codebook_ids.py` and `weight_quant/exl3/format/codebook.py`:
//   0  3INST  x * 89226354 + 64248484, lop3, fp16 add of the halves
//   1  MCG    x * 0xCBAC1FED,          lop3, fp16 add of the halves
//   2  MUL1   x * 0x83DCD12D,          byte sum (dp4a), one fp16 fma
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace exl3_codec {

// ---- the constants, once -------------------------------------------------------------------
constexpr int CB_3INST = 0;
constexpr int CB_MCG = 1;
constexpr int CB_MUL1 = 2;

constexpr uint32_t CB_3INST_MULT = 89226354u;
constexpr uint32_t CB_3INST_ADD = 64248484u;
constexpr uint32_t CB_MCG_MULT = 0xCBAC1FEDu;
constexpr uint32_t CB_MUL1_MULT = 0x83DCD12Du;
// (x & LOP3_AND) ^ LOP3_XOR turns a product into two fp16 bit patterns (lop3 LUT 0x6A).
constexpr uint32_t CB_LOP3_AND = 0x8FFF8FFFu;
constexpr uint32_t CB_LOP3_XOR = 0x3B603B60u;
// mul1: 0x6400 + bytesum is the fp16 bit pattern of 1024 + bytesum; then h * K_INV + K_BIAS.
constexpr uint32_t CB_MUL1_ACC = 0x6400u;
constexpr uint16_t CB_MUL1_K_INV = 0x1EEEu;   // fp16 0.006771 (~1/147.7)
constexpr uint16_t CB_MUL1_K_BIAS = 0xC931u;  // fp16 -10.3828125

template <int CB>
struct codebook_valid
{
    static constexpr bool value = CB == CB_3INST || CB == CB_MCG || CB == CB_MUL1;
};

// ---- primitives ------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cb_lop3(uint32_t x)
{
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
    return x;
}

__device__ __forceinline__ half2 cb_as_half2(uint32_t x)
{
    return *reinterpret_cast<half2*>(&x);
}

__device__ __forceinline__ half cb_as_half(uint16_t x)
{
    return __ushort_as_half(x);
}

// The product a state is multiplied into. 3INST adds after the multiply.
template <int CB>
__device__ __forceinline__ uint32_t cb_product(uint32_t x)
{
    static_assert(codebook_valid<CB>::value, "unknown EXL3 codebook");
    if constexpr (CB == CB_3INST) return x * CB_3INST_MULT + CB_3INST_ADD;
    if constexpr (CB == CB_MCG) return x * CB_MCG_MULT;
    return x * CB_MUL1_MULT;
}

// ---- decode: one state -> one fp16 -----------------------------------------------------------
template <int CB>
__device__ __forceinline__ half decode(uint32_t state)
{
    uint32_t x = cb_product<CB>(state);
    if constexpr (CB == CB_MUL1)
    {
        const uint32_t sum = __dp4a(x, 0x01010101u, CB_MUL1_ACC);
        return __hfma(cb_as_half((uint16_t) sum), cb_as_half(CB_MUL1_K_INV), cb_as_half(CB_MUL1_K_BIAS));
    }
    else
    {
        const half2 h = cb_as_half2(cb_lop3(x));
        return __hadd(__low2half(h), __high2half(h));
    }
}

// ---- decode: two states -> one fp16 pair (s0 -> .x, s1 -> .y) ----------------------------------
template <int CB>
__device__ __forceinline__ half2 decode2(uint32_t s0, uint32_t s1)
{
    uint32_t x0 = cb_product<CB>(s0);
    uint32_t x1 = cb_product<CB>(s1);
    if constexpr (CB == CB_MUL1)
    {
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, CB_MUL1_ACC);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, CB_MUL1_ACC);
        const half2 k_inv = __half2half2(cb_as_half(CB_MUL1_K_INV));
        const half2 k_bias = __half2half2(cb_as_half(CB_MUL1_K_BIAS));
        return __hfma2(__halves2half2(cb_as_half((uint16_t) sum0), cb_as_half((uint16_t) sum1)), k_inv, k_bias);
    }
    else
    {
        const half2 h0 = cb_as_half2(cb_lop3(x0));
        const half2 h1 = cb_as_half2(cb_lop3(x1));
        return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
    }
}


// ---- the int8 projection: one state -> one int8 (the int8 GEMM family) ------------------------
//
// The int8 GEMM decodes a state straight to an int8 on a fixed grid instead of to fp16. The grid
// is a property of the codebook, derived in the python that owns it (`mul1_grid.py`,
// `mcg_grid.py`, which are the test oracles for the constants below:
// tests/test_exl3_codec_constants.py) and proved over the full 65536-state domain there
// (tests/test_exl3_mul1_int8_grid.py, tests/test_exl3_mcg_int8_grid.py). The int8 build still
// receives the same four values as `-DEXL3_I8_*` from python, and `arbi_i8_constants.cuh`
// static_asserts they equal these, so the two homes cannot drift apart.

//: mul1: s = (bytesum - 510 + ROUND_ADDEND) >> 2, the addend folded into dp4a's (`DP4A_ADDEND`).
constexpr uint32_t CB_MUL1_I8_DP4A_ADDEND = 0xFFFFFE03u;
//: mcg: q + BYTE_BIAS is the low byte of hfma(v, FMA_SCALE, FMA_MAGIC) (fp16 bit patterns).
constexpr uint16_t CB_MCG_I8_FMA_SCALE = 0x5000u;   // 32.0 = 1 / W_SCALE
constexpr uint16_t CB_MCG_I8_FMA_MAGIC = 0x6480u;   // 1152.0 = 1024 + BYTE_BIAS
constexpr uint32_t CB_MCG_I8_BYTE_BIAS = 0x80u;

// mul1. ELIDE_CLAMP drops the int8 saturation, which is DEAD CODE over this codebook. This is a
// closed case analysis, not a sample. The decoded value is s = (bytesum - 509) >> 2, where
// bytesum is the sum of the four bytes of (state * 0x83DCD12D) and the state is 16 bits -- so the
// input set is exactly the 65536 values enumerated by `clamp_reach.py`.
//
// At the addend -509 s spans [-128, +124]: the low bound is ATTAINED, by exactly ONE state --
// 0, the only window with bytesum = 0. The clamp is still dead, because dead means the clamp
// never CHANGES a value, and s < -128 requires bytesum < -3, which is impossible for a sum of
// four bytes. Saturating high would require bytesum >= 1021, beyond the four-byte maximum
// reachable from a 16-bit state. ptxas cannot derive any of this because it cannot bound
// __dp4a's result, so it emits two IMNMX per decoded weight. `false` is the null control and
// keeps the saturating path byte for byte; `sweep_shapes.py` requires the two to be
// BIT-IDENTICAL on real weights.
template <bool ELIDE_CLAMP = false>
__device__ __forceinline__ int mul1_i8(uint32_t state)
{
    uint32_t x = state * CB_MUL1_MULT;
    // Three unsigned operands -> __dp4a(unsigned, unsigned, unsigned). INCREASING the addend
    // increases the rounding term, so 0xFFFFFE05 is +3, not +1.
    int s = ((int) __dp4a(x, 0x01010101u, CB_MUL1_I8_DP4A_ADDEND)) >> 2;
    if constexpr (ELIDE_CLAMP) return s;
    return s > 127 ? 127 : (s < -128 ? -128 : s);
}

//: mul1 with the ``>> 2`` folded into dp4a's MULTIPLIER, so the int8 lands on a BYTE BOUNDARY:
//: ``__dp4a(x, 0x40404040, 64 * ADDEND)`` is ``64 * (bytesum(x) + ADDEND)``, and an arithmetic
//: ``>> 8`` of that is ``floor((bytesum + ADDEND) / 4)`` -- `mul1_i8`'s value, exactly. So BYTE 1
//: of the result IS the int8 and BYTE 0 holds 64 * ((bytesum + ADDEND) mod 4), the split
//: decode's residual. 64 puts bit 2 at bit 8; the largest u8 x u8 product it makes is 255 * 64,
//: so four of them plus the addend stay far inside dp4a's int32 accumulator.
__device__ __forceinline__ uint32_t mul1_i8_bytealigned(uint32_t state)
{
    uint32_t x = state * CB_MUL1_MULT;
    return (uint32_t) __dp4a(x, 0x40404040u, (uint32_t) ((int32_t) CB_MUL1_I8_DP4A_ADDEND * 64));
}

//: `mul1_i8_bytealigned` without dp4a, the int8 in BYTE 3: one prmt and two IMAD. ``x - 255 * b``
//: (b = bytes 1, 3 of x in the 16-bit halves) is the two pair sums, each <= 510; times 0x00400040
//: the top half is ``64 * bytesum`` (<= 65280) with no carry from the low half (64 * 510), so the
//: addend's ``64 * ADDEND << 16`` leaves ``floor((bytesum + ADDEND) / 4)`` in byte 3 -- the value
//: byte 1 of `mul1_i8_bytealigned` holds, for every state.
__device__ __forceinline__ uint32_t mul1_i8_swar(uint32_t state)
{
    const uint32_t x = state * CB_MUL1_MULT;
    const uint32_t b = __byte_perm(x, 0u, 0x4341u);
    return (x - 255u * b) * 0x00400040u + ((uint32_t) ((int32_t) CB_MUL1_I8_DP4A_ADDEND * 64) << 16);
}

// mcg. `decode2<CB_MCG>` verbatim -- multiply, lop3, and the half2 crossbar that sums the two
// halves -- with ONE hfma2 appended. `v` spans [-3.94921875, +3.94921875] over the whole
// 65536-state domain, so `v / W_SCALE + (1024 + 128)` spans [1025.625, 1278.375]: strictly inside
// the fp16 binade [1024, 2048), where the ulp is exactly 1. There the fma's own
// round-to-nearest IS the quantisation, the result is an exact integer, and its LOW BYTE is
// q + 128 -- exactly rint(v / W_SCALE), the NEAREST int8 grid point to the fp16 weight. Two
// states at a time, because the crossbar is half2-shaped.
__device__ __forceinline__ uint32_t mcg_i8_pair(uint32_t s0, uint32_t s1)
{
    // Both products, then both lop3s: the order the int8 family's receipts were taken in.
    const uint32_t p0 = cb_product<CB_MCG>(s0);
    const uint32_t p1 = cb_product<CB_MCG>(s1);
    const uint32_t x0 = cb_lop3(p0);
    const uint32_t x1 = cb_lop3(p1);
    union { uint32_t u; half2 h; } c0, c1, r;
    c0.u = x0;
    c1.u = x1;
    half2 v = __hadd2(__lows2half2(c0.h, c1.h), __highs2half2(c0.h, c1.h));
    r.h = __hfma2(v, __half2half2(cb_as_half(CB_MCG_I8_FMA_SCALE)),
                  __half2half2(cb_as_half(CB_MCG_I8_FMA_MAGIC)));
    return r.u;
}

//: The four low bytes of two `mcg_i8_pair` results, de-biased. One PRMT and one LOP3 for four
//: weights.
__device__ __forceinline__ uint32_t mcg_i8_pack4(uint32_t r0, uint32_t r1)
{
    uint32_t p;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(p) : "r"(r0), "r"(r1));
    return p ^ (CB_MCG_I8_BYTE_BIAS * 0x01010101u);
}

//: The SATURATING control for the byte read above: ten bits instead of eight, clamped. Over the
//: real codebook bit-identical to `mcg_i8_pack4`'s byte; the int8 family's shapes 70-73 keep that
//: testable on the same binary.
__device__ __forceinline__ int mcg_i8_sat_one(uint32_t half_bits)
{
    int q = (int) (half_bits & 0x3ffu) - (int) CB_MCG_I8_BYTE_BIAS;
    return q > 127 ? 127 : (q < -128 ? -128 : q);
}

//: The PURE-INTEGER mcg decode, the other form of the same map. Each 16-bit half is
//: (-1)^s * (1024 + M) * 2^(E-25) with E in 12..15, so 2^13 times it is (1024 + M) << (E - 12).
//: Sum the two halves at that scale and `(V + 128) >> 8` is the int8, round-half-up. EXACT, ties
//: the fp16 form's rel-MSE over the full domain (they differ on 1028 half-way states), and
//: dearer: kept as the control that makes "the fp16 form was chosen on instruction count" a
//: measurement (`mcg_grid.py` owns the accuracy half).
__device__ __forceinline__ int mcg_half_int(uint32_t h)
{
    // Bits 14..12 are 0b011 by construction, so E - 12 is bits 11..10.
    int mag = (int) (1024u + (h & 0x3ffu)) << ((h >> 10) & 3u);
    return (h & 0x8000u) ? -mag : mag;
}

__device__ __forceinline__ int mcg_i8_int(uint32_t state)
{
    const uint32_t x = cb_lop3(cb_product<CB_MCG>(state));
    int v = mcg_half_int(x & 0xffffu) + mcg_half_int(x >> 16);
    // 128 is HALF A STEP of the >> 8 (`mcg_grid.SHIFT_ADDEND`), not the byte bias.
    return (v + 128) >> 8;
}

//: mcg as two int8 planes, w = (hi + lo / 256) * W_SCALE, for two states: `rq` is
//: `mcg_i8_pair`'s biased pair (the hi plane) and `rl` the biased lo plane. Taking the hi integer
//: back out (one fma) leaves the residual d = 32 v - q exactly (Sterbenz: |d| <= 1/2 on v's own
//: grid), and 256 d + 1152 is the lo plane biased into the same binade. A tie rounds q to even
//: and can leave d = +1/2, i.e. lo = +128, which saturates to 127.
__device__ __forceinline__ void mcg_i8_split_pair(uint32_t s0, uint32_t s1, uint32_t& rq,
                                                  uint32_t& rl)
{
    // Both products, then both lop3s: the order the int8 family's receipts were taken in.
    const uint32_t p0 = cb_product<CB_MCG>(s0);
    const uint32_t p1 = cb_product<CB_MCG>(s1);
    const uint32_t x0 = cb_lop3(p0);
    const uint32_t x1 = cb_lop3(p1);
    union { uint32_t u; half2 h; } c0, c1, q, l;
    c0.u = x0;
    c1.u = x1;
    const half2 v = __hadd2(__lows2half2(c0.h, c1.h), __highs2half2(c0.h, c1.h));
    const half2 k32 = __half2half2(cb_as_half(CB_MCG_I8_FMA_SCALE));
    const half2 mag = __half2half2(cb_as_half(CB_MCG_I8_FMA_MAGIC));
    q.h = __hfma2(v, k32, mag);
    const half2 d = __hfma2(v, k32, __hsub2(mag, q.h));
    l.h = __hfma2(d, __half2half2(cb_as_half(0x5C00u)), mag);  // 256
    // 1279 = 1152 + 127: the one value past int8 (a tie's +128) saturates.
    l.h = __hmin2(l.h, __half2half2(cb_as_half(0x64FFu)));
    rq = q.u;
    rl = l.u;
}

}  // namespace exl3_codec
