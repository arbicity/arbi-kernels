// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE GRID GATHER, and the only copy of it. Two kernels decode the grid tile —
// the batched int8 GEMM (`arbi_i8_unpack.cuh`, `dq8_i8`) and the one-row skinny GEMM
// (`skinny_gemm/csrc/_skinny_gemm_loaders.cuh`) — and they read the SAME bytes in the SAME
// lane map, so the body lives here and neither owns it. Two copies of a decode
// diverge silently: both arms stay in range, both keep decoding, and the
// difference is a wrong weight nothing raises.
//
// WHAT THE TILE IS. A 16x16 tile of an IQ2_XXS tensor, as
// `gguf/grid_tile.py::pack_grid_tile_iq2xxs` writes it: ggml's own indices in
// QUAD RECORDS. The tile is 32 grid entries and their 32 `ksigns` bytes —
// sixteen columns by two k-halves — in eight records of two words: word `2g`
// holds the four entry bytes of lane-quad `g` (columns `g` and `g + 8` in both
// k-halves), and word `2g + 1` holds those same four entries' `ksigns` BYTES,
// position `j` at bit `8j` of each. 64 bytes, sixteen words: not `8 * BITS` at
// the width the tile is labelled with, which is why `QuantSpec.tile_bytes`
// exists.
//
// WHAT THE LANE MAP IS. Both kernels put lane `t` on columns `t >> 2` and
// `(t >> 2) + 8` over k rows `{2a, 2a+1, 2a+8, 2a+9}`, `a = t & 3`
// (`kmajor_layout.tensor_core_perm`; the skinny GEMM restates it as `ag_lane_rows`).
// So lane `(g, a)` wants positions `2a, 2a+1` of each of its four 8-vectors —
// one byte of each entry's rank word, and two bits of each entry's sign byte.
//
// WHY THE RECORD IS THE SHAPE IT IS. Every address the gather computes is
// QUAD-UNIFORM: the four lanes of a quad decode the same four entries and
// differ only in which two positions of each they take. So one aligned `uint2`
// per lane per tile is the whole tile read, the eight quads land on eight
// distinct bank pairs when the tile is staged in shared memory, and a global
// read broadcasts 64 contiguous bytes across the warp. The 60-byte spelling
// that preceded it stored the sign plane as a 7-bit run and made a lane pay
// two `LDS.U16`, two `LDS.32`, a 64-bit funnel shift, four 7-bit extractions
// and four `popc` before it could gather; four bytes of tile buy those back
// (`docs/receipts/gguf-grid-gather-issue-bound-2026-09-23.md`).
//
// WHAT COMES OUT is the same eight LUT indices the collapsed nibble tile would
// have stored, in the same nibble order, so both kernels finish through their
// own 16-entry codebook call and nothing else about them changes.
//
// WHY IT SITS IN `int8/csrc` RATHER THAN BESIDE THE FORMAT IT DECODES. It is
// the arbi int8 GEMM's, which serves every format that lowers to int8, so it
// lives with that kernel. The one-row skinny GEMM reaches it by relative path, as it
// already reaches the generated rank table; the source digest follows a quoted
// include anywhere inside the package (`_prebake_loader._include_closure`,
// `tests/test_prebake_digest_include_closure.py`).
//
// THE SIGN BYTE IS STORED WHOLE, PARITY INCLUDED. `ksigns_iq2xs[i]` is
// `i | (popc(i) & 1) << 7` for every i (`gguf/ggml_ksigns.py`), so the eighth
// bit is derivable and the 60-byte tile derived it. It is stored here because
// deriving it is four `popc` and four 7-bit extractions in a decode whose
// bottleneck is integer-ALU issue.

#pragma once
#include <stdint.h>

//: Lane `a`'s eight sign bits, out of a quad record's SIGN WORD, at bit 2 of
//: eight nibbles -- nibble `2j + i` taking bit `8j + 2a + i` of `sw`.
//
// BIT 2, NOT BIT 3, and that is the whole of what the index means. A sixteen-
// entry GGUF LUT keeps the sign at bit 3 because its negatives are entries
// 8..15. IQ2's sixteen entries are SIX -- three magnitudes in `L0` and their
// negatives in `L2`, with `L1` and `L3` unused -- and a `prmt` selector reaches
// exactly the eight bytes of a register PAIR, so `{L0, L2}` IS that value set
// and the index is three bits: rank at 0..1, sign at 2. Both callers finish in
// one `prmt` per four weights, and neither spends the masking, bit-3 spread,
// byte-mask build and blend a general sixteen-entry call needs
// (`docs/receipts/gguf-grid-gather-alu-reduction-2026-09-23.md`).
//
// NO COMPACTION. The lane's two bits of entry `j` already sit at bits `8j` and
// `8j + 1` of `sw >> 2a`, so the mask `0x03030303` IS the eight bits, and their
// nibble slots are two shifts away -- bit `8j` to `8j + 2`, bit `8j + 1` to
// `8j + 6`. One multiply by `0x24` is both shifts at once, and cannot carry:
// `x << 2` and `x << 5` occupy disjoint bits of every byte. Packing the eight
// bits into a byte first and spreading that byte back out is the same map spelled
// as fourteen dependent instructions rather than four, and it sits on the path
// from the record load to the `prmt` that decodes.
__device__ __forceinline__ uint32_t gguf_grid_sign_nib2(uint32_t sw, int a)
{
    const uint32_t x = (sw >> (2 * a)) & 0x03030303u;
    return (x * 0x24u) & 0x44444444u;
}

//: four 3-bit indices -- rank at bits 0..1, sign at bit 2 -- to four packed
//: int8, for a codebook whose live entries are `l0`'s magnitudes and `l2`'s
//: negatives. RAW `prmt`: `__byte_perm` masks the selector with 0x7777 to
//: promise it never reaches sign-replicate mode, a promise this index keeps by
//: construction since no nibble's bit 3 can be set.
__device__ __forceinline__ uint32_t gguf_grid_lut8s_four(uint32_t sel4, uint32_t l0,
                                                         uint32_t l2)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(l0), "r"(l2), "r"(sel4));
    return d;
}

// ── The 16-entry LUT, in registers, for both kernels ────────────────────
//
// The general call every GGUF LUT arm finishes through.
//
// `prmt` picks four bytes out of the EIGHT held in two registers, so sixteen
// entries take two `prmt`s and a select. The selector's nibbles must be 0..7,
// so bit 3 of each index is masked off for the lookup and then used as the
// blend: entries 0-7 come from {L0,L1} and 8-15 from {L2,L3}.
//
// EVERY OPERAND IS A REGISTER OR AN IMMEDIATE. That is the property the decode
// slot is built on, and `tools/int8_gemm/ptxas_regs.py` plus the `LDS` count in
// `cubin_census.py` are what hold it: a LUT that reached memory would show up
// as an extra load per four weights and would pollute the slot for every
// codebook that shares it.
//: four 4-bit indices, in nibbles 0..3 of `sel4`, to four packed int8.
__device__ __forceinline__ uint32_t gguf_lut16_four(uint32_t sel4, uint32_t L0,
                                                    uint32_t L1, uint32_t L2, uint32_t L3)
{
    const uint32_t s = sel4 & 0x7777u;
    const uint32_t a = __byte_perm(L0, L1, s);  // entries 0..7
    const uint32_t b = __byte_perm(L2, L3, s);  // entries 8..15
    // Bit 3 of each nibble, as a byte mask, in ONE `prmt`: its SIGN-REPLICATE
    // mode (selector nibble `8|k`) smears the MSB of pool byte `k` across an
    // output byte, and the index's four bit-3s are exactly four such MSBs.
    // Index `2i` has its bit 3 at the MSB of byte `i` of `sel4 << 4` (pool
    // bytes 0..3), and index `2i+1` at the MSB of byte `i` of `sel4` (pool
    // bytes 4..7), so selectors 8, C, 9, D are indices 0, 1, 2, 3. Only the low
    // sixteen bits of `sel4` reach the mask, as they did the lookup. The same
    // mask spelled as spreads and a multiply was nine dependent instructions.
    uint32_t mb;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mb) : "r"(sel4 << 4), "r"(sel4), "n"(0xD9C8u));
    return (a & ~mb) | (b & mb);
}


// ── IQ3_S's decode: eight magnitudes, and the sign never joins the index ──
//
// THE ONE-`prmt` TRICK DOES NOT TRANSFER, AND A DIFFERENT ONE DOES. IQ2_XXS
// decodes in a single `prmt` because its live entries are three magnitudes and
// their negatives -- eight bytes, exactly what one `prmt` selector pair reaches
// (`gguf_grid_lut8s_four`). IQ3_S has EIGHT magnitudes and their negatives, so
// its sixteen values fill all four LUT registers and no selector reaches them.
// The general sixteen-entry call (`gguf_lut16_four`) is the fallback, and it
// spends about twenty ALU ops per four weights, most of them splitting the sign
// back out of bit 3 of each nibble and rebuilding it as a byte mask.
//
// THAT SPLIT IS WORK THIS TILING NEVER HAS TO UNDO. The collapse merges rank
// and sign into one nibble because a nibble tile is all it has; the grid tile
// stores ggml's own sign plane BESIDE the index, so the gather hands the decode
// a rank and a sign that were never merged. What the general call spends to
// separate them is simply not owed here.
//
// SO THE VALUE SET IS ARITHMETIC RATHER THAN A TABLE. With the sign as a byte
// mask `m` the weight is `(mag ^ m) + (m & 1)` -- two's complement negation,
// per byte. THE CONDITION IS THAT NO MAGNITUDE IS ZERO, not that they are odd
// or evenly spaced: `~mag + 1` carries out of its byte only for `mag == 0`, and
// neither IQ3_S's odd integers 1..15 nor IQ3_XXS's `{4,12,20,28,36,44,52,62}`
// contains one. That is why both types share this decode and differ only in
// which table the gather reads.
// `prmt`'s SIGN-REPLICATE mode builds `m` from four bits in one instruction,
// which is the trick that replaces IQ2_XXS's: not one instruction for the whole
// decode, but eight where the general call needs twenty.
//
// AN ODD MAGNITUDE NEEDS NO ADD AT ALL, and that is a second condition, not a
// restatement of the first. For odd `mag`, `-mag == ~(mag - 1)` and `+mag ==
// (mag - 1) ^ 1`, so over the table of `mag - 1` the weight is `(mag-1) ^ (m |
// 1)` per byte: one `lop3` for four weights where the general form is three.
// IQ3_S's magnitudes are odd and take it; IQ3_XXS's are even and CANNOT, so
// `ODD` is a template flag the caller derives from the table's own bytes
// (`gguf_grid_mags_odd`), never from which type it is.
//
// `EXL3_I8_GRID_LUT16_CONTROL` compiles the general call instead, on the same
// tile and the same gather, so the two decodes can be priced against each other
// on a card rather than by counting instructions here. They are required to
// produce BIT-IDENTICAL weights.

//: four sign bits -> four byte MASKS, `0xFF` where the bit is set. `s4` MUST
//: be four bits -- bits 4..31 clear -- which `gguf_grid_iq3s_four` guarantees.
//
// The multiply is a SPREAD, not arithmetic: bit `j` lands at bit `7 + 7j` and
// the four landing groups `{7..10}, {14..17}, {21..24}, {28..31}` are disjoint,
// so no carry crosses them and bits 7, 15, 23, 31 are exactly the four signs.
// NO MASK FOLLOWS, because `prmt` in sign-replicate mode (selector nibble
// `8|k`) reads ONLY the msb of byte `k`; the rest of each byte is never looked
// at. A wider `s4` would break the disjointness, which is why it is refused.
__device__ __forceinline__ uint32_t gguf_grid_signmask4(uint32_t s4)
{
    const uint32_t m = s4 * 0x10204080u;
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(m), "r"(m), "n"(0xBA98u));
    return d;
}

//: true when every magnitude byte of `l0` and `l1` is ODD -- the condition
//: `gguf_grid_iq3s_four<.., true>` needs. A compile-time question of the
//: table's own bytes, so a caller cannot claim oddness for a table without it.
__device__ __host__ __forceinline__ constexpr bool gguf_grid_mags_odd(uint32_t l0, uint32_t l1)
{
    return (l0 & 0x01010101u) == 0x01010101u && (l1 & 0x01010101u) == 0x01010101u;
}

//: four rank nibbles (`0..7`) and four sign bits to four packed int8, for a
//: codebook whose magnitudes are `l0`'s and `l1`'s eight ascending bytes.
//: `sbyte` is the lane's whole sign byte from `gguf_grid_sel_iq3`; `HALF` picks
//: its low four bits or its high four, so the narrowing `gguf_grid_signmask4`
//: needs is one instruction and a wide input cannot be passed.
//
// RAW `prmt` for the magnitude: every rank is `0..7` by construction -- the
// table holds ranks into an eight-magnitude set -- so no nibble's bit 3 is set
// and the sign-replicate mode is unreachable. `gguf_grid_sel_iq3` is what
// makes that true, and `dq8_i8`'s `static_assert` on the LUT shape is what
// holds it.
//
// `ODD` selects the one-`lop3` finish over the table of `mag - 1`. The int8
// GEMM passes constant words and `l & 0xFE..` folds; the skinny GEMM passes
// loop-invariant ones and it hoists. `ODD` on an even table is not refused
// here, because the words may be runtime values -- `dq8_i8` derives it with
// `gguf_grid_mags_odd` and `ag_skinny_gemm_gguf_iq3s` checks the words it binds.
template <int HALF, bool ODD>
__device__ __forceinline__ uint32_t gguf_grid_iq3s_four(uint32_t sel4, uint32_t sbyte,
                                                        uint32_t l0, uint32_t l1)
{
    static_assert(HALF == 0 || HALF == 1, "a lane's eight signs are two halves");
    const uint32_t mb = gguf_grid_signmask4(HALF ? (sbyte >> 4) : (sbyte & 0xFu));
    uint32_t mag;
    if constexpr (ODD)
    {
        asm("prmt.b32 %0, %1, %2, %3;"
            : "=r"(mag)
            : "r"(l0 & 0xFEFEFEFEu), "r"(l1 & 0xFEFEFEFEu), "r"(sel4));
        return mag ^ (mb | 0x01010101u);
    }
    else
    {
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(l0), "r"(l1), "r"(sel4));
        //: `mb & 0x01010101` without a shift: `mb >> 7` would carry the
        //: replicated bits down, so the `+1` term is the mask's own low bit.
        return (mag ^ mb) + (mb & 0x01010101u);
    }
}

//: eight sign bits -> bit 3 of eight nibbles, for the general LUT control.
__device__ __forceinline__ uint32_t gguf_grid_spread8_to_nib3(uint32_t x)
{
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    x = (x | (x << 3)) & 0x11111111u;
    return x << 3;
}

//: `lo` with bits `[s, s + W)` of the high byte `hb` placed at bits
//: `[8, 8 + W)` -- a grid index's overflow bits joined to its record byte.
//
// ONE SHIFT, NOT TWO. `((hb >> s) & m) << 8` is what the index means, and nvcc
// spells that as a right shift, a left shift and a `LOP3`: two DEPENDENT shifts
// between the high byte's `LDS.U8` and the table gather, at every gather site,
// which is fixed-latency dependency the gather cannot hide. The same bits land
// with ONE left shift by `8 - s` -- bit `s + k` of `hb` goes to `8 + k`, and the
// mask drops every bit the right shift would have dropped -- and the mask and
// the OR fold into the one `LOP3` that was already there. `s + W <= 8` because a
// byte holds the fields it is read for, so the shift count stays positive; it is
// the lane's alone, so a tile loop hoists it.
template <int W>
__device__ __forceinline__ uint32_t gguf_grid_or_hi8(uint32_t lo, uint32_t hb, int s)
{
    static_assert(W == 1 || W == 2, "a high plane carries one or two bits per entry");
    constexpr uint32_t M = ((1u << W) - 1u) << 8;
    return lo | ((hb << (8 - s)) & M);
}

//: Lane `lane`'s eight LUT indices out of one 64-byte IQ2_XXS grid tile,
//: nibble `e` holding element `e` — rank at bits 0..1 and SIGN AT BIT 2, which
//: is the index `gguf_grid_lut8s_four` above takes.
//
// `grid` is the rank table: each grid entry's eight magnitude ranks in the
// LUT's order, a nibble per position, so byte `a` carries positions `2a` and
// `2a + 1`. It is generated by `tools/int8_gemm/gguf_grid_tables.py` into
// `arbi_i8_grid_tables.cuh` and held to the grid modules by
// `tests/test_gguf_grid_tables.py`. Either kernel may hand over a shared-memory
// copy or the generated global; this reads it as a plain pointer so the choice
// stays the caller's.
//
// `tile` must be `uint2`-aligned, which the 64-byte record tile makes true of
// every tile in a plane at once: the stride is eight words and the plane's base
// is a tensor's.
//
// ONE BODY FOR ALL THREE IQ2 GRIDS. IQ2_XXS's index is the record's byte;
// IQ2_XS's is nine bits and IQ2_S's ten, and the overflow rides a high-bit plane
// of one byte per lane quad after the eight records (`HI_BITS` of 1 or 2, entry
// `j`'s bits at `HI_BITS * j`). That plane's read and its `gguf_grid_or_hi8` are
// the whole difference between the three, so they are the one thing
// `if constexpr` guards: a second copy of the transpose and the sign path is
// what an edit to one gather would silently miss in the other.
template <int HI_BITS>
__device__ __forceinline__ uint32_t gguf_grid_sel_iq2(const uint32_t* __restrict__ tile, int lane,
                                                      const uint32_t* __restrict__ grid)
{
    static_assert(HI_BITS >= 0 && HI_BITS <= 2,
                  "the high plane is a byte per quad over four entries, so an entry "
                  "spends none (IQ2_XXS), one bit (IQ2_XS) or two (IQ2_S)");
    const int g = lane >> 2, a = lane & 3;
    const uint2 q = *((const uint2*) (tile + 2 * g));
    // ONE GATHER PER LANE, AND A QUAD TRANSPOSE. Positions 2a, 2a+1 of an
    // entry's rank word are its byte `a`, so what the quad wants out of its
    // four entry words is the 4x4 BYTE TRANSPOSE "lane a holds entry a whole"
    // -> "lane a holds byte a of every entry". Two `shfl_xor` rounds and two
    // `prmt` do that, which is why lane `a` gathers entry `a` alone: the quad
    // issues one table read where it issued four. The shuffle needs the warp
    // converged, which both callers give it -- every branch above this one is
    // warp-uniform in both kernels.
    //: entry `a`'s index is byte `a` of the record, zero-extended: one `prmt`
    //: whose selector is the lane's, not a shift and a mask.
    uint32_t idx = __byte_perm(q.x, 0u, (uint32_t) a + 0x4440u);
    if constexpr (HI_BITS > 0)
    {
        //: the quad's high byte, at byte `g` of the plane that follows the eight
        //: records. Quad-uniform like every other address the gather computes.
        const uint32_t hb = ((const uint8_t*) (tile + 16))[g];
        idx = gguf_grid_or_hi8<HI_BITS>(idx, hb, HI_BITS * a);
    }
    const uint32_t my = grid[idx];
    //: each round exchanges across one bit of the lane and keeps the positions
    //: whose matching bit agrees; both selectors are the lane's alone, so a
    //: tile loop hoists them.
    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, my, 1);
    const uint32_t r0 = __byte_perm(my, y0, (a & 1) ? 0x3715u : 0x6240u);
    const uint32_t y1 = __shfl_xor_sync(0xffffffffu, r0, 2);
    const uint32_t sel = __byte_perm(r0, y1, (a & 2) ? 0x3276u : 0x5410u);
    //: the same two positions of each entry's sign byte, in element order.
    return sel | gguf_grid_sign_nib2(q.y, a);
}

//: The 64-byte IQ2_XXS tile: the eight quad records and nothing else.
__device__ __forceinline__ uint32_t gguf_grid_sel_iq2xxs(const uint32_t* __restrict__ tile,
                                                         int lane,
                                                         const uint32_t* __restrict__ grid)
{
    return gguf_grid_sel_iq2<0>(tile, lane, grid);
}

// ── IQ3_S ────────────────────────────────────────────────────────────────
//
// THE SAME CLASS, A DIFFERENT TILE, AND A DIFFERENT DECODE. ggml's IQ3_S
// codebook is 512 entries of FOUR int8s where IQ2_XXS's is 256 of eight, and
// that one fact moves everything: a 16x16 tile holds sixty-four entries rather
// than thirty-two, the index is NINE bits rather than eight, and the sign plane
// is RAW BITS rather than a 7-bit `ksigns` code.
//
// THE QUAD SPANS EIGHT ENTRIES, NOT FOUR. Lane `(g, a)` wants k rows `2a, 2a+1`
// and `2a+8, 2a+9`, which sit in quarters `a>>1` and `(a>>1)+2` -- so lanes
// `a=0,1` read quarters `{0,2}` and lanes `a=2,3` read `{1,3}`. The four lanes
// of a quad no longer decode the same four entries. The record is the eight
// they span between them (columns `g` and `g+8`, all four quarters, entry
// `j = 4*cs + q`), which keeps every address quad-uniform at a wider record.
//
// THREE PLANES, BECAUSE THIRTEEN BYTES IS NOT A LOAD WIDTH. Eight 9-bit indices
// and eight 4-bit sign runs is 104 bits per quad; padding the record to sixteen
// bytes would cost 4.0 bits per weight and the whole point of the tiling. So
// the planes are split and each is read with ONE aligned quad-uniform access:
//
//     [ 0, 64)  lo    quad `g`'s eight index bytes at `8g`      -- one uint2
//     [64, 72)  hi    quad `g`'s byte at `64+g`, bit `j` the ninth bit
//     [72,104)  sign  quad `g`'s word at `72+4g`, byte `a` LANE `a`'s signs
//
// THREE LOADS IS THE FLOOR, NOT A CHOICE. A quad's share is thirteen bytes, so
// any record a quad reads in one aligned access is sixteen, and sixteen bytes a
// quad is 128 a tile -- 4.0 bits per weight, the collapse's own density. Two
// loads would cost exactly the bytes the tiling exists to save.
//
// THE SIGN PLANE IS LANE-MAJOR. Each lane needs two bits out of each of four
// runs, so a run-major word costs a lane a shift and four masked shifts to
// gather its eight; stored with byte `a` already lane `a`'s eight in element
// order, it is one `prmt`. Same 32 bytes, a different permutation of them
// (`gguf/grid_tile.py::_iq3_sign_plane`), and IQ3_XXS's plane is the same one.
//
// WHY THE LANE'S FOUR ENTRIES ARE THE EVEN OR ODD `j`. Lane `(g,a)` takes
// `w = a>>1`, and its entries are `j = w, w+2, w+4, w+6` -- interleaved, not a
// contiguous half. That is what makes one `prmt` over the record's two words
// produce all four index bytes at once, and it is why the writer orders the
// record column-major in `q` rather than pairing the quarters a lane shares.

// ── IQ3_XXS RIDES THE SAME BODY, WITHOUT THE NINTH-BIT PLANE ─────────────
//
// ggml's `iq3xxs_grid` is 256 entries of four int8s where `iq3s_grid` is 512,
// so IQ3_XXS's index is EIGHT bits and fills the record's byte. Everything the
// gather above computes from the tile -- the quad record, the lane's four
// interleaved entries, the pair exchange, the sign run's shift -- is unchanged;
// the ONE difference is that there is no ninth bit to fetch and therefore no
// plane between the index plane and the sign plane. So the tile is 96 bytes
// rather than 104 and the sign word moves from `18 + g` to `16 + g`.
//
// WRITTEN AS ONE TEMPLATE RATHER THAN TWO FUNCTIONS for the reason at the top
// of this file: two copies of a decode diverge silently, and these two would
// be forty identical lines apart from one `if`. `HAS_HI` is a compile-time
// constant in every instantiation, so IQ3_S's generated code is what it was.
//
// THE SIGN FIELD'S PROVENANCE IS NOT THE KERNEL'S BUSINESS, as with the IQ2
// family. IQ3_S stores one sign bit per weight; IQ3_XXS stores a 7-bit
// `ksigns_iq2xs` index per EIGHT weights, spanning two of its four-weight
// entries. The repack expands and splits it (`gguf/grid_tile.py`, and
// `dequant._iq3_xxs` where the 1:2 span is resolved), so both tiles reach here
// holding a 4-bit run per entry.

//: Lane `lane`'s eight LUT RANKS out of one IQ3-shaped grid tile -- rank
//: `0..7` in nibble `e` for element `e` -- and its eight SIGN BITS in `sgn`,
//: bit `e` for element `e`. Held APART on purpose: see `gguf_grid_iq3s_four`.
//
// `grid` is the rank table -- IQ3_S's 512 entries or IQ3_XXS's 256, four nibble
// ranks each and packed two entries to a word -- generated by
// `tools/int8_gemm/gguf_grid_tables.py` and held to the grid module by
// `tests/test_gguf_grid_tables.py`. Read as `uint16` because one entry IS a
// halfword; either kernel may pass shared or global.
template <bool HAS_HI>
__device__ __forceinline__ uint32_t gguf_grid_sel_iq3(const uint32_t* __restrict__ tile,
                                                      int lane,
                                                      const uint32_t* __restrict__ grid,
                                                      uint32_t& sgn)
{
    const int g = lane >> 2, a = lane & 3;
    const int w = a >> 1, b = a & 1;
    //: the quad's eight index bytes; entry `j` at byte `j`.
    const uint2 q = *((const uint2*) (tile + 2 * g));
    //: the lane's four entries are `j = w + 2i`, so ONE `prmt` over the pair
    //: lifts all four low bytes out in element order. Selector is the lane's.
    const uint32_t lo4 = __byte_perm(q.x, q.y, w ? 0x7531u : 0x6420u);

    // ONE TABLE READ PER TWO ENTRIES, AND A PAIR EXCHANGE. Lanes `b=0` and
    // `b=1` of a quad-half want the SAME four entries and differ only in which
    // two of each entry's four positions they take, so each reads two and one
    // `shfl_xor` gives both all four. That halves the table traffic the quad
    // issues, as IQ2_XXS's 4x4 byte transpose does for its own shape.
    const uint16_t* __restrict__ t16 = (const uint16_t*) grid;
    const int i0 = 2 * b;
    uint32_t x0 = __byte_perm(lo4, 0u, (uint32_t) i0 + 0x4440u);
    uint32_t x1 = __byte_perm(lo4, 0u, (uint32_t) (i0 + 1) + 0x4440u);
    if constexpr (HAS_HI)
    {
        //: the ninth bits, one byte for the whole quad; entry position `i`'s is
        //: bit `w + 2i`, and `w + 2 * i0 + 2` is at most 7.
        const uint32_t hb = ((const uint8_t*) tile)[64 + g];
        x0 = gguf_grid_or_hi8<1>(x0, hb, w + 2 * i0);
        x1 = gguf_grid_or_hi8<1>(x1, hb, w + 2 * i0 + 2);
    }
    //: entry `i0` low, `i0 + 1` high: a `prmt` over the two zero-extended
    //: halfword loads.
    const uint32_t mine = __byte_perm((uint32_t) t16[x0], (uint32_t) t16[x1], 0x5410u);
    const uint32_t oth = __shfl_xor_sync(0xffffffffu, mine, 1);
    //: byte `b` of an entry's rank halfword is its positions `2b, 2b+1`, so the
    //: lane's eight ranks are one `prmt` over `{mine, oth}`. Positions 0..1 are
    //: `mine`'s at `b=0` and `oth`'s at `b=1`, and the SELECTOR carries that --
    //: `0x3175` is `0x7531` over the pair swapped -- so no select is owed.
    const uint32_t sel = __byte_perm(mine, oth, b ? 0x3175u : 0x6420u);

    //: the lane's eight signs, element order, ZERO-EXTENDED: byte `a` of the
    //: quad's lane-major sign word, which starts after the sixteen record words
    //: plus the two the ninth-bit plane takes when there is one.
    //: `gguf_grid_iq3s_four<1, ..>` relies on bits 8..31 being clear, and a
    //: `prmt` from a zero word is what makes them so.
    sgn = __byte_perm(tile[(HAS_HI ? 18 : 16) + g], 0u, (uint32_t) a + 0x4440u);
    return sel;
}

//: EXACTLY the words the gather above loads, XORed and decoded no further --
//: the skinny GEMM's control arm for an IQ3-shaped tile, every plane it has.
template <bool HAS_HI>
__device__ __forceinline__ uint32_t gguf_grid_touch_iq3(const uint32_t* __restrict__ tile,
                                                        int lane)
{
    const int g = lane >> 2;
    const uint2 q = *((const uint2*) (tile + 2 * g));
    uint32_t acc = q.x ^ q.y ^ tile[(HAS_HI ? 18 : 16) + g];
    if constexpr (HAS_HI) acc ^= ((const uint8_t*) tile)[64 + g];
    return acc;
}

//: The 104-byte IQ3_S tile: three planes, the middle one the ninth bits.
__device__ __forceinline__ uint32_t gguf_grid_sel_iq3s(const uint32_t* __restrict__ tile,
                                                       int lane,
                                                       const uint32_t* __restrict__ grid,
                                                       uint32_t& sgn)
{
    return gguf_grid_sel_iq3<true>(tile, lane, grid, sgn);
}

__device__ __forceinline__ uint32_t gguf_grid_touch_iq3s(const uint32_t* __restrict__ tile,
                                                         int lane)
{
    return gguf_grid_touch_iq3<true>(tile, lane);
}

//: The 96-byte IQ3_XXS tile: the index plane and the sign plane, nothing else.
__device__ __forceinline__ uint32_t gguf_grid_sel_iq3xxs(const uint32_t* __restrict__ tile,
                                                         int lane,
                                                         const uint32_t* __restrict__ grid,
                                                         uint32_t& sgn)
{
    return gguf_grid_sel_iq3<false>(tile, lane, grid, sgn);
}

__device__ __forceinline__ uint32_t gguf_grid_touch_iq3xxs(const uint32_t* __restrict__ tile,
                                                           int lane)
{
    return gguf_grid_touch_iq3<false>(tile, lane);
}

//: Lane `lane`'s eight LUT indices out of one 72-byte IQ2_XS / IQ2_S grid tile,
//: in the same three-bit form `gguf_grid_sel_iq2xxs` returns: rank at bits 0..1
//: and sign at bit 2.
//
// ONE BODY FOR BOTH, AND FOR IQ2_XXS BESIDE THEM. All three types decode eight
// weights per entry through the same three magnitudes, so the record is the
// same eight quad records of an entry-byte word and a SIGN-BYTE word, the
// transpose is the same, and the `prmt` is the same. What differs is the INDEX
// WIDTH: IQ2_XXS's is eight bits and fills the record's byte, IQ2_XS's is nine
// and IQ2_S's ten. The overflow rides a high-bit plane at byte 64, one byte per
// lane quad, entry `j`'s `HI_BITS` at bit `HI_BITS * j` -- so this differs from
// the IQ2_XXS gather by one `LDS.U8` and the extract below, and by nothing else.
//
// THE SIGN BYTE IS A BYTE IN ALL THREE TILES and its PROVENANCE is not the
// kernel's business: IQ2_XXS and IQ2_XS store ggml's 7-bit `ksigns` index and
// IQ2_S stores the sign byte directly, and the repack resolves that before a
// tile is written (`gguf/grid_tile.py::iq2_grid_sign_bytes`). Reading one as
// the other is in range and silently wrong, which is why the law is declared
// per grid there rather than inferred from the bytes here.
template <int HI_BITS>
__device__ __forceinline__ uint32_t gguf_grid_sel_iq2hi(const uint32_t* __restrict__ tile,
                                                        int lane,
                                                        const uint32_t* __restrict__ grid)
{
    static_assert(HI_BITS == 1 || HI_BITS == 2,
                  "the 72-byte tile carries a high plane; IQ2_XXS's 64-byte tile is "
                  "gguf_grid_sel_iq2xxs");
    return gguf_grid_sel_iq2<HI_BITS>(tile, lane, grid);
}

//: EXACTLY the words the 72-byte gather above loads, XORed and decoded no
//: further -- the skinny GEMM's control arm, including the high plane's byte, because
//: a control that skipped it would price a different access.
__device__ __forceinline__ uint32_t gguf_grid_touch_iq2hi(const uint32_t* __restrict__ tile,
                                                          int lane)
{
    const int g = lane >> 2;
    const uint2 q = *((const uint2*) (tile + 2 * g));
    return q.x ^ q.y ^ ((const uint8_t*) (tile + 16))[g];
}

//: EXACTLY the words the gather above loads, XORed and decoded no further.
//
// The skinny GEMM's control arm, which prices the decode by reading the same bytes and
// dropping the value map. It has to be the same LOADS, not the same byte count:
// a control that read the tile some other way would price its own access
// pattern. Across a warp these cover all 64 bytes — quad `g` takes the record
// at word `2g` for `g` in 0..7.
__device__ __forceinline__ uint32_t gguf_grid_touch_iq2xxs(const uint32_t* __restrict__ tile,
                                                           int lane)
{
    const uint2 q = *((const uint2*) (tile + 2 * (lane >> 2)));
    return q.x ^ q.y;
}

// ── IQ1_M ────────────────────────────────────────────────────────────────
//
// THE SAME CLASS, AND THE ONLY MEMBER WITH NO SIGN PLANE. A lane is an 11-bit
// index into `iq1s_grid` and ONE delta bit -- `value = 8*grid + delta`, `grid`
// in {-1, 0, 1} -- so the tile is 32 lanes of twelve bits and nothing else:
// 48 bytes, where IQ2_XXS spends 64 on an entry plane and a `ksigns` plane.
// There is no `ksigns` byte to read, no parity to carry and no sign to spread.
//
// THE QUAD RECORD IS A BIT RUN, NOT A WORD PAIR. `grid_tile.pack_grid_tile_iq1m`
// writes the lanes in `GRID_SIGN_ORDER` and packs twelve bits each, LSB first,
// so quad `g` -- columns `g` and `g + 8` in both k-halves -- owns the 48 bits at
// `48 * g`, holding entries `(g, h0), (g, h1), (g+8, h0), (g+8, h1)`. `48 * g`
// is a multiple of 16, so a quad's run starts on a halfword boundary and spans
// exactly two words however it falls: one funnel shift and one plain shift
// reach all four fields, and quad 7's run ends on the tile's last word rather
// than past it.
//
// THE DELTA IS THE LOW BIT OF THE LUT INDEX, WHICH IS WHY THE VALUE SET IS
// ORDERED `2*code + delta`. The table holds `grid + 1` at two bits a position,
// so doubling it and OR-ing the lane's delta bit in IS the index
// (`arbi_i8_iq1m_grid_lut`). Every other GGUF LUT is ordered by magnitude and
// sign; this one cannot be, because the delta is not a sign.
//
// AND THE INDEX IS THREE BITS, SO THE DECODE IS ONE `prmt`. `2*code + delta`
// spans 0..5 over `code` in {0,1,2}, and six values are bytes 0..5 of the
// register PAIR `{L0, L1}` -- exactly the eight bytes one `prmt` selector
// reaches. So this codebook finishes through `gguf_lut8_four` and spends none
// of the masking, bit-3 spread, byte-mask build and blend a general
// sixteen-entry call owes (`docs/receipts/gguf-grid-gather-alu-reduction-2026-09-23.md`
// makes the same cut on IQ2_XXS, for the same reason and at a different index).

//: the low 32 bits of `((hi << 32) | lo) >> shift`.
//
// The shared body's own, because it may include nothing but `stdint.h`: the
// int8 GEMM's `fshift64` is declared after this header is included, and the
// Skinny GEMM never compiles that file at all.
__device__ __forceinline__ uint32_t gguf_grid_fshift64(uint32_t lo, uint32_t hi, int shift)
{
    return (uint32_t) (((((uint64_t) hi) << 32) | (uint64_t) lo) >> shift);
}

//: Lane `lane`'s eight LUT indices out of one 48-byte IQ1_M grid tile, nibble
//: `e` holding element `e` as `2*code + delta` -- the index `gguf_lut8_four`
//: takes against `arbi_i8_iq1m_grid_lut`.
//
// `grid` is the code table: `iq1s_grid`'s 2048 entries as `grid + 1` at two
// bits a position, eight positions and TWO ENTRIES to a word, so entry `e` is
// half `e & 1` of word `e >> 1`. It is generated by
// `tools/int8_gemm/gguf_grid_tables.py` into `arbi_i8_grid_tables.cuh` and held
// to the grid module by `tests/test_gguf_grid_tables.py`. Either kernel may
// hand over a shared-memory copy or the generated global.
//
// FOUR GATHERS A LANE, WHERE IQ2_XXS TAKES ONE. IQ2_XXS transposes a quad's
// four entries across the four lanes because positions `2a, 2a+1` of its rank
// word are a BYTE, which `prmt` moves. Here they are a NIBBLE of a halfword --
// two bits a position, not four -- and no byte permute reaches a nibble, so the
// transpose would cost the spread it saves. The lane reads its own four entries
// instead, and the addresses stay quad-uniform in the TILE even though the
// table reads are not.
__device__ __forceinline__ uint32_t gguf_grid_sel_iq1m(const uint32_t* __restrict__ tile,
                                                       int lane,
                                                       const uint32_t* __restrict__ grid)
{
    const int g = lane >> 2, a = lane & 3;
    const int sb = 48 * g;
    const int si = sb >> 5, off = sb & 31;
    //: the quad's 48 bits as {low 32, next 16}.
    const uint32_t w_lo = gguf_grid_fshift64(tile[si], tile[si + 1], off);
    const uint32_t w_hi = tile[si + 1] >> off;
    const uint32_t f0 = w_lo & 0xfffu;
    const uint32_t f1 = (w_lo >> 12) & 0xfffu;
    const uint32_t f2 = ((w_lo >> 24) | (w_hi << 8)) & 0xfffu;
    const uint32_t f3 = (w_hi >> 4) & 0xfffu;
    //: positions 2a, 2a+1 of one entry: the 4-bit slice at bit 4a of its
    //: half-word, doubled into two nibbles, with the delta bit in both.
    const int sh = 4 * a;
    auto pair = [&](uint32_t f) -> uint32_t {
        const uint32_t e = f & 0x7ffu;
        const uint32_t codes = (grid[e >> 1] >> (16u * (e & 1u))) >> sh;
        return ((codes & 3u) << 1) | ((codes & 0xcu) << 3) | (((f >> 11) & 1u) * 0x11u);
    };
    return pair(f0) | (pair(f1) << 8) | (pair(f2) << 16) | (pair(f3) << 24);
}

//: EXACTLY the words the gather above loads, XORed and decoded no further --
//: the skinny GEMM's control arm. Both words, because a quad's run spans two however
//: it falls, and reading one would price a different access.
__device__ __forceinline__ uint32_t gguf_grid_touch_iq1m(const uint32_t* __restrict__ tile,
                                                         int lane)
{
    const int si = (48 * (lane >> 2)) >> 5;
    return tile[si] ^ tile[si + 1];
}
