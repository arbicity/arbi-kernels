// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE NUMBERS AND THE NAMES THE DECODE IS DEFINED AGAINST: the grid constants
// `ext.py` supplies from the python that owns them (held equal to the codec
// core's at compile time), and the codebook ids --
// exl3's own three, the mcg integer-form control, and the GGUF family that
// shares the same axis.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "arbi_i8_tu.cuh"

#include "exl3_codebook.cuh"

// (bytesum - 510) * K_INV is the fp16 mul1 value; the int8 grid steps every
// 4 codebook levels, so a decoded int8 q stands for q * W_SCALE.
#define EXL3_MUL1_KINV 0.0067672729492187500f
#define EXL3_MUL1_WSCALE (4.0f * EXL3_MUL1_KINV)

// Supplied by ext.py from mul1_grid.DP4A_ADDEND so the constant has ONE home.
// The fallback keeps a bare nvcc compile of this file honest.
#ifndef EXL3_I8_DP4A_ADDEND
#define EXL3_I8_DP4A_ADDEND 0xFFFFFE03u
#endif

// mcg's grid, supplied by ext.py from `mcg_grid` for the same reason: the
// scale is 1/W_SCALE and the magic is 1024 + BYTE_BIAS, both DERIVED there
// from the codebook's own peak, so a codebook constant that moved would move
// the kernel's quantisation and its dequant scale together instead of leaving
// one naming a grid the other does not use.  The fallbacks keep a bare nvcc
// compile of this file honest.
#ifndef EXL3_I8_MCG_FMA_SCALE
#define EXL3_I8_MCG_FMA_SCALE 0x5000u
#endif
#ifndef EXL3_I8_MCG_FMA_MAGIC
#define EXL3_I8_MCG_FMA_MAGIC 0x6480u
#endif
#ifndef EXL3_I8_MCG_BYTE_BIAS
#define EXL3_I8_MCG_BYTE_BIAS 0x80u
#endif
#ifndef EXL3_I8_MCG_WSCALE
#define EXL3_I8_MCG_WSCALE (0.03125f)
#endif

// THE CODEC CORE HOLDS THESE (`codec/codebook.cuh`, the one home of every
// codebook constant). Python still supplies them as -D, and the two must be the
// same numbers: a mismatch is a build failure, never a silent second grid.
static_assert(EXL3_I8_DP4A_ADDEND == exl3_codec::CB_MUL1_I8_DP4A_ADDEND,
              "mul1_grid.DP4A_ADDEND and the codec core disagree");
static_assert(EXL3_I8_MCG_FMA_SCALE == exl3_codec::CB_MCG_I8_FMA_SCALE,
              "mcg_grid.FMA_SCALE_BITS and the codec core disagree");
static_assert(EXL3_I8_MCG_FMA_MAGIC == exl3_codec::CB_MCG_I8_FMA_MAGIC,
              "mcg_grid.FMA_MAGIC_BITS and the codec core disagree");
static_assert(EXL3_I8_MCG_BYTE_BIAS == exl3_codec::CB_MCG_I8_BYTE_BIAS,
              "mcg_grid.BYTE_BIAS and the codec core disagree");

// exl3's OWN codebook numbering (exllamav3 quant/codebook.cuh `decode_3inst<cb>`):
// 0 = default, 1 = mcg, 2 = mul1.  Reused rather than re-invented so the value a
// caller passes is the value exl3 already labels its trellis with.
#define EXL3_I8_CB_DEFAULT 0
#define EXL3_I8_CB_MCG     1
#define EXL3_I8_CB_MUL1    2
static_assert(EXL3_I8_CB_DEFAULT == exl3_codec::CB_3INST && EXL3_I8_CB_MCG == exl3_codec::CB_MCG &&
                  EXL3_I8_CB_MUL1 == exl3_codec::CB_MUL1,
              "the int8 family numbers the trellis codebooks as the codec core does");
// The binding's default, and it REFUSES.  Every trailing parameter of `gemm`
// must carry a default (see the note on the PYBIND11_MODULE block: a required
// 12th argument once broke five harnesses with an arity TypeError raised inside
// an engine step).  But a default of MUL1 -- or of MCG -- would be a check that
// cannot fail: it would pass for every caller that never thought about the
// codebook, which is exactly the population the check exists to catch.  So the
// default is a value that is not a codebook, and an undeclared caller is
// refused BY NAME.
//
// cb 0/1/2 are three DIFFERENT formulas -- different multiplier, different
// addend -- so a checkpoint decoded under the wrong one returns plausible wrong
// numbers rather than an error, and there is no codebook that is safe to
// assume: the shipped checkpoints are split (Qwen3.8-27B-exl3-4.0bpw is mul1,
// its DFlash2 6.0bpw sibling is mcg) and at least one carries no codebook field
// at all, so it reaches whatever this default is.  Refusing is the only answer
// that is right for every checkpoint.
#define EXL3_I8_CB_UNSET   (-1)
// NOT an exl3 codebook.  It is the mcg PURE-INTEGER decode, kept as a named
// control for the form choice: same weights, same grid, same answers on all but
// 1028 half-way indices, a different instruction mix.  exl3 numbers 0..2, so no
// checkpoint can carry this and `int8_codebook_id` cannot produce it -- it is
// reachable only through a build compiled with EXL3_I8_WITH_MCG_INT, which is
// how the shipped instantiation matrix stays (8 widths) x (2 codebooks).
#define EXL3_I8_CB_MCG_INT 3

// ---- GGUF's LUT FAMILY, on the SAME codebook axis -------------------------
//
// A GGUF K-quant is not a trellis: the weight is a small field indexing a fixed
// table, and for the i-quants that table has SIXTEEN entries. Sixteen int8
// values are 16 bytes -- four `uint32` compile-time constants -- so the lookup
// is `prmt` against immediates and needs no memory operand, which is exactly
// what the decode slot requires. A 512-entry grid would not fit, and that is
// why IQ3_S collapsing to sixteen values
// (`tools/int8_gemm/iq3s_collapses_to_lut.py`) is what let it onto this axis
// at all rather than needing a kernel of its own.
//
// These ids sit above the exl3 codebooks so `cb` remains one number end to end;
// `is_gguf_cb` is what switches the UNPACK, because a GGUF tile holds nibbles
// where a trellis tile holds a bitstream.
#define EXL3_I8_CB_GGUF_IQ4 20
#define EXL3_I8_CB_GGUF_IQ3S 21
//: The IQ2 family's shared table -- IQ2_XXS/IQ2_XS/IQ2_S all grid-decode to
//: the same three magnitude bytes (`tools/int8_gemm/
//: iq2_and_iq3xxs_collapse_to_lut.py`), six values with sign, so one table
//: serves all three.
#define EXL3_I8_CB_GGUF_IQ2 26
//: IQ3_XXS's own sixteen values -- a DIFFERENT sixteen from IQ3S's, so it
//: cannot share that table despite the identical shape.
#define EXL3_I8_CB_GGUF_IQ3XXS 27
//: IQ1_M's table, in EIGHTHS. `grid + delta` (`grid` in {-1,0,1}, `delta` in
//: +-1/8) has no integer home in a per-group scale the way IQ3_S's odd-integer
//: sub-scale does, so the repack multiplies the whole reachable set by eight
//: (`{-9,-7,-1,1,7,9}`, exact) and divides the block's own `d` by eight to
//: match (`tools/int8_gemm/iq1m_collapses_to_lut.py`).
#define EXL3_I8_CB_GGUF_IQ1M 28
//: THE GRID CLASS: ggml's OWN grid entry and sign index per eight weights,
//: gathered through a table the CTA holds in shared memory, in place of the
//: nibble the LUT collapse re-spells each weight as. The tile is the
//: codebook's own bytes (`gguf_grid_tile_bytes`) and not `8 * BITS` words at
//: any width, so `BITS` is only the translation unit LABEL the tile is
//: compiled under (`gguf_grid_bits_label`). What the gather decodes to is
//: the same sixteen-entry value set the LUT codebook carries (`gguf_lut<
//: EXL3_I8_CB_GGUF_IQ2>`); what differs is what is resident. The tables are
//: generated from the oracle-checked grid modules (`arbi_i8_grid_tables.cuh`).
#define EXL3_I8_CB_GGUF_IQ2XXS_GRID 29
//: IQ1_M's grid spelling, and the widest byte margin the family has: ggml
//: stores it at 1.75 bits per weight where the nibble collapse serves it at
//: 4.5625. Its lane is an 11-bit index into `iq1s_grid` and ONE delta bit
//: (`value = 8*grid + delta`, `grid` in {-1,0,1}), so twelve bits per eight
//: weights, 48 bytes to the tile, and no `ksigns` plane at all. The table
//: holds `grid + 1` at two bits a position; the kernel doubles it and ORs the
//: delta bit in, which is why this codebook's value set is ordered
//: `2*code + delta` instead of by magnitude and sign.
#define EXL3_I8_CB_GGUF_IQ1M_GRID 30

//: THE RECODE CLASS: the same 16x16 tile geometry as the grid class -- the
//: tile is the codebook's own bytes, compiled under a width LABEL -- but the
//: bytes are a REPACK-TIME re-encoding of the collapsed field rather than
//: ggml's own indices, so there is no gather table and
//: `gguf_grid_table_words` is zero for both.
//:
//: WHAT THEY RE-ENCODE. The IQ2 family's reachable set is six values, which
//: fit the EIGHT bytes one `prmt` selects from -- so a three-bit code
//: `rank | (sign << 2)` decodes in ONE instruction per four weights, against
//: the sixteen-entry table's two `prmt`, a mask and a blend. `IQ2_OCT` is
//: that code on the nibble tile's own geometry (four bits a weight, the
//: shipped density) and exists to separate the decode axis from the byte
//: axis; `IQ2_TRI` spends three bits a weight by splitting the code into a
//: two-bit rank plane and a one-bit sign plane, which the kernel spreads back
//: to nibbles with two power-of-two interleaves.
//:
//: `IQ2_TRI_PRE` is `IQ2_TRI`'s own 96 bytes with the PLANES PRE-PERMUTED:
//: each interleave step is a fixed permutation of bit POSITIONS, so a repack
//: can apply it and the kernel does not have to. Two of the three steps per
//: plane come out of the decode for no bytes at all.
//:
//: Numbered 31-33, after `EXL3_I8_CB_GGUF_IQ1M_GRID`: both this family and the
//: grid class's IQ1_M entry claimed 30 independently on branches with no
//: common ancestor; this is the renumbered side (`codebook_ids.py` mirrors
//: it, and `test_the_python_and_cuda_codebook_numbering_agree` holds them
//: equal).
#define EXL3_I8_CB_GGUF_IQ2_OCT 31
#define EXL3_I8_CB_GGUF_IQ2_TRI 32
#define EXL3_I8_CB_GGUF_IQ2_TRI_PRE 33

//: IQ3_S's grid, the same CLASS and a different TILE. ggml's IQ3_S codebook is
//: 512 entries of FOUR int8s against IQ2_XXS's 256 of eight, so a 16x16 tile
//: holds sixty-four entries rather than thirty-two and each index is NINE bits.
//: 104 bytes in three byte-aligned planes (`gguf/grid_tile.py`), 3.25 bits per
//: weight against the collapse's 4.0. Its value set is
//: `gguf_lut<EXL3_I8_CB_GGUF_IQ3S>`'s, exactly as IQ2_XXS's grid decodes to
//: IQ2's -- what a grid codebook names is the TILING.
//:
//: Numbered 34, after the recode family: this claimed 30 independently too,
//: on a branch with no common ancestor with either of the other two.
#define EXL3_I8_CB_GGUF_IQ3S_GRID 34

//: THE SAME GATHER AT A WIDER INDEX. IQ2_XS and IQ2_S decode eight weights per
//: entry through IQ2_XXS's own three magnitudes, so the value set, the record
//: and the one-`prmt` index are all shared. What is not shared is the TABLE:
//: 512 entries for IQ2_XS and 1024 for IQ2_S against IQ2_XXS's 256, because
//: their grid index is nine and ten bits where IQ2_XXS's is eight. The extra
//: bits ride a high-bit plane after the record, which makes both tiles 72
//: bytes (`gguf/grid_tile.py`).
//:
//: Numbered 35-36, after EXL3_I8_CB_GGUF_IQ3S_GRID: this pair claimed 34
//: independently too, on a branch with no common ancestor with the IQ3_S one
//: that also landed there first.
#define EXL3_I8_CB_GGUF_IQ2XS_GRID 35
#define EXL3_I8_CB_GGUF_IQ2S_GRID 36

//: IQ3_S's TILE WITH THE NINTH-BIT PLANE ABSENT. ggml's `iq3xxs_grid` is 256
//: entries of four int8s against `iq3s_grid`'s 512, so the index is EIGHT bits
//: and fills the record's byte -- two planes instead of three, 96 bytes to the
//: tile (3.0 bits per weight against the collapse's 4.0). The lane map, the
//: quad order and the 4-bit sign run are IQ3_S's, so ONE gather body serves
//: both (`gguf_grid_sel_iq3<HAS_HI>`) and the ninth-bit plane is the only
//: thing the template compiles in or out.
//:
//: The value set is `gguf_lut<EXL3_I8_CB_GGUF_IQ3XXS>`'s and NOT IQ3_S's, so
//: the table is its own; the decode arithmetic IS IQ3_S's, because
//: `gguf_grid_iq3s_four`'s per-byte two's-complement negation is exact for any
//: nonzero magnitude and neither type's grid holds a zero.
//:
//: Numbered 37, the next free id on the branch every grid spelling merges
//: into (`codebook_ids.py` mirrors it, and
//: `test_the_python_and_cuda_codebook_numbering_agree` holds them equal).
#define EXL3_I8_CB_GGUF_IQ3XXS_GRID 37

//: ARBI 2D L=16 trellis (`arbi_weight_format.cuh`), codebook 3 (`w20lloyd-tb`): N-major 16x16 tiles
//: of 4*R words, 20-bit tail-biting window, 256-byte Lloyd LUT staged into `sGrid`.
#define EXL3_I8_CB_ARBI_W20TB 40

__device__ __host__ __forceinline__ constexpr bool is_arbi_trellis_cb(int cb)
{
    return cb == EXL3_I8_CB_ARBI_W20TB;
}

//: THE K-QUANT FAMILY'S VALUE MAPPING, WHICH IS NO TABLE AT ALL.
//:
//: Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, Q4_0 and Q8_0 do not index a codebook: the stored
//: field IS the value, give or take a constant.  Two mappings cover every one
//: of them, and the second is a LAW rather than a list:
//:
//:   RAW  value = field.            The type carries an OFFSET (a `min`), and
//:                                  the offset is what centres the range, so
//:                                  the field itself is what the mma wants.
//:                                  Q2_K, Q4_K, Q5_K.
//:   SYM  value = field - 2^(B-1).  The type carries no offset, so the format
//:                                  centres the field itself -- and its bias is
//:                                  ALWAYS the midpoint of its own width:
//:                                  Q4_0 8, Q3_K 4, Q6_K 32, Q8_0 128, which is
//:                                  1<<3, 1<<2, 1<<5, 1<<7.  So the bias is a
//:                                  function of BITS and needs no axis of its
//:                                  own.  `test_the_gguf_bias_is_always_the
//:                                  _midpoint_of_its_width` holds that law
//:                                  against the format's table, so a future
//:                                  type that broke it would fail rather than
//:                                  be served with someone else's bias.
//:
//: They read the SAME bitstream the trellis path reads -- `pack_fields` writes
//: what `trellis_words` reads, and `windows<BITS>` is that reader -- so a
//: K-quant needs no unpack of its own at any width.
#define EXL3_I8_CB_GGUF_RAW 22
#define EXL3_I8_CB_GGUF_SYM 23
//: The unbiased identity again, but read off the NIBBLE tile the LUT codebooks
//: use -- one word per lane, element e in nibble e -- so the eight fields a lane
//: owns come out of one shared-memory read and two byte spreads instead of the
//: trellis window extractor. Same values as EXL3_I8_CB_GGUF_RAW at BITS == 4,
//: different bytes in the tile: a codebook id is what tells the two apart.
#define EXL3_I8_CB_GGUF_RAW4N 24
//: NOT A VALUE MAPPING AT ALL: an ALREADY-DECODED fragment stream.  The
//: decode-once prototype (`arbi_i8_decode_once_launch.cuh`) runs the served
//: `dq8_i8` once per 16x16 tile over the whole (K, N) extent and stores what
//: it produced -- each lane's `(p_lo, p_hi)` mma operand pair -- as the tile
//: itself, 64 words, which is `tile_words<8>()`.  A mainloop instantiated on
//: this id reads that pair back with one 8-byte shared load and extracts
//: nothing, whatever codebook and width the stream was decoded FROM.  It is
//: BITS == 8 by construction, no checkpoint carries it, the ladder never names
//: it, and `is_gguf_cb` is false for it on purpose: the question that
//: predicate answers (which repack wrote these bytes) has no meaning here.
#define EXL3_I8_CB_DENSE_FRAG 25

//: WHICH CODEBOOKS ARE GGUF'S, AS A PREPROCESSOR PREDICATE.
//:
//: The membership is asked in two places that cannot share a form: the device
//: and host code below ask it of a `cb` value, and the `#if` that decides
//: whether a NARROWED build's codebook already has a `case` in the served GGUF
//: switch asks it of `EXL3_I8_ONLY_CB` before any C++ exists to call. A
//: `constexpr` function is unreachable from `#if`, so the list lives in a macro
//: and the functions wrap it -- one list, two readers. Split into two lists and
//: a narrowed build at a codebook missing from one of them emits a second
//: `case` for a label the switch already carries, which is a duplicate-label
//: failure at every call site of the arm.
#define EXL3_I8_CB_IS_GGUF_LUT(cb)                                                      \
    ((cb) == EXL3_I8_CB_GGUF_IQ4 || (cb) == EXL3_I8_CB_GGUF_IQ3S                        \
     || (cb) == EXL3_I8_CB_GGUF_IQ2 || (cb) == EXL3_I8_CB_GGUF_IQ3XXS                   \
     || (cb) == EXL3_I8_CB_GGUF_IQ1M)
#define EXL3_I8_CB_IS_GGUF_IDENT(cb)                                                    \
    ((cb) == EXL3_I8_CB_GGUF_RAW || (cb) == EXL3_I8_CB_GGUF_SYM)
#define EXL3_I8_CB_IS_GGUF_NIB_IDENT(cb) ((cb) == EXL3_I8_CB_GGUF_RAW4N)
#define EXL3_I8_CB_IS_GGUF_RECODE(cb)                                                   \
    ((cb) == EXL3_I8_CB_GGUF_IQ2_OCT || (cb) == EXL3_I8_CB_GGUF_IQ2_TRI                 \
     || (cb) == EXL3_I8_CB_GGUF_IQ2_TRI_PRE)
//: the tile-is-the-codebook's-own-bytes class: the gather AND the recodes.
#define EXL3_I8_CB_IS_GGUF_GRID(cb)                                                     \
    ((cb) == EXL3_I8_CB_GGUF_IQ2XXS_GRID || (cb) == EXL3_I8_CB_GGUF_IQ1M_GRID           \
     || (cb) == EXL3_I8_CB_GGUF_IQ3S_GRID || (cb) == EXL3_I8_CB_GGUF_IQ2XS_GRID         \
     || (cb) == EXL3_I8_CB_GGUF_IQ2S_GRID || (cb) == EXL3_I8_CB_GGUF_IQ3XXS_GRID        \
     || EXL3_I8_CB_IS_GGUF_RECODE(cb))
//: The grid codebooks whose record is FOUR weights and whose sign plane is a
//: 4-bit run per entry -- IQ3_S and IQ3_XXS. One gather body reads both; the
//: ninth-bit plane is the only thing between them.
#define EXL3_I8_CB_IS_GGUF_GRID_QUAD(cb)                                                \
    ((cb) == EXL3_I8_CB_GGUF_IQ3S_GRID || (cb) == EXL3_I8_CB_GGUF_IQ3XXS_GRID)
//: Compile IQ3_S's grid decode as the GENERAL sixteen-entry call instead of the
//: arithmetic one -- the null control for that reduction, on the same tile and
//: the same gather. Bit-identical by construction and slower by construction;
//: what is open is by how much, which is a question for a card and not for a
//: comment. Off in every shipped build; `I8_GRID_LUT16_CONTROL=1` turns it on.
#ifndef EXL3_I8_GRID_LUT16_CONTROL
#define EXL3_I8_GRID_LUT16_CONTROL 0
#endif
#define EXL3_I8_CB_IS_GGUF(cb)                                                          \
    (EXL3_I8_CB_IS_GGUF_LUT(cb) || EXL3_I8_CB_IS_GGUF_IDENT(cb)                          \
     || EXL3_I8_CB_IS_GGUF_NIB_IDENT(cb) || EXL3_I8_CB_IS_GGUF_GRID(cb))

//: The two whose tile is a NIBBLE tile (one uint32 per lane) rather than the
//: trellis bitstream.  The distinction is the unpack, not the mapping.
__device__ __host__ __forceinline__ constexpr bool is_gguf_lut_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF_LUT(cb);
}

//: The identity mappings, whose tile IS the trellis bitstream.
__device__ __host__ __forceinline__ constexpr bool is_gguf_ident_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF_IDENT(cb);
}

__device__ __host__ __forceinline__ constexpr bool is_gguf_nib_ident_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF_NIB_IDENT(cb);
}

//: The class whose tile is the CODEBOOK'S OWN BYTES rather than `8 * BITS`
//: words: ggml's gather and the repack-time recodes alike.
__device__ __host__ __forceinline__ constexpr bool is_gguf_grid_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF_GRID(cb);
}

//: The recodes, which read no table: `gguf_grid_table_words` is what says so
//: to the mainloop, and this is what says so to a reader.
__device__ __host__ __forceinline__ constexpr bool is_gguf_recode_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF_RECODE(cb);
}

__device__ __host__ __forceinline__ constexpr bool is_gguf_cb(int cb)
{
    return EXL3_I8_CB_IS_GGUF(cb);
}

// ---------------------------------------------------------------------------
// THE GRID CLASS'S TILE GEOMETRY, per codebook. Written as one ternary chain
// per question so `tests/test_gguf_grid_tables.py` can read each answer out
// of the source and hold it to `QuantSpec.tile_bytes` / `.bits`, which is the
// declaration the repack writes the tile from.
//
// `gguf_grid_tile_bytes`: bytes of one 16x16 tile. IQ2_XXS is 32 grid entries
// and 32 `ksigns` BYTES, in eight quad records of two words: 64, which is the
// same count as `8 * BITS` at BITS=2 by coincidence and not by construction --
// the tile's density is the codebook's, which is the whole reason this
// function exists beside `tile_words<BITS>`. IQ1_M is 32 twelve-bit lanes (an
// 11-bit index and the delta bit) and nothing else: 48.
// `gguf_grid_bits_label`: the width the tile is compiled under. The hub
// routes on `bits` and the ladder's case for a grid codebook lives in that
// one cell; nothing about the tile's density follows from it, but it does
// BOUND that density -- the label is what `tile_words<BITS>` would have sized
// a stage at, so one under the tile's own bits per weight would stage short.
// That is why the 72-byte IQ2_XS/IQ2_S tile (2.25 bpw) labels 3 where the
// 64-byte IQ2_XXS tile (2.0) labels 2, and why the two land in different
// translation units for a decode that is otherwise one body.
// `gguf_grid_table_words`: the gather table's length, which the mainloop
// carves out of dynamic shared memory and fills once per CTA. IQ1_M holds TWO
// entries to a word -- 2048 entries of eight 2-bit codes is 4 KiB where a
// nibble a position would be 8 KiB, and a grid tile's whole claim is that the
// CTA holds FEWER bytes than the nibble tile stages.
// IQ3_S is 64 grid entries and 64 four-bit sign runs, in three byte-aligned
// planes: 64 index bytes, 8 ninth-bit bytes and 32 sign bytes = 104, which is
// 26 words and no width's `8 * BITS`. Its table is 512 entries of FOUR nibble
// ranks -- sixteen bits each, two to a word -- so it is the SAME 256 words of
// shared memory as IQ2_XXS's 256 entries of eight.
// `gguf_grid_index_hi_bits`: bits of grid index the high plane carries past the
// record's byte -- zero for IQ2_XXS, whose index IS the byte, one for IQ2_XS's
// nine and two for IQ2_S's ten. It is what makes the three tiles' gather one
// body: the plane's field width is the only thing the decode reads differently.
__device__ __host__ __forceinline__ constexpr int gguf_grid_tile_bytes(int cb)
{
    return cb == EXL3_I8_CB_GGUF_IQ2XXS_GRID ? 64
           : cb == EXL3_I8_CB_GGUF_IQ1M_GRID ? 48
           : cb == EXL3_I8_CB_GGUF_IQ2_OCT ? 128
           : cb == EXL3_I8_CB_GGUF_IQ2_TRI ? 96
           : cb == EXL3_I8_CB_GGUF_IQ2_TRI_PRE ? 96
           : cb == EXL3_I8_CB_GGUF_IQ3S_GRID ? 104
           : cb == EXL3_I8_CB_GGUF_IQ2XS_GRID ? 72
           : cb == EXL3_I8_CB_GGUF_IQ2S_GRID ? 72
           : cb == EXL3_I8_CB_GGUF_IQ3XXS_GRID ? 96
                                             : 0;
}
//: The recodes ride the nibble tile's own width label, so ONE narrowed build
//: (`I8_ONLY_BITS=4`) holds them and the arm they are raced against.
__device__ __host__ __forceinline__ constexpr int gguf_grid_bits_label(int cb)
{
    return cb == EXL3_I8_CB_GGUF_IQ2XXS_GRID ? 2
           : cb == EXL3_I8_CB_GGUF_IQ1M_GRID ? 2
           : cb == EXL3_I8_CB_GGUF_IQ2_OCT ? 4
           : cb == EXL3_I8_CB_GGUF_IQ2_TRI ? 4
           : cb == EXL3_I8_CB_GGUF_IQ2_TRI_PRE ? 4
           : cb == EXL3_I8_CB_GGUF_IQ3S_GRID ? 4
           : cb == EXL3_I8_CB_GGUF_IQ2XS_GRID ? 3
           : cb == EXL3_I8_CB_GGUF_IQ2S_GRID ? 3
           : cb == EXL3_I8_CB_GGUF_IQ3XXS_GRID ? 3
                                             : 0;
}
__device__ __host__ __forceinline__ constexpr int gguf_grid_table_words(int cb)
{
    return cb == EXL3_I8_CB_GGUF_IQ2XXS_GRID ? 256
           : cb == EXL3_I8_CB_GGUF_IQ1M_GRID ? 1024
           : cb == EXL3_I8_CB_GGUF_IQ3S_GRID ? 256
           : cb == EXL3_I8_CB_GGUF_IQ2XS_GRID ? 512
           : cb == EXL3_I8_CB_GGUF_IQ2S_GRID ? 1024
           : cb == EXL3_I8_CB_GGUF_IQ3XXS_GRID ? 128
           : cb == EXL3_I8_CB_ARBI_W20TB ? 64
                                         : 0;
}
__device__ __host__ __forceinline__ constexpr int gguf_grid_index_hi_bits(int cb)
{
    return cb == EXL3_I8_CB_GGUF_IQ2XS_GRID ? 1 : cb == EXL3_I8_CB_GGUF_IQ2S_GRID ? 2 : 0;
}
__device__ __host__ __forceinline__ constexpr int gguf_grid_table_bytes(int cb)
{
    return 4 * gguf_grid_table_words(cb);
}

// ---------------------------------------------------------------------------
// GGUF's per-codebook GRID WSCALE.  Not the LUT -- the LUT holds the reachable
// weight set (already the whole story for IQ3_S, IQ4_NL/IQ4_XS, and IQ3_XXS/
// IQ2_XXS/IQ2_XS/IQ2_S, none of which need this). It exists for the three
// types whose ggml sub-scale formula carries a fractional constant the
// (fp16 d) x (int8 sub-scale) plane pair cannot hold between them: IQ2_XXS/
// IQ2_XS/IQ2_S compute `d*(0.5+code)*0.25 = d*(1+2*code)/8` and IQ1_M's
// combined value set is the reachable set x8 (`{-9,-7,-1,1,7,9}`) needing the
// matching /8. `1+2*code` stays the odd integer the sub-scale plane already
// stores for IQ3_S; the constant that does NOT fit is what this holds.
//
// APPLIED WHERE `wd` IS LOADED (`arbi_i8_mainloop.cuh`'s `WD` block), not
// baked into the STORED `d`. `d` on disk is ggml's own fp16 bytes, unmodified,
// for these three exactly as for every other GGUF type -- dividing it at
// repack time was the wrong design: it forces `d_raw/8` (or `/4`) itself to
// be exactly representable in fp16, which a small enough per-256-weight scale
// is not (a real GSQ-RCO tensor hit this on its very first block, d=2.135e-4,
// -DEXL3_I8_ONLY_BITS=4 build, live repack). Applied here instead, the
// constant multiplies `wd[nn][h]` AFTER `__half22float2` -- already float32,
// so the constant costs one FMA and loses nothing, and `d` is read from the
// file's own bytes with no derived value ever written to a plane.
template <int CB>
struct gguf_grid_wscale
{
    static constexpr float value = 1.0f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2>
{
    static constexpr float value = 0.125f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ3XXS>
{
    static constexpr float value = 0.25f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ1M>
{
    static constexpr float value = 0.125f;
};

//: The grid gather lands on IQ2's value set, so it carries IQ2's `/8` -- and
//: all three IQ2 grids land on it, which is exactly why they share a LUT and
//: not a table.
template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2XXS_GRID>
{
    static constexpr float value = 0.125f;
};

//: The IQ1_M gather lands on IQ1_M's value set in eighths, so it carries the
//: same `/8` the collapsed spelling does.
template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ1M_GRID>
{
    static constexpr float value = 0.125f;
};

//: So do the recodes: the code is a relabel of IQ2's six values, not a new set.
template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2_OCT>
{
    static constexpr float value = 0.125f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2_TRI>
{
    static constexpr float value = 0.125f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2_TRI_PRE>
{
    static constexpr float value = 0.125f;
};

//: IQ2_XS and IQ2_S land on the same IQ2 value set as IQ2_XXS's grid, so the
//: same `/8` applies -- the high-bit plane widens the INDEX, not the values.
template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2XS_GRID>
{
    static constexpr float value = 0.125f;
};

template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ2S_GRID>
{
    static constexpr float value = 0.125f;
};

//: The IQ3_XXS gather lands on IQ3_XXS's own value set, so it carries that
//: type's `/4` and not the IQ2 family's `/8` -- `db = d*(0.5+code)*0.5 =
//: d*(1+2*code)/4`. The one grid codebook here whose constant is neither 1 nor
//: an eighth.
template <>
struct gguf_grid_wscale<EXL3_I8_CB_GGUF_IQ3XXS_GRID>
{
    static constexpr float value = 0.25f;
};

