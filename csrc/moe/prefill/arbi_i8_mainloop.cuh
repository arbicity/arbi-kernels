// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE MAINLOOP: one device function and the two `__global__` shells that
// carry it. Every instantiation the extension ships is an instantiation of
// this, which is why it is the file whose edit rebuilds every cell -- see the
// unit's own build note in `arbi_i8_gemm.cu`.
//
// IT IS STILL ONE FUNCTION, and that is the next cut rather than this one:
// its phases communicate through the accumulator registers, so dividing them
// is a change to inlining and register pressure and has to be measured as
// one. `cuobjdump -res-usage` over every instantiation is the instrument.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "common/pdl.cuh"
#include "arbi_i8_unpack.cuh"
#include "arbi_i8_mma.cuh"
#include "arbi_i8_outc.cuh"
#include <type_traits>

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE, bool SHFL_NB, bool ELIDE_CLAMP,
          bool DBUF, bool FOLD_HAD, bool FOLD_F32, bool GROUP_SCALE, int GROUP_W,
          int ACC_MODE, int ILV, int WGROUP_W, bool WU8, bool WMIN, bool WIFOLD,
          bool WMIN2, int MIN2_MODE, bool WSIGNED, int WD_W, int MIN2_ZUP,
          bool STREAM_K, bool WMIN2_U8, int BAHEAD = 0, bool WARPSPEC = false,
          int WQB = 8, int EPI = 0, int FOLDV = 0,
          bool MIN2_TAIL = false, int SPLIT = 0, bool LORA = false,
          bool IDV2 = false, bool SPLITK = false, bool RANGED = false, class Output = OutC,
          bool SKIP_PDL_WAIT = false>
__device__ __forceinline__ void arbi_i8_gemm_body(const int8_t* __restrict__ A, const uint32_t* __restrict__ B,
                         const float* __restrict__ a_scale, Output C,
                         const half* __restrict__ svh,
                         int M, int K, int N, int ldc, int nt_full,
                         float w_scale, int a_ld,
                         const half* __restrict__ w_gscale,
                         const uint8_t* __restrict__ w_gq,
                         const uint8_t* __restrict__ w_gm,
                         const float* __restrict__ a_rowsum,
                         const half* __restrict__ a_rsum16,
                         const half* __restrict__ w_gz,
                         const half* __restrict__ w_d,
                         int* __restrict__ sk_part,
                         int* __restrict__ sk_tile,
                         const half* __restrict__ w_dmin,
                         int seg_bm = -1, int seg_bn = 0, size_t a_lo = 0,
                         const float* __restrict__ row_range = nullptr,
                         int store_m = 0, int store_n = 0,
                         int sk_z = 0, int sk_s = 0, int sk_u = 0,
                         bool load_grid = true)
{
    // ---- THE RANGED STORE (RANGED) ----------------------------------------
    // A caller whose A-prep ranged each row down by a power of two
    // (`exl3_moe_prep.cuh`) undoes it in the fold's own store: the fp16 the
    // fold rounds to, times 1 / row_range[row] in fp32, written once in C's
    // dtype -- the arithmetic of the separate combine pass, value for value,
    // without the fp16 round trip through HBM. `store_m` x `store_n` is the
    // caller's own extent inside the padded (M, N), and `ldc` its row pitch.
    // Under SPLITK the store is the reducing CTA's: it runs on the summed bank.
    static_assert(!RANGED || (FOLD_HAD && FOLD_F32 && !STREAM_K && !LORA),
                  "the ranged store is the served fp32 fold's lane form");
    constexpr int MT = TILE_M / 16;      // m-tiles in the block tile
    constexpr int NT16 = TILE_N / 16;    // exl3 n-tiles in the block tile
    constexpr int KT32 = TILE_K / 32;    // mma k-steps
    constexpr int KT16 = TILE_K / 16;    // exl3 k-tiles
    constexpr int WM = TILE_M / WARPS_M;
    constexpr int WN = TILE_N / WARPS_N;
    constexpr int WMT = WM / 16;
    constexpr int WNT = WN / 16;         // exl3 n-tiles per warp
    constexpr int THREADS = 32 * WARPS_M * WARPS_N;
    constexpr int A_BYTES = TILE_M * TILE_K;
    // ---- THE SPLIT OPERANDS (SPLIT) ----------------------------------------
    //
    // Both operands as two int8 planes, x = hi + lo / 256 at the plane's own
    // scale: the activation's lo plane is the residual of its int8 grid
    // quantised at 1/256 of the block scale (`a_prep` writes it `a_lo` bytes
    // past the hi plane, same fragment layout), and the weight's lo plane is
    // the residual of the int8 grid on the codebook's own 1/256 sub-grid, which
    // both trellis codebooks reach EXACTLY (`i8_split`). Three MMAs per k-step:
    // hi*hi into the bank it always used, hi*lo + lo*hi into a second int32
    // bank; lo*lo is below the fp32 drain's own rounding and is dropped. The
    // second bank holds at most 127*128*128 + 127*127*128 per 128-group, inside
    // the biased drain's 2^22, and the drain folds it in at 1/256.
    //
    // SPLIT == 2 IS THE WEIGHT-ONLY FORM: the weight still splits (the lattice
    // error is the one a fidelity-refused linear cannot carry, #5192), the
    // activation stays ONE plane from the ordinary prep. Two MMAs per k-step:
    // a*w_hi into the bank it always used, a*w_lo into the second bank (at most
    // 127*111*128 per 128-group, inside the drain's 2^22), folded at 1/256 by
    // the same drain. No a_lo plane is staged, so A's stage is the one-plane one.
    static_assert(SPLIT >= 0 && SPLIT <= 2, "SPLIT: 0 off, 1 both planes, 2 weight only");
    constexpr bool SPLIT_A = SPLIT == 1;
    //: A programmatic launch (sm_90+) stages the prologue's weight tiles before it waits on
    //: the kernel before it: on the plain k loop nothing ahead of the prologue reads an
    //: activation operand or writes global memory, so its weight traffic overlaps that
    //: kernel's tail. Every other form waits at entry. No-op below sm_90.
    constexpr bool PDL_EARLY_W = !SKIP_PDL_WAIT && arbi_pdl_arch() && !STREAM_K && !WMIN && !WMIN2 && !WARPSPEC && !LORA && !RANGED;
    if constexpr (!SKIP_PDL_WAIT && !PDL_EARLY_W) arbi_pdl_wait();
    static_assert(!SPLIT || (ACC_MODE == 1 && GROUP_SCALE && GROUP_W == TILE_K && !DBUF
                             && ILV == 0 && BAHEAD == 0 && !STREAM_K && !WARPSPEC
                             && WGROUP_W == 0 && !WMIN && !WMIN2 && !NULL_DECODE
                             && (CB == EXL3_I8_CB_MCG || CB == EXL3_I8_CB_MUL1)),
                  "the split operands are written for the two-bank per-128 drain of the "
                  "plain k loop on the trellis codebooks");
    constexpr int A_STAGE = SPLIT_A ? 2 * A_BYTES : A_BYTES;
    //: uint32 words in ONE exl3 16x16 trellis tile at this width -- 8*BITS.
    // Every B address below is in units of this, and every one of them read 32
    // before: `8*K` evaluated at K=4 and frozen.  A tile is 256 weights of K
    // bits, so 32 is not a tile property at any other width.
    constexpr int TILE_WORDS = tile_words<BITS, CB>();
    //: a k-tile row of the stage is NT16 tiles, chunked by 16 B: a grid tile's
    //: word count is not a multiple of four, its row is (NT16 >= 4 always).
    static_assert((NT16 * TILE_WORDS) % 4 == 0, "a k-tile row of B stages in whole 16 B chunks");
    constexpr int B_WORDS = KT16 * NT16 * TILE_WORDS;

    // Dynamic SMEM: TILE_M >= 192 puts the A stages past the 48 KB static cap.
    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = (int8_t*) smem_raw;
    uint32_t* sB_base = (uint32_t*) (smem_raw + (size_t) STAGES * A_STAGE);
    auto sA = [&](int st) -> int8_t* { return sA_base + (size_t) st * A_STAGE; };
    auto sB = [&](int st) -> uint32_t* { return sB_base + (size_t) st * B_WORDS; };
    // The single-bank walk (ACC_MODE 2) folds each m-tile's partial against
    // that group's per-row scale INSIDE the k-loop, so the scale is a mainloop
    // operand and rides the same cp.async pipeline as A and B: one float per
    // block row per stage, read back from shared memory rather than as sixteen
    // dependent global loads per k-tile per thread.
    constexpr bool STAGE_SCALE = (ACC_MODE == 2) && GROUP_SCALE;
    //: DIET bit 0 is the ten-op window reader (the walk's default; EPI bit 2
    //: flips it back to the legacy reader), bit 1 the row-paired scale stage, bit 2 the dp4a-free
    //: mul1 projection (`swar_mul1_four`).
    constexpr int DIET = ((EPI >> 2) & 7) ^ (ACC_MODE == 2 ? 1 : 0);
    //: EPI bit 6: a PER-COLUMN weight scale, read as fp16 from `svh` and
    //: multiplied into the unfused epilogue's per-row scale. A per-row
    //: (per-output-channel) quantized weight has no group to fold and no output
    //: rotation, so the column factor is the whole of its weight-side epilogue.
    constexpr bool COL_SCALE = (EPI & 64) != 0;
    static_assert(!COL_SCALE || (!FOLD_HAD && !GROUP_SCALE && WGROUP_W == 0 && !STREAM_K
                                 && !SPLITK && SPLIT == 0),
                  "the per-column scale is the unfused, ungrouped, data-parallel epilogue's");
    constexpr bool SPAIR = (DIET & 2) != 0;
    static_assert(!SPAIR || (STAGE_SCALE && WARPS_M == 1 && TILE_M == 32 * WARPS_N
                             && TILE_K == GROUP_W && WGROUP_W == 0 && BAHEAD == 0),
                  "the paired scale stage is one float per thread per k-tile on a 1xN walk");
    //: activation groups inside one k-tile.  Declared here rather than at the
    //: drain because the staged scale plane is sized by it: a group narrower
    //: than the k-tile stages one row of TILE_M floats PER GROUP, k-major,
    //: which is the layout the min side's row sums already use.
    constexpr int SGPT = (GROUP_SCALE && GROUP_W <= TILE_K) ? TILE_K / GROUP_W : 1;
    constexpr int S_FLOATS = STAGE_SCALE ? SGPT * TILE_M : 0;
    float* sS_base = (float*) (smem_raw + (size_t) STAGES * A_STAGE
                               + (size_t) STAGES * B_WORDS * 4);
    auto sS = [&](int st) -> float* { return sS_base + (size_t) st * S_FLOATS; };

    // ---- THE WEIGHT-SIDE GROUP SCALE ------------------------------------
    //
    // A GGUF K-quant weight carries one scale per WGROUP_W of k PER OUTPUT
    // COLUMN, where the exl3 activation scale carries one per group per ROW.
    // The two are the same drain and differ in which axis the multiplier
    // varies along, and that difference is the whole reason this axis exists
    // separately: a per-COLUMN multiplier does not move with the m-walk, so
    // one k-tile's scales are read once into registers and every m-tile reuses
    // them.  A per-ROW multiplier has to be re-read per m-tile, which
    // `docs/receipts/int8-group-fold-scale-path.md` measures as the larger
    // half of the fold's cost.
    //
    // The table is k-major [K/WGROUP_W][N]: a block's slice for one group is
    // TILE_N contiguous floats, so it stages by cp.async exactly as A and B do.
    constexpr bool WGROUP = WGROUP_W > 0;
    //: weight groups per k-tile, and mma k-steps per weight group.
    constexpr int WGPT = WGROUP ? TILE_K / WGROUP_W : 1;
    constexpr int WKK = WGROUP ? WGROUP_W / 32 : KT32;
    constexpr int W_FLOATS = WGROUP ? WGPT * TILE_N : 0;
    (void) 0;
    //: 16 is HALF an `m16n8k32` k-step and is reachable only through the k=16
    //: shape, which `imma_shape_rate.py` measures at the same MAC rate. Every
    //: other width is a whole number of k-steps.
    static_assert(!WGROUP || (WGROUP_W >= 16 && (WGROUP_W & (WGROUP_W - 1)) == 0
                              && TILE_K % WGROUP_W == 0),
                  "the weight group width must be a power of two of at least 16 (half "
                  "an mma k-step) and a whole divisor of TILE_K: the fold happens "
                  "inside one staged k-tile");
    static_assert(!WGROUP || WGROUP_W >= 32 || WIFOLD,
                  "the 16-wide group is issued on the k=16 mma, which the integer "
                  "fold's loop is the only one written for");
    //: THE SUPER-BLOCK SCALE.  A K-quant's `d` is one fp16 per COLUMN per
    //: super-block of k, and it is the integer fold's other half: the fold
    //: reads the sub-scale as the INTEGER the format stores, so what it
    //: accumulates is `sum_g qs_g * P_g` and the float the answer needs is
    //: `d` times that.  Because `d` does not vary inside a super-block, and a
    //: super-block is a whole number of k-tiles, spending it turns the fold's
    //: drain from an add into an FFMA and costs no second drain.
    constexpr bool WD = WD_W > 0;
    static_assert(!WD || WIFOLD,
                  "the d plane scales what the integer fold accumulates; without "
                  "the fold there is no int32 bracket for it to scale");
    static_assert(!WD || (WD_W % TILE_K == 0),
                  "d is read once per k-tile and held for the whole of it, so a "
                  "super-block must be a whole number of k-tiles wide");
    //: k-tiles per super-block -- how often the read above changes row.
    constexpr int WD_TILES = WD ? WD_W / TILE_K : 1;
    // ---- THE TABLE'S OWN DENSITY, and the K-quant min ---------------------
    //
    // A weight-side table is O(N) per group where an activation-side one is
    // O(M), so its DRAM traffic is a fraction of the trellis rather than a
    // rounding error: an fp32 scale per 32 of k is 1 bit per weight against a
    // 4-bit trellis.  GGUF does not store it that way -- a K-quant super-block
    // carries a 6-bit scale and a 6-bit min per 32, i.e. 0.375 bits per weight
    // -- so WU8 stages the INTEGER the format actually holds, one byte per
    // group per column, and spends the per-column `d` in the epilogue where it
    // is one multiply per output column.
    //
    // The byte becomes a float by the SAME reinterpret the drain uses:
    // `0x4B400000 + b` lands in the binade where fp32's ulp is 1, so the value
    // is exact and the conversion is an IADD and a full-rate FADD instead of a
    // quarter-rate I2F.
    //
    // WMIN adds the `- dmin * m` half.  `sum_{k in group} a_k` does not depend
    // on n, so the term costs no accumulator and rides the fold; what it costs
    // is a second table of the same shape and a per-ROW read at the fold's own
    // period.
    //: THE SUB-SCALE PLANE AT THE FORMAT'S OWN WIDTH. `WQB` is the bits one
    //: group's field is stored in (`QuantSpec.sub_scale_bits`): 8 is the byte
    //: plane; 6 the split pack `gguf/repack.py::pack_six_bit_split` writes,
    //: whose group row is N/2 bytes of low nibbles then N/4 bytes of high 2
    //: bits; 4 the nibble pairs `pack_nibble_pairs` writes, even column low.
    //: A stage holds the tile's slice of each group row in the SAME shape --
    //: TILE_N/2 low bytes then TILE_N/4 high bytes at six bits -- so the read
    //: at the hoist addresses a column exactly as the plane's own layout does.
    //: The FORM (`WQ_FORM` below) is the arm's declaration, like `WSIGNED`.
    static_assert(WQB == 4 || WQB == 6 || WQB == 8, "a sub-scale plane packs at 4, 6 or 8 bits");
    static_assert(WQB == 8 || !(WGROUP && WU8) || WIFOLD,
                  "a packed sub-scale field is undone by the integer fold; the fp32 "
                  "weight-group arm reads the byte plane only");
    static_assert(WQB == 8 || !WMIN,
                  "the per-fold min arm stages a byte sub-min beside a byte sub-scale");
    //: bytes of one group row inside a stage.
    constexpr int WQ_ROW = TILE_N * WQB / 8;
    static_assert(WQ_ROW % 16 == 0, "a group row of the sub-scale plane stages in whole 16 B chunks");
    constexpr int W_BYTES = (WGROUP && WU8) ? WGPT * WQ_ROW : 0;
    constexpr int M_BYTES = WMIN ? WGPT * TILE_N : 0;
    //: 0: the field IS the integer. 1: `field - 2^(WQB-1)`, ggml's signed
    //: sub-scale (`WSIGNED`; at eight bits it is the int8 read). 2: `2f + 1`,
    //: the IQ codebook types' odd sub-scale stored as its 4-bit code. The
    //: third is the one that cannot be read off `WSIGNED`, and it is exactly
    //: the four-bit MIN-LESS families -- every in-scope four-bit sub-scale
    //: without a min is an IQ code, and the one with a min (Q2_K) is raw.
    constexpr int WQ_FORM = WSIGNED ? 1 : ((WQB == 4 && !WMIN2 && !WMIN) ? 2 : 0);
    constexpr int R_FLOATS = WMIN ? WGPT * TILE_M : 0;
    static_assert(!WMIN || (WGROUP && WU8), "the min term is the packed weight group's");
    // THE INTEGER FOLD.  The sub-scale a K-quant stores is an integer, so the
    // k-tile's four groups combine in int32 -- one IMAD per accumulator per
    // group -- and only the k-tile's total is converted and scaled.  The
    // per-group fp32 work disappears; what is left at the group's period is a
    // multiply-add on the integer pipe.  The bound is the format's own: a
    // 6-bit sub-scale against a 4-bit weight is 63 * 15 * 127 * TILE_K, which
    // is 1.5e7 at TILE_K=128 and fits int32 with three bits to spare.
    //: groups per min-contraction step.  One `m16n8k16` covers sixteen, which
    //: is why the correction's whole k extent is K/WGROUP_W rounded to 16.
    constexpr int ZK = 16;
    //: the correction contracted inside the mainloop, chunk by chunk, rather
    //: than in a prologue of its own (see the in-loop block below).
    constexpr bool MIN2_INLOOP = MIN2_MODE == 6;
    //: THE CORRECTION'S k AXIS IS THE WEIGHT GROUP, NOT THE mma k-STEP, and
    //: that distinction only became visible when a per-16 type arrived. The
    //: contraction is `sum_g z[n,g] * S[m,g]` over the type's OWN groups, so
    //: every plane it reads -- `w_gz`, `a_rsum16`, the factored sub-min -- is
    //: indexed [.][K/WGROUP_W] and the chunk walks sixteen of THOSE. At a
    //: 32-wide group the two axes coincide, which is why `K/32` stood in for
    //: this count until `Q2_K` (per-16, min-bearing) needed an arm.
    constexpr int WG_TOTAL_DIV = WGROUP ? WGROUP_W : 32;
    //: weight groups inside one ACTIVATION group, which is the divisor that
    //: turns the correction's k index into the activation scale's. 1 when the
    //: two widths coincide.
    constexpr int WG_PER_AGROUP = WGROUP ? GROUP_W / WG_TOTAL_DIV : 1;
    static_assert(!WMIN2 || (WGROUP && (WGROUP_W == 16 || WGROUP_W == 32) && !WMIN),
                  "the fused min correction replaces the in-mainloop one and is "
                  "written for the 16- and 32-wide groups the K-quant formats "
                  "carry (Q2_K is the per-16 one)");
    static_assert(!WIFOLD || (WGROUP && WU8 && !WMIN),
                  "the integer fold is the packed weight group's, and the per-fold "
                  "min term is the one form it cannot reassociate against");
    //: THE FUSED CORRECTION CARRIES THE ACTIVATION SCALE ITSELF when the
    //: epilogue no longer does, and the three properties that makes exact are
    //: asserted rather than assumed.  A group must be a whole number of the
    //: correction's k-steps, a chunk a whole number of groups, and the count
    //: EVEN -- the A fragment's k pairs are (2*tid, 2*tid+1), so an odd
    //: WG_PER_AGROUP would put one register's two k values in different groups
    //: and the scalar applied to it would be an average of two scales rather
    //: than either one.  Every one of these holds at GROUP_W=128 and none of
    //: them is checked anywhere else.
    //: A REGISTER MAY SPAN TWO GROUPS, and what that forbids is the BROADCAST
    //: and not the scaling. The fragment's k pairs are (2*tid, 2*tid+1), so a
    //: group of one k-step puts the halves in different groups; splatting one
    //: scalar over both would average two scales. Fetching the two halves
    //: separately is exact at any width, and the broadcast is kept where it is
    //: valid because it is one load instead of two.
    static_assert(!(WMIN2 && GROUP_SCALE) || (GROUP_W % WG_TOTAL_DIV == 0),
                  "the fused min correction scales its row sums per activation "
                  "group, and an activation group must be a whole number of the "
                  "WEIGHT groups the correction walks");
    static_assert(!(WMIN2 && GROUP_SCALE) || (ZK % WG_PER_AGROUP == 0),
                  "the correction's chunk must be a whole number of activation "
                  "groups, or a chunk's last register straddles one");
    static_assert(!(WMIN2 && GROUP_SCALE) || MIN2_MODE == 0 || MIN2_INLOOP,
                  "the row-sum scaling is written for the fp32-accumulate fused "
                  "form; the NULL arms and the int8/f16acc forms read those "
                  "registers as something other than two halves");
    //: THE ACTIVATION GROUP IS COMPATIBLE, and it used to be excluded here.
    //:
    //: The fold combines a k-tile's weight groups in int32 and converts ONCE,
    //: at the k-tile's period. A grouped activation scale is per ROW and is
    //: spent once per k-tile too -- the same period, by the MSERIAL assert
    //: below that pins GROUP_W to TILE_K. So the fold's drain lands in the
    //: k-tile partial `fp` exactly as the fp32 path's does, and the row scale
    //: is spent on it after, unchanged.
    //:
    //: It matters because the GGUF path has no Hadamard: a weight that cannot
    //: enter a rotated basis needs a FINER activation scale instead of the
    //: rotation, and this is the arm that reads one.
    //: THE FLOAT-SCALE PLANE IS fp16 AND NOT fp32, and that is a width change
    //: rather than a precision one.  The types that read it (`Q4_0`, `Q8_0`,
    //: `IQ4_NL`) carry NO sub-scale -- the block IS the group -- so the
    //: repack's `d * sub_scale` is `d` alone, one fp16 the checkpoint already
    //: stores, and the fp32 plane was a widened copy of it.  Widening back at
    //: the read is exact by the format: every fp16 is an fp32, so `cvt` cannot
    //: round.  `GGUFLinearBase._register_planes` refuses the narrowing for any
    //: tensor whose plane does not round-trip, so a value it would round
    //: cannot reach this kernel.
    constexpr int W_HALF = (WGROUP && !WU8) ? W_FLOATS : 0;
    char* _wbase = smem_raw + (size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4
                   + (size_t) STAGES * S_FLOATS * 4;
    half* sW_base = (half*) _wbase;
    auto sW = [&](int st) -> half* { return sW_base + (size_t) st * W_HALF; };
    uint8_t* sWq_base = (uint8_t*) (_wbase + (size_t) STAGES * W_HALF * 2);
    auto sWq = [&](int st) -> uint8_t* { return sWq_base + (size_t) st * W_BYTES; };
    uint8_t* sWm_base = sWq_base + (size_t) STAGES * W_BYTES;
    auto sWm = [&](int st) -> uint8_t* { return sWm_base + (size_t) st * M_BYTES; };
    float* sR_base = (float*) (sWm_base + (size_t) STAGES * M_BYTES);
    auto sR = [&](int st) -> float* { return sR_base + (size_t) st * R_FLOATS; };
    //: THE GRID GATHER TABLE, for a grid codebook and no other: carved after
    //: the last staged plane, filled once per CTA from the generated global
    //: below and read by `dq8_i8`'s gather. `gguf_grid_table_bytes(CB)` is
    //: the launcher's term for it (`arbi_i8_launch_wg_impl`).
    constexpr int GRID_WORDS = gguf_grid_table_words(CB);
    uint32_t* sGrid = (uint32_t*) (sR_base + (size_t) STAGES * R_FLOATS);

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int grp = lane >> 2, tid = lane & 3;
    if constexpr (GRID_WORDS > 0)
    {
        if (load_grid)
        {
            //: cooperative, coalesced, before any stage is issued; the barrier is
            //: the one thing the fill adds to a CTA's life and it is paid once.
            const uint32_t* g_table = gguf_grid_ranks<CB>::table();
            for (int i = t; i < GRID_WORDS; i += THREADS) sGrid[i] = g_table[i];
            __syncthreads();
        }
    }

    // CTA rasterisation swizzle (CUTLASS `GemmIdentityThreadblockSwizzle`).
    // With the launch order alone, consecutive CTAs sweep N at a fixed row
    // tile, so the whole of B streams from DRAM once per row tile.  Walking
    // SWIZZLE row tiles before advancing N makes the concurrently resident
    // CTAs share a B tile instead.  SWIZZLE == 1 is the identity and is the
    // null control for this lever.
    int block_m, block_n;
    // A GROUPED launch (arbi_i8_moe_launch.cuh) hands its tile in: its grid is
    // a table of expert segments, not an (n, m) rectangle, so the rasterisation
    // below has nothing to rasterise. Every other caller passes the default -1,
    // which the inliner folds away.
    if (seg_bm >= 0)
    {
        block_m = seg_bm;
        block_n = seg_bn;
    }
    else if constexpr (!STREAM_K)
    {
        int _num_n = gridDim.x, _num_m = gridDim.y;
        int _bid = blockIdx.y * _num_n + blockIdx.x;
        int _bpg = SWIZZLE * _num_n;
        int _gid = _bid / _bpg;
        int _first_m = _gid * SWIZZLE;
        int _gsz = min(_num_m - _first_m, SWIZZLE);
        int _rem = _bid - _gid * _bpg;
        block_m = (_first_m + (_rem % _gsz)) * TILE_M;
        block_n = (_rem / _gsz) * TILE_N;
    }

    const int k_iters = K / TILE_K;
    const int k32_total = K / 32;
    (void) k32_total;

    // ---- WARP SPECIALIZATION (prototype, docs/receipts/int8-warp-specialized-
    // decode-2026-09-20.md) --------------------------------------------------
    //
    // EVERY OTHER PATH BELOW IS UNCHANGED: this is an early return, not a
    // rewrite, so WARPSPEC=false (every existing shape) compiles the mainloop
    // it always did.  It exists to answer one question the BAHEAD experiment
    // could not: BAHEAD moved the decode EARLIER IN THE SAME WARP's own
    // instruction stream and made things worse (`int8-gemm-ten-ideas-
    // 2026-09-20.md` #3-4) because the issuing warp still has to fetch both
    // streams past the same in-order issue port.  This puts the decode on a
    // PHYSICALLY DIFFERENT WARP -- half the block's warps (the "producers")
    // do nothing but unpack B into a dense int8 shared buffer; the other half
    // (the "consumers") do nothing but `ldmatrix`-free shared loads and
    // `mma.m16n8k32.s8`, reading what the producers wrote.  A different warp
    // scheduler slot, not a different place in one scheduler's queue.
    //
    // WHY IT IS A SEPARATE, SIMPLER BODY rather than a flag threaded through
    // the walk above: that walk's registers, drains and scale folds are
    // shaped by GROUP_SCALE/WGROUP/STREAM_K, none of which this prototype
    // needs to answer the issue-port question, and bolting WARPSPEC onto
    // every one of those axes would multiply the interaction surface without
    // adding evidence.  What IS reused is the actual cost site under test:
    // the same `dq8_i8<BITS, CB, ...>` call the served arms make, and the
    // same `mma_m16n8k32` this file's `mma_m16n8k32_c`/`mma_m16n8k32` already
    // wrap -- so a SASS census of this kernel is directly comparable to
    // `s40`/`s111`'s in the residual receipt.
    //
    // THE SCHEDULE.  `WARPS_N` (the caller's launch parameter) is DOUBLED
    // over the served tile: the low half of the block's warps are consumers,
    // indexed exactly as `warp_n` always was (`WARPS_N_EFF = WARPS_N / 2`
    // slices of N), and the high half are their producer twins, one per
    // consumer.  Producer `p` decodes tile `it+1`'s B into a 2-slot shared
    // buffer while consumer `p` is still consuming tile `it`'s slot -- one
    // tile of lookahead, mirroring `BAHEAD`'s own "B staged ahead of A"
    // schedule but handing the decode to a warp that never issues an MMA.
    // The handoff needs no barrier beyond the `__syncthreads()` the k-loop
    // already pays for the cp.async pipeline: a slot a consumer read during
    // iteration `it` is not touched again until a producer overwrites it
    // during iteration `it+1`, which is on the far side of that sync.
    //
    // NO GROUP SCALE, NO WEIGHT-GROUP FOLD, NO STREAM-K: a per-token
    // activation scale and a per-tensor weight scale, int32-accumulated over
    // the WHOLE of K (bounded by 127*127*K, which fits int32 to K on the
    // order of 10^8 -- every served K). `WMIN2` and friends are a GGUF axis
    // orthogonal to the unpack this prototype is timing; the GGUF arm here is
    // the identity codebook with no min correction, which still pays the
    // SAME `windows<BITS>` extraction the min-corrected served arm does.
    if constexpr (WARPSPEC)
    {
        static_assert(WARPS_M == 1, "warp specialization is written for the 1xN tile "
                                     "s111/s227 serve; WARPS_M folds into WARPS_N here");
        static_assert(WARPS_N % 2 == 0 && WARPS_N >= 2,
                      "half the block's warps are producers, one per consumer");
        static_assert(!STREAM_K && BAHEAD == 0 && !GROUP_SCALE && WGROUP_W == 0
                          && !STREAM_K,
                      "the prototype answers the issue-port question alone; it does "
                      "not compose with stream-K, decode-ahead or either group axis");
        constexpr int WARPS_N_EFF = WARPS_N / 2;
        constexpr int WN_WS = TILE_N / WARPS_N_EFF;
        constexpr int WNT_WS = WN_WS / 16;
        constexpr int WMT_WS = MT;  // WARPS_M == 1
        //: two independent buffer depths, not one STAGES: B is read ONCE (by
        //: the producer, the instant it lands) and is free the moment that
        //: read is issued, so it can cycle through three slots with a full
        //: iteration of margin either side of the two tiles of lookahead
        //: (raw B is staged two tiles ahead of the consumption index so the
        //: producer always has next tile's bytes on hand). A is read by the
        //: consumer on the SAME iteration its tile is current, so it keeps
        //: the ordinary one-tile-ahead double buffer every other arm uses.
        constexpr int STAGES_A_WS = 2;
        constexpr int STAGES_B_WS = 3;
        const bool is_producer = warp >= WARPS_N_EFF;
        const int wn_ws = warp % WARPS_N_EFF;  // consumer's slice, or its producer twin's
        const int grp_ws = lane >> 2, tid_ws = lane & 3;

        int8_t* sA_ws_base = (int8_t*) smem_raw;
        auto sA_ws = [&](int st) -> int8_t* { return sA_ws_base + (size_t) st * A_BYTES; };
        uint32_t* sB_ws_base =
            (uint32_t*) (smem_raw + (size_t) STAGES_A_WS * A_BYTES);
        auto sB_ws = [&](int st) -> uint32_t* { return sB_ws_base + (size_t) st * B_WORDS; };
        //: [slot][producer/consumer pair][kk][nn][h][z], one 16x16 exl3
        //: tile's worth of already-decoded mma operand words -- exactly what
        //: `decode_kstep` would have held in registers ([kk][nn][h][z], `h`
        //: the lo/hi output half and `z` the two sub-k-tile decodes that fill
        //: it), now shared so a different warp can read it.
        uint32_t* sBF_ws = (uint32_t*) ((char*) sB_ws_base
                                        + (size_t) STAGES_B_WS * B_WORDS * 4);
        auto bf_idx = [&](int slot, int pair, int kk, int nn, int h, int z) -> size_t {
            return (((((size_t) slot * WARPS_N_EFF + pair) * KT32 + kk) * WNT_WS + nn) * 2
                    + h) * 2 + z;
        };

        auto load_A_ws = [&](int stage, int it) {
            constexpr int CHUNKS = A_BYTES / 16;
            const int k32_0 = it * KT32;
            #pragma unroll
            for (int c = t; c < CHUNKS; c += THREADS)
            {
                int mt = c / (KT32 * 32);
                int rem = c - mt * (KT32 * 32);
                const int8_t* src =
                    A + ((size_t) ((block_m / 16 + mt) * (K / 32) + k32_0) * 32 + rem) * 16;
                cp_async16(sA_ws(stage) + (size_t) c * 16, src);
            }
        };
        auto load_B_ws = [&](int stage, int it) {
            constexpr int CHUNKS = B_WORDS / 4;
            constexpr int KT_CHUNKS = (NT16 * TILE_WORDS) / 4;
            const int kt_0 = it * KT16;
            #pragma unroll
            for (int c = t; c < CHUNKS; c += THREADS)
            {
                int kt = c / KT_CHUNKS;
                int rem = c - kt * KT_CHUNKS;
                const uint32_t* src =
                    B + (size_t) ((kt_0 + kt) * nt_full + block_n / 16) * TILE_WORDS
                    + rem * 4;
                cp_async16(sB_ws(stage) + (size_t) c * 4, src);
            }
        };
        //: decodes producer `pair`'s n-slice of tile `it` (read off B slot
        //: `bslot`) into shared slot `dslot`.  Identical addressing to
        //: `decode_kstep` in the walk below, just writing shared memory
        //: instead of a register bank.
        auto decode_into_shared = [&](int bslot, int dslot, int pair) {
            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk)
            {
                int nt = pair * WNT_WS;
                #pragma unroll
                for (int nn = 0; nn < WNT_WS; ++nn)
                {
                    uint32_t lo0, hi0, lo1, hi1;
                    dq8_i8<BITS, CB, false, false, true>(
                        sB_ws(bslot) + ((2 * kk) * NT16 + nt + nn) * TILE_WORDS, lane,
                        lo0, hi0, sGrid);
                    dq8_i8<BITS, CB, false, false, true>(
                        sB_ws(bslot) + ((2 * kk + 1) * NT16 + nt + nn) * TILE_WORDS, lane,
                        lo1, hi1, sGrid);
                    sBF_ws[bf_idx(dslot, pair, kk, nn, 0, 0)] = lo0;
                    sBF_ws[bf_idx(dslot, pair, kk, nn, 0, 1)] = lo1;
                    sBF_ws[bf_idx(dslot, pair, kk, nn, 1, 0)] = hi0;
                    sBF_ws[bf_idx(dslot, pair, kk, nn, 1, 1)] = hi1;
                }
            }
        };

        uint32_t acc[WMT_WS][WNT_WS][2][4];
        #pragma unroll
        for (int i = 0; i < WMT_WS; ++i)
            #pragma unroll
            for (int j = 0; j < WNT_WS; ++j)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) acc[i][j][h][r] = 0u;

        // PROLOGUE: tile 0's A and B, plus tile 1's B (the extra tile of B
        // lookahead), then tile 0's decode -- there is no "previous
        // iteration" to have produced it for the loop below to find.
        load_A_ws(0, 0);
        load_B_ws(0, 0);
        if (k_iters > 1) load_B_ws(1, 1);
        CP_COMMIT();
        CP_WAIT(0);
        __syncthreads();
        if (is_producer) decode_into_shared(0, 0, wn_ws);
        __syncthreads();

        #pragma unroll 1
        for (int it = 0; it < k_iters; ++it)
        {
            const int aslot = it % STAGES_A_WS;
            const int bslot1 = (it + 1) % STAGES_B_WS;  // tile it+1's raw B
            const int bslot2 = (it + 2) % STAGES_B_WS;  // where tile it+2 lands
            const int dcur = it % 2;
            const int dnxt = (it + 1) % 2;

            if (it + 1 < k_iters) load_A_ws((it + 1) % STAGES_A_WS, it + 1);
            if (it + 2 < k_iters) load_B_ws(bslot2, it + 2);
            CP_COMMIT();

            if (is_producer)
            {
                if (it + 1 < k_iters) decode_into_shared(bslot1, dnxt, wn_ws);
            }
            else
            {
                #pragma unroll
                for (int mm = 0; mm < WMT_WS; ++mm)
                {
                    #pragma unroll
                    for (int kk = 0; kk < KT32; ++kk)
                    {
                        int4 v = *((const int4*) (sA_ws(aslot)
                                                  + ((size_t) (mm * KT32 + kk) * 32
                                                     + lane) * 16));
                        const uint32_t a0 = (uint32_t) v.x, a1 = (uint32_t) v.y;
                        const uint32_t a2 = (uint32_t) v.z, a3 = (uint32_t) v.w;
                        #pragma unroll
                        for (int nn = 0; nn < WNT_WS; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                const uint32_t b0 =
                                    sBF_ws[bf_idx(dcur, wn_ws, kk, nn, h, 0)];
                                const uint32_t b1 =
                                    sBF_ws[bf_idx(dcur, wn_ws, kk, nn, h, 1)];
                                mma_m16n8k32(acc[mm][nn][h][0], acc[mm][nn][h][1],
                                             acc[mm][nn][h][2], acc[mm][nn][h][3], a0,
                                             a1, a2, a3, b0, b1);
                            }
                    }
                }
            }
            CP_WAIT(0);
            __syncthreads();
        }

        if (!is_producer)
        {
            #pragma unroll
            for (int mm = 0; mm < WMT_WS; ++mm)
            {
                const int row_base = block_m + mm * 16;
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int row = row_base + grp_ws + 8 * r;
                    if (row >= M) continue;
                    const float s = a_scale[row] * w_scale;
                    #pragma unroll
                    for (int nn = 0; nn < WNT_WS; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            const int col =
                                block_n + wn_ws * WN_WS + nn * 16 + h * 8 + 2 * tid_ws;
                            const float f0 = (float) (int) acc[mm][nn][h][2 * r];
                            const float f1 = (float) (int) acc[mm][nn][h][2 * r + 1];
                            C.store2((size_t) row * ldc + col, f0 * s, f1 * s);
                        }
                }
            }
        }
        return;
    }

    // ---- STREAM-K: THE DECOMPOSITION, NOT A TILE FAMILY -------------------
    //
    // WHY.  The data-parallel decomposition above launches
    // ceil(N/TILE_N) * ceil(M/TILE_M) CTAs and gives each the whole of K.  At
    // prefill row counts that is the binding constraint and not the mainloop:
    // a 4090 has 128 SMs, and `down_proj` at TILE_N=128 is 40 CTAs -- 31% of
    // the card, at EVERY row count in the verify leg's served range, because
    // the block count does not depend on M once one row tile covers it.  No
    // tile shape fixes that; the grid is simply smaller than the machine.
    //
    // Stream-K (arXiv 2301.03598) makes the unit of work one k-TILE of one
    // output tile rather than one whole output tile, and splits the flat range
    // [0, num_tiles * k_iters) evenly over a grid sized to the MACHINE.  Every
    // SM then gets the same amount of work to within one k-tile, whatever the
    // tile count is, and the quantisation that `int8_arm_waves` measures stops
    // existing rather than being tuned around.  It is a property of the
    // DECOMPOSITION and is therefore orthogonal to every weight-format axis:
    // the same code serves the trellis codebooks and the K-quant arms, and it
    // is why this is a template flag on the existing kernel rather than a
    // second kernel with its own ladder.
    //
    // THE SPLIT.  CTA `c` of `gridDim.x` owns `[sk_lo, sk_hi)` of the flat
    // range, differing by at most one unit between CTAs.  A run is the part of
    // that range lying in one output tile; a CTA walks its runs in order.
    //
    // WHO REDUCES, AND IN WHICH LAUNCH.  Nobody waits.  Every run that does not
    // cover a whole tile writes its raw accumulator to a workspace slot, records
    // which output tile that slot holds, and RETIRES; a run that does cover a
    // whole tile applies the scale and stores C itself.  A SECOND LAUNCH then
    // reduces the slots of every tile that was split.  Two slots per CTA suffice
    // because a CTA's range straddles at most two tile boundaries.
    //
    // WHY NOT AN IN-KERNEL WAIT, which is what this did first.  Having the CTA
    // that holds a tile's first k-unit keep its partial in registers and spin
    // until the others arrived was correct only while the whole grid was
    // RESIDENT -- true only while nothing else was on the device.  A co-resident
    // kernel (another stream, another process, MPS, a graph replaying beside the
    // launch) can take SMs away after the occupancy bound was computed, leaving
    // the last CTAs unscheduled and the waiting one spinning forever.  That is a
    // HANG in a serving process, not a slow request, and a hang is the one
    // outcome a wall-clock measurement cannot tell from success.  It forced the
    // whole decomposition to be gated out of serving, i.e. to be worth nothing.
    //
    // The kernel boundary gives the same ordering with NO occupancy assumption,
    // so the grid is now sized to the machine for balance alone and a grid past
    // residency merely runs in more than one wave.
    //
    // AND THE PRECEDENT RUNS THE OTHER WAY.  This file previously claimed that
    // llama.cpp's MMQ "carries the identical precondition".  It does not, and
    // that was an inherited claim, not a checked one.  Verified at `ebbb185`:
    // MMQ reconciles straddling partials with a second launch on the same stream
    // (`mul_mat_q_stream_k_fixup`), there is no `__threadfence`, atomic,
    // volatile, cooperative launch or spin anywhere in `mmq.cuh`/`mmq.cu`, and
    // their own comment on the fixup buffer says it exists "to avoid data races
    // with other blocks".  Their `nsm` grid is a static device property used for
    // load balance, not an occupancy query.  The incumbent is precedent for
    // REPLACING an in-kernel spin, which is what this now does.
    //
    // TWO SILENT-WRONG HAZARDS, both structural rather than incidental:
    //
    //   1. The WMIN2 min correction is a contraction over the WHOLE of K and
    //      is not a function of the k-range, so it must fire exactly ONCE per
    //      output tile.  Fired twice the min is double-counted; fired zero
    //      times it is dropped.  Neither has a shape that disagrees.  The rule
    //      here is `k_lo == 0`, which is true for exactly one run per tile --
    //      the owner's -- and that is also the run that forms the final value.
    //   2. The epilogue's per-row activation scale must be spent AFTER the
    //      reduction, so partials are stored PRE-SCALE.  A partial scaled once
    //      per contributor is a plausible number.  Nothing below scales a
    //      value before it is stored to the workspace.
    //
    // THE WORKSPACE IS TYPED BY THE ACCUMULATOR, not by convenience: the
    // ungrouped arms contract in int32 and |sum| reaches K*127*127, which is
    // past fp32's exact-integer range, so reducing those through float would
    // lose bits the data-parallel path keeps and break its equality witness.
    // int32 partials reduce in int32; fp32 ones in fp32; both are four bytes,
    // so the allocation is the same either way.
    // A run that owns its whole tile (`sk_whole`) falls through to the SAME
    // fold branch below a non-stream-K call takes -- no separate code, no
    // separate argument. A run that does not (`!sk_whole`) never reaches the
    // fold branch at all: it stores its raw partial and `continue`s above,
    // unconditionally on FOLD_HAD, and the fixup kernel folds the reduced
    // value with the same staging precision this instantiation's FOLD_F32
    // names (`arbi_i8_sk_fixup_kernel`'s own FOLD_F32 argument).
    constexpr int SK_TILE_ELEMS = TILE_M * TILE_N;
    int sk_lo = 0, sk_hi = 0, sk_tiles_n = 0;
    if constexpr (STREAM_K)
    {
        sk_tiles_n = N / TILE_N;
        const int _tiles = ((M + TILE_M - 1) / TILE_M) * sk_tiles_n;
        const int _total = _tiles * k_iters;
        const int _g = (int) gridDim.x;
        const int _base = _total / _g, _extra = _total - _base * _g;
        const int _c = (int) blockIdx.x;
        sk_lo = _c * _base + min(_c, _extra);
        sk_hi = sk_lo + _base + (_c < _extra ? 1 : 0);

        // THE SENTINEL IS THIS CTA'S OWN JOB, not a separate launch's. Every
        // CTA owns exactly two slots (`2 * blockIdx.x` and `+ 1`) and is the
        // only writer of either, so it can seed both to -1 here, before its
        // mainloop can reach the point where a real run overwrites one of
        // them below. A slot this CTA's own work never turns out to touch --
        // its run was the sole owner of a whole tile and went straight to C
        // instead -- is exactly the slot the fixup must read back as -1, and
        // this write is what makes that true unconditionally, independent of
        // whatever a previous launch (or a previous life of this same
        // allocation) left behind. Same-thread program order against the same
        // address is what orders this before the real write at the bottom of
        // the run loop; the two can never be reordered past each other because
        // they are the same store.
        if (t == 0)
        {
            sk_tile[2 * _c] = -1;
            sk_tile[2 * _c + 1] = -1;
        }
    }

    // ---- STAGING ADDRESSES: ONE BASE PER TILE, A 32-BIT OFFSET PER CHUNK ---
    //
    // A chunk's source address is (this k-tile's base) + (a WITHIN-TILE offset
    // that depends only on the thread and on the tensor's leading dimension).
    // Only the base moves with `it`, so the within-tile part is computed ONCE,
    // here, and the loaders below pay one 64-bit add per chunk instead of
    // rebuilding the address from (block, tile, chunk) every k-tile.
    //
    // WHAT THE REBUILD COSTS, and why it is not something ptxas removes on its
    // own: the chunk loop's trip count is `(CHUNKS - t) / THREADS`, which is
    // not a compile-time constant because `t` is a thread id -- so the loop is
    // ROLLED, `c` becomes a runtime induction variable, and `c / (KT32 * 32)`
    // becomes a real signed division (shift/LEA/mask) followed by a 32x32->64
    // multiply, per chunk, per k-tile, for the whole k loop.  Stepping `p` over
    // a constant count and deriving `c` from it is what makes the division a
    // compile-time-foldable function of the thread id alone.
    //
    // THE OFFSETS ARE 32-BIT DELIBERATELY, and the bound is a TILE's rather
    // than the tensor's.  A's is at most `TILE_M * K` bytes -- one block row
    // band spanning the whole of K, which is 16 MiB at the widest tile and the
    // largest K this kernel is compiled for.  B's is at most
    // `KT16 * nt_full * TILE_WORDS + NT16 * TILE_WORDS` words, i.e. under
    // `32 * N`.  Neither can reach 2^31 for a linear whose A and B fit in
    // device memory at all.  What DOES scale with the whole tensor is the base,
    // and the base stays a pointer.
    constexpr int A_CHUNKS = A_BYTES / 16;
    //: 16-byte chunks in one 16-row band of the staged A tile.
    constexpr int A_ROW_CHUNKS = KT32 * 32;
    constexpr int A_STEPS = (A_CHUNKS + THREADS - 1) / THREADS;
    constexpr int B_CHUNKS = B_WORDS / 4;  // 16 bytes = 4 words
    //: 16-byte chunks in one k-tile row of the block tile.  TILE_WORDS is a
    // multiple of 8 at every width, so the chunking is exact and every source
    // address stays 16-byte aligned for cp.async.
    constexpr int B_ROW_CHUNKS = (NT16 * TILE_WORDS) / 4;
    constexpr int B_STEPS = (B_CHUNKS + THREADS - 1) / THREADS;
    //: A REGISTER PER CHUNK IS WHAT THE GENERAL FORM COSTS, and the served tile
    //: does not have one to spare -- the single-bank walk is already at the
    //: 255-register cap, so holding eight A offsets and four B offsets across
    //: the k loop turns into a spill and a per-iteration local load.  When the
    //: block's thread count is a whole number of tile ROWS -- TILE_K is 32, 64
    //: or 128 and THREADS is 128, 256 or 512, so A always is -- consecutive
    //: chunks of one thread differ by a FIXED stride, and the loop walks one
    //: offset instead.  B's row is `NT16 * 2 * BITS` chunks, which divides
    //: THREADS at widths 1, 2, 4 and 8 and not at 3, 5, 6 and 7; the odd widths
    //: keep the per-chunk array, which is still free of the division.
    constexpr int A_MT_STEP = (THREADS % A_ROW_CHUNKS == 0) ? THREADS / A_ROW_CHUNKS : 0;
    constexpr int B_KT_STEP = (THREADS % B_ROW_CHUNKS == 0) ? THREADS / B_ROW_CHUNKS : 0;
    // ---- WHERE THE HOIST APPLIES, AND WHERE IT IS MEASURED TO LOSE -------
    //
    // The split above is a WIN on every arm that does not stage a per-token
    // activation scale, and on the 128-row tiles that do.  It is a LOSS on the
    // small grouped decode tiles: at TILE_M 16 with STAGE_SCALE the same
    // rewrite costs 28-49% of the cell.  The boundary is measured, not derived
    // -- `docs/receipts/int8-staging-hoist-is-conditional-2026-09-20.md` has
    // the isolation and the per-arm table, and `tools/int8_gemm/gguf_step_time.py`
    // reports the per-cell microseconds either way.
    //
    // THE MECHANISM IS NOT ESTABLISHED AND THE OBVIOUS ONE IS REFUTED.  The
    // held offset arrays look like register pressure, but ptxas gives the two
    // regressing arms FEWER registers and one of them an EXTRA resident block
    // under the new form, with no spill on either side; and within one arm the
    // 4-bit instantiation's registers do not move at all while its cell still
    // loses.  `tools/int8_gemm/gguf_arm_occupancy.py` prints both sides.  So
    // this is keyed on what was measured rather than on why.
    //
    // THE PREDICATE CANNOT REACH AN UNMEASURED GEOMETRY.  At TILE_M <= 16 it
    // selects two tile shapes, (16,64,128,1,4) and (16,128,128,1,8), and an arm
    // of each -- s210 and s206 -- is in the table.  EVERY other grouped arm at
    // that bound is tile-identical to one of those two; the claim used to rest
    // partly on a withhold, and once every grouped twin was admitted it turned
    // out not to need it.  Nothing between TILE_M 16 and 128 is constrained by
    // any measurement, which is exactly why the bound is 16 and not something
    // larger.
    constexpr bool HOIST_STAGING = !(STAGE_SCALE && TILE_M <= 16);
    // ARBI trellis N-major SMEM staging: global B is N-major [N/16, K/16, 4*R], so each of the
    // NT16=8 n-tiles spans KT16*R = 8*R contiguous 16B chunks. Keeping sB(stage) N-major lets
    // TPN = THREADS / NT16 (16/32/64) consecutive threads copy 256B/512B/1024B contiguous rows
    // directly with 1 offset reg, zero c/R division, and 100% coalesced DRAM/L2 loads. Enabled
    // whenever B_KT_STEP == 0 and either TILE_M < 128 (coalesced loads + eliminates c/R on 128T)
    // or B_STEPS >= 3 (cuts b_off[3] -> b_off[1] on R=9..10 TM=128; keeps ARBI_HOIST_B on R=6..8 TM=128).
    constexpr bool ARBI_NMAJOR_SB =
        is_arbi_trellis_cb(CB) && !WARPSPEC && !SPLIT && (THREADS % NT16 == 0) &&
        (B_KT_STEP == 0) && (TILE_M < 128 || B_STEPS >= 3);
    constexpr int ARBI_TPN = ARBI_NMAJOR_SB ? (THREADS / NT16) : 1;
    constexpr bool ARBI_HOIST_B =
        is_arbi_trellis_cb(CB) && !ARBI_NMAJOR_SB && (B_KT_STEP != 0 || THREADS >= 256);
    constexpr int A_HELD = HOIST_STAGING ? (A_MT_STEP ? 1 : A_STEPS) : 1;
    constexpr int B_HELD = is_arbi_trellis_cb(CB)
                               ? (ARBI_NMAJOR_SB ? 1
                                                 : (ARBI_HOIST_B ? (B_KT_STEP ? 1 : B_STEPS) : 1))
                               : (HOIST_STAGING ? (B_KT_STEP ? 1 : B_STEPS) : 1);
    int a_off[A_HELD];
    int b_off[B_HELD];
    const int a_step = A_MT_STEP * k32_total * 512;
    const int b_step = is_arbi_trellis_cb(CB) ? (B_KT_STEP * TILE_WORDS)
                                             : (B_KT_STEP * nt_full * TILE_WORDS);
    #pragma unroll
    for (int p = 0; p < A_HELD; ++p)
    {
        const int c = t + p * THREADS;
        const int mt = c / A_ROW_CHUNKS;
        a_off[p] = mt * k32_total * 512 + (c - mt * A_ROW_CHUNKS) * 16;
    }
    if constexpr (is_arbi_trellis_cb(CB))
    {
        if constexpr (ARBI_NMAJOR_SB)
        {
            const int k16_total = K >> 4;
            const int nt = t / ARBI_TPN;
            const int sub = t % ARBI_TPN;
            b_off[0] = nt * k16_total * TILE_WORDS + sub * 4;
        }
        else if constexpr (ARBI_HOIST_B)
        {
            constexpr int TILE_CHUNKS = TILE_WORDS / 4;
            const int k16_total = K >> 4;
            #pragma unroll
            for (int p = 0; p < B_HELD; ++p)
            {
                const int c = t + p * THREADS;
                if constexpr (B_CHUNKS % THREADS != 0)
                    if (c >= B_CHUNKS) { b_off[p] = 0; continue; }
                const int tile_idx = c / TILE_CHUNKS;
                const int chunk = c - tile_idx * TILE_CHUNKS;
                const int kt = tile_idx / NT16;
                const int nt = tile_idx - kt * NT16;
                b_off[p] = (nt * k16_total + kt) * TILE_WORDS + chunk * 4;
            }
        }
    }
    else
    {
        #pragma unroll
        for (int p = 0; p < B_HELD; ++p)
        {
            const int c = t + p * THREADS;
            const int kt = c / B_ROW_CHUNKS;
            b_off[p] = kt * nt_full * TILE_WORDS + (c - kt * B_ROW_CHUNKS) * 4;
        }
    }

    // Stage loaders.  A is contiguous over (k32) for a fixed m-tile; B is
    // contiguous over (nt) for a fixed k-tile.  Both are 16-byte aligned.
    auto load_A = [&](int stage, int it) {
        if constexpr (HOIST_STAGING)
        {
            const int8_t* base =
                A + (size_t) ((block_m / 16) * k32_total + it * KT32) * 512;
            int off = a_off[0];
            #pragma unroll
            for (int p = 0; p < A_STEPS; ++p)
            {
                const int c = t + p * THREADS;
                if constexpr (A_CHUNKS % THREADS != 0)
                    if (c >= A_CHUNKS) continue;
                if constexpr (A_HELD == 1)
                {
                    cp_async16(sA(stage) + (size_t) c * 16, base + off);
                    if constexpr (SPLIT_A)
                        cp_async16(sA(stage) + A_BYTES + (size_t) c * 16, base + a_lo + off);
                    off += a_step;
                }
                else
                {
                    cp_async16(sA(stage) + (size_t) c * 16, base + a_off[p]);
                    if constexpr (SPLIT_A)
                        cp_async16(sA(stage) + A_BYTES + (size_t) c * 16,
                                   base + a_lo + a_off[p]);
                }
            }
        }
        else
        {
            //: the pre-#2699 rebuild, kept verbatim so the gated arms run the
            //: code their numbers were taken on rather than a third form.
            const int k32_0 = it * KT32;
            for (int c = t; c < A_CHUNKS; c += THREADS)
            {
                int mt = c / (KT32 * 32);
                int rem = c - mt * (KT32 * 32);
                const int8_t* src =
                    A + ((size_t) ((block_m / 16 + mt) * k32_total + k32_0) * 32 + rem) * 16;
                cp_async16(sA(stage) + (size_t) c * 16, src);
                if constexpr (SPLIT_A) cp_async16(sA(stage) + A_BYTES + (size_t) c * 16, src + a_lo);
            }
        }
    };
    auto load_B = [&](int stage, int it) {
        if constexpr (is_arbi_trellis_cb(CB))
        {
            // ARBI trellis tiles are N-major [N/16, K/16, TILE_WORDS]; stage them into `sB(stage)`
            // in the mainloop's K-major layout ((kt) * NT16 + nt) * TILE_WORDS so the rest of the
            // mainloop is 100% unchanged. Each tile is TILE_WORDS / 4 = R whole 16-byte chunks.
            static_assert(TILE_WORDS % 4 == 0, "ARBI trellis tile is whole 16-byte chunks");
            const int k16_total = K >> 4;
            if constexpr (ARBI_NMAJOR_SB)
            {
                constexpr int ROW_CHUNKS = KT16 * (TILE_WORDS / 4);
                constexpr int FULL_STEPS = ROW_CHUNKS / ARBI_TPN;
                constexpr int TAIL_CHUNKS = ROW_CHUNKS % ARBI_TPN;
                const int nt = t / ARBI_TPN;
                const int sub = t % ARBI_TPN;
                const uint32_t* src_base =
                    B + ((size_t) (block_n / 16) * k16_total + (size_t) (it * KT16)) * TILE_WORDS
                    + b_off[0];
                uint32_t* dst_base = sB(stage) + nt * (KT16 * TILE_WORDS) + sub * 4;
                #pragma unroll
                for (int p = 0; p < FULL_STEPS; ++p)
                {
                    cp_async16(dst_base + (p * ARBI_TPN) * 4, src_base + (p * ARBI_TPN) * 4);
                }
                if constexpr (TAIL_CHUNKS > 0)
                {
                    if (sub < TAIL_CHUNKS)
                    {
                        constexpr int TAIL_OFF = FULL_STEPS * ARBI_TPN * 4;
                        cp_async16(dst_base + TAIL_OFF, src_base + TAIL_OFF);
                    }
                }
            }
            else if constexpr (ARBI_HOIST_B)
            {
                const uint32_t* base =
                    B + ((size_t) (block_n / 16) * k16_total + (size_t) (it * KT16)) * TILE_WORDS;
                int off = b_off[0];
                #pragma unroll
                for (int p = 0; p < B_STEPS; ++p)
                {
                    const int c = t + p * THREADS;
                    if constexpr (B_CHUNKS % THREADS != 0)
                        if (c >= B_CHUNKS) continue;
                    if constexpr (B_HELD == 1)
                    {
                        cp_async16(sB(stage) + (size_t) c * 4, base + off);
                        off += b_step;
                    }
                    else
                    {
                        cp_async16(sB(stage) + (size_t) c * 4, base + b_off[p]);
                    }
                }
            }
            else
            {
                constexpr int TILE_CHUNKS = TILE_WORDS / 4;
                const int kt_0 = it * KT16;
                for (int c = t; c < B_CHUNKS; c += THREADS)
                {
                    const int tile_idx = c / TILE_CHUNKS;
                    const int chunk = c - tile_idx * TILE_CHUNKS;
                    const int kt = tile_idx / NT16;
                    const int nt = tile_idx - kt * NT16;
                    const uint32_t* src =
                        B + ((size_t) (block_n / 16 + nt) * k16_total + (kt_0 + kt)) * TILE_WORDS
                        + chunk * 4;
                    cp_async16(sB(stage) + (size_t) c * 4, src);
                }
            }
        }
        else if constexpr (HOIST_STAGING)
        {
            const uint32_t* base =
                B + (size_t) ((it * KT16) * nt_full + block_n / 16) * TILE_WORDS;
            int off = b_off[0];
            #pragma unroll
            for (int p = 0; p < B_STEPS; ++p)
            {
                const int c = t + p * THREADS;
                if constexpr (B_CHUNKS % THREADS != 0)
                    if (c >= B_CHUNKS) continue;
                if constexpr (B_HELD == 1)
                {
                    cp_async16(sB(stage) + (size_t) c * 4, base + off);
                    off += b_step;
                }
                else
                    cp_async16(sB(stage) + (size_t) c * 4, base + b_off[p]);
            }
        }
        else
        {
            constexpr int KT_CHUNKS = (NT16 * TILE_WORDS) / 4;
            const int kt_0 = it * KT16;
            for (int c = t; c < B_CHUNKS; c += THREADS)
            {
                int kt = c / KT_CHUNKS;
                int rem = c - kt * KT_CHUNKS;
                const uint32_t* src =
                    B + (size_t) ((kt_0 + kt) * nt_full + block_n / 16) * TILE_WORDS
                    + rem * 4;
                cp_async16(sB(stage) + (size_t) c * 4, src);
            }
        }
    };

    // THE DRAIN'S INT32->FLOAT, DONE AS A REINTERPRET.
    //
    // `I2F.F32.S32` issues at a QUARTER of FFMA's rate on Ada, and the drain
    // runs one per accumulator per group -- 64 of them against 64
    // `mma.m16n8k32` in the same span on the 2x4 tile, so the conversion is the
    // larger half of the drain's cost, not the multiply.
    //
    // Initialising the mma accumulator to fp32's bias pattern instead of zero
    // deletes it.  `0x4B400000` is `1.5 * 2^23`; for |x| < 2^22 the sum
    // `0x4B400000 + x` stays inside the binade where fp32's ulp is exactly 1,
    // so `__uint_as_float(0x4B400000 + x) - 12582912.0f` IS `(float) x`, bit for
    // bit -- a reinterpret and one full-rate FADD in place of a quarter-rate
    // convert.  The mma accumulates into it in int32 exactly as before.
    //
    // THE BOUND IS THE int8 RANGE, not an estimate and not a margin: one group
    // of width W contributes at most 127*127*W to any one accumulator, which is
    // 2064512 at W=128 and 4129024 at W=256, against 4194304.  W=512 does not
    // fit and is refused rather than approximated.  `BIAS_ACC=false` keeps the
    // `I2F` form compiled beside it, and it is the control gate 7 asserts
    // `torch.equal` against -- the cheapest possible check that the bound holds
    // on real data, since a violation changes the answer and nothing else.
    constexpr uint32_t I2F_BIAS_BITS = 0x4B400000u;
    constexpr float I2F_BIAS = 12582912.0f;
    // ACC_MODE names how a group's int32 partial reaches the fp32 total:
    //   0  the I2F drain (the control the biased form is asserted equal to)
    //   1  the biased drain into a SECOND bank (`facc`), per 128 of k
    //   2  MSERIAL: one bank.  The k-tile's B fragments are decoded once and
    //      held; each m-tile is then contracted over the whole k-tile into a
    //      16-register TEMPORARY, which is folded into the running total
    //      before the next m-tile starts.  See the block in the mainloop.
    constexpr bool MSERIAL = ACC_MODE == 2;
    //: the fp32 bank is live for EITHER group scale; it is the same bank.
    constexpr bool FACC = GROUP_SCALE || WGROUP;
    //: A trellis entry's LoRA twin adds its delta after the fp32 fold's butterfly (the
    //: lane form, which the fp32 staging always takes); a per-column (ident8) entry's
    //: after its plain store, the same way.
    static_assert(!LORA || WGROUP_W > 0 || (FOLD_HAD && FOLD_F32 && TILE_N % 128 == 0)
                      || COL_SCALE,
                  "a LoRA twin is a weight-group, fp32-folded or per-column entry's");
    //: THE FLOAT-SCALE WEIGHT GROUP CONVERTS WITH `I2FP`, NOT THE BIAS. Its
    //: drain is two ops per accumulator per group either way -- the biased
    //: FADD or `I2FP.F32.S32`, then the FFMA -- but `I2FP` issues on the ALU
    //: pipe and the FADD on the FMA pipe beside the FFMA, so the reinterpret
    //: stacked both ops on one pipe. Exact either way (|acc| < 2^22 is well
    //: inside fp32's integers), so the product is bit-identical. Measured on
    //: Q8_0 at 4096x3072x27648 (sm_89): 96.0 -> 101.1 TOPS.
    //: Opted into per ladder entry with the identity reader (`IDV2`, see
    //: `EXL3_I8_IDV2`): it moves the register budget too, and an arm that was
    //: not measured with it compiles the drain it was recorded with.
    constexpr bool WG_I2FP = IDV2 && WGROUP && !WU8 && !WIFOLD && !WMIN;
    //: EPI bit 5: the single-bank walk's activation-group drain converts with `I2FP` too, the same
    //: exact product with the conversion on the ALU pipe beside the window reader.
    constexpr bool DRAIN_I2FP = (EPI & 32) != 0;
    static_assert(!DRAIN_I2FP || (MSERIAL && GROUP_SCALE && !WGROUP && FOLDV == 0),
                  "the I2FP drain is written for the plain grouped single-bank walk");
    constexpr bool BIASED = FACC && ACC_MODE != 0 && !WIFOLD && !WG_I2FP && !DRAIN_I2FP;
    //: the k-width of the mma partial the biased reinterpret has to hold.  With
    //: a weight group the partial is one WEIGHT group wide, which is the
    //: narrower of the two and therefore the binding one.
    constexpr int BIAS_W = WGROUP ? WGROUP_W : GROUP_W;
    static_assert(!BIASED || (int64_t) 127 * 127 * BIAS_W < (1 << 22),
                  "the biased drain needs one group's contribution to fit in 2^22; "
                  "127*127*GROUP_W does not. Compile this width with ACC_MODE=0.");
    static_assert(!WGROUP || MSERIAL,
                  "the weight-side group fold lives inside the single-bank m-walk");
    static_assert(!MSERIAL || !DBUF, "MSERIAL orders the k-steps inside each m-tile, "
                                     "so there is no k-step pair to double-buffer");
    //: WHAT MSERIAL ACTUALLY REQUIRES is that only ONE m-tile's int32 partial
    //: be live, which the m-outer walk gives whatever period the fold runs at
    //: -- the same argument that already lets the WEIGHT group fold four times
    //: inside a 128-wide k-tile. The activation group may therefore ride the
    //: weight group's period, because that walk already visits the group
    //: boundary with the temporary in hand; it may NOT pick a period of its
    //: own, because the walk has no loop at one.
    static_assert(!MSERIAL || !GROUP_SCALE || GROUP_W == TILE_K
                      || (WGROUP && GROUP_W == WGROUP_W),
                  "MSERIAL spends the activation scale where the walk already "
                  "drains: once per k-tile, or on the weight group's own period");
    // ---- DECODE-AHEAD (BAHEAD) ------------------------------------------
    //
    // The single-bank walk decodes a k-tile's B fragments as one burst and
    // then walks the m-tiles against them, so the burst is a DEPENDENCY in
    // front of every MMA of the tile and the tensor pipe idles through it.
    // BAHEAD moves the burst one k-tile EARLIER: B is staged one tile ahead of
    // A (the cp.async group of iteration `it` carries A(it+1) and B(it+2)),
    // and the decode of B(it+1) is issued inside the m-walk of tile `it`,
    // where the MMA cadence leaves issue slots free. The two register banks
    // of fragments alternate by the k-tile's parity, so the k loop is
    // unrolled by two to keep the bank index compile-time. The same shared
    // memory as before: the B slot a tile's fragments came from is free the
    // moment its decode is done, which is one tile before its A slot is.
    //
    //   0  off -- the burst in front of the tile (the null control)
    //   1  the next tile's decode issued at the top of the walk, unpinned
    //   2  each k-step's decode pinned (lop3 idiom) behind an m-tile's MMAs,
    //      spread across the walk, so ptxas cannot hoist it back into a burst
    static_assert(BAHEAD == 0 || (MSERIAL && STAGES == 2 && !STREAM_K),
                  "decode-ahead is written for the two-stage single-bank walk");
    //: what an accumulator holds when it carries nothing.
    constexpr uint32_t ACC_ZERO = BIASED ? I2F_BIAS_BITS : 0u;

    // ---- THE SAME SPLIT FOR THE PER-GROUP PLANES --------------------------
    //
    // The staged scale, the weight-group scale and the min side's row sums are
    // all k-major `[groups][row]` tables, so a chunk's address decomposes the
    // way A's and B's do: a 64-bit base that moves with `it`, and a 32-bit
    // within-tile offset that does not.  Each is one or two chunks per thread
    // at every shape, so these keep the per-chunk form; what the hoist removes
    // is the same per-chunk division of the chunk index by the row width.
    constexpr int S_CHUNKS = STAGE_SCALE ? S_FLOATS * 4 / 16 : 0;
    constexpr int S_ROW_CHUNKS = TILE_M / 4;
    constexpr int S_STEPS = S_CHUNKS ? (S_CHUNKS + THREADS - 1) / THREADS : 1;
    constexpr int WF_CHUNKS = (WGROUP && !WU8) ? W_FLOATS / 8 : 0;
    constexpr int WF_ROW_CHUNKS = TILE_N / 8;
    constexpr int WF_STEPS = WF_CHUNKS ? (WF_CHUNKS + THREADS - 1) / THREADS : 1;
    constexpr int WQ_CHUNKS = (WGROUP && WU8) ? W_BYTES / 16 : 0;
    constexpr int WQ_ROW_CHUNKS = WQ_ROW / 16;
    //: at six bits a group row is two runs -- low nibbles, then high bits --
    //: that sit at different global offsets; this many chunks are the first.
    constexpr int WQ_LO_CHUNKS = (WQB == 6) ? TILE_N / 32 : WQ_ROW_CHUNKS;
    constexpr int WQ_STEPS = WQ_CHUNKS ? (WQ_CHUNKS + THREADS - 1) / THREADS : 1;
    constexpr int R_CHUNKS = WMIN ? R_FLOATS / 4 : 0;
    constexpr int R_ROW_CHUNKS = TILE_M / 4;
    constexpr int R_STEPS = R_CHUNKS ? (R_CHUNKS + THREADS - 1) / THREADS : 1;
    int s_off[S_STEPS];
    int wf_off[WF_STEPS];
    int wq_off[WQ_STEPS];
    int r_off[R_STEPS];
    #pragma unroll
    for (int p = 0; p < S_STEPS; ++p)
    {
        const int c = t + p * THREADS;
        const int g = c / S_ROW_CHUNKS;
        s_off[p] = g * a_ld + (c - g * S_ROW_CHUNKS) * 4;
    }
    #pragma unroll
    for (int p = 0; p < WF_STEPS; ++p)
    {
        const int c = t + p * THREADS;
        const int g = c / WF_ROW_CHUNKS;
        wf_off[p] = g * N + (c - g * WF_ROW_CHUNKS) * 8;
    }
    //: bytes per group row of the plane in GLOBAL memory, and the offset of a
    //: chunk inside it EXCLUDING the tile's column term, which depends on the
    //: run the chunk is in and is added at issue -- `block_n` moves per tile
    //: under stream-K, so nothing that carries it is precomputed.
    const int wq_nrow = N * WQB / 8;
    #pragma unroll
    for (int p = 0; p < WQ_STEPS; ++p)
    {
        const int c = t + p * THREADS;
        const int g = c / WQ_ROW_CHUNKS;
        const int r = c - g * WQ_ROW_CHUNKS;
        wq_off[p] = g * wq_nrow + (r < WQ_LO_CHUNKS ? r : r - WQ_LO_CHUNKS) * 16;
    }
    #pragma unroll
    for (int p = 0; p < R_STEPS; ++p)
    {
        const int c = t + p * THREADS;
        const int g = c / R_ROW_CHUNKS;
        r_off[p] = g * a_ld + (c - g * R_ROW_CHUNKS) * 4;
    }

    auto load_S = [&](int stage, int it) {
        if constexpr (STAGE_SCALE)
        {
            // The table is k-major [K/TILE_K][a_ld] and a_ld is a multiple of
            // TILE_M, so this block's rows for group `it` are one contiguous,
            // 16-byte-aligned run of TILE_M floats.
            if constexpr (SPAIR)
            {
                //: row t lands beside row t^8, the other row its lane folds.
                cp_async4(sS(stage) + (((t >> 4) * 8 + (t & 7)) * 2 + ((t >> 3) & 1)),
                          a_scale + (size_t) it * a_ld + block_m + t);
            }
            else if constexpr (HOIST_STAGING)
            {
                const float* base = a_scale + (size_t) (it * SGPT) * a_ld + block_m;
                #pragma unroll
                for (int p = 0; p < S_STEPS; ++p)
                {
                    const int c = t + p * THREADS;
                    if constexpr (S_CHUNKS % THREADS != 0)
                        if (c >= S_CHUNKS) continue;
                    cp_async16(sS(stage) + (size_t) c * 4, base + s_off[p]);
                }
            }
            else
            {
                constexpr int SROW = TILE_M / 4;
                #pragma unroll
                for (int c = t; c < S_CHUNKS; c += THREADS)
                {
                    const int g = c / SROW;
                    const int rem = c - g * SROW;
                    cp_async16(sS(stage) + (size_t) c * 4,
                               a_scale + (size_t) (it * SGPT + g) * a_ld + block_m + rem * 4);
                }
            }
        }
    };

    auto load_W = [&](int stage, int it) {
        if constexpr (WGROUP && !WU8)
        {
            static_assert(!(WGROUP && !WU8) || (TILE_N % 8 == 0 && W_FLOATS % 8 == 0),
                          "the fp16 float-scale plane stages eight halfs per chunk");
            if constexpr (HOIST_STAGING)
            {
                const half* base = w_gscale + (size_t) (it * WGPT) * N + block_n;
                #pragma unroll
                for (int p = 0; p < WF_STEPS; ++p)
                {
                    const int c = t + p * THREADS;
                    if constexpr (WF_CHUNKS % THREADS != 0)
                        if (c >= WF_CHUNKS) continue;
                    cp_async16(sW(stage) + (size_t) c * 8, base + wf_off[p]);
                }
            }
            else
            {
                constexpr int ROW_CHUNKS = TILE_N / 8;
                #pragma unroll
                for (int c = t; c < WF_CHUNKS; c += THREADS)
                {
                    const int g = c / ROW_CHUNKS;
                    const int rem = c - g * ROW_CHUNKS;
                    cp_async16(sW(stage) + (size_t) c * 8,
                               w_gscale + (size_t) (it * WGPT + g) * N + block_n + rem * 8);
                }
            }
        }
        if constexpr (WGROUP && WU8)
        {
            //: `w_gm` is null on every arm without the min term, so its base is
            //: formed only where it is read.
            //: THE TILE'S COLUMN TERM, per run: at eight bits `block_n` bytes,
            //: at four `block_n/2`, and at six `block_n/2` into the low run
            //: and `N/2 + block_n/4` into the high one.
            const uint8_t* qrow = w_gq + (size_t) (it * WGPT) * wq_nrow;
            const uint8_t* qlo = qrow + (WQB == 8 ? block_n : block_n / 2);
            const uint8_t* qhi = qrow + (N / 2) + block_n / 4;
            if constexpr (HOIST_STAGING)
            {
                #pragma unroll
                for (int p = 0; p < WQ_STEPS; ++p)
                {
                    const int c = t + p * THREADS;
                    if constexpr (WQ_CHUNKS % THREADS != 0)
                        if (c >= WQ_CHUNKS) continue;
                    const bool hi = (WQB == 6) && ((c % WQ_ROW_CHUNKS) >= WQ_LO_CHUNKS);
                    cp_async16(sWq(stage) + (size_t) c * 16, (hi ? qhi : qlo) + wq_off[p]);
                    if constexpr (WMIN)
                        cp_async16(sWm(stage) + (size_t) c * 16,
                                   w_gm + (size_t) (it * WGPT) * N + block_n + wq_off[p]);
                }
            }
            else
            {
                #pragma unroll
                for (int c = t; c < WQ_CHUNKS; c += THREADS)
                {
                    const int g = c / WQ_ROW_CHUNKS;
                    const int rem = c - g * WQ_ROW_CHUNKS;
                    const bool hi = (WQB == 6) && (rem >= WQ_LO_CHUNKS);
                    cp_async16(sWq(stage) + (size_t) c * 16,
                               (hi ? qhi : qlo) + (size_t) g * wq_nrow
                                   + (hi ? rem - WQ_LO_CHUNKS : rem) * 16);
                    if constexpr (WMIN)
                        cp_async16(sWm(stage) + (size_t) c * 16,
                                   w_gm + (size_t) (it * WGPT + g) * N + block_n + rem * 16);
                }
            }
        }
        if constexpr (WMIN)
        {
            //: the row sums, k-major [K/WGROUP_W][a_ld] exactly as a grouped
            //: activation scale is, so a block's slice is one contiguous run.
            if constexpr (HOIST_STAGING)
            {
                const float* base = a_rowsum + (size_t) (it * WGPT) * a_ld + block_m;
                #pragma unroll
                for (int p = 0; p < R_STEPS; ++p)
                {
                    const int c = t + p * THREADS;
                    if constexpr (R_CHUNKS % THREADS != 0)
                        if (c >= R_CHUNKS) continue;
                    cp_async16(sR(stage) + (size_t) c * 4, base + r_off[p]);
                }
            }
            else
            {
                constexpr int RROW = TILE_M / 4;
                #pragma unroll
                for (int c = t; c < R_CHUNKS; c += THREADS)
                {
                    const int g = c / RROW;
                    const int rem = c - g * RROW;
                    cp_async16(sR(stage) + (size_t) c * 4,
                               a_rowsum + (size_t) (it * WGPT + g) * a_ld + block_m + rem * 4);
                }
            }
        }
    };

    uint32_t acc[WMT][WNT][2][4];
    #pragma unroll
    for (int i = 0; i < WMT; ++i)
        #pragma unroll
        for (int j = 0; j < WNT; ++j)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][j][h][r] = ACC_ZERO;
    //: SPLIT's cross-term bank (hi*lo + lo*hi); removed by ptxas when off.
    uint32_t acc1[WMT][WNT][2][4];
    if constexpr (SPLIT)
    {
        #pragma unroll
        for (int i = 0; i < WMT; ++i)
            #pragma unroll
            for (int j = 0; j < WNT; ++j)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) acc1[i][j][h][r] = ACC_ZERO;
    }

    // ---- PER-128-GROUP ACTIVATION SCALING (#1861) -------------------------
    //
    // The 128-wide Hadamard equalises magnitudes INSIDE a 128-block of K and
    // not across blocks, so one scale per token is set by whichever block is
    // heaviest and every quiet block is quantised against it.  One scale per
    // 128-block is the boundary the rotation already establishes.
    //
    // A k-varying scale cannot be folded after an int32 accumulation over the
    // whole of K, so the accumulator is DRAINED at each 128-K boundary into a
    // second, fp32 bank.  That second bank is the entire cost, and it is why
    // this is a tile-family question rather than a flag: the shipped
    // `128x128x128 1x4` holds 128 int32 accumulators at 201 of 255 registers,
    // and a second bank of 128 does not fit.  The `2x4` form of the identical
    // tile halves WMT and therefore both banks.
    //
    // 128 is a property of the ROTATION, not a tunable: it is
    // `exl3_had128::HAD_BASIS_WIDTH`, and the drain boundary is only free
    // because the A-prep's SIGMA relabel permutes inside a 32-block, so a
    // 128-group is a whole number of mma k-steps with no reordering.
    //: mma k-steps in one activation group.
    constexpr int KK_PER_GROUP = GROUP_W / 32;
    static_assert(!GROUP_SCALE || (GROUP_W >= 32 && (GROUP_W & (GROUP_W - 1)) == 0),
                  "the activation group width must be a power of two of at least 32 "
                  "(one mma k-step)");
    static_assert(!GROUP_SCALE || TILE_K % 32 == 0,
                  "the drain lands on an mma k-step boundary");
    static_assert(!GROUP_SCALE || TILE_K % GROUP_W == 0 || GROUP_W % TILE_K == 0,
                  "a group must be a whole number of k-tiles or a k-tile a whole "
                  "number of groups; a straddling group would need the drain in the "
                  "middle of a staged tile");
    //: groups per k-tile when the group fits inside one; tiles per group when it
    //: does not.  Exactly one of these is > 1.
    constexpr int GPT = GROUP_W <= TILE_K ? TILE_K / GROUP_W : 1;
    constexpr int TPG = GROUP_W > TILE_K ? GROUP_W / TILE_K : 1;
    //: THE ACTIVATION SCALE RIDES THE WEIGHT GROUP'S DRAIN. True only when the
    //: two widths coincide and the weight group is the narrower period, which
    //: is the one arrangement the single-bank walk already has a loop at.
    //: What it costs is the k-tile partial's ARITHMETIC, not its registers: the
    //: scale lands on each group's own contribution, so there is no k-tile
    //: partial to hold at all.
    constexpr bool GS_PER_WG =
        GROUP_SCALE && WGROUP && GROUP_W == WGROUP_W && WGPT > 1;
    static_assert(!GS_PER_WG || GPT == WGPT,
                  "the staged scale plane is sized per activation group and read "
                  "per weight group; the two counts must agree");

    // The fp32 bank, and the row index each drain reads its scale at.  Both are
    // sized WMT/WNT unconditionally: they are written and read only inside
    // `if constexpr (GROUP_SCALE)`, so ptxas removes them entirely when it is
    // off -- `ptxas_regs.py` reports shape 27 unchanged at 201, which is the
    // check that this costs the ungrouped path nothing.
    float facc[WMT][WNT][2][4];
    int srow[WMT][2];
    if constexpr (FACC)
    {
        #pragma unroll
        for (int i = 0; i < WMT; ++i)
            #pragma unroll
            for (int j = 0; j < WNT; ++j)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) facc[i][j][h][r] = 0.0f;
        // Hoisted out of the k loop: the row a lane's accumulator belongs to
        // does not move with k, so the `row >= M` guard is paid once per
        // kernel rather than once per drain.  Padded rows contract against the
        // A-prep's zero fill, so their scale is arbitrary -- the clamp is an
        // ADDRESS guard, not a numerical one.
        //
        // Under stream-K `block_m` moves from run to run, so the hoist is out
        // of the k loop but INSIDE the run loop, and this site -- where
        // `block_m` is not yet assigned -- must not run at all.
        if constexpr (!STREAM_K)
        {
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int row = block_m + warp_m * WM + mm * 16 + grp + 8 * r;
                    srow[mm][r] = row < M ? row : 0;
                }
        }
    }

    // One 128-group's worth of int32, scaled by that group's own activation
    // scale and added to the fp32 bank.  The int32 bank is zeroed as it drains,
    // so the next group starts exact.
    auto drain_group = [&](int g) {
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
            #pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                const float s = a_scale[(size_t) g * a_ld + srow[mm][r]];
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int c = 0; c < 2; ++c)
                        {
                            const int ix = 2 * r + c;
                            float v;
                            if constexpr (BIASED)
                                v = __uint_as_float(acc[mm][nn][h][ix]) - I2F_BIAS;
                            else
                                v = (float) (int) acc[mm][nn][h][ix];
                            if constexpr (SPLIT)
                            {
                                v = fmaf(__uint_as_float(acc1[mm][nn][h][ix]) - I2F_BIAS,
                                         1.0f / 256.0f, v);
                                acc1[mm][nn][h][ix] = ACC_ZERO;
                            }
                            facc[mm][nn][h][ix] += v * s;
                            acc[mm][nn][h][ix] = ACC_ZERO;
                        }
            }
    };

    // ---- THE RUN LOOP ----------------------------------------------------
    //
    // One iteration is one RUN: the part of this CTA's flat range that lies in
    // a single output tile.  Without stream-K there is exactly one run, its
    // tile is the one the grid named, its k-range is the whole of K, and the
    // `break` at the bottom makes the trip count one -- so the data-parallel
    // path below is the code it was before this loop existed.
    int sk_iter = sk_lo;
    int k_lo = 0, k_hi = k_iters;
    // ---- SPLIT-K: THIS CTA'S K-SLICE --------------------------------------
    //
    // `gridDim.z` slices of K, contiguous and balanced to one k-tile, fixed by
    // (k_iters, gridDim.z) alone -- so every m-tile and n-tile of one launch
    // cuts K at the same boundaries, and a launch at any M cuts it the same way
    // as a launch at any other M with the same split. The split is the plan's,
    // never the row count's (`int8_split_k.py`), which is what keeps a row's
    // bits independent of the rows beside it.
    //
    // A CALLER THAT WALKS ITS OWN WORK (the one-expert launch: one resident
    // wave over (tile, slice) items) names the slice itself: `sk_s` slices,
    // this item's `sk_z`, its tile's counter `sk_u`. `sk_s == 0` is the grid's
    // own split (gridDim.z, blockIdx.z, the tile's block index).
    if constexpr (SPLITK)
    {
        const int _s = sk_s > 0 ? sk_s : (int) gridDim.z;
        const int _z = sk_s > 0 ? sk_z : (int) blockIdx.z;
        k_lo = (int) (((long long) _z * k_iters) / _s);
        k_hi = (int) (((long long) (_z + 1) * k_iters) / _s);
    }
    bool sk_owner = true, sk_whole = true;
    // A K SLICE OWNS THE WHOLE-OF-K MIN TERM ONLY IF IT HOLDS THE FIRST k-TILE,
    // which is exactly one slice of each tile -- the stream-K rule below, read
    // off the slice's own range. The reduce then sums it in once.
    if constexpr (SPLITK)
        sk_owner = (k_lo == 0);
    while (true)
    {
        if constexpr (STREAM_K)
        {
            if (sk_iter >= sk_hi) break;
            const int _tile = sk_iter / k_iters;
            k_lo = sk_iter - _tile * k_iters;
            k_hi = min(k_iters, k_lo + (sk_hi - sk_iter));
            // n-fastest, so the tiles a CTA walks in sequence share a row of A
            // and advance along B, which is the order the data-parallel launch
            // had before the swizzle was applied to it.
            block_m = (_tile / sk_tiles_n) * TILE_M;
            block_n = (_tile - (_tile / sk_tiles_n) * sk_tiles_n) * TILE_N;
            // The tile's owner is the run that holds its FIRST k-tile.  There
            // is exactly one such run per tile, it is the run that will form
            // and store the final value, and it is therefore also the run that
            // fires the whole-of-K min correction.
            sk_owner = (k_lo == 0);
            sk_whole = sk_owner && (k_hi == k_iters);

            // Each run starts from an empty accumulator.  Both banks are
            // re-armed here rather than at their declarations, which the
            // single-run path still owns.
            #pragma unroll
            for (int i = 0; i < WMT; ++i)
                #pragma unroll
                for (int j = 0; j < WNT; ++j)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) acc[i][j][h][r] = ACC_ZERO;
            if constexpr (FACC)
            {
                #pragma unroll
                for (int i = 0; i < WMT; ++i)
                    #pragma unroll
                    for (int j = 0; j < WNT; ++j)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) facc[i][j][h][r] = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const int row = block_m + warp_m * WM + mm * 16 + grp + 8 * r;
                        srow[mm][r] = row < M ? row : 0;
                    }
            }
            // The previous run left cp.async groups and shared-memory reads
            // behind it; the next run restages the same buffers.
            CP_WAIT(0);
            __syncthreads();
        }

    // ---- THE MIN CORRECTION, ONCE PER BLOCK ------------------------------
    //
    // `C_min[m,n] = sum_g z[n,g] * S[m,g]` involves no weight, so it is a GEMM
    // of inner extent K/32 -- a thirty-second of the main contraction -- and
    // belongs wherever it is cheapest, not wherever the weights are.  Here it
    // runs before the k-pipeline starts, against the staging buffers the
    // mainloop has not filled yet, and accumulates into `facc` through the
    // fp32 C fragment the int8 accumulator already uses.  Nothing about the
    // mainloop changes and no second bank appears.
    //
    // `z` carries `dmin/d` folded in, so the epilogue's single per-column
    // scale covers both halves of `d*q - dmin*m`.
    //
    // One CHUNK is ZK groups: S [TILE_M][ZK] and z [TILE_N][ZK] halves, and
    // WMT*WNT*2 MMAs per warp.  MIN2_MODE selects the MMA shape the chunk is
    // contracted on and, for the NULL arms, which part of the work is
    // deleted; `docs/receipts/int8-kquant-min-correction.md` is the race.
    //
    //   0  fp16 operands, fp32 accumulate (`mma.m16n8k16.f32.f16.f16.f32`),
    //      straight into `facc`.
    //   1  the MMAs deleted; the fragment loads are kept and sunk into an XOR
    //      the block tests once, so they are not dead.
    //   2  the fragment loads deleted; the MMAs run on register constants.
    //   3  the staging deleted: no cp.async and no barrier per chunk, the
    //      fragments read whatever the buffers hold.
    //   4  fp16 operands, fp16 ACCUMULATE (`mma.m16n8k16.f16.f16.f16.f16`),
    //      the chunk's sixteen-term partial rounded to fp16 once and added to
    //      `facc`.  `bare_imma` measures that shape at half the pipe time of
    //      the fp32-accumulate one.  An fp16 partial OVERFLOWS on the format's
    //      own magnitudes -- `dmin/d` runs to ~8 for a symmetric block, so
    //      `z = (dmin/d) * m` reaches ~500, `S` 4064, and sixteen products
    //      3e7 against fp16's 65504 -- so this form reads `z` pre-scaled DOWN
    //      (exact; `MIN2_ZSCALE` restores the factor in the add) -- note this
    //      is the OPPOSITE direction from `MIN2_ZUP`, which scales z UP so a
    //      fp32-accumulate arm's fp16 STORAGE stays out of the subnormals; a
    //      repack owes the guard that `16 * 4064 * max|z| < 65504 * 2^shift`,
    //      i.e. `max(dmin/d) < ~16`, and must refuse or fall back to mode 0
    //      for a tensor past it.
    //   5  the int8 form's ISSUE COST, without its plumbing: the split
    //      `S = 128*S_hi + S_lo` that an int8 operand forces (|S| <= 4064),
    //      one MMA per super-block because `dmin` changes every eight groups
    //      and the int8 shape's k is sixteen, and the per-super-block
    //      integer-to-fp32 scaling of the partial -- four `m16n8k16.s8` and
    //      thirty-two ALU ops per chunk per accumulator quad, on the fp16
    //      fragments' bits.
    //
    // 1, 2, 3 and 5 compute a WRONG answer by design.  They price the parts
    // of the form against each other; `wgroup_gate.py` refuses to witness
    // them and times them only.
    constexpr bool MIN2_F16ACC = MIN2_MODE == 4;
    //: mirrored by MIN_F16ACC_Z_SHIFT in int8_kernel.py, which is what sizes z.
    constexpr float MIN2_ZSCALE = MIN2_F16ACC ? 1024.0f : 1.0f;
    //: The f16acc arm scales the OTHER WAY -- it stores z SMALLER so a chunk's
    //: fp16 partial stays in range and multiplies the output back up. The two
    //: conventions are opposite and must not be combined on one arm.
    static_assert(MIN2_ZUP == 0 || !MIN2_F16ACC,
                  "the fp16-accumulate arm already scales z, in the opposite "
                  "direction; carrying both would apply the shift twice");
    static_assert(MIN2_ZUP == 0 || WMIN2,
                  "the z up-shift is the fused correction's; there is no z here");
    //: THE SHIFT MOVES A FLOOR AS WELL AS A CEILING, and this is the floor.
    //:
    //: The undo lands on `S`, so scaling down could in principle push S into
    //: fp16's subnormals -- the mirror of the problem the up-scale solved for
    //: `z`. It cannot, and the argument is arithmetic rather than a measured
    //: distribution: S is a row sum of int8 activations over one group, so it
    //: is an INTEGER; the smallest nonzero |S| is therefore 1, and 2^-MIN2_ZUP
    //: must stay at or above fp16's smallest normal 2^-14. S == 0 stays 0.
    //:
    //: The large end is untouched. |S| <= 32*127 = 4064 and fp16 stops being
    //: exact on integers past 2048, but scaling by a power of two preserves the
    //: mantissa exactly -- a value inexact before is inexact by the same
    //: relative amount after, and one exact before stays exact.
    static_assert(MIN2_ZUP <= 14,
                  "the undo scales the row sums by 2^-MIN2_ZUP, and S is an "
                  "integer whose smallest nonzero magnitude is 1; past a shift "
                  "of 14 that lands in fp16's subnormals and the undo starts "
                  "losing what the up-scale was protecting");
    //: WHICH SCALE THIS TERM CARRIES depends on what the epilogue will spend,
    //: and the two forms must not be read as one.  The term lands in `facc`
    //: from row sums `a_prep` writes as plain INTEGERS.  Ungrouped, the
    //: epilogue's per-token `a_scale[row]` is what puts it into the output's
    //: units and nothing here has to.  Under GROUP_SCALE the epilogue spends
    //: `w_scale` alone -- the activation scale has already been spent per group
    //: inside the mainloop, which this prologue never enters -- so the A
    //: fragment carries it, per activation group, at the load below.
    //:
    //: It did not, and the min term was short by exactly the activation scale:
    //: against the ungrouped arm on inputs where every live 128-block resolves
    //: to one scale S, the ratio tracked 1/S across a sweep.  A ratio that
    //: tracks 1/S is a missing multiplication, and it is the one the fragment
    //: load now makes.
    //:
    //: HAZARD 1.  This contraction runs over the WHOLE of K and is not a
    //: function of the run's k-range, so under stream-K it must fire for
    //: exactly one run per output tile or the min term is double-counted or
    //: dropped -- and both of those are plausible numbers with nothing to
    //: disagree about.  `sk_owner` is `k_lo == 0`, true for exactly one run per
    //: tile; without stream-K it is the constant `true` and this reads as it
    //: did before.
    if constexpr (WMIN2 && !MIN2_INLOOP)
    if (sk_owner)
    {
        //: THE WEIGHT GROUP'S OWN COUNT, which is the extent every plane this
        //: block reads is shaped by: `a_rsum16` is [rows][K/WGROUP_W], `w_gz`
        //: is [N][K/WGROUP_W] and the factored sub-min [K/WGROUP_W][N*6/8].
        //: `arbi_i8_host.cuh` checks all three against the same K/wgw.
        const int ng = K / WG_TOTAL_DIV;
        //: THE z ROW STRIDE IS PADDED ON THE NARROWED ARM AND ONLY THERE.
        //:
        //: `sZz` is column-major with a row of ZK halves, so a row is 32 B --
        //: EXACTLY EIGHT BANKS.  Every write that walks columns at a fixed
        //: group therefore lands on one of four banks whatever the thread map,
        //: an 8-way conflict on a store the wide arm does not make at all
        //: (its `cp.async` writes `sZz` contiguously).  Two halves of padding
        //: make the row 36 B -- nine banks, coprime to 32 -- which costs 512 B
        //: on the 128-wide tile and is what lets the expansion below write
        //: without serialising.  The WIDE arm keeps ZK because its `cp.async`
        //: fills `sZz` as one contiguous run and a padded row would break the
        //: 16-byte chunking; `ZS == ZK` there, so its indexing is unchanged.
        constexpr int ZS = ZK + (WMIN2_U8 ? 2 : 0);
        half* sSz = (half*) smem_raw;
        half* sZz = sSz + (size_t) TILE_M * ZK;
        //: The correction OVERLAYS the mainloop's staging buffers, which it
        //: runs before filling, so the padding is free only while the min
        //: region still fits inside them.  Stated as an assert rather than as
        //: an argument because the region's size moves with every tile.
        constexpr size_t MIN2_SMEM = (size_t) (TILE_M * ZK + TILE_N * ZS) * sizeof(half);
        constexpr size_t MAINLOOP_SMEM =
            (size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4
            + (size_t) STAGES * S_FLOATS * 4 + (size_t) STAGES * W_HALF * 2
            + (size_t) STAGES * W_BYTES + (size_t) STAGES * M_BYTES
            + (size_t) STAGES * R_FLOATS * 4 + (size_t) GRID_WORDS * 4;
        static_assert(MIN2_SMEM <= MAINLOOP_SMEM,
                      "the min correction's chunk buffers no longer fit inside the "
                      "mainloop's staging allocation they overlay");
        // ---- THE NARROWED MIN PLANE ------------------------------------
        //
        // `w_gz` spends SIXTEEN bits per (column, group) on `-(dmin*sub_min)`,
        // where the format spends six on the sub-min and six on the sub-scale
        // TOGETHER. `WMIN2_U8` stores the same product FACTORED instead: the
        // raw 6-bit sub-min in a BYTE per (column, group), and `-dmin` as one
        // fp16 per SUPER-BLOCK -- 8 + 2 bits per group against 16, on a plane a
        // bandwidth-bound kernel reads in full.
        //
        // IT COSTS NO EXTRA MMA, which is the part that is not obvious. `dmin`
        // changes every eight groups and a chunk is sixteen, so a chunk spans
        // two super-blocks and no single factor can be pulled out of it. But
        // each thread's B fragment holds ONE COLUMN and four k values, split
        // exactly 2+2 across the chunk's halves -- `bz[..][0]` is groups 0..7
        // and `bz[..][1]` is 8..15, which IS the super-block boundary. So the
        // two halves are scaled by their own `dmin` in registers before a
        // single unchanged `m16n8k16`, rather than the contraction being split.
        //
        // The factored form is also better CONDITIONED, not merely smaller: the
        // sub-min factor (up to 63) no longer multiplies into the stored value,
        // so the plane's dynamic range is the `dmin` distribution alone.
        //
        // `w_gm` carries the sub-min bytes here, in ggml's own [K/32][N]
        // group-major layout. That pointer is the per-fold arm's min plane and
        // is UNUSED under WMIN2 (which static_asserts `!WMIN`), so this is the
        // SAME plane in the same layout and not a second meaning for one
        // pointer -- which is what lets the decode skinny GEMM and this arm read one
        // resident copy. It is read straight into the expansion below rather
        // than staged first, which is what keeps this arm on the same shared
        // memory as the wide one.
        //: groups per super-block. A chunk is ZK groups and `dmin` changes on
        //: the super-block boundary, so the expansion's `g < GPB` split IS that
        //: boundary.
        //:
        //: TWO ARRANGEMENTS REACH IT AND BOTH ARE THE SAME EXPRESSION. At a
        //: 32-wide group a super-block is eight groups, so a chunk spans two of
        //: them and the split fires: `_sb = c0/GPB` names the first and the
        //: second half takes `_sb + 1`. At a 16-wide group (`Q2_K`) a
        //: super-block is sixteen -- exactly one chunk -- so `g0 < GPB` is
        //: always true, `_sb` is the chunk's own super-block and the branch
        //: never takes its second arm. What is forbidden is a super-block
        //: NARROWER than half a chunk, where one pair would straddle two
        //: `dmin` and the branch would scale half of it by the wrong one.
        constexpr int GPB = WD_W > 0 ? WD_W / (WGROUP_W > 0 ? WGROUP_W : 1) : 0;
        static_assert(!WMIN2_U8 || GPB == ZK / 2 || (GPB >= ZK && GPB % ZK == 0),
                      "the narrowed min plane scales each half of a chunk by its own "
                      "super-block dmin, which is the super-block boundary only when a "
                      "super-block is exactly half a chunk of groups or a whole number "
                      "of chunks");
        static_assert(!WMIN2_U8 || WMIN2,
                      "the narrowed plane is the fused correction's; there is no z here");
        static_assert(!WMIN2_U8 || MIN2_MODE == 0 || MIN2_INLOOP,
                      "the narrowed plane is built for the fp32-accumulate form; the "
                      "NULL arms and the f16acc arm read z directly");
        uint32_t min2_sink = 0u;
        if constexpr (MIN2_MODE == 3) __syncthreads();
        for (int c0 = 0; c0 < ng; c0 += ZK)
        {
            if constexpr (MIN2_MODE != 3)
            {
                __syncthreads();
                //: 16-byte chunks; ZK halves is 32 B, so each row is two of them.
                constexpr int SCH = TILE_M * ZK / 8;
                constexpr int ZCH = TILE_N * ZK / 8;
                #pragma unroll
                for (int c = t; c < SCH; c += THREADS)
                {
                    const int r = c / (ZK / 8), rem = c - r * (ZK / 8);
                    //: THE TAIL IS ITS OWN INSTANTIATION (`MIN2_TAIL`), so an
                    //: extent with no half chunk runs the unpredicated copy and
                    //: ptxas budgets the served arm exactly as it did before
                    //: tails existed; `arbi_i8_launch_wg_impl` picks the tail
                    //: twin only when `(K / WG) % 16` says it needs one.
                    if constexpr (MIN2_TAIL)
                        cp_async16_or_zero(sSz + (size_t) c * 8,
                                   a_rsum16 + (size_t) (block_m + r) * ng + c0 + rem * 8,
                                   c0 + rem * 8 < ng);
                    else
                        cp_async16(sSz + (size_t) c * 8,
                                   a_rsum16 + (size_t) (block_m + r) * ng + c0 + rem * 8);
                }
                if constexpr (WMIN2_U8)
                {
                    //: EXPAND HERE, SO THE CONSUMING LOOP IS THE WIDE ARM'S.
                    //:
                    //: The plane stores the min FACTORED -- the raw sub-min as a
                    //: byte per (column, group) and ggml's `dmin` as one fp16
                    //: per super-block -- which is the whole residency saving.
                    //: Rebuilding `z = sub_min * dmin` costs one convert and one
                    //: multiply per element, and WHERE that is paid decides
                    //: whether the arm can be at parity: inside the `(nn, h)`
                    //: MMA loop it is on the critical path and repeated per
                    //: warp, here it is once per chunk, cooperatively, in the
                    //: staging phase -- and it leaves the consumer reading
                    //: `sZz` exactly as the wide arm does, so from here on the
                    //: two are the same instructions.
                    //:
                    //: SAME SHARED MEMORY as the wide arm: `sZz` is the only
                    //: buffer. The sub-min is read from global straight into
                    //: the expansion rather than staged first, which is what
                    //: keeps it so -- and it is still HALF the global min bytes
                    //: the wide arm moves.
                    //:
                    //: THE PLANES ARE THE CHECKPOINT'S OWN, WHICH IS WHY THERE
                    //: IS ONE PAIR AND NOT TWO. `w_gm` is ggml's integer
                    //: sub-min in the layout the container stores it --
                    //: [K/WGROUP_W][N], group-major -- and `w_dmin` is ggml's
                    //: `dmin` as stored, neither negated nor pre-scaled. They
                    //: are the same two tensors
                    //: `arbi_serve/weight_quant/gguf/skinny_gemm_route.py` hands the
                    //: one-row decode skinny GEMM, so both kernels read ONE
                    //: representation of the min.
                    //:
                    //: THE SHIFT AND THE NEGATION ARE PAID HERE, and which
                    //: kernel pays is what the exactness argument decides:
                    //: scaling an fp16 by a power of two is exact in both
                    //: directions, so either could hold the transform, and the
                    //: skinny GEMM's whole contract is that nothing rounds between the
                    //: checkpoint and the decode -- while this arm is already
                    //: multiplying these values. `__hmul` by `-(1 << MIN2_ZUP)`
                    //: reproduces the pre-scaled plane bit for bit, which
                    //: `tools/int8_gemm/gguf_min_witness.py` holds with
                    //: `torch.equal` against every wide twin.
                    //:
                    //: GROUP-MAJOR READS COALESCE: consecutive `col` are
                    //: consecutive bytes at a fixed group, so a chunk's sub-min
                    //: arrives as ZK contiguous lines instead of TILE_N
                    //: segments at a stride of `ng`.
                    //:
                    //: A chunk spans two super-blocks and `dmin` changes on that
                    //: boundary, so each column loads two and the branch on
                    //: `g < GPB` is the boundary, not a special case.
                    //:
                    //: SIX BITS, WHICH IS WHAT THE FORMAT SPENDS. `w_gm` is the
                    //: split pack `gguf/repack.py::pack_six_bit_split` writes
                    //: along the COLUMN axis: a group's row is `N/2` bytes of
                    //: low nibbles -- columns `2i` and `2i+1` sharing byte `i`,
                    //: even column low -- followed by `N/4` bytes of high 2
                    //: bits, four columns to a byte, column `j` at bit
                    //: `2*(j%4)`. Two byte loads and constant shifts, both
                    //: addresses coalescing across `col` exactly as the byte
                    //: plane's one did, and three quarters of the traffic.
                    //:
                    //: PACKED ALONG THE COLUMN AXIS AND NOT THE GROUP AXIS,
                    //: which is what keeps this the SAME plane the decode skinny GEMM
                    //: reads (`gguf/skinny_gemm_route.py`, `skinny_gemm/csrc/_skinny_gemm_loaders.cuh`)
                    //: rather than a second orientation of the min. Both
                    //: readers address it as (group, column) and both walk
                    //: columns fastest, so one layout serves them and one copy
                    //: is resident.
                    //:
                    //: THE PER-FOLD `WMIN` ARM READS THE BYTE PLANE THROUGH THE
                    //: SAME POINTER. The two are mutually exclusive by
                    //: `static_assert(!WMIN2 || !WMIN)`, and the launcher tells
                    //: them apart by the tensor's EXTENT rather than by trust --
                    //: `arbi_i8_gemm_mm`'s U8MIN_ check, which refuses a plane
                    //: of the wrong width by name.
                    constexpr float ZNEG = -(float) (1 << MIN2_ZUP);
                    const half _zn = __float2half(ZNEG);
                    const int _sb = c0 / GPB;
                    //: bytes per group row of the split plane, and where its
                    //: high-2-bit half starts inside that row.
                    const size_t _mrow = (size_t) N * 6 / 8;
                    const int _mhi = N / 2;
                    //: FOUR COLUMNS AND TWO GROUPS PER THREAD, and that pair of
                    //: numbers is the whole of #2557's decode regression.
                    //:
                    //: The first spelling gave each thread ONE column and walked
                    //: ZK groups. Three things followed and all three are per
                    //: (column, group) rather than per byte moved:
                    //:
                    //:   * TILE_N work items for a block of THREADS, so on the
                    //:     128-wide 1x8 tiles HALF THE BLOCK sat out the phase;
                    //:   * two SCALAR byte loads per element -- 32 load
                    //:     instructions per thread per chunk, where a warp's 32
                    //:     lanes between them touched 16 low bytes and 8 high
                    //:     ones, so the instruction count was 32x the distinct
                    //:     bytes it fetched; and
                    //:   * ZK separate 2-byte stores down a 32 B column, which
                    //:     is the 8-way bank conflict the pad above removes.
                    //:
                    //: The plane's own packing already says what the unit
                    //: should be: FOUR consecutive columns share two low-nibble
                    //: bytes (one `uint16`) and ONE high-2-bit byte, and TWO
                    //: consecutive groups share a super-block's `dmin` while
                    //: landing on adjacent halves of `sZz` (one 4-byte store).
                    //: So a quad-by-pair unit is 2 weight loads and 4 stores
                    //: where the per-column form was 32 and 32, and
                    //: `CQ * PG == THREADS` on every narrowed tile, so the
                    //: phase runs one unit deep on every warp instead of none
                    //: on half of them.
                    //:
                    //: NOT A `cp.async` STAGE, which arbi-serve#2560 built and
                    //: raced: the correction runs after the mainloop, so a copy
                    //: issued here has nothing to overlap and is waited on at
                    //: once (+7.8% at every decode row count, and it turned
                    //: #2557's prefill win negative). The bytes were never the
                    //: cost. The instructions that moved them were.
                    //:
                    //: BIT-IDENTICAL BY CONSTRUCTION: same `__ushort2half_rn`
                    //: of the same six bits, times the same `__hmul(dmin, ZNEG)`
                    //: -- regrouped, not rewritten. `gguf_min_witness.py`'s
                    //: WIDTH control holds it against the wide arm's plane with
                    //: `torch.equal`.
                    constexpr int CQ = TILE_N / 4;  // column quads in the tile
                    constexpr int PG = ZK / 2;      // group pairs in a chunk
                    static_assert(TILE_N % 4 == 0 && ZK % 2 == 0 && GPB % 2 == 0,
                                  "the narrowed expansion's unit is four columns of "
                                  "the split plane by one super-block-aligned group "
                                  "pair; an odd GPB would straddle two dmin");
                    #pragma unroll
                    for (int u = t; u < CQ * PG; u += THREADS)
                    {
                        const int cq = u % CQ, g0 = 2 * (u / CQ);
                        if (MIN2_TAIL && c0 + g0 >= ng)
                        {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                *((half2*) (sZz + (size_t) (4 * cq + j) * ZS + g0)) =
                                    __float2half2_rn(0.0f);
                            continue;
                        }
                        const int _n = block_n + 4 * cq;
                        const size_t _r = (size_t) (c0 + g0) * _mrow;
                        //: both groups of the pair are the same side of the
                        //: super-block boundary, by the `GPB % 2` assert.
                        const size_t _do = (size_t) (g0 < GPB ? _sb : _sb + 1) * N + _n;
                        const half2 _da = *((const half2*) (w_dmin + _do));
                        const half2 _db = *((const half2*) (w_dmin + _do + 2));
                        half _dv[4];
                        _dv[0] = __hmul(__low2half(_da), _zn);
                        _dv[1] = __hmul(__high2half(_da), _zn);
                        _dv[2] = __hmul(__low2half(_db), _zn);
                        _dv[3] = __hmul(__high2half(_db), _zn);
                        //: the quad's low nibbles are one `uint16` (column `4q+j`
                        //: at bit `4j`) and its high 2 bits one byte (at `2j`).
                        const unsigned _l0 = *((const uint16_t*) (w_gm + _r + (_n >> 1)));
                        const unsigned _l1 =
                            *((const uint16_t*) (w_gm + _r + _mrow + (_n >> 1)));
                        const unsigned _h0 = w_gm[_r + _mhi + (_n >> 2)];
                        const unsigned _h1 = w_gm[_r + _mrow + _mhi + (_n >> 2)];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const unsigned _s0 =
                                ((_l0 >> (4 * j)) & 0xFu) | (((_h0 >> (2 * j)) & 0x3u) << 4);
                            const unsigned _s1 =
                                ((_l1 >> (4 * j)) & 0xFu) | (((_h1 >> (2 * j)) & 0x3u) << 4);
                            half2 _v;
                            _v.x = __hmul(__ushort2half_rn((unsigned short) _s0), _dv[j]);
                            _v.y = __hmul(__ushort2half_rn((unsigned short) _s1), _dv[j]);
                            *((half2*) (sZz + (size_t) (4 * cq + j) * ZS + g0)) = _v;
                        }
                    }
                }
                else
                {
                    #pragma unroll
                    for (int c = t; c < ZCH; c += THREADS)
                    {
                        const int j = c / (ZK / 8), rem = c - j * (ZK / 8);
                        if constexpr (MIN2_TAIL)
                            cp_async16_or_zero(sZz + (size_t) c * 8,
                                       w_gz + (size_t) (block_n + j) * ng + c0 + rem * 8,
                                       c0 + rem * 8 < ng);
                        else
                            cp_async16(sZz + (size_t) c * 8,
                                       w_gz + (size_t) (block_n + j) * ng + c0 + rem * 8);
                    }
                }
                CP_COMMIT();
                CP_WAIT(0);
                __syncthreads();
            }

            uint32_t bz[WNT][2][2];
            #pragma unroll
            for (int nn = 0; nn < WNT; ++nn)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    if constexpr (MIN2_MODE == 2)
                    {
                        bz[nn][h][0] = 0x3c003c00u ^ (uint32_t) (lane + 8 * nn + h);
                        bz[nn][h][1] = 0x3c003c00u ^ (uint32_t) (lane * 3 + nn);
                    }
                    else
                    {
                        const int col = warp_n * WN + nn * 16 + h * 8 + grp;
                        bz[nn][h][0] = *((const uint32_t*) (sZz + col * ZS + 2 * tid));
                        bz[nn][h][1] = *((const uint32_t*) (sZz + col * ZS + 2 * tid + 8));
                    }
                }
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
            {
                // Four scalar loads rather than one `ldmatrix`: the
                // instruction-count argument says `ldmatrix` should win here
                // (2 loads per MMA against the mainloop's 0.5) and it MEASURED
                // within noise, so the simpler form is kept. The correction is
                // not bound by its addressing.
                uint32_t a0, a1, a2, a3;
                if constexpr (MIN2_MODE == 2)
                {
                    a0 = 0x3c003c00u ^ (uint32_t) (lane + mm);
                    a1 = a0 + 0x00010001u;
                    a2 = a0 ^ 0x00020002u;
                    a3 = a1 ^ 0x00040004u;
                }
                else
                {
                    const int row = warp_m * WM + mm * 16 + grp;
                    a0 = *((const uint32_t*) (sSz + row * ZK + 2 * tid));
                    a1 = *((const uint32_t*) (sSz + (row + 8) * ZK + 2 * tid));
                    a2 = *((const uint32_t*) (sSz + row * ZK + 2 * tid + 8));
                    a3 = *((const uint32_t*) (sSz + (row + 8) * ZK + 2 * tid + 8));
                    if constexpr (MIN2_ZUP != 0)
                    {
                        // THE ROW SUMS CARRY THE UNDO, not the accumulator and
                        // not the epilogue.
                        //
                        // `z` is stored PRE-SCALED UP: `-(dmin*sub_min)` over a
                        // real pack reaches down to ~4e-06, which is SUBNORMAL
                        // in fp16 and loses mantissa bits as storage, whatever
                        // the accumulator is. The repack multiplies by
                        // 2^MIN2_ZUP so the plane lands in fp16's normal
                        // range, and something here must divide it back.
                        //
                        // The epilogue cannot: it scales the integer fold as
                        // well, which must not be touched. A second fp32 bank
                        // could, and is the register cost the fused form exists
                        // to avoid. `z` itself cannot, because scaling it back
                        // down in fp16 re-creates the subnormal the pre-scale
                        // removed. `S` can, and it is EXACT: the shift is a
                        // power of two, S is a small integer in fp16, and
                        // S <= 32*127 = 4064 stays normal after it. It is also
                        // the cheapest place -- once per (m-tile, chunk), for
                        // every n at once.
                        const half2 sc = __float2half2_rn(1.0f / (float) (1 << MIN2_ZUP));
                        union { uint32_t u; half2 h; } v;
                        v.u = a0; v.h = __hmul2(v.h, sc); a0 = v.u;
                        v.u = a1; v.h = __hmul2(v.h, sc); a1 = v.u;
                        v.u = a2; v.h = __hmul2(v.h, sc); a2 = v.u;
                        v.u = a3; v.h = __hmul2(v.h, sc); a3 = v.u;
                    }
                    if constexpr (GROUP_SCALE)
                    {
                        // THE ACTIVATION SCALE THE EPILOGUE NO LONGER SPENDS.
                        //
                        // Ungrouped, this contraction runs over plain integer
                        // row sums and the epilogue's `a_scale[row]` is what
                        // puts the term into the output's units.  Under
                        // GROUP_SCALE the epilogue spends `w_scale` alone --
                        // the activation scale went in per group, inside the
                        // mainloop, which this prologue never enters -- so the
                        // term has to carry it itself, per group, HERE.
                        //
                        // THE A FRAGMENT IS WHERE IT BELONGS, and that is what
                        // makes this a multiply rather than a second
                        // contraction: `z` has no row index and the accumulator
                        // has no k index, so the row sums are the only operand
                        // carrying both.  A GROUP IS `KK_PER_GROUP` OF THESE
                        // k-STEPS and the fragment's k pairs are
                        // (2*tid, 2*tid+1) -- even, hence never straddling a
                        // group boundary -- so one scalar per register is exact
                        // rather than an average over two groups.
                        //
                        // TWO MULTIPLIES, NOT ONE FOLDED CONSTANT, for the
                        // undo's own reason: `a_scale * 2^-MIN2_ZUP` over a real
                        // activation reaches ~1e-06, which is SUBNORMAL in fp16
                        // as a FACTOR.  Applying the power of two first is exact
                        // and leaves the scale in its own range; folding the two
                        // would round the factor before it multiplied anything.
                        //: the two WEIGHT groups a register holds, and the
                        //: activation groups they fall in. They coincide unless
                        //: an activation group is ONE weight group wide, which
                        //: is why the splat below is still the form taken
                        //: wherever it is exact.
                        const int k0 = c0 + 2 * tid;
                        const int k1 = c0 + 2 * tid + 8;
                        const int r0 = block_m + row;
                        half2 s0, s1, s2, s3;
                        if constexpr (!MIN2_TAIL && WG_PER_AGROUP >= 2)
                        {
                            const int g0 = k0 / WG_PER_AGROUP;
                            const int g1 = k1 / WG_PER_AGROUP;
                            s0 = __float2half2_rn(
                                __ldg(a_scale + (size_t) g0 * a_ld + r0));
                            s1 = __float2half2_rn(
                                __ldg(a_scale + (size_t) g0 * a_ld + r0 + 8));
                            s2 = __float2half2_rn(
                                __ldg(a_scale + (size_t) g1 * a_ld + r0));
                            s3 = __float2half2_rn(
                                __ldg(a_scale + (size_t) g1 * a_ld + r0 + 8));
                        }
                        else if constexpr (!MIN2_TAIL)
                        {
                            //: one WEIGHT group to an activation group, so a
                            //: register's halves belong to CONSECUTIVE groups
                            //: and each gets its own scale. Two loads where the
                            //: splat took one; the multiply is the same
                            //: `__hmul2`.
                            const size_t o0 = (size_t) k0 * a_ld + r0;
                            const size_t o1 = (size_t) k1 * a_ld + r0;
                            s0 = __floats2half2_rn(__ldg(a_scale + o0),
                                                   __ldg(a_scale + o0 + a_ld));
                            s1 = __floats2half2_rn(__ldg(a_scale + o0 + 8),
                                                   __ldg(a_scale + o0 + a_ld + 8));
                            s2 = __floats2half2_rn(__ldg(a_scale + o1),
                                                   __ldg(a_scale + o1 + a_ld));
                            s3 = __floats2half2_rn(__ldg(a_scale + o1 + 8),
                                                   __ldg(a_scale + o1 + a_ld + 8));
                        }
                        else if constexpr (WG_PER_AGROUP >= 2)
                        {
                            s0 = s1 = s2 = s3 = __float2half2_rn(0.0f);
                            if (k0 < ng)
                            {
                                const int g0 = k0 / WG_PER_AGROUP;
                                s0 = __float2half2_rn(__ldg(a_scale + (size_t) g0 * a_ld + r0));
                                s1 = __float2half2_rn(__ldg(a_scale + (size_t) g0 * a_ld + r0 + 8));
                            }
                            if (k1 < ng)
                            {
                                const int g1 = k1 / WG_PER_AGROUP;
                                s2 = __float2half2_rn(__ldg(a_scale + (size_t) g1 * a_ld + r0));
                                s3 = __float2half2_rn(__ldg(a_scale + (size_t) g1 * a_ld + r0 + 8));
                            }
                        }
                        else
                        {
                            s0 = s1 = s2 = s3 = __float2half2_rn(0.0f);
                            if (k0 < ng)
                            {
                                const size_t o0 = (size_t) k0 * a_ld + r0;
                                s0 = __floats2half2_rn(__ldg(a_scale + o0), __ldg(a_scale + o0 + a_ld));
                                s1 = __floats2half2_rn(__ldg(a_scale + o0 + 8), __ldg(a_scale + o0 + a_ld + 8));
                            }
                            if (k1 < ng)
                            {
                                const size_t o1 = (size_t) k1 * a_ld + r0;
                                s2 = __floats2half2_rn(__ldg(a_scale + o1), __ldg(a_scale + o1 + a_ld));
                                s3 = __floats2half2_rn(__ldg(a_scale + o1 + 8), __ldg(a_scale + o1 + a_ld + 8));
                            }
                        }
                        union { uint32_t u; half2 h; } v;
                        v.u = a0; v.h = __hmul2(v.h, s0); a0 = v.u;
                        v.u = a1; v.h = __hmul2(v.h, s1); a1 = v.u;
                        v.u = a2; v.h = __hmul2(v.h, s2); a2 = v.u;
                        v.u = a3; v.h = __hmul2(v.h, s3); a3 = v.u;
                    }
                }
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        if constexpr (MIN2_MODE == 1)
                            min2_sink ^= a0 ^ a1 ^ a2 ^ a3 ^ bz[nn][h][0] ^ bz[nn][h][1];
                        else if constexpr (MIN2_F16ACC)
                        {
                            // The D fragment has the C fragment's positions
                            // (rows grp/grp+8, cols 2*tid/2*tid+1), so the
                            // add into facc is positional.
                            uint32_t d0 = 0u, d1 = 0u;
                            mma_m16n8k16_f16acc(d0, d1, a0, a1, a2, a3, bz[nn][h][0],
                                                bz[nn][h][1]);
                            const float2 lo = __half22float2(*((const half2*) &d0));
                            const float2 hi = __half22float2(*((const half2*) &d1));
                            facc[mm][nn][h][0] += lo.x * MIN2_ZSCALE;
                            facc[mm][nn][h][1] += lo.y * MIN2_ZSCALE;
                            facc[mm][nn][h][2] += hi.x * MIN2_ZSCALE;
                            facc[mm][nn][h][3] += hi.y * MIN2_ZSCALE;
                        }
                        else if constexpr (MIN2_MODE == 5)
                        {
                            //: two super-blocks per chunk, each: S_lo and S_hi
                            //: against m, recombined, scaled by that
                            //: super-block's dmin (a lane-derived constant here).
                            #pragma unroll
                            for (int sb = 0; sb < 2; ++sb)
                            {
                                uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
                                uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                                mma_m16n8k16_s8(l0, l1, l2, l3, a0, a1, bz[nn][h][sb]);
                                mma_m16n8k16_s8(u0, u1, u2, u3, a2, a3, bz[nn][h][sb]);
                                const float dm = __uint_as_float(0x3a800000u ^ (uint32_t) (lane + sb));
                                const uint32_t v0 = (uint32_t) ((int32_t) u0 * 128 + (int32_t) l0);
                                const uint32_t v1 = (uint32_t) ((int32_t) u1 * 128 + (int32_t) l1);
                                const uint32_t v2 = (uint32_t) ((int32_t) u2 * 128 + (int32_t) l2);
                                const uint32_t v3 = (uint32_t) ((int32_t) u3 * 128 + (int32_t) l3);
                                facc[mm][nn][h][0] += (__uint_as_float(I2F_BIAS_BITS + v0) - I2F_BIAS) * dm;
                                facc[mm][nn][h][1] += (__uint_as_float(I2F_BIAS_BITS + v1) - I2F_BIAS) * dm;
                                facc[mm][nn][h][2] += (__uint_as_float(I2F_BIAS_BITS + v2) - I2F_BIAS) * dm;
                                facc[mm][nn][h][3] += (__uint_as_float(I2F_BIAS_BITS + v3) - I2F_BIAS) * dm;
                            }
                        }
                        else
                            mma_m16n8k16_f16(facc[mm][nn][h][0], facc[mm][nn][h][1],
                                             facc[mm][nn][h][2], facc[mm][nn][h][3],
                                             a0, a1, a2, a3, bz[nn][h][0], bz[nn][h][1]);
                    }
            }
        }
        if constexpr (MIN2_MODE == 1)
            if (min2_sink == 0x9e3779b9u) facc[0][0][0][0] += 1.0f;
        __syncthreads();
    }

    #pragma unroll
    //: THE STAGE INDEX IS RUN-LOCAL, the k index is absolute.  The loaders
    //: address global memory at `it`, which is a k-tile of the whole matrix; the
    //: staging buffer they land in is `(it - k_lo) % STAGES`, which is where the
    //: pipeline is in THIS run.  Keeping the stage absolute would pair the
    //: prologue's stage 0 with a mainloop expecting `k_lo % STAGES`, and every
    //: run whose k_lo is not a multiple of STAGES would contract the wrong
    //: k-tile -- a wrong answer of entirely ordinary magnitude.  Without
    //: stream-K `k_lo` is 0 and this is the expression it replaces.
    if constexpr (PDL_EARLY_W)
    {
        //: The weight side first, uncommitted, so it rides group 0 with A(k_lo):
        //: the first wait covers it and every later group keeps its count.
        for (int s = 0; s < STAGES - 1; ++s)
        {
            if (k_lo + s < k_hi) { load_B(s, k_lo + s); load_W(s, k_lo + s); }
            if constexpr (BAHEAD != 0)
                if (k_lo + s + 1 < k_hi) load_B(s + 1, k_lo + s + 1);
        }
        arbi_pdl_wait();
    }
    for (int s = 0; s < STAGES - 1; ++s)
    {
        if constexpr (PDL_EARLY_W)
        {
            if (k_lo + s < k_hi) { load_A(s, k_lo + s); load_S(s, k_lo + s); }
        }
        else
        {
            if (k_lo + s < k_hi)
            {
                load_A(s, k_lo + s); load_B(s, k_lo + s);
                load_S(s, k_lo + s); load_W(s, k_lo + s);
            }
            if constexpr (BAHEAD != 0)
            {
                //: B runs one tile ahead: the prologue stages B(k_lo + 1) beside
                //: A(k_lo), into the slot the pipeline would otherwise fill next.
                if (k_lo + s + 1 < k_hi) load_B(s + 1, k_lo + s + 1);
            }
        }
        CP_COMMIT();
    }

    // The fragment banks of the decode-ahead walk. Declared at k-loop scope so
    // a tile's decode, issued during the previous tile's walk, survives into
    // its own. Unused (and removed by ptxas) when BAHEAD == 0.
    uint32_t bfk2[2][KT32][WNT][2][2];
    //: which identity reader the B decode takes (`ident_frag`): a warp tile of
    //: 128 rows or more decodes once per eight m-tiles or more at the register
    //: ceiling and keeps the per-field reader at 2/5/6 bits; a shorter one
    //: takes the spread, whose saved instructions are a large share of its issue.
    constexpr bool IDENT_SPREAD = WM < 128;
    auto decode_kstep = [&](const uint32_t* sBp, int kk, uint32_t (&dst)[KT32][WNT][2][2],
                            uint32_t pin) {
        #pragma unroll
        for (int nn = 0; nn < WNT; ++nn)
        {
            int nt = warp_n * WNT + nn;
            if constexpr (BAHEAD == 2)
            {
                // A REAL instruction carrying a false dependency on an MMA's
                // accumulator, so the decode cannot be hoisted above it. lop3
                // immLut 0xf0 returns its first operand unchanged.
                int pinned;
                asm volatile("lop3.b32 %0, %1, %2, %2, 0xf0;" : "=r"(pinned) : "r"(nt), "r"(pin));
                nt = pinned;
            }
            uint32_t lo0, hi0, lo1, hi1;
            const uint32_t* t0 = ARBI_NMAJOR_SB ? (sBp + (nt * KT16 + 2 * kk) * TILE_WORDS)
                                                : (sBp + ((2 * kk) * NT16 + nt) * TILE_WORDS);
            const uint32_t* t1 = ARBI_NMAJOR_SB ? (sBp + (nt * KT16 + 2 * kk + 1) * TILE_WORDS)
                                                : (sBp + ((2 * kk + 1) * NT16 + nt) * TILE_WORDS);
            dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP, DIET, IDV2, IDENT_SPREAD>(
                t0, lane, lo0, hi0, sGrid);
            dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP, DIET, IDV2, IDENT_SPREAD>(
                t1, lane, lo1, hi1, sGrid);
            dst[kk][nn][0][0] = lo0;
            dst[kk][nn][0][1] = lo1;
            dst[kk][nn][1][0] = hi0;
            dst[kk][nn][1][1] = hi1;
        }
    };
    if constexpr (BAHEAD != 0)
    {
        // The first tile's fragments are decoded before the loop, so every
        // iteration below finds its own B already in registers.
        CP_WAIT(0);
        __syncthreads();
        if (k_lo < k_hi)
        {
            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk) decode_kstep(sB(0), kk, bfk2[0], 0u);
        }
    }

    // ---- THE MIN CORRECTION INSIDE THE MAINLOOP (MIN2_MODE 6) ----------
    //
    // The prologue form contracts every chunk of the correction before the
    // first k-tile, in a phase of its own: one resident block, a barrier per
    // chunk, and a dependent chain of row-sum reads, scale multiplies and HMMAs
    // with no IMMA work beside it, so its share of the kernel is far above its
    // share of the arithmetic. Here a chunk of ZK groups is spread over the
    // IL_KT k-tiles it spans, and it never waits on global memory in a k-tile
    // head -- the first in-loop spelling read the sub-min, `dmin` and the
    // activation scales with plain loads there, so every fourth tile the whole
    // block sat out a global round trip before its walk and the arm lost to
    // the prologue it replaced. ncu put that on long-scoreboard stalls, not on
    // the shared carveout (the same 100 KB in both) nor on spill traffic.
    //
    //   tile 0  issues copies only: the row sums, the raw sub-min rows and the
    //           two super-blocks' `dmin` ride the tile's own `cp.async` group,
    //           and the chunk's first activation-group scale -- which the
    //           mainloop's staged row holds only during this tile -- is kept;
    //   tile 1  expands `z` from the landed rows and scales the row sums of the
    //           first two activation groups;
    //   tile 2  scales the third group's from its staged row;
    //   tile 3  scales the fourth's, and its walk contracts the chunk, an
    //           m-tile at a time and before that m-tile's fold, into the same
    //           accumulators. (After the fold measured slower, and so did
    //           contracting every m-tile in the head.)
    //
    // The values are the prologue's -- the same fp16 row sums under the same
    // two multiplies, the same expanded `z`, the same HMMA -- and only the point
    // at which each chunk enters the fp32 total moves.
    //
    // Its buffers sit past the mainloop's staging (`arbi_i8_il_smem`), because
    // unlike the prologue's they are live while that staging is. The row sums
    // are XOR-swizzled by 16-byte half-row on bit 2 of the row, so the
    // contraction's A-fragment reads -- eight rows at a 32-byte stride -- do not
    // pair up on banks; a padded row does not fit the shared budget.
    static_assert(!MIN2_INLOOP
                      || (WMIN2 && WMIN2_U8 && GROUP_SCALE && MSERIAL && STAGES == 2
                          && !STREAM_K && BAHEAD == 0 && !MIN2_TAIL && WGROUP_W == 32
                          && TILE_K == 128 && WG_PER_AGROUP >= 2 && MIN2_ZUP > 0),
                  "the in-loop correction is written for the narrowed 32-wide plane "
                  "on the two-stage single-bank walk, four k-tiles to a chunk");
    constexpr int IL_KT = MIN2_INLOOP ? ZK * WGROUP_W / TILE_K : 1;
    constexpr int IL_ZS = ZK + 2;
    static_assert(!MIN2_INLOOP || (!SPAIR && SGPT == 1 && STAGE_SCALE
                                   && IL_KT * WG_PER_AGROUP == ZK && IL_KT == 4
                                   && TILE_N % 64 == 0 && TILE_M % THREADS == 0),
                  "the in-loop correction reads each activation group's scale from the "
                  "mainloop's own staged row, one group per k-tile");
    constexpr size_t IL_OFF =
        (size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4
        + (size_t) STAGES * S_FLOATS * 4 + (size_t) STAGES * W_HALF * 2
        + (size_t) STAGES * W_BYTES + (size_t) STAGES * M_BYTES
        + (size_t) STAGES * R_FLOATS * 4 + (size_t) GRID_WORDS * 4;
    //: the scaled row sums [TILE_M][ZK], the expanded `z` [TILE_N][IL_ZS], the
    //: kept activation-group scale [TILE_M], the raw sub-min rows [ZK][3N/4 of
    //: the tile] and the two `dmin` rows [2][TILE_N].
    half* sIs = (half*) (smem_raw + IL_OFF);
    half* sIz = sIs + (size_t) TILE_M * ZK;
    float* sIa = (float*) (sIz + (size_t) TILE_N * IL_ZS);
    uint8_t* sIg = (uint8_t*) (sIa + TILE_M);
    half* sId = (half*) (sIg + (size_t) ZK * TILE_N * 6 / 8);
    auto il_at = [&](int row, int half_row) -> int {
        return row * ZK + ((half_row ^ ((row >> 2) & 1)) << 3);
    };
    auto il_stage = [&](int c, int cur_stage) {
        if constexpr (MIN2_INLOOP)
        {
            const int ng = K / WG_TOTAL_DIV;
            const int c0 = c * ZK;
            constexpr int SCH = TILE_M * ZK / 8;
            static_assert(SCH % THREADS == 0, "whole row-sum chunks per thread");
            #pragma unroll
            for (int i = 0; i < SCH / THREADS; ++i)
            {
                const int q = t + i * THREADS;
                const int r = q >> 1, rem = q & 1;
                cp_async16(sIs + il_at(r, rem),
                           a_rsum16 + (size_t) (block_m + r) * ng + c0 + rem * 8);
            }
            //: the split six-bit plane's group row is N/2 bytes of low nibbles
            //: then N/4 of high bits (`pack_six_bit_split`); the tile's share of
            //: each is TILE_N/2 and TILE_N/4 bytes.
            constexpr int GPB = WD_W / WGROUP_W;
            const size_t _mrow = (size_t) N * 6 / 8;
            constexpr int LO = TILE_N / 32, HI = TILE_N / 64, GR = LO + HI;
            constexpr int DCH = TILE_N / 8;
            static_assert(ZK * GR + 2 * DCH <= THREADS, "one copy per thread");
            if (t < ZK * GR)
            {
                const int g = t / GR, r = t - g * GR;
                const size_t src = (size_t) (c0 + g) * _mrow
                                   + (r < LO ? (size_t) (block_n / 2 + r * 16)
                                             : (size_t) (N / 2 + block_n / 4 + (r - LO) * 16));
                cp_async16(sIg + (size_t) t * 16, w_gm + src);
            }
            else if (t < ZK * GR + 2 * DCH)
            {
                const int q = t - ZK * GR;
                const int sb = q / DCH, r = q - sb * DCH;
                cp_async16(sId + (size_t) q * 8,
                           w_dmin + (size_t) (c0 / GPB + sb) * N + block_n + r * 8);
            }
            #pragma unroll
            for (int i = 0; i < TILE_M / THREADS; ++i)
                sIa[t + i * THREADS] = sS(cur_stage)[t + i * THREADS];
        }
    };
    //: activation groups [AG0, AG1) of the landed chunk: the undo of the
    //: plane's pre-scale, then the group's scale -- the prologue's two
    //: `__hmul2`s on its A fragment, applied to the same pairs.
    auto il_scale = [&](auto ag0c, auto ag1c, int cur_stage) {
        constexpr int AG0 = decltype(ag0c)::value, AG1 = decltype(ag1c)::value;
        constexpr int CPA = WG_PER_AGROUP / 2;
        constexpr int NP = (AG1 - AG0) * CPA;
        static_assert((TILE_M * NP) % THREADS == 0 && (NP & (NP - 1)) == 0,
                      "whole, power-of-two pair counts per row");
        const half2 sc = __float2half2_rn(1.0f / (float) (1 << MIN2_ZUP));
        #pragma unroll
        for (int i = 0; i < TILE_M * NP / THREADS; ++i)
        {
            const int q = t + i * THREADS;
            const int row = q / NP, pi = q % NP;
            const int kp = 2 * (AG0 * CPA + pi);
            const int ag = AG0 + pi / CPA;
            half2* e = (half2*) (sIs + il_at(row, kp >> 3) + (kp & 7));
            const float s = (AG0 == 0 && ag == 0) ? sIa[row] : sS(cur_stage)[row];
            *e = __hmul2(__hmul2(*e, sc), __float2half2_rn(s));
        }
    };
    auto il_tile = [&](int j, int cur_stage) {
        if constexpr (MIN2_INLOOP)
        {
            if (j == 1)
            {
                //: `z = -(sub_min * dmin) * 2^MIN2_ZUP`, exactly as the
                //: prologue's narrowed branch builds it, from the landed rows.
                constexpr int GPB = WD_W / WGROUP_W;
                constexpr int ROW = TILE_N * 6 / 8;
                const half _zn = __float2half(-(float) (1 << MIN2_ZUP));
                constexpr int CQ = TILE_N / 4;
                constexpr int PG = ZK / 2;
                static_assert((CQ * PG) % THREADS == 0, "whole z quads per thread");
                #pragma unroll
                for (int i = 0; i < CQ * PG / THREADS; ++i)
                {
                    const int u = t + i * THREADS;
                    const int cq = u % CQ, g0 = 2 * (u / CQ);
                    const half* dm = sId + (g0 < GPB ? 0 : TILE_N) + 4 * cq;
                    const half2 _da = *((const half2*) dm);
                    const half2 _db = *((const half2*) (dm + 2));
                    half _dv[4];
                    _dv[0] = __hmul(__low2half(_da), _zn);
                    _dv[1] = __hmul(__high2half(_da), _zn);
                    _dv[2] = __hmul(__low2half(_db), _zn);
                    _dv[3] = __hmul(__high2half(_db), _zn);
                    const uint8_t* r0 = sIg + (size_t) g0 * ROW;
                    const unsigned _l0 = *((const uint16_t*) (r0 + 2 * cq));
                    const unsigned _l1 = *((const uint16_t*) (r0 + ROW + 2 * cq));
                    const unsigned _h0 = r0[TILE_N / 2 + cq];
                    const unsigned _h1 = r0[ROW + TILE_N / 2 + cq];
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj)
                    {
                        const unsigned _s0 =
                            ((_l0 >> (4 * jj)) & 0xFu) | (((_h0 >> (2 * jj)) & 0x3u) << 4);
                        const unsigned _s1 =
                            ((_l1 >> (4 * jj)) & 0xFu) | (((_h1 >> (2 * jj)) & 0x3u) << 4);
                        half2 _v;
                        _v.x = __hmul(__ushort2half_rn((unsigned short) _s0), _dv[jj]);
                        _v.y = __hmul(__ushort2half_rn((unsigned short) _s1), _dv[jj]);
                        *((half2*) (sIz + (size_t) (4 * cq + jj) * IL_ZS + g0)) = _v;
                    }
                }
                il_scale(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{},
                         cur_stage);
            }
            else if (j == 2)
                il_scale(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{},
                         cur_stage);
            else if (j == 3)
            {
                il_scale(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{},
                         cur_stage);
                //: read by this tile's own contraction
                __syncthreads();
            }
        }
    };
    //: m-tile `mm`'s share of the chunk. Offsets are formed here rather than
    //: hoisted: the walk is register-bound, and a hoisted offset is live
    //: across all of it.
    auto il_contract = [&](int mm) {
        const int row = warp_m * WM + mm * 16 + grp;
        const uint32_t a0 = *((const uint32_t*) (sIs + il_at(row, 0) + 2 * tid));
        const uint32_t a1 = *((const uint32_t*) (sIs + il_at(row + 8, 0) + 2 * tid));
        const uint32_t a2 = *((const uint32_t*) (sIs + il_at(row, 1) + 2 * tid));
        const uint32_t a3 = *((const uint32_t*) (sIs + il_at(row + 8, 1) + 2 * tid));
        #pragma unroll
        for (int nn = 0; nn < WNT; ++nn)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const half* zp = sIz + (warp_n * WN + nn * 16 + h * 8 + grp) * IL_ZS + 2 * tid;
                mma_m16n8k16_f16(facc[mm][nn][h][0], facc[mm][nn][h][1], facc[mm][nn][h][2],
                                 facc[mm][nn][h][3], a0, a1, a2, a3,
                                 *((const uint32_t*) zp), *((const uint32_t*) (zp + 8)));
            }
    };
    auto ktile = [&](int it, auto parity) {
        //: which fragment bank this tile reads (BAHEAD only); compile-time.
        //: -1 is the un-unrolled loop of the null form, whose stage index stays
        //: the runtime expression it always was, so its code is unchanged.
        constexpr int P = decltype(parity)::value;
        constexpr int PB = P < 0 ? 0 : P;
        CP_WAIT(STAGES - 2);
        __syncthreads();

        int nxt = it + STAGES - 1;
        if (nxt < k_hi)
        {
            //: compile-time at two stages: the pair the loop is unrolled by IS the
            //: stage parity, so the buffer offsets fold into the addressing.
            const int _ns = (STAGES == 2 && P >= 0) ? (P ^ 1) : (nxt - k_lo) % STAGES;
            load_A(_ns, nxt);
            if constexpr (BAHEAD == 0) load_B(_ns, nxt);
            load_S(_ns, nxt);
            load_W(_ns, nxt);
        }
        if constexpr (BAHEAD != 0)
        {
            //: B(it+2) lands in the slot B(it) came from: decoded during the
            //: previous tile's walk by every warp, all of which have passed
            //: the barrier above.
            if (it + 2 < k_hi) load_B((STAGES == 2 && P >= 0) ? P : (it - k_lo) % STAGES, it + 2);
        }
        if constexpr (MIN2_INLOOP)
            if (it % IL_KT == 0)
                il_stage(it / IL_KT, (STAGES == 2 && P >= 0) ? P : (it - k_lo) % STAGES);
        CP_COMMIT();
        if constexpr (MIN2_INLOOP)
            il_tile(it % IL_KT, (STAGES == 2 && P >= 0) ? P : (it - k_lo) % STAGES);

        const int cur = (STAGES == 2 && P >= 0) ? P : (it - k_lo) % STAGES;
        //: the B slot of tile it+1 under decode-ahead.
        const int nxtb = (STAGES == 2 && P >= 0) ? (P ^ 1) : (it + 1 - k_lo) % STAGES;
        const bool have_next = BAHEAD != 0 && (it + 1 < k_hi);

        // One k-step, split into STAGE (the SMEM reads and the decode that
        // produce the fragments) and ISSUE (the MMAs that consume them), so
        // DBUF can put a stage and an issue for different k in flight
        // together.  DBUF=false emits stage(kk) immediately followed by
        // issue(kk) -- byte for byte the single-buffered order -- and is the
        // null control for this lever.
        auto stage_k = [&](int kk, uint32_t (&bf)[WNT][2][2], uint32_t (&af)[WMT][4]) {
            #pragma unroll
            for (int nn = 0; nn < WNT; ++nn)
            {
                int nt = warp_n * WNT + nn;
                uint32_t lo0, hi0, lo1, hi1;
                const uint32_t* t0 = ARBI_NMAJOR_SB ? (sB(cur) + (nt * KT16 + 2 * kk) * TILE_WORDS)
                                                    : (sB(cur) + ((2 * kk) * NT16 + nt) * TILE_WORDS);
                const uint32_t* t1 = ARBI_NMAJOR_SB ? (sB(cur) + (nt * KT16 + 2 * kk + 1) * TILE_WORDS)
                                                    : (sB(cur) + ((2 * kk + 1) * NT16 + nt) * TILE_WORDS);
                dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP>(
                    t0, lane, lo0, hi0, sGrid);
                dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP>(
                    t1, lane, lo1, hi1, sGrid);
                bf[nn][0][0] = lo0;  // mma n-tile 0 (cols 0..7 of the exl3 tile)
                bf[nn][0][1] = lo1;
                bf[nn][1][0] = hi0;  // mma n-tile 1 (cols 8..15)
                bf[nn][1][1] = hi1;
            }
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
            {
                int mt = warp_m * WMT + mm;
                int4 v = *((const int4*) (sA(cur) + ((size_t) (mt * KT32 + kk) * 32 + lane) * 16));
                af[mm][0] = (uint32_t) v.x;
                af[mm][1] = (uint32_t) v.y;
                af[mm][2] = (uint32_t) v.z;
                af[mm][3] = (uint32_t) v.w;
            }
        };
        auto issue_k = [&](uint32_t (&bf)[WNT][2][2], uint32_t (&af)[WMT][4]) {
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        mma_m16n8k32(acc[mm][nn][h][0], acc[mm][nn][h][1],
                                     acc[mm][nn][h][2], acc[mm][nn][h][3], af[mm][0],
                                     af[mm][1], af[mm][2], af[mm][3], bf[nn][h][0],
                                     bf[nn][h][1]);
        };
        //: SPLIT: both planes of both operands for one k-step (hi into the
        //: arrays `issue_k` reads, lo beside them).
        auto stage_split_k = [&](int kk, uint32_t (&bf)[WNT][2][2], uint32_t (&bfl)[WNT][2][2],
                                 uint32_t (&af)[WMT][4], uint32_t (&afl)[WMT][4]) {
          // A lambda body is instantiated with its enclosing template whether
          // or not it is called, and the split decode exists for the trellis
          // codebooks alone.
          if constexpr (SPLIT)
          {
            #pragma unroll
            for (int nn = 0; nn < WNT; ++nn)
            {
                int nt = warp_n * WNT + nn;
                uint32_t h0, h1, l0, l1;
                dq8_i8_split<BITS, CB, SHFL_NB>(sB(cur) + ((2 * kk) * NT16 + nt) * TILE_WORDS,
                                                lane, bf[nn][0][0], bf[nn][1][0], bfl[nn][0][0],
                                                bfl[nn][1][0]);
                dq8_i8_split<BITS, CB, SHFL_NB>(sB(cur) + ((2 * kk + 1) * NT16 + nt) * TILE_WORDS,
                                                lane, h0, h1, l0, l1);
                bf[nn][0][1] = h0;
                bf[nn][1][1] = h1;
                bfl[nn][0][1] = l0;
                bfl[nn][1][1] = l1;
            }
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
            {
                int mt = warp_m * WMT + mm;
                const size_t o = ((size_t) (mt * KT32 + kk) * 32 + lane) * 16;
                int4 v = *((const int4*) (sA(cur) + o));
                af[mm][0] = (uint32_t) v.x;
                af[mm][1] = (uint32_t) v.y;
                af[mm][2] = (uint32_t) v.z;
                af[mm][3] = (uint32_t) v.w;
                if constexpr (SPLIT_A)
                {
                    int4 w = *((const int4*) (sA(cur) + A_BYTES + o));
                    afl[mm][0] = (uint32_t) w.x;
                    afl[mm][1] = (uint32_t) w.y;
                    afl[mm][2] = (uint32_t) w.z;
                    afl[mm][3] = (uint32_t) w.w;
                }
            }
          }
        };
        auto issue_split_k = [&](uint32_t (&bf)[WNT][2][2], uint32_t (&bfl)[WNT][2][2],
                                 uint32_t (&af)[WMT][4], uint32_t (&afl)[WMT][4]) {
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        mma_m16n8k32(acc1[mm][nn][h][0], acc1[mm][nn][h][1],
                                     acc1[mm][nn][h][2], acc1[mm][nn][h][3], af[mm][0],
                                     af[mm][1], af[mm][2], af[mm][3], bfl[nn][h][0],
                                     bfl[nn][h][1]);
                        if constexpr (SPLIT_A)
                            mma_m16n8k32(acc1[mm][nn][h][0], acc1[mm][nn][h][1],
                                         acc1[mm][nn][h][2], acc1[mm][nn][h][3], afl[mm][0],
                                         afl[mm][1], afl[mm][2], afl[mm][3], bf[nn][h][0],
                                         bf[nn][h][1]);
                    }
        };

        if constexpr (MSERIAL)
        {
            // ---- ONE BANK: the k-tile's B held, the m-tiles walked --------
            //
            // FOUR FACES OF ONE CHOICE, so nobody re-proposes three of them:
            //
            //     single bank <=> m-outer <=> whole-k-tile bfk <=> a decode
            //     burst with the tensor pipe idle in front of it.
            //
            // Every m-tile below reads EVERY bfk[kk], so a decode call's value
            // is live across the whole m-walk and cannot be retired after the
            // MMAs that first consume it.  That is why bfk holds the whole
            // k-tile rather than a rolling window, and it is why the decode
            // runs as one burst ahead of the MMAs rather than interleaved with
            // them -- ptxas interleaves everything it is allowed to, and the
            // burst is a dependency, not a missed schedule.
            //
            // So overlapping the decode with the MMAs means issuing the MMAs
            // that consume one decode call together, which means k-outer,
            // which makes every m-tile's int32 partial live at once -- the
            // second bank.  Decode-ahead (DBUF), double-buffering bfk, and a
            // one-call-deep modulo schedule all reduce to that same trade;
            // none of them is a cheap corner of it.  #2058 measured the price
            // and declined it.
            //
            // A per-group scale is a per-(row, n, group) multiply, and the
            // two-bank drain (ACC_MODE 1) pays for it in REGISTERS: a second
            // 128-register bank on the 1x4 tile, which halves the blocks per
            // SM.  The register cost is not the multiply's -- it is that the
            // whole int32 bank is live at the moment the fold happens.
            //
            // Walking the m-tiles instead makes only ONE m-tile's partial live
            // at a time: 16 registers, contracted over every k-step of the
            // k-tile and folded into the running total before the next m-tile
            // begins.  The B fragments have to be held for the whole k-tile
            // then (KT32 * WNT * 4 words), and each m-tile's A fragments are
            // re-read from shared memory per k-step exactly as before, so the
            // decode is still done ONCE per k-tile per warp -- the tall warp
            // tile keeps its amortisation.  The partial starts from the bias
            // pattern through the mma's own C operand rather than a clearing
            // pass, and the fold is one FADD (bias off) and one FFMA per
            // accumulator per group.
            //
            // Without GROUP_SCALE the fold is an integer add into the int32
            // total, which is bit-identical to the unwalked mainloop: that
            // instantiation is the null control for the walk itself.
            uint32_t bfk0[KT32][WNT][2][2];
            //: BAHEAD reads the bank the previous tile (or the prologue) filled;
            //: the null form decodes into a tile-local bank here, as before.
            uint32_t (&bfk)[KT32][WNT][2][2] = BAHEAD != 0 ? bfk2[PB] : bfk0;
            if constexpr (BAHEAD == 0)
            {
                #pragma unroll
                for (int kk = 0; kk < KT32; ++kk) decode_kstep(sB(cur), kk, bfk, 0u);
            }
            else if constexpr (BAHEAD == 1)
            {
                if (have_next)
                {
                    #pragma unroll
                    for (int kk = 0; kk < KT32; ++kk) decode_kstep(sB(nxtb), kk, bfk2[PB ^ 1], 0u);
                }
            }
            //: BAHEAD == 2 decodes inside the m-walk below, one k-step per
            //: WMT/KT32 m-tiles, pinned behind that m-tile's first MMA.
            constexpr int BA_STRIDE = (WMT >= KT32) ? WMT / KT32 : 1;
            auto decode_ahead_at = [&](int mm, uint32_t pin) {
                if constexpr (BAHEAD == 2)
                {
                    if (have_next && (mm % BA_STRIDE) == BA_STRIDE - 1 && mm / BA_STRIDE < KT32)
                        decode_kstep(sB(nxtb), mm / BA_STRIDE, bfk2[PB ^ 1], pin);
                }
            };
            if constexpr (WGROUP)
            {
                // ---- THE WEIGHT GROUP, FOLDED INSIDE THE SAME WALK --------
                //
                // The assert that used to bar a group narrower than the k-tile
                // here said MSERIAL "folds once per k-tile".  What MSERIAL
                // actually requires is that only ONE m-tile's int32 partial be
                // live, which the m-outer walk gives whatever the fold's
                // period is: folding four times inside a 128-wide k-tile costs
                // FFMAs and not registers, because the temporary is the same
                // temporary.  The period is a compile-time predicate on the
                // unrolled k-step, so nothing about the bank changes.
                //
                // The scales are read ONCE per k-tile, before the m-walk: a
                // per-column multiplier is the same for every m-tile, which is
                // the property the per-ROW scale does not have.  They are read
                // as float2 because the two columns an accumulator pair spans
                // are adjacent (`2*tid` and `2*tid+1`).
                float2 ws[WGPT][WNT][2];
                float2 wmn[WGPT][WNT][2];
                int32_t iq[WGPT][WNT][2][2];
                float2 wd[WNT][2];
                if constexpr (WD)
                {
                    //: one fp16 PAIR per (n-tile, half): the two columns an
                    //: accumulator pair spans are adjacent, so this is a single
                    //: four-byte read, and the whole block reads TILE_N halfs
                    //: per k-tile out of an 8 KB weight tile.  Issued here,
                    //: before the m-walk, and consumed at its drains.
                    const half* dp =
                        w_d + (size_t) (it / WD_TILES) * N + block_n;
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            wd[nn][h] = __half22float2(*(
                                (const half2*) (dp + warp_n * WN + nn * 16 + h * 8
                                                + 2 * tid)));
                            // The type's own fractional sub-scale constant
                            // (IQ2_XXS/XS/S, IQ1_M) -- 1.0f and optimised away
                            // for every other codebook. See gguf_grid_wscale's
                            // own comment for why this lives here and not in
                            // the stored `d`.
                            if constexpr (gguf_grid_wscale<CB>::value != 1.0f)
                            {
                                wd[nn][h].x *= gguf_grid_wscale<CB>::value;
                                wd[nn][h].y *= gguf_grid_wscale<CB>::value;
                            }
                        }
                }
                #pragma unroll
                for (int g = 0; g < WGPT; ++g)
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            //: the EVEN column of the pair; its odd partner is
                            //: the next nibble, byte or 2-bit field over.
                            const int col = warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                            const int off = g * WQ_ROW + col;
                            if constexpr (WIFOLD)
                            {
                                // THE FIELD, AT THE PLANE'S OWN WIDTH, then
                                // its form. SIGNED OR NOT IS THE TYPE'S
                                // PROPERTY, not the plane's: the bytes are
                                // identical either way. Q3_K and IQ4_XS carry
                                // a sub-scale in [-32, 31] and Q6_K one in
                                // [-128, 127], so reading those unsigned turns
                                // every negative group into a large positive
                                // multiplier -- plausible, wrong weights with
                                // nothing to disagree about. The arm DECLARES
                                // which it is, and the same for the odd form.
                                uint32_t f0, f1;
                                if constexpr (WQB == 8)
                                {
                                    const uint32_t b =
                                        *((const unsigned short*) (sWq(cur) + off));
                                    f0 = b & 0xffu;
                                    f1 = b >> 8;
                                }
                                else if constexpr (WQB == 4)
                                {
                                    const uint32_t b = sWq(cur)[g * WQ_ROW + (col >> 1)];
                                    f0 = b & 0xfu;
                                    f1 = b >> 4;
                                }
                                else
                                {
                                    const uint8_t* row = sWq(cur) + g * WQ_ROW;
                                    const uint32_t lo = row[col >> 1];
                                    const uint32_t hi =
                                        row[TILE_N / 2 + (col >> 2)] >> (2 * (col & 3));
                                    f0 = (lo & 0xfu) | ((hi & 0x3u) << 4);
                                    f1 = (lo >> 4) | (((hi >> 2) & 0x3u) << 4);
                                }
                                if constexpr (WQ_FORM == 1 && WQB == 8)
                                {
                                    // THE SIGNED FORM IS GGML'S OWN AT EACH WIDTH,
                                    // and the widths differ: at eight bits the
                                    // field is the int8 the block stores (Q6_K),
                                    // read as two's complement; `f - 128` is off
                                    // by 128 on every group. The skinny GEMM Loader's
                                    // `sub_scale_at` reads it the same way.
                                    iq[g][nn][h][0] = (int32_t) (int8_t) f0;
                                    iq[g][nn][h][1] = (int32_t) (int8_t) f1;
                                }
                                else if constexpr (WQ_FORM == 1)
                                {
                                    // Six bits: offset binary, `sc - 32`.
                                    iq[g][nn][h][0] = (int32_t) f0 - (1 << (WQB - 1));
                                    iq[g][nn][h][1] = (int32_t) f1 - (1 << (WQB - 1));
                                }
                                else if constexpr (WQ_FORM == 2)
                                {
                                    iq[g][nn][h][0] = 2 * (int32_t) f0 + 1;
                                    iq[g][nn][h][1] = 2 * (int32_t) f1 + 1;
                                }
                                else
                                {
                                    iq[g][nn][h][0] = (int32_t) f0;
                                    iq[g][nn][h][1] = (int32_t) f1;
                                }
                            }
                            else if constexpr (WU8)
                            {
                                const uint32_t b =
                                    *((const unsigned short*) (sWq(cur) + off));
                                ws[g][nn][h].x =
                                    __uint_as_float(I2F_BIAS_BITS + (b & 0xffu)) - I2F_BIAS;
                                ws[g][nn][h].y =
                                    __uint_as_float(I2F_BIAS_BITS + (b >> 8)) - I2F_BIAS;
                                if constexpr (WMIN)
                                {
                                    const uint32_t q =
                                        *((const unsigned short*) (sWm(cur) + off));
                                    wmn[g][nn][h].x =
                                        __uint_as_float(I2F_BIAS_BITS + (q & 0xffu)) - I2F_BIAS;
                                    wmn[g][nn][h].y =
                                        __uint_as_float(I2F_BIAS_BITS + (q >> 8)) - I2F_BIAS;
                                }
                            }
                            else
                            {
                                //: ONE `cvt.f32.f16x2` in place of four bytes of
                                //: shared-memory read.  Exact: the plane holds
                                //: fp16 values and every fp16 has an fp32 with
                                //: the same value, so the widening is the
                                //: identity on the numbers.  The fp16 plane's
                                //: row is TILE_N halfs, not WQ_ROW bytes: `off`
                                //: is the integer plane's stride and lands on
                                //: the wrong group from g = 1 on.
                                ws[g][nn][h] = __half22float2(
                                    *((const half2*) (sW(cur) + g * TILE_N + col)));
                            }
                        }
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                {
                    const int mt = warp_m * WMT + mm;
                    // Live with an activation group as well: the weight fold
                    // lands in an fp32 k-tile partial and the row scale is
                    // spent on it once, so the per-(row, group) read stays at
                    // its k-tile period instead of picking up the weight
                    // group's.
                    float fp[WNT][2][4];
                    if constexpr (GROUP_SCALE && !GS_PER_WG)
                    {
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int x = 0; x < 4; ++x) fp[nn][h][x] = 0.0f;
                    }
                    int32_t iacc[WNT][2][4];
                    if constexpr (WGROUP_W == 16)
                    {
                        // ---- HALF-WIDTH k-STEPS -------------------------
                        //
                        // `int4 v` holds one k-step's A fragment as
                        // (a0,a1,a2,a3); {a0,a1} is k 0..15 and {a2,a3} is
                        // k 16..31, which is precisely the k=16 shape's A.
                        // The decode already puts exl3 k-tile 2t in bfk[..][0]
                        // and 2t+1 in bfk[..][1], so the B halves are in place
                        // too. Nothing is restaged; there are simply two folds
                        // per k-step instead of one.
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int x = 0; x < 4; ++x) iacc[nn][h][x] = 0;
                        #pragma unroll
                        for (int kk = 0; kk < KT32; ++kk)
                        {
                            int4 v = *((const int4*) (sA(cur)
                                                      + ((size_t) (mt * KT32 + kk) * 32
                                                         + lane) * 16));
                            #pragma unroll
                            for (int hf = 0; hf < 2; ++hf)
                            {
                                const int g = kk * 2 + hf;
                                const uint32_t af0 =
                                    hf ? (uint32_t) v.z : (uint32_t) v.x;
                                const uint32_t af1 =
                                    hf ? (uint32_t) v.w : (uint32_t) v.y;
                                uint32_t tacc[WNT][2][4];
                                #pragma unroll
                                for (int nn = 0; nn < WNT; ++nn)
                                    #pragma unroll
                                    for (int h = 0; h < 2; ++h)
                                        mma_m16n8k16_s8_c(tacc[nn][h][0], tacc[nn][h][1],
                                                          tacc[nn][h][2], tacc[nn][h][3],
                                                          af0, af1, bfk[kk][nn][h][hf],
                                                          0u);
                                #pragma unroll
                                for (int nn = 0; nn < WNT; ++nn)
                                    #pragma unroll
                                    for (int h = 0; h < 2; ++h)
                                    {
                                        const int q0 = iq[g][nn][h][0];
                                        const int q1 = iq[g][nn][h][1];
                                        #pragma unroll
                                        for (int r = 0; r < 2; ++r)
                                        {
                                            iacc[nn][h][2 * r] +=
                                                q0 * (int32_t) tacc[nn][h][2 * r];
                                            iacc[nn][h][2 * r + 1] +=
                                                q1 * (int32_t) tacc[nn][h][2 * r + 1];
                                        }
                                    }
                            }
                        }
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                {
                                    //: index parity is the COLUMN -- the fold
                                    //: paired even with the sub-scale of column
                                    //: 2*tid and odd with 2*tid+1, so `d` pairs
                                    //: the same way or it scales the wrong one.
                                    float v0 = (float) iacc[nn][h][2 * r];
                                    float v1 = (float) iacc[nn][h][2 * r + 1];
                                    if constexpr (WD)
                                    {
                                        v0 *= wd[nn][h].x;
                                        v1 *= wd[nn][h].y;
                                    }
                                    if constexpr (GROUP_SCALE)
                                    {
                                        //: into the k-tile partial, which the
                                        //: row scale is spent on below -- the
                                        //: same place the fp32 path lands.
                                        fp[nn][h][2 * r] += v0;
                                        fp[nn][h][2 * r + 1] += v1;
                                    }
                                    else
                                    {
                                        facc[mm][nn][h][2 * r] += v0;
                                        facc[mm][nn][h][2 * r + 1] += v1;
                                    }
                                }
                    }
                    else if constexpr (WIFOLD)
                    {
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int x = 0; x < 4; ++x) iacc[nn][h][x] = 0;
                    }
                    #pragma unroll
                    for (int g = 0; WGROUP_W != 16 && g < WGPT; ++g)
                    {
                        //: the row sum this group owes each of the lane's two
                        //: accumulator rows; it does not vary with n.
                        float rs[2];
                        if constexpr (WMIN)
                        {
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                rs[r] = sR(cur)[g * TILE_M + warp_m * WM + mm * 16
                                                + grp + 8 * r];
                        }
                        //: the row scale for THIS group, from the same k-major
                        //: stage and at the same index arithmetic as the row
                        //: sums above -- the two planes have the same shape.
                        float asc[2];
                        if constexpr (GS_PER_WG)
                        {
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                asc[r] = sS(cur)[g * TILE_M + warp_m * WM + mm * 16
                                                 + grp + 8 * r];
                        }
                        uint32_t tacc[WNT][2][4];
                        #pragma unroll
                        for (int q = 0; q < WKK; ++q)
                        {
                            const int kk = g * WKK + q;
                            int4 v = *((const int4*) (sA(cur)
                                                      + ((size_t) (mt * KT32 + kk) * 32
                                                         + lane) * 16));
                            const uint32_t a0 = (uint32_t) v.x, a1 = (uint32_t) v.y;
                            const uint32_t a2 = (uint32_t) v.z, a3 = (uint32_t) v.w;
                            #pragma unroll
                            for (int nn = 0; nn < WNT; ++nn)
                                #pragma unroll
                                for (int h = 0; h < 2; ++h)
                                {
                                    if (q == 0)
                                        mma_m16n8k32_c(tacc[nn][h][0], tacc[nn][h][1],
                                                       tacc[nn][h][2], tacc[nn][h][3],
                                                       a0, a1, a2, a3,
                                                       bfk[kk][nn][h][0],
                                                       bfk[kk][nn][h][1], ACC_ZERO);
                                    else
                                        mma_m16n8k32(tacc[nn][h][0], tacc[nn][h][1],
                                                     tacc[nn][h][2], tacc[nn][h][3],
                                                     a0, a1, a2, a3, bfk[kk][nn][h][0],
                                                     bfk[kk][nn][h][1]);
                                }
                        }
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                if constexpr (WIFOLD)
                                {
                                    const int q0 = iq[g][nn][h][0], q1 = iq[g][nn][h][1];
                                    if constexpr (GS_PER_WG)
                                    {
                                        // THE INTEGER FOLD ENDS AT THE GROUP,
                                        // and that is the price of the narrower
                                        // activation group rather than an
                                        // oversight. The fold combines a
                                        // k-tile's groups in int32 because one
                                        // float scale covers all of them; a
                                        // scale that changes per group has to
                                        // be spent before they are added, so
                                        // each group converts its own product.
                                        // The register cost is nil -- the same
                                        // temporary, one m-tile live -- and the
                                        // cost is the conversion count, which
                                        // `sass_opcode_census.py` reports.
                                        #pragma unroll
                                        for (int r = 0; r < 2; ++r)
                                        {
                                            float v0 =
                                                (float) (q0 * (int32_t) tacc[nn][h][2 * r]);
                                            float v1 =
                                                (float) (q1
                                                         * (int32_t) tacc[nn][h][2 * r + 1]);
                                            if constexpr (WD)
                                            {
                                                v0 *= wd[nn][h].x;
                                                v1 *= wd[nn][h].y;
                                            }
                                            const float sr = asc[r];
                                            facc[mm][nn][h][2 * r] += v0 * sr;
                                            facc[mm][nn][h][2 * r + 1] += v1 * sr;
                                        }
                                    }
                                    else
                                    {
                                        #pragma unroll
                                        for (int r = 0; r < 2; ++r)
                                        {
                                            iacc[nn][h][2 * r] +=
                                                q0 * (int32_t) tacc[nn][h][2 * r];
                                            iacc[nn][h][2 * r + 1] +=
                                                q1 * (int32_t) tacc[nn][h][2 * r + 1];
                                        }
                                    }
                                    continue;
                                }
                                const float2 s2 = ws[g][nn][h];
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                {
                                    auto as_float = [&](uint32_t a) -> float {
                                        if constexpr (WG_I2FP)
                                            return (float) (int32_t) a;
                                        else
                                            return __uint_as_float(a) - I2F_BIAS;
                                    };
                                    float v0 = as_float(tacc[nn][h][2 * r]) * s2.x;
                                    float v1 = as_float(tacc[nn][h][2 * r + 1]) * s2.y;
                                    if constexpr (WMIN)
                                    {
                                        v0 -= wmn[g][nn][h].x * rs[r];
                                        v1 -= wmn[g][nn][h].y * rs[r];
                                    }
                                    if constexpr (GS_PER_WG)
                                    {
                                        facc[mm][nn][h][2 * r] += v0 * asc[r];
                                        facc[mm][nn][h][2 * r + 1] += v1 * asc[r];
                                    }
                                    else if constexpr (GROUP_SCALE)
                                    {
                                        fp[nn][h][2 * r] += v0;
                                        fp[nn][h][2 * r + 1] += v1;
                                    }
                                    else
                                    {
                                        facc[mm][nn][h][2 * r] += v0;
                                        facc[mm][nn][h][2 * r + 1] += v1;
                                    }
                                }
                            }
                    }
                    //: the pin has to name a value this m-tile actually wrote,
                    //: or the decode floats back to the head of the walk. Only
                    //: the integer fold writes `iacc`; every other drain lands
                    //: in fp32, in the k-tile partial under a per-k-tile
                    //: activation scale and in the running total otherwise.
                    if constexpr (GS_PER_WG)
                        decode_ahead_at(mm, __float_as_uint(facc[mm][0][0][0]));
                    else if constexpr (WGROUP_W == 16)
                        decode_ahead_at(mm, 0u);
                    else if constexpr (WIFOLD)
                        decode_ahead_at(mm, (uint32_t) iacc[0][0][0]);
                    else if constexpr (GROUP_SCALE)
                        decode_ahead_at(mm, __float_as_uint(fp[0][0][0]));
                    else
                        decode_ahead_at(mm, __float_as_uint(facc[mm][0][0][0]));
                    if constexpr (MIN2_INLOOP)
                        if (it % IL_KT == IL_KT - 1) il_contract(mm);
                    if constexpr (WIFOLD && WGROUP_W != 16 && !GS_PER_WG)
                    {
                        //: one conversion per accumulator per k-tile, which is
                        //: the period the single-bank walk was built for.
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                {
                                    //: index parity is the COLUMN -- the fold
                                    //: paired even with the sub-scale of column
                                    //: 2*tid and odd with 2*tid+1, so `d` pairs
                                    //: the same way or it scales the wrong one.
                                    float v0 = (float) iacc[nn][h][2 * r];
                                    float v1 = (float) iacc[nn][h][2 * r + 1];
                                    if constexpr (WD)
                                    {
                                        v0 *= wd[nn][h].x;
                                        v1 *= wd[nn][h].y;
                                    }
                                    if constexpr (GROUP_SCALE)
                                    {
                                        //: into the k-tile partial, which the
                                        //: row scale is spent on below -- the
                                        //: same place the fp32 path lands.
                                        fp[nn][h][2 * r] += v0;
                                        fp[nn][h][2 * r + 1] += v1;
                                    }
                                    else
                                    {
                                        facc[mm][nn][h][2 * r] += v0;
                                        facc[mm][nn][h][2 * r + 1] += v1;
                                    }
                                }
                    }
                    if constexpr (GROUP_SCALE && !GS_PER_WG)
                    {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                        {
                            const float s = sS(cur)[warp_m * WM + mm * 16 + grp + 8 * r];
                            #pragma unroll
                            for (int nn = 0; nn < WNT; ++nn)
                                #pragma unroll
                                for (int h = 0; h < 2; ++h)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        const int ix = 2 * r + c;
                                        facc[mm][nn][h][ix] += fp[nn][h][ix] * s;
                                    }
                        }
                    }
                }
            }
            else if constexpr (FOLDV == 2)
            {
                //: only the low n-half's partial alternates banks: mm-1's high half folds before mm's MMAs, its low half after them, so mm's low-half MMAs need not wait on any fold.
                static_assert(GROUP_SCALE && BAHEAD == 0 && WNT % 2 == 0,
                              "FOLDV 2 exists for the grouped single-bank walk only");
                constexpr int WNH = WNT / 2;
                auto fold_half = [&](int mm, int nn0, const uint32_t (&t)[WNH][2][4]) {
                    #pragma unroll
                    for (int j = 0; j < WNH; ++j)
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                        {
                            const float s = sS(cur)[warp_m * WM + mm * 16 + grp + 8 * r];
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    const int ix = 2 * r + c;
                                    facc[mm][nn0 + j][h][ix] +=
                                        (__uint_as_float(t[j][h][ix]) - I2F_BIAS) * s;
                                }
                        }
                };
                uint32_t tlo[2][WNH][2][4];
                uint32_t thi[WNH][2][4];
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                {
                    const int mt = warp_m * WMT + mm;
                    if (mm > 0) fold_half(mm - 1, WNH, thi);
                    #pragma unroll
                    for (int kk = 0; kk < KT32; ++kk)
                    {
                        const int4 v = *((const int4*) (sA(cur)
                                                        + ((size_t) (mt * KT32 + kk) * 32
                                                           + lane) * 16));
                        const uint32_t a0 = (uint32_t) v.x, a1 = (uint32_t) v.y;
                        const uint32_t a2 = (uint32_t) v.z, a3 = (uint32_t) v.w;
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                uint32_t (&d)[4] = nn < WNH ? tlo[mm & 1][nn][h] : thi[nn - WNH][h];
                                if (kk == 0)
                                    mma_m16n8k32_c(d[0], d[1], d[2], d[3], a0, a1, a2, a3,
                                                   bfk[kk][nn][h][0], bfk[kk][nn][h][1],
                                                   ACC_ZERO);
                                else
                                    mma_m16n8k32(d[0], d[1], d[2], d[3], a0, a1, a2, a3,
                                                 bfk[kk][nn][h][0], bfk[kk][nn][h][1]);
                            }
                    }
                    if (mm > 0) fold_half(mm - 1, 0, tlo[(mm - 1) & 1]);
                }
                fold_half(WMT - 1, WNH, thi);
                fold_half(WMT - 1, 0, tlo[(WMT - 1) & 1]);
            }
            else if constexpr (FOLDV == 1)
            {
                //: m-tile mm fills one of two partial banks and mm-1's fold follows its MMAs; per accumulator the MMAs and fold are the walk's below, so are the bits.
                static_assert(GROUP_SCALE && BAHEAD == 0,
                              "FOLDV 1 exists for the grouped single-bank walk only");
                auto fold_mt = [&](int mm, const uint32_t (&t)[WNT][2][4]) {
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                        {
                            const float s = sS(cur)[warp_m * WM + mm * 16 + grp + 8 * r];
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    const int ix = 2 * r + c;
                                    facc[mm][nn][h][ix] +=
                                        (__uint_as_float(t[nn][h][ix]) - I2F_BIAS) * s;
                                }
                        }
                };
                uint32_t tb[2][WNT][2][4];
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                {
                    const int mt = warp_m * WMT + mm;
                    uint32_t (&t)[WNT][2][4] = tb[mm & 1];
                    #pragma unroll
                    for (int kk = 0; kk < KT32; ++kk)
                    {
                        const int4 v = *((const int4*) (sA(cur)
                                                        + ((size_t) (mt * KT32 + kk) * 32
                                                           + lane) * 16));
                        const uint32_t a0 = (uint32_t) v.x, a1 = (uint32_t) v.y;
                        const uint32_t a2 = (uint32_t) v.z, a3 = (uint32_t) v.w;
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                if (kk == 0)
                                    mma_m16n8k32_c(t[nn][h][0], t[nn][h][1], t[nn][h][2],
                                                   t[nn][h][3], a0, a1, a2, a3,
                                                   bfk[kk][nn][h][0], bfk[kk][nn][h][1],
                                                   ACC_ZERO);
                                else
                                    mma_m16n8k32(t[nn][h][0], t[nn][h][1], t[nn][h][2],
                                                 t[nn][h][3], a0, a1, a2, a3,
                                                 bfk[kk][nn][h][0], bfk[kk][nn][h][1]);
                            }
                    }
                    if (mm > 0) fold_mt(mm - 1, tb[(mm - 1) & 1]);
                }
                fold_mt(WMT - 1, tb[(WMT - 1) & 1]);
            }
            else
            {
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
            {
                const int mt = warp_m * WMT + mm;
                uint32_t tacc[WNT][2][4];
                #pragma unroll
                for (int kk = 0; kk < KT32; ++kk)
                {
                    int4 v = *((const int4*) (sA(cur)
                                              + ((size_t) (mt * KT32 + kk) * 32 + lane) * 16));
                    const uint32_t a0 = (uint32_t) v.x, a1 = (uint32_t) v.y;
                    const uint32_t a2 = (uint32_t) v.z, a3 = (uint32_t) v.w;
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            if (kk == 0)
                                mma_m16n8k32_c(tacc[nn][h][0], tacc[nn][h][1], tacc[nn][h][2],
                                               tacc[nn][h][3], a0, a1, a2, a3,
                                               bfk[kk][nn][h][0], bfk[kk][nn][h][1], ACC_ZERO);
                            else
                                mma_m16n8k32(tacc[nn][h][0], tacc[nn][h][1], tacc[nn][h][2],
                                             tacc[nn][h][3], a0, a1, a2, a3,
                                             bfk[kk][nn][h][0], bfk[kk][nn][h][1]);
                        }
                }
                decode_ahead_at(mm, tacc[0][0][0]);
                if constexpr (GROUP_SCALE)
                {
                    float2 sp = make_float2(0.0f, 0.0f);
                    if constexpr (SPAIR) sp = *((const float2*) (sS(cur) + (mm * 8 + grp) * 2));
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const float s = SPAIR ? (r ? sp.y : sp.x)
                                              : sS(cur)[warp_m * WM + mm * 16 + grp + 8 * r];
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    const int ix = 2 * r + c;
                                    facc[mm][nn][h][ix] +=
                                        (DRAIN_I2FP ? (float) (int32_t) tacc[nn][h][ix]
                                                    : __uint_as_float(tacc[nn][h][ix]) - I2F_BIAS)
                                        * s;
                                }
                    }
                }
                else
                {
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            #pragma unroll
                            for (int x = 0; x < 4; ++x)
                                acc[mm][nn][h][x] += tacc[nn][h][x];
                }
            }
            }
        }
        else if constexpr (DBUF)
        {
            // kk is unrolled, so both buffer indices are compile-time and the
            // arrays stay in registers.  If ptxas demotes either to local
            // memory the arm is void, and `ptxas_regs.py` reports the stack
            // frame for exactly that reason.
            uint32_t bfb[2][WNT][2][2];
            uint32_t afb[2][WMT][4];
            stage_k(0, bfb[0], afb[0]);
            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk)
            {
                if (kk + 1 < KT32) stage_k(kk + 1, bfb[(kk + 1) & 1], afb[(kk + 1) & 1]);
                issue_k(bfb[kk & 1], afb[kk & 1]);
                if constexpr (GROUP_SCALE)
                {
                    // TWO forms, and the split is a register question rather
                    // than a readability one.  Folding both into one expression
                    // over the GLOBAL k-step index costs 42 registers on the
                    // 2x4 tile (213 against 171), because the condition then
                    // depends on the k-tile counter and ptxas keeps the drain
                    // live across the unrolled body.  Written this way the
                    // GROUP_W <= TILE_K case is a compile-time predicate on the
                    // unrolled `kk` exactly as it was before the width became a
                    // parameter.
                    if constexpr (GROUP_W <= TILE_K)
                        if ((kk % KK_PER_GROUP) == KK_PER_GROUP - 1)
                            drain_group(it * GPT + kk / KK_PER_GROUP);
                }
            }
        }
        else if constexpr (ILV != 0)
        {
            // ---- ONE nn-GROUP AHEAD, PINNED INSIDE THE BURST -------------
            //
            // stage_k forms all of a k-step's decode calls and issue_k then
            // walks its MMAs, so the tensor pipe stands idle through a decode
            // stretch and the decode in turn runs with the pipe empty.  A
            // GROUP here is one nn -- two decode calls and the WMT*2 MMAs that
            // consume them -- and a group's decode is issued one group EARLY,
            // inside the previous group's MMA burst, where the IMMA cadence
            // leaves issue slots unused between consecutive MMAs.
            //
            // The pin is what makes it stay there.  ptxas hoists loads as far
            // up as it legally can, which puts the lookahead back in front of
            // the burst and restores the stretch -- which is why writing the
            // schedule in source order alone does not hold it.  Making the
            // lookahead's n-tile index depend on an accumulator the current
            // group's FIRST MMA writes forbids that hoist.  The asm emits no
            // instruction; it carries the dependency and nothing else.
            //
            // Every accumulator still takes exactly one MMA per kk in kk
            // order, so the k reduction order is untouched and this arm is
            // bit-identical to the single-buffered one.  `sweep_shapes.py` is
            // what says so.
            constexpr int G = KT32 * WNT;
            uint32_t bb[2][2][2];
            uint32_t af[WMT][4];

            auto load_af = [&](int kkl) {
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                {
                    const int mt = warp_m * WMT + mm;
                    int4 v = *((const int4*) (sA(cur)
                                              + ((size_t) (mt * KT32 + kkl) * 32 + lane) * 16));
                    af[mm][0] = (uint32_t) v.x;
                    af[mm][1] = (uint32_t) v.y;
                    af[mm][2] = (uint32_t) v.z;
                    af[mm][3] = (uint32_t) v.w;
                }
            };
            auto decode_g = [&](int gi, uint32_t (&b)[2][2], uint32_t tok) {
                const int kkg = gi / WNT;
                const int nng = gi - kkg * WNT;
                int nt = warp_n * WNT + nng;
                if constexpr (ILV == 1)
                {
                    // The EMPTY-asm idiom, kept as the null control: NVVM folds
                    // a tied empty asm to a copy and the edge never reaches
                    // ptxas, so this arm compiles to the unpinned schedule.
                    asm volatile("" : "+r"(nt) : "r"(tok));
                }
                else
                {
                    // A REAL instruction, so the edge survives to the scheduler.
                    // lop3 with immLut 0xf0 returns its first operand, so `nt`
                    // is unchanged and only the dependency is added.
                    int pinned;
                    asm volatile("lop3.b32 %0, %1, %2, %2, 0xf0;"
                                 : "=r"(pinned) : "r"(nt), "r"(tok));
                    nt = pinned;
                }
                uint32_t lo0, hi0, lo1, hi1;
                const uint32_t* t0 = ARBI_NMAJOR_SB ? (sB(cur) + (nt * KT16 + 2 * kkg) * TILE_WORDS)
                                                    : (sB(cur) + ((2 * kkg) * NT16 + nt) * TILE_WORDS);
                const uint32_t* t1 = ARBI_NMAJOR_SB ? (sB(cur) + (nt * KT16 + 2 * kkg + 1) * TILE_WORDS)
                                                    : (sB(cur) + ((2 * kkg + 1) * NT16 + nt) * TILE_WORDS);
                dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP>(
                    t0, lane, lo0, hi0, sGrid);
                dq8_i8<BITS, CB, NULL_DECODE, SHFL_NB, ELIDE_CLAMP>(
                    t1, lane, lo1, hi1, sGrid);
                b[0][0] = lo0;
                b[0][1] = lo1;
                b[1][0] = hi0;
                b[1][1] = hi1;
            };

            load_af(0);
            decode_g(0, bb[0], (uint32_t) lane);

            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk)
            {
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                {
                    const int g = kk * WNT + nn;
                    uint32_t (&bc)[2][2] = bb[g & 1];

                    mma_m16n8k32(acc[0][nn][0][0], acc[0][nn][0][1], acc[0][nn][0][2],
                                 acc[0][nn][0][3], af[0][0], af[0][1], af[0][2],
                                 af[0][3], bc[0][0], bc[0][1]);

                    if (g + 1 < G)
                        decode_g(g + 1, bb[(g + 1) & 1], acc[0][nn][0][0]);

                    #pragma unroll
                    for (int mm = 0; mm < WMT; ++mm)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            if (mm == 0 && h == 0) continue;
                            uint32_t a0 = af[mm][0];
                            if constexpr (ILV == 2)
                            {
                                // SPREAD, not one edge.  Pinning only the chain's
                                // START fixes where it may begin and ptxas answers
                                // by sinking the whole chain past the burst, which
                                // is the same stretch in a different place.  Each
                                // decoded word is made an input to a LATER MMA, at
                                // MMA index 6, 9, 12 and 15 of the group's 16, so
                                // the chain has to be retired ACROSS the burst.
                                // lop3 immLut 0xf0 returns a0 unchanged.
                                constexpr int _idx = 0;  // placeholder
                                (void) _idx;
                                const int mi = mm * 2 + h;
                                if (g + 1 < G && mi >= 6 && mi <= 15 && (mi - 6) % 3 == 0)
                                {
                                    const int w = (mi - 6) / 3;
                                    int pinned;
                                    asm volatile("lop3.b32 %0, %1, %2, %2, 0xf0;"
                                                 : "=r"(pinned)
                                                 : "r"(a0),
                                                   "r"(bb[(g + 1) & 1][w >> 1][w & 1]));
                                    a0 = pinned;
                                }
                            }
                            mma_m16n8k32(acc[mm][nn][h][0], acc[mm][nn][h][1],
                                         acc[mm][nn][h][2], acc[mm][nn][h][3],
                                         a0, af[mm][1], af[mm][2], af[mm][3],
                                         bc[h][0], bc[h][1]);
                        }
                }

                if (kk + 1 < KT32) load_af(kk + 1);

                if constexpr (GROUP_SCALE)
                    if constexpr (GROUP_W <= TILE_K)
                        if ((kk % KK_PER_GROUP) == KK_PER_GROUP - 1)
                            drain_group(it * GPT + kk / KK_PER_GROUP);
            }
        }
        else
        {
            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk)
            {
                uint32_t bf[WNT][2][2];
                uint32_t af[WMT][4];
                if constexpr (SPLIT)
                {
                    uint32_t bfl[WNT][2][2];
                    uint32_t afl[WMT][4];
                    stage_split_k(kk, bf, bfl, af, afl);
                    issue_k(bf, af);
                    issue_split_k(bf, bfl, af, afl);
                }
                else
                {
                    stage_k(kk, bf, af);
                    issue_k(bf, af);
                }
                if constexpr (GROUP_SCALE)
                {
                    // TWO forms, and the split is a register question rather
                    // than a readability one.  Folding both into one expression
                    // over the GLOBAL k-step index costs 42 registers on the
                    // 2x4 tile (213 against 171), because the condition then
                    // depends on the k-tile counter and ptxas keeps the drain
                    // live across the unrolled body.  Written this way the
                    // GROUP_W <= TILE_K case is a compile-time predicate on the
                    // unrolled `kk` exactly as it was before the width became a
                    // parameter.
                    if constexpr (GROUP_W <= TILE_K)
                        if ((kk % KK_PER_GROUP) == KK_PER_GROUP - 1)
                            drain_group(it * GPT + kk / KK_PER_GROUP);
                }
            }
        }

        // A group WIDER than the k-tile drains once every TPG tiles, and it
        // does so OUTSIDE the unrolled k-step body: a drain whose predicate
        // depends on the tile counter keeps the whole bank live across that
        // body and costs 42 registers on the 2x4 tile (213 against 171).
        if constexpr (GROUP_SCALE && GROUP_W > TILE_K)
            if ((it % TPG) == TPG - 1) drain_group(it / TPG);
    };
    //: Unrolled by two under decode-ahead so the bank index is a compile-time
    //: parity. The null form keeps the single-copy loop it had: unrolling it
    //: alone moved ptxas's allocation on the served arm into a spill at the
    //: register cap (`shape_probe` reports it), a cost the null arm must not carry.
    if constexpr (BAHEAD == 0)
    {
        for (int it = k_lo; it < k_hi; ++it) ktile(it, std::integral_constant<int, -1>{});
    }
    else
    {
        for (int it = k_lo; it < k_hi; it += 2)
        {
            ktile(it, std::integral_constant<int, 0>{});
            if (it + 1 < k_hi) ktile(it + 1, std::integral_constant<int, 1>{});
        }
    }

    // ---- STREAM-K PHASE 1: PARTIALS ONLY, AND NOTHING WAITS --------------
    //
    // NO CTA WAITS ON ANY OTHER CTA HERE, and that is the whole design.  An
    // earlier form kept the first contributor's partial in registers and had it
    // SPIN on a flag until the later contributors had written theirs.  That is
    // correct only while every CTA of the grid is resident, which is true only
    // while nothing else is on the device -- so a co-resident kernel (another
    // stream, another process, MPS, a graph replaying beside the launch) could
    // leave the last CTAs unscheduled and the waiting one would spin forever.
    // In a serving process that is a HANG, not a slow request, and a hang is the
    // one outcome a wall-clock measurement cannot tell from success.  It had to
    // be gated out of serving, which made the whole decomposition unshippable.
    //
    // So every run that does not cover a whole tile writes its partial and
    // RETIRES.  The reduction is a second launch, and the driver guarantees
    // every CTA of this one has retired before it begins -- whatever else is
    // resident.  There is no occupancy assumption left to violate and therefore
    // nothing to gate.
    //
    // HAZARD 2 lives here.  What leaves this block for the workspace is the RAW
    // accumulator -- no per-row activation scale, no codebook scale, no fp16
    // narrowing.  The FIXUP is the only place a scale is spent, and it spends it
    // once on the reduced value.  Scaling a partial would multiply the row scale
    // in once per contributor and produce a number of the right order with no
    // shape to disagree with.
    //
    // The partial's type is the accumulator's own: fp32 bits for the FACC arms,
    // int32 for the rest, so the reduction is the same arithmetic the
    // data-parallel path would have done and the int32 arms keep their
    // bit-exact witness.  `int2` either way -- the two columns a lane holds are
    // adjacent, which is the same pairing the epilogue stores with.
    //
    // TWO SLOTS PER CTA, because a CTA's range can straddle at most two tile
    // boundaries: its FIRST run may be the tail of one tile and its LAST run the
    // head of another, and everything between them is a whole tile written
    // straight to C.  `sk_tile` carries which output tile each used slot holds,
    // so the fixup does not have to re-derive a partition it could get wrong --
    // it reads what phase 1 recorded.
    if constexpr (STREAM_K)
    {
        if (!sk_whole)
        {
            //: slot 0 for the run that STARTS this CTA's range, slot 1 for the
            //: one that ends it. They are the same slot only when the whole
            //: range lies inside one tile, and then only one run exists.
            const int slot = 2 * (int) blockIdx.x + (sk_iter == sk_lo ? 0 : 1);
            int* dst = sk_part + (size_t) slot * SK_TILE_ELEMS;
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int lrow = warp_m * WM + mm * 16 + grp + 8 * r;
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            const int lcol = warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                            int2 v;
                            if constexpr (FACC)
                            {
                                v.x = __float_as_int(facc[mm][nn][h][2 * r]);
                                v.y = __float_as_int(facc[mm][nn][h][2 * r + 1]);
                            }
                            else
                            {
                                v.x = (int) acc[mm][nn][h][2 * r];
                                v.y = (int) acc[mm][nn][h][2 * r + 1];
                            }
                            *((int2*) (dst + (size_t) lrow * TILE_N + lcol)) = v;
                        }
                }
            //: The header is written AFTER the partial and the barrier is what
            //: orders them within the block. There is no cross-CTA ordering to
            //: establish -- the kernel boundary does that -- so no fence is
            //: needed here, unlike the spinning form this replaces.
            __syncthreads();
            if (t == 0) sk_tile[slot] = sk_iter / k_iters;
            sk_iter += (k_hi - k_lo);
            continue;
        }
    }

    // ---- SPLIT-K: THE LAST CTA OF A TILE REDUCES, IN THIS LAUNCH ---------
    //
    // Every slice writes its raw fp32 partial (pre-scale: HAZARD 2 above holds
    // here too) to its own slot, fences, and takes a ticket on the tile's
    // counter. The CTA that draws the LAST ticket reads the other slices back
    // and runs the ordinary epilogue on the sum; the others retire.
    //
    // NOTHING WAITS, which is what separates this from the spinning stream-K
    // form the comment above retired: a CTA that is not last exits at once,
    // and the last one only READS what CTAs that have already arrived wrote.
    // There is no residency assumption, so a co-resident kernel can delay this
    // launch but never hang it. And there is no second launch: the reduction
    // costs the partials' round trip through L2 and nothing else.
    //
    // DETERMINISTIC AND ARRIVAL-ORDER-FREE. The sum is formed in slice order
    // 0, 1, ..., S-1 whoever is last (its own slice is taken from registers,
    // the same bits it stored), so a replay reproduces every bit.
    //
    // THE COUNTER RE-ARMS ITSELF: the last CTA zeroes it, after which no CTA
    // of this launch touches it again, so a buffer zeroed once at reservation
    // is valid for every later launch and every graph replay on its stream.
    if constexpr (SPLITK)
    {
        // The split operands' two banks are both drained into the fp32 bank
        // per 128-group inside the k loop, so a slice's partial is that bank
        // too and the reduce below is the same code for either form.
        // The weight-group arms (GGUF) reduce the same bank: their per-group
        // scales, the per-fold min (WMIN) and the integer fold drain into it
        // inside each slice's own k range, and the whole-of-K min (WMIN2) is
        // the k_lo == 0 slice's alone (`sk_owner` above). The in-loop min
        // walks four-k-tile chunks a slice boundary may cut, so it is not one.
        static_assert(FACC && !STREAM_K && !WARPSPEC && !MIN2_INLOOP,
                      "split-K reduces the fp32 bank of the plain data-parallel walk");
        constexpr int SK_ELEMS = TILE_M * TILE_N;
        const int _s = sk_s > 0 ? sk_s : (int) gridDim.z;
        if (_s > 1)
        {
            __shared__ int sk_last;
            const int _tile = sk_s > 0 ? sk_u : (int) (blockIdx.y * gridDim.x + blockIdx.x);
            float* _ws = reinterpret_cast<float*>(sk_part) + (size_t) _tile * _s * SK_ELEMS;
            float* _mine = _ws + (size_t) (sk_s > 0 ? sk_z : (int) blockIdx.z) * SK_ELEMS;
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int lrow = warp_m * WM + mm * 16 + grp + 8 * r;
                    if (block_m + lrow >= M) continue;
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            const int lcol = warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                            __stcg((float2*) (_mine + (size_t) lrow * TILE_N + lcol),
                                   make_float2(facc[mm][nn][h][2 * r],
                                               facc[mm][nn][h][2 * r + 1]));
                        }
                }
            __threadfence();
            __syncthreads();
            if (t == 0)
            {
                const int _prev = atomicAdd(sk_tile + _tile, 1);
                sk_last = (_prev == _s - 1);
                if (sk_last) sk_tile[_tile] = 0;
            }
            __syncthreads();
            if (!sk_last) return;
            __threadfence();
            // EVERY SLICE'S LOADS ARE ISSUED BEFORE ANY IS ADDED, AND NONE SITS
            // UNDER A TEST. A load guarded by its row or by "is this my slice"
            // is its own branch region, and a sum that loads as it adds waits
            // on each load in turn: the reduction was then one L2 round trip
            // per (accumulator, slice), in series. So this CTA's own slice is
            // read back like the others (the bits it stored, behind the fence
            // above), and an accumulator of a row past M reads the tile's last
            // live row instead, which its neighbours are reading anyway; the
            // epilogue stores no such row. The sum is still slice 0, 1, ...,
            // S-1 per element, and it lands in the bank the epilogue reads.
#define EXL3_I8_SK_EACH(BODY)                                                            \
    _Pragma("unroll") for (int mm = 0; mm < WMT; ++mm)                                   \
        _Pragma("unroll") for (int r = 0; r < 2; ++r)                                    \
            _Pragma("unroll") for (int nn = 0; nn < WNT; ++nn)                           \
                _Pragma("unroll") for (int h = 0; h < 2; ++h)                            \
                {                                                                        \
                    const size_t _off =                                                  \
                        (size_t) min(warp_m * WM + mm * 16 + grp + 8 * r, _live - 1)     \
                            * TILE_N                                                     \
                        + (warp_n * WN + nn * 16 + h * 8 + 2 * tid);                     \
                    BODY                                                                 \
                }
            const int _live = min(TILE_M, M - block_m);  // rows of this m-tile that exist
            EXL3_I8_SK_EACH({
                const float2 _p0 = __ldcg((const float2*) (_ws + _off));
                facc[mm][nn][h][2 * r] = _p0.x;
                facc[mm][nn][h][2 * r + 1] = _p0.y;
            })
            for (int z = 1; z < _s; ++z)
            {
                float2 _p[WMT][2][WNT][2];
                const float* _wz = _ws + (size_t) z * SK_ELEMS;
                EXL3_I8_SK_EACH({ _p[mm][r][nn][h] = __ldcg((const float2*) (_wz + _off)); })
                EXL3_I8_SK_EACH({
                    (void) _off;
                    facc[mm][nn][h][2 * r] += _p[mm][r][nn][h].x;
                    facc[mm][nn][h][2 * r + 1] += _p[mm][r][nn][h].y;
                })
            }
#undef EXL3_I8_SK_EACH
            // THE PARTIALS ARE DEAD ONCE SUMMED, so their lines leave L2 without
            // a write-back. Left dirty, they reach DRAM later, inside whichever
            // weight stream evicts them, and that GEMM pays for bytes nobody
            // reads (docs/receipts/2026-11-10-exl3-gateup-insitu.md measures
            // the effect). The barrier orders every warp's reads above before
            // any line is dropped; the next launch writes every slot it reads
            // before reading it, so an undefined line is never observed.
            __syncthreads();
            {
                constexpr int _lpr = TILE_N * 4 / 128;  // 128-byte lines per partial row
                static_assert(TILE_N * 4 % 128 == 0, "a partial row is whole L2 lines");
                const int _rows = min(TILE_M, M - block_m);
                const int _lines = _s * _rows * _lpr;
                for (int i = t; i < _lines; i += THREADS)
                {
                    const int _z = i / (_rows * _lpr);
                    const int _rem = i - _z * (_rows * _lpr);
                    const char* _p =
                        reinterpret_cast<const char*>(_ws + (size_t) _z * SK_ELEMS
                                                      + (size_t) (_rem / _lpr) * TILE_N)
                        + (_rem % _lpr) * 128;
                    asm volatile("discard.global.L2 [%0], 128;" ::"l"(_p) : "memory");
                }
            }
        }
    }

    // Epilogue: int32 -> fp16 in registers, scaled by the per-token activation
    // scale and the single global codebook scale (exl3 folds all per-channel
    // scaling into suh/svh, so there is no group scale here).
    //
    // FOLD_HAD additionally applies the OUTPUT-side incoherence processing --
    // the 128-wide Hadamard over N and the svh post-scale -- that the unfused
    // leg runs afterwards as a separate full pass over C.  That pass reads and
    // writes every output element the GEMM has just produced: ~4 bytes per
    // element of DRAM round trip, and nothing else.
    //
    // WHY THE FOLD NEEDS SHARED MEMORY, which is a property of the tile rather
    // than a choice.  A Hadamard group is 128 CONTIGUOUS output columns.  For
    // any one row a warp's accumulators hold exactly TILE_N / WARPS_N of them,
    // and no shape in the table reaches 128 there -- the widest is 64 -- so the
    // top log2(128 * WARPS_N / TILE_N) butterfly stages cross warps whatever
    // the register layout is.  The exchange is intra-BLOCK, so it is shared
    // memory and not a second global round trip, and it is staged in chunks
    // sized to fit the allocation the mainloop already holds, so the fold costs
    // no occupancy.  It is not expressible AT ALL when a group crosses blocks,
    // i.e. when TILE_N is not a multiple of 128; the launcher refuses those.
    //
    // FOLD_F32 (the served fold) stages the scaled fp32 value and rounds to
    // fp16 once, after the butterfly (`exl3_had_r_128_post_f32`); the stream-K
    // fixup does the same to its reduced value, so the two decompositions
    // differ by the fp32 order of their sums seen through one rounding. The
    // fp16-staged form (`exl3_had_r_128_post`) is the separate `had_r_128`
    // pass's spelling over an fp16 GEMM output, kept as a measurement arm: it
    // rounds before the transform, and a one-ulp flip there is spread over the
    // group by the butterfly and rounded again after it.
    if constexpr (!FOLD_HAD || (TILE_N % 128 != 0))
    {
        // A PER-ROW LoRA DELTA (`OutLora`): the scaled accumulators are the
        // C operand of the delta's bf16 MMAs, so the store writes
        // `acc * s + xa B` rounded once. A TWIN OF THE ENTRY (`LORA`), not a
        // runtime branch: inlined beside the store of an arm already at 255
        // registers, even a branch never taken moved the no-LoRA path's
        // allocation (shape 209 at K5 ran 3.4% slower), and an out-of-line
        // call put a 512-byte frame on every arm. The `LORA = false` entry is
        // the shipped kernel token for token; the weight-group launcher
        // instantiates the twin only for the prefill tiles that serve it.
        static_assert(!LORA || WGROUP_W > 0 || COL_SCALE,
                      "the in-register LoRA epilogue is a weight-group (GGUF) entry's twin");
        if constexpr (LORA && WGROUP_W > 0)
        {
            {
                //: the scaled accumulators, in place: the delta's MMAs take
                //: them as their C operand (WGROUP implies FACC).
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const int row = block_m + warp_m * WM + mm * 16 + grp + 8 * r;
                        float s;
                        if constexpr (GROUP_SCALE) s = w_scale;
                        else s = row < M ? a_scale[row] * w_scale : 0.0f;
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                facc[mm][nn][h][2 * r] *= s;
                                facc[mm][nn][h][2 * r + 1] *= s;
                            }
                    }
                //: Staged through the mainloop's shared memory where it fits
                //: (every prefill tile); the warp form reads global memory.
                constexpr int LORA_SMEM_FLOOR =
                    (int) ((size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4);
                if constexpr (LORA_SMEM_FLOOR >= outlora_cta_bytes<TILE_M, TILE_N>())
                {
                    CP_WAIT(0);  // its first barrier orders the reuse
                    outlora_cta<TILE_M, TILE_N, WM, WN, WMT, WNT, THREADS, LORA_SMEM_FLOOR>(
                        C.lora, facc, smem_raw, block_m, block_n, warp_m, warp_n, M, t);
                }
                else
                {
                    #pragma unroll
                    for (int mm = 0; mm < WMT; ++mm)
                        outlora_tile<WNT>(C.lora, facc[mm], block_m + warp_m * WM + mm * 16,
                                          block_n + warp_n * WN, M, lane);
                }
                #pragma unroll
                for (int mm = 0; mm < WMT; ++mm)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const int row = block_m + warp_m * WM + mm * 16 + grp + 8 * r;
                        if (row >= M) continue;
                        #pragma unroll
                        for (int nn = 0; nn < WNT; ++nn)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h)
                            {
                                const int col = block_n + warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                                C.store2((size_t) row * ldc + col, facc[mm][nn][h][2 * r],
                                         facc[mm][nn][h][2 * r + 1]);
                            }
                    }
            }
        }
        else
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
        {
            int m_base = block_m + warp_m * WM + mm * 16;
            #pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                int row = m_base + grp + 8 * r;
                if (row >= M) continue;
                // GROUP_SCALE has already spent the activation scale, once per
                // 128-group, inside the mainloop; what is left here is the
                // codebook constant alone.
                float s;
                if constexpr (GROUP_SCALE) s = w_scale;
                else s = a_scale[row] * w_scale;
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        int col = block_n + warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                        float f0, f1;
                        if constexpr (FACC)
                        {
                            f0 = facc[mm][nn][h][2 * r];
                            f1 = facc[mm][nn][h][2 * r + 1];
                        }
                        else
                        {
                            f0 = (float) (int) acc[mm][nn][h][2 * r];
                            f1 = (float) (int) acc[mm][nn][h][2 * r + 1];
                        }
                        if constexpr (COL_SCALE)
                        {
                            const float2 cs = __half22float2(*((const half2*) (svh + col)));
                            C.store2((size_t) row * ldc + col, f0 * s * cs.x, f1 * s * cs.y);
                        }
                        else
                            C.store2((size_t) row * ldc + col, f0 * s, f1 * s);
                    }
            }
        }
    }
    else
    {
        constexpr int GN = TILE_N / 128;             // Hadamard groups per block tile
        // The staged row is padded so the fragment store, whose 32 lanes hit 8
        // different rows at 4 half2 each, spreads over all 32 banks: a 128-half
        // row is exactly two bank rotations and would collide 8 ways.
        constexpr int SROW = TILE_N + 8;
        // 2 bytes per staged element for the fp16 form, 4 for the fp32 one.
        // The pad of 8 is what makes BOTH conflict-free: at 2 bytes the
        // fragment store's 8 rows land 4 banks apart, at 4 bytes 8 apart,
        // and in each case one LDS/STS phase tiles all 32 banks exactly.
        constexpr int ELT = FOLD_F32 ? 4 : 2;
        constexpr int MAINLOOP_BYTES =
            (int) ((size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4
                   + (size_t) STAGES * S_FLOATS * 4);
        // The fp32 arm takes a SMALLER CHUNK rather than more shared memory, so
        // it costs the same occupancy as the fp16 one.
        constexpr int CM = exl3_had128::exl3_had_fold_chunk(WMT, WARPS_M, SROW, ELT,
                                                            MAINLOOP_BYTES);
        constexpr int NCH = WMT / CM;
        constexpr int NWARPS = WARPS_M * WARPS_N;
        constexpr int TASKS = WARPS_M * CM * 16 * GN;

        half* sC = (half*) smem_raw;
        float* sC32 = (float*) smem_raw;

        // The mainloop leaves cp.async groups in flight against these same
        // bytes.  Staging over them before they land corrupts the output
        // silently, and only at some k_iters.
        // Hoist the single 128-wide `svh` vector once per tile (overlapped with
        // CP_WAIT) when GN == 1 instead of reloading it per row inside the loop.
        exl3_had128::half4 sv_hoist{};
        float svf0 = 0.0f, svf1 = 0.0f, svf2 = 0.0f, svf3 = 0.0f;
        if constexpr (GN == 1 && FOLD_F32)
        {
            sv_hoist = *((const exl3_had128::half4*) (svh + block_n + 4 * lane));
            svf0 = __low2float(sv_hoist.x);
            svf1 = __high2float(sv_hoist.x);
            svf2 = __low2float(sv_hoist.y);
            svf3 = __high2float(sv_hoist.y);
        }
        CP_WAIT(0);

        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
        {
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < CM; ++q)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    int row = block_m + warp_m * WM + (ch * CM + q) * 16 + grp + 8 * r;
                    // Rows past M still stage: the value is never read back out,
                    // and skipping would only cost a branch.  The SCALE load is
                    // what has to be guarded -- a_scale has M entries.
                    float s;
                    if constexpr (GROUP_SCALE) s = w_scale;
                    else s = (row < M) ? a_scale[row] * w_scale : 0.0f;
                    int soffr = ((warp_m * CM + q) * 16 + grp + 8 * r) * SROW;
                    #pragma unroll
                    for (int nn = 0; nn < WNT; ++nn)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                        {
                            int col = warp_n * WN + nn * 16 + h * 8 + 2 * tid;
                            float f0, f1;
                            if constexpr (FACC)
                            {
                                // Rows past M carry a zero bank: the A-prep
                                // zero-fills their fragments, so no `row < M`
                                // term is needed to keep the staged value 0.
                                f0 = facc[ch * CM + q][nn][h][2 * r];
                                f1 = facc[ch * CM + q][nn][h][2 * r + 1];
                            }
                            else
                            {
                                f0 = (float) (int) acc[ch * CM + q][nn][h][2 * r];
                                f1 = (float) (int) acc[ch * CM + q][nn][h][2 * r + 1];
                            }
                            if constexpr (FOLD_F32)
                                *((float2*) (sC32 + soffr + col)) =
                                    make_float2(f0 * s, f1 * s);
                            else
                                *((half2*) (sC + soffr + col)) =
                                    __floats2half2_rn(f0 * s, f1 * s);
                        }
                }
            __syncthreads();

            // WHO RUNS WHICH BUTTERFLY. The staged chunk is TASKS (row,
            // 128-group) pairs, and the transform over each is seven stages
            // of paired adds in ascending bit order. What varies is only which
            // register holds which column, and fp32 addition commutes, so every
            // form below returns the same bits; `gate5_out_had.py` asserts it
            // against the separate `had_r_128` pass for every fold shape.
            //
            //   1  one WARP per task, lane t holding columns 4t..4t+3, exl3's
            //      own partition: five of the seven stages are shuffles, each
            //      a SHFL, a sign LOP3 and an FADD per element, and a warp walks
            //      TASKS / NWARPS tasks in series.
            //   2  one THREAD per task, all 128 columns in registers: seven
            //      FADD stages and no shuffle. It holds 128 floats, which a
            //      1xN tile's register budget already pays for.
            //   3  two adjacent threads per task, 64 columns each, the last
            //      stage one shuffle between them. Half form 2's live floats,
            //      which is what a tile whose mainloop fits in half the
            //      register file needs to keep its second block per SM.
            //
            // A thread form is taken only where it keeps three quarters of the
            // block's threads busy. Below that the block's 16- to 64-row tiles
            // put a few threads through a long serial butterfly while the rest
            // wait at the barrier, where form 1 spreads each task over a warp;
            // on those tiles the two forms trade places by card and geometry,
            // so the previous one is kept.
            //
            // Forms 2 and 3 write the result back over their own staged row
            // and copy the chunk out with consecutive threads on consecutive
            // 16 B of a row. Storing each thread's row straight to C instead
            // scatters every warp-wide store over 32 rows, and that costs more
            // than the shuffles it replaced -- the copy-out is what pays.
            //
            // The fp32 staging keeps form 1: it is a selectable arm, not the
            // served one, and its butterfly entry point is the lane form.
            constexpr int AUTO_P = THREADS >= 2 * TASKS ? 2 : 1;
            constexpr int AUTO_FORM =
                (AUTO_P * TASKS * 4 >= THREADS * 3) ? (AUTO_P == 2 ? 3 : 2) : 1;
            constexpr int FORM = FOLD_F32 ? 1 : ((EPI & 3) != 0 ? (EPI & 3) : AUTO_FORM);
            static_assert(FORM >= 1 && FORM <= 3, "the fold has three work mappings");
            if constexpr (FORM != 1)
            {
                constexpr int P = FORM == 3 ? 2 : 1;  // threads per (row, group)
                constexpr int W = 128 / P;            // columns each one holds
                //: The pair's shuffle is full-mask, so every lane of a warp must
                //: take the same trip count; TASKS is a whole number of 16-row
                //: m-tiles, so P * TASKS is a whole number of warps.
                static_assert(P == 1 || (P * TASKS) % 32 == 0,
                              "the pair shuffle needs whole warps on every trip");
                for (int base = 0; base < P * TASKS; base += THREADS)
                {
                    const int tt = base + t;
                    const bool live = tt < P * TASKS;
                    const int task = live ? tt / P : 0;
                    const int hf = (P == 2) ? (tt & 1) : 0;
                    const int g = task % GN;
                    const int sr = task / GN;
                    // SROW halves apart, so eight consecutive rows at one column
                    // land on eight distinct four-bank groups: each quarter-warp
                    // phase of the 16 B reads is conflict-free, for the reason
                    // the fragment store above is.
                    half* seg = sC + (size_t) sr * SROW + g * 128 + hf * W;
                    float v[W];
                    #pragma unroll
                    for (int j = 0; j < W / 8; ++j)
                    {
                        const uint4 q = *((const uint4*) (seg + 8 * j));
                        const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e)
                        {
                            const half2 h2 = *((const half2*) &w4[e]);
                            v[8 * j + 2 * e] = __low2float(h2);
                            v[8 * j + 2 * e + 1] = __high2float(h2);
                        }
                    }
                    #pragma unroll
                    for (int b = 1; b < W; b <<= 1)
                        #pragma unroll
                        for (int i = 0; i < W; ++i)
                            if ((i & b) == 0)
                            {
                                const float lo = v[i], hi = v[i + b];
                                v[i] = lo + hi;
                                v[i + b] = lo - hi;
                            }
                    if constexpr (P == 2)
                    {
                        // Stage 6 pairs column i with i + 64; the high thread's
                        // `other - self` IS `lo - hi`.
                        #pragma unroll
                        for (int i = 0; i < W; ++i)
                        {
                            const float other = __shfl_xor_sync(0xffffffffu, v[i], 1);
                            v[i] = hf ? (other - v[i]) : (v[i] + other);
                        }
                    }
                    if (live)
                    {
                        // svh from the caller's own column 0, exactly as the
                        // lane form below reads it.
                        const uint4* svp = (const uint4*) (svh + block_n + g * 128 + hf * W);
                        #pragma unroll
                        for (int j = 0; j < W / 8; ++j)
                        {
                            const uint4 sq = svp[j];
                            const uint32_t s4[4] = {sq.x, sq.y, sq.z, sq.w};
                            uint32_t o4[4];
                            #pragma unroll
                            for (int e = 0; e < 4; ++e)
                            {
                                half2 o = __floats2half2_rn(
                                    v[8 * j + 2 * e] * exl3_had128::HAD_R_SCALE,
                                    v[8 * j + 2 * e + 1] * exl3_had128::HAD_R_SCALE);
                                o = __hmul2(o, *((const half2*) &s4[e]));
                                o4[e] = *((const uint32_t*) &o);
                            }
                            // Over the thread's OWN staged segment: nothing else
                            // reads it, so no barrier comes before the overwrite.
                            *((uint4*) (seg + 8 * j)) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
                        }
                    }
                }
                __syncthreads();
                for (int p = t; p < TASKS * 16; p += THREADS)
                {
                    const int task = p >> 4;
                    const int j = p & 15;
                    const int g = task % GN;
                    const int sr = task / GN;
                    const int wm = sr / (CM * 16);
                    const int rem = sr - wm * (CM * 16);
                    const int row = block_m + wm * WM + (ch * CM + (rem >> 4)) * 16 + (rem & 15);
                    if (row < M)
                        C.store_fold8((size_t) row * ldc + block_n + g * 128 + 8 * j,
                                      *((const uint4*) (sC + (size_t) sr * SROW + g * 128 + 8 * j)));
                }
                continue;
            }
            // Form 1, re-partitioned the way exl3 partitions it: one warp per
            // 128-group of one row, lane t holding elements 4t..4t+3.  Every
            // index below is warp-uniform, which is what keeps the butterfly's
            // full-mask shuffles legal across the `continue`.
            if constexpr (GN == 1 && FOLD_F32 && !RANGED && std::is_same_v<Output, OutC> &&
                          (TASKS % (2 * NWARPS) == 0))
            {
                const int gcol = block_n + 4 * lane;
                #pragma unroll
                for (int task = warp; task < TASKS; task += 2 * NWARPS)
                {
                    const int sr0 = task;
                    const int sr1 = task + NWARPS;
                    const int wm0 = sr0 / (CM * 16), rem0 = sr0 - wm0 * (CM * 16);
                    const int wm1 = sr1 / (CM * 16), rem1 = sr1 - wm1 * (CM * 16);
                    const int row0 = block_m + wm0 * WM + (ch * CM + (rem0 >> 4)) * 16 + (rem0 & 15);
                    const int row1 = block_m + wm1 * WM + (ch * CM + (rem1 >> 4)) * 16 + (rem1 & 15);
                    if (row0 >= M && row1 >= M) continue;
                    const float4 v0 = *((const float4*) (sC32 + (size_t) sr0 * SROW + 4 * lane));
                    const float4 v1 = *((const float4*) (sC32 + (size_t) sr1 * SROW + 4 * lane));
                    float x0[4] = {v0.x, v0.y, v0.z, v0.w};
                    float x1[4] = {v1.x, v1.y, v1.z, v1.w};
                    {
                        const float a0 = __fadd_rn(x0[0], x0[1]), a1 = __fsub_rn(x0[0], x0[1]);
                        const float a2 = __fadd_rn(x0[2], x0[3]), a3 = __fsub_rn(x0[2], x0[3]);
                        const float b0 = __fadd_rn(x1[0], x1[1]), b1 = __fsub_rn(x1[0], x1[1]);
                        const float b2 = __fadd_rn(x1[2], x1[3]), b3 = __fsub_rn(x1[2], x1[3]);
                        x0[0] = __fadd_rn(a0, a2); x0[1] = __fadd_rn(a1, a3);
                        x0[2] = __fsub_rn(a0, a2); x0[3] = __fsub_rn(a1, a3);
                        x1[0] = __fadd_rn(b0, b2); x1[1] = __fadd_rn(b1, b3);
                        x1[2] = __fsub_rn(b0, b2); x1[3] = __fsub_rn(b1, b3);
                    }
                    #pragma unroll
                    for (int partner = 1; partner < 32; partner <<= 1)
                    {
                        const unsigned int flip =
                            static_cast<unsigned int>(-static_cast<int>(lane & partner) >> 31) &
                            0x80000000u;
                        const float p00 = __shfl_xor_sync(0xFFFFFFFFu, x0[0], partner);
                        const float p01 = __shfl_xor_sync(0xFFFFFFFFu, x0[1], partner);
                        const float p02 = __shfl_xor_sync(0xFFFFFFFFu, x0[2], partner);
                        const float p03 = __shfl_xor_sync(0xFFFFFFFFu, x0[3], partner);
                        const float p10 = __shfl_xor_sync(0xFFFFFFFFu, x1[0], partner);
                        const float p11 = __shfl_xor_sync(0xFFFFFFFFu, x1[1], partner);
                        const float p12 = __shfl_xor_sync(0xFFFFFFFFu, x1[2], partner);
                        const float p13 = __shfl_xor_sync(0xFFFFFFFFu, x1[3], partner);
                        x0[0] = __fadd_rn(__uint_as_float(__float_as_uint(x0[0]) ^ flip), p00);
                        x0[1] = __fadd_rn(__uint_as_float(__float_as_uint(x0[1]) ^ flip), p01);
                        x0[2] = __fadd_rn(__uint_as_float(__float_as_uint(x0[2]) ^ flip), p02);
                        x0[3] = __fadd_rn(__uint_as_float(__float_as_uint(x0[3]) ^ flip), p03);
                        x1[0] = __fadd_rn(__uint_as_float(__float_as_uint(x1[0]) ^ flip), p10);
                        x1[1] = __fadd_rn(__uint_as_float(__float_as_uint(x1[1]) ^ flip), p11);
                        x1[2] = __fadd_rn(__uint_as_float(__float_as_uint(x1[2]) ^ flip), p12);
                        x1[3] = __fadd_rn(__uint_as_float(__float_as_uint(x1[3]) ^ flip), p13);
                    }
                    if (row0 < M)
                    {
                        exl3_had128::half4 o0;
                        o0.x = __floats2half2_rn(x0[0] * exl3_had128::HAD_R_SCALE * svf0,
                                                 x0[1] * exl3_had128::HAD_R_SCALE * svf1);
                        o0.y = __floats2half2_rn(x0[2] * exl3_had128::HAD_R_SCALE * svf2,
                                                 x0[3] * exl3_had128::HAD_R_SCALE * svf3);
                        C.store_fold4((size_t) row0 * ldc + gcol, o0);
                    }
                    if (row1 < M)
                    {
                        exl3_had128::half4 o1;
                        o1.x = __floats2half2_rn(x1[0] * exl3_had128::HAD_R_SCALE * svf0,
                                                 x1[1] * exl3_had128::HAD_R_SCALE * svf1);
                        o1.y = __floats2half2_rn(x1[2] * exl3_had128::HAD_R_SCALE * svf2,
                                                 x1[3] * exl3_had128::HAD_R_SCALE * svf3);
                        C.store_fold4((size_t) row1 * ldc + gcol, o1);
                    }
                }
            }
            else
            for (int task = warp; task < TASKS; task += NWARPS)
            {
                const int g = task % GN;
                const int sr = task / GN;
                const int wm = sr / (CM * 16);
                const int rem = sr - wm * (CM * 16);
                const int row = block_m + wm * WM + (ch * CM + (rem >> 4)) * 16 + (rem & 15);
                if (row >= (RANGED ? store_m : M)) continue;
                const int gcol = block_n + g * 128 + 4 * lane;
                const size_t soff = (size_t) sr * SROW + g * 128 + 4 * lane;
                // svh is indexed from the caller's OWN column 0, exactly as
                // `had_r_128` groups the output tensor it replaces.  There is no
                // offset here and there is no argument that could add one; a
                // caller emitting a window of a wider output has to settle who
                // owns that offset first -- see the refusal in `arbi_i8_gemm`.
                exl3_had128::half4 sv =
                    (GN == 1 && FOLD_F32) ? sv_hoist
                                          : *((const exl3_had128::half4*) (svh + gcol));
                exl3_had128::half4 o;
                if constexpr (FOLD_F32)
                    o = exl3_had128::exl3_had_r_128_post_f32(*((const float4*) (sC32 + soff)),
                                                             sv, lane);
                else
                    o = exl3_had128::exl3_had_r_128_post(
                        *((const exl3_had128::half4*) (sC + soff)), sv, lane);
                if constexpr (RANGED)
                {
                    if (gcol < store_n)
                        C.store_ranged4((size_t) row * ldc + gcol, o, 1.0f / row_range[row]);
                }
                else if constexpr (std::is_same_v<Output, MlpDownOut>)
                    C.store_down_fragment(row, gcol, lane, o);
                else
                    C.store_fold4((size_t) row * ldc + gcol, o);
            }
        }
    }
    // A PER-ROW LoRA DELTA AFTER THE STORE (`LORA`, the twin of a trellis entry's
    // folded store or a per-column entry's plain one): `xa B^T`
    // in bf16 MMAs, added to the tile this block just stored (L2-resident), once
    // every accumulator is dead. Formed beside the live accumulators instead, its
    // bank spilled the mainloop of every tile whose mainloop fills the register
    // file. B is the bank's, in the output's own basis.
    if constexpr (LORA && WGROUP_W == 0)
    {
        static_assert(!RANGED && std::is_same_v<Output, OutC>,
                      "a LoRA twin after the store stores through the plain OutC");
        CP_WAIT(0);  // the plain store leaves the mainloop's copies in flight
        float dv[WMT][WNT][2][4];
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
            #pragma unroll
            for (int nn = 0; nn < WNT; ++nn)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dv[mm][nn][h][j] = 0.0f;
        constexpr int LORA_SMEM_FLOOR =
            (int) ((size_t) STAGES * A_STAGE + (size_t) STAGES * B_WORDS * 4);
        // its first barrier orders the copy-out's reads of the staging plane before
        // its copies over it
        bool any = true;
        if constexpr (LORA_SMEM_FLOOR >= outlora_cta_bytes<TILE_M, TILE_N>())
            any = outlora_cta<TILE_M, TILE_N, WM, WN, WMT, WNT, THREADS, LORA_SMEM_FLOOR>(
                C.lora, dv, smem_raw, block_m, block_n, warp_m, warp_n, M, t);
        else
        {
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
                outlora_tile<WNT>(C.lora, dv[mm], block_m + warp_m * WM + mm * 16,
                                  block_n + warp_n * WN, M, lane);
        }
        __syncthreads();  // every thread's stores of the tile are visible to the block
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
            #pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                const int row = block_m + warp_m * WM + mm * 16 + grp + 8 * r;
                if (!any || row >= M) continue;
                #pragma unroll
                for (int nn = 0; nn < WNT; ++nn)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        C.add2((size_t) row * ldc + block_n + warp_n * WN + nn * 16 + h * 8
                                   + 2 * tid,
                               dv[mm][nn][h][2 * r], dv[mm][nn][h][2 * r + 1]);
            }
    }

    //: THE RUN LOOP CLOSES HERE.  Without stream-K the `break` is all that
    //: survives the discarded branch, so the body above runs exactly once and
    //: the loop is not a loop.
    if constexpr (STREAM_K) { sk_iter += (k_hi - k_lo); continue; }
    break;
    }
}

//: THE TWO ENTRY POINTS. Same body, same template arguments, and they differ in
//: the launch bounds alone.
//:
//: ``arbi_i8_gemm_kernel`` is what a ladder entry gets when it asks for no
//: floor, and its attribute is ``__launch_bounds__(THREADS)`` -- the same token
//: sequence the single kernel carried before this split, so ptxas sees exactly
//: what it saw. ``tests/test_int8_launch_bounds_default.py`` is the gate.
//:
//: ``arbi_i8_gemm_kernel_mb`` adds the residency floor an entry ASKED for. It is
//: instantiated only from the discarded-statement's live branch in
//: ``arbi_i8_launch_wg``, so an entry at ``MINBLK == 1`` does not compile a
//: second copy of anything.
//:
//: A REQUEST, NOT A PROMISE: ptxas meets the floor by spilling if it must, and
//: `tools/int8_gemm/ptxas_regs.py` is what says which it did. On the served
//: 16x64 decode arm at 4 bits it does not spill -- 122 registers become 80,
//: which is four resident blocks becoming six.
#define EXL3_I8_BODY_ARGS                                                          \
    BITS, CB, TILE_M, TILE_N, TILE_K, WARPS_M, WARPS_N, STAGES, SWIZZLE,           \
        NULL_DECODE, SHFL_NB, ELIDE_CLAMP, DBUF, FOLD_HAD, FOLD_F32, GROUP_SCALE,  \
        GROUP_W, ACC_MODE, ILV, WGROUP_W, WU8, WMIN, WIFOLD, WMIN2, MIN2_MODE,     \
        WSIGNED, WD_W, MIN2_ZUP, STREAM_K, WMIN2_U8, BAHEAD, WARPSPEC, WQB, EPI, FOLDV, \
        MIN2_TAIL

#define EXL3_I8_BODY_CALL                                                          \
    A, B, a_scale, C, svh, M, K, N, ldc, nt_full, w_scale, a_ld, w_gscale, w_gq,   \
        w_gm, a_rowsum, a_rsum16, w_gz, w_d, sk_part, sk_tile, w_dmin

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, bool DBUF = false, bool FOLD_HAD = false,
          bool FOLD_F32 = false, bool GROUP_SCALE = false, int GROUP_W = 128,
          int ACC_MODE = 1, int ILV = 0, int WGROUP_W = 0, bool WU8 = false,
          bool WMIN = false, bool WIFOLD = false, bool WMIN2 = false,
          int MIN2_MODE = 0, bool WSIGNED = false, int WD_W = 0,
          int MIN2_ZUP = 0, int MINBLK = 1, bool STREAM_K = false,
          bool WMIN2_U8 = false, int BAHEAD = 0, bool WARPSPEC = false, int WQB = 8,
          int EPI = 0, int FOLDV = 0, bool MIN2_TAIL = false, bool LORA = false,
          bool IDV2 = false, bool SPLITK = false, bool WSPLIT = false>
__global__ EXL3_I8_LAUNCH_BOUNDS(32 * WARPS_M * WARPS_N, MINBLK)
void arbi_i8_gemm_kernel(const int8_t* __restrict__ A, const uint32_t* __restrict__ B,
                         const float* __restrict__ a_scale, OutC C,
                         const half* __restrict__ svh,
                         int M, int K, int N, int ldc, int nt_full,
                         float w_scale, int a_ld,
                         const half* __restrict__ w_gscale,
                         const uint8_t* __restrict__ w_gq,
                         const uint8_t* __restrict__ w_gm,
                         const float* __restrict__ a_rowsum,
                         const half* __restrict__ a_rsum16,
                         const half* __restrict__ w_gz,
                         const half* __restrict__ w_d,
                         int* __restrict__ sk_part,
                         int* __restrict__ sk_tile,
                         const half* __restrict__ w_dmin)
{
    //: A programmatic launch (`ARBI_PDL_LAUNCH`, sm_90+) waits inside the body
    //: (`PDL_EARLY_W`), after the weight loads nothing upstream writes.
    //: WSPLIT: the weight-only split operands (SPLIT == 2) for a fidelity-refused
    //: dense linear; a twin, so every other instantiation compiles as before.
    arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, /*SPLIT=*/WSPLIT ? 2 : 0, LORA, IDV2, SPLITK>(
        EXL3_I8_BODY_CALL);
    //: Dependents launch only over this grid's tail, never beside its mainloop.
    arbi_pdl_release();
}

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE, bool SHFL_NB, bool ELIDE_CLAMP,
          bool DBUF, bool FOLD_HAD, bool FOLD_F32, bool GROUP_SCALE, int GROUP_W,
          int ACC_MODE, int ILV, int WGROUP_W, bool WU8, bool WMIN, bool WIFOLD,
          bool WMIN2, int MIN2_MODE, bool WSIGNED, int WD_W, int MIN2_ZUP,
          int MINBLK, bool STREAM_K, bool WMIN2_U8, int BAHEAD = 0,
          bool WARPSPEC = false, int WQB = 8, int EPI = 0, int FOLDV = 0,
          bool MIN2_TAIL = false, bool LORA = false, bool IDV2 = false, bool SPLITK = false,
          bool WSPLIT = false>
__global__ __launch_bounds__(32 * WARPS_M * WARPS_N, MINBLK)
void arbi_i8_gemm_kernel_mb(const int8_t* __restrict__ A, const uint32_t* __restrict__ B,
                         const float* __restrict__ a_scale, OutC C,
                         const half* __restrict__ svh,
                         int M, int K, int N, int ldc, int nt_full,
                         float w_scale, int a_ld,
                         const half* __restrict__ w_gscale,
                         const uint8_t* __restrict__ w_gq,
                         const uint8_t* __restrict__ w_gm,
                         const float* __restrict__ a_rowsum,
                         const half* __restrict__ a_rsum16,
                         const half* __restrict__ w_gz,
                         const half* __restrict__ w_d,
                         int* __restrict__ sk_part,
                         int* __restrict__ sk_tile,
                         const half* __restrict__ w_dmin)
{
    //: A programmatic launch (`ARBI_PDL_LAUNCH`, sm_90+) waits inside the body
    //: (`PDL_EARLY_W`), after the weight loads nothing upstream writes.
    //: WSPLIT: the weight-only split operands (SPLIT == 2) for a fidelity-refused
    //: dense linear; a twin, so every other instantiation compiles as before.
    arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, /*SPLIT=*/WSPLIT ? 2 : 0, LORA, IDV2, SPLITK>(
        EXL3_I8_BODY_CALL);
    //: Dependents launch only over this grid's tail, never beside its mainloop.
    arbi_pdl_release();
}

