// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// GgufWeightLoader<GGUF_TYPE, Policy, TileN, TileK> conforming to the C++20
// WeightLoader concept for our composable 1-Wave Stream-K GEMM engine, plus
// high-roofline register-tiled K-slice runners for core GGUF types:
//   - Q4_K (GGML type 12): 4-bit bitstream, group=32, block=256, uint8 sub_scale,
//     6-bit split-packed sub_min + fp16 d/dmin.
//   - Q6_K (GGML type 14): 6-bit bitstream, group=16, block=256, bias=32, int8 sub_scale + fp16 d.
//   - Q8_0 (GGML type  8): 8-bit bitstream, group=32, block=32,  bias=128, fp16 d.
//   - Q5_K (GGML type 13): 5-bit bitstream, group=32, block=256, uint8 sub_scale,
//     6-bit split-packed sub_min + fp16 d/dmin (Q4_K's scale side).
//   - IQ4_XS (GGML type 23): 4-bit nibble tile of IQ4NL codebook indices, group=32,
//     block=256, int8 sub_scale + fp16 d.
//   - IQ4_NL (GGML type 20): 4-bit nibble tile of IQ4NL codebook indices, group=32,
//     block=32, fp16 d (Q8_0's scale side).
//   - Q3_K (GGML type 11): 3-bit bitstream, group=16, block=256, bias=4, int8 sub_scale
//     + fp16 d (Q6_K's scale side).
//   - IQ3_S (21), IQ3_XXS (18): nibble tile of their codebook's indices, group=32;
//     IQ2_XS (17), IQ2_S (22), IQ1_M (29): the same at group=16. All block=256 with the
//     odd-form byte sub-scale (`2*code + 1`, read unsigned) and ggml's value_scale folded
//     into d.
//   - IQ2_XXS (16): the 64-byte quad-record grid tile, gathered through the int8 GEMM's
//     own rank table, group=32, block=256, odd-form byte sub-scale, value_scale 1/8.
//   - Q2_K (GGML type 10): 2-bit bitstream, group=16, block=256, 4-bit nibble-pair
//     sub_scale, 6-bit split-packed sub_min + fp16 d/dmin (the per-16 min correction).
//
// Reads the exact existing repacked K-major 16x16 planes produced by
// `arbi_serve/weight_quant/gguf/repack.py` (zero repack format changes):
//   - qweight:   int16[K/16, N/16, 16*BITS] (viewed as uint32[K/16, N/16, 8*BITS])
//   - d:         float16[K/BLOCK_K, N]
//   - sub_scale: uint8[K/GROUP_K, N]       (raw uint8 when kSubSigned is false, int8 when
//                                           true, absent when the group is the block;
//                                           uint8[K/GROUP_K, N/2] nibble pairs, even column
//                                           low, when kSubNibble)
//   - dmin:      float16[K/BLOCK_K, N]     (kHasOffset types only)
//   - sub_min:   uint8[K/GROUP_K, N*6/8]   (kHasOffset types, 6-bit split-packed along N)
//   - a_rsum16:  float16[M, K/GROUP_K]     (kHasOffset types: the INT8 prep's per-group sums
//                                           of the integer codes, at the type's own group; the
//                                           min term scales each by its row's a_scale)
//
// Two-tier Tensor Core policy:
//   - Skinny verify (M = 1..16): MmaPolicyFp16 (m16n8k16 FP32 acc), exact FP16
//     integer weights, per-group FP32 `d * sub_scale` and `dmin * sub_min * a_rowsum`
//     folding, unrotated.
//   - Wide verify & prefill (M > 16, TILE_M = 32 / 64 / 128): MmaPolicyInt8
//     (m16n8k32 / m16n8k16 s8->s32), unrotated 1-plane per-(row, 128 of k) scaled INT8
//     activations (SIGMA-permuted inside each K=16 block) + exact FP32
//     `dmin * sub_min * a_rowsum` offset correction.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "dense/streamk/_streamk_mma_policy.cuh"
#include "dense/streamk/_streamk_weight_concept.cuh"
#include "moe/prefill/arbi_i8_decode.cuh"
#include "moe/prefill/arbi_i8_grid_tables.cuh"
#include "moe/prefill/gguf_grid_gather.cuh"

namespace arbi::streamk {

enum GgufType : int {
    GGUF_Q8_0 = 8,
    GGUF_Q2_K = 10,
    GGUF_Q3_K = 11,
    GGUF_Q4_K = 12,
    GGUF_Q5_K = 13,
    GGUF_Q6_K = 14,
    GGUF_IQ2_XXS = 16,
    GGUF_IQ2_XS = 17,
    GGUF_IQ3_XXS = 18,
    GGUF_IQ4_NL = 20,
    GGUF_IQ3_S = 21,
    GGUF_IQ2_S = 22,
    GGUF_IQ4_XS = 23,
    GGUF_IQ1_M = 29,
};

namespace gguf_detail {

// One row of `gguf/ggml_types.py`'s served spec, as the kernel reads it.
//   kBits:       bitstream field width, 4 for a nibble (LUT index) tile, the tile's width
//                LABEL for a grid tile (kTileWords = 8 * kBits either way).
//   kLutCb:      0, or the int8 GEMM codebook (`gguf_lut<CB>`) a nibble or grid tile's
//                index decodes through; the codebook values are int8, so the INT8 MMA
//                consumes them unscaled.
//   kGrid:       the tile is the IQ2_XXS quad-record grid gather (`gguf_grid_sel_iq2xxs`).
//   kValueScaleInv: ggml's fractional value factor (QuantSpec.value_scale = 1/inv), a
//                power of two folded into `d` where `d` is read, so it is exact.
//   kSubNibble:  the sub-scale plane is QuantSpec.sub_scale_bits = 4 nibble pairs
//                (`pack_nibble_pairs`): column n at byte n >> 1, shift 4 * (n & 1).
template <int BITS, int GROUP, int BLOCK, int BIAS, bool SUB, bool SUB_SIGNED, bool OFFSET,
          int LUT_CB = 0, bool GRID = false, int VSCALE_INV = 1, bool SUB_NIBBLE = false>
struct GgufTraitsBase {
    static constexpr int kBits = BITS;
    static constexpr int kGroupK = GROUP;
    static constexpr int kBlockK = BLOCK;
    static constexpr int kBias = BIAS;
    static constexpr bool kHasSubScale = SUB;
    static constexpr bool kSubSigned = SUB_SIGNED;
    static constexpr bool kHasOffset = OFFSET;
    static constexpr int kLutCb = LUT_CB;
    static constexpr bool kGrid = GRID;
    static constexpr bool kLut = LUT_CB != 0 && !GRID;
    static constexpr float kValueScale = 1.0f / static_cast<float>(VSCALE_INV);
    static constexpr bool kSubNibble = SUB_NIBBLE;
    // Groups per superblock: the min correction's d/dmin index is group / kGroupsPerBlock.
    static constexpr int kGroupsPerBlock = BLOCK / GROUP;
    static_assert(SUB == (GROUP < BLOCK), "a sub-scale plane exists exactly when group < block");
    static_assert(!SUB_NIBBLE || (SUB && !SUB_SIGNED), "a nibble sub-scale is an unsigned field");
    static_assert(!GRID || LUT_CB != 0, "a grid tile still decodes through a codebook");
};

template <int GGUF_TYPE>
struct GgufTraits;

//                                                  bits grp blk bias sub  signed offset lut                      grid  1/vs nibble
template <> struct GgufTraits<GGUF_Q8_0>    : GgufTraitsBase<8, 32,  32, 128, false, false, false> {};
template <> struct GgufTraits<GGUF_Q2_K>    : GgufTraitsBase<2, 16, 256,   0, true,  false, true,  0,                       false, 1,   true> {};
template <> struct GgufTraits<GGUF_Q3_K>    : GgufTraitsBase<3, 16, 256,   4, true,  true,  false> {};
template <> struct GgufTraits<GGUF_Q4_K>    : GgufTraitsBase<4, 32, 256,   0, true,  false, true> {};
template <> struct GgufTraits<GGUF_Q5_K>    : GgufTraitsBase<5, 32, 256,   0, true,  false, true> {};
template <> struct GgufTraits<GGUF_Q6_K>    : GgufTraitsBase<6, 16, 256,  32, true,  true,  false> {};
template <> struct GgufTraits<GGUF_IQ2_XXS> : GgufTraitsBase<2, 32, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ2,    true,  8> {};
template <> struct GgufTraits<GGUF_IQ2_XS>  : GgufTraitsBase<4, 16, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ2,    false, 8> {};
template <> struct GgufTraits<GGUF_IQ3_XXS> : GgufTraitsBase<4, 32, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ3XXS, false, 4> {};
template <> struct GgufTraits<GGUF_IQ4_NL>  : GgufTraitsBase<4, 32,  32,   0, false, false, false, EXL3_I8_CB_GGUF_IQ4> {};
template <> struct GgufTraits<GGUF_IQ3_S>   : GgufTraitsBase<4, 32, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ3S> {};
template <> struct GgufTraits<GGUF_IQ2_S>   : GgufTraitsBase<4, 16, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ2,    false, 8> {};
template <> struct GgufTraits<GGUF_IQ4_XS>  : GgufTraitsBase<4, 32, 256,   0, true,  true,  false, EXL3_I8_CB_GGUF_IQ4> {};
template <> struct GgufTraits<GGUF_IQ1_M>   : GgufTraitsBase<4, 16, 256,   0, true,  false, false, EXL3_I8_CB_GGUF_IQ1M,   false, 8> {};

// uint32 words one lane's fields span, and the first of them. A bitstream lane owns
// stream bits [8*kBits*t, 8*kBits*(t+1)): one word at 2 and 4 bits, a 64-bit window
// of two words at 3, 5, 6 and 8. A grid lane reads its quad's two-word record.
template <int GGUF_TYPE>
inline constexpr int kLaneWords =
    (GgufTraits<GGUF_TYPE>::kGrid || (GgufTraits<GGUF_TYPE>::kBits != 2 && GgufTraits<GGUF_TYPE>::kBits != 4))
        ? 2 : 1;

template <int GGUF_TYPE>
__host__ __device__ __forceinline__ constexpr int lane_word_index(int lane_id)
{
    if constexpr (GgufTraits<GGUF_TYPE>::kGrid) {
        return 2 * (lane_id >> 2);
    } else {
        return (GgufTraits<GGUF_TYPE>::kBits * lane_id) >> 2;
    }
}

// Offset of a two-word lane's second word from its first: 0 when the lane's bits end
// inside its first word at the tile's last word (Q3_K's lane 31), so no read leaves the
// tile -- the last tile of a tensor has nothing after it.
template <int GGUF_TYPE>
__host__ __device__ __forceinline__ constexpr int lane_word2_offset(int lane_id)
{
    return (lane_word_index<GGUF_TYPE>(lane_id) + 1 < 8 * GgufTraits<GGUF_TYPE>::kBits) ? 1 : 0;
}

// Four codebook indices in nibbles 0..3 of `sel4` -> four packed int8 codebook values.
template <int CB>
__device__ __forceinline__ uint32_t lut_i8x4(uint32_t sel4)
{
    using L = gguf_lut<CB>;
    return gguf_lut16_four(sel4, L::L0, L::L1, L::L2, L::L3);
}

// 4-byte cp.async, for a plane whose row stride is not a multiple of four elements.
__device__ __forceinline__ void cp_async_4(void* smem_dst, const void* gmem_src, bool pred)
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

// 8-byte cp.async: a nibble sub-scale row of a tile is TileN/2 bytes at a column offset of
// N/2 per group, which only N % 16 == 0 aligns, so 16-byte chunks cannot address it.
__device__ __forceinline__ void cp_async_8(void* smem_dst, const void* gmem_src, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    *reinterpret_cast<uint2*>(smem_dst) = pred ? *reinterpret_cast<const uint2*>(gmem_src) : make_uint2(0u, 0u);
#endif
}

// The CTA's shared-memory copy of the IQ2_XXS rank table (256 words), filled once per
// kernel by `stage_grid_ranks_smem` before any gather reads it. A shared read's short
// latency keeps the scheduler from hoisting each gather's table load ahead of the MMAs
// it overlaps, which a global (L1) read invites and pays for in registers.
__device__ __forceinline__ uint32_t* grid_ranks_smem()
{
    __shared__ uint32_t s_ranks[256];
    return s_ranks;
}

// Fill `grid_ranks_smem` for a grid type; nothing otherwise. The caller syncs after.
template <int GGUF_TYPE>
__device__ __forceinline__ void stage_grid_ranks_smem(int tid, int num_threads)
{
    if constexpr (GgufTraits<GGUF_TYPE>::kGrid) {
        const uint32_t* src = gguf_grid_ranks<EXL3_I8_CB_GGUF_IQ2XXS_GRID>::table();
        uint32_t* dst = grid_ranks_smem();
        for (int i = tid; i < 256; i += num_threads) {
            dst[i] = __ldg(src + i);
        }
    } else {
        (void)tid;
        (void)num_threads;
    }
}

// A lane's eight grid weights as two packed int8 words (elements 0..3, 4..7), through
// the int8 GEMM's own quad-record gather and its one-`prmt` signed decode. SmemRanks
// reads the rank table from `grid_ranks_smem` (the caller staged it), else from global.
template <int GGUF_TYPE, bool SmemRanks = false>
__device__ __forceinline__ void grid_i8x8(
    uint32_t& lo, uint32_t& hi, const uint32_t* __restrict__ tile, int lane_id)
{
    using Traits = GgufTraits<GGUF_TYPE>;
    static_assert(Traits::kGrid && Traits::kBits == 2,
                  "the 64-byte IQ2_XXS tile is the one grid tile served");
    using L = gguf_lut<Traits::kLutCb>;
    const uint32_t* ranks = SmemRanks
        ? grid_ranks_smem()
        : gguf_grid_ranks<EXL3_I8_CB_GGUF_IQ2XXS_GRID>::table();
    const uint32_t sel = gguf_grid_sel_iq2xxs(tile, lane_id, ranks);
    lo = gguf_grid_lut8s_four(sel, L::L0, L::L2);
    hi = gguf_grid_lut8s_four(sel >> 16, L::L0, L::L2);
}

// Four packed int8 -> two exact half2 (bytes 0,1 and bytes 2,3, low byte in the low
// half): XOR 0x80 makes each byte the unsigned `v + 128`, OR'd under FP16 1024.0
// it is exact, and one HADD2 of -(1024 + 128) recovers v.
__device__ __forceinline__ void i8x4_to_h2x2(uint32_t q, uint32_t& h01, uint32_t& h23)
{
    constexpr uint32_t kNegBiasH2 = 0xE480E480u;
    const uint32_t u = q ^ 0x80808080u;
    const uint32_t a = __byte_perm(u, 0x64646464u, 0x7170u);
    const uint32_t b = __byte_perm(u, 0x64646464u, 0x7372u);
    const __half2 ha = __hadd2(
        *reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&kNegBiasH2));
    const __half2 hb = __hadd2(
        *reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&kNegBiasH2));
    h01 = *reinterpret_cast<const uint32_t*>(&ha);
    h23 = *reinterpret_cast<const uint32_t*>(&hb);
}

// One lane's eight BITS-wide fields, MSB-first from bit (8*BITS*lane) mod 32 of the
// 64-bit window (w0:w1).
template <int BITS>
__device__ __forceinline__ void bitstream_fields(
    uint32_t (&v)[8], uint32_t w0, uint32_t w1, int lane_id)
{
    const uint64_t f = ((static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1))
        << ((8 * BITS * lane_id) & 31);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = static_cast<uint32_t>(f >> (64 - BITS * (i + 1))) & ((1u << BITS) - 1u);
    }
}

// A 2-bit lane's eight fields: its 16 bits are one half of word lane >> 1, the high
// half for an even lane (MSB-first stream), so no second word is read.
__device__ __forceinline__ void bitstream_fields_2b(uint32_t (&v)[8], uint32_t w, int lane_id)
{
    const uint32_t f = w << ((lane_id & 1) << 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (f >> (30 - 2 * i)) & 0x3u;
    }
}

// Exact integer-to-half2 conversion for two small unsigned fields `fa, fb` in [0..255]
// minus `BIAS` (`0x6400` is FP16 1024.0; integer fields OR'd into mantissa are exact).
// Uses constexpr FP16 -(1024 + BIAS) hex constants for single-instruction HADD2.
template <int BIAS>
__device__ __forceinline__ uint32_t gguf_value_h2(uint32_t fa, uint32_t fb)
{
    static_assert(BIAS >= 0 && BIAS < 1024, "FP16 1024.0 + field is exact only below 2048");
    // -(1024 + BIAS) in FP16: the unit in the last place at 1024 is 1, so BIAS adds to the bits.
    constexpr uint32_t kNegBiasH2 = (0xE400u + BIAS) * 0x10001u;
    const uint32_t u = 0x64006400u | fa | (fb << 16);
    const __half2 h = __hadd2(
        *reinterpret_cast<const __half2*>(&u),
        *reinterpret_cast<const __half2*>(&kNegBiasH2));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Transposed m16n8k16 FP16->FP32 MMA (weights on A [16 out_cols x 16 K], batch on B [16 K x 8 rows]).
__device__ __forceinline__ void mma_m16n8k16_f32_transposed(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Read a single 6-bit split-packed sub_min value for (group g, arbitrary col).
__device__ __forceinline__ float load_sub_min_6b_single(
    const uint8_t* __restrict__ sub_min, int N_dim, int g, int col)
{
    const size_t row = static_cast<size_t>(g) * (static_cast<size_t>(N_dim) * 6u / 8u);
    const unsigned lo_byte = __ldg(sub_min + row + (col >> 1));
    const unsigned hi_byte = __ldg(sub_min + row + (N_dim >> 1) + (col >> 2));
    const unsigned lo4 = (col & 1) ? (lo_byte >> 4) : (lo_byte & 0xFu);
    const unsigned hi2 = (hi_byte >> ((col & 3) * 2)) & 0x3u;
    return static_cast<float>(lo4 | (hi2 << 4));
}

// Unpack raw prefetched 16x16 GGUF bitstream words into transposed m16n8k16 A-fragment
// (a0 = cols 0..7 k=2t..2t+1, a1 = cols 8..15 k=2t..2t+1,
//  a2 = cols 0..7 k=2t+8..2t+9, a3 = cols 8..15 k=2t+8..2t+9).
// Exact zero-shuffle match to the existing K-major 16x16 GGUF bitstream layout!
template <int GGUF_TYPE>
__device__ __forceinline__ void unpack_words_fp16_transposed(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    uint32_t w0, uint32_t w1, int lane_id)
{
    using Traits = GgufTraits<GGUF_TYPE>;
    if constexpr (GGUF_TYPE == GGUF_Q4_K) {
        (void)w1;
        (void)lane_id;
        a0 = gguf_value_h2<Traits::kBias>((w0 >> 28) & 0xFu, (w0 >> 24) & 0xFu);
        a2 = gguf_value_h2<Traits::kBias>((w0 >> 20) & 0xFu, (w0 >> 16) & 0xFu);
        a1 = gguf_value_h2<Traits::kBias>((w0 >> 12) & 0xFu, (w0 >> 8) & 0xFu);
        a3 = gguf_value_h2<Traits::kBias>((w0 >> 4) & 0xFu, w0 & 0xFu);
    } else if constexpr (Traits::kLut) {
        (void)w1;
        (void)lane_id;
        i8x4_to_h2x2(lut_i8x4<Traits::kLutCb>(w0), a0, a2);
        i8x4_to_h2x2(lut_i8x4<Traits::kLutCb>(w0 >> 16), a1, a3);
    } else if constexpr (Traits::kBits == 2 || Traits::kBits == 3 || Traits::kBits == 5) {
        static_assert(!Traits::kGrid, "a grid tile is gathered from the tile, not from lane words");
        uint32_t v[8];
        if constexpr (Traits::kBits == 2) {
            (void)w1;
            bitstream_fields_2b(v, w0, lane_id);
        } else {
            bitstream_fields<Traits::kBits>(v, w0, w1, lane_id);
        }
        a0 = gguf_value_h2<Traits::kBias>(v[0], v[1]);
        a2 = gguf_value_h2<Traits::kBias>(v[2], v[3]);
        a1 = gguf_value_h2<Traits::kBias>(v[4], v[5]);
        a3 = gguf_value_h2<Traits::kBias>(v[6], v[7]);
    } else if constexpr (GGUF_TYPE == GGUF_Q6_K) {
        uint64_t f = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
        if (lane_id & 1) {
            f <<= 16;
        }
        a0 = gguf_value_h2<Traits::kBias>(
            static_cast<uint32_t>((f >> 58) & 0x3Fu), static_cast<uint32_t>((f >> 52) & 0x3Fu));
        a2 = gguf_value_h2<Traits::kBias>(
            static_cast<uint32_t>((f >> 46) & 0x3Fu), static_cast<uint32_t>((f >> 40) & 0x3Fu));
        a1 = gguf_value_h2<Traits::kBias>(
            static_cast<uint32_t>((f >> 34) & 0x3Fu), static_cast<uint32_t>((f >> 28) & 0x3Fu));
        a3 = gguf_value_h2<Traits::kBias>(
            static_cast<uint32_t>((f >> 22) & 0x3Fu), static_cast<uint32_t>((f >> 16) & 0x3Fu));
    } else {
        static_assert(GGUF_TYPE == GGUF_Q8_0, "no unpack for this GGUF type");
        (void)lane_id;
        a0 = gguf_value_h2<Traits::kBias>((w0 >> 24) & 0xFFu, (w0 >> 16) & 0xFFu);
        a2 = gguf_value_h2<Traits::kBias>((w0 >> 8) & 0xFFu, w0 & 0xFFu);
        a1 = gguf_value_h2<Traits::kBias>((w1 >> 24) & 0xFFu, (w1 >> 16) & 0xFFu);
        a3 = gguf_value_h2<Traits::kBias>((w1 >> 8) & 0xFFu, w1 & 0xFFu);
    }
}

// Stage up to TileM (8 or 16) activation rows of length 128 directly from BF16/FP16 X
// into bank-conflict-free SMEM sB[TileM][136] as FP16, optionally computing exact
// per-RowsumGroupK FP32 rowsums in sRowsum[128 / RowsumGroupK][TileM] in the same warp
// pass (zero separate prep kernel!). A lane holds 4 consecutive k, so a group is
// RowsumGroupK / 4 adjacent lanes.
template <typename ActT, int TileM, int NumWarps, bool ComputeRowsum, int RowsumGroupK = 32>
__device__ __forceinline__ void stage_b_k128_gguf(
    __half* __restrict__ sB,
    float* __restrict__ sRowsum,
    const ActT* __restrict__ X,
    int ld_x,
    int row_base,
    int m_valid,
    int k_start,
    int K,
    int warp_id,
    int lane_id)
{
    constexpr int kSmemStride = 136;  // 128 + 8 halfs -> 32-bank conflict-free
    const int k_off = k_start + lane_id * 4;
    const bool k_in = (k_off + 3) < K;

    #pragma unroll
    for (int r = warp_id; r < TileM; r += NumWarps) {
        if (r < m_valid && k_in) {
            const ActT* xr = X + static_cast<int64_t>(row_base + r) * ld_x + k_off;
            float v0, v1, v2, v3;
            uint2 packed;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                const uint2 raw = *reinterpret_cast<const uint2*>(xr);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
                const __half2 o0 = __floats2half2_rn(v0, v1);
                const __half2 o1 = __floats2half2_rn(v2, v3);
                packed.x = *reinterpret_cast<const uint32_t*>(&o0);
                packed.y = *reinterpret_cast<const uint32_t*>(&o1);
                if constexpr (ComputeRowsum) {
                    const float2 q0 = __half22float2(o0);
                    const float2 q1 = __half22float2(o1);
                    v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
                }
            } else {
                packed = *reinterpret_cast<const uint2*>(xr);
                if constexpr (ComputeRowsum) {
                    const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
                    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
                    v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
                }
            }
            *reinterpret_cast<uint2*>(sB + r * kSmemStride + lane_id * 4) = packed;
            if constexpr (ComputeRowsum) {
                static_assert(RowsumGroupK == 16 || RowsumGroupK == 32, "rowsum group is 16 or 32");
                constexpr int kLanes = RowsumGroupK / 4;
                float s = (v0 + v1) + (v2 + v3);
                if constexpr (kLanes == 8) {
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                }
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if ((lane_id & (kLanes - 1)) == 0) {
                    sRowsum[(lane_id / kLanes) * TileM + r] = s;
                }
            }
        }
    }
}

// The INT8 min prologue's fp16 operand. The prep stores per-group CODE sums (the integer codes,
// so no activation magnitude can overflow them), and the min term is codesum * a_scale[kt, row]
// with one activation scale per K=128 tile. One fp16 MMA spans several tiles, so the operand
// carries the scale normalised by a per-row power of two R >= every a_scale of the row:
// |codesum * a_scale / R| <= 127 * G stays in fp16 range whatever the activation, and the
// prologue's accumulator is multiplied back by R, exactly.
// sR[r] = R and sR[TileM + r] = 1 / R; the exponent floor keeps 1 / R finite for an all-tiny row.
template <int TileM, int NumThreads>
__device__ __forceinline__ void stage_min_row_bounds(
    float* __restrict__ sR,
    const float* __restrict__ a_scale,
    int M_total,
    int row_base,
    int m_valid,
    int K,
    int tid)
{
    const int nkt = K >> 7;
    for (int r = tid; r < TileM; r += NumThreads) {
        float mx = 0.0f;
        if (r < m_valid) {
            const float* p = a_scale + row_base + r;
            for (int kt = 0; kt < nkt; ++kt) {
                mx = fmaxf(mx, __ldg(p + static_cast<int64_t>(kt) * M_total));
            }
        }
        int e = 0;
        if (mx > 0.0f) {
            frexpf(mx, &e);
        }
        e = max(e, -64);
        sR[r] = ldexpf(1.0f, e);
        sR[TileM + r] = ldexpf(1.0f, -e);
    }
}

// In place over a staged [TileM, Width] block of code sums starting at group g0: each becomes
// codesum * a_scale[kt(g), row] / R[row] (see stage_min_row_bounds). A pair of adjacent groups
// never straddles a K=128 tile (128 / G is 4 or 8), so it shares one scale. Rows past m_valid
// and groups past ng were zero-filled by the copy and stay zero.
template <int TileM, int Width, int Stride, int GroupK, int NumThreads>
__device__ __forceinline__ void scale_min_code_sums(
    __half* __restrict__ sA,
    const float* __restrict__ sR,
    const float* __restrict__ a_scale,
    int M_total,
    int row_base,
    int m_valid,
    int g0,
    int ng,
    int tid)
{
    static_assert(Width % 2 == 0 && (128 / GroupK) % 2 == 0, "a scaled pair shares one K=128 tile");
    constexpr int kPairs = Width / 2;
    for (int i = tid; i < TileM * kPairs; i += NumThreads) {
        const int r = i / kPairs;
        const int j = 2 * (i - r * kPairs);
        const int g = g0 + j;
        if (r >= m_valid || g >= ng) continue;
        const float s = __ldg(a_scale + static_cast<int64_t>((g * GroupK) >> 7) * M_total + row_base + r)
                      * sR[TileM + r];
        __half2* p = reinterpret_cast<__half2*>(sA + r * Stride + j);
        const float2 c = __half22float2(*p);
        *p = __floats2half2_rn(c.x * s, c.y * s);
    }
}

// Zero unused rows [m_valid..TileM-1] of sB and sRowsum once at kernel/unit entry.
template <int TileM, bool ComputeRowsum, int RowsumGroupK = 32>
__device__ __forceinline__ void zero_unused_b_rows_gguf(
    __half* __restrict__ sB,
    float* __restrict__ sRowsum,
    int m_valid,
    int tid,
    int num_threads)
{
    constexpr int kSmemStride = 136;
    const int start_row = (m_valid < TileM) ? m_valid : TileM;
    const int total_u2 = (TileM - start_row) * 32;  // 128 halfs = 32 uint2 per row
    for (int idx = tid; idx < total_u2; idx += num_threads) {
        const int r = start_row + (idx >> 5);
        const int c4 = (idx & 31) << 2;
        *reinterpret_cast<uint2*>(sB + r * kSmemStride + c4) = uint2{0u, 0u};
    }
    if constexpr (ComputeRowsum) {
        for (int r = start_row + tid; r < TileM; r += num_threads) {
            #pragma unroll
            for (int gi = 0; gi < 128 / RowsumGroupK; ++gi) {
                sRowsum[gi * TileM + r] = 0.0f;
            }
        }
    }
}

// Root merge of `cnt` Stream-K FP32 partial slots directly to BF16 output C (zero acc_smem!).
template <int TileM, int TileN, int FanIn>
__device__ __forceinline__ void merge_partial_slots_to_bf16(
    const float* __restrict__ partial_acc,
    int slot_elems,
    const int* __restrict__ s_x,
    int cnt,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int m_start,
    int n_start,
    int tid,
    int num_threads)
{
    constexpr int kTileElems = TileM * TileN;
    if constexpr ((TileN & 3) == 0) {
        if (((n_start & 3) == 0) && ((N & 3) == 0) && ((slot_elems & 3) == 0)) {
            constexpr int kVec4PerRow = TileN / 4;
            constexpr int kTotalVec4 = TileM * kVec4PerRow;
            const int slot_vec4 = slot_elems / 4;
            const float4* base4 = reinterpret_cast<const float4*>(partial_acc);
            for (int e = tid; e < kTotalVec4; e += num_threads) {
                const int r = e / kVec4PerRow;
                const int c4 = (e % kVec4PerRow) * 4;
                const int gr = m_start + r;
                const int gc = n_start + c4;
                if (gr < M && gc + 3 < N) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int k = 0; k < FanIn; ++k) {
                        if (k < cnt) {
                            const float4 v = __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + e);
                            acc.x += v.x;
                            acc.y += v.y;
                            acc.z += v.z;
                            acc.w += v.w;
                        }
                    }
                    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                        C + static_cast<int64_t>(gr) * N + gc);
                    dst2[0] = __floats2bfloat162_rn(acc.x, acc.y);
                    dst2[1] = __floats2bfloat162_rn(acc.z, acc.w);
                }
            }
            return;
        }
    }
    for (int e = tid; e < kTileElems; e += num_threads) {
        const int r = e / TileN;
        const int c = e % TileN;
        const int gr = m_start + r;
        const int gc = n_start + c;
        if (gr < M && gc < N) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < FanIn; ++k) {
                if (k < cnt) {
                    acc += __ldcg(partial_acc + static_cast<int64_t>(s_x[k]) * slot_elems + e);
                }
            }
            C[static_cast<int64_t>(gr) * N + gc] = __float2bfloat16_rn(acc);
        }
    }
}

// Half-width K=16 INT8 MMA (sm_80+) used by per-16 scale groups (Q6_K) under MmaPolicyInt8.
__device__ __forceinline__ void mma_m16n8k16_s8(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0, const int32_t (&c)[4])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a0;
    (void)a1;
    (void)b0;
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

// Read two adjacent 6-bit split-packed sub_min values for (group g, even col0 and col0+1)
// in 2 byte loads instead of 4 (`col0` is always even: (lane & 3) * 2).
__device__ __forceinline__ float2 load_sub_min_6b_pair(
    const uint8_t* __restrict__ sub_min, int N_dim, int g, int col0)
{
    const size_t row = static_cast<size_t>(g) * (static_cast<size_t>(N_dim) * 6u / 8u);
    const unsigned lo_byte = sub_min[row + (col0 >> 1)];
    const unsigned hi_byte = sub_min[row + (N_dim >> 1) + (col0 >> 2)];
    const int hi_sh = (col0 & 2) << 1;  // 0 if col0%4==0, 4 if col0%4==2
    const unsigned m0 = (lo_byte & 0xFu) | (((hi_byte >> hi_sh) & 0x3u) << 4);
    const unsigned m1 = (lo_byte >> 4) | (((hi_byte >> (hi_sh + 2)) & 0x3u) << 4);
    return make_float2(static_cast<float>(m0), static_cast<float>(m1));
}

// XOR-swizzled SMEM load of AFrag via ldmatrix.x4 (zero bank conflicts).
// Works identically for MmaPolicyFp16 (TileK=128 -> 256B/row) and MmaPolicyInt8 (128B/row).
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

// Unpack one 16x16 K-major GGUF bitstream tile for `lane_id` into two FP16 BFrags
// covering columns 0..7 (`b_lo`) and 8..15 (`b_hi`) of the 16x16 tile.
template <int GGUF_TYPE>
__device__ __forceinline__ void unpack_16x16_tile_fp16(
    MmaPolicyFp16::BFrag& b_lo,
    MmaPolicyFp16::BFrag& b_hi,
    const uint32_t* __restrict__ tile_u32,
    int lane_id)
{
    using Traits = GgufTraits<GGUF_TYPE>;
    if constexpr (GGUF_TYPE == GGUF_Q4_K) {
        // 4 bits * 8 fields = 32 bits per lane: lane owns exactly tile_u32[lane_id].
        const uint32_t w = tile_u32[lane_id];
        const uint32_t v0 = (w >> 28) & 0xFu;
        const uint32_t v1 = (w >> 24) & 0xFu;
        const uint32_t v2 = (w >> 20) & 0xFu;
        const uint32_t v3 = (w >> 16) & 0xFu;
        const uint32_t v4 = (w >> 12) & 0xFu;
        const uint32_t v5 = (w >> 8) & 0xFu;
        const uint32_t v6 = (w >> 4) & 0xFu;
        const uint32_t v7 = w & 0xFu;
        b_lo.r[0] = gguf_value_h2<Traits::kBias>(v0, v1);
        b_lo.r[1] = gguf_value_h2<Traits::kBias>(v2, v3);
        b_hi.r[0] = gguf_value_h2<Traits::kBias>(v4, v5);
        b_hi.r[1] = gguf_value_h2<Traits::kBias>(v6, v7);
    } else if constexpr (Traits::kGrid) {
        uint32_t lo, hi;
        grid_i8x8<GGUF_TYPE>(lo, hi, tile_u32, lane_id);
        i8x4_to_h2x2(lo, b_lo.r[0], b_lo.r[1]);
        i8x4_to_h2x2(hi, b_hi.r[0], b_hi.r[1]);
    } else if constexpr (Traits::kLut) {
        // Nibble tile: lane owns tile_u32[lane_id], element e in nibble e.
        const uint32_t w = tile_u32[lane_id];
        i8x4_to_h2x2(lut_i8x4<Traits::kLutCb>(w), b_lo.r[0], b_lo.r[1]);
        i8x4_to_h2x2(lut_i8x4<Traits::kLutCb>(w >> 16), b_hi.r[0], b_hi.r[1]);
    } else if constexpr (Traits::kBits == 2 || Traits::kBits == 3 || Traits::kBits == 5) {
        // 8*kBits bits per lane from word (kBits*lane)/4: half a word at 2 bits, else a
        // two-word window.
        const int wi = lane_word_index<GGUF_TYPE>(lane_id);
        uint32_t v[8];
        if constexpr (Traits::kBits == 2) {
            bitstream_fields_2b(v, tile_u32[wi], lane_id);
        } else {
            bitstream_fields<Traits::kBits>(
                v, tile_u32[wi], tile_u32[wi + lane_word2_offset<GGUF_TYPE>(lane_id)], lane_id);
        }
        b_lo.r[0] = gguf_value_h2<Traits::kBias>(v[0], v[1]);
        b_lo.r[1] = gguf_value_h2<Traits::kBias>(v[2], v[3]);
        b_hi.r[0] = gguf_value_h2<Traits::kBias>(v[4], v[5]);
        b_hi.r[1] = gguf_value_h2<Traits::kBias>(v[6], v[7]);
    } else if constexpr (GGUF_TYPE == GGUF_Q6_K) {
        // 6 bits * 8 fields = 48 bits per lane: starts at word (3*lane)/2, offset (lane&1)*16.
        const int wi = (3 * lane_id) >> 1;
        const uint32_t w0 = tile_u32[wi];
        const uint32_t w1 = tile_u32[wi + 1];
        uint64_t f = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
        if (lane_id & 1) {
            f <<= 16;
        }
        const uint32_t v0 = static_cast<uint32_t>((f >> 58) & 0x3Fu);
        const uint32_t v1 = static_cast<uint32_t>((f >> 52) & 0x3Fu);
        const uint32_t v2 = static_cast<uint32_t>((f >> 46) & 0x3Fu);
        const uint32_t v3 = static_cast<uint32_t>((f >> 40) & 0x3Fu);
        const uint32_t v4 = static_cast<uint32_t>((f >> 34) & 0x3Fu);
        const uint32_t v5 = static_cast<uint32_t>((f >> 28) & 0x3Fu);
        const uint32_t v6 = static_cast<uint32_t>((f >> 22) & 0x3Fu);
        const uint32_t v7 = static_cast<uint32_t>((f >> 16) & 0x3Fu);
        b_lo.r[0] = gguf_value_h2<Traits::kBias>(v0, v1);
        b_lo.r[1] = gguf_value_h2<Traits::kBias>(v2, v3);
        b_hi.r[0] = gguf_value_h2<Traits::kBias>(v4, v5);
        b_hi.r[1] = gguf_value_h2<Traits::kBias>(v6, v7);
    } else {
        static_assert(GGUF_TYPE == GGUF_Q8_0, "no unpack for this GGUF type");
        // GGUF_Q8_0: 8 bits * 8 fields = 64 bits per lane: tile_u32[2*lane], tile_u32[2*lane+1].
        const uint32_t w0 = tile_u32[2 * lane_id];
        const uint32_t w1 = tile_u32[2 * lane_id + 1];
        const uint32_t v0 = (w0 >> 24) & 0xFFu;
        const uint32_t v1 = (w0 >> 16) & 0xFFu;
        const uint32_t v2 = (w0 >> 8) & 0xFFu;
        const uint32_t v3 = w0 & 0xFFu;
        const uint32_t v4 = (w1 >> 24) & 0xFFu;
        const uint32_t v5 = (w1 >> 16) & 0xFFu;
        const uint32_t v6 = (w1 >> 8) & 0xFFu;
        const uint32_t v7 = w1 & 0xFFu;
        b_lo.r[0] = gguf_value_h2<Traits::kBias>(v0, v1);
        b_lo.r[1] = gguf_value_h2<Traits::kBias>(v2, v3);
        b_hi.r[0] = gguf_value_h2<Traits::kBias>(v4, v5);
        b_hi.r[1] = gguf_value_h2<Traits::kBias>(v6, v7);
    }
}

// Unpack one 16x16 K-major GGUF bitstream tile for `lane_id` into two packed 4xint8 words:
// `lo_i8` (cols 0..7, k rows {2a, 2a+1, 2a+8, 2a+9}) and `hi_i8` (cols 8..15).
// Matches MmaPolicyInt8 B-fragment when activations are SIGMA-permuted per 16 K elements.
template <int GGUF_TYPE>
__device__ __forceinline__ void unpack_16x16_tile_i8(
    uint32_t& lo_i8,
    uint32_t& hi_i8,
    const uint32_t* __restrict__ tile_u32,
    int lane_id)
{
    if constexpr (GGUF_TYPE == GGUF_Q4_K) {
        const uint32_t w = tile_u32[lane_id];
        const uint32_t lo_02 = (__byte_perm(w, 0u, 0x4243u) >> 4) & 0x000F000Fu;
        const uint32_t lo_13 = __byte_perm(w, 0u, 0x2434u) & 0x0F000F00u;
        lo_i8 = lo_02 | lo_13;
        const uint32_t hi_02 = (__byte_perm(w, 0u, 0x4041u) >> 4) & 0x000F000Fu;
        const uint32_t hi_13 = __byte_perm(w, 0u, 0x0414u) & 0x0F000F00u;
        hi_i8 = hi_02 | hi_13;
    } else if constexpr (GgufTraits<GGUF_TYPE>::kGrid) {
        grid_i8x8<GGUF_TYPE, true>(lo_i8, hi_i8, tile_u32, lane_id);
    } else if constexpr (GgufTraits<GGUF_TYPE>::kLut) {
        // The codebook values are int8 already, so the MMA consumes them unscaled.
        constexpr int kCb = GgufTraits<GGUF_TYPE>::kLutCb;
        const uint32_t w = tile_u32[lane_id];
        lo_i8 = lut_i8x4<kCb>(w);
        hi_i8 = lut_i8x4<kCb>(w >> 16);
    } else if constexpr (GgufTraits<GGUF_TYPE>::kBits == 2 || GgufTraits<GGUF_TYPE>::kBits == 3
                         || GgufTraits<GGUF_TYPE>::kBits == 5) {
        constexpr uint32_t kB = static_cast<uint32_t>(GgufTraits<GGUF_TYPE>::kBias);
        const int wi = lane_word_index<GGUF_TYPE>(lane_id);
        uint32_t v[8];
        if constexpr (GgufTraits<GGUF_TYPE>::kBits == 2) {
            bitstream_fields_2b(v, tile_u32[wi], lane_id);
        } else {
            bitstream_fields<GgufTraits<GGUF_TYPE>::kBits>(
                v, tile_u32[wi], tile_u32[wi + lane_word2_offset<GGUF_TYPE>(lane_id)], lane_id);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (v[i] - kB) & 0xFFu;
        lo_i8 = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24);
        hi_i8 = v[4] | (v[5] << 8) | (v[6] << 16) | (v[7] << 24);
    } else if constexpr (GGUF_TYPE == GGUF_Q6_K) {
        const int wi = (3 * lane_id) >> 1;
        const uint32_t w0 = tile_u32[wi];
        const uint32_t w1 = tile_u32[wi + 1];
        uint64_t f = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
        if (lane_id & 1) {
            f <<= 16;
        }
        const uint32_t v0 = (static_cast<uint32_t>((f >> 58) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v1 = (static_cast<uint32_t>((f >> 52) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v2 = (static_cast<uint32_t>((f >> 46) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v3 = (static_cast<uint32_t>((f >> 40) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v4 = (static_cast<uint32_t>((f >> 34) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v5 = (static_cast<uint32_t>((f >> 28) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v6 = (static_cast<uint32_t>((f >> 22) & 0x3Fu) - 32u) & 0xFFu;
        const uint32_t v7 = (static_cast<uint32_t>((f >> 16) & 0x3Fu) - 32u) & 0xFFu;
        lo_i8 = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
        hi_i8 = v4 | (v5 << 8) | (v6 << 16) | (v7 << 24);
    } else {
        static_assert(GGUF_TYPE == GGUF_Q8_0, "no unpack for this GGUF type");
        // GGUF_Q8_0: reverse big-endian byte order and XOR 0x80 to subtract bias 128.
        const uint32_t w0 = tile_u32[2 * lane_id];
        const uint32_t w1 = tile_u32[2 * lane_id + 1];
        lo_i8 = __byte_perm(w0, 0u, 0x0123u) ^ 0x80808080u;
        hi_i8 = __byte_perm(w1, 0u, 0x0123u) ^ 0x80808080u;
    }
}

}  // namespace gguf_detail

// ---------------------------------------------------------------------------
// GgufWeightLoader<GGUF_TYPE, Policy, TileN, TileK>
// Conforms to C++20 WeightLoader concept for every GgufTraits type across both
// MmaPolicyFp16 (skinny verify M <= 16) and MmaPolicyInt8 (wide/prefill M > 16).
// ---------------------------------------------------------------------------
template <int GGUF_TYPE, typename Policy, int TileN, int TileK = 128>
struct GgufWeightLoader {
    using MmaPolicy = Policy;
    using Traits = gguf_detail::GgufTraits<GGUF_TYPE>;

    static constexpr int kGgufType = GGUF_TYPE;
    static constexpr int kBits = Traits::kBits;
    static constexpr int kGroupK = Traits::kGroupK;
    static constexpr int kBlockK = Traits::kBlockK;
    static constexpr int kBias = Traits::kBias;
    static constexpr bool kHasSubScale = Traits::kHasSubScale;
    static constexpr bool kSubSigned = Traits::kSubSigned;
    static constexpr bool kHasOffset = Traits::kHasOffset;
    static constexpr bool kSubNibble = Traits::kSubNibble;

    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static constexpr int kTilesN = TileN / 16;
    static constexpr int kTilesK = TileK / 16;
    static constexpr int kTileWords = 8 * kBits;
    static constexpr int kTileBytes = kTileWords * 4;
    static constexpr int kSmemBytes = kTilesK * kTilesN * kTileBytes;

    static_assert(TileK == 128, "GgufWeightLoader operates on TileK = 128 (4x K=32 groups)");
    static_assert(TileN % 16 == 0, "TileN must be a multiple of 16 (16x16 GGUF tiles)");
    static_assert(
        std::is_same_v<Policy, MmaPolicyFp16> || std::is_same_v<Policy, MmaPolicyInt8>,
        "GgufWeightLoader supports MmaPolicyFp16 and MmaPolicyInt8");

    const uint32_t* qweight = nullptr;   // [K/16, N/16, kTileWords]
    const __half* d = nullptr;           // [K/BLOCK_K, N]
    const uint8_t* sub_scale = nullptr;  // [K/GROUP_K, N] ([K/GROUP_K, N/2] when kSubNibble)
    const __half* dmin = nullptr;        // [K/BLOCK_K, N] (when kHasOffset)
    const uint8_t* sub_min = nullptr;    // [K/GROUP_K, N*6/8] (when kHasOffset)
    const float* a_scale = nullptr;      // [K/ScaleGroupK, M_total] (when MmaPolicyInt8)
    const __half* a_rsum16 = nullptr;    // [M_total, K/GROUP_K] row-major fp16 (when kHasOffset)
    int N_dim = 0;
    int K_dim = 0;
    int M_total = 0;

    // Cooperative 16B-aligned cp.async copy of [kTilesK, kTilesN] 16x16 tiles.
    // Global memory layout [K/16, N/16, kTileWords] makes each K-tile row of
    // kTilesN consecutive N-tiles 100% contiguous and coalesced.
    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int /*expert_id*/, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        constexpr int kChunksPerTile = kTileBytes / 16;
        constexpr int kChunksPerKRow = kTilesN * kChunksPerTile;
        constexpr int kTotalChunks = kTilesK * kChunksPerKRow;
        const int n_tiles_total = N >> 4;
        const int k_tiles_total = K >> 4;
        const int n_tile_base = n_start >> 4;
        const int k_tile_base = k_start >> 4;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_stage);

        auto chunk = [&](int c) {
            const int kt16 = c / kChunksPerKRow;
            const int rem = c % kChunksPerKRow;
            const int nt16 = rem / kChunksPerTile;
            const int gk16 = k_tile_base + kt16;
            const int gn16 = n_tile_base + nt16;
            const bool pred = (gk16 < k_tiles_total) && (gn16 < n_tiles_total);
            const uint32_t* src = qweight
                + (static_cast<int64_t>(gk16) * n_tiles_total + n_tile_base) * kTileWords
                + static_cast<int64_t>(rem) * 4;
            cp_async_16(dst_base + static_cast<size_t>(c) * 16u, src, pred);
        };
        if constexpr (kTileWords == 16) {
            // A 64-byte tile (IQ2_XXS, Q2_K) is one chunk per thread at TileN = 128; left
            // to the unroller, its per-thread addresses are hoisted live across the
            // mainloop, which spills the IMMA loop's registers (ptxas -warn-spills).
            #pragma unroll 1
            for (int c = tid; c < kTotalChunks; c += num_threads) chunk(c);
        } else {
            for (int c = tid; c < kTotalChunks; c += num_threads) chunk(c);
        }
    }

    // Unpack one pair of 8-column BFrags (16 columns total) for a 16x16 tile.
    __device__ __forceinline__ void unpack_pair_fp16(
        MmaPolicyFp16::BFrag& b_lo,
        MmaPolicyFp16::BFrag& b_hi,
        const void* smem_stage,
        int n_tile16,
        int k_tile16,
        int lane_id) const
    {
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(smem_stage)
            + (k_tile16 * kTilesN + n_tile16) * kTileWords;
        gguf_detail::unpack_16x16_tile_fp16<GGUF_TYPE>(b_lo, b_hi, tile, lane_id);
    }

    // Unpack one pair of 8-column INT8 BFrags (16 cols x 32 K) from two adjacent K=16 tiles.
    __device__ __forceinline__ void unpack_pair_int8(
        MmaPolicyInt8::BFrag& b_lo,
        MmaPolicyInt8::BFrag& b_hi,
        const void* smem_stage,
        int n_tile16,
        int k_step32,
        int lane_id) const
    {
        const uint32_t* base = reinterpret_cast<const uint32_t*>(smem_stage);
        const uint32_t* tile0 = base + ((2 * k_step32) * kTilesN + n_tile16) * kTileWords;
        const uint32_t* tile1 = base + ((2 * k_step32 + 1) * kTilesN + n_tile16) * kTileWords;
        gguf_detail::unpack_16x16_tile_i8<GGUF_TYPE>(b_lo.r[0], b_hi.r[0], tile0, lane_id);
        gguf_detail::unpack_16x16_tile_i8<GGUF_TYPE>(b_lo.r[1], b_hi.r[1], tile1, lane_id);
    }

    // WeightLoader concept method: single 8-col sub-tile unpack.
    __device__ __forceinline__ void unpack_to_mma_b(
        typename Policy::BFrag& b_frag, const void* smem_stage,
        int n_sub, int k_sub, int lane_id) const
    {
        const int n_tile16 = n_sub >> 1;
        typename Policy::BFrag b_lo, b_hi;
        if constexpr (std::is_same_v<Policy, MmaPolicyFp16>) {
            unpack_pair_fp16(b_lo, b_hi, smem_stage, n_tile16, k_sub, lane_id);
        } else {
            unpack_pair_int8(b_lo, b_hi, smem_stage, n_tile16, k_sub, lane_id);
        }
        b_frag = (n_sub & 1) ? b_hi : b_lo;
    }

    __device__ __forceinline__ float2 load_d_pair(int block_idx, int col0) const
    {
        if (col0 >= N_dim) return make_float2(0.0f, 0.0f);
        const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
            d + static_cast<int64_t>(block_idx) * N_dim + col0));
        const float2 v = __half22float2(h2);
        return make_float2(v.x * Traits::kValueScale, v.y * Traits::kValueScale);
    }

    __device__ __forceinline__ float2 load_dmin_pair(int block_idx, int col0) const
    {
        if constexpr (!kHasOffset) {
            return make_float2(0.0f, 0.0f);
        } else {
            if (col0 >= N_dim) return make_float2(0.0f, 0.0f);
            const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
                dmin + static_cast<int64_t>(block_idx) * N_dim + col0));
            return __half22float2(h2);
        }
    }

    // Columns col0 (even) and col0 + 1 of a nibble-pair plane: one byte, even column low.
    __device__ __forceinline__ uint32_t load_sub_nibble_byte(int group_idx, int col0) const
    {
        return __ldg(sub_scale + static_cast<int64_t>(group_idx) * (N_dim >> 1) + (col0 >> 1));
    }

    __device__ __forceinline__ float2 load_sub_scale_pair(int group_idx, int col0) const
    {
        if constexpr (!kHasSubScale) {
            return make_float2(1.0f, 1.0f);
        } else if constexpr (kSubNibble) {
            if (col0 >= N_dim) return make_float2(0.0f, 0.0f);
            const uint32_t b = load_sub_nibble_byte(group_idx, col0);
            return make_float2(static_cast<float>(b & 0xFu), static_cast<float>(b >> 4));
        } else {
            if (col0 >= N_dim) return make_float2(0.0f, 0.0f);
            const uint16_t raw2 = __ldg(reinterpret_cast<const uint16_t*>(
                sub_scale + static_cast<int64_t>(group_idx) * N_dim + col0));
            const uint8_t r0 = static_cast<uint8_t>(raw2 & 0xFFu);
            const uint8_t r1 = static_cast<uint8_t>(raw2 >> 8);
            if constexpr (kSubSigned) {
                return make_float2(
                    static_cast<float>(static_cast<int8_t>(r0)),
                    static_cast<float>(static_cast<int8_t>(r1)));
            } else {
                return make_float2(static_cast<float>(r0), static_cast<float>(r1));
            }
        }
    }

    __device__ __forceinline__ int2 load_sub_scale_i32_pair(int group_idx, int col0) const
    {
        if constexpr (!kHasSubScale) {
            return make_int2(1, 1);
        } else if constexpr (kSubNibble) {
            if (col0 >= N_dim) return make_int2(0, 0);
            const uint32_t b = load_sub_nibble_byte(group_idx, col0);
            return make_int2(static_cast<int32_t>(b & 0xFu), static_cast<int32_t>(b >> 4));
        } else {
            if (col0 >= N_dim) return make_int2(0, 0);
            const uint16_t raw2 = __ldg(reinterpret_cast<const uint16_t*>(
                sub_scale + static_cast<int64_t>(group_idx) * N_dim + col0));
            const uint8_t r0 = static_cast<uint8_t>(raw2 & 0xFFu);
            const uint8_t r1 = static_cast<uint8_t>(raw2 >> 8);
            if constexpr (kSubSigned) {
                return make_int2(
                    static_cast<int32_t>(static_cast<int8_t>(r0)),
                    static_cast<int32_t>(static_cast<int8_t>(r1)));
            } else {
                return make_int2(static_cast<int32_t>(r0), static_cast<int32_t>(r1));
            }
        }
    }

    __device__ __forceinline__ float2 load_sub_min_pair(int group_idx, int col0) const
    {
        if constexpr (!kHasOffset) {
            return make_float2(0.0f, 0.0f);
        } else {
            if (col0 >= N_dim) return make_float2(0.0f, 0.0f);
            return gguf_detail::load_sub_min_6b_pair(sub_min, N_dim, group_idx, col0);
        }
    }

    // WeightLoader concept method: scale + optional offset fold for one K-group.
    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const typename Policy::AccFrag& frag,
        int /*expert_id*/, int m_row0, int m_row1,
        int n_col0, int group_idx) const
    {
        const int block_idx = (group_idx * kGroupK) / kBlockK;
        const float2 dv = load_d_pair(block_idx, n_col0);
        const float2 sv = load_sub_scale_pair(group_idx, n_col0);
        const float sc0 = dv.x * sv.x;
        const float sc1 = dv.y * sv.y;
        if constexpr (std::is_same_v<Policy, MmaPolicyFp16>) {
            acc_f32[0] = fmaf(sc0, frag.r[0], acc_f32[0]);
            acc_f32[1] = fmaf(sc1, frag.r[1], acc_f32[1]);
            acc_f32[2] = fmaf(sc0, frag.r[2], acc_f32[2]);
            acc_f32[3] = fmaf(sc1, frag.r[3], acc_f32[3]);
        } else {
            const int g128 = (group_idx * kGroupK) >> 7;
            const float as0 = (a_scale != nullptr && m_row0 < M_total)
                            ? a_scale[static_cast<int64_t>(g128) * M_total + m_row0]
                            : 0.0f;
            const float as1 = (a_scale != nullptr && m_row1 < M_total)
                            ? a_scale[static_cast<int64_t>(g128) * M_total + m_row1]
                            : 0.0f;
            acc_f32[0] = fmaf(static_cast<float>(frag.r[0]), as0 * sc0, acc_f32[0]);
            acc_f32[1] = fmaf(static_cast<float>(frag.r[1]), as0 * sc1, acc_f32[1]);
            acc_f32[2] = fmaf(static_cast<float>(frag.r[2]), as1 * sc0, acc_f32[2]);
            acc_f32[3] = fmaf(static_cast<float>(frag.r[3]), as1 * sc1, acc_f32[3]);
        }
        if constexpr (kHasOffset) {
            const float2 dmv = load_dmin_pair(block_idx, n_col0);
            const float2 smv = load_sub_min_pair(group_idx, n_col0);
            const float off0 = dmv.x * smv.x;
            const float off1 = dmv.y * smv.y;
            const int ng = K_dim / kGroupK;
            float rs0 = (a_rsum16 != nullptr && m_row0 < M_total)
                      ? __half2float(a_rsum16[static_cast<int64_t>(m_row0) * ng + group_idx])
                      : 0.0f;
            float rs1 = (a_rsum16 != nullptr && m_row1 < M_total)
                      ? __half2float(a_rsum16[static_cast<int64_t>(m_row1) * ng + group_idx])
                      : 0.0f;
            if constexpr (!std::is_same_v<Policy, MmaPolicyFp16>) {
                // the INT8 prep's row sums are code sums: times the row's activation scale
                const int g128 = (group_idx * kGroupK) >> 7;
                rs0 *= (a_scale != nullptr && m_row0 < M_total)
                     ? a_scale[static_cast<int64_t>(g128) * M_total + m_row0] : 0.0f;
                rs1 *= (a_scale != nullptr && m_row1 < M_total)
                     ? a_scale[static_cast<int64_t>(g128) * M_total + m_row1] : 0.0f;
            }
            acc_f32[0] = fmaf(-off0, rs0, acc_f32[0]);
            acc_f32[1] = fmaf(-off1, rs0, acc_f32[1]);
            acc_f32[2] = fmaf(-off0, rs1, acc_f32[2]);
            acc_f32[3] = fmaf(-off1, rs1, acc_f32[3]);
        }
    }
};

// Compile-time verification that every GGUF type x both policies satisfy WeightLoader.
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q4_K, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q5_K, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q6_K, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q8_0, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ4_NL, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ4_XS, MmaPolicyFp16, 64, 128>>);

static_assert(WeightLoader<GgufWeightLoader<GGUF_Q4_K, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q5_K, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q6_K, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q8_0, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ4_NL, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ4_XS, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q3_K, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q3_K, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_XXS, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_XXS, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_XS, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_XS, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ3_XXS, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ3_XXS, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ3_S, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ3_S, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_S, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ2_S, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ1_M, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_IQ1_M, MmaPolicyInt8, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q2_K, MmaPolicyFp16, 64, 128>>);
static_assert(WeightLoader<GgufWeightLoader<GGUF_Q2_K, MmaPolicyInt8, 64, 128>>);

// ---------------------------------------------------------------------------
// SMEM sizing helper for v2 Zero-acc_smem Register-Epilogue INT8 Prefill Runner
// (pipeline SMEM + 64B scratch only — NO 64 KiB acc_smem buffer -> 2 CTAs/SM!)
// ---------------------------------------------------------------------------
template <int GGUF_TYPE, int TileM, int TileN, int Stages>
__host__ __device__ constexpr int gguf_streamk_int8_reg_smem_bytes()
{
    constexpr int kTileK = 128;
    constexpr int kASmem = TileM * kTileK;
    constexpr int kBSmem = GgufWeightLoader<GGUF_TYPE, MmaPolicyInt8, TileN, kTileK>::kSmemBytes;
    constexpr bool kStageScales = gguf_detail::GgufTraits<GGUF_TYPE>::kHasSubScale && (TileM >= 128);
    constexpr int kSubRowBytes = gguf_detail::GgufTraits<GGUF_TYPE>::kSubNibble ? TileN / 2 : TileN;
    constexpr int kSubSmem = kStageScales
        ? ((128 / gguf_detail::GgufTraits<GGUF_TYPE>::kGroupK) * kSubRowBytes)
        : 0;
    constexpr int kAScaleSmem = kStageScales ? (TileM * 4) : 0;
    constexpr int kStageBytes = ((kASmem + 15) & ~15) + kBSmem + kSubSmem + kAScaleSmem;
    return ((Stages * kStageBytes + 15) & ~15) + 64;
}

// ---------------------------------------------------------------------------
// v2 Skinny Verify Transposed m16n8k16 K-slice Runner (M = 1..16)
// ---------------------------------------------------------------------------
// Weights-on-A (16 output cols) / Batch-on-B (N=8 batch rows; 2 passes for TileM=16):
//   - Fuses BF16/FP16 -> FP16 staging + Q4_K rowsum directly into tiny SMEM
//     (ZERO separate prep_fp16 kernel launch, ZERO intermediate global buffers!).
//   - Streams repacked qweight directly from HBM/L2 with BAHEAD register prefetching
//     (100% coalesced 128B/192B/256B warp bursts, ZERO weight SMEM!).
//   - Register epilogue compatible with streamk_dense_drive_reg (ZERO acc_smem!).
template <int TileM, int TileN, int NumWarps, int GGUF_TYPE, typename ActT>
__device__ __forceinline__ void streamk_gguf_run_transposed_k_slice_reg(
    const ActT* __restrict__ X,
    int ld_x,
    int row_base,
    int m_valid,
    int n_start,
    int M,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ d,
    const uint8_t* __restrict__ sub_scale,
    const __half* __restrict__ dmin,
    const uint8_t* __restrict__ sub_min,
    __half* __restrict__ sB,
    float* __restrict__ sRowsum,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ partial_dst)
{
    using Traits = gguf_detail::GgufTraits<GGUF_TYPE>;
    static_assert(TileM == 8 || TileM == 16, "Transposed GGUF runner supports TileM=8 or 16");
    static_assert(TileN == NumWarps * 16, "Transposed GGUF runner uses 1 warp per 16 N cols");
    constexpr int kBatchPasses = TileM / 8;
    constexpr int kSmemStride = 136;
    constexpr int kStageElems = TileM * kSmemStride;
    constexpr int kRowsumStageElems = Traits::kHasOffset ? (128 / Traits::kGroupK) * TileM : 0;
    constexpr int kTileWords = 8 * Traits::kBits;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7 -> output col offset within 16-col warp tile
    const int t = lane & 3;   // 0..3 -> batch row pair (2*t, 2*t+1)
    const int n16 = (n_start >> 4) + warp;
    const int n_tiles_total = N >> 4;
    const int col0 = n_start + warp * 16 + g;
    const int col1 = col0 + 8;
    const bool col0_in = (col0 < N);
    const bool col1_in = (col1 < N);

    float f_acc[kBatchPasses][4];
    #pragma unroll
    for (int bp = 0; bp < kBatchPasses; ++bp) {
        f_acc[bp][0] = 0.0f;
        f_acc[bp][1] = 0.0f;
        f_acc[bp][2] = 0.0f;
        f_acc[bp][3] = 0.0f;
    }

    const int num_kt = k_tile_end - k_tile_start;
    if constexpr (Traits::kBlockK == 256 && Traits::kGroupK == 32) {
        // Per-32 superblock types (Q4_K, Q5_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS).
        // Cross-iteration register prefetch:
        // kt+1's qweight words, 4 sub_scale bytes (and sub_min bytes + dmin when the type
        // carries an offset) are issued before kt's MMAs so their latency overlaps the
        // activation staging, the unpack and the m16n8k16 MMAs.
        constexpr int kLW = gguf_detail::kLaneWords<GGUF_TYPE>;
        const int64_t row_stride = static_cast<int64_t>(n_tiles_total) * kTileWords;
        const int lane_word = gguf_detail::lane_word_index<GGUF_TYPE>(lane);
        const int lane_word2 = gguf_detail::lane_word2_offset<GGUF_TYPE>(lane);
        auto prefetch_sb_tile = [&](int kt_idx, uint32_t (&qw)[8][kLW], uint32_t& ss0_p,
                                    uint32_t& ss1_p, uint32_t& sm0_p, uint32_t& sm1_p,
                                    float& d0_o, float& d1_o, float& dm0_o, float& dm1_o) {
            const int kb = kt_idx >> 1;
            const int k16_b = kt_idx * 8;
            const int g32_b = kt_idx * 4;
            ss0_p = 0u; ss1_p = 0u; sm0_p = 0u; sm1_p = 0u;
            d0_o = 0.0f; d1_o = 0.0f; dm0_o = 0.0f; dm1_o = 0.0f;
            if (col0_in) {
                d0_o = __half2float(__ldg(d + static_cast<int64_t>(kb) * N + col0)) * Traits::kValueScale;
                if constexpr (Traits::kHasOffset) {
                    dm0_o = __half2float(__ldg(dmin + static_cast<int64_t>(kb) * N + col0));
                }
                if constexpr (!Traits::kGrid) {
                    const uint32_t* p = qweight + (static_cast<int64_t>(k16_b) * n_tiles_total + n16) * kTileWords + lane_word;
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        #pragma unroll
                        for (int j = 0; j < kLW; ++j) {
                            qw[ks][j] = __ldg(p + ks * row_stride + (j ? lane_word2 : 0));
                        }
                    }
                }
                #pragma unroll
                for (int k32 = 0; k32 < 4; ++k32) {
                    const int g32 = g32_b + k32;
                    const uint32_t s = __ldg(sub_scale + static_cast<int64_t>(g32) * N + col0);
                    ss0_p |= (s << (k32 * 8));
                    if constexpr (Traits::kHasOffset) {
                        const uint32_t m = static_cast<uint32_t>(gguf_detail::load_sub_min_6b_single(sub_min, N, g32, col0));
                        sm0_p |= (m << (k32 * 8));
                    }
                }
            }
            if (col1_in) {
                d1_o = __half2float(__ldg(d + static_cast<int64_t>(kb) * N + col1)) * Traits::kValueScale;
                if constexpr (Traits::kHasOffset) {
                    dm1_o = __half2float(__ldg(dmin + static_cast<int64_t>(kb) * N + col1));
                }
                #pragma unroll
                for (int k32 = 0; k32 < 4; ++k32) {
                    const int g32 = g32_b + k32;
                    const uint32_t s = __ldg(sub_scale + static_cast<int64_t>(g32) * N + col1);
                    ss1_p |= (s << (k32 * 8));
                    if constexpr (Traits::kHasOffset) {
                        const uint32_t m = static_cast<uint32_t>(gguf_detail::load_sub_min_6b_single(sub_min, N, g32, col1));
                        sm1_p |= (m << (k32 * 8));
                    }
                }
            }
        };
        auto sub_at = [](uint32_t packed, int k32) -> float {
            const uint32_t b = (packed >> (k32 * 8)) & 0xFFu;
            if constexpr (Traits::kSubSigned) {
                return static_cast<float>(static_cast<int8_t>(b));
            } else {
                return static_cast<float>(b);
            }
        };

        uint32_t qw_cur[8][kLW];
        uint32_t ss0_cur = 0u, ss1_cur = 0u, sm0_cur = 0u, sm1_cur = 0u;
        float d0_cur = 0.0f, d1_cur = 0.0f, dm0_cur = 0.0f, dm1_cur = 0.0f;
        if (num_kt > 0) {
            prefetch_sb_tile(
                k_tile_start, qw_cur, ss0_cur, ss1_cur, sm0_cur, sm1_cur,
                d0_cur, d1_cur, dm0_cur, dm1_cur);
        }

        #pragma unroll 1
        for (int step = 0; step < num_kt; ++step) {
            const int kt = k_tile_start + step;
            const int st = step & 1;
            __half* sB_cur = sB + st * kStageElems;
            float* sR_cur = sRowsum + st * kRowsumStageElems;

            gguf_detail::stage_b_k128_gguf<ActT, TileM, NumWarps, Traits::kHasOffset, Traits::kGroupK>(
                sB_cur, sR_cur, X, ld_x, row_base, m_valid, kt * 128, K, warp, lane);
            __syncthreads();

            uint32_t qw_nxt[8][kLW];
            uint32_t ss0_nxt = 0u, ss1_nxt = 0u, sm0_nxt = 0u, sm1_nxt = 0u;
            float d0_nxt = 0.0f, d1_nxt = 0.0f, dm0_nxt = 0.0f, dm1_nxt = 0.0f;
            if (step + 1 < num_kt) {
                prefetch_sb_tile(
                    kt + 1, qw_nxt, ss0_nxt, ss1_nxt, sm0_nxt, sm1_nxt,
                    d0_nxt, d1_nxt, dm0_nxt, dm1_nxt);
            }

            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                float frag[kBatchPasses][4];
                #pragma unroll
                for (int bp = 0; bp < kBatchPasses; ++bp) {
                    frag[bp][0] = 0.0f; frag[bp][1] = 0.0f;
                    frag[bp][2] = 0.0f; frag[bp][3] = 0.0f;
                }
                #pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int ks = k32 * 2 + hf;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if constexpr (Traits::kGrid) {
                        // The gather reads its quad's record and exchanges across the quad, so
                        // it runs from the tile itself; `col0_in` is warp-uniform (N % 16 == 0).
                        if (col0_in) {
                            const uint32_t* tile = qweight
                                + (static_cast<int64_t>(kt * 8 + ks) * n_tiles_total + n16) * kTileWords;
                            uint32_t lo, hi;
                            gguf_detail::grid_i8x8<GGUF_TYPE>(lo, hi, tile, lane);
                            gguf_detail::i8x4_to_h2x2(lo, a0, a2);
                            gguf_detail::i8x4_to_h2x2(hi, a1, a3);
                        }
                    } else {
                        gguf_detail::unpack_words_fp16_transposed<GGUF_TYPE>(
                            a0, a1, a2, a3, qw_cur[ks][0], qw_cur[ks][kLW - 1], lane);
                    }
                    const int k_smem = ks * 16;
                    #pragma unroll
                    for (int bp = 0; bp < kBatchPasses; ++bp) {
                        const __half* br = sB_cur + (bp * 8 + g) * kSmemStride + k_smem;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br + 2 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(br + 2 * t + 8);
                        gguf_detail::mma_m16n8k16_f32_transposed(
                            frag[bp], a0, a1, a2, a3, b0, b1);
                    }
                }
                const float sc0 = d0_cur * sub_at(ss0_cur, k32);
                const float sc1 = d1_cur * sub_at(ss1_cur, k32);
                #pragma unroll
                for (int bp = 0; bp < kBatchPasses; ++bp) {
                    f_acc[bp][0] = fmaf(sc0, frag[bp][0], f_acc[bp][0]);
                    f_acc[bp][1] = fmaf(sc0, frag[bp][1], f_acc[bp][1]);
                    f_acc[bp][2] = fmaf(sc1, frag[bp][2], f_acc[bp][2]);
                    f_acc[bp][3] = fmaf(sc1, frag[bp][3], f_acc[bp][3]);
                }
                if constexpr (Traits::kHasOffset) {
                    const float off0 = dm0_cur * static_cast<float>((sm0_cur >> (k32 * 8)) & 0xFFu);
                    const float off1 = dm1_cur * static_cast<float>((sm1_cur >> (k32 * 8)) & 0xFFu);
                    #pragma unroll
                    for (int bp = 0; bp < kBatchPasses; ++bp) {
                        const float rs0 = sR_cur[k32 * TileM + bp * 8 + 2 * t];
                        const float rs1 = sR_cur[k32 * TileM + bp * 8 + 2 * t + 1];
                        f_acc[bp][0] = fmaf(-off0, rs0, f_acc[bp][0]);
                        f_acc[bp][1] = fmaf(-off0, rs1, f_acc[bp][1]);
                        f_acc[bp][2] = fmaf(-off1, rs0, f_acc[bp][2]);
                        f_acc[bp][3] = fmaf(-off1, rs1, f_acc[bp][3]);
                    }
                }
            }

            if (step + 1 < num_kt) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int j = 0; j < kLW; ++j) qw_cur[ks][j] = qw_nxt[ks][j];
                }
                ss0_cur = ss0_nxt; ss1_cur = ss1_nxt;
                sm0_cur = sm0_nxt; sm1_cur = sm1_nxt;
                d0_cur = d0_nxt; d1_cur = d1_nxt;
                dm0_cur = dm0_nxt; dm1_cur = dm1_nxt;
            }
        }
    } else {
    #pragma unroll 1
    for (int step = 0; step < num_kt; ++step) {
        const int kt = k_tile_start + step;
        const int st = step & 1;
        __half* sB_cur = sB + st * kStageElems;
        float* sR_cur = sRowsum + st * kRowsumStageElems;

        // Stage BF16/FP16 activations -> FP16 SMEM (+ exact per-group rowsums for min types).
        gguf_detail::stage_b_k128_gguf<ActT, TileM, NumWarps, Traits::kHasOffset, Traits::kGroupK>(
            sB_cur, sR_cur, X, ld_x, row_base, m_valid, kt * 128, K, warp, lane);

        // Preload superblock d (and dmin) + BAHEAD prefetch of first qweight words
        // while stage_b_k128_gguf & __syncthreads() hide global latency!
        float d0 = 0.0f, d1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
        if constexpr (Traits::kBlockK == 256) {
            const int kb = kt >> 1;
            if (col0_in) d0 = __half2float(__ldg(d + static_cast<int64_t>(kb) * N + col0)) * Traits::kValueScale;
            if (col1_in) d1 = __half2float(__ldg(d + static_cast<int64_t>(kb) * N + col1)) * Traits::kValueScale;
            if constexpr (Traits::kHasOffset) {
                if (col0_in) dm0 = __half2float(__ldg(dmin + static_cast<int64_t>(kb) * N + col0));
                if (col1_in) dm1 = __half2float(__ldg(dmin + static_cast<int64_t>(kb) * N + col1));
            }
        }

        const int k16_base = kt * 8;
        if constexpr (Traits::kBlockK == 32) {
            // Float-scale types (Q8_0, IQ4_NL; d per 32). FULL K=128 BURST PREFETCH:
            // 4 k16 tiles at a time; the second lane word only for 2-word lanes.
            constexpr bool kTwoWords = gguf_detail::kLaneWords<GGUF_TYPE> == 2;
            const int64_t row_stride = static_cast<int64_t>(n_tiles_total) * kTileWords;
            const uint32_t* p0 = qweight + (static_cast<int64_t>(k16_base) * n_tiles_total + n16) * kTileWords
                + gguf_detail::lane_word_index<GGUF_TYPE>(lane);
            const int w2 = gguf_detail::lane_word2_offset<GGUF_TYPE>(lane);
            uint32_t qw0[4], qw1[4] = {0u, 0u, 0u, 0u};
            if (col0_in) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    qw0[ks] = __ldg(p0 + ks * row_stride);
                    if constexpr (kTwoWords) qw1[ks] = __ldg(p0 + ks * row_stride + w2);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int half_kt = 0; half_kt < 2; ++half_kt) {
                uint32_t nqw0[4], nqw1[4] = {0u, 0u, 0u, 0u};
                if (half_kt == 0 && col0_in) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        nqw0[ks] = __ldg(p0 + (4 + ks) * row_stride);
                        if constexpr (kTwoWords) nqw1[ks] = __ldg(p0 + (4 + ks) * row_stride + w2);
                    }
                }
                #pragma unroll
                for (int k32_sub = 0; k32_sub < 2; ++k32_sub) {
                    const int k32 = half_kt * 2 + k32_sub;
                    float frag[kBatchPasses][4];
                    #pragma unroll
                    for (int bp = 0; bp < kBatchPasses; ++bp) {
                        frag[bp][0] = 0.0f; frag[bp][1] = 0.0f; frag[bp][2] = 0.0f; frag[bp][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        const int ks_loc = k32_sub * 2 + hf;
                        const int ks = half_kt * 4 + ks_loc;
                        uint32_t a0, a1, a2, a3;
                        gguf_detail::unpack_words_fp16_transposed<GGUF_TYPE>(
                            a0, a1, a2, a3, qw0[ks_loc], qw1[ks_loc], lane);
                        const int k_smem = ks * 16;
                        #pragma unroll
                        for (int bp = 0; bp < kBatchPasses; ++bp) {
                            const __half* br = sB_cur + (bp * 8 + g) * kSmemStride + k_smem;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br + 2 * t);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(br + 2 * t + 8);
                            gguf_detail::mma_m16n8k16_f32_transposed(frag[bp], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    const int g32 = kt * 4 + k32;
                    const float sc0 = col0_in ? __half2float(__ldg(d + static_cast<int64_t>(g32) * N + col0)) : 0.0f;
                    const float sc1 = col1_in ? __half2float(__ldg(d + static_cast<int64_t>(g32) * N + col1)) : 0.0f;
                    #pragma unroll
                    for (int bp = 0; bp < kBatchPasses; ++bp) {
                        f_acc[bp][0] = fmaf(sc0, frag[bp][0], f_acc[bp][0]);
                        f_acc[bp][1] = fmaf(sc0, frag[bp][1], f_acc[bp][1]);
                        f_acc[bp][2] = fmaf(sc1, frag[bp][2], f_acc[bp][2]);
                        f_acc[bp][3] = fmaf(sc1, frag[bp][3], f_acc[bp][3]);
                    }
                }
                if (half_kt == 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        qw0[ks] = nqw0[ks];
                        qw1[ks] = nqw1[ks];
                    }
                }
            }
        } else {
            // Per-16 types (Q6_K, Q3_K, Q2_K, IQ2_XS, IQ2_S, IQ1_M): 4-tile burst prefetch for
            // 4x HBM MLP; the second lane word only for two-word lanes. Q2_K's min is
            // corrected per 16 against the staged per-16 rowsums.
            static_assert(Traits::kGroupK == 16 && !Traits::kGrid,
                          "the per-16 skinny branch has no grid gather");
            constexpr bool kTwoWords = gguf_detail::kLaneWords<GGUF_TYPE> == 2;
            const int64_t row_stride = static_cast<int64_t>(n_tiles_total) * kTileWords;
            const int wi = gguf_detail::lane_word_index<GGUF_TYPE>(lane);
            const uint32_t* p0 = qweight + (static_cast<int64_t>(k16_base) * n_tiles_total + n16) * kTileWords + wi;
            const int w2 = gguf_detail::lane_word2_offset<GGUF_TYPE>(lane);
            auto sub16 = [&](int g16, int col) -> float {
                if constexpr (Traits::kSubNibble) {
                    const uint32_t b = __ldg(sub_scale + static_cast<int64_t>(g16) * (N >> 1) + (col >> 1));
                    return static_cast<float>((b >> ((col & 1) << 2)) & 0xFu);
                }
                const uint32_t b = __ldg(sub_scale + static_cast<int64_t>(g16) * N + col);
                if constexpr (Traits::kSubSigned) {
                    return static_cast<float>(static_cast<int8_t>(b));
                } else {
                    return static_cast<float>(b);
                }
            };
            uint32_t qw0[4], qw1[4] = {0u, 0u, 0u, 0u};
            if (col0_in) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    qw0[ks] = __ldg(p0 + ks * row_stride);
                    if constexpr (kTwoWords) qw1[ks] = __ldg(p0 + ks * row_stride + w2);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int half_kt = 0; half_kt < 2; ++half_kt) {
                uint32_t nqw0[4], nqw1[4] = {0u, 0u, 0u, 0u};
                if (half_kt == 0 && col0_in) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        nqw0[ks] = __ldg(p0 + (4 + ks) * row_stride);
                        if constexpr (kTwoWords) nqw1[ks] = __ldg(p0 + (4 + ks) * row_stride + w2);
                    }
                }
                #pragma unroll
                for (int ks_loc = 0; ks_loc < 4; ++ks_loc) {
                    const int ks = half_kt * 4 + ks_loc;
                    uint32_t a0, a1, a2, a3;
                    gguf_detail::unpack_words_fp16_transposed<GGUF_TYPE>(
                        a0, a1, a2, a3, qw0[ks_loc], qw1[ks_loc], lane);
                    const int g16 = kt * 8 + ks;
                    const float sc0 = col0_in ? (d0 * sub16(g16, col0)) : 0.0f;
                    const float sc1 = col1_in ? (d1 * sub16(g16, col1)) : 0.0f;
                    float off0 = 0.0f, off1 = 0.0f;
                    if constexpr (Traits::kHasOffset) {
                        if (col0_in) off0 = dm0 * gguf_detail::load_sub_min_6b_single(sub_min, N, g16, col0);
                        if (col1_in) off1 = dm1 * gguf_detail::load_sub_min_6b_single(sub_min, N, g16, col1);
                    }
                    const int k_smem = ks * 16;
                    #pragma unroll
                    for (int bp = 0; bp < kBatchPasses; ++bp) {
                        float frag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const __half* br = sB_cur + (bp * 8 + g) * kSmemStride + k_smem;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br + 2 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(br + 2 * t + 8);
                        gguf_detail::mma_m16n8k16_f32_transposed(frag, a0, a1, a2, a3, b0, b1);
                        f_acc[bp][0] = fmaf(sc0, frag[0], f_acc[bp][0]);
                        f_acc[bp][1] = fmaf(sc0, frag[1], f_acc[bp][1]);
                        f_acc[bp][2] = fmaf(sc1, frag[2], f_acc[bp][2]);
                        f_acc[bp][3] = fmaf(sc1, frag[3], f_acc[bp][3]);
                        if constexpr (Traits::kHasOffset) {
                            const float rs0 = sR_cur[ks * TileM + bp * 8 + 2 * t];
                            const float rs1 = sR_cur[ks * TileM + bp * 8 + 2 * t + 1];
                            f_acc[bp][0] = fmaf(-off0, rs0, f_acc[bp][0]);
                            f_acc[bp][1] = fmaf(-off0, rs1, f_acc[bp][1]);
                            f_acc[bp][2] = fmaf(-off1, rs0, f_acc[bp][2]);
                            f_acc[bp][3] = fmaf(-off1, rs1, f_acc[bp][3]);
                        }
                    }
                }
                if (half_kt == 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        qw0[ks] = nqw0[ks];
                        qw1[ks] = nqw1[ks];
                    }
                }
            }
        }
    }
    }

    // Register epilogue (ZERO acc_smem!): write whole units directly to C,
    // or cut units directly to partial_dst via __stcg.
    const int c0_local = warp * 16 + g;
    const int c1_local = c0_local + 8;
    if (partial_dst == nullptr) {
        #pragma unroll
        for (int bp = 0; bp < kBatchPasses; ++bp) {
            const int gr0 = row_base + bp * 8 + 2 * t;
            const int gr1 = gr0 + 1;
            if (col0_in) {
                if (gr0 < M) C[static_cast<int64_t>(gr0) * N + col0] = __float2bfloat16_rn(f_acc[bp][0]);
                if (gr1 < M) C[static_cast<int64_t>(gr1) * N + col0] = __float2bfloat16_rn(f_acc[bp][1]);
            }
            if (col1_in) {
                if (gr0 < M) C[static_cast<int64_t>(gr0) * N + col1] = __float2bfloat16_rn(f_acc[bp][2]);
                if (gr1 < M) C[static_cast<int64_t>(gr1) * N + col1] = __float2bfloat16_rn(f_acc[bp][3]);
            }
        }
    } else {
        #pragma unroll
        for (int bp = 0; bp < kBatchPasses; ++bp) {
            const int r0 = bp * 8 + 2 * t;
            const int r1 = r0 + 1;
            __stcg(partial_dst + r0 * TileN + c0_local, f_acc[bp][0]);
            __stcg(partial_dst + r1 * TileN + c0_local, f_acc[bp][1]);
            __stcg(partial_dst + r0 * TileN + c1_local, f_acc[bp][2]);
            __stcg(partial_dst + r1 * TileN + c1_local, f_acc[bp][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// v2 Roofline Prefill & Wide Verify INT8 K-slice Runner (M > 16, Zero-acc_smem)
// ---------------------------------------------------------------------------
// Upgrades over v1:
//   1. streamk_dense_drive_reg Zero-acc_smem register epilogue -> 2 CTAs/SM on
//      64x128s3 (48 KiB) and 128x64s2 (40 KiB) with SWIZZLE_M=8!
//   2. Pure-INT32 sub-scale accumulation (superblock types): `sub_scale * mma_out`
//      summed in int32 across each K=128 tile (far inside int32 for every type's
//      field and sub-scale range), drained to fp32 once per tile with `d * a_scale`;
//      the activation scale is per (row, 128 of k), so it moves only at the drain.
//   3. Q8_0 Zero-I2F fast path via `kI2fBiasBits = 0x4B400000` directly in mma_c.
//   4. Double-buffered `a_frag[2][kMIters]` (DBUF) + `b_lo[2], b_hi[2]` (BAHEAD)
//      overlapping A-ldmatrix & B-unpack 100% with Tensor Core MMA.
template <
    int TileM,
    int TileN,
    int WarpsM,
    int WarpsN,
    int Stages,
    int GGUF_TYPE>
__device__ __forceinline__ void streamk_gguf_run_int8_k_slice_reg(
    const int8_t* __restrict__ A,
    int ld_a,
    int row_base,
    int m_valid,
    int n_start,
    int M,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const GgufWeightLoader<GGUF_TYPE, MmaPolicyInt8, TileN, 128>& loader,
    uint8_t* __restrict__ stage_smem,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ partial_dst)
{
    using Policy = MmaPolicyInt8;
    using Loader = GgufWeightLoader<GGUF_TYPE, Policy, TileN, 128>;
    constexpr int TileK = 128;
    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kASmemBytes = TileM * TileK;
    constexpr int kBOffset = (kASmemBytes + 15) & ~15;
    constexpr bool kStageScales = gguf_detail::GgufTraits<GGUF_TYPE>::kHasSubScale && (TileM >= 128);
    constexpr bool kSubNibble = gguf_detail::GgufTraits<GGUF_TYPE>::kSubNibble;
    constexpr int kSubRowBytes = kSubNibble ? TileN / 2 : TileN;
    constexpr int kSubOffset = kBOffset + Loader::kSmemBytes;
    constexpr int kSubSmemBytes = kStageScales
        ? ((128 / gguf_detail::GgufTraits<GGUF_TYPE>::kGroupK) * kSubRowBytes)
        : 0;
    constexpr int kAScaleOffset = kSubOffset + kSubSmemBytes;
    constexpr int kAScaleSmemBytes = kStageScales ? (TileM * 4) : 0;
    constexpr int kStageBytes = kAScaleOffset + kAScaleSmemBytes;

    constexpr int kWarpM = TileM / WarpsM;
    constexpr int kWarpN = TileN / WarpsN;
    constexpr int kMIters = kWarpM / Policy::kM;
    constexpr int kN16Iters = kWarpN / 16;
    static_assert(TileM % (WarpsM * Policy::kM) == 0, "TileM must divide WarpsM*16");
    static_assert(TileN % (WarpsN * 16) == 0, "TileN must divide WarpsN*16");
    static_assert(Stages >= 2 && Stages <= 4, "Stages must be in [2, 4]");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WarpsN;
    const int wn = warp % WarpsN;
    const Mma16x8Coords coords = mma_16x8_coords(lane);

    float f_acc[kMIters][kN16Iters][2][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kN16Iters; ++ni) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                f_acc[mi][ni][h][0] = 0.0f;
                f_acc[mi][ni][h][1] = 0.0f;
                f_acc[mi][ni][h][2] = 0.0f;
                f_acc[mi][ni][h][3] = 0.0f;
            }
        }
    }

    // Vectorized Double-Buffered Tensor Core Min-Prologue (arbi_i8_mainloop.cuh WMIN2_U8):
    // computes -sum_{g=0}^{K/G-1} a_rsum16[m, g] * a_scale[g*G/128, m] * (dmin[g/(256/G), n] * sub_min[g, n])
    // at the type's own group G (32 for Q4_K/Q5_K, 16 for Q2_K), the code sums scaled in SMEM
    // by gguf_detail::scale_min_code_sums
    // ONCE per output tile (when k_tile_start == 0) via FP16 m16n8k16 MMA directly into f_acc!
    // When SMEM >= 58 KiB (256x128 & 128x128), uses ZK=32 2-stage race-free double-buffering
    // (only 4 barriers for K=4096, 4x dmin reuse per thread, 0 bank conflicts!).
    if constexpr (Loader::kHasOffset) {
        if (k_tile_start == 0 && loader.a_rsum16 != nullptr) {
            constexpr int kGpb = Loader::Traits::kGroupsPerBlock;
            static_assert(kGpb % 4 == 0, "a staged item's 4 groups share one superblock");
            const int ng = K / Loader::kGroupK;
            const int g_id = lane >> 2;
            const int t_id = lane & 3;
            const size_t mrow = (static_cast<size_t>(N) * 6) >> 3;
            const int mhi = N >> 1;
            constexpr int kCQ = TileN / 4;

            constexpr int kAStride32 = 40;  // 32 + 8 halves padding (80B -> 0 bank conflicts, 16B aligned)
            constexpr int kBStride32 = 34;  // 32 + 2 halves padding (68B -> 0 bank conflicts)
            constexpr int kMinBufElems32 = TileM * kAStride32 + TileN * kBStride32;
            constexpr int kRowBoundBytes = 2 * TileM * static_cast<int>(sizeof(float));
            constexpr bool kUseZk32Dbuf =
                (2 * kMinBufElems32 * 2 + kRowBoundBytes) <= (Stages * kStageBytes);
            constexpr int kSingleMinBytes = (TileM * 24 + TileN * 18) * 2;
            static_assert(kSingleMinBytes + kRowBoundBytes <= Stages * kStageBytes,
                          "the min prologue's staging and row bounds fit the pipeline SMEM");
            float* sR = reinterpret_cast<float*>(
                stage_smem + (kUseZk32Dbuf ? 2 * kMinBufElems32 * 2 : kSingleMinBytes));
            gguf_detail::stage_min_row_bounds<TileM, kNumThreads>(
                sR, loader.a_scale, loader.M_total, row_base, m_valid, K, tid);

            if constexpr (kUseZk32Dbuf) {
                __half* sMinBase = reinterpret_cast<__half*>(stage_smem);
                constexpr int kSCH32 = TileM * 4;  // 4 x 16B chunks per row (32 halves)

                auto stage_min_32 = [&](int buf_idx, int g0_v) {
                    __half* sA_dst = sMinBase + buf_idx * kMinBufElems32;
                    __half* sB_dst = sA_dst + TileM * kAStride32;
                    #pragma unroll
                    for (int c = tid; c < kSCH32; c += kNumThreads) {
                        const int r = c >> 2;
                        const int rem = c & 3;
                        const int gr = row_base + r;
                        const int gk = g0_v + (rem << 3);
                        const bool valid = (r < m_valid) && (gk < ng);
                        cp_async_16(
                            sA_dst + r * kAStride32 + (rem << 3),
                            loader.a_rsum16 + static_cast<int64_t>(gr) * ng + gk,
                            valid);
                    }
                    // 4 columns x 1 superblock (8 groups = 4 pairs) per work item -> 128 items (or 256 if 4-group):
                    // Use 4 columns x 4 groups (half-superblock) -> 32 * 8 = 256 items = 1 item/thread, 4x dmin reuse!
                    constexpr int kHalfSB = 8;  // 32 / 4
                    #pragma unroll
                    for (int u = tid; u < kCQ * kHalfSB; u += kNumThreads) {
                        const int cq = u % kCQ;
                        const int g_loc = 4 * (u / kCQ);
                        const int gc = n_start + 4 * cq;
                        if (gc >= N || g0_v + g_loc >= ng) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                *reinterpret_cast<__half2*>(sB_dst + (4 * cq + j) * kBStride32 + g_loc) = __float2half2_rn(0.0f);
                                *reinterpret_cast<__half2*>(sB_dst + (4 * cq + j) * kBStride32 + g_loc + 2) = __float2half2_rn(0.0f);
                            }
                            continue;
                        }
                        const int sb = (g0_v + g_loc) / kGpb;
                        const size_t d_off = static_cast<size_t>(sb) * N + gc;
                        const __half2 da = __ldg(reinterpret_cast<const __half2*>(loader.dmin + d_off));
                        const __half2 db = __ldg(reinterpret_cast<const __half2*>(loader.dmin + d_off + 2));
                        __half dv[4];
                        dv[0] = __hneg(__low2half(da));
                        dv[1] = __hneg(__high2half(da));
                        dv[2] = __hneg(__low2half(db));
                        dv[3] = __hneg(__high2half(db));
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int gp = g_loc + 2 * p;
                            const size_t r0 = static_cast<size_t>(g0_v + gp) * mrow;
                            const uint32_t l0 = __ldg(reinterpret_cast<const uint16_t*>(loader.sub_min + r0 + (gc >> 1)));
                            const uint32_t l1 = __ldg(reinterpret_cast<const uint16_t*>(loader.sub_min + r0 + mrow + (gc >> 1)));
                            const uint32_t h0 = __ldg(loader.sub_min + r0 + mhi + (gc >> 2));
                            const uint32_t h1 = __ldg(loader.sub_min + r0 + mrow + mhi + (gc >> 2));
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t s0 = ((l0 >> (4 * j)) & 0xFu) | (((h0 >> (2 * j)) & 0x3u) << 4);
                                const uint32_t s1 = ((l1 >> (4 * j)) & 0xFu) | (((h1 >> (2 * j)) & 0x3u) << 4);
                                __half2 v;
                                v.x = __hmul(__ushort2half_rn(static_cast<unsigned short>(s0)), dv[j]);
                                v.y = __hmul(__ushort2half_rn(static_cast<unsigned short>(s1)), dv[j]);
                                *reinterpret_cast<__half2*>(sB_dst + (4 * cq + j) * kBStride32 + gp) = v;
                            }
                        }
                    }
                    cp_async_commit_group();
                };

                stage_min_32(0, 0);
                int buf = 0;
                #pragma unroll 1
                for (int g0 = 0; g0 < ng; g0 += 32) {
                    cp_async_wait_group<0>();
                    __syncthreads();

                    const int nxt = buf ^ 1;
                    if (g0 + 32 < ng) {
                        // Overlap nxt's cp.async(sA_min) + sB_min expansion with cur's 64 FP16 MMAs!
                        stage_min_32(nxt, g0 + 32);
                    }

                    gguf_detail::scale_min_code_sums<TileM, 32, kAStride32, Loader::kGroupK, kNumThreads>(
                        sMinBase + buf * kMinBufElems32, sR, loader.a_scale, loader.M_total,
                        row_base, m_valid, g0, ng, tid);
                    __syncthreads();

                    const __half* sA_cur = sMinBase + buf * kMinBufElems32;
                    const __half* sB_cur = sA_cur + TileM * kAStride32;

                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int k_off = sub * 16;
                        #pragma unroll
                        for (int ni = 0; ni < kN16Iters; ++ni) {
                            const int n16 = wn * kN16Iters + ni;
                            MmaPolicyFp16::BFrag bm0, bm1;
                            const __half* b0_ptr = sB_cur + (n16 * 16 + g_id) * kBStride32 + k_off;
                            bm0.r[0] = *reinterpret_cast<const uint32_t*>(b0_ptr + 2 * t_id);
                            bm0.r[1] = *reinterpret_cast<const uint32_t*>(b0_ptr + 2 * t_id + 8);
                            const __half* b1_ptr = sB_cur + (n16 * 16 + 8 + g_id) * kBStride32 + k_off;
                            bm1.r[0] = *reinterpret_cast<const uint32_t*>(b1_ptr + 2 * t_id);
                            bm1.r[1] = *reinterpret_cast<const uint32_t*>(b1_ptr + 2 * t_id + 8);
                            #pragma unroll
                            for (int mi = 0; mi < kMIters; ++mi) {
                                const int r0 = (wm * kMIters + mi) * 16 + g_id;
                                const __half* a0_ptr = sA_cur + r0 * kAStride32 + k_off;
                                const __half* a1_ptr = sA_cur + (r0 + 8) * kAStride32 + k_off;
                                MmaPolicyFp16::AFrag am;
                                am.r[0] = *reinterpret_cast<const uint32_t*>(a0_ptr + 2 * t_id);
                                am.r[1] = *reinterpret_cast<const uint32_t*>(a1_ptr + 2 * t_id);
                                am.r[2] = *reinterpret_cast<const uint32_t*>(a0_ptr + 2 * t_id + 8);
                                am.r[3] = *reinterpret_cast<const uint32_t*>(a1_ptr + 2 * t_id + 8);

                                MmaPolicyFp16::AccFrag acc0, acc1;
                                acc0.r[0] = f_acc[mi][ni][0][0]; acc0.r[1] = f_acc[mi][ni][0][1];
                                acc0.r[2] = f_acc[mi][ni][0][2]; acc0.r[3] = f_acc[mi][ni][0][3];
                                MmaPolicyFp16::mma(acc0, am, bm0, acc0);
                                f_acc[mi][ni][0][0] = acc0.r[0]; f_acc[mi][ni][0][1] = acc0.r[1];
                                f_acc[mi][ni][0][2] = acc0.r[2]; f_acc[mi][ni][0][3] = acc0.r[3];

                                acc1.r[0] = f_acc[mi][ni][1][0]; acc1.r[1] = f_acc[mi][ni][1][1];
                                acc1.r[2] = f_acc[mi][ni][1][2]; acc1.r[3] = f_acc[mi][ni][1][3];
                                MmaPolicyFp16::mma(acc1, am, bm1, acc1);
                                f_acc[mi][ni][1][0] = acc1.r[0]; f_acc[mi][ni][1][1] = acc1.r[1];
                                f_acc[mi][ni][1][2] = acc1.r[2]; f_acc[mi][ni][1][3] = acc1.r[3];
                            }
                        }
                    }

                    buf = nxt;
                }
                __syncthreads();
            } else {
                constexpr int kAStride = 24;
                constexpr int kBStride = 18;
                constexpr int kSCH = TileM * 2;
                constexpr int kPG = 8;
                __half* sA_min = reinterpret_cast<__half*>(stage_smem);
                __half* sB_min = sA_min + TileM * kAStride;
                #pragma unroll 1
                for (int g0 = 0; g0 < ng; g0 += 16) {
                    #pragma unroll
                    for (int c = tid; c < kSCH; c += kNumThreads) {
                        const int r = c >> 1;
                        const int rem = c & 1;
                        const int gr = row_base + r;
                        const int gk = g0 + (rem << 3);
                        const bool valid = (r < m_valid) && (gk < ng);
                        cp_async_16(
                            sA_min + r * kAStride + (rem << 3),
                            loader.a_rsum16 + static_cast<int64_t>(gr) * ng + gk,
                            valid);
                    }
                    #pragma unroll
                    for (int u = tid; u < kCQ * kPG; u += kNumThreads) {
                        const int cq = u % kCQ;
                        const int g_loc = 2 * (u / kCQ);
                        const int gc = n_start + 4 * cq;
                        if (gc >= N || g0 + g_loc >= ng) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                *reinterpret_cast<__half2*>(sB_min + (4 * cq + j) * kBStride + g_loc) = __float2half2_rn(0.0f);
                            }
                            continue;
                        }
                        const size_t d_off = static_cast<size_t>((g0 + g_loc) / kGpb) * N + gc;
                        const __half2 da = __ldg(reinterpret_cast<const __half2*>(loader.dmin + d_off));
                        const __half2 db = __ldg(reinterpret_cast<const __half2*>(loader.dmin + d_off + 2));
                        __half dv[4];
                        dv[0] = __hneg(__low2half(da));
                        dv[1] = __hneg(__high2half(da));
                        dv[2] = __hneg(__low2half(db));
                        dv[3] = __hneg(__high2half(db));
                        const size_t r0 = static_cast<size_t>(g0 + g_loc) * mrow;
                        const uint32_t l0 = __ldg(reinterpret_cast<const uint16_t*>(loader.sub_min + r0 + (gc >> 1)));
                        const uint32_t l1 = __ldg(reinterpret_cast<const uint16_t*>(loader.sub_min + r0 + mrow + (gc >> 1)));
                        const uint32_t h0 = __ldg(loader.sub_min + r0 + mhi + (gc >> 2));
                        const uint32_t h1 = __ldg(loader.sub_min + r0 + mrow + mhi + (gc >> 2));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t s0 = ((l0 >> (4 * j)) & 0xFu) | (((h0 >> (2 * j)) & 0x3u) << 4);
                            const uint32_t s1 = ((l1 >> (4 * j)) & 0xFu) | (((h1 >> (2 * j)) & 0x3u) << 4);
                            __half2 v;
                            v.x = __hmul(__ushort2half_rn(static_cast<unsigned short>(s0)), dv[j]);
                            v.y = __hmul(__ushort2half_rn(static_cast<unsigned short>(s1)), dv[j]);
                            *reinterpret_cast<__half2*>(sB_min + (4 * cq + j) * kBStride + g_loc) = v;
                        }
                    }
                    cp_async_commit_group();
                    cp_async_wait_group<0>();
                    __syncthreads();
                    gguf_detail::scale_min_code_sums<TileM, 16, kAStride, Loader::kGroupK, kNumThreads>(
                        sA_min, sR, loader.a_scale, loader.M_total, row_base, m_valid, g0, ng, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ni = 0; ni < kN16Iters; ++ni) {
                        const int n16 = wn * kN16Iters + ni;
                        MmaPolicyFp16::BFrag bm0, bm1;
                        const __half* b0_ptr = sB_min + (n16 * 16 + g_id) * kBStride;
                        bm0.r[0] = *reinterpret_cast<const uint32_t*>(b0_ptr + 2 * t_id);
                        bm0.r[1] = *reinterpret_cast<const uint32_t*>(b0_ptr + 2 * t_id + 8);
                        const __half* b1_ptr = sB_min + (n16 * 16 + 8 + g_id) * kBStride;
                        bm1.r[0] = *reinterpret_cast<const uint32_t*>(b1_ptr + 2 * t_id);
                        bm1.r[1] = *reinterpret_cast<const uint32_t*>(b1_ptr + 2 * t_id + 8);
                        #pragma unroll
                        for (int mi = 0; mi < kMIters; ++mi) {
                            const int r0 = (wm * kMIters + mi) * 16 + g_id;
                            const __half* a0_ptr = sA_min + r0 * kAStride;
                            const __half* a1_ptr = sA_min + (r0 + 8) * kAStride;
                            MmaPolicyFp16::AFrag am;
                            am.r[0] = *reinterpret_cast<const uint32_t*>(a0_ptr + 2 * t_id);
                            am.r[1] = *reinterpret_cast<const uint32_t*>(a1_ptr + 2 * t_id);
                            am.r[2] = *reinterpret_cast<const uint32_t*>(a0_ptr + 2 * t_id + 8);
                            am.r[3] = *reinterpret_cast<const uint32_t*>(a1_ptr + 2 * t_id + 8);

                            MmaPolicyFp16::AccFrag acc0, acc1;
                            acc0.r[0] = f_acc[mi][ni][0][0]; acc0.r[1] = f_acc[mi][ni][0][1];
                            acc0.r[2] = f_acc[mi][ni][0][2]; acc0.r[3] = f_acc[mi][ni][0][3];
                            MmaPolicyFp16::mma(acc0, am, bm0, acc0);
                            f_acc[mi][ni][0][0] = acc0.r[0]; f_acc[mi][ni][0][1] = acc0.r[1];
                            f_acc[mi][ni][0][2] = acc0.r[2]; f_acc[mi][ni][0][3] = acc0.r[3];

                            acc1.r[0] = f_acc[mi][ni][1][0]; acc1.r[1] = f_acc[mi][ni][1][1];
                            acc1.r[2] = f_acc[mi][ni][1][2]; acc1.r[3] = f_acc[mi][ni][1][3];
                            MmaPolicyFp16::mma(acc1, am, bm1, acc1);
                            f_acc[mi][ni][1][0] = acc1.r[0]; f_acc[mi][ni][1][1] = acc1.r[1];
                            f_acc[mi][ni][1][2] = acc1.r[2]; f_acc[mi][ni][1][3] = acc1.r[3];
                        }
                    }
                    __syncthreads();
                }
            }
            // Back to the activation's scale: f_acc holds only the prologue's terms here, and R
            // is a power of two. The barrier keeps sR alive until every warp has read it.
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r0 = (wm * kMIters + mi) * 16 + g_id;
                const float R0 = sR[r0];
                const float R1 = sR[r0 + 8];
                #pragma unroll
                for (int ni = 0; ni < kN16Iters; ++ni) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        f_acc[mi][ni][h][0] *= R0;
                        f_acc[mi][ni][h][1] *= R0;
                        f_acc[mi][ni][h][2] *= R1;
                        f_acc[mi][ni][h][3] *= R1;
                    }
                }
            }
            __syncthreads();
        }
    }

    auto stage_scales_async = [&](uint8_t* st, int kt_v) {
        if constexpr (kStageScales) {
            constexpr int kSubRows = 128 / Loader::kGroupK;
            uint8_t* s_sub = st + kSubOffset;
            if constexpr (kSubNibble) {
                // Row g_loc: the tile's TileN/2 nibble-pair bytes, columns n_start.. at n_start/2.
                constexpr int kChunksPerRow = kSubRowBytes / 8;
                constexpr int kSubChunks = kSubRows * kChunksPerRow;
                #pragma unroll
                for (int c = tid; c < kSubChunks; c += kNumThreads) {
                    const int g_loc = c / kChunksPerRow;
                    const int col16 = (c % kChunksPerRow) * 16;
                    const int g_idx = kt_v * kSubRows + g_loc;
                    const int gc = n_start + col16;
                    gguf_detail::cp_async_8(
                        s_sub + c * 8,
                        loader.sub_scale + static_cast<int64_t>(g_idx) * (N >> 1) + (gc >> 1),
                        gc < N);
                }
            } else {
                constexpr int kSubChunks = (kSubRows * TileN) / 16;
                #pragma unroll
                for (int c = tid; c < kSubChunks; c += kNumThreads) {
                    const int g_loc = c / (TileN / 16);
                    const int col16 = (c % (TileN / 16)) * 16;
                    const int g_idx = kt_v * kSubRows + g_loc;
                    const int gc = n_start + col16;
                    cp_async_16(
                        s_sub + c * 16,
                        loader.sub_scale + static_cast<int64_t>(g_idx) * N + gc,
                        gc < N);
                }
            }
            // One float per row: a_scale's row stride is M, so a 16-byte chunk is aligned only
            // when M % 4 == 0, and a 4-row chunk would also drop the tail rows of an M % 4 tile.
            float* s_as = reinterpret_cast<float*>(st + kAScaleOffset);
            #pragma unroll
            for (int r = tid; r < TileM; r += kNumThreads) {
                const int gr = row_base + r;
                gguf_detail::cp_async_4(
                    s_as + r,
                    loader.a_scale + static_cast<int64_t>(kt_v) * loader.M_total + gr,
                    gr < loader.M_total);
            }
        }
    };

    const int num_kt = k_tile_end - k_tile_start;
    const int prefetch_cnt = (num_kt < Stages) ? num_kt : (Stages - 1);
    #pragma unroll 1
    for (int p = 0; p < prefetch_cnt; ++p) {
        uint8_t* st = stage_smem + p * kStageBytes;
        const int kt_p = k_tile_start + p;
        const int k_off = kt_p * TileK;
        gguf_detail::load_a_tile_swizzled_async<int8_t, TileM, TileK, kNumThreads>(
            st, A, ld_a, row_base, m_valid, k_off, K, tid);
        loader.load_tile_async(st + kBOffset, 0, n_start, k_off, N, K, tid, kNumThreads);
        stage_scales_async(st, kt_p);
        cp_async_commit_group();
    }

    if constexpr (Loader::kBlockK == 256) {
        // ===================================================================
        // Q4_K / Q6_K v3 SOTA: WNT=1 (WarpsM=1, WarpsN=8) + SMEM-staged
        // sub_scale & a_scale + mi=0 B-unpack overlap + 2-deep IMMA/IMAD!
        // ===================================================================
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
                    uint8_t* sn = stage_smem + (next_step % Stages) * kStageBytes;
                    const int kt_n = k_tile_start + next_step;
                    const int k_off = kt_n * TileK;
                    gguf_detail::load_a_tile_swizzled_async<int8_t, TileM, TileK, kNumThreads>(
                        sn, A, ld_a, row_base, m_valid, k_off, K, tid);
                    loader.load_tile_async(sn + kBOffset, 0, n_start, k_off, N, K, tid, kNumThreads);
                    stage_scales_async(sn, kt_n);
                    cp_async_commit_group();
                }
            } else {
                if (next_step < num_kt) {
                    uint8_t* sn = stage_smem + (next_step % Stages) * kStageBytes;
                    const int kt_n = k_tile_start + next_step;
                    const int k_off = kt_n * TileK;
                    gguf_detail::load_a_tile_swizzled_async<int8_t, TileM, TileK, kNumThreads>(
                        sn, A, ld_a, row_base, m_valid, k_off, K, tid);
                    loader.load_tile_async(sn + kBOffset, 0, n_start, k_off, N, K, tid, kNumThreads);
                    stage_scales_async(sn, kt_n);
                    cp_async_commit_group();
                    cp_async_wait_group<Stages - 1>();
                } else {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
            }

            const uint8_t* smem_a = stage_smem + cur * kStageBytes;
            const void* smem_b = smem_a + kBOffset;
            const uint8_t* smem_sub = smem_a + kSubOffset;
            const float* smem_as = reinterpret_cast<const float*>(smem_a + kAScaleOffset);
            const int kb = kt >> 1;
            // Staged sub-scale bytes of columns loc_col (even) and loc_col + 1, low byte first.
            auto staged_sub_pair = [&](int g, int loc_col) -> uint16_t {
                if constexpr (kSubNibble) {
                    const uint32_t b = smem_sub[g * kSubRowBytes + (loc_col >> 1)];
                    return static_cast<uint16_t>((b & 0xFu) | ((b >> 4) << 8));
                } else {
                    return *reinterpret_cast<const uint16_t*>(smem_sub + g * TileN + loc_col);
                }
            };

            #pragma unroll
            for (int ni = 0; ni < kN16Iters; ++ni) {
                const int n16 = wn * kN16Iters + ni;
                const int loc_col_lo = n16 * 16 + coords.col0;
                const int loc_col_hi = loc_col_lo + 8;
                const int col0_lo = n_start + loc_col_lo;
                const int col0_hi = col0_lo + 8;

                // Load superblock d ONCE per ni (reused across all kMIters mm tiles!).
                const float2 d_lo = loader.load_d_pair(kb, col0_lo);
                const float2 d_hi = loader.load_d_pair(kb, col0_hi);

                // Preload ALL sub-scales ONCE per K=128 tile (from SMEM when kStageScales!).
                int2 ss_lo_q4[4], ss_hi_q4[4];
                uint32_t ss_p_q6[8];
                if constexpr (Loader::kGroupK == 32) {
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if constexpr (kStageScales) {
                            const uint16_t rl = staged_sub_pair(g, loc_col_lo);
                            const uint16_t rh = staged_sub_pair(g, loc_col_hi);
                            if constexpr (Loader::kSubSigned) {
                                ss_lo_q4[g] = make_int2(
                                    static_cast<int32_t>(static_cast<int8_t>(rl & 0xFFu)),
                                    static_cast<int32_t>(static_cast<int8_t>(rl >> 8)));
                                ss_hi_q4[g] = make_int2(
                                    static_cast<int32_t>(static_cast<int8_t>(rh & 0xFFu)),
                                    static_cast<int32_t>(static_cast<int8_t>(rh >> 8)));
                            } else {
                                ss_lo_q4[g] = make_int2(static_cast<int32_t>(rl & 0xFFu), static_cast<int32_t>(rl >> 8));
                                ss_hi_q4[g] = make_int2(static_cast<int32_t>(rh & 0xFFu), static_cast<int32_t>(rh >> 8));
                            }
                        } else {
                            const int g_idx = kt * 4 + g;
                            ss_lo_q4[g] = loader.load_sub_scale_i32_pair(g_idx, col0_lo);
                            ss_hi_q4[g] = loader.load_sub_scale_i32_pair(g_idx, col0_hi);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if constexpr (kStageScales) {
                            const uint16_t rl = staged_sub_pair(g, loc_col_lo);
                            const uint16_t rh = staged_sub_pair(g, loc_col_hi);
                            ss_p_q6[g] = static_cast<uint32_t>(rl) | (static_cast<uint32_t>(rh) << 16);
                        } else {
                            const int g_idx = kt * 8 + g;
                            const int2 sl = loader.load_sub_scale_i32_pair(g_idx, col0_lo);
                            const int2 sh = loader.load_sub_scale_i32_pair(g_idx, col0_hi);
                            ss_p_q6[g] = (static_cast<uint32_t>(sl.x) & 0xFFu)
                                       | ((static_cast<uint32_t>(sl.y) & 0xFFu) << 8)
                                       | ((static_cast<uint32_t>(sh.x) & 0xFFu) << 16)
                                       | ((static_cast<uint32_t>(sh.y) & 0xFFu) << 24);
                        }
                    }
                }

                // Unpack B fragments on the fly during mi==0 (overlapping B-unpack with mi==0 IMMAs!),
                // then reuse bf0[0..3], bf1[0..3] for mi==1..kMIters-1!
                Policy::BFrag bf0[4], bf1[4];

                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    const int m_sub = wm * kMIters + mi;
                    int32_t iacc0[4] = {0, 0, 0, 0};
                    int32_t iacc1[4] = {0, 0, 0, 0};

                    if constexpr (Loader::kGroupK == 32) {
                        // Per-32 groups (Q4_K, Q5_K, IQ4_XS): software-pipelined 2-deep IMMA + IMAD overlap.
                        Policy::AFrag af0, af1;
                        Policy::AccFrag t0_a, t1_a, t0_b, t1_b;

                        if (mi == 0) loader.unpack_pair_int8(bf0[0], bf1[0], smem_b, n16, 0, lane);
                        gguf_detail::load_a_frag_swizzled<Policy, TileK>(af0, smem_a, m_sub, 0, lane);
                        Policy::mma_c(t0_a, af0, bf0[0], 0);
                        Policy::mma_c(t1_a, af0, bf1[0], 0);

                        if (mi == 0) loader.unpack_pair_int8(bf0[1], bf1[1], smem_b, n16, 1, lane);
                        gguf_detail::load_a_frag_swizzled<Policy, TileK>(af1, smem_a, m_sub, 1, lane);
                        Policy::mma_c(t0_b, af1, bf0[1], 0);
                        Policy::mma_c(t1_b, af1, bf1[1], 0);

                        iacc0[0] = ss_lo_q4[0].x * t0_a.r[0];
                        iacc0[1] = ss_lo_q4[0].y * t0_a.r[1];
                        iacc0[2] = ss_lo_q4[0].x * t0_a.r[2];
                        iacc0[3] = ss_lo_q4[0].y * t0_a.r[3];
                        iacc1[0] = ss_hi_q4[0].x * t1_a.r[0];
                        iacc1[1] = ss_hi_q4[0].y * t1_a.r[1];
                        iacc1[2] = ss_hi_q4[0].x * t1_a.r[2];
                        iacc1[3] = ss_hi_q4[0].y * t1_a.r[3];

                        if (mi == 0) loader.unpack_pair_int8(bf0[2], bf1[2], smem_b, n16, 2, lane);
                        gguf_detail::load_a_frag_swizzled<Policy, TileK>(af0, smem_a, m_sub, 2, lane);
                        Policy::mma_c(t0_a, af0, bf0[2], 0);
                        Policy::mma_c(t1_a, af0, bf1[2], 0);

                        iacc0[0] += ss_lo_q4[1].x * t0_b.r[0];
                        iacc0[1] += ss_lo_q4[1].y * t0_b.r[1];
                        iacc0[2] += ss_lo_q4[1].x * t0_b.r[2];
                        iacc0[3] += ss_lo_q4[1].y * t0_b.r[3];
                        iacc1[0] += ss_hi_q4[1].x * t1_b.r[0];
                        iacc1[1] += ss_hi_q4[1].y * t1_b.r[1];
                        iacc1[2] += ss_hi_q4[1].x * t1_b.r[2];
                        iacc1[3] += ss_hi_q4[1].y * t1_b.r[3];

                        if (mi == 0) loader.unpack_pair_int8(bf0[3], bf1[3], smem_b, n16, 3, lane);
                        gguf_detail::load_a_frag_swizzled<Policy, TileK>(af1, smem_a, m_sub, 3, lane);
                        Policy::mma_c(t0_b, af1, bf0[3], 0);
                        Policy::mma_c(t1_b, af1, bf1[3], 0);

                        iacc0[0] += ss_lo_q4[2].x * t0_a.r[0];
                        iacc0[1] += ss_lo_q4[2].y * t0_a.r[1];
                        iacc0[2] += ss_lo_q4[2].x * t0_a.r[2];
                        iacc0[3] += ss_lo_q4[2].y * t0_a.r[3];
                        iacc1[0] += ss_hi_q4[2].x * t1_a.r[0];
                        iacc1[1] += ss_hi_q4[2].y * t1_a.r[1];
                        iacc1[2] += ss_hi_q4[2].x * t1_a.r[2];
                        iacc1[3] += ss_hi_q4[2].y * t1_a.r[3];

                        iacc0[0] += ss_lo_q4[3].x * t0_b.r[0];
                        iacc0[1] += ss_lo_q4[3].y * t0_b.r[1];
                        iacc0[2] += ss_lo_q4[3].x * t0_b.r[2];
                        iacc0[3] += ss_lo_q4[3].y * t0_b.r[3];
                        iacc1[0] += ss_hi_q4[3].x * t1_b.r[0];
                        iacc1[1] += ss_hi_q4[3].y * t1_b.r[1];
                        iacc1[2] += ss_hi_q4[3].x * t1_b.r[2];
                        iacc1[3] += ss_hi_q4[3].y * t1_b.r[3];
                    } else {
                        // Per-16 groups (Q6_K, Q3_K, IQ2_XS, IQ2_S, IQ1_M): two half-width
                        // m16n8k16_s8 MMAs per k32.
                        const int32_t zero4[4] = {0, 0, 0, 0};
                        #pragma unroll
                        for (int k32 = 0; k32 < 4; ++k32) {
                            if (mi == 0) loader.unpack_pair_int8(bf0[k32], bf1[k32], smem_b, n16, k32, lane);
                            Policy::AFrag a_frag;
                            gguf_detail::load_a_frag_swizzled<Policy, TileK>(
                                a_frag, smem_a, m_sub, k32, lane);
                            #pragma unroll
                            for (int hf = 0; hf < 2; ++hf) {
                                const uint32_t sp = ss_p_q6[k32 * 2 + hf];
                                auto sx = [](uint32_t byte) -> int32_t {
                                    if constexpr (Loader::kSubSigned) {
                                        return static_cast<int32_t>(static_cast<int8_t>(byte));
                                    } else {
                                        return static_cast<int32_t>(byte);
                                    }
                                };
                                const int32_t s0 = sx(sp & 0xFFu);
                                const int32_t s1 = sx((sp >> 8) & 0xFFu);
                                const int32_t s2 = sx((sp >> 16) & 0xFFu);
                                const int32_t s3 = sx(sp >> 24);
                                const uint32_t af0 = hf ? a_frag.r[2] : a_frag.r[0];
                                const uint32_t af1 = hf ? a_frag.r[3] : a_frag.r[1];
                                const uint32_t b0_w = hf ? bf0[k32].r[1] : bf0[k32].r[0];
                                const uint32_t b1_w = hf ? bf1[k32].r[1] : bf1[k32].r[0];

                                int32_t t0[4], t1[4];
                                gguf_detail::mma_m16n8k16_s8(t0, af0, af1, b0_w, zero4);
                                gguf_detail::mma_m16n8k16_s8(t1, af0, af1, b1_w, zero4);
                                iacc0[0] += s0 * t0[0];
                                iacc0[1] += s1 * t0[1];
                                iacc0[2] += s0 * t0[2];
                                iacc0[3] += s1 * t0[3];

                                iacc1[0] += s2 * t1[0];
                                iacc1[1] += s3 * t1[1];
                                iacc1[2] += s2 * t1[2];
                                iacc1[3] += s3 * t1[3];
                            }
                        }
                    }

                    // Single drain per K=128 tile for this (mi, ni): the activation scale is per
                    // (row, 128 of k), so it changes exactly where the int32 sum is drained.
                    float a0, a1;
                    if constexpr (kStageScales) {
                        const int lr0 = m_sub * 16 + coords.row0;
                        const int lr1 = m_sub * 16 + coords.row1;
                        a0 = smem_as[lr0];
                        a1 = smem_as[lr1];
                    } else {
                        const int gm0 = row_base + m_sub * 16 + coords.row0;
                        const int gm1 = row_base + m_sub * 16 + coords.row1;
                        a0 = (gm0 < loader.M_total)
                            ? __ldg(loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + gm0)
                            : 0.0f;
                        a1 = (gm1 < loader.M_total)
                            ? __ldg(loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + gm1)
                            : 0.0f;
                    }

                    f_acc[mi][ni][0][0] = fmaf(static_cast<float>(iacc0[0]), a0 * d_lo.x, f_acc[mi][ni][0][0]);
                    f_acc[mi][ni][0][1] = fmaf(static_cast<float>(iacc0[1]), a0 * d_lo.y, f_acc[mi][ni][0][1]);
                    f_acc[mi][ni][0][2] = fmaf(static_cast<float>(iacc0[2]), a1 * d_lo.x, f_acc[mi][ni][0][2]);
                    f_acc[mi][ni][0][3] = fmaf(static_cast<float>(iacc0[3]), a1 * d_lo.y, f_acc[mi][ni][0][3]);

                    f_acc[mi][ni][1][0] = fmaf(static_cast<float>(iacc1[0]), a0 * d_hi.x, f_acc[mi][ni][1][0]);
                    f_acc[mi][ni][1][1] = fmaf(static_cast<float>(iacc1[1]), a0 * d_hi.y, f_acc[mi][ni][1][1]);
                    f_acc[mi][ni][1][2] = fmaf(static_cast<float>(iacc1[2]), a1 * d_hi.x, f_acc[mi][ni][1][2]);
                    f_acc[mi][ni][1][3] = fmaf(static_cast<float>(iacc1[3]), a1 * d_hi.y, f_acc[mi][ni][1][3]);
                }
            }

            if constexpr (Stages < 3) {
                __syncthreads();
            }
        }
    } else {
        // ===================================================================
        // Float-scale types (Q8_0, IQ4_NL; d per 32, a_scale per 128):
        // Q8_0 v3 SOTA: 1x B-unpack + 1x d-load per K=128 tile (8x/16x reuse!)
        // + ZERO-I2F FAST PATH (kI2fBiasBits) + single K=128 a_scale drain!
        // ===================================================================
        constexpr int32_t kI2fBiasBits = static_cast<int32_t>(0x4B400000u);
        constexpr float kI2fBias = 12582912.0f;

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
                    uint8_t* sn = stage_smem + (next_step % Stages) * kStageBytes;
                    const int k_off = (k_tile_start + next_step) * TileK;
                    gguf_detail::load_a_tile_swizzled_async<int8_t, TileM, TileK, kNumThreads>(
                        sn, A, ld_a, row_base, m_valid, k_off, K, tid);
                    loader.load_tile_async(sn + kBOffset, 0, n_start, k_off, N, K, tid, kNumThreads);
                    cp_async_commit_group();
                }
            } else {
                if (next_step < num_kt) {
                    uint8_t* sn = stage_smem + (next_step % Stages) * kStageBytes;
                    const int k_off = (k_tile_start + next_step) * TileK;
                    gguf_detail::load_a_tile_swizzled_async<int8_t, TileM, TileK, kNumThreads>(
                        sn, A, ld_a, row_base, m_valid, k_off, K, tid);
                    loader.load_tile_async(sn + kBOffset, 0, n_start, k_off, N, K, tid, kNumThreads);
                    cp_async_commit_group();
                    cp_async_wait_group<Stages - 1>();
                } else {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
            }

            const uint8_t* smem_a = stage_smem + cur * kStageBytes;
            const void* smem_b = smem_a + kBOffset;

            #pragma unroll
            for (int ni = 0; ni < kN16Iters; ++ni) {
                const int n16 = wn * kN16Iters + ni;
                const int col0_lo = n_start + n16 * 16 + coords.col0;
                const int col0_hi = col0_lo + 8;

                Policy::BFrag bf0[4], bf1[4];
                float2 d_lo[4], d_hi[4];
                #pragma unroll
                for (int k32 = 0; k32 < 4; ++k32) {
                    loader.unpack_pair_int8(bf0[k32], bf1[k32], smem_b, n16, k32, lane);
                    const int g32 = kt * 4 + k32;
                    d_lo[k32] = loader.load_d_pair(g32, col0_lo);
                    d_hi[k32] = loader.load_d_pair(g32, col0_hi);
                }

                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    const int m_sub = wm * kMIters + mi;
                    float fp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float fp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                    #pragma unroll
                    for (int k32 = 0; k32 < 4; ++k32) {
                        Policy::AFrag a_frag;
                        gguf_detail::load_a_frag_swizzled<Policy, TileK>(
                            a_frag, smem_a, m_sub, k32, lane);
                        Policy::AccFrag t0, t1;
                        Policy::mma_c(t0, a_frag, bf0[k32], kI2fBiasBits);
                        Policy::mma_c(t1, a_frag, bf1[k32], kI2fBiasBits);
                        fp0[0] = fmaf(__uint_as_float(static_cast<uint32_t>(t0.r[0])) - kI2fBias, d_lo[k32].x, fp0[0]);
                        fp0[1] = fmaf(__uint_as_float(static_cast<uint32_t>(t0.r[1])) - kI2fBias, d_lo[k32].y, fp0[1]);
                        fp0[2] = fmaf(__uint_as_float(static_cast<uint32_t>(t0.r[2])) - kI2fBias, d_lo[k32].x, fp0[2]);
                        fp0[3] = fmaf(__uint_as_float(static_cast<uint32_t>(t0.r[3])) - kI2fBias, d_lo[k32].y, fp0[3]);

                        fp1[0] = fmaf(__uint_as_float(static_cast<uint32_t>(t1.r[0])) - kI2fBias, d_hi[k32].x, fp1[0]);
                        fp1[1] = fmaf(__uint_as_float(static_cast<uint32_t>(t1.r[1])) - kI2fBias, d_hi[k32].y, fp1[1]);
                        fp1[2] = fmaf(__uint_as_float(static_cast<uint32_t>(t1.r[2])) - kI2fBias, d_hi[k32].x, fp1[2]);
                        fp1[3] = fmaf(__uint_as_float(static_cast<uint32_t>(t1.r[3])) - kI2fBias, d_hi[k32].y, fp1[3]);
                    }

                    const int gm0 = row_base + m_sub * 16 + coords.row0;
                    const int gm1 = row_base + m_sub * 16 + coords.row1;
                    const float a0 = (gm0 < loader.M_total)
                        ? __ldg(loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + gm0)
                        : 0.0f;
                    const float a1 = (gm1 < loader.M_total)
                        ? __ldg(loader.a_scale + static_cast<int64_t>(kt) * loader.M_total + gm1)
                        : 0.0f;

                    f_acc[mi][ni][0][0] = fmaf(fp0[0], a0, f_acc[mi][ni][0][0]);
                    f_acc[mi][ni][0][1] = fmaf(fp0[1], a0, f_acc[mi][ni][0][1]);
                    f_acc[mi][ni][0][2] = fmaf(fp0[2], a1, f_acc[mi][ni][0][2]);
                    f_acc[mi][ni][0][3] = fmaf(fp0[3], a1, f_acc[mi][ni][0][3]);

                    f_acc[mi][ni][1][0] = fmaf(fp1[0], a0, f_acc[mi][ni][1][0]);
                    f_acc[mi][ni][1][1] = fmaf(fp1[1], a0, f_acc[mi][ni][1][1]);
                    f_acc[mi][ni][1][2] = fmaf(fp1[2], a1, f_acc[mi][ni][1][2]);
                    f_acc[mi][ni][1][3] = fmaf(fp1[3], a1, f_acc[mi][ni][1][3]);
                }
            }

            if constexpr (Stages < 3) {
                __syncthreads();
            }
        }
    }

    // Register epilogue (ZERO acc_smem!): write whole units directly to C,
    // or cut units directly to partial_dst via __stcg.
    if (partial_dst == nullptr) {
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int gr0 = row_base + (wm * kMIters + mi) * 16 + coords.row0;
            const int gr1 = row_base + (wm * kMIters + mi) * 16 + coords.row1;
            #pragma unroll
            for (int ni = 0; ni < kN16Iters; ++ni) {
                const int n16 = wn * kN16Iters + ni;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int gc0 = n_start + n16 * 16 + h * 8 + coords.col0;
                    if (gc0 + 1 < N) {
                        if (gr0 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                C + static_cast<int64_t>(gr0) * N + gc0) =
                                __floats2bfloat162_rn(f_acc[mi][ni][h][0], f_acc[mi][ni][h][1]);
                        }
                        if (gr1 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                C + static_cast<int64_t>(gr1) * N + gc0) =
                                __floats2bfloat162_rn(f_acc[mi][ni][h][2], f_acc[mi][ni][h][3]);
                        }
                    } else if (gc0 < N) {
                        if (gr0 < M) C[static_cast<int64_t>(gr0) * N + gc0] = __float2bfloat16_rn(f_acc[mi][ni][h][0]);
                        if (gr1 < M) C[static_cast<int64_t>(gr1) * N + gc0] = __float2bfloat16_rn(f_acc[mi][ni][h][2]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi) {
            const int r0 = (wm * kMIters + mi) * 16 + coords.row0;
            const int r1 = (wm * kMIters + mi) * 16 + coords.row1;
            #pragma unroll
            for (int ni = 0; ni < kN16Iters; ++ni) {
                const int n16 = wn * kN16Iters + ni;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c0 = n16 * 16 + h * 8 + coords.col0;
                    __stcg(
                        reinterpret_cast<float2*>(partial_dst + r0 * TileN + c0),
                        make_float2(f_acc[mi][ni][h][0], f_acc[mi][ni][h][1]));
                    __stcg(
                        reinterpret_cast<float2*>(partial_dst + r1 * TileN + c0),
                        make_float2(f_acc[mi][ni][h][2], f_acc[mi][ni][h][3]));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host type dispatch
// ---------------------------------------------------------------------------
// Calls `f(std::integral_constant<int, T>{})` for the served GGUF type T named by
// `ggml_type`; false when no loader decodes it. The one list every GGUF op dispatches on.
template <typename F>
inline bool dispatch_gguf_type(int ggml_type, F&& f)
{
    switch (ggml_type) {
#define ARBI_SK_GGUF_CASE(T) \
    case T:                  \
        f(std::integral_constant<int, T>{}); \
        return true;
        ARBI_SK_GGUF_CASE(GGUF_Q8_0)
        ARBI_SK_GGUF_CASE(GGUF_Q2_K)
        ARBI_SK_GGUF_CASE(GGUF_Q3_K)
        ARBI_SK_GGUF_CASE(GGUF_Q4_K)
        ARBI_SK_GGUF_CASE(GGUF_Q5_K)
        ARBI_SK_GGUF_CASE(GGUF_Q6_K)
        ARBI_SK_GGUF_CASE(GGUF_IQ2_XXS)
        ARBI_SK_GGUF_CASE(GGUF_IQ2_XS)
        ARBI_SK_GGUF_CASE(GGUF_IQ3_XXS)
        ARBI_SK_GGUF_CASE(GGUF_IQ4_NL)
        ARBI_SK_GGUF_CASE(GGUF_IQ3_S)
        ARBI_SK_GGUF_CASE(GGUF_IQ2_S)
        ARBI_SK_GGUF_CASE(GGUF_IQ4_XS)
        ARBI_SK_GGUF_CASE(GGUF_IQ1_M)
#undef ARBI_SK_GGUF_CASE
        default:
            return false;
    }
}

}  // namespace arbi::streamk
