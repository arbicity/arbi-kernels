// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// ARBI'S WEIGHT-FORMAT POLICIES (`arbi::wf::WeightFormat`, docs/design/weight-format-policy.md).
//
// Every arbi mode stores int8 weights, so every policy here decodes to int8 for the integer MMA
// with int32 accumulation (`kOperand = kInt8`): a scale is never folded into the operand.
//
//   ArbiTrellisPolicy<R, CB>   TRELLIS_2D_L16_R4..R12, codebook ih4 (CB 0, registers only),
//                              gauss256 (CB 1, a 256-byte table) or gauss256w (CB 2, the same
//                              table behind a 24-bit window). Per-output-column fp16 scale.
//   ArbiLutPolicy<MODE>        PRMT_3B / PRMT_4B (Lloyd-Max LUT, K=128 fp16 scale) and
//                              SB256_K32_4B / SB256_K32_5B (LUT, K=32 q6 sub-scales).
//   ArbiVq4dPolicy<ENTRIES>    VQ4D_512 / VQ4D_1024: a 4-D int8 codebook plus four sign bits.
//
// THE POSITION ORDER is the concept's tensor_core_perm: lane t = 4g + a holds columns g and g + 8
// over k rows {2a, 2a+1, 2a+8, 2a+9}, v[h] the four values of column g + 8h in that row order.
// Arbi's own kernels hold the m16n8k32 B fragment's natural order instead (k rows 4a..4a+3); the
// two differ by a relabelling of k inside a 16-row tile, the same for every column, which the
// int8 mainloops already apply to the activation (rho, `_skinny_gemm_moe_wave_i8.cuh`).
//
// THE LANE MAP. A trellis tile is ONE chain of 128 2-D pairs (pair p: column p / 8, k rows
// 2(p % 8), +1), and pair p's state is the window of the LSB-first stream ending at bit (p + 1) R,
// zero before bit 0: 16 bits, or 24 for gauss256w. Any pair is therefore read straight from the
// stored bits, no repack: lane t's pairs are 8g + a and 8g + a + 4 (column g) and those plus 64
// (column g + 8). The two columns sit 64 chain steps apart, and a chain cannot be reordered
// without re-encoding it, so the trellis is a GATHER policy (`decode_gather`: four windows read
// through the mainloop's word source under the zero-fill boundary). The LUT and VQ modes are
// independent fields per element or per 4-vector, repacked once at load
// (`weight_quant/arbi/wf_repack.py`) into tiles whose lane reads one short run: SPAN policies.
//
// THE WINDOW READ here (`ArbiTrellisPolicy::window`) is the semantics of #10726's
// `kernels/streamk/csrc/_streamk_trellis_window.cuh` (`trellis_window::pair` / `Row`, generic in
// the window width), restated so this header includes nothing from an unmerged branch. Once that
// lands, the reader moves to `kernels/weight_format/` as the one arbi window reader and this
// policy calls it.
//
// `__host__ __device__` throughout, and portable C++ in every decode, so the CPU test
// (tests/test_arbi_weight_format_policy.py) runs THESE lines on a host and holds them to
// `format.unpack_int8_rotated`.

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#include "weight_format.cuh"
#include "trellis_codec.cuh"

namespace arbi::wf {

//: The ArbiMode ids (`format.ArbiMode`) the LUT and VQ policies are named by.
enum ArbiModeId : int {
    kArbiPrmt3b = 0,
    kArbiVq4d512 = 1,
    kArbiVq4d1024 = 2,
    kArbiPrmt4b = 3,
    kArbiSb256K32b4 = 4,
    kArbiSb256K32b5 = 5,
};

//: The 64 stream bits from bit `off0` (0..31) of `w0` on, LSB-first (bit i of word j is stream bit
//: 32 j + i): the lane's run normalised into one register, each field then a constant shift.
__host__ __device__ __forceinline__ uint64_t arbi_lsb_run(uint32_t w0, uint32_t w1, uint32_t w2,
                                                         int off0)
{
    const uint64_t a = ((uint64_t)w1 << 32) | (uint64_t)w0;
    return off0 == 0 ? a : (a >> off0) | ((uint64_t)w2 << (64 - off0));
}

//: Words a lane span reaches, over every lane: `bits` from the lane's start bit offset.
template <class StartFn>
__host__ __device__ constexpr int arbi_span_words(StartFn start, int bits)
{
    int max_off = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int off = start(lane) & 31;
        if (off > max_off) max_off = off;
    }
    return (max_off + bits + 31) / 32;
}

// ── the 2D L16 trellis ─────────────────────────────────────────────────────

//: The chain step (pair) lane `lane` decodes for column half `h` and k-row pair `q` (q = 0: rows
//: 2a, 2a+1; q = 1: rows 2a+8, 2a+9).
__host__ __device__ constexpr int arbi_trellis_step(int lane, int h, int q)
{
    return 8 * (lane >> 2) + (lane & 3) + 4 * q + 64 * h;
}

__host__ __device__ __forceinline__ uint32_t arbi_ih4_hash(uint32_t s)
{
    const uint32_t h = s * 0x9E3779B1u + 0x85EBCA77u;
    return h ^ (h >> 13);
}

//: ih4: the int8 pair of state s0 in bytes 0, 1 and of s1 in bytes 2, 3. Each value is
//: (nibble sum of a 16-bit half of the hash - 30) * 4, in [-120, 120]: format.py's
//: `ih4_cubic_2imad_l16_codebook` (cb0 the low half, cb1 the high).
__host__ __device__ __forceinline__ uint32_t arbi_ih4_pairs(uint32_t s0, uint32_t s1)
{
    const uint32_t h0 = arbi_ih4_hash(s0);
    const uint32_t h1 = arbi_ih4_hash(s1);
    uint32_t a0 = (h0 & 0x0F0F0F0Fu) + ((h0 >> 4) & 0x0F0F0F0Fu);
    uint32_t a1 = (h1 & 0x0F0F0F0Fu) + ((h1 >> 4) & 0x0F0F0F0Fu);
    // Bytes 0 and 2 become the two halves' nibble sums (<= 60: no carry between bytes).
    a0 += a0 >> 8;
    a1 += a1 >> 8;
    const uint32_t u = (a0 & 0xFFu) | ((a0 >> 8) & 0xFF00u) | ((a1 & 0xFFu) << 16)
                       | ((a1 << 8) & 0xFF000000u);
    // u * 4 + 8 <= 248 per byte; XOR 0x80 is the -128 that makes (u - 30) * 4.
    return (u * 4u + 0x08080808u) ^ 0x80808080u;
}

//: gauss256: the hash's two low bytes index the 256-entry int8 quantile table.
__host__ __device__ __forceinline__ uint32_t arbi_gauss_pairs(uint32_t s0, uint32_t s1,
                                                              const int8_t* __restrict__ lut)
{
    const uint32_t h0 = arbi_ih4_hash(s0);
    const uint32_t h1 = arbi_ih4_hash(s1);
    return (uint32_t)(uint8_t)lut[h0 & 0xFFu] | ((uint32_t)(uint8_t)lut[(h0 >> 8) & 0xFFu] << 8)
           | ((uint32_t)(uint8_t)lut[h1 & 0xFFu] << 16)
           | ((uint32_t)(uint8_t)lut[(h1 >> 8) & 0xFFu] << 24);
}

//: gauss256w: a 24-bit state, one multiply-add with no xorshift, and the product's bytes 3 and 2
//: index the same table (`_trellis_wide.WIDE_MUL` / `WIDE_ADD`).
__host__ __device__ __forceinline__ uint32_t arbi_gauss_wide_pairs(uint32_t s0, uint32_t s1,
                                                                   const int8_t* __restrict__ lut)
{
    const uint32_t h0 = s0 * 0x9E377701u + 0x85EBCA77u;
    const uint32_t h1 = s1 * 0x9E377701u + 0x85EBCA77u;
    return (uint32_t)(uint8_t)lut[h0 >> 24] | ((uint32_t)(uint8_t)lut[(h0 >> 16) & 0xFFu] << 8)
           | ((uint32_t)(uint8_t)lut[h1 >> 24] << 16)
           | ((uint32_t)(uint8_t)lut[(h1 >> 16) & 0xFFu] << 24);
}

//: The codebook ids `arbi_meta[4]` stores (`format.TRELLIS_CODEBOOK_*`).
enum ArbiTrellisCodebook : int {
    kArbiCbIh4 = 0,
    kArbiCbGauss256 = 1,
    kArbiCbGauss256W = 2,
    kArbiCbW20LloydTb = 3,
};

//: One trellis tensor: tile (nt, kt) at `tiles + (nt * (K / 16) + kt) * 4R`, the checkpoint's
//: `[N/16, K/16, 16R]` uint8 plane read as uint32 (little-endian, as stored).
struct ArbiTrellisPlanes {
    const uint32_t* tiles;
    const __half* scale;  //: [N], one per output column
    const int8_t* lut;    //: gauss256 / gauss256w's 256 entries; unused by ih4
    bool dual_had;        //: the checkpoint also rotates N (`arbi_meta`'s dual-H flag)
    int k;                //: K
};

template <int R_, int CB_>
struct ArbiTrellisPolicy {
    static_assert(R_ >= 4 && R_ <= 12, "arbi trellis rates are R = 4..12 bits per 2-D pair");
    static_assert(CB_ >= kArbiCbIh4 && CB_ <= kArbiCbW20LloydTb,
                  "arbi trellis codebooks: 0 = ih4, 1 = gauss256, 2 = gauss256w, 3 = w20lloyd-tb");
    using Planes = ArbiTrellisPlanes;
    static constexpr int kR = R_;
    static constexpr int kCodebook = CB_;
    //: State bits: gauss256w is 24, w20lloyd-tb is 20, the others are 16.
    static constexpr int kWindow = CB_ == kArbiCbGauss256W ? 24 : (CB_ == kArbiCbW20LloydTb ? 20 : 16);
    static constexpr Operand kOperand = Operand::kInt8;
    static constexpr int kTileWords = 4 * R_;
    static constexpr int kGroupK = 0;
    static constexpr bool kOffset = false;
    static constexpr bool kRotates = true;
    static constexpr int kTableBytes = CB_ == kArbiCbIh4 ? 0 : 256;

    static constexpr Boundary kBoundary
        = CB_ == kArbiCbW20LloydTb ? Boundary::kWrap : Boundary::kZeroFill;

    //: Step `step`'s state: the kWindow bits ending at stream bit (step + 1) R, from the two words
    //: the window starts in (`tile_word` applies `kBoundary`: zero-fill or tail-biting wrap).
    __host__ __device__ __forceinline__ static uint32_t extract_window(uint32_t lo, uint32_t hi,
                                                                       int shift)
    {
        constexpr uint32_t kMask = (1u << kWindow) - 1u;
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(lo, hi, shift) & kMask;
#else
        const uint64_t x = ((uint64_t)hi << 32) | (uint64_t)lo;
        return (uint32_t)(x >> shift) & kMask;
#endif
    }

    template <class WordAt>
    __host__ __device__ __forceinline__ static uint32_t window(WordAt&& word, int step)
    {
        const int bit = (step + 1) * R_ - kWindow;
        const int j = bit >> 5;  // floor: the first steps' windows start before the tile
        const uint32_t lo = tile_word<ArbiTrellisPolicy>(word, j);
        const uint32_t hi = tile_word<ArbiTrellisPolicy>(word, j + 1);
        return extract_window(lo, hi, bit & 31);
    }

    //: Read a lane's adjacent k-row pair (`step0` and `step0 + 4`), reusing the shared middle word
    //: when `4 * R_ <= 32` (R <= 8) to cut SMEM tile loads from 4 down to 3 per column half.
    template <class WordAt>
    __host__ __device__ __forceinline__ static void window_pair(WordAt&& word, int step0,
                                                                uint32_t& s0, uint32_t& s1)
    {
        if constexpr (R_ <= 8) {
            const int bit0 = (step0 + 1) * R_ - kWindow;
            const int bit1 = bit0 + 4 * R_;
            const int j0 = bit0 >> 5;
            const int j1 = bit1 >> 5;
            const uint32_t w0 = tile_word<ArbiTrellisPolicy>(word, j0);
            const uint32_t w1 = tile_word<ArbiTrellisPolicy>(word, j0 + 1);
            s0 = extract_window(w0, w1, bit0 & 31);
            s1 = (j1 == j0)
                     ? extract_window(w0, w1, bit1 & 31)
                     : extract_window(w1, tile_word<ArbiTrellisPolicy>(word, j0 + 2), bit1 & 31);
        } else {
            s0 = window(word, step0);
            s1 = window(word, step0 + 4);
        }
    }

    template <class WordAt>
    __host__ __device__ __forceinline__ static void decode_gather(int lane, WordAt&& word,
                                                                  const void* table, uint32_t (&v)[2])
    {
        const int8_t* lut = static_cast<const int8_t*>(table);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t s0, s1;
            window_pair(word, arbi_trellis_step(lane, h, 0), s0, s1);
            if constexpr (CB_ == kArbiCbW20LloydTb)
                v[h] = arbi_w20_pairs(s0, s1, lut);
            else if constexpr (CB_ == kArbiCbGauss256W)
                v[h] = arbi_gauss_wide_pairs(s0, s1, lut);
            else if constexpr (CB_ == kArbiCbGauss256)
                v[h] = arbi_gauss_pairs(s0, s1, lut);
            else
                v[h] = arbi_ih4_pairs(s0, s1);
        }
    }

    //: Built-in LUT pointer for codebooks that carry a fixed table (currently w20lloyd-tb).
    __host__ __device__ static const int8_t* builtin_lut()
    {
        if constexpr (CB_ == kArbiCbW20LloydTb) {
#if defined(__CUDA_ARCH__)
            return kArbiLloydW20LutDev;
#else
            return kArbiLloydW20Lut;
#endif
        } else {
            return nullptr;
        }
    }

    __host__ __device__ static void load_builtin_table(void* smem, int tid, int nthreads)
    {
        if constexpr (CB_ == kArbiCbW20LloydTb) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(builtin_lut());
            uint32_t* dst = static_cast<uint32_t*>(smem);
            for (int i = tid; i < kTableBytes / 4; i += nthreads) dst[i] = src[i];
        }
    }

    //: The rotations and scales (`arbi::wf::in_rotates` ..): H_128 over K, no input scale; H_128
    //: over N only for a dual-H checkpoint; the per-column scale after it.
    __host__ __device__ static bool in_rotates(const Planes&) { return true; }
    __host__ __device__ static bool out_rotates(const Planes& p) { return p.dual_had; }
    __host__ __device__ static const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static const __half* out_scale(const Planes& p) { return p.scale; }

    __host__ __device__ static float col_scale(const Planes& p, int n) { return __half2float(p.scale[n]); }
    //: N-major tiles: (nt, kt) at (nt * K/16 + kt) * kTileWords.
    __host__ __device__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + ((size_t)nt * (p.k / 16) + kt) * kTileWords;
    }
    __host__ __device__ static void load_table(void* smem, const Planes& p, int tid, int nthreads)
    {
        if constexpr (kTableBytes > 0) {
            const int8_t* src_lut = p.lut != nullptr ? p.lut : builtin_lut();
            for (int i = tid; i < kTableBytes / 4; i += nthreads)
                static_cast<uint32_t*>(smem)[i] = reinterpret_cast<const uint32_t*>(src_lut)[i];
        }
    }
};

// ── the LUT modes ──────────────────────────────────────────────────────────

//: One LUT or VQ tensor after the load-time repack (`wf_repack.repack_arbi_tiles`): tile (nt, kt)
//: at `tiles + (nt * (K / 16) + kt) * kTileWords`.
struct ArbiPackedPlanes {
    const uint32_t* tiles;
    const __half* scale;   //: K=128 modes [N, K/128]; SB256 [N, K/256]
    const uint8_t* sub;    //: SB256 only: q6 sub-scales [N, K/32]
    const void* table;     //: the LUT (int8) or the VQ codebook (int8 x 4 per uint32)
    int k;                 //: K
};

//: PRMT_3B / PRMT_4B / SB256_K32_4B / SB256_K32_5B. Position p's LUT index is stream bits
//: [B p, B (p + 1)) of the repacked tile, LSB-first, so lane t's eight are one run from 8 B t.
template <int MODE>
struct ArbiLutPolicy {
    static_assert(MODE == kArbiPrmt3b || MODE == kArbiPrmt4b || MODE == kArbiSb256K32b4
                      || MODE == kArbiSb256K32b5,
                  "the LUT modes are PRMT_3B, PRMT_4B, SB256_K32_4B and SB256_K32_5B");
    using Planes = ArbiPackedPlanes;
    static constexpr int kIndexBits = MODE == kArbiPrmt3b ? 3 : MODE == kArbiSb256K32b5 ? 5 : 4;
    static constexpr bool kSuperBlock = MODE == kArbiSb256K32b4 || MODE == kArbiSb256K32b5;
    static constexpr Operand kOperand = Operand::kInt8;
    static constexpr int kTileWords = 8 * kIndexBits;
    static constexpr int kGroupK = kSuperBlock ? 32 : 128;
    static constexpr bool kOffset = false;
    //: H_128 on K before the walk, no sign vector.
    static constexpr bool kRotates = true;
    static constexpr int kTableBytes = 1 << kIndexBits;

    __host__ __device__ static constexpr int lane_start(int lane) { return 8 * kIndexBits * lane; }
    static constexpr int kSpanW
        = arbi_span_words([](int l) { return lane_start(l); }, 8 * kIndexBits);
    static_assert(kSpanW <= 3 && 8 * kIndexBits <= 64, "a lane's eight fields fit one register");

    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int off0,
                                                           const void* table, uint32_t (&v)[2])
    {
        const uint64_t f = arbi_lsb_run(w[0], w[1], w[2], off0);
        const int8_t* lut = static_cast<const int8_t*>(table);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t r = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t idx
                    = (uint32_t)(f >> (kIndexBits * (4 * i + j))) & ((1u << kIndexBits) - 1u);
                r |= (uint32_t)(uint8_t)lut[idx] << (8 * j);
            }
            v[i] = r;
        }
    }

    //: Group g's scale at output column n: the int32 sum of a group times this, in fp32.
    __host__ __device__ static float group_scale(const Planes& p, int n, int g)
    {
        if constexpr (kSuperBlock)
            return __half2float(p.scale[(size_t)n * (p.k / 256) + g / 8])
                   * (float)p.sub[(size_t)n * (p.k / 32) + g];
        else
            return __half2float(p.scale[(size_t)n * (p.k / 128) + g]);
    }
    __host__ __device__ static float2 group_affine(const Planes& p, int n, int g)
    {
        return make_float2(group_scale(p, n, g), 0.0f);
    }
    __host__ __device__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + ((size_t)nt * (p.k / 16) + kt) * kTileWords;
    }
    //: H_128 over K, no input or output scale: the group scale is the whole scale.
    __host__ __device__ static bool in_rotates(const Planes&) { return true; }
    __host__ __device__ static bool out_rotates(const Planes&) { return false; }

    __host__ __device__ static void load_table(void* smem, const Planes& p, int tid, int nthreads)
    {
        for (int i = tid; i < kTableBytes / 4; i += nthreads)
            static_cast<uint32_t*>(smem)[i] = static_cast<const uint32_t*>(p.table)[i];
    }
};

// ── the 4-D VQ modes ───────────────────────────────────────────────────────

//: VQ4D_512 / VQ4D_1024. A vector is four consecutive k rows of one column (k rows 4j..4j+3), so
//: in the position order it is SPLIT between lanes 4g + 2j' and 4g + 2j' + 1 (rows 2a, 2a+1 are
//: its half a % 2). The repack stores the four vectors a lane pair shares as one record, each
//: vector its index then its four sign bits, in a slot of `kSlotBits` (an EVEN count) with one
//: pad bit before the record: the even lane starts at the record (an odd bit offset), the odd
//: lane at the pad (an even one), so `off0`'s parity tells the decode which half is its own.
//: The record's vectors: (g, j), (g, j + 2), (g + 8, j), (g + 8, j + 2), j = a / 2.
template <int ENTRIES>
struct ArbiVq4dPolicy {
    static_assert(ENTRIES == 512 || ENTRIES == 1024, "the VQ4D codebooks are 512 and 1024 entries");
    using Planes = ArbiPackedPlanes;
    static constexpr int kIndexBits = ENTRIES == 512 ? 9 : 10;
    static constexpr int kVecBits = kIndexBits + 4;
    static constexpr int kSlotBits = 4 * kVecBits + 2;
    static constexpr Operand kOperand = Operand::kInt8;
    static_assert((16 * kSlotBits) % 32 == 0, "sixteen slots are whole words");
    static constexpr int kTileWords = 16 * kSlotBits / 32;
    static constexpr int kGroupK = 128;
    static constexpr bool kOffset = false;
    static constexpr bool kRotates = true;
    static constexpr int kTableBytes = 4 * ENTRIES;

    __host__ __device__ static constexpr int lane_start(int lane)
    {
        return kSlotBits * (lane >> 1) + 1 - (lane & 1);
    }
    static constexpr int kSpanW
        = arbi_span_words([](int l) { return lane_start(l); }, 1 + 4 * kVecBits);
    static_assert(kSpanW <= 3 && 1 + 4 * kVecBits <= 64, "a lane's record fits one register");

    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int off0,
                                                           const void* table, uint32_t (&v)[2])
    {
        const uint64_t f = arbi_lsb_run(w[0], w[1], w[2], off0);
        const uint32_t half = (uint32_t)(off0 & 1) ^ 1u;
        const uint32_t* cb = static_cast<const uint32_t*>(table);
        uint32_t two[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t rec = (uint32_t)(f >> (half + kVecBits * q)) & ((1u << kVecBits) - 1u);
            const uint32_t mag4 = cb[rec & ((1u << kIndexBits) - 1u)];
            const uint32_t sg = rec >> kIndexBits;
            uint32_t r = 0u;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t e = 2u * half + (uint32_t)j;
                const int8_t m = (int8_t)(uint8_t)(mag4 >> (8u * e));
                const int8_t s = ((sg >> e) & 1u) ? (int8_t)-m : m;
                r |= (uint32_t)(uint8_t)s << (8 * j);
            }
            two[q] = r;
        }
        v[0] = two[0] | (two[1] << 16);
        v[1] = two[2] | (two[3] << 16);
    }

    __host__ __device__ static float group_scale(const Planes& p, int n, int g)
    {
        return __half2float(p.scale[(size_t)n * (p.k / 128) + g]);
    }
    __host__ __device__ static float2 group_affine(const Planes& p, int n, int g)
    {
        return make_float2(group_scale(p, n, g), 0.0f);
    }
    __host__ __device__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + ((size_t)nt * (p.k / 16) + kt) * kTileWords;
    }
    //: H_128 over K, no input or output scale: the group scale is the whole scale.
    __host__ __device__ static bool in_rotates(const Planes&) { return true; }
    __host__ __device__ static bool out_rotates(const Planes&) { return false; }

    __host__ __device__ static void load_table(void* smem, const Planes& p, int tid, int nthreads)
    {
        for (int i = tid; i < ENTRIES; i += nthreads)
            static_cast<uint32_t*>(smem)[i] = static_cast<const uint32_t*>(p.table)[i];
    }
};

static_assert(WeightFormat<ArbiTrellisPolicy<4, 0>> && WeightFormat<ArbiTrellisPolicy<12, 1>>
                  && WeightFormat<ArbiTrellisPolicy<11, 2>> && WeightFormat<ArbiTrellisPolicy<12, 2>>
                  && WeightFormat<ArbiTrellisPolicy<7, 3>> && WeightFormat<ArbiTrellisPolicy<8, 3>>
                  && WeightFormat<ArbiLutPolicy<kArbiPrmt3b>>
                  && WeightFormat<ArbiLutPolicy<kArbiSb256K32b5>>
                  && WeightFormat<ArbiVq4dPolicy<512>> && WeightFormat<ArbiVq4dPolicy<1024>>,
              "every arbi mode is a weight-format policy");
static_assert(GatherFormat<ArbiTrellisPolicy<8, 2>> && SpanFormat<ArbiLutPolicy<kArbiPrmt4b>>
                  && SpanFormat<ArbiVq4dPolicy<512>> && AddressedFormat<ArbiTrellisPolicy<8, 0>>
                  && AddressedFormat<ArbiVq4dPolicy<1024>> && int8_step<ArbiTrellisPolicy<8, 0>>() == 1.0f,
              "the trellis gathers, the repacked modes read a span, and every arbi tile is addressed");

}  // namespace arbi::wf
