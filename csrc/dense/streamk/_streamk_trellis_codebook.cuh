// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The arbi trellis codebooks: their ids (as ``arbi_meta[4]`` stores them), their int8 tables, and what each decodes
// with. Every kernel that decodes trellis weights reads a codebook through this header (the streamk ops' and the
// 2:4 sparse-activation path's), so a codebook is one entry here and its table's data.
// The tables are static: each translation unit that decodes holds its own copy in its constant bank.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace trellis_codebook {

// Exact 256-entry Gaussian quantile int8 LUT (sigma=38.0), bit-exact with gauss256_codebook().
static __device__ __constant__ int8_t kGauss256Lut[256] = {
    -110,  -96,  -89,  -84,  -80,  -77,  -74,  -72,  -70,  -68,  -66,  -64,  -63,  -62,  -60,  -59,
     -58,  -57,  -55,  -54,  -53,  -52,  -51,  -51,  -50,  -49,  -48,  -47,  -46,  -46,  -45,  -44,
     -43,  -43,  -42,  -41,  -41,  -40,  -39,  -39,  -38,  -37,  -37,  -36,  -36,  -35,  -35,  -34,
     -33,  -33,  -32,  -32,  -31,  -31,  -30,  -30,  -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,
     -25,  -25,  -24,  -24,  -24,  -23,  -23,  -22,  -22,  -21,  -21,  -20,  -20,  -20,  -19,  -19,
     -18,  -18,  -18,  -17,  -17,  -16,  -16,  -15,  -15,  -15,  -14,  -14,  -13,  -13,  -13,  -12,
     -12,  -12,  -11,  -11,  -10,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,   -7,   -7,   -6,
      -6,   -5,   -5,   -5,   -4,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,   -1,    0,
       0,    1,    1,    1,    2,    2,    2,    3,    3,    4,    4,    4,    5,    5,    5,    6,
       6,    7,    7,    7,    8,    8,    8,    9,    9,   10,   10,   10,   11,   11,   12,   12,
      12,   13,   13,   13,   14,   14,   15,   15,   15,   16,   16,   17,   17,   18,   18,   18,
      19,   19,   20,   20,   20,   21,   21,   22,   22,   23,   23,   24,   24,   24,   25,   25,
      26,   26,   27,   27,   28,   28,   29,   29,   30,   30,   31,   31,   32,   32,   33,   33,
      34,   35,   35,   36,   36,   37,   37,   38,   39,   39,   40,   41,   41,   42,   43,   43,
      44,   45,   46,   46,   47,   48,   49,   50,   51,   51,   52,   53,   54,   55,   57,   58,
      59,   60,   62,   63,   64,   66,   68,   70,   72,   74,   77,   80,   84,   89,   96,  110,
};

// Codebook 3's table (_trellis_w20.W20_TABLE): gauss256's shape, its tails moved by Lloyd iterations under the
// exact search.
static __device__ __constant__ int8_t kLloydW20Lut[256] = {
    -120, -101,  -90,  -84,  -80,  -77,  -74,  -72,  -70,  -68,  -66,  -64,  -63,  -62,  -60,  -59,
     -58,  -57,  -55,  -54,  -53,  -52,  -51,  -51,  -50,  -49,  -48,  -47,  -46,  -46,  -45,  -44,
     -43,  -43,  -42,  -41,  -41,  -40,  -39,  -39,  -38,  -37,  -37,  -36,  -36,  -35,  -35,  -34,
     -33,  -33,  -32,  -32,  -31,  -31,  -30,  -30,  -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,
     -25,  -25,  -24,  -24,  -24,  -23,  -23,  -22,  -22,  -21,  -21,  -20,  -20,  -20,  -19,  -19,
     -18,  -18,  -18,  -17,  -17,  -16,  -16,  -15,  -15,  -15,  -14,  -14,  -13,  -13,  -13,  -12,
     -12,  -12,  -11,  -11,  -10,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,   -7,   -7,   -6,
      -6,   -5,   -5,   -5,   -4,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,   -1,    0,
       0,    1,    1,    1,    2,    2,    2,    3,    3,    4,    4,    4,    5,    5,    5,    6,
       6,    7,    7,    7,    8,    8,    8,    9,    9,   10,   10,   10,   11,   11,   12,   12,
      12,   13,   13,   13,   14,   14,   15,   15,   15,   16,   16,   17,   17,   18,   18,   18,
      19,   19,   20,   20,   20,   21,   21,   22,   22,   23,   23,   24,   24,   24,   25,   25,
      26,   26,   27,   27,   28,   28,   29,   29,   30,   30,   31,   31,   32,   32,   33,   33,
      34,   35,   35,   36,   36,   37,   37,   38,   39,   39,   40,   41,   41,   42,   43,   43,
      44,   45,   46,   46,   47,   48,   49,   50,   51,   51,   52,   53,   54,   55,   57,   58,
      59,   60,   62,   63,   64,   66,   68,   70,   72,   74,   77,   80,   84,   90,  101,  121,
};

// Codebook ids, as ``arbi_meta[4]`` stores them.
constexpr int kCbIh4 = 0;         // 16-bit window, nibble sums
constexpr int kCbGauss256 = 1;    // 16-bit window, hashed Gaussian table
constexpr int kCbGauss256W = 2;   // 24-bit window, top product bytes into the same table
constexpr int kCbW20LloydTb = 3;  // 20-bit window, the same hash into the Lloyd table, tail-biting

// What a codebook decodes with: its window (the stored bits a step's two weights depend on), its table, whether the
// bits before a tile's first are zeros or the tile's own last bits (tail-biting), and its hash. Windows past 16 bits
// take the wide hash, h = window * mul + add, whose bytes 3 and 2 index the table; 16-bit ones the IH4 hash (mul and
// add unused). Another codebook is one entry here.
enum class CbTable { NONE, GAUSS256, LLOYD_W20 };
struct CodebookSpec {
    int window;
    CbTable table;
    bool ring;
    uint32_t mul;
    uint32_t add;
};

// gauss256w's wide hash. The newest symbol sits in the window's top bits, so the low half of the multiplier is the
// lattice step between the pairs one state can choose from.
constexpr uint32_t kWideHashMul = 0x9E377701u;
constexpr uint32_t kWideHashAdd = 0x85EBCA77u;
// Codebook 3's multiplier, K << 4 (_trellis_w20.W20_MUL): its four clear low bits take the window's mask and shift
// for free in the two-step form (wide_hash_x24).
constexpr uint32_t kW20HashMul = 0x3C51F050u;

template <int CODEBOOK>
__host__ __device__ constexpr CodebookSpec codebook_spec()
{
    static_assert(CODEBOOK >= kCbIh4 && CODEBOOK <= kCbW20LloydTb, "unknown trellis codebook");
    if constexpr (CODEBOOK == kCbIh4) return {16, CbTable::NONE, false, 0u, 0u};
    else if constexpr (CODEBOOK == kCbGauss256) return {16, CbTable::GAUSS256, false, 0u, 0u};
    else if constexpr (CODEBOOK == kCbGauss256W) return {24, CbTable::GAUSS256, false, kWideHashMul, kWideHashAdd};
    else return {20, CbTable::LLOYD_W20, true, kW20HashMul, kWideHashAdd};
}

template <int CODEBOOK>
inline constexpr bool kCbWide = codebook_spec<CODEBOOK>().window > 16;

// A wide codebook's hash of one window (the stored bits ending with the step's symbol, as the stream holds them: the
// newest symbol in the top bits): the table indices of the step's two weights are its bytes 3 and 2. The one place
// that says how a window becomes table indices, for every kernel that decodes one.
template <int CODEBOOK>
__device__ __forceinline__ uint32_t wide_hash(uint32_t window)
{
    static_assert(codebook_spec<CODEBOOK>().window > 16, "a 16-bit codebook takes the IH4 hash");
    return window * codebook_spec<CODEBOOK>().mul + codebook_spec<CODEBOOK>().add;
}

// The hashes of a step pair from the 32 stream bits whose low 24 end with the first step's symbol (the second
// step's window ends 8 bits higher): R = 8, where a step is a byte. A W-bit window is the top W of 24 bits, so with
// a multiplier whose low 24 - W bits are clear, wide_hash(x's window) = (x with those low bits masked) times the
// multiplier shifted down: one AND and one IMAD a hash, as the 24-bit window takes.
template <int CODEBOOK>
__device__ __forceinline__ void wide_hash_x24(uint32_t x, uint32_t& h0, uint32_t& h1)
{
    constexpr int W = codebook_spec<CODEBOOK>().window;
    static_assert(W > 16 && W <= 24, "a wide window of at most 24 bits");
    constexpr int D = 24 - W;
    constexpr uint32_t kMul = codebook_spec<CODEBOOK>().mul, kAdd = codebook_spec<CODEBOOK>().add;
    if constexpr (D > 0 && (kMul & ((1u << D) - 1u)) == 0u) {
        h0 = (x & (((1u << W) - 1u) << D)) * (kMul >> D) + kAdd;
    } else {
        h0 = wide_hash<CODEBOOK>((x >> D) & ((1u << W) - 1u));
    }
    h1 = wide_hash<CODEBOOK>(x >> (8 + D));
}
template <int CODEBOOK>
inline constexpr bool kCbRing = codebook_spec<CODEBOOK>().ring;

// The codebook's int8 table, which kernels copy into shared memory (none for ih4).
template <int CODEBOOK>
__device__ __forceinline__ const int8_t* codebook_lut()
{
    if constexpr (codebook_spec<CODEBOOK>().table == CbTable::LLOYD_W20) return kLloydW20Lut;
    else return kGauss256Lut;
}

// Codebook 3 is built at the rates its encoder serves (_trellis_w20.W20_RATES, which a test holds equal): another
// rate is one constant here and a rebuild, where building it ahead would cost every build its compile.
constexpr int kW20RateLo = 6;
constexpr int kW20RateHi = 10;

// The codebooks a kernel is built for at a rate: every one at every rate but codebook 3.
__host__ __device__ constexpr bool codebook_built(int r_bits, int codebook)
{
    return codebook != kCbW20LloydTb || (r_bits >= kW20RateLo && r_bits <= kW20RateHi);
}

}  // namespace trellis_codebook
