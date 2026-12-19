// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// C++17-compatible single source of truth for ARBI 2D L=16 `w20lloyd-tb` (codebook 3) trellis
// decoding: shared by both C++20 `arbi::wf::ArbiTrellisPolicy<R, 3>` (`arbi_weight_format.cuh`,
// `exl3_moe_coop2`) and C++17 `arbi_i8_gemm` (`arbi_i8_decode.cuh` / `arbi_i8_unpack.cuh`).
#pragma once

#include <stdint.h>

namespace arbi::wf {

//: Exact 256-entry Lloyd-updated Gaussian table for codebook 3 (`_trellis_w20.W20_TABLE`,
//: bit-exact with `trellis_codebook::kLloydW20Lut`). Host and device readable.
inline constexpr int8_t kArbiLloydW20Lut[256] = {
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

#if defined(__CUDACC__)
static __device__ __constant__ int8_t kArbiLloydW20LutDev[256] = {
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
#endif

//: w20lloyd-tb: a 20-bit tail-biting state, one multiply-add (`_trellis_w20.W20_MUL = 0x3C51F050u`,
//: `WIDE_ADD = 0x85EBCA77u`), and the product's bytes 3 and 2 index `kArbiLloydW20Lut`.
__host__ __device__ __forceinline__ uint32_t arbi_w20_hash(uint32_t s)
{
    return s * 0x3C51F050u + 0x85EBCA77u;
}

__host__ __device__ __forceinline__ uint32_t arbi_w20_pairs(uint32_t s0, uint32_t s1,
                                                            const int8_t* __restrict__ lut)
{
    const uint32_t h0 = arbi_w20_hash(s0);
    const uint32_t h1 = arbi_w20_hash(s1);
    return (uint32_t)(uint8_t)lut[h0 >> 24] | ((uint32_t)(uint8_t)lut[(h0 >> 16) & 0xFFu] << 8)
           | ((uint32_t)(uint8_t)lut[h1 >> 24] << 16)
           | ((uint32_t)(uint8_t)lut[(h1 >> 16) & 0xFFu] << 24);
}

//: Direct fp16 pair lookup from a pre-converted 256-entry uint16 (__half) LUT (512B SMEM).
__host__ __device__ __forceinline__ uint32_t arbi_w20_pair_f16(uint32_t s,
                                                               const uint16_t* __restrict__ lut_f16)
{
    const uint32_t h = arbi_w20_hash(s);
    const uint32_t a = lut_f16[h >> 24];
    const uint32_t b = lut_f16[(h >> 16) & 0xFFu];
#if defined(__CUDA_ARCH__)
    return __byte_perm(a, b, 0x5410u);
#else
    return a | (b << 16);
#endif
}

//: Decode lane `lane`'s 8 int8 values (two uint32 words in `tensor_core_perm` order) from an
//: ARBI 2D L=16 `w20lloyd-tb` 16x16 tile of `4 * R_` uint32 words (20-bit tail-biting window).
template <int R_, class WordAt>
__host__ __device__ __forceinline__ void arbi_trellis_w20_decode_gather(
    int lane, WordAt&& word, const void* table, uint32_t (&v)[2])
{
    constexpr int kTileWords = 4 * R_;
    constexpr int kWindow = 20;
    constexpr uint32_t kMask = (1u << kWindow) - 1u;
    const int8_t* lut = static_cast<const int8_t*>(table);
    auto wrap_word = [&](int j) -> uint32_t {
        return word(j < 0 ? j + kTileWords : (j >= kTileWords ? j - kTileWords : j));
    };
    auto win = [&](int step) -> uint32_t {
        const int bit = (step + 1) * R_ - kWindow;
        const int j = bit >> 5;
        const uint64_t x = ((uint64_t)wrap_word(j + 1) << 32) | (uint64_t)wrap_word(j);
        return (uint32_t)(x >> (bit & 31)) & kMask;
    };
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int step0 = 8 * (lane >> 2) + (lane & 3) + 64 * h;
        v[h] = arbi_w20_pairs(win(step0), win(step0 + 4), lut);
    }
}

}  // namespace arbi::wf
