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
    const uint32_t b0 = (uint32_t)(uint8_t)lut[h0 >> 24];
    const uint32_t b1 = (uint32_t)(uint8_t)lut[(h0 >> 16) & 0xFFu];
    const uint32_t b2 = (uint32_t)(uint8_t)lut[h1 >> 24];
    const uint32_t b3 = (uint32_t)(uint8_t)lut[(h1 >> 16) & 0xFFu];
#if defined(__CUDA_ARCH__)
    const uint32_t lo = __byte_perm(b0, b1, 0x0040u);
    const uint32_t hi = __byte_perm(b2, b3, 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
#else
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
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

//: Extract a 20-bit window at bit offset `sh` (0..31) across `(lo, hi)`.
__host__ __device__ __forceinline__ uint32_t arbi_w20_extract(uint32_t lo, uint32_t hi, int sh)
{
    constexpr uint32_t kMask = (1u << 20) - 1u;
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh) & kMask;
#else
    const uint64_t x = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)(x >> sh) & kMask;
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
    const int8_t* lut = static_cast<const int8_t*>(table);
    // Half 0 (steps 0..63) can only wrap below 0; half 1 (steps 64..127) can only wrap at/above kTileWords.
    auto wrap_lo = [&](int j) -> uint32_t { return word(j < 0 ? j + kTileWords : j); };
    auto wrap_hi = [&](int j) -> uint32_t { return word(j >= kTileWords ? j - kTileWords : j); };
    const int base_step = 8 * (lane >> 2) + (lane & 3);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int step0 = base_step + 64 * h;
        const int bit0 = (step0 + 1) * R_ - kWindow;
        const int j0 = bit0 >> 5;
        const int sh0 = bit0 & 31;
        uint32_t s0, s1;
        if constexpr (R_ == 8) {
            // 4 * R_ == 32 bits: step0+4 sits at (j0+1, j0+2) with the exact same bit shift sh0.
            const uint32_t w0 = (h == 0) ? wrap_lo(j0) : wrap_hi(j0);
            const uint32_t w1 = (h == 0) ? wrap_lo(j0 + 1) : wrap_hi(j0 + 1);
            const uint32_t w2 = (h == 0) ? wrap_lo(j0 + 2) : wrap_hi(j0 + 2);
            s0 = arbi_w20_extract(w0, w1, sh0);
            s1 = arbi_w20_extract(w1, w2, sh0);
        } else if constexpr (R_ < 8) {
            // 4 * R_ < 32 bits: step0+4 starts in word j0 or j0+1, sharing w1 (at most 3 loads).
            const int bit1 = bit0 + 4 * R_;
            const int j1 = bit1 >> 5;
            const uint32_t w0 = (h == 0) ? wrap_lo(j0) : wrap_hi(j0);
            const uint32_t w1 = (h == 0) ? wrap_lo(j0 + 1) : wrap_hi(j0 + 1);
            s0 = arbi_w20_extract(w0, w1, sh0);
            if (j1 == j0) {
                s1 = arbi_w20_extract(w0, w1, bit1 & 31);
            } else {
                const uint32_t w2 = (h == 0) ? wrap_lo(j0 + 2) : wrap_hi(j0 + 2);
                s1 = arbi_w20_extract(w1, w2, bit1 & 31);
            }
        } else {
            const int bit1 = bit0 + 4 * R_;
            const int j1 = bit1 >> 5;
            const uint32_t w0 = (h == 0) ? wrap_lo(j0) : wrap_hi(j0);
            const uint32_t w1 = (h == 0) ? wrap_lo(j0 + 1) : wrap_hi(j0 + 1);
            s0 = arbi_w20_extract(w0, w1, sh0);
            const uint32_t u0 = (j1 == j0 + 1) ? w1 : ((h == 0) ? wrap_lo(j1) : wrap_hi(j1));
            const uint32_t u1 = (h == 0) ? wrap_lo(j1 + 1) : wrap_hi(j1 + 1);
            s1 = arbi_w20_extract(u0, u1, bit1 & 31);
        }
        v[h] = arbi_w20_pairs(s0, s1, lut);
    }
}

}  // namespace arbi::wf
