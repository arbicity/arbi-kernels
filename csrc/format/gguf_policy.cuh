// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// STANDALONE GGUF WEIGHT-FORMAT POLICIES (`arbi::wf::WeightFormat`).
//
// Provides C++20 `WeightFormat` policies for the core GGUF quantization formats
// in the K-major 16x16 `tensor_core_perm` bitstream tiling:
//
//   GgufPolicy<Q8_0>   GGML type 8:  8-bit int8 (bias 128), kOperand = kInt8,
//                      group=32, block=32, fp16 d. Stays integer (s8 x s8 -> s32).
//   GgufPolicy<Q4_K>   GGML type 12: 4-bit unsigned [0..15], kOperand = kFp16,
//                      group=32, block=256, uint8 sub_scale, 6-bit split-packed
//                      sub_min, fp16 d and dmin (affine offset fold).
//   GgufPolicy<Q6_K>   GGML type 14: 6-bit signed (bias 32 -> [-32..31]), kOperand = kFp16,
//                      group=16, block=256, int8 sub_scale, fp16 d.
//
// None of these formats use Hadamard rotations (`kRotates = false`, `kHasSuh = false`,
// `kAlwaysOutHad = false`) or shared-memory lookup tables (`kTableBytes = 0`).
//
// Torch-free and host-compilable (`__host__ __device__` throughout), so both
// `nvcc` and host `g++ -std=c++20` can concept-check and execute every decode.

#pragma once

#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

#include "weight_format.cuh"

namespace arbi::wf {

//: GGML quantization type tags supported by `GgufPolicy`.
enum GgufQuantType : int {
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
};

namespace gguf_detail {

//: Byte-reverse a 32-bit word (MSB-first bitstream bytes -> little-endian lane order).
__host__ __device__ __forceinline__ uint32_t bswap32(uint32_t x)
{
#ifdef __CUDA_ARCH__
    return __byte_perm(x, 0u, 0x0123u);
#else
    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8)
           | ((x & 0x00FF0000u) >> 8) | ((x & 0xFF000000u) >> 24);
#endif
}

//: Convert a small signed integer `v` in [-1024, 1023] to exact IEEE-754 fp16 bits.
__host__ __device__ __forceinline__ uint16_t small_int_to_fp16_bits(int v)
{
    if (v == 0) return 0u;
    const uint16_t sign = (v < 0) ? 0x8000u : 0u;
    uint32_t mag = static_cast<uint32_t>(v < 0 ? -v : v);
    int exp = 15 + 10;
    while ((mag & 0x400u) == 0u) {
        mag <<= 1;
        --exp;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mag & 0x3FFu));
}

//: Pack two unsigned integer fields `(fa, fb)` in [0..255] minus `BIAS` as exact fp16 pair.
//: On device, OR'd into fp16 1024.0 (`0x6400`) + single `__hadd2` of `-(1024 + BIAS)`.
template <int BIAS>
__host__ __device__ __forceinline__ uint32_t fields_to_h2(uint32_t fa, uint32_t fb)
{
    static_assert(BIAS >= 0 && BIAS < 1024, "FP16 1024.0 + field is exact only below 2048");
#ifdef __CUDA_ARCH__
    constexpr uint32_t kNegBiasH2 = (0xE400u + static_cast<uint32_t>(BIAS)) * 0x10001u;
    const uint32_t u = 0x64006400u | fa | (fb << 16);
    const __half2 h = __hadd2(
        *reinterpret_cast<const __half2*>(&u),
        *reinterpret_cast<const __half2*>(&kNegBiasH2));
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    const uint16_t lo = small_int_to_fp16_bits(static_cast<int>(fa) - BIAS);
    const uint16_t hi = small_int_to_fp16_bits(static_cast<int>(fb) - BIAS);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

//: Read one 6-bit split-packed sub-min value for (group `g`, output column `n`).
//: Row `g` has `stride * 6 / 8` bytes: `stride / 2` low-nibble bytes followed by
//: `stride / 4` high-2-bit bytes.
__host__ __device__ __forceinline__ int load_sub_min_6b(const uint8_t* __restrict__ sub_min,
                                                        int stride, int g, int n)
{
    const size_t row = static_cast<size_t>(g) * (static_cast<size_t>(stride) * 6u / 8u);
    const unsigned lo_byte = sub_min[row + static_cast<size_t>(n >> 1)];
    const unsigned hi_byte = sub_min[row + static_cast<size_t>(stride >> 1) + static_cast<size_t>(n >> 2)];
    const unsigned lo4 = (lo_byte >> (4 * (n & 1))) & 0xFu;
    const unsigned hi2 = (hi_byte >> (2 * (n & 3))) & 0x3u;
    return static_cast<int>(lo4 | (hi2 << 4));
}

template <int TYPE>
struct GgufTraits;

template <>
struct GgufTraits<Q8_0> {
    static constexpr Operand kOperand = Operand::kInt8;
    static constexpr int kBits = 8;
    static constexpr int kBias = 128;
    static constexpr int kGroupK = 32;
    static constexpr int kBlockK = 32;
    static constexpr int kTileWords = 64;  // 256 * 8 / 32
    static constexpr int kSpanW = 2;
    static constexpr bool kHasSubScale = false;
    static constexpr bool kSubSigned = false;
    static constexpr bool kOffset = false;
};

template <>
struct GgufTraits<Q4_K> {
    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 4;
    static constexpr int kBias = 0;
    static constexpr int kGroupK = 32;
    static constexpr int kBlockK = 256;
    static constexpr int kTileWords = 32;  // 256 * 4 / 32
    static constexpr int kSpanW = 1;
    static constexpr bool kHasSubScale = true;
    static constexpr bool kSubSigned = false;
    static constexpr bool kOffset = true;
};

template <>
struct GgufTraits<Q6_K> {
    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 6;
    static constexpr int kBias = 32;
    static constexpr int kGroupK = 16;
    static constexpr int kBlockK = 256;
    static constexpr int kTileWords = 48;  // 256 * 6 / 32
    static constexpr int kSpanW = 2;
    static constexpr bool kHasSubScale = true;
    static constexpr bool kSubSigned = true;
    static constexpr bool kOffset = false;
};

}  // namespace gguf_detail

//: Tensor planes for a repacked K-major 16x16 GGUF weight matrix (`[K/16, N/16, kTileWords]`).
struct GgufPlanes {
    const uint32_t* tiles;      //: [K/16, N/16, kTileWords], K-major 16x16 bitstream tiles
    const __half* d;            //: [K/kBlockK, N], super-block / block fp16 scale
    const uint8_t* sub_scale;   //: [K/kGroupK, N], uint8 (Q4_K) or int8 (Q6_K); nullptr for Q8_0
    const __half* dmin;         //: [K/kBlockK, N], Q4_K min scale; nullptr otherwise
    const uint8_t* sub_min;     //: [K/kGroupK, N*6/8], 6-bit split-packed; nullptr otherwise
    int stride;                 //: N (output columns; n_tiles = stride / 16)
};

//: Standalone `WeightFormat` policy for GGUF (`Q8_0`, `Q4_K`, `Q6_K`).
template <int GGUF_TYPE>
struct GgufPolicy {
    static_assert(GGUF_TYPE == Q8_0 || GGUF_TYPE == Q4_K || GGUF_TYPE == Q6_K,
                  "GgufPolicy supports Q8_0 (8), Q4_K (12), and Q6_K (14)");

    using Traits = gguf_detail::GgufTraits<GGUF_TYPE>;
    using Planes = GgufPlanes;
    using LT = Planes;

    static constexpr int kGgufType = GGUF_TYPE;
    static constexpr Operand kOperand = Traits::kOperand;
    static constexpr int kBits = Traits::kBits;
    static constexpr int kBias = Traits::kBias;
    static constexpr int kTileWords = Traits::kTileWords;
    static constexpr int kSpanW = Traits::kSpanW;
    static constexpr int kGroupK = Traits::kGroupK;
    static constexpr int kBlockK = Traits::kBlockK;
    static constexpr int kGroupsPerBlock = kBlockK / kGroupK;
    static constexpr bool kHasSubScale = Traits::kHasSubScale;
    static constexpr bool kSubSigned = Traits::kSubSigned;
    static constexpr bool kOffset = Traits::kOffset;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    //: Bit position of lane `lane`'s first field inside the 16x16 bitstream tile.
    __host__ __device__ static constexpr int lane_start(int lane)
    {
        return 8 * kBits * lane;
    }

    //: K-major tile pointer for output tile `nt` and K tile `kt`.
    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        const int n_tiles = p.stride >> 4;
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + nt) * kTileWords;
    }

    //: Decode a lane's eight values in position order.
    //:   Q8_0: two uint32 registers of four int8 values (low byte first).
    //:   Q4_K / Q6_K: four uint32 registers of two fp16 values (exact small integers).
    __host__ __device__ __forceinline__ static void decode(
        const uint32_t (&w)[3], int off0, const void*, uint32_t (&v)[lane_regs(kOperand)])
    {
        if constexpr (GGUF_TYPE == Q8_0) {
            (void)off0;
            v[0] = gguf_detail::bswap32(w[0]) ^ 0x80808080u;
            v[1] = gguf_detail::bswap32(w[1]) ^ 0x80808080u;
        } else if constexpr (GGUF_TYPE == Q4_K) {
            (void)off0;
            const uint32_t x = w[0];
            v[0] = gguf_detail::fields_to_h2<kBias>((x >> 28) & 0xFu, (x >> 24) & 0xFu);
            v[1] = gguf_detail::fields_to_h2<kBias>((x >> 20) & 0xFu, (x >> 16) & 0xFu);
            v[2] = gguf_detail::fields_to_h2<kBias>((x >> 12) & 0xFu, (x >> 8) & 0xFu);
            v[3] = gguf_detail::fields_to_h2<kBias>((x >> 4) & 0xFu, x & 0xFu);
        } else {
            static_assert(GGUF_TYPE == Q6_K);
            // Q6_K: 48 bits per lane, MSB-first starting at off0 (0 for even lanes, 16 for odd).
            const uint64_t f = ((static_cast<uint64_t>(w[0]) << 32) | static_cast<uint64_t>(w[1]))
                               << off0;
            v[0] = gguf_detail::fields_to_h2<kBias>(
                static_cast<uint32_t>((f >> 58) & 0x3Fu), static_cast<uint32_t>((f >> 52) & 0x3Fu));
            v[1] = gguf_detail::fields_to_h2<kBias>(
                static_cast<uint32_t>((f >> 46) & 0x3Fu), static_cast<uint32_t>((f >> 40) & 0x3Fu));
            v[2] = gguf_detail::fields_to_h2<kBias>(
                static_cast<uint32_t>((f >> 34) & 0x3Fu), static_cast<uint32_t>((f >> 28) & 0x3Fu));
            v[3] = gguf_detail::fields_to_h2<kBias>(
                static_cast<uint32_t>((f >> 22) & 0x3Fu), static_cast<uint32_t>((f >> 16) & 0x3Fu));
        }
    }

    //: Multiplicative scale for output column `n`, scale group `g` (fp32).
    __host__ __device__ __forceinline__ static float group_scale(const Planes& p, int n, int g)
    {
        const int kb = g / kGroupsPerBlock;
        const float d_val = __half2float(p.d[static_cast<size_t>(kb) * p.stride + n]);
        if constexpr (!kHasSubScale) {
            return d_val;
        } else if constexpr (kSubSigned) {
            const int sc = static_cast<int>(
                static_cast<int8_t>(p.sub_scale[static_cast<size_t>(g) * p.stride + n]));
            return d_val * static_cast<float>(sc);
        } else {
            const int sc = static_cast<int>(p.sub_scale[static_cast<size_t>(g) * p.stride + n]);
            return d_val * static_cast<float>(sc);
        }
    }

    //: Group affine `(scale, offset)` for output column `n`, scale group `g` (fp32).
    //: Dequantized weight is `scale * q - offset`.
    __host__ __device__ __forceinline__ static float2 group_affine(const Planes& p, int n, int g)
    {
        const float scale = group_scale(p, n, g);
        if constexpr (kOffset) {
            const int kb = g / kGroupsPerBlock;
            const float dmin_val = __half2float(p.dmin[static_cast<size_t>(kb) * p.stride + n]);
            const int m = gguf_detail::load_sub_min_6b(p.sub_min, p.stride, g, n);
            return make_float2(scale, dmin_val * static_cast<float>(m));
        } else {
            return make_float2(scale, 0.0f);
        }
    }

    //: Fold one scale group's MMA partial `gacc` (and activation sum `asum`) into `acc`.
    __host__ __device__ __forceinline__ static float fold_into(float acc, float2 so, float gacc,
                                                               float asum)
    {
        if constexpr (kOffset)
            return acc + so.x * gacc - so.y * asum;
        else
            return acc + so.x * gacc;
    }

    //: No rotations and no per-channel input/output scale vectors.
    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

// ── C++20 WeightFormat concept checks ──────────────────────────────────────

static_assert(WeightFormat<GgufPolicy<Q8_0>>, "GgufPolicy<Q8_0> must satisfy WeightFormat");
static_assert(WeightFormat<GgufPolicy<Q4_K>>, "GgufPolicy<Q4_K> must satisfy WeightFormat");
static_assert(WeightFormat<GgufPolicy<Q6_K>>, "GgufPolicy<Q6_K> must satisfy WeightFormat");

static_assert(SpanFormat<GgufPolicy<Q8_0>> && SpanFormat<GgufPolicy<Q4_K>>
                  && SpanFormat<GgufPolicy<Q6_K>>,
              "All GGUF bitstream policies are SpanFormat");
static_assert(AddressedFormat<GgufPolicy<Q8_0>> && AddressedFormat<GgufPolicy<Q4_K>>
                  && AddressedFormat<GgufPolicy<Q6_K>>,
              "All GGUF policies are AddressedFormat");

static_assert(GgufPolicy<Q8_0>::kOperand == Operand::kInt8
                  && GgufPolicy<Q4_K>::kOperand == Operand::kFp16
                  && GgufPolicy<Q6_K>::kOperand == Operand::kFp16,
              "Q8_0 stays integer (kInt8); Q4_K and Q6_K emit exact fp16 integers");
static_assert(!GgufPolicy<Q8_0>::kHasSuh && !GgufPolicy<Q8_0>::kAlwaysOutHad
                  && !GgufPolicy<Q4_K>::kHasSuh && !GgufPolicy<Q4_K>::kAlwaysOutHad
                  && !GgufPolicy<Q6_K>::kHasSuh && !GgufPolicy<Q6_K>::kAlwaysOutHad,
              "GGUF policies have no Hadamard rotations");

}  // namespace arbi::wf
