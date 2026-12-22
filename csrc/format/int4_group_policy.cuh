// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// STANDALONE INT4 GROUPWISE WEIGHT-FORMAT POLICIES (`arbi::wf::WeightFormat`)
// FOR AWQ AND GPTQ (replacing Marlin with the unified decode policy).
//
// Both formats store 4-bit unsigned quantized weights `q in [0, 15]` repacked into
// K-major 16x16 `tensor_core_perm` tiles (`[K/16, N/16, 32]` uint32):
//   - Lane `t` reads one word `w[0]` (`kSpanW = 1`, `lane_start(t) = 32 * t`).
//   - Word `w[0]` holds lane `t`'s eight 4-bit codes LSB-first (position `i` at
//     nibble `i`, bits `[4*i .. 4*i + 3]`).
//   - `decode` emits exact fp16 integers (`kOperand = Operand::kFp16`) without
//     folding the group scale or zero-point into fp16; the mainloop folds each
//     group's `(scale, scale * zp)` in fp32 (`kOffset = true`).
//
// What differs between AWQ and GPTQ is the packed zero-point plane convention:
//   AwqInt4Policy<GroupSize>
//     - `qzeros`: `[K/GroupSize, N/8]` packed uint32 in AWQ reverse-order nibble
//       permutation `{0, 4, 1, 5, 2, 6, 3, 7}` (or `nullptr` for symmetric `zp = 8`).
//     - `scales`: `[K/GroupSize, N]` fp16.
//     - Dequant: `w = (q - zp) * scale = scale * q - (scale * zp)`.
//   GptqInt4Policy<GroupSize, V1Zero = true>
//     - `qzeros`: `[K/GroupSize, N/8]` packed uint32 in sequential nibble order
//       `{0, 1, 2, 3, 4, 5, 6, 7}` (or `nullptr` for symmetric `zp = 8`).
//     - When `V1Zero = true` (GPTQ v1), stored nibble is `zp - 1` so true
//       `zp = nibble + 1`; when `V1Zero = false` (GPTQ v2), `zp = nibble`.
//     - `scales`: `[K/GroupSize, N]` fp16.
//     - Optional `g_idx` pointer (for desc_act group metadata).
//
// Neither format uses Hadamard rotations (`kRotates = false`, `kHasSuh = false`,
// `kAlwaysOutHad = false`) or shared-memory tables (`kTableBytes = 0`).
//
// Torch-free and host-compilable (`__host__ __device__` throughout).

#pragma once

#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

#include "weight_format.cuh"

namespace arbi::wf {

namespace int4_detail {

//: Exact fp16 bits for an unsigned 4-bit integer `q in [0, 15]`.
__host__ __device__ __forceinline__ uint16_t u4_to_fp16_bits(uint32_t q)
{
    static constexpr uint16_t kLut[16] = {
        0x0000u, 0x3C00u, 0x4000u, 0x4200u,  // 0, 1, 2, 3
        0x4400u, 0x4500u, 0x4600u, 0x4700u,  // 4, 5, 6, 7
        0x4800u, 0x4880u, 0x4900u, 0x4980u,  // 8, 9, 10, 11
        0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u,  // 12, 13, 14, 15
    };
    return kLut[q & 0xFu];
}

//: Convert two unsigned 4-bit integers `(q0, q1)` to a packed fp16 pair (`__half2` bits).
//: On device, OR'd into fp16 1024.0 (`0x6400`) + single `__hadd2` of `-1024.0` (`0xE400`).
__host__ __device__ __forceinline__ uint32_t u4_pair_to_h2(uint32_t q0, uint32_t q1)
{
#ifdef __CUDA_ARCH__
    constexpr uint32_t kNeg1024H2 = 0xE400E400u;
    const uint32_t u = 0x64006400u | (q0 & 0xFu) | ((q1 & 0xFu) << 16);
    const __half2 h = __hadd2(
        *reinterpret_cast<const __half2*>(&u),
        *reinterpret_cast<const __half2*>(&kNeg1024H2));
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    return static_cast<uint32_t>(u4_to_fp16_bits(q0))
           | (static_cast<uint32_t>(u4_to_fp16_bits(q1)) << 16);
#endif
}

//: Decode eight LSB-first 4-bit unsigned codes in `x` into four exact fp16 pairs.
__host__ __device__ __forceinline__ void decode_u4x8_lsb(uint32_t x, uint32_t (&v)[4])
{
    v[0] = u4_pair_to_h2(x & 0xFu, (x >> 4) & 0xFu);
    v[1] = u4_pair_to_h2((x >> 8) & 0xFu, (x >> 12) & 0xFu);
    v[2] = u4_pair_to_h2((x >> 16) & 0xFu, (x >> 20) & 0xFu);
    v[3] = u4_pair_to_h2((x >> 24) & 0xFu, (x >> 28) & 0xFu);
}

//: AWQ reverse-order nibble permutation `{0, 4, 1, 5, 2, 6, 3, 7}` as a branchless bit rotate.
__host__ __device__ constexpr int awq_nibble_shift(int col8)
{
    const int c = col8 & 7;
    return 4 * (((c & 1) << 2) | (c >> 1));
}

//: Extract column `col8` (0..7) from an AWQ-packed int32 word.
__host__ __device__ __forceinline__ int awq_unpack_nibble(uint32_t word, int col8)
{
    return static_cast<int>((word >> awq_nibble_shift(col8)) & 0xFu);
}

//: Extract column `col8` (0..7) from a GPTQ sequential-packed int32 word.
__host__ __device__ __forceinline__ int gptq_unpack_nibble(uint32_t word, int col8)
{
    return static_cast<int>((word >> (4 * (col8 & 7))) & 0xFu);
}

}  // namespace int4_detail

//: Tensor planes for AWQ INT4 groupwise weights in K-major 16x16 tile layout.
struct AwqInt4Planes {
    const uint32_t* tiles;   //: [K/16, N/16, 32], K-major 16x16 tiles (LSB-first 4-bit codes)
    const __half* scales;    //: [K/GroupSize, N], per-group fp16 scales
    const uint32_t* qzeros;  //: [K/GroupSize, N/8], AWQ-order packed uint4 zeros (nullptr = sym 8)
    int stride;              //: N (output columns, multiple of 16)
};

//: Standalone `WeightFormat` policy for AWQ INT4 groupwise quantization.
template <int GroupSize>
struct AwqInt4Policy {
    static_assert(GroupSize >= 16 && (GroupSize % 16 == 0),
                  "AWQ GroupSize must be a positive multiple of 16 (e.g. 16, 32, 64, 128)");

    using Planes = AwqInt4Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 4;
    static constexpr int kTileWords = 32;  // 256 * 4 / 32
    static constexpr int kSpanW = 1;
    static constexpr int kGroupK = GroupSize;
    static constexpr bool kOffset = true;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ static constexpr int lane_start(int lane) { return 32 * lane; }

    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        const int n_tiles = p.stride >> 4;
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + nt) * kTileWords;
    }

    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int, const void*,
                                                           uint32_t (&v)[4])
    {
        int4_detail::decode_u4x8_lsb(w[0], v);
    }

    //: Zero-point for output column `n`, scale group `g` (8 when symmetric / `qzeros == nullptr`).
    __host__ __device__ __forceinline__ static int zero_point(const Planes& p, int n, int g)
    {
        if (p.qzeros == nullptr) return 8;
        const size_t packed_stride = static_cast<size_t>(p.stride >> 3);
        const uint32_t word = p.qzeros[static_cast<size_t>(g) * packed_stride + (n >> 3)];
        return int4_detail::awq_unpack_nibble(word, n & 7);
    }

    //: Group scale for output column `n`, scale group `g` (fp32).
    __host__ __device__ __forceinline__ static float group_scale(const Planes& p, int n, int g)
    {
        return __half2float(p.scales[static_cast<size_t>(g) * p.stride + n]);
    }

    //: Group affine `(scale, scale * zp)` for output column `n`, scale group `g`.
    //: Dequantized weight is `scale * q - (scale * zp) = (q - zp) * scale`.
    __host__ __device__ __forceinline__ static float2 group_affine(const Planes& p, int n, int g)
    {
        const float s = group_scale(p, n, g);
        const int zp = zero_point(p, n, g);
        return make_float2(s, s * static_cast<float>(zp));
    }

    __host__ __device__ __forceinline__ static float fold_into(float acc, float2 so, float gacc,
                                                               float asum)
    {
        return acc + so.x * gacc - so.y * asum;
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

//: Tensor planes for GPTQ INT4 groupwise weights in K-major 16x16 tile layout.
struct GptqInt4Planes {
    const uint32_t* tiles;   //: [K/16, N/16, 32], K-major 16x16 tiles (LSB-first 4-bit codes)
    const __half* scales;    //: [K/GroupSize, N], per-group fp16 scales
    const uint32_t* qzeros;  //: [K/GroupSize, N/8], sequential packed uint4 zeros (nullptr = sym 8)
    const int32_t* g_idx;    //: optional [K] desc_act group indices (nullptr when contiguous)
    int stride;              //: N (output columns, multiple of 16)
};

//: Standalone `WeightFormat` policy for GPTQ INT4 groupwise quantization.
//: `V1Zero = true` (default) adds +1 to stored `qzeros` nibbles (GPTQ v1 format).
template <int GroupSize, bool V1Zero = true>
struct GptqInt4Policy {
    static_assert(GroupSize >= 16 && (GroupSize % 16 == 0),
                  "GPTQ GroupSize must be a positive multiple of 16 (e.g. 16, 32, 64, 128)");

    using Planes = GptqInt4Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 4;
    static constexpr int kTileWords = 32;  // 256 * 4 / 32
    static constexpr int kSpanW = 1;
    static constexpr int kGroupK = GroupSize;
    static constexpr bool kV1Zero = V1Zero;
    static constexpr bool kOffset = true;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ static constexpr int lane_start(int lane) { return 32 * lane; }

    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        const int n_tiles = p.stride >> 4;
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + nt) * kTileWords;
    }

    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int, const void*,
                                                           uint32_t (&v)[4])
    {
        int4_detail::decode_u4x8_lsb(w[0], v);
    }

    //: Zero-point for output column `n`, scale group `g` (8 when symmetric / `qzeros == nullptr`).
    __host__ __device__ __forceinline__ static int zero_point(const Planes& p, int n, int g)
    {
        if (p.qzeros == nullptr) return 8;
        const size_t packed_stride = static_cast<size_t>(p.stride >> 3);
        const uint32_t word = p.qzeros[static_cast<size_t>(g) * packed_stride + (n >> 3)];
        const int raw = int4_detail::gptq_unpack_nibble(word, n & 7);
        return V1Zero ? (raw + 1) : raw;
    }

    //: Group scale for output column `n`, scale group `g` (fp32).
    __host__ __device__ __forceinline__ static float group_scale(const Planes& p, int n, int g)
    {
        return __half2float(p.scales[static_cast<size_t>(g) * p.stride + n]);
    }

    //: Group affine `(scale, scale * zp)` for output column `n`, scale group `g`.
    __host__ __device__ __forceinline__ static float2 group_affine(const Planes& p, int n, int g)
    {
        const float s = group_scale(p, n, g);
        const int zp = zero_point(p, n, g);
        return make_float2(s, s * static_cast<float>(zp));
    }

    __host__ __device__ __forceinline__ static float fold_into(float acc, float2 so, float gacc,
                                                               float asum)
    {
        return acc + so.x * gacc - so.y * asum;
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

// ── C++20 WeightFormat concept checks ──────────────────────────────────────

static_assert(WeightFormat<AwqInt4Policy<16>> && WeightFormat<AwqInt4Policy<32>>
                  && WeightFormat<AwqInt4Policy<64>> && WeightFormat<AwqInt4Policy<128>>,
              "AwqInt4Policy must satisfy WeightFormat for standard group sizes");
static_assert(WeightFormat<GptqInt4Policy<32>> && WeightFormat<GptqInt4Policy<64>>
                  && WeightFormat<GptqInt4Policy<128>> && WeightFormat<GptqInt4Policy<128, false>>,
              "GptqInt4Policy must satisfy WeightFormat for standard group sizes (v1 and v2)");

static_assert(SpanFormat<AwqInt4Policy<128>> && AddressedFormat<AwqInt4Policy<128>>
                  && SpanFormat<GptqInt4Policy<128>> && AddressedFormat<GptqInt4Policy<128>>,
              "AWQ and GPTQ INT4 policies are SpanFormat and AddressedFormat");

static_assert(!AwqInt4Policy<128>::kHasSuh && !AwqInt4Policy<128>::kAlwaysOutHad
                  && !GptqInt4Policy<128>::kHasSuh && !GptqInt4Policy<128>::kAlwaysOutHad,
              "AWQ and GPTQ INT4 policies have no Hadamard rotations");

}  // namespace arbi::wf
