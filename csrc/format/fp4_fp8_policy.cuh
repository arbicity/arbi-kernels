// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// STANDALONE FP4 / FP8 BLOCK-SCALED WEIGHT-FORMAT POLICIES (`arbi::wf::WeightFormat`).
//
//   NvFp4Policy   NVIDIA FP4 (E2M1 nibbles + UE4M3 block-16 scales + fp32 global scale).
//                 e2m1 x ue4m3 is exact in fp16, so the block-16 scale is applied inside
//                 `decode` (`kScaleInOperand = true`, no fp32 group temporary); the fp32
//                 global scale is a per-tensor epilogue scalar (`kExpertScalar = true`).
//                 Uses PRMT table lookup on GPU (runs on sm_80 .. sm_120 with no FP4 hw).
//
//   MxFp8Policy   OCP Microscaling FP8 (E4M3FN bytes + E8M0 shared-exponent block-32 scale).
//                 Every finite E4M3FN value is exact in fp16 (`kOperand = Operand::kFp16`).
//                 Because E8M0 spans 2^-127 .. 2^127 (exceeding fp16's exponent range),
//                 the block-32 scale is folded in fp32 (`kScaleInOperand = false`,
//                 `kGroupK = 32`, `group_scale`).
//
// Neither format uses Hadamard rotations (`kRotates = false`, `kHasSuh = false`,
// `kAlwaysOutHad = false`) or shared-memory lookup tables (`kTableBytes = 0`).
//
// Torch-free and host-compilable (`__host__ __device__` throughout).

#pragma once

#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "weight_format.cuh"

namespace arbi::wf {

namespace fp4_fp8_detail {

//: PRMT (`__byte_perm`) in default mode, with a portable host implementation.
__host__ __device__ __forceinline__ uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s)
{
#ifdef __CUDA_ARCH__
    return __byte_perm(a, b, s);
#else
    const uint64_t x = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t r = 0u;
    for (int i = 0; i < 4; ++i)
        r |= static_cast<uint32_t>((x >> (8 * ((s >> (4 * i)) & 7u))) & 0xFFu) << (8 * i);
    return r;
#endif
}

//: Convert uint16 raw bits to `__half` without strict-aliasing UB or class-memaccess warnings.
__host__ __device__ __forceinline__ __half u16_to_half(uint16_t u)
{
#ifdef __CUDA_ARCH__
    return __ushort_as_half(u);
#else
    __half_raw r;
    r.x = u;
    return __half(r);
#endif
}

//: Convert `__half` to uint16 raw bits without strict-aliasing UB or class-memaccess warnings.
__host__ __device__ __forceinline__ uint16_t half_to_u16(__half h)
{
#ifdef __CUDA_ARCH__
    return __half_as_ushort(h);
#else
    __half_raw r(h);
    return r.x;
#endif
}

//: Packed fp16x2 multiply on raw uint32 bit patterns (device `__hmul2`, host exact fp16).
__host__ __device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b)
{
#ifdef __CUDA_ARCH__
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hr = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hr);
#else
    const float a0 = __half2float(u16_to_half(static_cast<uint16_t>(a & 0xFFFFu)));
    const float a1 = __half2float(u16_to_half(static_cast<uint16_t>(a >> 16)));
    const float b0 = __half2float(u16_to_half(static_cast<uint16_t>(b & 0xFFFFu)));
    const float b1 = __half2float(u16_to_half(static_cast<uint16_t>(b >> 16)));
    const uint16_t r0 = half_to_u16(__float2half(a0 * b0));
    const uint16_t r1 = half_to_u16(__float2half(a1 * b1));
    return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
#endif
}

//: Exact bit-level conversion from IEEE/OCP `float8_e4m3fn` byte to IEEE-754 fp16 bits.
//: E4M3FN has 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no Inf, and
//: `0x7F` / `0xFF` as NaN. Every finite E4M3FN value is exact in fp16.
__host__ __device__ __forceinline__ uint16_t e4m3fn_to_fp16_bits(uint8_t b)
{
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return static_cast<uint16_t>(sign | 0x7E00u);  // canonical fp16 qNaN
    }
    if (exp == 0u) {
        if (man == 0u) return sign;  // +/- 0.0
        // E4M3FN subnormal: man * 2^-9, which is a normal number in fp16.
        // Lookup for man = 1..7 -> (fp16_exp << 10) | fp16_man.
        static constexpr uint16_t kSubLut[8] = {
            0x0000u,  // 0 (unused)
            0x1800u,  // 1 * 2^-9  (exp=6, man=0)
            0x1C00u,  // 2 * 2^-9  (exp=7, man=0)
            0x1E00u,  // 3 * 2^-9  (exp=7, man=0x200)
            0x2000u,  // 4 * 2^-9  (exp=8, man=0)
            0x2100u,  // 5 * 2^-9  (exp=8, man=0x100)
            0x2200u,  // 6 * 2^-9  (exp=8, man=0x200)
            0x2300u,  // 7 * 2^-9  (exp=8, man=0x300)
        };
        return static_cast<uint16_t>(sign | kSubLut[man]);
    }
    // E4M3FN normal: (1 + man/8) * 2^(exp - 7) -> fp16 exp = exp + 8, man = man << 7.
    return static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (man << 7));
}

//: Convert an OCP E8M0 biased exponent byte to exact fp32 (`2^(e - 127)`, `255 -> NaN`).
__host__ __device__ __forceinline__ float e8m0_to_float(uint8_t e)
{
    uint32_t bits;
    if (e == 255u) {
        bits = 0x7FC00000u;  // qNaN
    } else if (e == 0u) {
        bits = 0x00400000u;  // 2^-127 (fp32 subnormal)
    } else {
        bits = static_cast<uint32_t>(e) << 23;  // 2^(e - 127)
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace fp4_fp8_detail

// ── NVFP4 (E2M1 + UE4M3 block-16 scale + fp32 global scale) ────────────────

//: One NVFP4 tensor in the policy's K-major 16x16 tile layout.
struct NvFp4Planes {
    const uint32_t* tiles;      //: [K/16][N/16][32], e2m1 codes in `kPositionNibble` order
    const uint16_t* scales;     //: [K/16][N/16][8], (ue4m3 col g) | (ue4m3 col g+8) << 8
    const float* global_scale;  //: one fp32 global scale (modelopt weight_scale_2)
    int n_tiles;                //: N / 16
};

struct NvFp4Policy {
    using Planes = NvFp4Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kTileWords = 32;
    static constexpr int kSpanW = 1;
    static constexpr int kGroupK = 16;
    static constexpr bool kScaleInOperand = true;
    static constexpr bool kOffset = false;
    static constexpr bool kColScale = false;
    static constexpr bool kExpertScalar = true;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    //: Bytes of one tile's metadata (16 ue4m3 scale bytes) staged beside the tile.
    static constexpr int kMetaTileBytes = 16;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    //: High bytes of fp16(e2m1 magnitude m), m = 0..7: 0, 0.5, 1, 1.5 | 2, 3, 4, 6.
    static constexpr uint32_t kLutLo = 0x3E3C3800u;
    static constexpr uint32_t kLutHi = 0x46444240u;
    static constexpr uint32_t kMagSel = 0x7070u;
    static constexpr uint32_t kSignBits = 0x80008000u;
    //: fp16 2^8 x 2: absorbs ue4m3 (bias 7) -> fp16 (bias 15) exponent shift.
    static constexpr uint32_t kScaleBias = 0x5C005C00u;

    //: Word nibble of each lane position 0..7 so pair i's nibbles sit at nibbles 1 and 3
    //: after constant shifts (0, << 4, >> 16, >> 12).
    static constexpr int kPositionNibble[8] = {1, 3, 0, 2, 5, 7, 4, 6};

    __host__ __device__ static constexpr int lane_start(int lane) { return 32 * lane; }

    //: K-major tile pointer for output tile `nt` and K tile `kt`.
    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + (static_cast<size_t>(kt) * p.n_tiles + nt) * kTileWords;
    }

    //: K-major metadata tile pointer (16 ue4m3 bytes as 8 uint16 pairs).
    __host__ __device__ __forceinline__ static const uint16_t* meta_tile(const Planes& p, int nt,
                                                                         int kt)
    {
        return p.scales + (static_cast<size_t>(kt) * p.n_tiles + nt) * (kMetaTileBytes / 2);
    }

    //: Lane's scale pair from a staged copy of `meta_tile`, passed to `decode` in `w[kSpanW]`.
    __host__ __device__ __forceinline__ static uint32_t lane_meta(const uint16_t* meta, int lane)
    {
        return meta[lane >> 2];
    }

    //: Integer decode stage: `m[0..3]` unscaled fp16 e2m1 pairs; `sb` ue4m3 scale pair * 2^-8.
    __host__ __device__ __forceinline__ static void lane_bits(uint32_t w, uint32_t meta,
                                                              uint32_t (&m)[4], uint32_t& sb)
    {
        using fp4_fp8_detail::byte_perm;
        const uint32_t t1 = w << 4;
        const uint32_t t2 = w >> 16;
        const uint32_t t3 = w >> 12;
        m[0] = byte_perm(kLutLo, kLutHi, w & kMagSel) | (byte_perm(w, 0u, 0x1404u) & kSignBits);
        m[1] = byte_perm(kLutLo, kLutHi, t1 & kMagSel) | (byte_perm(t1, 0u, 0x1404u) & kSignBits);
        m[2] = byte_perm(kLutLo, kLutHi, t2 & kMagSel) | (byte_perm(w, 0u, 0x3424u) & kSignBits);
        m[3] = byte_perm(kLutLo, kLutHi, t3 & kMagSel) | (byte_perm(t1, 0u, 0x3424u) & kSignBits);
        sb = byte_perm(meta, 0u, 0x4140u) << 7;
    }

    //: Decode a lane's eight values in position order, scaled by their column's ue4m3 (exact),
    //: as fp16 pairs. `w[0]` is the lane's code word; `w[kSpanW]` is `lane_meta`.
    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int, const void*,
                                                           uint32_t (&v)[4])
    {
        using fp4_fp8_detail::byte_perm;
        using fp4_fp8_detail::hmul2_u32;
        uint32_t m[4], sb;
        lane_bits(w[0], w[kSpanW], m, sb);
        const uint32_t s = hmul2_u32(sb, kScaleBias);
        const uint32_t sg = byte_perm(s, 0u, 0x1010u);
        const uint32_t sg8 = byte_perm(s, 0u, 0x3232u);
        v[0] = hmul2_u32(m[0], sg);
        v[1] = hmul2_u32(m[1], sg);
        v[2] = hmul2_u32(m[2], sg8);
        v[3] = hmul2_u32(m[3], sg8);
    }

    //: Per-tensor global fp32 scalar applied in the epilogue.
    __host__ __device__ __forceinline__ static float expert_scalar(const Planes& p)
    {
        return *p.global_scale;
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

//: Compatibility alias matching `arbi_serve/weight_quant/nvfp4/nvfp4_weight_format.cuh`.
using Nvfp4Policy = NvFp4Policy;

// ── MXFP8 (E4M3FN + E8M0 block-32 shared exponent) ─────────────────────────

//: One MXFP8 tensor in K-major 16x16 `tensor_core_perm` tile layout.
struct MxFp8Planes {
    const uint32_t* tiles;   //: [K/16][N/16][64], 8-bit float8_e4m3fn bytes (2 words per lane)
    const uint8_t* scales;   //: [K/32][N], uint8 E8M0 biased exponents (2^(e - 127), 255 = NaN)
    int stride;              //: N (output columns, multiple of 16)
};

struct MxFp8Policy {
    using Planes = MxFp8Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 8;
    static constexpr int kTileWords = 64;  // 256 * 8 / 32
    static constexpr int kSpanW = 2;
    static constexpr int kGroupK = 32;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kOffset = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ static constexpr int lane_start(int lane) { return 64 * lane; }

    //: K-major tile pointer for output tile `nt` and K tile `kt`.
    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        const int n_tiles = p.stride >> 4;
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + nt) * kTileWords;
    }

    //: Decode eight E4M3FN bytes (`w[0]` = pos 0..3, `w[1]` = pos 4..7, low byte first)
    //: into four exact fp16 pairs.
    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int, const void*,
                                                           uint32_t (&v)[4])
    {
        using fp4_fp8_detail::e4m3fn_to_fp16_bits;
        const uint32_t x0 = w[0];
        const uint32_t x1 = w[1];
        v[0] = static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>(x0 & 0xFFu)))
               | (static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x0 >> 8) & 0xFFu)))
                  << 16);
        v[1] = static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x0 >> 16) & 0xFFu)))
               | (static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x0 >> 24) & 0xFFu)))
                  << 16);
        v[2] = static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>(x1 & 0xFFu)))
               | (static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x1 >> 8) & 0xFFu)))
                  << 16);
        v[3] = static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x1 >> 16) & 0xFFu)))
               | (static_cast<uint32_t>(e4m3fn_to_fp16_bits(static_cast<uint8_t>((x1 >> 24) & 0xFFu)))
                  << 16);
    }

    //: E8M0 shared exponent scale for output column `n`, block-32 group `g` (exact fp32).
    __host__ __device__ __forceinline__ static float group_scale(const Planes& p, int n, int g)
    {
        return fp4_fp8_detail::e8m0_to_float(p.scales[static_cast<size_t>(g) * p.stride + n]);
    }

    __host__ __device__ __forceinline__ static float2 group_affine(const Planes& p, int n, int g)
    {
        return make_float2(group_scale(p, n, g), 0.0f);
    }

    __host__ __device__ __forceinline__ static float fold_into(float acc, float2 so, float gacc,
                                                               float)
    {
        return acc + so.x * gacc;
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

// ── C++20 WeightFormat concept checks ──────────────────────────────────────

static_assert(WeightFormat<NvFp4Policy> && SpanFormat<NvFp4Policy>
                  && AddressedFormat<NvFp4Policy> && scale_in_operand<NvFp4Policy>(),
              "NvFp4Policy must satisfy WeightFormat, SpanFormat, AddressedFormat, scale_in_operand");
static_assert(WeightFormat<MxFp8Policy> && SpanFormat<MxFp8Policy>
                  && AddressedFormat<MxFp8Policy> && !scale_in_operand<MxFp8Policy>(),
              "MxFp8Policy must satisfy WeightFormat, SpanFormat, AddressedFormat");
static_assert(!NvFp4Policy::kHasSuh && !NvFp4Policy::kAlwaysOutHad
                  && !MxFp8Policy::kHasSuh && !MxFp8Policy::kAlwaysOutHad,
              "FP4/FP8 block-scaled policies have no Hadamard rotations");

}  // namespace arbi::wf
