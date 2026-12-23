// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// UNIFIED BF16 / FP16 / FP8 E4M3FN WEIGHT-FORMAT POLICIES (`arbi::wf::WeightFormat`).
//
//   Bf16Policy          Dense BF16 weights (`kOperand = Operand::kBf16`, `GatherFormat`).
//   Fp16Policy          Dense FP16 weights (`kOperand = Operand::kFp16`, `GatherFormat`).
//   Fp8Policy<Mode>     FP8 E4M3FN weights (`kOperand = Operand::kFp16`, `SpanFormat`,
//                       hardware `cvt.rn.f16x2.e4m3x2` on sm_89+ / exact bit unpack on host
//                       and sm_80..86):
//                         Mode == 0: per-tensor FP32 scale (`kExpertScalar = true`)
//                         Mode == 1: per-channel FP32 scale (`kColScale = true`)
//                         Mode == 2: block-wise FP32 scale (`kGroupK = 128`, e.g. 128x128)
//
// Torch-free and host-compilable (`__host__ __device__` throughout).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

#include "weight_format.cuh"

namespace arbi::wf {

namespace bf16_fp8_detail {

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
    return static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (man << 7));
}

//: Hardware-accelerated E4M3FNx2 -> FP16x2 on sm_89+, exact bit conversion elsewhere.
__host__ __device__ __forceinline__ uint32_t e4m3x2_to_fp16x2(uint16_t raw)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
    return out;
#else
    const uint16_t lo = e4m3fn_to_fp16_bits(static_cast<uint8_t>(raw & 0xFFu));
    const uint16_t hi = e4m3fn_to_fp16_bits(static_cast<uint8_t>((raw >> 8) & 0xFFu));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

}  // namespace bf16_fp8_detail

// ── Dense BF16 (`WeightFormat`, `GatherFormat`, `AddressedFormat`) ─────────

struct Bf16Planes {
    const uint32_t* tiles;  //: [K/16][N/16][128], 16-bit bf16 pairs in tensor_core_perm order
    int n_tiles;            //: N / 16
};

struct Bf16Policy {
    using Planes = Bf16Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kBf16;
    static constexpr int kBits = 16;
    static constexpr int kTileWords = 128;  // 256 * 16 / 32
    static constexpr int kGroupK = 0;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kOffset = false;
    static constexpr bool kColScale = false;
    static constexpr bool kExpertScalar = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(p.n_tiles) + nt) * kTileWords;
    }

    template <class WordAt>
    __host__ __device__ __forceinline__ static void decode_gather(
        int lane, WordAt&& word, const void*, uint32_t (&v)[4])
    {
        const int base = 4 * lane;
        v[0] = tile_word<Bf16Policy>(word, base + 0);
        v[1] = tile_word<Bf16Policy>(word, base + 1);
        v[2] = tile_word<Bf16Policy>(word, base + 2);
        v[3] = tile_word<Bf16Policy>(word, base + 3);
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

// ── Dense FP16 (`WeightFormat`, `GatherFormat`, `AddressedFormat`) ─────────

struct Fp16Planes {
    const uint32_t* tiles;  //: [K/16][N/16][128], 16-bit fp16 pairs in tensor_core_perm order
    int n_tiles;            //: N / 16
};

struct Fp16Policy {
    using Planes = Fp16Planes;
    using LT = Planes;

    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 16;
    static constexpr int kTileWords = 128;
    static constexpr int kGroupK = 0;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kOffset = false;
    static constexpr bool kColScale = false;
    static constexpr bool kExpertScalar = false;
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(p.n_tiles) + nt) * kTileWords;
    }

    template <class WordAt>
    __host__ __device__ __forceinline__ static void decode_gather(
        int lane, WordAt&& word, const void*, uint32_t (&v)[4])
    {
        const int base = 4 * lane;
        v[0] = tile_word<Fp16Policy>(word, base + 0);
        v[1] = tile_word<Fp16Policy>(word, base + 1);
        v[2] = tile_word<Fp16Policy>(word, base + 2);
        v[3] = tile_word<Fp16Policy>(word, base + 3);
    }

    __host__ __device__ static constexpr bool in_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr bool out_rotates(const Planes&) { return false; }
    __host__ __device__ static constexpr const __half* in_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr const __half* out_scale(const Planes&) { return nullptr; }
    __host__ __device__ static constexpr void load_table(void*, const Planes&, int, int) {}
};

// ── FP8 E4M3FN (`WeightFormat`, `SpanFormat`, `AddressedFormat`) ───────────

struct Fp8Planes {
    const uint32_t* tiles;  //: [K/16][N/16][64], E4M3FN bytes in tensor_core_perm order
    const float* scales;    //: [1] (mode 0), [N] (mode 1), or [ceil(N/bn), ceil(K/bk)] (mode 2)
    int stride;             //: N (output columns, multiple of 16)
    int block_n;            //: block_n for mode 2 (e.g. 128)
    int ld_scale;           //: ceil(K / block_k) for mode 2
};

template <int ScaleMode>
struct Fp8Policy {
    static_assert(ScaleMode == 0 || ScaleMode == 1 || ScaleMode == 2,
                  "Fp8Policy ScaleMode must be 0 (per-tensor), 1 (per-channel), or 2 (block)");

    using Planes = Fp8Planes;
    using LT = Planes;

    static constexpr int kScaleMode = ScaleMode;
    static constexpr Operand kOperand = Operand::kFp16;
    static constexpr int kBits = 8;
    static constexpr int kTileWords = 64;  // 256 * 8 / 32
    static constexpr int kSpanW = 2;
    static constexpr int kGroupK = (ScaleMode == 2) ? 128 : 0;
    static constexpr bool kScaleInOperand = false;
    static constexpr bool kOffset = false;
    static constexpr bool kColScale = (ScaleMode == 1);
    static constexpr bool kExpertScalar = (ScaleMode == 0);
    static constexpr bool kNMajor = false;
    static constexpr bool kRotates = false;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr int kTableBytes = 0;
    static constexpr Boundary kBoundary = Boundary::kWrap;

    __host__ __device__ static constexpr int lane_start(int lane) { return 64 * lane; }

    __host__ __device__ __forceinline__ static const uint32_t* tile(const Planes& p, int nt, int kt)
    {
        const int n_tiles = p.stride >> 4;
        return p.tiles + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + nt) * kTileWords;
    }

    __host__ __device__ __forceinline__ static void decode(const uint32_t (&w)[3], int, const void*,
                                                           uint32_t (&v)[4])
    {
        using bf16_fp8_detail::e4m3x2_to_fp16x2;
        v[0] = e4m3x2_to_fp16x2(static_cast<uint16_t>(w[0] & 0xFFFFu));
        v[1] = e4m3x2_to_fp16x2(static_cast<uint16_t>(w[0] >> 16));
        v[2] = e4m3x2_to_fp16x2(static_cast<uint16_t>(w[1] & 0xFFFFu));
        v[3] = e4m3x2_to_fp16x2(static_cast<uint16_t>(w[1] >> 16));
    }

    __host__ __device__ __forceinline__ static float expert_scalar(const Planes& p)
    {
        return (ScaleMode == 0 && p.scales != nullptr) ? p.scales[0] : 1.0f;
    }

    __host__ __device__ __forceinline__ static float col_scale(const Planes& p, int n)
    {
        return (ScaleMode == 1 && p.scales != nullptr) ? p.scales[n] : 1.0f;
    }

    __host__ __device__ __forceinline__ static float group_scale(const Planes& p, int n, int g)
    {
        if constexpr (ScaleMode == 2) {
            return p.scales[static_cast<size_t>(n / p.block_n) * p.ld_scale + g];
        } else if constexpr (ScaleMode == 1) {
            return p.scales[n];
        } else {
            return p.scales[0];
        }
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

static_assert(WeightFormat<Bf16Policy> && GatherFormat<Bf16Policy> && AddressedFormat<Bf16Policy>,
              "Bf16Policy must satisfy WeightFormat, GatherFormat, AddressedFormat");
static_assert(WeightFormat<Fp16Policy> && GatherFormat<Fp16Policy> && AddressedFormat<Fp16Policy>,
              "Fp16Policy must satisfy WeightFormat, GatherFormat, AddressedFormat");
static_assert(WeightFormat<Fp8Policy<0>> && SpanFormat<Fp8Policy<0>>
                  && AddressedFormat<Fp8Policy<0>>,
              "Fp8Policy<0> must satisfy WeightFormat, SpanFormat, AddressedFormat");
static_assert(WeightFormat<Fp8Policy<1>> && SpanFormat<Fp8Policy<1>>
                  && AddressedFormat<Fp8Policy<1>>,
              "Fp8Policy<1> must satisfy WeightFormat, SpanFormat, AddressedFormat");
static_assert(WeightFormat<Fp8Policy<2>> && SpanFormat<Fp8Policy<2>>
                  && AddressedFormat<Fp8Policy<2>>,
              "Fp8Policy<2> must satisfy WeightFormat, SpanFormat, AddressedFormat");

}  // namespace arbi::wf
