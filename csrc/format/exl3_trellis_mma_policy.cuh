// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Standalone EXL3 trellis FP16 MMA weight-format policy (`Exl3TrellisMmaPolicy<R2, CB>`)
// for `arbi_moe_decode` / `exl3_moe_decode` (`exl3_moe_coop2_{a,b,f}_kernel`).
//
// Rate code `R2 = 2 * K`:
//   - Whole rates K = 1..8 -> R2 in {2, 4, 6, 8, 10, 12, 14, 16}, codebooks CB in {0=3inst, 1=mcg, 2=mul1}
//   - Half rates 1.5, 2.5, 3.5 -> R2 in {3, 5, 7}, codebook CB = 2 (mul1 only)
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#include "format/weight_format.cuh"
#include "moe/prefill/exl3_codebook.cuh"
#include "moe/prefill/exl3_trellis.cuh"

struct Exl3TrellisPlanes {
    const uint16_t* trellis;
    const __half* suh;
    const __half* svh;
};

template <int R2_, int CB_>
struct Exl3TrellisMmaPolicy {
    static_assert(R2_ >= 2 && R2_ <= 16 && (R2_ % 2 == 0 || R2_ <= 7),
                  "EXL3 rates are K = 1..8 (R2=2..16 even) and half rates 1.5, 2.5, 3.5 (R2=3,5,7)");
    static_assert(R2_ % 2 == 0 || CB_ == exl3_codec::CB_MUL1,
                  "EXL3 half rates exist in the mul1 codebook (CB=2) only");

    using Planes = Exl3TrellisPlanes;
    using LT = Planes;

    static constexpr int kRateCode = R2_;
    static constexpr int kCodebook = CB_;
    static constexpr int kTileWords = 4 * R2_;
    static constexpr arbi::wf::Operand kOperand = arbi::wf::Operand::kFp16;
    static constexpr int kGroupK = 0;
    static constexpr bool kOffset = false;
    static constexpr bool kRotates = true;
    static constexpr bool kHasSuh = true;
    static constexpr bool kAlwaysOutHad = true;
    static constexpr bool kNMajor = false;
    static constexpr int kTableBytes = 0;

    template <class WordAt>
    __host__ __device__ __forceinline__ static void decode_gather(int lane, WordAt&& word,
                                                                  const void*, uint32_t (&v)[4]) {
        uint32_t tile[kTileWords];
        #pragma unroll
        for (int j = 0; j < kTileWords; ++j) tile[j] = word(j);
#if defined(__CUDA_ARCH__)
        decode_b(tile, lane, v);
#else
        (void)lane;
        (void)tile;
        v[0] = v[1] = v[2] = v[3] = 0u;
#endif
    }

    __device__ __forceinline__ static void decode_b(const uint32_t* tile, int lane,
                                                    uint32_t (&v)[4]) {
        uint32_t w[8];
        exl3_codec::lane_windows_x2<R2_>(tile, lane, w);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = exl3_codec::decode2<CB_>(w[2 * i], w[2 * i + 1]);
            v[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
};

static_assert(arbi::wf::WeightFormat<Exl3TrellisMmaPolicy<8, 2>> &&
                  arbi::wf::WeightFormat<Exl3TrellisMmaPolicy<5, 2>>,
              "Exl3TrellisMmaPolicy satisfies arbi::wf::WeightFormat");
