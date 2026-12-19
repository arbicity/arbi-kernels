// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Tensor-core fp16 MMA format policy for ARBI's 2D L=16 trellis (`ArbiTrellisPolicy<R, CB>`).
// Delegates all tile decoding to `arbi::wf::ArbiTrellisPolicy<R, CB>` (zero duplicated decode math)
// and converts each int8 pair to exact fp16 via the 1024-binade bias trick.
//
// Satisfies `arbi::wf::WeightFormat` so `arbi_moe_decode` (`exl3_moe_coop2` kernel) runs ARBI
// trellis checkpoints natively with N-major tiles (`kNMajor = true`), no input `suh`
// (`kHasSuh = false`), runtime `out_had` (`kAlwaysOutHad = false`), and per-column fp16 `w_scale`
// passed via `svh`.
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#include "trellis_policy.cuh"
#include "weight_format.cuh"

template <int R_, int CB_>
struct ArbiTrellisFp16Policy {
    using Base = arbi::wf::ArbiTrellisPolicy<R_, CB_>;
    using Planes = typename Base::Planes;
    static constexpr int kR = R_;
    static constexpr int kCodebook = CB_;
    static constexpr int kTileWords = Base::kTileWords;
    static constexpr arbi::wf::Operand kOperand = arbi::wf::Operand::kFp16;
    static constexpr int kGroupK = 0;
    static constexpr bool kOffset = false;
    static constexpr bool kRotates = true;
    static constexpr bool kHasSuh = false;
    static constexpr bool kAlwaysOutHad = false;
    static constexpr bool kNMajor = true;
    static constexpr bool kDirectFp16Lut = (CB_ == arbi::wf::kArbiCbW20LloydTb);
    static constexpr int kTableBytes = kDirectFp16Lut ? 512 : Base::kTableBytes;

    __device__ __forceinline__ static uint32_t i8x2_f16(uint32_t biased, uint32_t sel) {
        const uint32_t m = __byte_perm(biased, 0x64646464u, sel);
        const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&m),
                                  __half2half2(__ushort_as_half(0x6480u)));
        return *reinterpret_cast<const uint32_t*>(&h);
    }

    template <class WordAt>
    __host__ __device__ __forceinline__ static void decode_gather(int lane, WordAt&& word,
                                                                  const void* table,
                                                                  uint32_t (&v)[4]) {
        if constexpr (kDirectFp16Lut) {
            const uint16_t* __restrict__ lut = static_cast<const uint16_t*>(table);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t s0, s1;
                Base::window_pair(word, arbi::wf::arbi_trellis_step(lane, h, 0), s0, s1);
                v[2 * h + 0] = arbi::wf::arbi_w20_pair_f16(s0, lut);
                v[2 * h + 1] = arbi::wf::arbi_w20_pair_f16(s1, lut);
            }
        } else {
            uint32_t v8[2];
            Base::decode_gather(lane, word, table, v8);
#if defined(__CUDA_ARCH__)
            const uint32_t c0 = v8[0] ^ 0x80808080u;
            const uint32_t c1 = v8[1] ^ 0x80808080u;
            v[0] = i8x2_f16(c0, 0x5140u);
            v[1] = i8x2_f16(c0, 0x5342u);
            v[2] = i8x2_f16(c1, 0x5140u);
            v[3] = i8x2_f16(c1, 0x5342u);
#else
            for (int h = 0; h < 2; ++h) {
                for (int p = 0; p < 2; ++p) {
                    const int8_t q0 = static_cast<int8_t>((v8[h] >> (16 * p)) & 0xFFu);
                    const int8_t q1 = static_cast<int8_t>((v8[h] >> (16 * p + 8)) & 0xFFu);
                    const __half2 hh =
                        __halves2half2(__float2half(static_cast<float>(q0)),
                                       __float2half(static_cast<float>(q1)));
                    v[2 * h + p] = *reinterpret_cast<const uint32_t*>(&hh);
                }
            }
#endif
        }
    }

    __device__ __forceinline__ static void decode_b(const uint32_t* tile, int lane,
                                                    const void* table, uint32_t (&v)[4]) {
        decode_gather(lane, [&](int j) { return tile[j]; }, table, v);
    }

    __device__ __forceinline__ static void load_table(void* smem, int tid, int nthreads) {
        if constexpr (kDirectFp16Lut) {
            const int8_t* src = Base::builtin_lut();
            __half* dst = static_cast<__half*>(smem);
            for (int i = tid; i < 256; i += nthreads)
                dst[i] = __float2half(static_cast<float>(src[i]));
        } else {
            Base::load_builtin_table(smem, tid, nthreads);
        }
    }
};

static_assert(arbi::wf::WeightFormat<ArbiTrellisFp16Policy<6, 3>> &&
                  arbi::wf::WeightFormat<ArbiTrellisFp16Policy<7, 3>> &&
                  arbi::wf::WeightFormat<ArbiTrellisFp16Policy<8, 3>> &&
                  arbi::wf::WeightFormat<ArbiTrellisFp16Policy<9, 3>> &&
                  arbi::wf::WeightFormat<ArbiTrellisFp16Policy<10, 3>>,
              "ArbiTrellisFp16Policy<R, 3> satisfies arbi::wf::WeightFormat for R=6..10");
