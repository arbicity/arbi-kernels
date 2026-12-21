// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// FractionalQ4WeightLoader<GroupSize, InT>: affine group-wise INT4 weights with fractional
// float16 zero-points (e.g. Muse-Glimmer-1.5 INT4) as a DecodeWeightLoader for the Stream-K
// decode ring (_streamk_decode_ring.cuh).
//
// Mathematical spec:
//   W[n, k] = (q_u4[n, k] + offset[n, k // G]) * scale[n, k // G],  q_u4 in [0..15]
// Algebraic split (zero FP16 dequant in mainloop):
//   q_s = q_u4 - 8  (signed int8 in [-8..+7]),  off_s = offset + 8.0f
//   Y_g = scale * ( s_X * sum_{k in g}(X_i8[k] * q_s[k]) + off_s * sum_{k in g}(X[k]) )
//
// Packed layout (produced by pack_fractional_q4):
//   w_packed: [N_pad16 / 16, K / 32, 16, 16] uint8
//     Each [16, 16] block holds 16 output columns x 32 K-elements:
//     for row r in 0..15 and word t in 0..3 (uint32_t):
//       low  nibbles of bytes 0..3 = q_u4[r, 4*t + 0..3]
//       high nibbles of bytes 0..3 = q_u4[r, 4*t + 16..19]
//     Unpack to 4 signed int8 in 3 ALU ops (0 PRMT, 0 LUT):
//       lo_s8 = ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u
//       hi_s8 = (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u
//   w_so: [K / GroupSize, N_pad16] half2  (.x = scale, .y = offset)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

#include "_streamk_decode_ring.cuh"
#include "_streamk_weight_concept.cuh"

namespace arbi::streamk {

namespace fq4_detail {

__device__ __forceinline__ uint32_t unpack_lo_u4_to_s8x4(uint32_t w)
{
    return ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t unpack_hi_u4_to_s8x4(uint32_t w)
{
    return (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

template <typename InT>
__device__ __forceinline__ void load4_as_f32(uint64_t raw, float& v0, float& v1, float& v2, float& v3)
{
    if constexpr (std::is_same_v<InT, __half>) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        const float2 f1 = __half22float2(*(reinterpret_cast<const __half2*>(&raw) + 1));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    } else {
        ring::bf16x4(raw, v0, v1, v2, v3);
    }
}

// Quantize a lane's 4 activations within a sub-group of width `SubLanes` (8 for G=32, 16 for G=64, 32 for G>=128)
// and emit both the int8 absmax scale and the exact FP32 activation sum for that sub-group.
template <int SubLanes>
__device__ __forceinline__ uint32_t quant_word_with_sum(
    float v0, float v1, float v2, float v3, float& scale, float& xsum)
{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float sum = (v0 + v1) + (v2 + v3);
    #pragma unroll
    for (int off = SubLanes >> 1; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
    const uint32_t p01 = __byte_perm(
        static_cast<uint32_t>(__float2int_rn(v0 * inv)),
        static_cast<uint32_t>(__float2int_rn(v1 * inv)), 0x0040u);
    const uint32_t p23 = __byte_perm(
        static_cast<uint32_t>(__float2int_rn(v2 * inv)),
        static_cast<uint32_t>(__float2int_rn(v3 * inv)), 0x0040u);
    scale = amax * (1.0f / 127.0f);
    xsum = sum;
    return __byte_perm(p01, p23, 0x5410u);
}

}  // namespace fq4_detail

template <int GroupSize, typename InT = __nv_bfloat16>
struct FractionalQ4WeightLoader {
    static_assert(GroupSize == 32 || GroupSize == 64 || GroupSize == 128 || GroupSize == 256,
                  "FractionalQ4WeightLoader supports group_size in {32, 64, 128, 256}");

    using MmaPolicy = MmaPolicyInt8;
    static constexpr int kTileN = 128;
    static constexpr int kTileK = 128;
    static constexpr int kGroupK = GroupSize;
    static constexpr int kGroupsPerStep = (GroupSize < 128) ? (128 / GroupSize) : 1;
    static constexpr int kWeightStepBytes = 1024;  // 16 cols * 128 K / 2
    static constexpr int kSoStepBytes = kGroupsPerStep * 64;  // kGroupsPerStep * 16 half2 (4B each)
    static constexpr int kStripStepBytes = kWeightStepBytes + kSoStepBytes;
    static constexpr int kSmemBytes = 8 * kWeightStepBytes;
    static constexpr bool kGroupAffine = true;
    static constexpr int kActMetaFloats = 2 * kGroupsPerStep;  // (s_X, sum_X) per sub-group

    // Lanes (t_sub, p_row) = (lane >> 3, lane & 7) own columns p_row and p_row + 8
    // over k32 block t_sub (0..3). Sums reduce over lane bits 3 and 4.
    static constexpr int kSumXor0 = 16;
    static constexpr int kSumXor1 = 8;
    static constexpr int kColStride = 8;

    const uint8_t* w_packed = nullptr;  // [N_pad16 / 16, K / 32, 16, 16]
    const half2* w_so = nullptr;        // [K / GroupSize, N_pad16]
    int N_pad16 = 0;

    // ---------------- WeightLoader concept stubs (decode ring uses strip methods) ----------------
    __device__ __forceinline__ void load_tile_async(
        void*, int, int, int, int, int, int, int) const {}
    __device__ __forceinline__ void unpack_to_mma_b(
        MmaPolicy::BFrag&, const void*, int, int, int) const {}
    __device__ __forceinline__ void apply_k_scale(
        float (&)[4], const MmaPolicy::AccFrag&, int, int, int, int, int) const {}

    // ---------------- DecodeWeightLoader ----------------
    struct Tables {
        int dummy;
    };

    struct StripCursor {
        const uint8_t* w_ptr;
        const half2* so_base;
        int n_pad16;
        int strip_col0;  // global starting column of this 16-col strip
        int kt;

        __device__ __forceinline__ void advance(int nk)
        {
            w_ptr += kWeightStepBytes;
            if (++kt == nk) {
                kt = 0;
                strip_col0 += 128;
                w_ptr += static_cast<int64_t>(7 * kWeightStepBytes) * nk;
            }
        }
    };

    __device__ __forceinline__ StripCursor strip_cursor(int tile, int strip, int kt, int K) const
    {
        const int n16 = tile * 8 + strip;
        const int64_t strip_bytes = static_cast<int64_t>(K) * 8;  // (K / 32) * 256
        return StripCursor{
            w_packed + static_cast<int64_t>(n16) * strip_bytes + static_cast<int64_t>(kt) * kWeightStepBytes,
            w_so,
            N_pad16,
            n16 * 16,
            kt};
    }

    __device__ __forceinline__ void load_strip_step(
        uint8_t* dst, const StripCursor& cur, int lane, uint64_t pol) const
    {
        const bool valid = cur.strip_col0 < cur.n_pad16;
        if (valid) {
            ring::copy_run<kWeightStepBytes>(dst, cur.w_ptr, lane, pol);
            // Copy kGroupsPerStep * 64 bytes of half2 (scale, offset) right after the weights.
            constexpr int kSoVecs = kSoStepBytes / 16;  // 4 (G>=128), 8 (G=64), 16 (G=32)
            if (lane < kSoVecs) {
                const int sg = lane >> 2;  // 0 .. kGroupsPerStep - 1
                const int v4 = lane & 3;   // 0..3 (each 16B = 4 half2)
                const int g = (GroupSize == 256) ? (cur.kt >> 1) : (cur.kt * kGroupsPerStep + sg);
                const half2* src = cur.so_base + static_cast<int64_t>(g) * cur.n_pad16 + cur.strip_col0 + v4 * 4;
                ring::cp_async16_stream(reinterpret_cast<uint4*>(dst + kWeightStepBytes) + lane, src, pol);
            }
        } else {
            // Tail strip past N_pad16: zero weights and scales in SMEM so accumulators stay 0.
            constexpr int kTotalVecs = kStripStepBytes / 16;
            #pragma unroll
            for (int j = 0; j < (kTotalVecs + 31) / 32; ++j) {
                const int v = lane + 32 * j;
                if (kTotalVecs % 32 == 0 || v < kTotalVecs) {
                    reinterpret_cast<uint4*>(dst)[v] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    __device__ __forceinline__ void init_tables(Tables&, int) const {}

    __device__ __forceinline__ void stage_act_i8(
        uint64_t raw, int /*kt*/, int lane, uint32_t* q_out, float* s_out) const
    {
        float v0, v1, v2, v3;
        fq4_detail::load4_as_f32<InT>(raw, v0, v1, v2, v3);
        constexpr int kSubLanes = (GroupSize == 32) ? 8 : (GroupSize == 64) ? 16 : 32;
        float sc, xsum;
        q_out[lane] = fq4_detail::quant_word_with_sum<kSubLanes>(v0, v1, v2, v3, sc, xsum);
        if ((lane & (kSubLanes - 1)) == 0) {
            const int sg = lane / kSubLanes;
            reinterpret_cast<float2*>(s_out)[sg] = make_float2(sc, xsum);
        }
    }

    static __device__ __forceinline__ int strip_col(int lane) { return lane & 7; }
    static __device__ __forceinline__ int act_word(int lane, int half) { return (lane >> 3) * 8 + half * 4; }

    __device__ __forceinline__ void unpack_strip_i8(
        const uint8_t* stage, const Tables&, int lane, int half, uint32_t (&q0)[4], uint32_t (&q1)[4]) const
    {
        const int t_sub = lane >> 3;
        const int p_row = lane & 7;
        const uint4* blk = reinterpret_cast<const uint4*>(stage + t_sub * 256);
        const uint4 w0 = blk[p_row];
        const uint4 w1 = blk[p_row + 8];
        if (half == 0) {
            q0[0] = fq4_detail::unpack_lo_u4_to_s8x4(w0.x);
            q0[1] = fq4_detail::unpack_lo_u4_to_s8x4(w0.y);
            q0[2] = fq4_detail::unpack_lo_u4_to_s8x4(w0.z);
            q0[3] = fq4_detail::unpack_lo_u4_to_s8x4(w0.w);
            q1[0] = fq4_detail::unpack_lo_u4_to_s8x4(w1.x);
            q1[1] = fq4_detail::unpack_lo_u4_to_s8x4(w1.y);
            q1[2] = fq4_detail::unpack_lo_u4_to_s8x4(w1.z);
            q1[3] = fq4_detail::unpack_lo_u4_to_s8x4(w1.w);
        } else {
            q0[0] = fq4_detail::unpack_hi_u4_to_s8x4(w0.x);
            q0[1] = fq4_detail::unpack_hi_u4_to_s8x4(w0.y);
            q0[2] = fq4_detail::unpack_hi_u4_to_s8x4(w0.z);
            q0[3] = fq4_detail::unpack_hi_u4_to_s8x4(w0.w);
            q1[0] = fq4_detail::unpack_hi_u4_to_s8x4(w1.x);
            q1[1] = fq4_detail::unpack_hi_u4_to_s8x4(w1.y);
            q1[2] = fq4_detail::unpack_hi_u4_to_s8x4(w1.z);
            q1[3] = fq4_detail::unpack_hi_u4_to_s8x4(w1.w);
        }
    }

    template <int MF>
    __device__ __forceinline__ void accumulate_group_dp4a(
        const uint8_t* stage, const float* sS, int slots_max, int sl, int lane,
        const int (&iacc0)[MF], const int (&iacc1)[MF],
        float (&facc0)[MF], float (&facc1)[MF]) const
    {
        const int t_sub = lane >> 3;
        const int p_row = lane & 7;
        const int sg = (GroupSize == 32) ? t_sub : (GroupSize == 64) ? (t_sub >> 1) : 0;
        const bool add_off =
            (GroupSize == 32) || (GroupSize == 64 && (t_sub & 1) == 0) || (GroupSize >= 128 && t_sub == 0);
        const half2* so_base = reinterpret_cast<const half2*>(stage + kWeightStepBytes) + sg * 16;
        const float2 so0 = __half22float2(so_base[p_row]);
        const float2 so1 = __half22float2(so_base[p_row + 8]);
        const float s0 = so0.x, o0 = so0.y + 8.0f;
        const float s1 = so1.x, o1 = so1.y + 8.0f;
        #pragma unroll
        for (int m = 0; m < MF; ++m) {
            const float2 xs_sum =
                reinterpret_cast<const float2*>(sS + (m * slots_max + sl) * kActMetaFloats)[sg];
            const float xsum = add_off ? xs_sum.y : 0.0f;
            facc0[m] = fmaf(s0, fmaf(static_cast<float>(iacc0[m]), xs_sum.x, o0 * xsum), facc0[m]);
            facc1[m] = fmaf(s1, fmaf(static_cast<float>(iacc1[m]), xs_sum.x, o1 * xsum), facc1[m]);
        }
    }

    __device__ __forceinline__ void finish4(float&, float&, float&, float&, int, int) const {}

    // Unused bodies (required by DecodeWeightLoader concept).
    static __device__ __forceinline__ int i8mma_b_word(int t, int h) { return 8 * t + 4 * h; }
    __device__ __forceinline__ void unpack_strip_i8mma(const uint8_t*, const Tables&, int, int, uint32_t (&)[4]) const {}
    __device__ __forceinline__ void stage_act_f16(uint64_t, int, int, uint32_t*) const {}
    __device__ __forceinline__ void unpack_strip_f16(const uint8_t*, const Tables&, int, int, uint32_t (&)[4]) const {}
};

static_assert(DecodeWeightLoader<FractionalQ4WeightLoader<32>>);
static_assert(DecodeWeightLoader<FractionalQ4WeightLoader<64>>);
static_assert(DecodeWeightLoader<FractionalQ4WeightLoader<128>>);
static_assert(DecodeWeightLoader<FractionalQ4WeightLoader<256>>);

}  // namespace arbi::streamk
