// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// ArbiTrellisWeightLoader<R_BITS, CODEBOOK, OUT_HAD>: the arbi trellis format (2D L=16 tiles, R bits a weight
// pair, every codebook) as a DecodeWeightLoader, so the Stream-K decode ring (_streamk_decode_ring.cuh) and the
// MMA K-slice runners read it.
//
// Layout: [N/16, K/16, 16 * R] uint8, a 16x16 tile's rows (16 weights of one output column) one after the other,
// a column's tiles along K one after the other. A warp's 16-column strip at one 128-deep step is therefore eight
// whole tiles, 128 * R contiguous bytes.
//
// Activations are rotated (H_128) per 128-point block before they meet the weights; the outputs are rotated again
// (OUT_HAD, the dual-Hadamard form whose output rotation was folded out of the weights) and scaled per column.
#pragma once

#include "_streamk_decode_ring.cuh"
#include "_streamk_trellis_zerodrain.cuh"
#include "_streamk_weight_concept.cuh"

namespace arbi::streamk {

namespace trellis_detail {

// One 128-point block of one row, a lane's four points: rotated (H_128), quantized to int8 with its absmax
// scale, the word stored at the lane's own place.
__device__ __forceinline__ void quant_block_f(float v0, float v1, float v2, float v3, int lane, uint32_t* q_out, float* s_out)
{
    had128_warp_4(v0, v1, v2, v3, lane);
    float s;
    q_out[lane] = ring::quant_word(v0, v1, v2, v3, s);
    if (lane == 0) *s_out = s;
}

}  // namespace trellis_detail

template <int R_BITS, int CODEBOOK, bool OUT_HAD = false, typename Policy = MmaPolicyInt8, int TileN = 128, int TileK = 128>
struct ArbiTrellisWeightLoader {
    static_assert(R_BITS >= 4 && R_BITS <= 12, "trellis rates are 4..12 bits a weight pair");
    static_assert(std::is_same_v<Policy, MmaPolicyInt8>, "trellis weights are int8 codes");
    static_assert(TileN % 16 == 0 && TileK % 32 == 0, "trellis tiles are 16x16, an int8 MMA step 32 deep");

    using MmaPolicy = Policy;
    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static constexpr int kTileBytes = 16 * R_BITS;
    static constexpr int kTilesN = TileN / 16;
    static constexpr int kTilesK = TileK / 16;
    static constexpr int kSmemBytes = kTilesN * kTilesK * kTileBytes;

    const uint8_t* w_main = nullptr;  // [N/16, K/16, 16 * R]
    const half* w_scale = nullptr;    // [N]
    const float* a_scale = nullptr;   // [M_total] per-row activation scale (MMA path)
    const int8_t* lut = nullptr;      // the codebook's table for the MMA path's unpack (null: the constant one)
    int M_total = 0;

    // ---------------- WeightLoader: MMA B fragments ----------------
    // Stage: [TileN / 16][TileK / 16] tiles, each column's run of tiles along K contiguous as in global memory.
    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int /*expert_id*/, int n_start, int k_start, int N, int K, int tid, int num_threads) const
    {
        constexpr int kRunChunks = kTilesK * R_BITS;  // a 16-column run's 16-byte chunks
        constexpr int kTotalChunks = kTilesN * kRunChunks;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(smem_stage);
        for (int c = tid; c < kTotalChunks; c += num_threads) {
            const int n_loc = c / kRunChunks;
            const int off = c - n_loc * kRunChunks;
            const int n16 = (n_start >> 4) + n_loc;
            const bool valid = n16 < (N >> 4) && k_start + TileK <= K;
            const uint8_t* src = w_main + (static_cast<int64_t>(n16) * (K >> 4) + (k_start >> 4)) * kTileBytes + off * 16;
            cp_async_16(dst_base + static_cast<size_t>(c) * 16u, src, valid);
        }
    }

    // m16n8k32: lane (g, t) holds column g of the 8-column group, k 4t..4t+3 of the step's two 16-deep tiles.
    __device__ __forceinline__ void unpack_to_mma_b(
        typename Policy::BFrag& b_frag, const void* smem_stage, int n_sub, int k_sub, int lane_id) const
    {
        const uint8_t* s = reinterpret_cast<const uint8_t*>(smem_stage);
        const int row = (n_sub & 1) * 8 + (lane_id >> 2);
        const int step0 = row * 8 + (lane_id & 3) * 2;
        const uint8_t* run = s + (n_sub >> 1) * kTilesK * kTileBytes;
        const int8_t* l = CODEBOOK != 0 ? (lut != nullptr ? lut : trellis_detail::codebook_lut<CODEBOOK>()) : nullptr;
        b_frag.r[0] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
            reinterpret_cast<const uint32_t*>(run + (2 * k_sub) * kTileBytes), step0, l);
        b_frag.r[1] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
            reinterpret_cast<const uint32_t*>(run + (2 * k_sub + 1) * kTileBytes), step0, l);
    }

    // Per-row activation scales here; the per-column weight scale is the epilogue's (finish4).
    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const typename Policy::AccFrag& frag, int /*expert_id*/, int m_row0, int m_row1,
        int /*n_col0*/, int /*k_tile_idx*/) const
    {
        const float s0 = (a_scale != nullptr && m_row0 < M_total) ? a_scale[m_row0] : 1.0f;
        const float s1 = (a_scale != nullptr && m_row1 < M_total) ? a_scale[m_row1] : 1.0f;
        acc_f32[0] += static_cast<float>(frag.r[0]) * s0;
        acc_f32[1] += static_cast<float>(frag.r[1]) * s0;
        acc_f32[2] += static_cast<float>(frag.r[2]) * s1;
        acc_f32[3] += static_cast<float>(frag.r[3]) * s1;
    }

    // ---------------- DecodeWeightLoader: the decode ring's strip steps ----------------
    static constexpr int kStripStepBytes = 128 * R_BITS;  // a strip's eight tiles at one 128-deep step
    // Lane (t_sub, p_row) = (lane >> 3, lane & 7) decodes columns 2 p_row and 2 p_row + 1 over tile 4 half + t_sub,
    // so the lanes holding one column's sums differ in lane bits 3 and 4.
    static constexpr int kSumXor0 = 16;
    static constexpr int kSumXor1 = 8;

    struct Tables {
        int8_t lut[CODEBOOK != 0 ? 256 : 1];
    };

    struct StripCursor {
        const uint8_t* p;
        int kt;
        // The next step; past the tile's last one, over its other seven strips onto this strip of the next tile.
        __device__ __forceinline__ void advance(int nk)
        {
            p += kStripStepBytes;
            if (++kt == nk) { kt = 0; p += static_cast<int64_t>(7 * kStripStepBytes) * nk; }
        }
    };

    __device__ __forceinline__ StripCursor strip_cursor(int tile, int strip, int kt, int K) const
    {
        const int64_t strip_bytes = static_cast<int64_t>(K) * R_BITS;
        return StripCursor{w_main + static_cast<int64_t>(tile * 8 + strip) * strip_bytes + static_cast<int64_t>(kt) * kStripStepBytes, kt};
    }

    __device__ __forceinline__ void load_strip_step(uint8_t* dst, const StripCursor& cur, int lane, uint64_t pol) const
    {
        ring::copy_run<kStripStepBytes>(dst, cur.p, lane, pol);
    }

    __device__ __forceinline__ void init_tables(Tables& tb, int tid) const
    {
        if constexpr (CODEBOOK != 0) tb.lut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
    }

    __device__ __forceinline__ void stage_act_i8(uint64_t raw, int /*kt*/, int lane, uint32_t* q_out, float* s_out) const
    {
        float v0, v1, v2, v3;
        ring::bf16x4(raw, v0, v1, v2, v3);
        trellis_detail::quant_block_f(v0, v1, v2, v3, lane, q_out, s_out);
    }

    static constexpr int kColStride = 1;
    static __device__ __forceinline__ int strip_col(int lane) { return 2 * (lane & 7); }
    static __device__ __forceinline__ int act_word(int lane, int half) { return half * 16 + (lane >> 3) * 4; }

    // Columns strip_col(lane) and the next one, k 16 (4 half + t_sub) .. +16 of the step: four int8 words each.
    __device__ __forceinline__ void unpack_strip_i8(
        const uint8_t* stage, const Tables& tb, int lane, int half, uint32_t (&q0)[4], uint32_t (&q1)[4]) const
    {
        const int t_sub = lane >> 3;
        const int p_row = lane & 7;
        const int8_t* l = CODEBOOK != 0 ? tb.lut : nullptr;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(stage + (half * 4 + t_sub) * kTileBytes);
        if constexpr (R_BITS == 8) {
            const uint4 w = *reinterpret_cast<const uint4*>(tile_u32 + 4 * p_row);
            const uint32_t wp = p_row > 0 ? tile_u32[4 * p_row - 1]
                                          : (trellis_detail::kCbRing<CODEBOOK> ? tile_u32[4 * 8 - 1] : 0u);
            q0[0] = trellis_detail::decode_r8_lo<CODEBOOK>(wp, w.x, l);
            q0[1] = trellis_detail::decode_r8_hi<CODEBOOK>(w.x, l);
            q0[2] = trellis_detail::decode_r8_lo<CODEBOOK>(w.x, w.y, l);
            q0[3] = trellis_detail::decode_r8_hi<CODEBOOK>(w.y, l);
            q1[0] = trellis_detail::decode_r8_lo<CODEBOOK>(w.y, w.z, l);
            q1[1] = trellis_detail::decode_r8_hi<CODEBOOK>(w.z, l);
            q1[2] = trellis_detail::decode_r8_lo<CODEBOOK>(w.z, w.w, l);
            q1[3] = trellis_detail::decode_r8_hi<CODEBOOK>(w.w, l);
        } else if constexpr (R_BITS == 10 && trellis_detail::state_bits<CODEBOOK>() == 20) {
            // Pair of rows (2*p_row, 2*p_row+1) spans 5 contiguous u32 words (160 bits):
            // even row has constant shift 16 (single PRMT), odd row has constant shift 0.
            const int wb = 5 * p_row;
            const uint32_t wp = p_row > 0 ? tile_u32[wb - 1]
                                          : (trellis_detail::kCbRing<CODEBOOK> ? tile_u32[39] : 0u);
            const uint32_t w0 = tile_u32[wb];
            const uint32_t w1 = tile_u32[wb + 1];
            const uint32_t w2 = tile_u32[wb + 2];
            const uint32_t w3 = tile_u32[wb + 3];
            const uint32_t w4 = tile_u32[wb + 4];
            auto decode_r10_w20 = [&](uint32_t b0, uint32_t b1, uint32_t b2, uint32_t (&q)[4]) {
                constexpr uint32_t kM = 0xFFFFFu;
                q[0] = trellis_detail::decode_2states_i8x4<CODEBOOK>(
                    (b0 >> 6) & kM, __funnelshift_r(b0, b1, 16) & kM, l);
                q[1] = trellis_detail::decode_2states_i8x4<CODEBOOK>(
                    __funnelshift_r(b0, b1, 26) & kM, (b1 >> 4) & kM, l);
                q[2] = trellis_detail::decode_2states_i8x4<CODEBOOK>(
                    __funnelshift_r(b1, b2, 14) & kM, __funnelshift_r(b1, b2, 24) & kM, l);
                q[3] = trellis_detail::decode_2states_i8x4<CODEBOOK>(
                    (b2 >> 2) & kM, b2 >> 12, l);
            };
            decode_r10_w20(__funnelshift_r(wp, w0, 16), __funnelshift_r(w0, w1, 16),
                           __funnelshift_r(w1, w2, 16), q0);
            decode_r10_w20(w2, w3, w4, q1);
        } else {
            const uint4 w0 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row, l);
            const uint4 w1 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row + 1, l);
            q0[0] = w0.x; q0[1] = w0.y; q0[2] = w0.z; q0[3] = w0.w;
            q1[0] = w1.x; q1[1] = w1.y; q1[2] = w1.z; q1[3] = w1.w;
        }
    }

    // ---------------- the int8 MMA body ----------------
    // Lane (g, t) meets words 8t .. 8t + 7 of a row's block, k 32t .. 32t + 31: MMA p's two words, k 32t + 8p .. +7,
    // are tile 2t + p / 2's pairs 4 (p % 2) .. +3 of columns g and g + 8.
    static __device__ __forceinline__ int i8mma_b_word(int t, int h) { return 8 * t + 4 * h; }

    __device__ __forceinline__ void unpack_strip_i8mma(
        const uint8_t* stage, const Tables& tb, int lane, int p, uint32_t (&a)[4]) const
    {
        const int8_t* l = CODEBOOK != 0 ? tb.lut : nullptr;
        const int g = lane >> 2, t = lane & 3;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(stage + (2 * t + (p >> 1)) * kTileBytes);
        const int pair = 4 * (p & 1);
        a[0] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, g * 8 + pair, l);
        a[1] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, (g + 8) * 8 + pair, l);
        a[2] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, g * 8 + pair + 2, l);
        a[3] = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, (g + 8) * 8 + pair + 2, l);
    }

    // ---------------- the exact body: fp16 activations, the int8 levels as fp16 ----------------
    // Slots 2t, 2t + 1 and 2t + 8, 2t + 9 of a tile hold its k 4t .. 4t + 3, the two pairs decode_2pairs_i8x4
    // yields at once: lane L's points (tile L / 4, k 4t .. 4t + 3, t = L % 4) are its two slot words, adjacent.
    __device__ __forceinline__ void stage_act_f16(uint64_t raw, int /*kt*/, int lane, uint32_t* block) const
    {
        float v0, v1, v2, v3;
        ring::bf16x4(raw, v0, v1, v2, v3);
        trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
        *reinterpret_cast<uint2*>(block + ring::f16_word(lane >> 2, lane & 3, 0)) =
            make_uint2(ring::f16x2(v0, v1), ring::f16x2(v2, v3));
    }

    // An int8x4 word's bytes (lo: 0, 1; hi: 2, 3) as fp16 pairs: 1024 + (x + 128), exact, less 1152.
    static __device__ __forceinline__ uint32_t i8x2_f16(uint32_t biased, uint32_t sel)
    {
        const uint32_t m = __byte_perm(biased, 0x64646464u, sel);
        const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&m), __half2half2(__ushort_as_half(0x6480u)));
        return *reinterpret_cast<const uint32_t*>(&h);
    }

    __device__ __forceinline__ void unpack_strip_f16(
        const uint8_t* stage, const Tables& tb, int lane, int j, uint32_t (&a)[4]) const
    {
        const int8_t* l = CODEBOOK != 0 ? tb.lut : nullptr;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(stage + j * kTileBytes);
        const int g = lane >> 2, t = lane & 3;
        const uint32_t c0 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, g * 8 + 2 * t, l) ^ 0x80808080u;
        const uint32_t c1 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(tile_u32, (g + 8) * 8 + 2 * t, l) ^ 0x80808080u;
        a[0] = i8x2_f16(c0, 0x5140u);
        a[1] = i8x2_f16(c1, 0x5140u);
        a[2] = i8x2_f16(c0, 0x5342u);
        a[3] = i8x2_f16(c1, 0x5342u);
    }

    // Direct warp-local finish for 2 adjacent columns when no cross-warp output Hadamard is needed.
    static constexpr bool kDirectWarpFinish = !OUT_HAD;
    __device__ __forceinline__ void finish2(float& v0, float& v1, int col) const
    {
        const __half2 s01 = __ldg(reinterpret_cast<const __half2*>(w_scale + col));
        v0 *= __low2float(s01);
        v1 *= __high2float(s01);
    }

    // A row's columns col..col+3 of a finished tile, lane the tile's quarter-column index.
    __device__ __forceinline__ void finish4(float& v0, float& v1, float& v2, float& v3, int col, int lane) const
    {
        if constexpr (OUT_HAD) trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
        const __half2 s01 = __ldg(reinterpret_cast<const __half2*>(w_scale + col));
        const __half2 s23 = __ldg(reinterpret_cast<const __half2*>(w_scale + col) + 1);
        v0 *= __low2float(s01);
        v1 *= __high2float(s01);
        v2 *= __low2float(s23);
        v3 *= __high2float(s23);
    }

    // Where the ring units of these weights lie (ring::next_heads).
    static ring::HeadsLayout heads_layout(const uint8_t* w, int /*N*/, int K)
    {
        const int64_t strip_bytes = static_cast<int64_t>(K) * R_BITS;
        return ring::HeadsLayout{w, 8 * strip_bytes, kStripStepBytes, strip_bytes, 8, R_BITS};
    }
};

static_assert(WeightLoader<ArbiTrellisWeightLoader<6, 2>>);
static_assert(DecodeWeightLoader<ArbiTrellisWeightLoader<6, 2>>);
static_assert(DecodeWeightLoader<ArbiTrellisWeightLoader<8, 0, true>>);
static_assert(DecodeWeightLoader<ArbiTrellisWeightLoader<12, 1>>);

}  // namespace arbi::streamk
