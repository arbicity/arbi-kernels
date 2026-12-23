// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Short-prefill dense trellis INT8 m16n8k32 kernels (M = 32..512):
//   - Arm A: Non-transposed TILE_M=128, TILE_N=128, TILE_K=64 (supports both ROW_SCALE and BLOCK_SCALE=128)
//   - Arm B: Transposed m16n8k32 (MMA-M=16 output cols N, MMA-N=8 tokens M, MMA-K=32),
//            TILE_M in {32, 64}, TILE_N=128, TILE_K=64 (zero sB SMEM, direct register decode,
//            supports both ROW_SCALE and BLOCK_SCALE=128, DP and Stream-K).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "common/arbi_alu_pipe.cuh"
#include "_streamk_out_store.cuh"
#include "_streamk_trellis_zerodrain.cuh"

namespace arbi::streamk::short_prefill {

using namespace trellis_detail;

namespace detail {

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16_pred_u32(uint32_t smem_addr, const void* gmem_ptr, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
    (void)smem_addr; (void)gmem_ptr; (void)pred;
#endif
}

__device__ __forceinline__ void st_shared_u4(uint32_t smem_addr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3)
{
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(smem_addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t smem_addr)
{
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_addr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&dst)[4], uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&dst)[2], uint32_t addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(dst[0]), "=r"(dst[1])
        : "r"(addr));
}

// Shared DP / Stream-K tile iterator (GROUP_M=8 swizzled tile rasterization).
template <int TILE_M, bool STREAMK>
struct ShortPrefillTileIter {
    static constexpr int TILE_N = 128;
    static constexpr int GROUP_M = 8;

    static __device__ __forceinline__ bool init(int* s_sk, int tid, int total_work)
    {
        if constexpr (STREAMK) {
            if (tid == 0) {
                const int cid = static_cast<int>(blockIdx.x);
                const int nctas = static_cast<int>(gridDim.x);
                s_sk[0] = static_cast<int>((static_cast<int64_t>(cid) * total_work) / nctas);
                s_sk[1] = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / nctas);
            }
            __syncthreads();
            return s_sk[0] < s_sk[1];
        }
        return true;
    }

    static __device__ __forceinline__ bool next(
        int* s_sk, int tid, int grid_m, int grid_n, int k_tiles,
        int& row0, int& bn, int& k_start, int& k_end)
    {
        if constexpr (STREAMK) {
            if (s_sk[0] >= s_sk[1]) return false;
            if (tid == 0) {
                const int cur = s_sk[0];
                const int tile_id = cur / k_tiles;
                const int ks0 = cur - tile_id * k_tiles;
                const int kcnt = min(k_tiles - ks0, s_sk[1] - cur);
                const int num_in_group = GROUP_M * grid_n;
                const int group_id = tile_id / num_in_group;
                const int first_m = group_id * GROUP_M;
                const int gsm = min(grid_m - first_m, GROUP_M);
                const int rem = tile_id - group_id * num_in_group;
                s_sk[2] = tile_id;
                s_sk[3] = ks0;
                s_sk[4] = ks0 + kcnt;
                s_sk[5] = (first_m + (rem % gsm)) * TILE_M;
                s_sk[6] = (rem / gsm) * TILE_N;
            }
            __syncthreads();
            k_start = s_sk[3];
            k_end = s_sk[4];
            row0 = s_sk[5];
            bn = s_sk[6];
        } else {
            const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
            const int num_in_group = GROUP_M * grid_n;
            const int group_id = lin / num_in_group;
            const int first_m = group_id * GROUP_M;
            const int gsm = min(grid_m - first_m, GROUP_M);
            const int rem = lin - group_id * num_in_group;
            row0 = (first_m + (rem % gsm)) * TILE_M;
            bn = (rem / gsm) * TILE_N;
            k_start = 0;
            k_end = k_tiles;
        }
        return true;
    }

    static __device__ __forceinline__ bool advance(int* s_sk, int tid, int k_end, int k_tiles)
    {
        if constexpr (!STREAMK) {
            return false;
        } else {
            __syncthreads();
            if (tid == 0) s_sk[0] = k_end + s_sk[2] * k_tiles;
            __syncthreads();
            return true;
        }
    }
};

// Shared 2-stage cp.async stage-advance + RowDecoder pipeline for TILE_K=64 Trellis short-prefill.
// Hoists all per-tile A/W global pointers and 32-bit SMEM addresses outside the K-loop, using
// arbi::alu::alu_add / alu_xor so K-loop stage indexing stays off the FMA/TC pipe across R=6..10.
template <int TILE_M, int R_BITS, int CODEBOOK>
struct ShortPrefillStagePipe {
    static constexpr int TILE_N = 128;
    static constexpr int TILE_K = 64;
    static constexpr int STAGES = 2;
    static constexpr int kTileBytes = 16 * R_BITS;
    static constexpr int kTileInt4 = R_BITS;
    static constexpr int A_STAGE_BYTES = TILE_M * TILE_K;
    static constexpr int W_STAGE_BYTES = 8 * 4 * kTileBytes;
    static constexpr int B_STAGE_BYTES = TILE_N * TILE_K;
    static constexpr int A_LOAD_ITERS = (TILE_M == 128) ? 2 : 1;

    const int8_t* a_src;
    uint32_t a_row64_bytes;
    uint32_t sA_dst_u;
    bool a_pred0;
    bool a_pred1;

    const uint8_t* w_src;
    uint32_t sW_dst_u;
    bool w_in;

    __device__ __forceinline__ void init_tile(
        int8_t* sA_base, uint8_t* sW_base,
        const int8_t* __restrict__ A, const uint8_t* __restrict__ w_main,
        int tid, int row0, int bn, int k_start, int M, int K, int nt_total, int kt16_total)
    {
        const uint32_t sA_u = smem_u32(sA_base);
        const int64_t k_off = static_cast<int64_t>(k_start) << 6;
        const int r0 = tid >> 2;
        const int c16 = (tid & 3) << 4;
        const int gr0 = row0 + r0;
        a_pred0 = (TILE_M != 32 || tid < 128) && (gr0 < M);
        a_src = A + static_cast<int64_t>(a_pred0 ? gr0 : 0) * K + k_off + c16;
        sA_dst_u = sA_u + static_cast<uint32_t>(r0 * TILE_K + (c16 ^ ((r0 & 3) << 4)));
        if constexpr (TILE_M == 128) {
            a_pred1 = (gr0 + 64) < M;
            a_row64_bytes = arbi::alu::alu_shl<6>(static_cast<uint32_t>(K));
        } else {
            a_pred1 = false;
            a_row64_bytes = 0u;
        }

        const int dec_tile = tid >> 3;
        const int dec_sub = tid & 7;
        const int dec_ns = dec_tile >> 2;
        const int dec_ks = dec_tile & 3;
        const int gn_t = (bn >> 4) + dec_ns;
        w_in = gn_t < nt_total;
        w_src = w_main
            + (static_cast<int64_t>(w_in ? gn_t : 0) * kt16_total + (k_start << 2) + dec_ks) * kTileBytes
            + dec_sub * 16;
        sW_dst_u = smem_u32(sW_base) + static_cast<uint32_t>(dec_tile * kTileBytes + (dec_sub << 4));
    }

    __device__ __forceinline__ void issue_and_advance(uint32_t a_st_off, uint32_t w_st_off, int tid)
    {
        using namespace arbi::alu;
        if constexpr (TILE_M == 32) {
            if (tid < 128) {
                cp_async_16_pred_u32(alu_add(sA_dst_u, a_st_off), a_src, a_pred0);
                a_src += TILE_K;
            }
        } else {
            const uint32_t dst0 = alu_add(sA_dst_u, a_st_off);
            cp_async_16_pred_u32(dst0, a_src, a_pred0);
            if constexpr (TILE_M == 128) {
                // gr0 + 64 < M implies gr0 < M (a_pred0 is true), so a_src + 64*K is valid whenever a_pred1 is true.
                cp_async_16_pred_u32(dst0 + 4096u, a_pred1 ? (a_src + a_row64_bytes) : a_src, a_pred1);
            }
            a_src += TILE_K;
        }

        const int dec_sub = tid & 7;
        if (dec_sub < kTileInt4) {
            cp_async_16_pred_u32(alu_add(sW_dst_u, w_st_off), w_src, w_in);
        }
        if constexpr (kTileInt4 > 8) {
            if (dec_sub + 8 < kTileInt4) {
                cp_async_16_pred_u32(alu_add(sW_dst_u + 128u, w_st_off), w_src + 128, w_in);
            }
        }
        w_src += 4 * kTileBytes;
        trellis_detail::cp_async_commit_g();
    }
};

// Precomputed RowDecoder helper for Arm A (TILE_M=128): decodes two 16-weight rows per thread
// from sW[stage] into sB[stage] with zero per-iteration row*8*R_BITS IMADs across R=6..10.
template <int R_BITS, int CODEBOOK>
struct SmemRowPairDecoder {
    static constexpr int TILE_K = 64;
    static constexpr int kTileBytes = 16 * R_BITS;

    int32_t sW_r0_off;
    uint32_t row_shift;
    uint32_t sB_o0_u;
    bool r0_is0;
    bool r1_last_in;

    __device__ __forceinline__ void init(int8_t* sB_base, int tid)
    {
        const int dec_tile = tid >> 3;
        const int dec_sub = tid & 7;
        const int dec_ns = dec_tile >> 2;
        const int dec_ks = dec_tile & 3;
        const int dec_r0 = dec_ns * 16 + dec_sub;
        const int dec_c0 = (dec_ks * 16) ^ ((dec_r0 & 3) << 4);
        // dec_r1 = dec_r0 + 8 shares (r & 3), so dec_c1 == dec_c0 and sB_o1_u == sB_o0_u + 512u.
        sB_o0_u = smem_u32(sB_base) + static_cast<uint32_t>(dec_r0 * TILE_K + dec_c0);

        r0_is0 = (dec_sub == 0);
        row_shift = 0u;
        r1_last_in = true;
        if constexpr (R_BITS == 8) {
            sW_r0_off = dec_tile * kTileBytes + dec_sub * 8;
        } else {
            using WRow = typename trellis_detail::RowDecoder<R_BITS, CODEBOOK>::WindowRow;
            constexpr int kLead = WRow::kLead;
            constexpr int kWords = WRow::kWords;
            const int r0_bit = dec_sub * 8 * R_BITS - kLead;
            const int r0_w = r0_bit >> 5;
            sW_r0_off = dec_tile * kTileBytes + r0_w * 4;
            row_shift = static_cast<uint32_t>(r0_bit) & 31u;
            r1_last_in = (r0_w + 2 * R_BITS + kWords) < 4 * R_BITS;
        }
    }

    __device__ __forceinline__ void decode_stage(
        const uint8_t* sW_base, uint32_t w_st_off, uint32_t b_st_off, const int8_t* lut) const
    {
        using namespace arbi::alu;
        const uint8_t* p0 = sW_base + sW_r0_off + w_st_off;
        const trellis_detail::RowDecoder<R_BITS, CODEBOOK> r0(
            reinterpret_cast<const uint32_t*>(p0), row_shift, r0_is0, trellis_detail::SmemRow0{});
        const trellis_detail::RowDecoder<R_BITS, CODEBOOK> r1(
            reinterpret_cast<const uint32_t*>(p0 + 8 * R_BITS), row_shift, r1_last_in, trellis_detail::SmemRow1{});
        const uint32_t sB_dst0 = alu_add(sB_o0_u, b_st_off);
        st_shared_u4(
            sB_dst0,
            r0.template quarter<0>(lut), r0.template quarter<1>(lut),
            r0.template quarter<2>(lut), r0.template quarter<3>(lut));
        st_shared_u4(
            sB_dst0 + 512u,
            r1.template quarter<0>(lut), r1.template quarter<1>(lut),
            r1.template quarter<2>(lut), r1.template quarter<3>(lut));
    }
};

// Precomputed pair-window decoder for Arm B (transposed direct register decode):
// step_a = g*8 + t*2 and step_b = (g+8)*8 + t*2 = step_a + 64 sit 64*R_BITS bits (= 8*R_BITS bytes) apart,
// so they share shift0, shift1, and same_w, and step_b never wraps below word 0.
template <int R_BITS, int CODEBOOK>
struct HoistedPairPairDecoder {
    static constexpr int kTileBytes = 16 * R_BITS;
    static constexpr int kWindow = trellis_detail::state_bits<CODEBOOK>();
    static constexpr bool kRing = trellis_detail::kCbRing<CODEBOOK>;
    static constexpr uint32_t kMask = (1u << kWindow) - 1u;
    static constexpr bool kSplitSecond = (R_BITS != 8) && (R_BITS + kWindow > 32);

    uint32_t lo_a_u, hi_a_u;
    uint32_t lo_b_u, hi_b_u;
    uint32_t hi1_a_u, hi1_b_u;
    uint32_t shift0, shift1;
    bool lo_a_zero;
    bool same_w;

    __device__ __forceinline__ void init(const uint8_t* sW_base, int warp, int step_a)
    {
        const uint32_t tile_base_u = smem_u32(sW_base) + static_cast<uint32_t>(warp * 4 * kTileBytes);
        if constexpr (R_BITS == 8) {
            const int wa = step_a >> 2;
            const int pa = (wa > 0) ? (wa - 1) : (kRing ? 31 : 0);
            lo_a_zero = (wa == 0) && !kRing;
            lo_a_u = tile_base_u + static_cast<uint32_t>(pa * 4);
            hi_a_u = tile_base_u + static_cast<uint32_t>(wa * 4);
            // step_b = step_a + 64 => wb = wa + 16 >= 16, pb = wa + 15.
            lo_b_u = hi_a_u + 60u;
            hi_b_u = hi_a_u + 64u;
            hi1_a_u = hi1_b_u = 0u;
            shift0 = static_cast<uint32_t>(16 + ((step_a & 2) << 3));
            shift1 = 0u;
            same_w = true;
        } else {
            const int bit_a = (step_a + 1) * R_BITS - kWindow;
            const int wa = bit_a >> 5;
            const int wb = wa + 2 * R_BITS;  // (step_b + 1)*R - W = bit_a + 64*R
            shift0 = static_cast<uint32_t>(bit_a) & 31u;
            lo_a_zero = (wa < 0) && !kRing;
            const int lo_a_idx = (wa < 0) ? (kRing ? wa + 4 * R_BITS : 0) : wa;
            const int hi_a_idx = min(wa + 1, 4 * R_BITS - 1);
            const int hi_b_idx = min(wb + 1, 4 * R_BITS - 1);
            lo_a_u = tile_base_u + static_cast<uint32_t>(lo_a_idx * 4);
            hi_a_u = tile_base_u + static_cast<uint32_t>(hi_a_idx * 4);
            lo_b_u = tile_base_u + static_cast<uint32_t>(wb * 4);
            hi_b_u = tile_base_u + static_cast<uint32_t>(hi_b_idx * 4);
            if constexpr (kSplitSecond) {
                const int bit1_a = bit_a + R_BITS;
                const int w1_a = bit1_a >> 5;
                const int w1_b = w1_a + 2 * R_BITS;
                shift1 = static_cast<uint32_t>(bit1_a) & 31u;
                same_w = (w1_a == wa);
                hi1_a_u = tile_base_u + static_cast<uint32_t>(min(w1_a + 1, 4 * R_BITS - 1) * 4);
                hi1_b_u = tile_base_u + static_cast<uint32_t>(min(w1_b + 1, 4 * R_BITS - 1) * 4);
            } else {
                hi1_a_u = hi1_b_u = 0u;
                shift1 = 0u;
                same_w = true;
            }
        }
    }

    template <int TILE_IN_WARP, bool IS_B>
    __device__ __forceinline__ uint32_t decode(uint32_t w_st_off, const int8_t* lut) const
    {
        using namespace arbi::alu;
        constexpr uint32_t kOff = static_cast<uint32_t>(TILE_IN_WARP * kTileBytes);
        const uint32_t lo_u = IS_B ? lo_b_u : lo_a_u;
        const uint32_t hi_u = IS_B ? hi_b_u : hi_a_u;
        const uint32_t lo = (!IS_B && lo_a_zero) ? 0u : ld_shared_u32(alu_add(lo_u, w_st_off) + kOff);
        const uint32_t hi = ld_shared_u32(alu_add(hi_u, w_st_off) + kOff);
        if constexpr (R_BITS == 8) {
            const uint32_t x = __funnelshift_rc(lo, hi, shift0);
            if constexpr (trellis_detail::kCbWide<CODEBOOK> && kWindow < 24) {
                return trellis_detail::decode_x24_i8x4<CODEBOOK>(x, lut);
            } else if constexpr (trellis_detail::kCbWide<CODEBOOK>) {
                return trellis_detail::decode_2states_i8x4<CODEBOOK>(x & 0xFFFFFFu, x >> 8, lut);
            } else {
                return trellis_detail::decode_2states_i8x4<CODEBOOK>((x >> 8) & 0xFFFFu, x >> 16, lut);
            }
        } else {
            const uint32_t x = __funnelshift_r(lo, hi, shift0);
            const uint32_t s0 = x & kMask;
            uint32_t s1;
            if constexpr (!kSplitSecond) {
                s1 = (x >> R_BITS) & kMask;
            } else {
                const uint32_t lo1 = same_w ? lo : hi;
                const uint32_t hi1_u = IS_B ? hi1_b_u : hi1_a_u;
                const uint32_t hi1 = same_w ? hi : ld_shared_u32(alu_add(hi1_u, w_st_off) + kOff);
                s1 = __funnelshift_r(lo1, hi1, shift1) & kMask;
            }
            return trellis_detail::decode_2states_i8x4<CODEBOOK>(s0, s1, lut);
        }
    }
};

// Shared Stream-K self-zeroing partial drain (last-arriving CTA sums/scales/H128s and zeroes slot).
template <int TILE_M, bool DUAL_HAD, bool BLOCK_SCALE, class OutT, class AccT>
__device__ __forceinline__ void streamk_drain_and_zero(
    int* s_sk, AccT* p_slot, int* __restrict__ tile_done,
    const float* __restrict__ a_scale, const half* __restrict__ w_scale,
    OutT* __restrict__ C,
    int slot, int k_start, int k_end, int k_tiles,
    int row0, int bn, int M, int N, int tid, int warp, int lane)
{
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int kcnt = k_end - k_start;
        const int prev = atomicAdd(&tile_done[slot], kcnt);
        s_sk[7] = (prev + kcnt == k_tiles) ? 1 : 0;
    }
    __syncthreads();
    if (!s_sk[7]) return;

    __threadfence();
    auto to_f = [](AccT v, float s) -> float {
        if constexpr (BLOCK_SCALE) return v;
        else return __fmul_rn(static_cast<float>(v), s);
    };

    if constexpr (!DUAL_HAD) {
        for (int idx = tid; idx < (TILE_M * 128) / 2; idx += 256) {
            const int elem = idx * 2;
            const int lr = elem >> 7;
            const int lc = elem & 127;
            const int gr = row0 + lr;
            const int gc = bn + lc;
            const AccT v0 = p_slot[elem];
            const AccT v1 = p_slot[elem + 1];
            p_slot[elem] = AccT(0);
            p_slot[elem + 1] = AccT(0);
            if (gr < M && gc + 1 < N) {
                const float as = BLOCK_SCALE ? 1.0f : a_scale[gr];
                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr) * N + gc) =
                    out_pack2<OutT>(to_f(v0, as) * __half2float(w_scale[gc]),
                                    to_f(v1, as) * __half2float(w_scale[gc + 1]));
            }
        }
    } else {
        for (int lr = warp; lr < TILE_M; lr += 8) {
            const int gr = row0 + lr;
            int4* row_p = reinterpret_cast<int4*>(p_slot + lr * 128) + lane;
            const int4 fv = *row_p;
            *row_p = make_int4(0, 0, 0, 0);
            if (gr < M) {
                float v0, v1, v2, v3;
                if constexpr (BLOCK_SCALE) {
                    v0 = __int_as_float(fv.x); v1 = __int_as_float(fv.y);
                    v2 = __int_as_float(fv.z); v3 = __int_as_float(fv.w);
                } else {
                    const float sc = a_scale[gr];
                    v0 = __fmul_rn(static_cast<float>(fv.x), sc);
                    v1 = __fmul_rn(static_cast<float>(fv.y), sc);
                    v2 = __fmul_rn(static_cast<float>(fv.z), sc);
                    v3 = __fmul_rn(static_cast<float>(fv.w), sc);
                }
                trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                const int col = bn + (lane << 2);
                if (col + 3 < N) {
                    trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                    out_store4(C + static_cast<int64_t>(gr) * N + col, v0, v1, v2, v3);
                }
            }
        }
    }
    if (tid == 0) tile_done[slot] = 0;
}

}  // namespace detail

// ============================================================================
// Arm A: Non-transposed TILE_M == 128, TILE_N=128, TILE_K=64
// Supports both ROW_SCALE (BLOCK_SCALE=false) and G=128 BLOCK_SCALE (BLOCK_SCALE=true),
// both DP (STREAMK=false) and Stream-K (STREAMK=true).
// ============================================================================
template <int TILE_M, int R_BITS>
constexpr int nt_smem_bytes()
{
    constexpr int A_STAGE_BYTES = TILE_M * 64;
    constexpr int W_STAGE_BYTES = 8 * 4 * 16 * R_BITS;
    constexpr int B_STAGE_BYTES = 128 * 64;
    constexpr int pipe = 2 * (A_STAGE_BYTES + W_STAGE_BYTES + B_STAGE_BYTES);
    // Epilogue DUAL_HAD uses at most 64 * 132 * 4 = 33,792 B (TILE_M=128 runs two 64-row halves).
    constexpr int epi = (TILE_M < 64 ? TILE_M : 64) * 132 * 4;
    return pipe > epi ? pipe : epi;
}

template <int TILE_M, int R_BITS, bool DUAL_HAD, bool STREAMK, bool BLOCK_SCALE, int CODEBOOK, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 2)
void trellis_gemm_nt_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // [M] or [K/128, a_scale_stride]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    float* __restrict__ partials_f32,    // [num_ctas, TILE_M, 128] self-zeroing
    int* __restrict__ tile_done,         // [num_ctas] self-zeroing
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int total_work,
    int a_scale_stride)
{
    static_assert(TILE_M == 128, "Arm A non-transposed short-prefill uses TILE_M == 128");
    using namespace arbi::alu;
    using StagePipe = detail::ShortPrefillStagePipe<TILE_M, R_BITS, CODEBOOK>;
    using TileIter = detail::ShortPrefillTileIter<TILE_M, STREAMK>;

    constexpr int TILE_K = StagePipe::TILE_K;
    constexpr int STAGES = StagePipe::STAGES;
    constexpr int A_STAGE_BYTES = StagePipe::A_STAGE_BYTES;
    constexpr int W_STAGE_BYTES = StagePipe::W_STAGE_BYTES;
    constexpr int B_STAGE_BYTES = StagePipe::B_STAGE_BYTES;
    constexpr int M_ITERS = TILE_M / 32;  // 4 for TILE_M=128
    constexpr int N_ITERS = 4;
    constexpr int HALF_M = TILE_M / 2;    // 64 for TILE_M=128

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + STAGES * A_STAGE_BYTES);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + STAGES * (A_STAGE_BYTES + W_STAGE_BYTES));
    __shared__ int s_sk[8];
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;       // 0..1
    const int wn = warp & 3;        // 0..3
    const int g = lane >> 2;        // 0..7
    const int t = lane & 3;         // 0..3
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int k_tiles = K >> 6;
    const int8_t* lut = (CODEBOOK != 0) ? sGaussLut : nullptr;

    if (!TileIter::init(s_sk, tid, total_work)) return;

    while (true) {
        int row0, bn, k_start, k_end;
        if (!TileIter::next(s_sk, tid, grid_m, grid_n, k_tiles, row0, bn, k_start, k_end)) break;

        // Keep ldmatrix offsets and RowDecoder scoped to the K-loop so they do not stay live across the epilogue.
        const uint32_t sA_u = detail::smem_u32(sA_base);
        const uint32_t sB_u = detail::smem_u32(sB_base);
        const int lm_row0 = wm * HALF_M + (lane & 15);
        const uint32_t sA_ld0_off = static_cast<uint32_t>(lm_row0 * TILE_K + (((lane >> 4) << 4) ^ ((lm_row0 & 3) << 4)));
        const int bm_row0 = wn * 32 + (lane & 7);
        const uint32_t sB_ld0_off = static_cast<uint32_t>(bm_row0 * TILE_K + ((((lane >> 3) & 1) << 4) ^ ((bm_row0 & 3) << 4)));

        detail::SmemRowPairDecoder<R_BITS, CODEBOOK> row_dec;
        row_dec.init(sB_base, tid);

        StagePipe pipe;
        pipe.init_tile(sA_base, sW_base, A, w_main, tid, row0, bn, k_start, M, K, nt_total, kt16_total);
        pipe.issue_and_advance(0u, 0u, tid);
        trellis_detail::cp_async_wait_g<0>();
        __syncthreads();
        row_dec.decode_stage(sW_base, 0u, 0u, lut);
        __syncthreads();

        using AccT = std::conditional_t<BLOCK_SCALE, float, int>;
        AccT acc[M_ITERS][N_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mi][ni][r] = AccT(0);

        // A_STAGE_BYTES == B_STAGE_BYTES == 8192 for TILE_M == 128, so A and B share one stage offset reg.
        static_assert(A_STAGE_BYTES == B_STAGE_BYTES, "TILE_M=128 A and B stages share stride");
        uint32_t ab_st_off = 0u;
        uint32_t w_st_off = 0u;

        // Hoisted BLOCK_SCALE base pointer (advanced by a_scale_stride every 2 K=64 steps).
        const float* s_blk_cur = nullptr;
        const uint32_t s_blk_stride_b = alu_shl<2>(static_cast<uint32_t>(a_scale_stride));
        if constexpr (BLOCK_SCALE) {
            s_blk_cur = a_scale + static_cast<int64_t>(k_start >> 1) * a_scale_stride + row0 + wm * HALF_M + g;
        }

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t ab_ns_off = alu_xor(ab_st_off, static_cast<uint32_t>(A_STAGE_BYTES));
            const uint32_t w_ns_off = alu_xor(w_st_off, static_cast<uint32_t>(W_STAGE_BYTES));
            if (kt + 1 < k_end) pipe.issue_and_advance(ab_ns_off, w_ns_off, tid);

            const uint32_t sA_cur0 = alu_add(sA_u, alu_or(sA_ld0_off, ab_st_off));
            const uint32_t sB_cur0 = alu_add(sB_u, alu_or(sB_ld0_off, ab_st_off));

            if constexpr (!BLOCK_SCALE) {
                uint32_t a_frag[2][4];
                uint32_t b_frag[N_ITERS][2];

                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni)
                    detail::ldmatrix_x2(b_frag[ni], sB_cur0 + static_cast<uint32_t>(ni * 512));
                detail::ldmatrix_x4(a_frag[0], sA_cur0);
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int ca = mi & 1;
                    if (mi + 1 < M_ITERS)
                        detail::ldmatrix_x4(a_frag[ca ^ 1], sA_cur0 + static_cast<uint32_t>((mi + 1) * 1024));
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        trellis_detail::mma_m16n8k32_s8(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_frag[ca][0], a_frag[ca][1], a_frag[ca][2], a_frag[ca][3],
                            b_frag[ni][0], b_frag[ni][1],
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }

                if (kt + 1 < k_end) {
                    trellis_detail::cp_async_wait_g<0>();
                    __syncwarp();
                    row_dec.decode_stage(sW_base, w_ns_off, ab_ns_off, lut);
                }

                const uint32_t sA_cur1 = alu_add(sA_u, alu_or(alu_xor(sA_ld0_off, 32u), ab_st_off));
                const uint32_t sB_cur1 = alu_add(sB_u, alu_or(alu_xor(sB_ld0_off, 32u), ab_st_off));
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni)
                    detail::ldmatrix_x2(b_frag[ni], sB_cur1 + static_cast<uint32_t>(ni * 512));
                detail::ldmatrix_x4(a_frag[0], sA_cur1);
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int ca = mi & 1;
                    if (mi + 1 < M_ITERS)
                        detail::ldmatrix_x4(a_frag[ca ^ 1], sA_cur1 + static_cast<uint32_t>((mi + 1) * 1024));
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        trellis_detail::mma_m16n8k32_s8(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_frag[ca][0], a_frag[ca][1], a_frag[ca][2], a_frag[ca][3],
                            b_frag[ni][0], b_frag[ni][1],
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            } else {
                // BLOCK_SCALE (G=128): scale is constant over both ks=0 and ks=1 of this K=64 step.
                // Hoist b0[4][2] and stream b1[2] per ni so total regs fit <= 128 with 0 extra spills on sm_89 & sm_120a.
                const int gr_base = row0 + wm * HALF_M + g;
                uint32_t b0[N_ITERS][2];
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    detail::ldmatrix_x2(b0[ni], sB_cur0 + static_cast<uint32_t>(ni * 512));
                }
                const uint32_t sA_cur1 = alu_add(sA_u, alu_or(alu_xor(sA_ld0_off, 32u), ab_st_off));
                const uint32_t sB_cur1 = alu_add(sB_u, alu_or(alu_xor(sB_ld0_off, 32u), ab_st_off));
                constexpr int MID_M = M_ITERS / 2;
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int gr0 = gr_base + mi * 16;
                    const int gr1 = gr0 + 8;
                    const float s_lo = gr0 < M ? __ldg(s_blk_cur + mi * 16) : 0.0f;
                    const float s_hi = gr1 < M ? __ldg(s_blk_cur + mi * 16 + 8) : 0.0f;
                    uint32_t a0[4], a1[4];
                    detail::ldmatrix_x4(a0, sA_cur0 + static_cast<uint32_t>(mi * 1024));
                    detail::ldmatrix_x4(a1, sA_cur1 + static_cast<uint32_t>(mi * 1024));
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        uint32_t b1[2];
                        detail::ldmatrix_x2(b1, sB_cur1 + static_cast<uint32_t>(ni * 512));
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        trellis_detail::mma_m16n8k32_s8(t0, t1, t2, t3, a0[0], a0[1], a0[2], a0[3], b0[ni][0], b0[ni][1], t0, t1, t2, t3);
                        trellis_detail::mma_m16n8k32_s8(t0, t1, t2, t3, a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], t0, t1, t2, t3);
                        acc[mi][ni][0] = fmaf(static_cast<float>(t0), s_lo, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(static_cast<float>(t1), s_lo, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(static_cast<float>(t2), s_hi, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(static_cast<float>(t3), s_hi, acc[mi][ni][3]);
                    }
                    if (mi + 1 == MID_M && kt + 1 < k_end) {
                        trellis_detail::cp_async_wait_g<0>();
                        __syncwarp();
                        row_dec.decode_stage(sW_base, w_ns_off, ab_ns_off, lut);
                    }
                }
                if (kt & 1) {
                    s_blk_cur = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(s_blk_cur) + s_blk_stride_b);
                }
            }
            ab_st_off = ab_ns_off;
            w_st_off = w_ns_off;
            __syncthreads();
        }

        // Epilogue
        auto to_f = [](AccT v, float s) -> float {
            if constexpr (BLOCK_SCALE) return v;
            else return __fmul_rn(static_cast<float>(v), s);
        };

        const bool is_full = (!STREAMK) || (k_start == 0 && k_end == k_tiles);
        if (is_full) {
            if constexpr (!DUAL_HAD) {
                float ws0[N_ITERS], ws1[N_ITERS];
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int col0 = bn + wn * 32 + ni * 8 + (t << 1);
                    ws0[ni] = (col0 < N) ? __half2float(w_scale[col0]) : 0.0f;
                    ws1[ni] = (col0 + 1 < N) ? __half2float(w_scale[col0 + 1]) : 0.0f;
                }
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int gr0 = row0 + wm * HALF_M + mi * 16 + g;
                    const int gr1 = gr0 + 8;
                    const float as0 = (!BLOCK_SCALE && gr0 < M) ? a_scale[gr0] : 1.0f;
                    const float as1 = (!BLOCK_SCALE && gr1 < M) ? a_scale[gr1] : 1.0f;
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        const int col0 = bn + wn * 32 + ni * 8 + (t << 1);
                        if (col0 + 1 < N) {
                            if (gr0 < M) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr0) * N + col0) =
                                    out_pack2<OutT>(to_f(acc[mi][ni][0], as0) * ws0[ni],
                                                    to_f(acc[mi][ni][1], as0) * ws1[ni]);
                            }
                            if (gr1 < M) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr1) * N + col0) =
                                    out_pack2<OutT>(to_f(acc[mi][ni][2], as1) * ws0[ni],
                                                    to_f(acc[mi][ni][3], as1) * ws1[ni]);
                            }
                        }
                    }
                }
            } else {
                constexpr int OUT_STRIDE = 132;
                float* sOut = reinterpret_cast<float*>(smem_raw);
                constexpr int PASSES = 2;
                #pragma unroll
                for (int pass = 0; pass < PASSES; ++pass) {
                    if (wm == pass) {
                        #pragma unroll
                        for (int mi = 0; mi < M_ITERS; ++mi) {
                            const int lr0 = mi * 16 + g;
                            const int lr1 = lr0 + 8;
                            const int gr0 = row0 + pass * 64 + lr0;
                            const int gr1 = gr0 + 8;
                            const float as0 = (!BLOCK_SCALE && gr0 < M) ? a_scale[gr0] : 0.0f;
                            const float as1 = (!BLOCK_SCALE && gr1 < M) ? a_scale[gr1] : 0.0f;
                            #pragma unroll
                            for (int ni = 0; ni < N_ITERS; ++ni) {
                                const int lc = wn * 32 + ni * 8 + (t << 1);
                                sOut[lr0 * OUT_STRIDE + lc]     = to_f(acc[mi][ni][0], as0);
                                sOut[lr0 * OUT_STRIDE + lc + 1] = to_f(acc[mi][ni][1], as0);
                                sOut[lr1 * OUT_STRIDE + lc]     = to_f(acc[mi][ni][2], as1);
                                sOut[lr1 * OUT_STRIDE + lc + 1] = to_f(acc[mi][ni][3], as1);
                            }
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r_it = 0; r_it < 8; ++r_it) {
                        const int lr = r_it * 8 + warp;
                        const int gr = row0 + pass * 64 + lr;
                        if (gr < M) {
                            const float4 fv = *reinterpret_cast<const float4*>(sOut + lr * OUT_STRIDE + (lane << 2));
                            float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                            const int col = bn + (lane << 2);
                            if (col + 3 < N) {
                                trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                                out_store4(C + static_cast<int64_t>(gr) * N + col, v0, v1, v2, v3);
                            }
                        }
                    }
                    if (pass + 1 < PASSES) __syncthreads();
                }
            }
        } else if constexpr (STREAMK) {
            const int64_t w_start = static_cast<int64_t>(s_sk[2]) * k_tiles;
            const int slot = static_cast<int>(((w_start + 1) * gridDim.x - 1) / total_work);
            AccT* p_slot = reinterpret_cast<AccT*>(partials_f32) + static_cast<int64_t>(slot) * (TILE_M * 128);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                const int lr0 = wm * HALF_M + mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int gr0 = row0 + lr0;
                const int gr1 = row0 + lr1;
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int lc = wn * 32 + ni * 8 + (t << 1);
                    if (gr0 < M) {
                        atomicAdd(&p_slot[lr0 * 128 + lc],     acc[mi][ni][0]);
                        atomicAdd(&p_slot[lr0 * 128 + lc + 1], acc[mi][ni][1]);
                    }
                    if (gr1 < M) {
                        atomicAdd(&p_slot[lr1 * 128 + lc],     acc[mi][ni][2]);
                        atomicAdd(&p_slot[lr1 * 128 + lc + 1], acc[mi][ni][3]);
                    }
                }
            }
            detail::streamk_drain_and_zero<TILE_M, DUAL_HAD, BLOCK_SCALE, OutT, AccT>(
                s_sk, p_slot, tile_done, a_scale, w_scale, C,
                slot, k_start, k_end, k_tiles, row0, bn, M, N, tid, warp, lane);
        }

        if (!TileIter::advance(s_sk, tid, k_end, k_tiles)) break;
    }
}

// ============================================================================
// Arm B: Transposed m16n8k32 INT8 x INT8 -> INT32
//   MMA-M = 16 output weight columns (N, decoded directly into A regs, ZERO sB SMEM!)
//   MMA-N = 8 tokens (M, loaded via ldmatrix.x2 from sA SMEM)
//   MMA-K = 32, TILE_K = 64, STAGES = 2, 8 warps = TILE_N = 128
//   TILE_M in {32, 64}, supports ROW_SCALE & BLOCK_SCALE=128, DP & Stream-K
// ============================================================================
template <int TILE_M, int R_BITS>
constexpr int tr_smem_bytes()
{
    constexpr int A_STAGE_BYTES = TILE_M * 64;
    constexpr int W_STAGE_BYTES = 8 * 4 * 16 * R_BITS;  // 512 * R_BITS
    constexpr int pipe = 2 * (A_STAGE_BYTES + W_STAGE_BYTES);
    // Epilogue DUAL_HAD runs in 32-row chunks -> 32 * 132 * 4 = 16,896 B
    constexpr int epi = 32 * 132 * 4;
    return pipe > epi ? pipe : epi;
}

template <int TILE_M, int R_BITS, bool DUAL_HAD, bool STREAMK, bool BLOCK_SCALE, int CODEBOOK, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, TILE_M == 32 ? 3 : 2)
void trellis_gemm_transposed_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // [M] or [K/128, a_scale_stride]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    float* __restrict__ partials_f32,    // [num_ctas, TILE_M, 128] self-zeroing
    int* __restrict__ tile_done,         // [num_ctas] self-zeroing
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int total_work,
    int a_scale_stride)
{
    static_assert(TILE_M == 32 || TILE_M == 64, "TILE_M must be 32 or 64");
    using namespace arbi::alu;
    using StagePipe = detail::ShortPrefillStagePipe<TILE_M, R_BITS, CODEBOOK>;
    using TileIter = detail::ShortPrefillTileIter<TILE_M, STREAMK>;

    constexpr int TILE_K = StagePipe::TILE_K;
    constexpr int STAGES = StagePipe::STAGES;
    constexpr int A_STAGE_BYTES = StagePipe::A_STAGE_BYTES;
    constexpr int W_STAGE_BYTES = StagePipe::W_STAGE_BYTES;
    constexpr int N_ITERS = TILE_M / 8;  // 4 for TILE_M=32, 8 for TILE_M=64

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + STAGES * A_STAGE_BYTES);
    __shared__ int s_sk[8];
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;  // 0..7 -> 16 output cols per warp
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7 (output col offset within 8)
    const int t = lane & 3;     // 0..3 (k quad / token pair within 8)
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int k_tiles = K >> 6;
    const int8_t* lut = (CODEBOOK != 0) ? sGaussLut : nullptr;

    if (!TileIter::init(s_sk, tid, total_work)) return;

    // Precompute ldmatrix base 32-bit SMEM addresses for ks=0 and ks=1 (zero K-loop IMADs).
    const int tok_row0 = lane & 7;
    const int tok_swz = (tok_row0 & 3) << 4;
    const int tok_c0 = (((lane >> 3) & 1) << 4) ^ tok_swz;
    const int tok_c1 = (32 + (((lane >> 3) & 1) << 4)) ^ tok_swz;
    const uint32_t sA_ld0_u = detail::smem_u32(sA_base) + static_cast<uint32_t>(tok_row0 * TILE_K + tok_c0);
    const uint32_t sA_ld1_u = detail::smem_u32(sA_base) + static_cast<uint32_t>(tok_row0 * TILE_K + tok_c1);

    detail::HoistedPairPairDecoder<R_BITS, CODEBOOK> dec_ab;
    dec_ab.init(sW_base, warp, g * 8 + t * 2);

    while (true) {
        int row0, bn, k_start, k_end;
        if (!TileIter::next(s_sk, tid, grid_m, grid_n, k_tiles, row0, bn, k_start, k_end)) break;

        StagePipe pipe;
        pipe.init_tile(sA_base, sW_base, A, w_main, tid, row0, bn, k_start, M, K, nt_total, kt16_total);

        using AccT = std::conditional_t<BLOCK_SCALE, float, int>;
        AccT acc[N_ITERS][4];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[ni][r] = AccT(0);

        pipe.issue_and_advance(0u, 0u, tid);

        int i_tmp[N_ITERS][4];
        if constexpr (BLOCK_SCALE) {
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                i_tmp[ni][0] = i_tmp[ni][1] = i_tmp[ni][2] = i_tmp[ni][3] = 0;
        }

        uint32_t a_st_off = 0u;
        uint32_t w_st_off = 0u;
        const float* s_blk_cur = nullptr;
        const uint32_t s_blk_stride_b = alu_shl<2>(static_cast<uint32_t>(a_scale_stride));
        if constexpr (BLOCK_SCALE) {
            s_blk_cur = a_scale + static_cast<int64_t>(k_start >> 1) * a_scale_stride + row0 + (t << 1);
        }

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t a_ns_off = alu_xor(a_st_off, static_cast<uint32_t>(A_STAGE_BYTES));
            const uint32_t w_ns_off = alu_xor(w_st_off, static_cast<uint32_t>(W_STAGE_BYTES));
            trellis_detail::cp_async_wait_g<0>();
            __syncthreads();
            if (kt + 1 < k_end) pipe.issue_and_advance(a_ns_off, w_ns_off, tid);

            auto run_ks = [&](uint32_t sA_ld_cur, auto tile0_c, auto tile1_c) {
                constexpr int T0 = decltype(tile0_c)::value;
                constexpr int T1 = decltype(tile1_c)::value;
                uint32_t b_frag[2][2];
                detail::ldmatrix_x2(b_frag[0], sA_ld_cur);

                const uint32_t w0 = dec_ab.template decode<T0, false>(w_st_off, lut);
                const uint32_t w1 = dec_ab.template decode<T0, true>(w_st_off, lut);
                const uint32_t w2 = dec_ab.template decode<T1, false>(w_st_off, lut);
                const uint32_t w3 = dec_ab.template decode<T1, true>(w_st_off, lut);

                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int cb = ni & 1;
                    if (ni + 1 < N_ITERS)
                        detail::ldmatrix_x2(b_frag[cb ^ 1], sA_ld_cur + static_cast<uint32_t>((ni + 1) * 512));
                    if constexpr (BLOCK_SCALE) {
                        trellis_detail::mma_m16n8k32_s8(
                            i_tmp[ni][0], i_tmp[ni][1], i_tmp[ni][2], i_tmp[ni][3],
                            w0, w1, w2, w3,
                            b_frag[cb][0], b_frag[cb][1],
                            i_tmp[ni][0], i_tmp[ni][1], i_tmp[ni][2], i_tmp[ni][3]);
                    } else {
                        trellis_detail::mma_m16n8k32_s8(
                            acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                            w0, w1, w2, w3,
                            b_frag[cb][0], b_frag[cb][1],
                            acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
                    }
                }
            };

            run_ks(alu_add(sA_ld0_u, a_st_off), std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            run_ks(alu_add(sA_ld1_u, a_st_off), std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});

            if constexpr (BLOCK_SCALE) {
                // Fold once per 128-point activation scale block (every 2 K=64 steps, or at segment end).
                if ((kt & 1) == 1 || kt + 1 == k_end) {
                    const int gr_base = row0 + (t << 1);
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        const int gr0 = gr_base + ni * 8;
                        const int gr1 = gr0 + 1;
                        const float sr0 = gr0 < M ? __ldg(s_blk_cur + ni * 8) : 0.0f;
                        const float sr1 = gr1 < M ? __ldg(s_blk_cur + ni * 8 + 1) : 0.0f;
                        acc[ni][0] = fmaf(static_cast<float>(i_tmp[ni][0]), sr0, acc[ni][0]);
                        acc[ni][1] = fmaf(static_cast<float>(i_tmp[ni][1]), sr1, acc[ni][1]);
                        acc[ni][2] = fmaf(static_cast<float>(i_tmp[ni][2]), sr0, acc[ni][2]);
                        acc[ni][3] = fmaf(static_cast<float>(i_tmp[ni][3]), sr1, acc[ni][3]);
                        i_tmp[ni][0] = i_tmp[ni][1] = i_tmp[ni][2] = i_tmp[ni][3] = 0;
                    }
                    s_blk_cur = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(s_blk_cur) + s_blk_stride_b);
                }
            }
            a_st_off = a_ns_off;
            w_st_off = w_ns_off;
        }

        auto to_f = [](AccT v, float s) -> float {
            if constexpr (BLOCK_SCALE) return v;
            else return __fmul_rn(static_cast<float>(v), s);
        };

        const bool is_full = (!STREAMK) || (k_start == 0 && k_end == k_tiles);
        if (is_full) {
            if constexpr (!DUAL_HAD) {
                const int col0 = bn + warp * 16 + g;
                const int col1 = col0 + 8;
                const float ws0 = (col0 < N) ? __half2float(w_scale[col0]) : 0.0f;
                const float ws1 = (col1 < N) ? __half2float(w_scale[col1]) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int gr0 = row0 + ni * 8 + (t << 1);
                    const int gr1 = gr0 + 1;
                    const float as0 = (!BLOCK_SCALE && gr0 < M) ? a_scale[gr0] : 1.0f;
                    const float as1 = (!BLOCK_SCALE && gr1 < M) ? a_scale[gr1] : 1.0f;
                    if (gr0 < M) {
                        if (col0 < N) C[static_cast<int64_t>(gr0) * N + col0] = out_cast<OutT>(to_f(acc[ni][0], as0) * ws0);
                        if (col1 < N) C[static_cast<int64_t>(gr0) * N + col1] = out_cast<OutT>(to_f(acc[ni][2], as0) * ws1);
                    }
                    if (gr1 < M) {
                        if (col0 < N) C[static_cast<int64_t>(gr1) * N + col0] = out_cast<OutT>(to_f(acc[ni][1], as1) * ws0);
                        if (col1 < N) C[static_cast<int64_t>(gr1) * N + col1] = out_cast<OutT>(to_f(acc[ni][3], as1) * ws1);
                    }
                }
            } else {
                // Reuse SMEM in 32-row passes (32 * 132 * 4 = 16,896 B)
                constexpr int OUT_STRIDE = 132;
                constexpr int PASSES = TILE_M / 32;  // 1 for 32, 2 for 64
                float* sOut = reinterpret_cast<float*>(smem_raw);
                const int lc0 = warp * 16 + g;
                const int lc1 = lc0 + 8;
                __syncthreads();
                #pragma unroll
                for (int pass = 0; pass < PASSES; ++pass) {
                    #pragma unroll
                    for (int ni_sub = 0; ni_sub < 4; ++ni_sub) {
                        const int ni = pass * 4 + ni_sub;
                        const int lr0 = ni_sub * 8 + (t << 1);
                        const int lr1 = lr0 + 1;
                        const int gr0 = row0 + pass * 32 + lr0;
                        const int gr1 = gr0 + 1;
                        const float as0 = (!BLOCK_SCALE && gr0 < M) ? a_scale[gr0] : 0.0f;
                        const float as1 = (!BLOCK_SCALE && gr1 < M) ? a_scale[gr1] : 0.0f;
                        sOut[lr0 * OUT_STRIDE + lc0] = to_f(acc[ni][0], as0);
                        sOut[lr1 * OUT_STRIDE + lc0] = to_f(acc[ni][1], as1);
                        sOut[lr0 * OUT_STRIDE + lc1] = to_f(acc[ni][2], as0);
                        sOut[lr1 * OUT_STRIDE + lc1] = to_f(acc[ni][3], as1);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r_it = 0; r_it < 4; ++r_it) {
                        const int lr = r_it * 8 + warp;
                        const int gr = row0 + pass * 32 + lr;
                        if (gr < M) {
                            const float4 fv = *reinterpret_cast<const float4*>(sOut + lr * OUT_STRIDE + (lane << 2));
                            float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                            const int col = bn + (lane << 2);
                            if (col + 3 < N) {
                                trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                                out_store4(C + static_cast<int64_t>(gr) * N + col, v0, v1, v2, v3);
                            }
                        }
                    }
                    if (pass + 1 < PASSES) __syncthreads();
                }
            }
        } else if constexpr (STREAMK) {
            const int64_t w_start = static_cast<int64_t>(s_sk[2]) * k_tiles;
            const int slot = static_cast<int>(((w_start + 1) * gridDim.x - 1) / total_work);
            AccT* p_slot = reinterpret_cast<AccT*>(partials_f32) + static_cast<int64_t>(slot) * (TILE_M * 128);
            const int lc0 = warp * 16 + g;
            const int lc1 = lc0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                const int lr0 = ni * 8 + (t << 1);
                const int lr1 = lr0 + 1;
                const int gr0 = row0 + lr0;
                const int gr1 = row0 + lr1;
                if (gr0 < M) {
                    atomicAdd(&p_slot[lr0 * 128 + lc0], acc[ni][0]);
                    atomicAdd(&p_slot[lr0 * 128 + lc1], acc[ni][2]);
                }
                if (gr1 < M) {
                    atomicAdd(&p_slot[lr1 * 128 + lc0], acc[ni][1]);
                    atomicAdd(&p_slot[lr1 * 128 + lc1], acc[ni][3]);
                }
            }
            detail::streamk_drain_and_zero<TILE_M, DUAL_HAD, BLOCK_SCALE, OutT, AccT>(
                s_sk, p_slot, tile_done, a_scale, w_scale, C,
                slot, k_start, k_end, k_tiles, row0, bn, M, N, tid, warp, lane);
        }

        if (!TileIter::advance(s_sk, tid, k_end, k_tiles)) break;
    }
}

}  // namespace arbi::streamk::short_prefill
