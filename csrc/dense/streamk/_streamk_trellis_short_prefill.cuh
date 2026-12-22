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

#include "_streamk_out_store.cuh"
#include "_streamk_trellis_zerodrain.cuh"

namespace arbi::streamk::short_prefill {

using namespace trellis_detail;

// ============================================================================
// Arm A: Non-transposed TILE_M in {64, 128}, TILE_N=128, TILE_K=64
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
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 64;
    constexpr int STAGES = 2;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileInt4 = R_BITS;
    constexpr int A_STAGE_BYTES = TILE_M * TILE_K;
    constexpr int W_STAGE_BYTES = 8 * 4 * kTileBytes;
    constexpr int B_STAGE_BYTES = TILE_N * TILE_K;
    constexpr int M_ITERS = TILE_M / 32;  // 2 for TILE_M=64, 4 for TILE_M=128
    constexpr int N_ITERS = 4;
    constexpr int GROUP_M = 8;
    constexpr int A_LOAD_ITERS = TILE_M / 64;  // 1 for TILE_M=64, 2 for TILE_M=128
    constexpr int HALF_M = TILE_M / 2;         // 32 for TILE_M=64, 64 for TILE_M=128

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

    const int dec_tile = tid >> 3;  // 0..31
    const int dec_sub = tid & 7;    // 0..7
    const int dec_ns = dec_tile >> 2;
    const int dec_ks = dec_tile & 3;
    const int dec_r0 = dec_ns * 16 + dec_sub;
    const int dec_r1 = dec_r0 + 8;
    const int dec_c0 = (dec_ks * 16) ^ ((dec_r0 & 3) << 4);
    const int dec_c1 = (dec_ks * 16) ^ ((dec_r1 & 3) << 4);

    if constexpr (STREAMK) {
        if (tid == 0) {
            const int cid = static_cast<int>(blockIdx.x);
            const int nctas = static_cast<int>(gridDim.x);
            s_sk[0] = static_cast<int>((static_cast<int64_t>(cid) * total_work) / nctas);
            s_sk[1] = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / nctas);
        }
        __syncthreads();
        if (s_sk[0] >= s_sk[1]) return;
    }

    auto load_a_ldmatrix = [&](uint32_t (&dst)[4], const int8_t* sA_cur, int mi, int ks) {
        const int lm_row = wm * HALF_M + mi * 16 + (lane & 15);
        const int lm_col = (ks << 5) + ((lane >> 4) << 4);
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sA_cur + lm_row * TILE_K + (lm_col ^ ((lm_row & 3) << 4))));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
            : "r"(addr));
    };

    auto load_b_ldmatrix = [&](uint32_t (&dst)[2], const int8_t* sB_cur, int ni, int ks) {
        const int bm_row = wn * 32 + ni * 8 + (lane & 7);
        const int bm_col = (ks << 5) + (((lane >> 3) & 1) << 4);
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sB_cur + bm_row * TILE_K + (bm_col ^ ((bm_row & 3) << 4))));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(dst[0]), "=r"(dst[1])
            : "r"(addr));
    };

    while (true) {
        int row0, bn, k_start, k_end;
        if constexpr (STREAMK) {
            if (s_sk[0] >= s_sk[1]) break;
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
        const int nt_base = bn >> 4;

        auto issue_stage = [&](int kt, int st) {
            int8_t* sA = sA_base + st * A_STAGE_BYTES;
            uint8_t* sW = sW_base + st * W_STAGE_BYTES;
            const int k_off = kt << 6;
            const int kt16_base = kt << 2;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                const int idx = tid + i * 256;
                const int r = idx >> 2;
                const int c16 = (idx & 3) << 4;
                const int gr = row0 + r;
                trellis_detail::cp_async_16_pred(
                    sA + r * TILE_K + (c16 ^ ((r & 3) << 4)),
                    A + static_cast<int64_t>(gr < M ? gr : 0) * K + k_off + c16,
                    gr < M);
            }
            const int gn_t = nt_base + dec_ns;
            const int gk_t = kt16_base + dec_ks;
            const uint8_t* tile_src = w_main
                + (static_cast<int64_t>(gn_t) * kt16_total + gk_t) * kTileBytes;
            if (dec_sub < kTileInt4) {
                trellis_detail::cp_async_16_pred(
                    sW + dec_tile * kTileBytes + dec_sub * 16,
                    tile_src + dec_sub * 16,
                    gn_t < nt_total);
            }
            if constexpr (kTileInt4 > 8) {
                if (dec_sub + 8 < kTileInt4) {
                    trellis_detail::cp_async_16_pred(
                        sW + dec_tile * kTileBytes + (dec_sub + 8) * 16,
                        tile_src + (dec_sub + 8) * 16,
                        gn_t < nt_total);
                }
            }
            trellis_detail::cp_async_commit_g();
        };

        issue_stage(k_start, 0);
        trellis_detail::cp_async_wait_g<0>();
        __syncthreads();
        {
            const uint32_t* tu = reinterpret_cast<const uint32_t*>(sW_base + dec_tile * kTileBytes);
            *reinterpret_cast<uint4*>(sB_base + dec_r0 * TILE_K + dec_c0) =
                trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                    tu, dec_sub, CODEBOOK != 0 ? sGaussLut : nullptr);
            *reinterpret_cast<uint4*>(sB_base + dec_r1 * TILE_K + dec_c1) =
                trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                    tu, dec_sub + 8, CODEBOOK != 0 ? sGaussLut : nullptr);
        }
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

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const int cs = (kt - k_start) & 1;
            const int ns = cs ^ 1;
            if (kt + 1 < k_end) issue_stage(kt + 1, ns);

            const int8_t* sA_cur = sA_base + cs * A_STAGE_BYTES;
            const int8_t* sB_cur = sB_base + cs * B_STAGE_BYTES;

            if constexpr (!BLOCK_SCALE) {
                uint32_t a_frag[2][4];
                uint32_t b_frag[N_ITERS][2];

                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) load_b_ldmatrix(b_frag[ni], sB_cur, ni, 0);
                load_a_ldmatrix(a_frag[0], sA_cur, 0, 0);
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int ca = mi & 1;
                    if (mi + 1 < M_ITERS) load_a_ldmatrix(a_frag[ca ^ 1], sA_cur, mi + 1, 0);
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
                    const uint32_t* tu = reinterpret_cast<const uint32_t*>(
                        sW_base + ns * W_STAGE_BYTES + dec_tile * kTileBytes);
                    int8_t* sB_nxt = sB_base + ns * B_STAGE_BYTES;
                    *reinterpret_cast<uint4*>(sB_nxt + dec_r0 * TILE_K + dec_c0) =
                        trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                            tu, dec_sub, CODEBOOK != 0 ? sGaussLut : nullptr);
                    *reinterpret_cast<uint4*>(sB_nxt + dec_r1 * TILE_K + dec_c1) =
                        trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                            tu, dec_sub + 8, CODEBOOK != 0 ? sGaussLut : nullptr);
                }

                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) load_b_ldmatrix(b_frag[ni], sB_cur, ni, 1);
                load_a_ldmatrix(a_frag[0], sA_cur, 0, 1);
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int ca = mi & 1;
                    if (mi + 1 < M_ITERS) load_a_ldmatrix(a_frag[ca ^ 1], sA_cur, mi + 1, 1);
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
                // Process one mi at a time with 16 int32 temp regs so total regs stay < 128 (2 CTAs/SM)!
                const float* s_blk = a_scale + static_cast<int64_t>(kt >> 1) * a_scale_stride;
                float s_lo[M_ITERS], s_hi[M_ITERS];
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int gr0 = row0 + wm * HALF_M + mi * 16 + g;
                    const int gr1 = gr0 + 8;
                    s_lo[mi] = gr0 < M ? __ldg(s_blk + gr0) : 0.0f;
                    s_hi[mi] = gr1 < M ? __ldg(s_blk + gr1) : 0.0f;
                }
                uint32_t b0[N_ITERS][2], b1[N_ITERS][2];
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    load_b_ldmatrix(b0[ni], sB_cur, ni, 0);
                    load_b_ldmatrix(b1[ni], sB_cur, ni, 1);
                }
                constexpr int MID_M = M_ITERS / 2;
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    uint32_t a0[4], a1[4];
                    load_a_ldmatrix(a0, sA_cur, mi, 0);
                    load_a_ldmatrix(a1, sA_cur, mi, 1);
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        trellis_detail::mma_m16n8k32_s8(t0, t1, t2, t3, a0[0], a0[1], a0[2], a0[3], b0[ni][0], b0[ni][1], t0, t1, t2, t3);
                        trellis_detail::mma_m16n8k32_s8(t0, t1, t2, t3, a1[0], a1[1], a1[2], a1[3], b1[ni][0], b1[ni][1], t0, t1, t2, t3);
                        acc[mi][ni][0] = fmaf(static_cast<float>(t0), s_lo[mi], acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(static_cast<float>(t1), s_lo[mi], acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(static_cast<float>(t2), s_hi[mi], acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(static_cast<float>(t3), s_hi[mi], acc[mi][ni][3]);
                    }
                    if (mi + 1 == MID_M && kt + 1 < k_end) {
                        trellis_detail::cp_async_wait_g<0>();
                        __syncwarp();
                        const uint32_t* tu = reinterpret_cast<const uint32_t*>(
                            sW_base + ns * W_STAGE_BYTES + dec_tile * kTileBytes);
                        int8_t* sB_nxt = sB_base + ns * B_STAGE_BYTES;
                        *reinterpret_cast<uint4*>(sB_nxt + dec_r0 * TILE_K + dec_c0) =
                            trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                                tu, dec_sub, CODEBOOK != 0 ? sGaussLut : nullptr);
                        *reinterpret_cast<uint4*>(sB_nxt + dec_r1 * TILE_K + dec_c1) =
                            trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                                tu, dec_sub + 8, CODEBOOK != 0 ? sGaussLut : nullptr);
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue
        float ws0[N_ITERS], ws1[N_ITERS];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
            const int col0 = bn + wn * 32 + ni * 8 + (t << 1);
            ws0[ni] = (col0 < N) ? __half2float(w_scale[col0]) : 0.0f;
            ws1[ni] = (col0 + 1 < N) ? __half2float(w_scale[col0 + 1]) : 0.0f;
        }

        auto to_f = [](AccT v, float s) -> float {
            if constexpr (BLOCK_SCALE) return v;
            else return __fmul_rn(static_cast<float>(v), s);
        };

        const bool is_full = (!STREAMK) || (k_start == 0 && k_end == k_tiles);
        if (is_full) {
            if constexpr (!DUAL_HAD) {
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
                constexpr int PASSES = (TILE_M == 128) ? 2 : 1;
                #pragma unroll
                for (int pass = 0; pass < PASSES; ++pass) {
                    if (PASSES == 1 || wm == pass) {
                        #pragma unroll
                        for (int mi = 0; mi < M_ITERS; ++mi) {
                            const int lr0 = (PASSES == 1 ? wm * HALF_M : 0) + mi * 16 + g;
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
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int kcnt = k_end - k_start;
                const int prev = atomicAdd(&tile_done[slot], kcnt);
                s_sk[7] = (prev + kcnt == k_tiles) ? 1 : 0;
            }
            __syncthreads();
            if (s_sk[7]) {
                __threadfence();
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
        }

        if constexpr (!STREAMK) {
            break;
        } else {
            __syncthreads();
            if (tid == 0) s_sk[0] = k_end + s_sk[2] * k_tiles;
            __syncthreads();
        }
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
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 64;
    constexpr int STAGES = 2;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileInt4 = R_BITS;
    constexpr int A_STAGE_BYTES = TILE_M * TILE_K;
    constexpr int W_STAGE_BYTES = 8 * 4 * kTileBytes;
    constexpr int N_ITERS = TILE_M / 8;  // 4 for TILE_M=32, 8 for TILE_M=64
    constexpr int GROUP_M = 8;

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
    const int step_a = g * 8 + t * 2;
    const int step_b = (g + 8) * 8 + t * 2;
    const int8_t* lut = (CODEBOOK != 0) ? sGaussLut : nullptr;

    const int dec_tile = tid >> 3;  // 0..31 (8 N-tiles x 4 K-tiles)
    const int dec_sub = tid & 7;    // 0..7
    const int dec_ns = dec_tile >> 2;
    const int dec_ks = dec_tile & 3;

    if constexpr (STREAMK) {
        if (tid == 0) {
            const int cid = static_cast<int>(blockIdx.x);
            const int nctas = static_cast<int>(gridDim.x);
            s_sk[0] = static_cast<int>((static_cast<int64_t>(cid) * total_work) / nctas);
            s_sk[1] = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / nctas);
        }
        __syncthreads();
        if (s_sk[0] >= s_sk[1]) return;
    }

    auto load_tok_ldmatrix = [&](uint32_t (&dst)[2], const int8_t* sA_cur, int ni, int ks) {
        const int row = ni * 8 + (lane & 7);
        const int col = (ks << 5) + (((lane >> 3) & 1) << 4);
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sA_cur + row * TILE_K + (col ^ ((row & 3) << 4))));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(dst[0]), "=r"(dst[1])
            : "r"(addr));
    };

    while (true) {
        int row0, bn, k_start, k_end;
        if constexpr (STREAMK) {
            if (s_sk[0] >= s_sk[1]) break;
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
        const int nt_base = bn >> 4;

        auto issue_stage = [&](int kt, int st) {
            int8_t* sA = sA_base + st * A_STAGE_BYTES;
            uint8_t* sW = sW_base + st * W_STAGE_BYTES;
            const int k_off = kt << 6;
            const int kt16_base = kt << 2;
            if constexpr (TILE_M == 32) {
                if (tid < 128) {
                    const int r = tid >> 2;
                    const int c16 = (tid & 3) << 4;
                    const int gr = row0 + r;
                    trellis_detail::cp_async_16_pred(
                        sA + r * TILE_K + (c16 ^ ((r & 3) << 4)),
                        A + static_cast<int64_t>(gr < M ? gr : 0) * K + k_off + c16,
                        gr < M);
                }
            } else {
                const int r = tid >> 2;
                const int c16 = (tid & 3) << 4;
                const int gr = row0 + r;
                trellis_detail::cp_async_16_pred(
                    sA + r * TILE_K + (c16 ^ ((r & 3) << 4)),
                    A + static_cast<int64_t>(gr < M ? gr : 0) * K + k_off + c16,
                    gr < M);
            }
            const int gn_t = nt_base + dec_ns;
            const int gk_t = kt16_base + dec_ks;
            const uint8_t* tile_src = w_main
                + (static_cast<int64_t>(gn_t) * kt16_total + gk_t) * kTileBytes;
            if (dec_sub < kTileInt4) {
                trellis_detail::cp_async_16_pred(
                    sW + dec_tile * kTileBytes + dec_sub * 16,
                    tile_src + dec_sub * 16,
                    gn_t < nt_total);
            }
            if constexpr (kTileInt4 > 8) {
                if (dec_sub + 8 < kTileInt4) {
                    trellis_detail::cp_async_16_pred(
                        sW + dec_tile * kTileBytes + (dec_sub + 8) * 16,
                        tile_src + (dec_sub + 8) * 16,
                        gn_t < nt_total);
                }
            }
            trellis_detail::cp_async_commit_g();
        };

        using AccT = std::conditional_t<BLOCK_SCALE, float, int>;
        AccT acc[N_ITERS][4];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[ni][r] = AccT(0);

        issue_stage(k_start, 0);

        int i_tmp[N_ITERS][4];
        if constexpr (BLOCK_SCALE) {
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                i_tmp[ni][0] = i_tmp[ni][1] = i_tmp[ni][2] = i_tmp[ni][3] = 0;
        }

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const int cs = (kt - k_start) & 1;
            const int ns = cs ^ 1;
            trellis_detail::cp_async_wait_g<0>();
            __syncthreads();
            if (kt + 1 < k_end) issue_stage(kt + 1, ns);

            const int8_t* sA_cur = sA_base + cs * A_STAGE_BYTES;
            const uint8_t* sW_cur = sW_base + cs * W_STAGE_BYTES;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t* t0_u32 = reinterpret_cast<const uint32_t*>(
                    sW_cur + (warp * 4 + ks * 2 + 0) * kTileBytes);
                const uint32_t* t1_u32 = reinterpret_cast<const uint32_t*>(
                    sW_cur + (warp * 4 + ks * 2 + 1) * kTileBytes);

                uint32_t b_frag[2][2];
                load_tok_ldmatrix(b_frag[0], sA_cur, 0, ks);

                const uint32_t w0 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(t0_u32, step_a, lut);
                const uint32_t w1 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(t0_u32, step_b, lut);
                const uint32_t w2 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(t1_u32, step_a, lut);
                const uint32_t w3 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(t1_u32, step_b, lut);

                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int cb = ni & 1;
                    if (ni + 1 < N_ITERS) load_tok_ldmatrix(b_frag[cb ^ 1], sA_cur, ni + 1, ks);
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
            }

            if constexpr (BLOCK_SCALE) {
                // Fold once per 128-point activation scale block (every 2 K=64 steps, or at segment end).
                if ((kt & 1) == 1 || kt + 1 == k_end) {
                    const float* s_blk = a_scale + static_cast<int64_t>(kt >> 1) * a_scale_stride;
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        const int gr0 = row0 + ni * 8 + (t << 1);
                        const int gr1 = gr0 + 1;
                        const float sr0 = gr0 < M ? __ldg(s_blk + gr0) : 0.0f;
                        const float sr1 = gr1 < M ? __ldg(s_blk + gr1) : 0.0f;
                        acc[ni][0] = fmaf(static_cast<float>(i_tmp[ni][0]), sr0, acc[ni][0]);
                        acc[ni][1] = fmaf(static_cast<float>(i_tmp[ni][1]), sr1, acc[ni][1]);
                        acc[ni][2] = fmaf(static_cast<float>(i_tmp[ni][2]), sr0, acc[ni][2]);
                        acc[ni][3] = fmaf(static_cast<float>(i_tmp[ni][3]), sr1, acc[ni][3]);
                        i_tmp[ni][0] = i_tmp[ni][1] = i_tmp[ni][2] = i_tmp[ni][3] = 0;
                    }
                }
            }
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
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int kcnt = k_end - k_start;
                const int prev = atomicAdd(&tile_done[slot], kcnt);
                s_sk[7] = (prev + kcnt == k_tiles) ? 1 : 0;
            }
            __syncthreads();
            if (s_sk[7]) {
                __threadfence();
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
        }

        if constexpr (!STREAMK) {
            break;
        } else {
            __syncthreads();
            if (tid == 0) s_sk[0] = k_end + s_sk[2] * k_tiles;
            __syncthreads();
        }
    }
}

}  // namespace arbi::streamk::short_prefill
