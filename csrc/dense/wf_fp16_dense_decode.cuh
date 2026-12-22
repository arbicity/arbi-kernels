// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Generalized FP16-operand tensor-core dense decode engine (M = 1..64 rows per CTA)
// parameterized on `arbi::wf::WeightFormat` (`kOperand == Operand::kFp16`):
//   - GgufPolicy<Q4_K>, GgufPolicy<Q6_K>
//   - AwqInt4Policy<G>, GptqInt4Policy<G, V1Zero>
//   - NvFp4Policy (kScaleInOperand = true, kExpertScalar = true)
//   - MxFp8Policy (kGroupK = 32, E8M0 shared-exponent scale)
//
// Each CTA owns a 128-column band (8 warps x 16 output columns) and a row group of
// 8*NT rows (NT in {1, 2, 4, 8}). Each 16-K step decodes one 16x16 weight tile into
// an m16n8k16 fp16 A fragment (weights on M, batch rows on N) and issues NT MMAs
// accumulating into fp32. Grouped formats fold `(group_scale, group_affine)` once
// per `P::kGroupK` boundary; `scale_in_operand<P>()` formats accumulate directly and
// apply `expert_scalar` in the epilogue. Torch-free.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/tile_container.cuh"
#include "dense/arbi_dense_decode_plan.cuh"
#include "format/weight_format.cuh"

#define AK_FP16_WF_WARPS 8
#define AK_FP16_WF_BAND 128
#define AK_FP16_WF_MAX_ROWS 64

namespace arbi_kernels::dense_fp16 {

template <class P>
__host__ __device__ constexpr bool has_expert_scalar() {
    if constexpr (requires { P::kExpertScalar; })
        return P::kExpertScalar;
    else
        return false;
}

template <class P>
__host__ __device__ constexpr bool has_offset() {
    if constexpr (requires { P::kOffset; })
        return P::kOffset;
    else
        return false;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//: Stage one 16-K slice of `8 * NT` activation rows into `sm_act[8*NT][8]` (`uint32_t` = `half2`),
//: and optionally accumulate each row's fp32 sum over the 16 K elements into `sm_asum[8*NT]`.
template <int NT, bool NEED_ASUM>
__device__ __forceinline__ void stage_act_k16(
    const void* __restrict__ A, int lda, int in_dtype, int row0, int mrows, int k_base,
    uint32_t (*sm_act)[8], float* sm_asum, int warp, int lane) {
    // 8 warps cooperate across `8 * NT` rows; each warp handles NT rows, 32 lanes -> 16 K elements
    // (lanes 0..3 load 4 elements each = 16 elements total).
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int r = warp + AK_FP16_WF_WARPS * i;
        if (lane < 4) {
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row0 + r < mrows) {
                x = ag_load_a4(A, (size_t)(row0 + r) * lda + k_base + 4 * lane, in_dtype);
            }
            const __half2 h0 = __floats2half2_rn(x.x, x.y);
            const __half2 h1 = __floats2half2_rn(x.z, x.w);
            sm_act[r][2 * lane + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            sm_act[r][2 * lane + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            if constexpr (NEED_ASUM) {
                float s = x.x + x.y + x.z + x.w;
                s += __shfl_xor_sync(0xFu, s, 1);
                s += __shfl_xor_sync(0xFu, s, 2);
                if (lane == 0) sm_asum[r] += s;
            }
        }
    }
}

//: Stage a full group (`K_GROUP` elements, `K_GROUP <= 128` and multiple of 16) of `8 * NT`
//: activation rows into `sm_act[K_GROUP/16][8*NT][8]` (`uint32_t` = `half2`), and optionally
//: compute each row's fp32 sum over the group into `sm_asum[8*NT]`.
template <int NT, int K_GROUP, bool NEED_ASUM>
__device__ __forceinline__ void stage_act_group(
    const void* __restrict__ A, int lda, int in_dtype, int row0, int mrows, int k_base,
    uint32_t (*sm_act)[8 * NT][8], float* sm_asum, int warp, int lane) {
    constexpr int kF4 = K_GROUP / 4;
    static_assert(kF4 >= 4 && kF4 <= 32 && (kF4 & (kF4 - 1)) == 0,
                  "K_GROUP must be a power-of-two multiple of 16 up to 128");
    const int tk = lane >> 2;
    const int sub = lane & 3;
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int r = warp + AK_FP16_WF_WARPS * i;
        float s = 0.0f;
        if (lane < kF4) {
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row0 + r < mrows) {
                x = ag_load_a4(A, (size_t)(row0 + r) * lda + k_base + 4 * lane, in_dtype);
            }
            const __half2 h0 = __floats2half2_rn(x.x, x.y);
            const __half2 h1 = __floats2half2_rn(x.z, x.w);
            sm_act[tk][r][2 * sub + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            sm_act[tk][r][2 * sub + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            if constexpr (NEED_ASUM) {
                s = x.x + x.y + x.z + x.w;
            }
        }
        if constexpr (NEED_ASUM) {
            #pragma unroll
            for (int off = kF4 >> 1; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) sm_asum[r] = s;
        }
    }
}

template <class P, int NT>
__global__ __launch_bounds__(32 * AK_FP16_WF_WARPS) void wf_fp16_dense_decode_kernel(
    const typename P::Planes pl, const void* __restrict__ A, void* __restrict__ C,
    float* __restrict__ partial, int* __restrict__ ctr, int size_k, int size_n, int kc, int splits,
    int mrows, int lda, int ldc, int in_dtype, int out_dtype, int groups) {
    static_assert(P::kOperand == arbi::wf::Operand::kFp16 && arbi::wf::WeightFormat<P> &&
                      arbi::wf::AddressedFormat<P>,
                  "wf_fp16_dense_decode_kernel requires an addressed fp16 WeightFormat policy");
    constexpr bool kScaleInOp = arbi::wf::scale_in_operand<P>();
    constexpr bool kNeedAsum = !kScaleInOp && has_offset<P>();
    constexpr int kGroupK = (P::kGroupK > 0) ? P::kGroupK : 16;
    constexpr int kTilesPerGroup = kGroupK / 16;
    static_assert(kGroupK % 16 == 0, "kGroupK must be a multiple of 16");
    constexpr bool kDirectTileLoad =
        arbi::wf::SpanFormat<P> && (P::kSpanW == 1) && (P::kTileWords == 32);
    constexpr bool kGroupStageAct =
        !kScaleInOp && (kGroupK >= 16) && (kGroupK <= 128) && ((kGroupK & (kGroupK - 1)) == 0);

    // Alias activation staging and epilogue staging in shared memory to keep smem compact.
    constexpr int kFinWords = 8 * NT * AK_FP16_WF_BAND;
    constexpr int kActSlots = kGroupStageAct ? kTilesPerGroup : 2;
    __shared__ __align__(16) union {
        struct {
            uint32_t act[kActSlots][8 * NT][8];
            float asum[8 * NT];
            uint32_t tile[AK_FP16_WF_WARPS][P::kTileWords];
        } main;
        float fin[kFinWords];
    } sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x) / groups;
    const int bz = static_cast<int>(blockIdx.x) - bx * groups;
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * AK_FP16_WF_BAND;
    const int row0 = bz * 8 * NT;
    const int k0 = by * kc;
    const int k1 = min(k0 + kc, size_k);
    const int nkt = (k1 - k0) / 16;
    const int nt = n0 / 16 + warp;
    const int col0 = n0 + warp * 16 + (lane >> 2);
    const bool stream = (groups == 1);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    uint32_t* const my_tile = sm.main.tile[warp];
    const int g_lane = lane >> 2;
    const int a_lane = lane & 3;

    if constexpr (kScaleInOp) {
        if (nkt > 0) {
            stage_act_k16<NT, false>(A, lda, in_dtype, row0, mrows, k0, sm.main.act[0],
                                     sm.main.asum, warp, lane);
            __syncthreads();
        }
        // Scale folded inside decode (e.g. NvFp4Policy): accumulate straight into `acc`.
        for (int kt_off = 0; kt_off < nkt; ++kt_off) {
            const int kt = (k0 >> 4) + kt_off;
            const uint32_t* tp = P::tile(pl, nt, kt);
            const uint16_t* mp = P::meta_tile(pl, nt, kt);
            uint32_t w[3] = {
                stream ? __ldcs(tp + lane) : __ldg(tp + lane),
                P::lane_meta(mp, lane),
                0u,
            };
            uint32_t v[4];
            P::decode(w, 0, nullptr, v);
            const uint32_t a_frag[4] = {v[0], v[2], v[1], v[3]};

            const uint32_t (*act_cur)[8] = sm.main.act[kt_off & 1];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int r = 8 * t + g_lane;
                const uint32_t b_frag[2] = {act_cur[r][a_lane], act_cur[r][a_lane + 4]};
                mma_m16n8k16_f16(acc[t], a_frag, b_frag);
            }

            if (kt_off + 1 < nkt) {
                stage_act_k16<NT, false>(A, lda, in_dtype, row0, mrows, k0 + 16 * (kt_off + 1),
                                         sm.main.act[(kt_off + 1) & 1], sm.main.asum, warp, lane);
                __syncthreads();
            }
        }
    } else if constexpr (kGroupStageAct) {
        // Group-staged activation load: stage all `kGroupK` activations once per group
        // so the inner `kTilesPerGroup` tile loop runs barrier-free.
        const int ngroups = nkt / kTilesPerGroup;
        for (int gi = 0; gi < ngroups; ++gi) {
            stage_act_group<NT, kGroupK, kNeedAsum>(A, lda, in_dtype, row0, mrows,
                                                    k0 + gi * kGroupK, sm.main.act, sm.main.asum,
                                                    warp, lane);
            __syncthreads();

            float gacc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.0f;

            #pragma unroll
            for (int tk = 0; tk < kTilesPerGroup; ++tk) {
                const int kt_off = gi * kTilesPerGroup + tk;
                const int kt = (k0 >> 4) + kt_off;
                const uint32_t* tp = P::tile(pl, nt, kt);
                uint32_t v[4];
                if constexpr (kDirectTileLoad) {
                    const uint32_t w[3] = {__ldg(tp + lane), 0u, 0u};
                    P::decode(w, 0, nullptr, v);
                } else {
                    #pragma unroll
                    for (int j = lane; j < P::kTileWords; j += 32) {
                        my_tile[j] = __ldg(tp + j);
                    }
                    __syncwarp();
                    arbi::wf::decode_lane<P>(lane, [&](int j) { return my_tile[j]; }, nullptr, v);
                    __syncwarp();
                }
                const uint32_t a_frag[4] = {v[0], v[2], v[1], v[3]};

                const uint32_t (*act_cur)[8] = sm.main.act[tk];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int r = 8 * t + g_lane;
                    const uint32_t b_frag[2] = {act_cur[r][a_lane], act_cur[r][a_lane + 4]};
                    mma_m16n8k16_f16(gacc[t], a_frag, b_frag);
                }
            }

            const int g_idx = (k0 / kGroupK) + gi;
            if constexpr (kNeedAsum) {
                const float2 so0 = P::group_affine(pl, col0, g_idx);
                const float2 so1 = P::group_affine(pl, col0 + 8, g_idx);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int r0 = 8 * t + 2 * a_lane;
                    const float asum0 = sm.main.asum[r0];
                    const float asum1 = sm.main.asum[r0 + 1];
                    acc[t][0] = P::fold_into(acc[t][0], so0, gacc[t][0], asum0);
                    acc[t][1] = P::fold_into(acc[t][1], so0, gacc[t][1], asum1);
                    acc[t][2] = P::fold_into(acc[t][2], so1, gacc[t][2], asum0);
                    acc[t][3] = P::fold_into(acc[t][3], so1, gacc[t][3], asum1);
                }
            } else {
                const float s0 = P::group_scale(pl, col0, g_idx);
                const float s1 = P::group_scale(pl, col0 + 8, g_idx);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t][0] += s0 * gacc[t][0];
                    acc[t][1] += s0 * gacc[t][1];
                    acc[t][2] += s1 * gacc[t][2];
                    acc[t][3] += s1 * gacc[t][3];
                }
            }

            if (gi + 1 < ngroups) {
                __syncthreads();
            }
        }
    } else {
        if (nkt > 0) {
            if constexpr (kNeedAsum) {
                for (int r = tid; r < 8 * NT; r += 32 * AK_FP16_WF_WARPS) sm.main.asum[r] = 0.0f;
            }
            __syncthreads();
            stage_act_k16<NT, kNeedAsum>(A, lda, in_dtype, row0, mrows, k0, sm.main.act[0],
                                         sm.main.asum, warp, lane);
            __syncthreads();
        }
        // Grouped fp32 fold per `kTilesPerGroup` tiles.
        const int ngroups = nkt / kTilesPerGroup;
        for (int gi = 0; gi < ngroups; ++gi) {
            float gacc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.0f;

            #pragma unroll
            for (int tk = 0; tk < kTilesPerGroup; ++tk) {
                const int kt_off = gi * kTilesPerGroup + tk;
                const int kt = (k0 >> 4) + kt_off;
                const uint32_t* tp = P::tile(pl, nt, kt);
                uint32_t v[4];
                if constexpr (kDirectTileLoad) {
                    const uint32_t w[3] = {__ldg(tp + lane), 0u, 0u};
                    P::decode(w, 0, nullptr, v);
                } else {
                    #pragma unroll
                    for (int j = lane; j < P::kTileWords; j += 32) {
                        my_tile[j] = __ldg(tp + j);
                    }
                    __syncwarp();
                    arbi::wf::decode_lane<P>(lane, [&](int j) { return my_tile[j]; }, nullptr, v);
                    __syncwarp();
                }
                const uint32_t a_frag[4] = {v[0], v[2], v[1], v[3]};

                const uint32_t (*act_cur)[8] = sm.main.act[kt_off & 1];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int r = 8 * t + g_lane;
                    const uint32_t b_frag[2] = {act_cur[r][a_lane], act_cur[r][a_lane + 4]};
                    mma_m16n8k16_f16(gacc[t], a_frag, b_frag);
                }

                // Stage next tile's activation (after reading sm.main.asum at group end).
                if (tk + 1 < kTilesPerGroup) {
                    stage_act_k16<NT, kNeedAsum>(A, lda, in_dtype, row0, mrows,
                                                 k0 + 16 * (kt_off + 1),
                                                 sm.main.act[(kt_off + 1) & 1], sm.main.asum, warp,
                                                 lane);
                    __syncthreads();
                }
            }

            const int g_idx = (k0 / kGroupK) + gi;
            if constexpr (kNeedAsum) {
                const float2 so0 = P::group_affine(pl, col0, g_idx);
                const float2 so1 = P::group_affine(pl, col0 + 8, g_idx);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int r0 = 8 * t + 2 * a_lane;
                    const float asum0 = sm.main.asum[r0];
                    const float asum1 = sm.main.asum[r0 + 1];
                    acc[t][0] = P::fold_into(acc[t][0], so0, gacc[t][0], asum0);
                    acc[t][1] = P::fold_into(acc[t][1], so0, gacc[t][1], asum1);
                    acc[t][2] = P::fold_into(acc[t][2], so1, gacc[t][2], asum0);
                    acc[t][3] = P::fold_into(acc[t][3], so1, gacc[t][3], asum1);
                }
            } else {
                const float s0 = P::group_scale(pl, col0, g_idx);
                const float s1 = P::group_scale(pl, col0 + 8, g_idx);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t][0] += s0 * gacc[t][0];
                    acc[t][1] += s0 * gacc[t][1];
                    acc[t][2] += s1 * gacc[t][2];
                    acc[t][3] += s1 * gacc[t][3];
                }
            }

            if (gi + 1 < ngroups) {
                __syncthreads();
                if constexpr (kNeedAsum) {
                    for (int r = tid; r < 8 * NT; r += 32 * AK_FP16_WF_WARPS) sm.main.asum[r] = 0.0f;
                    __syncthreads();
                }
                const int next_kt_off = (gi + 1) * kTilesPerGroup;
                stage_act_k16<NT, kNeedAsum>(A, lda, in_dtype, row0, mrows,
                                             k0 + 16 * next_kt_off, sm.main.act[next_kt_off & 1],
                                             sm.main.asum, warp, lane);
                __syncthreads();
            }
        }
    }

    // Wait for all warps to finish reading sm.main before aliasing sm.fin.
    __syncthreads();

    // Store accumulators to sm.fin: register j of n8 tile t holds
    // col = warp*16 + lane/4 + 8*(j/2), row = 8*t + 2*(lane%4) + (j%2).
    {
        const int cb = warp * 16 + g_lane;
        const int rb = 2 * a_lane;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sm.fin[(8 * t + rb + (j & 1)) * AK_FP16_WF_BAND + cb + 8 * (j >> 1)] = acc[t][j];
            }
        }
    }
    __syncthreads();

    float ep_scale = 1.0f;
    if constexpr (has_expert_scalar<P>()) {
        ep_scale = P::expert_scalar(pl);
    }

    const int rows_here = min(8 * NT, mrows - row0);
    if (splits == 1) {
        for (int r = warp; r < rows_here; r += AK_FP16_WF_WARPS) {
            float4 v = ((const float4*)(sm.fin + r * AK_FP16_WF_BAND))[lane];
            if constexpr (has_expert_scalar<P>()) {
                v.x *= ep_scale;
                v.y *= ep_scale;
                v.z *= ep_scale;
                v.w *= ep_scale;
            }
            ag_store4(C, (size_t)(row0 + r) * ldc + n0 + 4 * lane, v, out_dtype);
        }
        return;
    }

    for (int r = warp; r < rows_here; r += AK_FP16_WF_WARPS) {
        __stcg((float4*)(partial + ((size_t)by * mrows + row0 + r) * size_n + n0) + lane,
               ((const float4*)(sm.fin + r * AK_FP16_WF_BAND))[lane]);
    }

    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
        int* c = ctr + blockIdx.x;
        const int last = (ag_split_arrive(c) == splits - 1);
        is_last = last;
        if (last) __stcg(c, 0);
    }
    __syncthreads();
    if (!is_last) return;

    for (int r = warp; r < rows_here; r += AK_FP16_WF_WARPS) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < splits; ++s) {
            const float4 p = __ldcg(
                (const float4*)(partial + ((size_t)s * mrows + row0 + r) * size_n + n0) + lane);
            v.x += p.x;
            v.y += p.y;
            v.z += p.z;
            v.w += p.w;
        }
        if constexpr (has_expert_scalar<P>()) {
            v.x *= ep_scale;
            v.y *= ep_scale;
            v.z *= ep_scale;
            v.w *= ep_scale;
        }
        ag_store4(C, (size_t)(row0 + r) * ldc + n0 + 4 * lane, v, out_dtype);
    }
}

}  // namespace arbi_kernels::dense_fp16
