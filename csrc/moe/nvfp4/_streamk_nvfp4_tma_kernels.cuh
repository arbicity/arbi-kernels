// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// PyTorch CUDA extension ops for composable 1-Wave Stream-K NVFP4 GEMM & MoE
// targeting Blackwell (sm_120 / sm_121) m16n8k64 hardware block-scaled MMA.
//
// Registers into `torch.ops.arbi_streamk_nvfp4`:
//   - dense_gemm: 1-wave Stream-K dense NVFP4 GEMM (skinny M <= 16 & wide/prefill M > 16)
//   - moe_gemm:   1-wave Stream-K grouped MoE NVFP4 GEMM (zero host syncs, CUDAGraph-safe)

#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstring>
#include <mutex>
#include <unordered_map>

#include "moe/nvfp4/_streamk_drive.cuh"
#include "moe/nvfp4/_streamk_epilogue.cuh"
#include "moe/nvfp4/_streamk_nvfp4_loader.cuh"
#include "moe/nvfp4/_streamk_nvfp4_w4a16_decode.cuh"
#include "common/pdl.cuh"

namespace arbi_streamk_nvfp4 {

using namespace arbi::streamk;

constexpr int kFmtNvFp4 = 0;
constexpr int kFmtMxFp4 = 1;
constexpr int kFmtMxFp8 = 2;
constexpr int kFmtMxFp4W4A8 = 3;

// ---------------------------------------------------------------------------
// Dense 1-Wave Stream-K NVFP4 / MXFP4 Kernel (Zero-acc_smem Register Epilogue)
// ---------------------------------------------------------------------------
template <
    int TileM,
    int TileN,
    int Stages,
    int WarpsM,
    int WarpsN,
    int MinBlocks,
    typename Policy = MmaPolicyNvFp4>
__global__ void __launch_bounds__(WarpsM* WarpsN * 32, MinBlocks) streamk_nvfp4_dense_reg_kernel(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int w_groups,
    float alpha,
    StreamkWorkspace ws)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int ld_code = K >> Policy::kCodeShift;
    const int ld_scale = K >> Policy::kScaleShift;
    arbi_pdl_wait();
    RegStoreBf16Epilogue<TileM, TileN, WarpsM, WarpsN> epilogue{
        out, a_gs, w_gs, bias, N, M, w_groups, 0, alpha};

    streamk_dense_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
        M, N, K, ws,
        [&](const DenseUnit& unit, int k0, int k1,
            float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4]) {
            streamk_nvfp4_reg_k_slice<TileM, TileN, Stages, WarpsM, WarpsN, false, Policy>(
                a_code, a_scale, w_code, w_scale, ld_code, ld_scale,
                unit.m_start, unit.m_end - unit.m_start,
                unit.n_tile, N, K, k0, k1, smem, acc);
        },
        epilogue);
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Dense 1-Wave Stream-K NVFP4 Kernel (Legacy TileK=256 SMEM-acc fallback)
// ---------------------------------------------------------------------------
template <int TileM, int TileN, int TileK, int Stages, int WarpsM, int WarpsN, int MinBlocks>
__global__ void __launch_bounds__(WarpsM* WarpsN * 32, MinBlocks) streamk_nvfp4_dense_kernel(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int w_groups,
    float alpha,
    StreamkWorkspace ws)
{
    extern __shared__ __align__(16) uint8_t smem[];
    float* acc_smem = reinterpret_cast<float*>(smem);

    const int ld_code = K >> 1;
    const int ld_scale = K >> 4;
    NvFp4WeightLoader<TileN, TileK> loader{
        w_code,
        w_scale,
        w_gs,
        a_gs,
        0,         // code_expert_stride (dense)
        0,         // scale_expert_stride (dense)
        w_groups,
        ld_code,
        ld_scale,
        N,
        M,
    };
    StoreBf16Epilogue<TileM, TileN> epilogue{out, N, bias, 0, alpha};

    streamk_dense_drive<TileM, TileN, TileK, kDefaultFanIn>(
        M, N, K, ws, acc_smem,
        [&](const DenseUnit& unit, int k0, int k1, float* acc) {
            streamk_run_nvfp4_k_slice<TileM, TileN, TileK, Stages, WarpsM, WarpsN, true>(
                a_code, a_scale, ld_code, ld_scale,
                unit.m_start, unit.m_end - unit.m_start,
                0, unit.n_start, N, K, k0, k1,
                loader, smem, acc);
        },
        epilogue);
}

// ---------------------------------------------------------------------------
// Grouped-MoE 1-Wave Stream-K NVFP4 Kernel (Zero-acc_smem Register Epilogue)
// epilogue_mode: 0 = StoreBf16, 1 = FusedSiluMulBf16, 2 = WeightedScatterAddBf16,
//                3 = FusedSoftcapSwiGluBf16 (gate_cap=act_p0, up_cap=act_p1)
// ---------------------------------------------------------------------------
template <
    int TileM,
    int TileN,
    int Stages,
    int WarpsM,
    int WarpsN,
    int MinBlocks,
    int EpilogueMode,
    typename Policy = MmaPolicyNvFp4,
    int Terms = 1>
__global__ void __launch_bounds__(WarpsM* WarpsN * 32, MinBlocks) streamk_nvfp4_moe_reg_kernel(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    StreamkWorkspace ws,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int ld_code = K >> Policy::kCodeShiftA;
    const int ld_b_code = K >> Policy::kCodeShiftB;
    const int ld_scale = K >> Policy::kScaleShift;
    const int64_t code_e_stride = static_cast<int64_t>(N) * ld_b_code;
    const int64_t scale_e_stride = static_cast<int64_t>(N) * ld_scale;
    arbi_pdl_wait();

    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);
    const int64_t a_code_plane_stride = static_cast<int64_t>(M_total) * ld_code;
    const int64_t a_scale_plane_stride = static_cast<int64_t>(M_total) * ld_scale;
    auto run_slice = [&](const MoeUnit& unit, int k0, int k1,
                         float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4]) {
        const uint8_t* wc_e = w_code + static_cast<int64_t>(unit.expert_id) * code_e_stride;
        const uint8_t* ws_e = w_scale + static_cast<int64_t>(unit.expert_id) * scale_e_stride;
        streamk_nvfp4_reg_k_slice<TileM, TileN, Stages, WarpsM, WarpsN, kFused, Policy, true>(
            a_code, a_scale, wc_e, ws_e, ld_code, ld_scale,
            unit.tok_offset + unit.m_start, unit.m_end - unit.m_start,
            unit.n_tile, N, K, k0, k1, smem, acc);
        if constexpr (Terms == 2) {
            __syncthreads();
            streamk_nvfp4_reg_k_slice<TileM, TileN, Stages, WarpsM, WarpsN, kFused, Policy, false>(
                a_code + a_code_plane_stride, a_scale + a_scale_plane_stride, wc_e, ws_e, ld_code,
                ld_scale, unit.tok_offset + unit.m_start, unit.m_end - unit.m_start, unit.n_tile, N,
                K, k0, k1, smem, acc);
        }
    };

    if constexpr (EpilogueMode == 0) {
        RegStoreBf16Epilogue<TileM, TileN, WarpsM, WarpsN> epilogue{
            out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 1) {
        RegFusedSiluMulBf16Epilogue<TileM, TileN, WarpsM, WarpsN, false> epilogue{
            out, a_gs, w_gs, N >> 1, w_groups};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 3) {
        RegFusedSiluMulBf16Epilogue<TileM, TileN, WarpsM, WarpsN, true> epilogue{
            out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 4) {
        RegFusedSiluMulBf16Epilogue<TileM, TileN, WarpsM, WarpsN, false, float> epilogue{
            reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 5) {
        RegClampedRelu2Bf16Epilogue<TileM, TileN, WarpsM, WarpsN> epilogue{
            out, a_gs, w_gs, N, M_total, w_groups, act_p0};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 6) {
        RegClampedRelu2MxFp8Epilogue<TileM, TileN, WarpsM, WarpsN> epilogue{
            reinterpret_cast<uint8_t*>(out),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(routing_weights)),
            a_gs, w_gs, N, M_total, w_groups, act_p0};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else if constexpr (EpilogueMode == 7) {
        RegFusedSiluMulNvFp4Epilogue<TileM, TileN, WarpsM, WarpsN, Terms> epilogue{
            reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1, w_groups,
            act_p0};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    } else {
        RegWeightedScatterAddBf16Epilogue<TileM, TileN, WarpsM, WarpsN> epilogue{
            out, a_gs, w_gs, token_ids, routing_weights, N, w_groups};
        streamk_moe_drive_reg<TileM, TileN, Policy::kStageK, WarpsM, WarpsN, kDefaultFanIn>(
            expert_offsets, num_experts, N, K, ws, run_slice, epilogue);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Blackwell sm_120a 3D-TMA + Warp-Specialized Persistent Hybrid DP+Stream-K
// Dense Kernel (TileM in {64, 128}, TileN in {128, 256}, TileK=128, 384 threads:
//   4 Producer Warps [setmaxnreg 40] + 8 Consumer Warps [setmaxnreg 232])
// Supports both NVFP4 (MmaPolicyNvFp4, scale_vec::4X ue4m3/16) and
// MXFP4 (MmaPolicyMxFp4, scale_vec::2X ue8m0/32) via 1-line template switch.
// ---------------------------------------------------------------------------
template <int TileM, int TileN, bool UseWScaleTma, typename Policy = MmaPolicyNvFp4>
__global__ void __launch_bounds__(384, 1) streamk_nvfp4_tma_dense_kernel(
    const __grid_constant__ NvFp4TmaDesc a_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int w_groups,
    float alpha,
    StreamkWorkspace ws)
{
    constexpr int kNS = 3;
    constexpr int kTileN = TileN;
    constexpr int kProdThreads = 128;
    constexpr int kMPerWarp = TileM / 32;      // 4 for 128, 2 for 64
    constexpr int kNPairs = TileN / 64;        // 4 for 256, 2 for 128
    constexpr int kNBlks = kNPairs * 2;        // 8 for 256, 4 for 128
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;  // 8 (NV4), 4 (MX4), 2 (MX8)
    constexpr int kWsStagesPerTma = Policy::kWsStagesPerTma;
    constexpr int kWsMask = kWsStagesPerTma - 1;

    const int m_tiles = (M + TileM - 1) / TileM;
    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = K >> Policy::kStageKShift;
    const int total_units = m_tiles * n_tiles;
    const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                          ? static_cast<int>(gridDim.x)
                          : ws.max_ctas;
    const int cta = static_cast<int>(blockIdx.x);
    if (total_units <= 0 || k_tiles <= 0 || max_p <= 0 || cta >= max_p) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    const int full_waves = total_units / max_p;
    const int rem_units = total_units - full_waves * max_p;
    int dp_units = 0;
    // For large TMA tiles (64x256 / 128x256), only Stream-K split when K is deep
    // (k_tiles >= 36, e.g. mtp_down K=9216) and unit count is small (< max_p / 2);
    // for narrow TileN=64, allow Stream-K down to k_tiles >= 16 so small-M narrow-N
    // shapes saturate all SMs. Otherwise pure DP avoids partial_acc traffic.
    constexpr int kMinSkKTiles = (kTileN == 64) ? 16 : 36;
    if (k_tiles < kMinSkKTiles || total_units * 2 >= max_p || rem_units * 4 >= max_p * 3) {
        dp_units = total_units;
    } else if (full_waves >= 1) {
        dp_units = full_waves * max_p;
    }
    const int sk_units = total_units - dp_units;
    const int W_sk = sk_units * k_tiles;
    int P_sk = 0;
    if (sk_units > 0) {
        const int work_p = (W_sk + 5) / 6;
        const int clamped_p = (work_p < W_sk) ? work_p : W_sk;
        const int split_cap_p = sk_units * 4;
        P_sk = (max_p < clamped_p) ? max_p : clamped_p;
        if (P_sk > split_cap_p) {
            P_sk = split_cap_p;
        }
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4TmaShared<TileM, kNS, kTileN>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.full[s], kProdThreads + 1);
            tma_mbar_init(&sh.empty[s], 8);
        }
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();

    const int ld_scale = K >> Policy::kScaleShift;

    if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
        const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
        const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
        const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);

        // Wait for prior kernel's activation writes once before the K-loop (zero K-loop overhead).
        arbi_pdl_wait();
        int g_ks = 0;
        int ws_seq = 0;
        [[maybe_unused]] int b_seq = 0;
        auto produce_slice = [&](int m_start, int m_valid, int n0, int k0, int k1) {
            const bool a_sc_ok = (tid < TileM) && (tid < m_valid);
            const uint8_t* as_base =
                a_sc_ok ? (a_scale + static_cast<int64_t>(m_start + tid) * ld_scale) : nullptr;
            const int wn0 = n0 + tid;
            const int wn1 = n0 + tid + 128;

            #pragma unroll 1
            for (int ks = k0; ks < k1; ++ks) {
                const int stage = g_ks % kNS;
                tma_mbar_wait(&sh.empty[stage], 1u ^ ((g_ks / kNS) & 1u));
                const bool load_b = (!Policy::kIsW4A8) || (ks == k0) || ((ks & 1) == 0);
                int b_slot = stage;
                if constexpr (Policy::kIsW4A8) {
                    if (load_b) {
                        b_slot = b_seq % kNS;
                        ++b_seq;
                    }
                }
                const bool load_ws = UseWScaleTma && ((ks == k0) || ((ks & kWsMask) == 0));
                int sc_slot = 0;
                if (load_ws) {
                    sc_slot = ws_seq & 3;
                    ++ws_seq;
                }
                if (tid == 0) {
                    constexpr uint32_t kTxACode = static_cast<uint32_t>(TileM * 64);
                    constexpr uint32_t kTxBCode = static_cast<uint32_t>(kTileN * 64);
                    constexpr uint32_t kTxBScale = static_cast<uint32_t>(kTileN * 16);
                    tma_mbar_expect_tx(
                        &sh.full[stage],
                        kTxACode + (load_b ? kTxBCode : 0u) + (load_ws ? kTxBScale : 0u));
                    tma_load_3d(sh.a_codes[stage], ac_map, ks * 64, m_start, 0, &sh.full[stage]);
                    if (load_b) {
                        const int c0_b = Policy::kIsW4A8 ? ((ks & ~1) * 32) : (ks * 64);
                        tma_load_3d(sh.b_codes[b_slot], wc_map, c0_b, n0, 0, &sh.full[stage]);
                        if constexpr (kTileN == 256) {
                            tma_load_3d(
                                sh.b_codes[b_slot] + 128 * 64, wc_map, c0_b, n0 + 128, 0,
                                &sh.full[stage]);
                        }
                    }
                    if constexpr (UseWScaleTma) {
                        if (load_ws) {
                            const int c0_sc = (ks & ~kWsMask) * kScaleBytesStage;
                            tma_load_3d(
                                sh.b_scales.tma[sc_slot], ws_map, c0_sc, n0, 0, &sh.full[stage]);
                            if constexpr (kTileN == 256) {
                                tma_load_3d(
                                    sh.b_scales.tma[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + 128, 0,
                                    &sh.full[stage]);
                            }
                        }
                    }
                }
                if (a_sc_ok) {
                    copy_scale_stage<kScaleBytesStage>(
                        sh.a_scales[stage] + tid * kNvFp4ScaleSlotBytes,
                        as_base + ks * kScaleBytesStage);
                }
                if constexpr (!UseWScaleTma) {
                    if (tid < kTileN && wn0 < N) {
                        copy_scale_stage<kScaleBytesStage>(
                            sh.b_scales.cp[stage] + tid * kNvFp4ScaleSlotBytes,
                            w_scale + static_cast<int64_t>(wn0) * ld_scale +
                                ks * kScaleBytesStage);
                    }
                    if constexpr (kTileN == 256) {
                        if (wn1 < N) {
                            copy_scale_stage<kScaleBytesStage>(
                                sh.b_scales.cp[stage] + (tid + 128) * kNvFp4ScaleSlotBytes,
                                w_scale + static_cast<int64_t>(wn1) * ld_scale +
                                    ks * kScaleBytesStage);
                        }
                    }
                }
                if constexpr (kScaleBytesStage >= 4) {
                    tma_cp_mbar_arrive(&sh.full[stage]);
                } else {
                    tma_mbar_arrive(&sh.full[stage]);
                }
                ++g_ks;
            }
        };

        for (int u = cta; u < dp_units; u += max_p) {
            const int m_start = (u / n_tiles) * TileM;
            const int m_valid = (m_start + TileM < M) ? TileM : (M - m_start);
            const int n0 = (u % n_tiles) * kTileN;
            produce_slice(m_start, m_valid, n0, 0, k_tiles);
        }
        if (P_sk > 0 && cta < P_sk) {
            const int a0 = static_cast<int>(cta_start(cta, W_sk, P_sk));
            const int a1 = static_cast<int>(cta_start(cta + 1, W_sk, P_sk));
            int pos = a0;
            while (pos < a1) {
                const int sk_u = pos / k_tiles;
                const int p_u = sk_u * k_tiles;
                const int s0 = pos - p_u;
                const int rem = a1 - p_u;
                const int s1 = (rem < k_tiles) ? rem : k_tiles;
                const int u = dp_units + sk_u;
                const int m_start = (u / n_tiles) * TileM;
                const int m_valid = (m_start + TileM < M) ? TileM : (M - m_start);
                const int n0 = (u % n_tiles) * kTileN;
                produce_slice(m_start, m_valid, n0, s0, s1);
                pos = p_u + s1;
            }
        }
        arbi_pdl_release();
        return;
    }

    // 8 Consumer Warps (256 threads)
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
    arbi_pdl_wait();
    const int ct = tid - kProdThreads;
    const int lane = ct & 31;
    const int warp = ct >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int m0 = warp_m * (kMPerWarp * 16);
    const int g = lane >> 2;
    const int mi = lane >> 3;
    const int ri = lane & 7;
    const int la_row = m0 + ri + ((mi & 1) << 3);
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;
    const int sfa_row = m0 + g + ((lane & 1) << 3);

    uint32_t a_off[2], b_off[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }

    RegStoreBf16Epilogue<TileM, kTileN, 2, 4> epilogue{
        out, a_gs, w_gs, bias, N, M, w_groups, 0, alpha};

    int g_ks = 0;
    int ws_seq = 0;
    [[maybe_unused]] int b_seq = 0;
    auto consume_slice = [&](int m_valid, int n0, int k0, int k1,
                             float (&acc)[kMPerWarp][kNBlks][4]) {
        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            #pragma unroll
            for (int nb = 0; nb < kNBlks; ++nb) {
                acc[m_i][nb][0] = 0.0f;
                acc[m_i][nb][1] = 0.0f;
                acc[m_i][nb][2] = 0.0f;
                acc[m_i][nb][3] = 0.0f;
            }
        }
        int live_cnt = (m_valid - m0 + 15) >> 4;
        if (live_cnt > kMPerWarp) {
            live_cnt = kMPerWarp;
        }
        if (live_cnt < 0 || n0 + warp_n * (kNPairs * 16) >= N) {
            live_cnt = 0;
        }
        if (live_cnt == 0) {
            #pragma unroll 1
            for (int ks = k0; ks < k1; ++ks) {
                const int stage = g_ks % kNS;
                if constexpr (Policy::kIsW4A8) {
                    if ((ks == k0) || ((ks & 1) == 0)) {
                        ++b_seq;
                    }
                }
                if (UseWScaleTma && ((ks == k0) || ((ks & kWsMask) == 0))) {
                    ++ws_seq;
                }
                tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                tma_fence_async_reads();
                __syncwarp();
                if (lane == 0) {
                    tma_mbar_arrive(&sh.empty[stage]);
                }
                ++g_ks;
            }
            return;
        }

        const auto run_live = [&](const auto lm_tag) {
            constexpr int kLM = decltype(lm_tag)::value;
            [[maybe_unused]] int sc_slot = (ws_seq > 0) ? ((ws_seq - 1) & 3) : 0;
            [[maybe_unused]] int b_slot = (b_seq > 0) ? ((b_seq - 1) % kNS) : 0;
            #pragma unroll 1
            for (int ks = k0; ks < k1; ++ks) {
                const int stage = g_ks % kNS;
                if constexpr (Policy::kIsW4A8) {
                    if ((ks == k0) || ((ks & 1) == 0)) {
                        b_slot = b_seq % kNS;
                        ++b_seq;
                    }
                }
                if constexpr (UseWScaleTma) {
                    if ((ks == k0) || ((ks & kWsMask) == 0)) {
                        sc_slot = ws_seq & 3;
                        ++ws_seq;
                    }
                }
                tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);

                const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                const uint32_t b_base_sm =
                    smem_u32addr(sh.b_codes[Policy::kIsW4A8 ? b_slot : stage]);

                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t bf[kNPairs][4];
                    uint32_t sfb0[kNPairs], sfb1[kNPairs];
                    #pragma unroll
                    for (int p = 0; p < kNPairs; ++p) {
                        const int bb = warp_n * (kNPairs * 16) + p * 16;
                        if constexpr (Policy::kIsW4A8) {
                            uint32_t bf_raw_p[4];
                            const uint32_t b_off_ks = (ks & 1) ? b_off[1] : b_off[0];
                            nvfp4_ldmatrix_x4_u32(bf_raw_p, b_base_sm + b_off_ks + bb * 64);
                            Policy::unpack_b_quad(bf_raw_p[s], bf[p][0], bf[p][1]);
                            Policy::unpack_b_quad(bf_raw_p[2 + s], bf[p][2], bf[p][3]);
                        } else {
                            nvfp4_ldmatrix_x4_u32(bf[p], b_base_sm + b_off[s] + bb * 64);
                        }
                        if constexpr (UseWScaleTma) {
                            const uint8_t* bs_sc =
                                sh.b_scales.tma[sc_slot] + ((ks & kWsMask) * kScaleBytesStage);
                            sfb0[p] = Policy::load_scale_step(bs_sc + (bb + g) * 16, s);
                            sfb1[p] = Policy::load_scale_step(bs_sc + (bb + 8 + g) * 16, s);
                        } else {
                            const uint8_t* bs_sc = sh.b_scales.cp[stage];
                            sfb0[p] = Policy::load_scale_step(
                                bs_sc + (bb + g) * kNvFp4ScaleSlotBytes, s);
                            sfb1[p] = Policy::load_scale_step(
                                bs_sc + (bb + 8 + g) * kNvFp4ScaleSlotBytes, s);
                        }
                    }
                    #pragma unroll
                    for (int m_i = 0; m_i < kLM; ++m_i) {
                        uint32_t af[4];
                        nvfp4_ldmatrix_x4_u32(af, a_base + a_off[s] + m_i * 16 * 64);
                        const uint32_t sfa_s = Policy::load_scale_step(
                            sh.a_scales[stage] + (sfa_row + m_i * 16) * kNvFp4ScaleSlotBytes, s);
                        #pragma unroll
                        for (int p = 0; p < kNPairs; ++p) {
                            Policy::mma_inplace(
                                acc[m_i][2 * p], af, bf[p][0], bf[p][1], sfa_s, sfb0[p]);
                            Policy::mma_inplace(
                                acc[m_i][2 * p + 1], af, bf[p][2], bf[p][3], sfa_s, sfb1[p]);
                        }
                    }
                }
                tma_fence_async_reads();
                __syncwarp();
                if (lane == 0) {
                    tma_mbar_arrive(&sh.empty[stage]);
                }
                ++g_ks;
            }
        };
        tma_with_live<kMPerWarp>(live_cnt, run_live);
    };

    for (int u = cta; u < dp_units; u += max_p) {
        const int m_tile = u / n_tiles;
        const int n_tile = u % n_tiles;
        const int m_start = m_tile * TileM;
        const int n_start = n_tile * kTileN;
        const DenseUnit unit{
            m_tile, n_tile, m_start, (m_start + TileM < M) ? (m_start + TileM) : M,
            n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
        float acc[kMPerWarp][kNBlks][4];
        consume_slice(unit.m_end - unit.m_start, n_start, 0, k_tiles, acc);
        epilogue(unit, acc, ct);
    }
    if (P_sk > 0 && cta < P_sk) {
        const int a0 = static_cast<int>(cta_start(cta, W_sk, P_sk));
        const int a1 = static_cast<int>(cta_start(cta + 1, W_sk, P_sk));
        int pos = a0;
        while (pos < a1) {
            const int sk_u = pos / k_tiles;
            const int p_u = sk_u * k_tiles;
            const int s0 = pos - p_u;
            const int rem = a1 - p_u;
            const int s1 = (rem < k_tiles) ? rem : k_tiles;
            const int u = dp_units + sk_u;
            const int m_tile = u / n_tiles;
            const int n_tile = u % n_tiles;
            const int m_start = m_tile * TileM;
            const int n_start = n_tile * kTileN;
            const DenseUnit unit{
                m_tile, n_tile, m_start, (m_start + TileM < M) ? (m_start + TileM) : M,
                n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
            float acc[kMPerWarp][kNBlks][4];
            consume_slice(unit.m_end - unit.m_start, n_start, s0, s1, acc);
            const int i0 = cta_of(p_u, W_sk, P_sk);
            const int i1 = cta_of(p_u + k_tiles - 1, W_sk, P_sk);
            arbi::streamk::detail::finish_unit_reg_256<TileM, kTileN, 2, 4, kDefaultFanIn>(
                unit, cta, i0, i1, p_u, W_sk, P_sk, ws, acc, sh.s_x, sh.s_flag, ct, epilogue);
            pos = p_u + s1;
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Dedicated Zero-Spill Whole-Unit DP 3D-TMA + Warp-Specialized MoE Kernel
// Used when ceil(M_total / TileM) * n_tiles >= grid_ctas (100% static, 0 syncs).
// Eliminates Stream-K register pressure -> 0 spills on TileM=128, continuous
// 3-stage inter-unit TMA overlap, adaptive per-unit 32/64/128 M-bucketing,
// and PDL (arbi_pdl_wait / arbi_pdl_release).
// ---------------------------------------------------------------------------
template <
    int TileM,
    bool UseWScaleTma,
    int EpilogueMode,
    typename Policy = MmaPolicyNvFp4,
    int Terms = 1>
__global__ void __launch_bounds__(384, 1) streamk_nvfp4_tma_moe_dp_kernel(
    const __grid_constant__ NvFp4TmaDesc a_code_desc,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_32,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_64,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
    constexpr int kNS = 3;
    constexpr int kTileN = 256;
    constexpr int kCH = 128;
    constexpr int kProdThreads = 128;
    constexpr int kMPerWarp = TileM / 32;  // 1 for 32, 2 for 64, 4 for 128
    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);
    constexpr bool kTwoTerm = (Terms == 2);
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    static_assert(!(kTwoTerm && Policy::kIsW4A8), "Terms=2 is for NVFP4/MXFP4, not W4A8");
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;
    constexpr int kWsStagesPerTma = Policy::kWsStagesPerTma;
    constexpr int kWsMask = kWsStagesPerTma - 1;

    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = K >> Policy::kStageKShift;
    const int P_dp = static_cast<int>(gridDim.x);
    const int cta = static_cast<int>(blockIdx.x);
    if (num_experts <= 0 || n_tiles <= 0 || k_tiles <= 0 || cta >= P_dp) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4TmaShared<TileM, kNS, kTileN>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNumWarps = 12;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.full[s], kProdThreads + 1);
            tma_mbar_init(&sh.empty[s], 8);
        }
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    arbi_pdl_wait();

    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += 384) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        sh.s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    int total_m_tiles = 0;
    #pragma unroll
    for (int w_i = 0; w_i < kNumWarps; ++w_i) {
        total_m_tiles += static_cast<int>(sh.s_wsum[w_i]);
    }
    const int total_units_i = total_m_tiles * n_tiles;
    if (total_units_i <= 0) {
        arbi_pdl_release();
        return;
    }

    const int ld_scale = K >> Policy::kScaleShift;
    const int64_t a_scale_plane_stride = static_cast<int64_t>(M_total) * ld_scale;
    const int pair = kFused ? (N >> 1) : kCH;
    const int half2 = kFused ? pair : kCH;
    const int64_t scale_e_stride = static_cast<int64_t>(N) * ld_scale;

    auto advance_expert = [&](int& e_cur, int& e_u0, int& e_u1, int& t_off, int& t_cnt,
                              int target_u) {
        while (target_u >= e_u1) {
            e_u0 = e_u1;
            ++e_cur;
            t_off = expert_offsets[e_cur];
            t_cnt = expert_offsets[e_cur + 1] - t_off;
            if (t_cnt > 0) {
                e_u1 += ((t_cnt + TileM - 1) / TileM) * n_tiles;
            }
        }
    };

    if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
        const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
        const CUtensorMap* ac_map_32 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_32);
        const CUtensorMap* ac_map_64 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_64);
        const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
        const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
        int g_ks = 0;
        int ws_seq = 0;
        [[maybe_unused]] int b_seq = 0;
        int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

        for (int u = cta; u < total_units_i; u += P_dp) {
            advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
            const int local_u = u - e_u0;
            const int m_tile = local_u / n_tiles;
            const int n_tile = local_u % n_tiles;
            const int m_start = m_tile * TileM;
            const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
            const int row_base = t_off + m_start;
            const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

            const bool use_a32 = (TileM > 32) && (m_valid <= 32);
            const bool use_a64 = (TileM == 128) && (!use_a32) && (m_valid <= 64);
            const CUtensorMap* ac_use = use_a32 ? ac_map_32 : (use_a64 ? ac_map_64 : ac_map);
            const uint32_t tx_a = use_a32 ? (32u * 64u)
                                          : (use_a64 ? (64u * 64u)
                                                     : static_cast<uint32_t>(TileM * 64));

            const bool a_sc_ok = (tid < TileM) && (tid < m_valid);
            const uint8_t* as_base =
                a_sc_ok ? (a_scale + static_cast<int64_t>(row_base + tid) * ld_scale) : nullptr;
            const uint8_t* ws_e = w_scale + static_cast<int64_t>(e_cur) * scale_e_stride;
            const int wn0 = n0 + tid;
            const int wn1 = n0 + half2 + tid;

            #pragma unroll 1
            for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                const int term = kTwoTerm ? (ks2 & 1) : 0;
                const int stage = g_ks % kNS;
                tma_mbar_wait(&sh.empty[stage], 1u ^ ((g_ks / kNS) & 1u));
                const bool load_b = kTwoTerm ? (term == 0) : ((!Policy::kIsW4A8) || ((ks & 1) == 0));
                int b_slot = stage;
                if constexpr (kTwoTerm || Policy::kIsW4A8) {
                    if (load_b) {
                        b_slot = b_seq % kNS;
                        ++b_seq;
                    }
                }
                const bool load_ws = UseWScaleTma && (term == 0) && ((ks & kWsMask) == 0);
                int sc_slot = 0;
                if (load_ws) {
                    sc_slot = ws_seq & 3;
                    ++ws_seq;
                }
                if (tid == 0) {
                    constexpr uint32_t kTxBCode = 2u * 128u * 64u;
                    constexpr uint32_t kTxBScale = 2u * 128u * 16u;
                    tma_mbar_expect_tx(
                        &sh.full[stage],
                        tx_a + (load_b ? kTxBCode : 0u) + (load_ws ? kTxBScale : 0u));
                    tma_load_3d(
                        sh.a_codes[stage], ac_use, ks * 64, row_base, term, &sh.full[stage]);
                    if (load_b) {
                        const int c0_b = Policy::kIsW4A8 ? ((ks & ~1) * 32) : (ks * 64);
                        tma_load_3d(
                            sh.b_codes[b_slot], wc_map, c0_b, n0, e_cur, &sh.full[stage]);
                        tma_load_3d(
                            sh.b_codes[b_slot] + 128 * 64, wc_map, c0_b, n0 + half2, e_cur,
                            &sh.full[stage]);
                    }
                    if constexpr (UseWScaleTma) {
                        if (load_ws) {
                            const int c0_sc = ks * kScaleBytesStage;
                            tma_load_3d(
                                sh.b_scales.tma[sc_slot], ws_map, c0_sc, n0, e_cur,
                                &sh.full[stage]);
                            tma_load_3d(
                                sh.b_scales.tma[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + half2,
                                e_cur, &sh.full[stage]);
                        }
                    }
                }
                if (a_sc_ok) {
                    copy_scale_stage<kScaleBytesStage>(
                        sh.a_scales[stage] + tid * kNvFp4ScaleSlotBytes,
                        as_base + (term ? a_scale_plane_stride : 0) + ks * kScaleBytesStage);
                }
                if constexpr (!UseWScaleTma) {
                    if (load_b) {
                        if (tid < kTileN && wn0 < N) {
                            copy_scale_stage<kScaleBytesStage>(
                                sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                    tid * kNvFp4ScaleSlotBytes,
                                ws_e + static_cast<int64_t>(wn0) * ld_scale +
                                    ks * kScaleBytesStage);
                        }
                        if (wn1 < N) {
                            copy_scale_stage<kScaleBytesStage>(
                                sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                    (tid + 128) * kNvFp4ScaleSlotBytes,
                                ws_e + static_cast<int64_t>(wn1) * ld_scale +
                                    ks * kScaleBytesStage);
                        }
                    }
                }
                if constexpr (kScaleBytesStage >= 4) {
                    tma_cp_mbar_arrive(&sh.full[stage]);
                } else {
                    tma_mbar_arrive(&sh.full[stage]);
                }
                ++g_ks;
            }
        }
        arbi_pdl_release();
        return;
    }

#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
    const int ct = tid - kProdThreads;
    const int c_lane = ct & 31;
    const int c_warp = ct >> 5;
    const int warp_m = c_warp >> 2;
    const int warp_n = c_warp & 3;
    const int g = c_lane >> 2;
    const int mi = c_lane >> 3;
    const int ri = c_lane & 7;
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;

    int b_base[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        b_base[p] = kFused ? ((p < 2 ? 0 : 128) + warp_n * 32 + (p & 1) * 16)
                           : (warp_n * 64 + p * 16);
    }
    uint32_t b_off[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }

    int g_ks = 0;
    int ws_seq = 0;
    [[maybe_unused]] int b_seq = 0;
    int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

    for (int u = cta; u < total_units_i; u += P_dp) {
        advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
        const int local_u = u - e_u0;
        const int m_tile = local_u / n_tiles;
        const int n_tile = local_u % n_tiles;
        const int m_start = m_tile * TileM;
        const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
        const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

        int eff_m_lim = kMPerWarp;
        if constexpr (TileM > 32) {
            if (m_valid <= 32) {
                eff_m_lim = 1;
            } else if constexpr (TileM == 128) {
                if (m_valid <= 64) {
                    eff_m_lim = 2;
                }
            }
        }
        const int eff_m0 = warp_m * (eff_m_lim * 16);
        const int la_row = eff_m0 + ri + ((mi & 1) << 3);
        const int sfa_row = eff_m0 + g + ((c_lane & 1) << 3);
        uint32_t a_off[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        }

        float acc[kMPerWarp][8][4];
        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                acc[m_i][nb][0] = 0.0f;
                acc[m_i][nb][1] = 0.0f;
                acc[m_i][nb][2] = 0.0f;
                acc[m_i][nb][3] = 0.0f;
            }
        }
        int live_cnt = (m_valid - eff_m0 + 15) >> 4;
        if (live_cnt > eff_m_lim) {
            live_cnt = eff_m_lim;
        }
        const int warp_col0 = kFused ? (n0 + warp_n * 32) : (n0 + warp_n * 64);
        if (live_cnt < 0 || warp_col0 >= (kFused ? pair : N)) {
            live_cnt = 0;
        }
        if (live_cnt == 0) {
            #pragma unroll 1
            for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                const int term = kTwoTerm ? (ks2 & 1) : 0;
                const int stage = g_ks % kNS;
                if constexpr (kTwoTerm || Policy::kIsW4A8) {
                    if (kTwoTerm ? (term == 0) : ((ks & 1) == 0)) {
                        ++b_seq;
                    }
                }
                if (UseWScaleTma && (term == 0) && ((ks & kWsMask) == 0)) {
                    ++ws_seq;
                }
                tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                tma_fence_async_reads();
                __syncwarp();
                if (c_lane == 0) {
                    tma_mbar_arrive(&sh.empty[stage]);
                }
                ++g_ks;
            }
        } else {
            const auto run_live = [&](const auto lm_tag) {
                constexpr int kLM = decltype(lm_tag)::value;
                [[maybe_unused]] int sc_slot = (ws_seq > 0) ? ((ws_seq - 1) & 3) : 0;
                [[maybe_unused]] int b_slot = (b_seq > 0) ? ((b_seq - 1) % kNS) : 0;
                #pragma unroll 1
                for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                    const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                    const int term = kTwoTerm ? (ks2 & 1) : 0;
                    const int stage = g_ks % kNS;
                    if constexpr (kTwoTerm || Policy::kIsW4A8) {
                        if (kTwoTerm ? (term == 0) : ((ks & 1) == 0)) {
                            b_slot = b_seq % kNS;
                            ++b_seq;
                        }
                    }
                    if constexpr (UseWScaleTma) {
                        if ((term == 0) && ((ks & kWsMask) == 0)) {
                            sc_slot = ws_seq & 3;
                            ++ws_seq;
                        }
                    }
                    tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                    const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                    const uint32_t b_base_sm =
                        smem_u32addr(sh.b_codes[(kTwoTerm || Policy::kIsW4A8) ? b_slot : stage]);

                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        uint32_t bf[4][4];
                        uint32_t sfb0[4], sfb1[4];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            if constexpr (Policy::kIsW4A8) {
                                uint32_t bf_raw_p[4];
                                const uint32_t b_off_ks = (ks & 1) ? b_off[1] : b_off[0];
                                nvfp4_ldmatrix_x4_u32(
                                    bf_raw_p, b_base_sm + b_off_ks + b_base[p] * 64);
                                Policy::unpack_b_quad(bf_raw_p[s], bf[p][0], bf[p][1]);
                                Policy::unpack_b_quad(bf_raw_p[2 + s], bf[p][2], bf[p][3]);
                            } else {
                                nvfp4_ldmatrix_x4_u32(
                                    bf[p], b_base_sm + b_off[s] + b_base[p] * 64);
                            }
                            if constexpr (UseWScaleTma) {
                                const uint8_t* bs_sc =
                                    sh.b_scales.tma[sc_slot] + ((ks & kWsMask) * kScaleBytesStage);
                                sfb0[p] = Policy::load_scale_step(bs_sc + (b_base[p] + g) * 16, s);
                                sfb1[p] =
                                    Policy::load_scale_step(bs_sc + (b_base[p] + 8 + g) * 16, s);
                            } else {
                                const uint8_t* bs_sc = sh.b_scales.cp[kTwoTerm ? b_slot : stage];
                                sfb0[p] = Policy::load_scale_step(
                                    bs_sc + (b_base[p] + g) * kNvFp4ScaleSlotBytes, s);
                                sfb1[p] = Policy::load_scale_step(
                                    bs_sc + (b_base[p] + 8 + g) * kNvFp4ScaleSlotBytes, s);
                            }
                        }
                        #pragma unroll
                        for (int m_i = 0; m_i < kLM; ++m_i) {
                            uint32_t af[4];
                            nvfp4_ldmatrix_x4_u32(af, a_base + a_off[s] + m_i * 16 * 64);
                            const uint32_t sfa_s = Policy::load_scale_step(
                                sh.a_scales[stage] + (sfa_row + m_i * 16) * kNvFp4ScaleSlotBytes,
                                s);
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                Policy::mma_inplace(
                                    acc[m_i][2 * p], af, bf[p][0], bf[p][1], sfa_s, sfb0[p]);
                                Policy::mma_inplace(
                                    acc[m_i][2 * p + 1], af, bf[p][2], bf[p][3], sfa_s, sfb1[p]);
                            }
                        }
                    }
                    tma_fence_async_reads();
                    __syncwarp();
                    if (c_lane == 0) {
                        tma_mbar_arrive(&sh.empty[stage]);
                    }
                    ++g_ks;
                }
            };
            tma_with_live<kMPerWarp>(live_cnt, run_live);
        }

        if (u + P_dp >= total_units_i) {
            arbi_pdl_release();
        }
        const int n_start = n_tile * kTileN;
        const MoeUnit unit{
            e_cur, t_off, t_cnt, m_tile, n_tile, m_start, m_start + m_valid,
            n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
        if constexpr (EpilogueMode == 0) {
            RegStoreBf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 1) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false> ep{
                out, a_gs, w_gs, N >> 1, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 3) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, true> ep{
                out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 4) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false, float> ep{
                reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 5) {
            RegClampedRelu2Bf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, N, M_total, w_groups, act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 6) {
            RegClampedRelu2MxFp8Epilogue<TileM, kTileN, 2, 4> ep{
                reinterpret_cast<uint8_t*>(out),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(routing_weights)),
                a_gs, w_gs, N, M_total, w_groups, act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 7) {
            RegFusedSiluMulNvFp4Epilogue<TileM, kTileN, 2, 4, Terms> ep{
                reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1, w_groups,
                act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else {
            RegWeightedScatterAddBf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, token_ids, routing_weights, N, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        }
    }
    if (cta >= total_units_i) {
        arbi_pdl_release();
    }
}

// ---------------------------------------------------------------------------
// All-TMA (a_code + b_code + a_scale + b_scale) Zero-Spill Whole-Unit DP MoE
// Kernel for Blackwell sm_120a / sm_121a:
//   - Requires (K & 255) == 0 and 16B-aligned a_scale / w_scale (even k_tiles).
//   - Warpgroup 0 (128 threads) drops to 24 regs; only tid==0 issues 3D-TMA
//     loads -> 1 mbarrier arrival per stage (down from 129) and zero cp.async!
//   - Warpgroups 1-2 (256 consumer threads) get 240 regs -> 0 spills on TM=128.
//   - Terms=2, TileM=128 uses asymmetric 3-stage B + 4 single-term A slots
//     (NvFp4TmaMoeDpSharedT2_128, 98.3 KiB <= 99 KiB) for full 3-stage B overlap.
//   - Double-buffered af[2][4] + sfa[2] hides ldmatrix.x4 latency behind MMAs.
//   - L2::evict_first cache hint on streaming weights in ep2 / single-M experts.
//   - Caches expert_offsets[0..num_experts] in SMEM when num_experts < 512.
// ---------------------------------------------------------------------------
template <
    int TileM,
    int EpilogueMode,
    typename Policy = MmaPolicyNvFp4,
    int Terms = 1>
__global__ void __launch_bounds__(384, 1) streamk_nvfp4_tma_moe_dp_fast_kernel(
    const __grid_constant__ NvFp4TmaDesc a_code_desc,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_32,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_64,
    const __grid_constant__ NvFp4TmaDesc a_scale_desc,
    const __grid_constant__ NvFp4TmaDesc a_scale_desc_32,
    const __grid_constant__ NvFp4TmaDesc a_scale_desc_64,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const float* __restrict__ a_gs,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    static_assert(Policy::kWsStagesPerTma == 2, "dp_fast_kernel expects NVFP4 (2 stages per 16B TMA)");
    constexpr int kNS = (Terms == 2 && TileM == 128) ? 2 : 3;
    constexpr int kTileN = 256;
    constexpr int kCH = 128;
    constexpr int kProdThreads = 128;
    constexpr int kMPerWarp = TileM / 32;  // 1 for 32, 2 for 64, 4 for 128
    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;  // 8

    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = K >> Policy::kStageKShift;
    const int P_dp = static_cast<int>(gridDim.x);
    const int cta = static_cast<int>(blockIdx.x);
    if (num_experts <= 0 || n_tiles <= 0 || k_tiles <= 0 || cta >= P_dp) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4TmaMoeDpShared<TileM, kNS, Terms>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNumWarps = 12;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.full[s], 1);
            tma_mbar_init(&sh.empty[s], 8);
        }
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    arbi_pdl_wait();

    const bool use_smem_eoff = (num_experts < kMoeSmemMaxExperts);
    if (use_smem_eoff) {
        for (int e = tid; e <= num_experts; e += 384) {
            sh.s_eoff[e] = expert_offsets[e];
        }
    }
    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += 384) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        sh.s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    int total_m_tiles = 0;
    #pragma unroll
    for (int w_i = 0; w_i < kNumWarps; ++w_i) {
        total_m_tiles += static_cast<int>(sh.s_wsum[w_i]);
    }
    const int total_units_i = total_m_tiles * n_tiles;
    if (total_units_i <= 0) {
        arbi_pdl_release();
        return;
    }

    const int32_t* eoff_ptr = use_smem_eoff ? sh.s_eoff : expert_offsets;
    const int pair = kFused ? (N >> 1) : kCH;
    const int half2 = kFused ? pair : kCH;

    auto advance_expert = [&](int& e_cur, int& e_u0, int& e_u1, int& t_off, int& t_cnt,
                              int target_u) {
        while (target_u >= e_u1) {
            e_u0 = e_u1;
            ++e_cur;
            t_off = eoff_ptr[e_cur];
            t_cnt = eoff_ptr[e_cur + 1] - t_off;
            if (t_cnt > 0) {
                e_u1 += ((t_cnt + TileM - 1) / TileM) * n_tiles;
            }
        }
    };

    if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
#endif
        if (tid != 0) {
            return;
        }
        const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
        const CUtensorMap* ac_map_32 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_32);
        const CUtensorMap* ac_map_64 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_64);
        const CUtensorMap* as_map = reinterpret_cast<const CUtensorMap*>(&a_scale_desc);
        const CUtensorMap* as_map_32 = reinterpret_cast<const CUtensorMap*>(&a_scale_desc_32);
        const CUtensorMap* as_map_64 = reinterpret_cast<const CUtensorMap*>(&a_scale_desc_64);
        const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
        const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
        int g_ks = 0;
        int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

        for (int u = cta; u < total_units_i; u += P_dp) {
            advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
            const int local_u = u - e_u0;
            const int m_tile = local_u / n_tiles;
            const int n_tile = local_u % n_tiles;
            const int m_start = m_tile * TileM;
            const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
            const int row_base = t_off + m_start;
            const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

            const bool use_a32 = (TileM > 32) && (m_valid <= 32);
            const bool use_a64 = (TileM == 128) && (!use_a32) && (m_valid <= 64);
            const CUtensorMap* ac_use = use_a32 ? ac_map_32 : (use_a64 ? ac_map_64 : ac_map);
            const CUtensorMap* as_use = use_a32 ? as_map_32 : (use_a64 ? as_map_64 : as_map);
            const uint32_t tx_a = use_a32 ? (32u * 64u)
                                          : (use_a64 ? (64u * 64u)
                                                     : static_cast<uint32_t>(TileM * 64));
            const uint32_t tx_as = use_a32 ? (32u * 16u)
                                           : (use_a64 ? (64u * 16u)
                                                      : static_cast<uint32_t>(TileM * 16));

            constexpr uint32_t kTxBCode = 2u * 128u * 64u;
            constexpr uint32_t kTxBScale = 2u * 128u * 16u;

            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                const uint32_t phase = 1u ^ (((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u);
                tma_mbar_wait(&sh.empty[stage], phase);

                const bool load_sc = ((ks & 1) == 0);
                const int sc_slot = (kNS == 2) ? ((g_ks >> 1) & 1) : ((g_ks >> 1) % 3);

                tma_mbar_expect_tx(
                    &sh.full[stage],
                    static_cast<uint32_t>(Terms) * tx_a + kTxBCode +
                        (load_sc ? (static_cast<uint32_t>(Terms) * tx_as + kTxBScale) : 0u));

                #pragma unroll
                for (int t = 0; t < Terms; ++t) {
                    tma_load_3d(
                        sh.a_codes[stage] + t * (TileM * 64), ac_use, ks * 64, row_base, t,
                        &sh.full[stage]);
                }
                tma_load_3d(sh.b_codes[stage], wc_map, ks * 64, n0, e_cur, &sh.full[stage]);
                tma_load_3d(
                    sh.b_codes[stage] + 128 * 64, wc_map, ks * 64, n0 + half2, e_cur,
                    &sh.full[stage]);

                if (load_sc) {
                    const int c0_sc = ks * kScaleBytesStage;
                    #pragma unroll
                    for (int t = 0; t < Terms; ++t) {
                        tma_load_3d(
                            sh.a_scales[sc_slot] + t * (TileM * 16), as_use, c0_sc, row_base, t,
                            &sh.full[stage]);
                    }
                    tma_load_3d(
                        sh.b_scales[sc_slot], ws_map, c0_sc, n0, e_cur, &sh.full[stage]);
                    tma_load_3d(
                        sh.b_scales[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + half2, e_cur,
                        &sh.full[stage]);
                }
                ++g_ks;
            }
        }
        arbi_pdl_release();
        return;
    }

#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
#endif
    const int ct = tid - kProdThreads;
    const int c_lane = ct & 31;
    const int c_warp = ct >> 5;
    const int warp_m = c_warp >> 2;
    const int warp_n = c_warp & 3;
    const int g = c_lane >> 2;
    const int mi = c_lane >> 3;
    const int ri = c_lane & 7;
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;

    int b_base[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        b_base[p] = kFused ? ((p < 2 ? 0 : 128) + warp_n * 32 + (p & 1) * 16)
                           : (warp_n * 64 + p * 16);
    }
    uint32_t b_off[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }

    int g_ks = 0;
    int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

    for (int u = cta; u < total_units_i; u += P_dp) {
        advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
        const int local_u = u - e_u0;
        const int m_tile = local_u / n_tiles;
        const int n_tile = local_u % n_tiles;
        const int m_start = m_tile * TileM;
        const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
        const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

        int eff_m_lim = kMPerWarp;
        if constexpr (TileM > 32) {
            if (m_valid <= 32) {
                eff_m_lim = 1;
            } else if constexpr (TileM == 128) {
                if (m_valid <= 64) {
                    eff_m_lim = 2;
                }
            }
        }
        const int eff_m0 = warp_m * (eff_m_lim * 16);
        const int la_row = eff_m0 + ri + ((mi & 1) << 3);
        const int sfa_row = eff_m0 + g + ((c_lane & 1) << 3);
        uint32_t a_off[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        }

        float acc[kMPerWarp][8][4];
        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                acc[m_i][nb][0] = 0.0f;
                acc[m_i][nb][1] = 0.0f;
                acc[m_i][nb][2] = 0.0f;
                acc[m_i][nb][3] = 0.0f;
            }
        }
        int live_cnt = (m_valid - eff_m0 + 15) >> 4;
        if (live_cnt > eff_m_lim) {
            live_cnt = eff_m_lim;
        }
        const int warp_col0 = kFused ? (n0 + warp_n * 32) : (n0 + warp_n * 64);
        if (live_cnt < 0 || warp_col0 >= (kFused ? pair : N)) {
            live_cnt = 0;
        }
        if (live_cnt == 0) {
            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                const uint32_t phase = ((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u;
                tma_mbar_wait(&sh.full[stage], phase);
                tma_fence_async_reads();
                __syncwarp();
                if (c_lane == 0) {
                    tma_mbar_arrive(&sh.empty[stage]);
                }
                ++g_ks;
            }
        } else {
            const auto run_live = [&](const auto lm_tag) {
                constexpr int kLM = decltype(lm_tag)::value;
                auto run_term_m = [&](uint32_t a_base_t, const uint8_t* as_sc_t, int s,
                                      const uint32_t (&bf)[4][4], const uint32_t (&sfb0)[4],
                                      const uint32_t (&sfb1)[4]) {
                    uint32_t af[2][4];
                    uint32_t sfa[2];
                    nvfp4_ldmatrix_x4_u32(af[0], a_base_t + a_off[s]);
                    sfa[0] = Policy::load_scale_step(as_sc_t + sfa_row * 16, s);
                    #pragma unroll
                    for (int m_i = 0; m_i < kLM; ++m_i) {
                        if constexpr (kLM > 1) {
                            if (m_i + 1 < kLM) {
                                nvfp4_ldmatrix_x4_u32(
                                    af[(m_i + 1) & 1],
                                    a_base_t + a_off[s] + (m_i + 1) * 16 * 64);
                                sfa[(m_i + 1) & 1] = Policy::load_scale_step(
                                    as_sc_t + (sfa_row + (m_i + 1) * 16) * 16, s);
                            }
                        }
                        const int cur = m_i & 1;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            Policy::mma_inplace(
                                acc[m_i][2 * p], af[cur], bf[p][0], bf[p][1], sfa[cur], sfb0[p]);
                            Policy::mma_inplace(
                                acc[m_i][2 * p + 1], af[cur], bf[p][2], bf[p][3], sfa[cur],
                                sfb1[p]);
                        }
                    }
                };

                #pragma unroll 1
                for (int ks = 0; ks < k_tiles; ++ks) {
                    const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                    const uint32_t phase = ((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u;
                    const int sc_slot = (kNS == 2) ? ((g_ks >> 1) & 1) : ((g_ks >> 1) % 3);
                    const int sc_half = (ks & 1) * kScaleBytesStage;
                    tma_mbar_wait(&sh.full[stage], phase);

                    const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                    const uint32_t b_base_sm = smem_u32addr(sh.b_codes[stage]);
                    const uint8_t* bs_sc = sh.b_scales[sc_slot] + sc_half;
                    const uint8_t* as_sc = sh.a_scales[sc_slot] + sc_half;

                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        uint32_t bf[4][4];
                        uint32_t sfb0[4], sfb1[4];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            nvfp4_ldmatrix_x4_u32(
                                bf[p], b_base_sm + b_off[s] + b_base[p] * 64);
                            sfb0[p] =
                                Policy::load_scale_step(bs_sc + (b_base[p] + g) * 16, s);
                            sfb1[p] =
                                Policy::load_scale_step(bs_sc + (b_base[p] + 8 + g) * 16, s);
                        }
                        #pragma unroll
                        for (int t = 0; t < Terms; ++t) {
                            run_term_m(
                                a_base + t * (TileM * 64), as_sc + t * (TileM * 16), s, bf, sfb0,
                                sfb1);
                        }
                    }
                    tma_fence_async_reads();
                    __syncwarp();
                    if (c_lane == 0) {
                        tma_mbar_arrive(&sh.empty[stage]);
                    }
                    ++g_ks;
                }
            };
            tma_with_live<kMPerWarp>(live_cnt, run_live);
        }

        if (u + P_dp >= total_units_i) {
            arbi_pdl_release();
        }
        const int n_start = n_tile * kTileN;
        const MoeUnit unit{
            e_cur, t_off, t_cnt, m_tile, n_tile, m_start, m_start + m_valid,
            n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
        if constexpr (EpilogueMode == 0) {
            RegStoreBf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 1) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false> ep{
                out, a_gs, w_gs, N >> 1, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 3) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, true> ep{
                out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 4) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false, float> ep{
                reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 5) {
            RegClampedRelu2Bf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, N, M_total, w_groups, act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 6) {
            RegClampedRelu2MxFp8Epilogue<TileM, kTileN, 2, 4> ep{
                reinterpret_cast<uint8_t*>(out),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(routing_weights)),
                a_gs, w_gs, N, M_total, w_groups, act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 7) {
            RegFusedSiluMulNvFp4Epilogue<TileM, kTileN, 2, 4, Terms> ep{
                reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1, w_groups,
                act_p0};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else {
            RegWeightedScatterAddBf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, token_ids, routing_weights, N, w_groups};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        }
    }
    if (cta >= total_units_i) {
        arbi_pdl_release();
    }
}

// ---------------------------------------------------------------------------
// Zero-Scatter L2-Resident A-Gather + 3D-TMA B-Load Whole-Unit DP MoE Kernel
// Eliminates scattered 8x activation writes in quant_scatter by reading
// token-indexed a_code [Terms, T, K/2] / a_scale [Terms, T, K/16] / a_gs [T]
// directly from L2 via all 128 producer threads' cp.async.cg.shared.global
// while tid==0 issues 3D-TMA loads for B codes & scales.
// ---------------------------------------------------------------------------
template <
    int TileM,
    int EpilogueMode,
    typename Policy = MmaPolicyNvFp4,
    int Terms = 1>
__global__ void __launch_bounds__(384, 1) streamk_nvfp4_tma_moe_dp_fast_gather_kernel(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const float* __restrict__ a_gs,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int A_rows,
    int M_total,
    int N,
    int K,
    int w_groups,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    static_assert(Policy::kWsStagesPerTma == 2, "dp_fast_gather expects NVFP4");
    constexpr int kNS = (Terms == 2 && TileM == 128) ? 2 : 3;
    constexpr int kTileN = 256;
    constexpr int kCH = 128;
    constexpr int kProdThreads = 128;
    constexpr int kMPerWarp = TileM / 32;
    constexpr int kAIters = TileM / 32;
    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;  // 8

    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = K >> Policy::kStageKShift;
    const int P_dp = static_cast<int>(gridDim.x);
    const int cta = static_cast<int>(blockIdx.x);
    if (num_experts <= 0 || n_tiles <= 0 || k_tiles <= 0 || cta >= P_dp) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4TmaMoeDpShared<TileM, kNS, Terms>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNumWarps = 12;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.full[s], kProdThreads + 1);
            tma_mbar_init(&sh.empty[s], 8);
        }
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    arbi_pdl_wait();

    const bool use_smem_eoff = (num_experts < kMoeSmemMaxExperts);
    if (use_smem_eoff) {
        for (int e = tid; e <= num_experts; e += 384) {
            sh.s_eoff[e] = expert_offsets[e];
        }
    }
    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += 384) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        sh.s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    int total_m_tiles = 0;
    #pragma unroll
    for (int w_i = 0; w_i < kNumWarps; ++w_i) {
        total_m_tiles += static_cast<int>(sh.s_wsum[w_i]);
    }
    const int total_units_i = total_m_tiles * n_tiles;
    if (total_units_i <= 0) {
        arbi_pdl_release();
        return;
    }

    const int32_t* eoff_ptr = use_smem_eoff ? sh.s_eoff : expert_offsets;
    const int pair = kFused ? (N >> 1) : kCH;
    const int half2 = kFused ? pair : kCH;

    auto advance_expert = [&](int& e_cur, int& e_u0, int& e_u1, int& t_off, int& t_cnt,
                              int target_u) {
        while (target_u >= e_u1) {
            e_u0 = e_u1;
            ++e_cur;
            t_off = eoff_ptr[e_cur];
            t_cnt = eoff_ptr[e_cur + 1] - t_off;
            if (t_cnt > 0) {
                e_u1 += ((t_cnt + TileM - 1) / TileM) * n_tiles;
            }
        }
    };

    if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
#endif
        const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
        const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
        const int ld_code = K >> Policy::kCodeShiftA;
        const int ld_scale = K >> Policy::kScaleShift;
        const int64_t a_code_plane_stride = static_cast<int64_t>(A_rows) * ld_code;
        const int64_t a_scale_plane_stride = static_cast<int64_t>(A_rows) * ld_scale;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int ld_chunk_bytes = ld_chunk << 4;

        int g_ks = 0;
        int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

        for (int u = cta; u < total_units_i; u += P_dp) {
            advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
            const int local_u = u - e_u0;
            const int m_tile = local_u / n_tiles;
            const int n_tile = local_u % n_tiles;
            const int m_start = m_tile * TileM;
            const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
            const int row_base = t_off + m_start;
            const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

            const int tok_sc = (tid < TileM && tid < m_valid) ? token_ids[row_base + tid] : -1;

            constexpr uint32_t kTxBCode = 2u * 128u * 64u;
            constexpr uint32_t kTxBScale = 2u * 128u * 16u;

            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                const uint32_t phase = 1u ^ (((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u);
                tma_mbar_wait(&sh.empty[stage], phase);

                const bool load_sc = ((ks & 1) == 0);
                const int sc_slot = (kNS == 2) ? ((g_ks >> 1) & 1) : ((g_ks >> 1) % 3);

                if (tid == 0) {
                    tma_mbar_expect_tx(&sh.full[stage], kTxBCode + (load_sc ? kTxBScale : 0u));
                    tma_load_3d(sh.b_codes[stage], wc_map, ks * 64, n0, e_cur, &sh.full[stage]);
                    tma_load_3d(
                        sh.b_codes[stage] + 128 * 64, wc_map, ks * 64, n0 + half2, e_cur,
                        &sh.full[stage]);
                    if (load_sc) {
                        const int c0_sc = ks * kScaleBytesStage;
                        tma_load_3d(
                            sh.b_scales[sc_slot], ws_map, c0_sc, n0, e_cur, &sh.full[stage]);
                        tma_load_3d(
                            sh.b_scales[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + half2, e_cur,
                            &sh.full[stage]);
                    }
                }

                const int k_code_off = ks * 64 + ld_chunk_bytes;
                #pragma unroll
                for (int i = 0; i < kAIters; ++i) {
                    const int r = ld_row0 + i * 32;
                    if (r < m_valid) {
                        const int tok_i = token_ids[row_base + r];
                        if (tok_i >= 0) {
                            const int dst_off = nvfp4_swz(r, ld_chunk) << 4;
                            const int64_t src_off = static_cast<int64_t>(tok_i) * ld_code + k_code_off;
                            #pragma unroll
                            for (int t = 0; t < Terms; ++t) {
                                cp_async_cg_16_fast(
                                    sh.a_codes[stage] + t * (TileM * 64) + dst_off,
                                    a_code + t * a_code_plane_stride + src_off);
                            }
                        }
                    }
                }
                if (load_sc && tok_sc >= 0) {
                    const int64_t sc_src_off =
                        static_cast<int64_t>(tok_sc) * ld_scale + ks * kScaleBytesStage;
                    #pragma unroll
                    for (int t = 0; t < Terms; ++t) {
                        cp_async_cg_16_fast(
                            sh.a_scales[sc_slot] + t * (TileM * 16) + tid * 16,
                            a_scale + t * a_scale_plane_stride + sc_src_off);
                    }
                }
                tma_cp_mbar_arrive(&sh.full[stage]);
                ++g_ks;
            }
        }
        arbi_pdl_release();
        return;
    }

#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
#endif
    const int ct = tid - kProdThreads;
    const int c_lane = ct & 31;
    const int c_warp = ct >> 5;
    const int warp_m = c_warp >> 2;
    const int warp_n = c_warp & 3;
    const int g = c_lane >> 2;
    const int mi = c_lane >> 3;
    const int ri = c_lane & 7;
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;

    int b_base[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        b_base[p] = kFused ? ((p < 2 ? 0 : 128) + warp_n * 32 + (p & 1) * 16)
                           : (warp_n * 64 + p * 16);
    }
    uint32_t b_off[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }

    int g_ks = 0;
    int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

    for (int u = cta; u < total_units_i; u += P_dp) {
        advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
        const int local_u = u - e_u0;
        const int m_tile = local_u / n_tiles;
        const int n_tile = local_u % n_tiles;
        const int m_start = m_tile * TileM;
        const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
        const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

        int eff_m_lim = kMPerWarp;
        if constexpr (TileM > 32) {
            if (m_valid <= 32) {
                eff_m_lim = 1;
            } else if constexpr (TileM == 128) {
                if (m_valid <= 64) {
                    eff_m_lim = 2;
                }
            }
        }
        const int eff_m0 = warp_m * (eff_m_lim * 16);
        const int la_row = eff_m0 + ri + ((mi & 1) << 3);
        const int sfa_row = eff_m0 + g + ((c_lane & 1) << 3);
        uint32_t a_off[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        }

        float acc[kMPerWarp][8][4];
        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                acc[m_i][nb][0] = 0.0f;
                acc[m_i][nb][1] = 0.0f;
                acc[m_i][nb][2] = 0.0f;
                acc[m_i][nb][3] = 0.0f;
            }
        }
        int live_cnt = (m_valid - eff_m0 + 15) >> 4;
        if (live_cnt > eff_m_lim) {
            live_cnt = eff_m_lim;
        }
        const int warp_col0 = kFused ? (n0 + warp_n * 32) : (n0 + warp_n * 64);
        if (live_cnt < 0 || warp_col0 >= (kFused ? pair : N)) {
            live_cnt = 0;
        }
        if (live_cnt == 0) {
            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                const uint32_t phase = ((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u;
                tma_mbar_wait(&sh.full[stage], phase);
                tma_fence_async_reads();
                __syncwarp();
                if (c_lane == 0) {
                    tma_mbar_arrive(&sh.empty[stage]);
                }
                ++g_ks;
            }
        } else {
            const auto run_live = [&](const auto lm_tag) {
                constexpr int kLM = decltype(lm_tag)::value;
                auto run_term_m = [&](uint32_t a_base_t, const uint8_t* as_sc_t, int s,
                                      const uint32_t (&bf)[4][4], const uint32_t (&sfb0)[4],
                                      const uint32_t (&sfb1)[4]) {
                    uint32_t af[2][4];
                    uint32_t sfa[2];
                    nvfp4_ldmatrix_x4_u32(af[0], a_base_t + a_off[s]);
                    sfa[0] = Policy::load_scale_step(as_sc_t + sfa_row * 16, s);
                    #pragma unroll
                    for (int m_i = 0; m_i < kLM; ++m_i) {
                        if constexpr (kLM > 1) {
                            if (m_i + 1 < kLM) {
                                nvfp4_ldmatrix_x4_u32(
                                    af[(m_i + 1) & 1],
                                    a_base_t + a_off[s] + (m_i + 1) * 16 * 64);
                                sfa[(m_i + 1) & 1] = Policy::load_scale_step(
                                    as_sc_t + (sfa_row + (m_i + 1) * 16) * 16, s);
                            }
                        }
                        const int cur = m_i & 1;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            Policy::mma_inplace(
                                acc[m_i][2 * p], af[cur], bf[p][0], bf[p][1], sfa[cur], sfb0[p]);
                            Policy::mma_inplace(
                                acc[m_i][2 * p + 1], af[cur], bf[p][2], bf[p][3], sfa[cur],
                                sfb1[p]);
                        }
                    }
                };

                #pragma unroll 1
                for (int ks = 0; ks < k_tiles; ++ks) {
                    const int stage = (kNS == 2) ? (g_ks & 1) : (g_ks % 3);
                    const uint32_t phase = ((kNS == 2) ? (g_ks >> 1) : (g_ks / 3)) & 1u;
                    const int sc_slot = (kNS == 2) ? ((g_ks >> 1) & 1) : ((g_ks >> 1) % 3);
                    const int sc_half = (ks & 1) * kScaleBytesStage;
                    tma_mbar_wait(&sh.full[stage], phase);

                    const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                    const uint32_t b_base_sm = smem_u32addr(sh.b_codes[stage]);
                    const uint8_t* bs_sc = sh.b_scales[sc_slot] + sc_half;
                    const uint8_t* as_sc = sh.a_scales[sc_slot] + sc_half;

                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        uint32_t bf[4][4];
                        uint32_t sfb0[4], sfb1[4];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            nvfp4_ldmatrix_x4_u32(
                                bf[p], b_base_sm + b_off[s] + b_base[p] * 64);
                            sfb0[p] =
                                Policy::load_scale_step(bs_sc + (b_base[p] + g) * 16, s);
                            sfb1[p] =
                                Policy::load_scale_step(bs_sc + (b_base[p] + 8 + g) * 16, s);
                        }
                        #pragma unroll
                        for (int t = 0; t < Terms; ++t) {
                            run_term_m(
                                a_base + t * (TileM * 64), as_sc + t * (TileM * 16), s, bf, sfb0,
                                sfb1);
                        }
                    }
                    tma_fence_async_reads();
                    __syncwarp();
                    if (c_lane == 0) {
                        tma_mbar_arrive(&sh.empty[stage]);
                    }
                    ++g_ks;
                }
            };
            tma_with_live<kMPerWarp>(live_cnt, run_live);
        }

        if (u + P_dp >= total_units_i) {
            arbi_pdl_release();
        }
        const int n_start = n_tile * kTileN;
        const MoeUnit unit{
            e_cur, t_off, t_cnt, m_tile, n_tile, m_start, m_start + m_valid,
            n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
        if constexpr (EpilogueMode == 0) {
            RegStoreBf16Epilogue<TileM, kTileN, 2, 4> ep{
                out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f, token_ids};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 1) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false> ep{
                out, a_gs, w_gs, N >> 1, w_groups, 0.0f, 0.0f, token_ids};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 3) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, true> ep{
                out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1, token_ids};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 4) {
            RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false, float> ep{
                reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups, 0.0f, 0.0f,
                token_ids};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        } else if constexpr (EpilogueMode == 7) {
            RegFusedSiluMulNvFp4Epilogue<TileM, kTileN, 2, 4, Terms> ep{
                reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1, w_groups,
                act_p0, token_ids};
            ep(unit, acc, ct, eff_m0, eff_m_lim);
        }
    }
    if (cta >= total_units_i) {
        arbi_pdl_release();
    }
}

// ---------------------------------------------------------------------------
// Blackwell sm_120a 3D-TMA + Warp-Specialized Persistent Grouped-MoE Kernel
// (TileM in {32, 64, 128}, TileN=256, TileK=128, 384 threads, zero host syncs!)
// Features:
//   - Adaptive per-unit M-bucketing (32 / 64 / 128) so small skewed experts
//     (tok_cnt <= 32 or <= 64) balance across both warp_m halves & shrink A TMA.
//   - Dynamic work-stealing in whole-unit DP mode (eliminates skewed tail stragglers).
//   - PDL (griddepcontrol.wait / launch_dependents) to overlap w2 prologue with w13 epilogue.
//   - 1-line Policy template switch for NVFP4 (ue4m3/16) vs MXFP4 (ue8m0/32).
// ---------------------------------------------------------------------------
template <
    int TileM,
    bool UseWScaleTma,
    int EpilogueMode,
    typename Policy = MmaPolicyNvFp4,
    int Terms = 1>
__global__ void __launch_bounds__(384, 1) streamk_nvfp4_tma_moe_kernel(
    const __grid_constant__ NvFp4TmaDesc a_code_desc,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_32,
    const __grid_constant__ NvFp4TmaDesc a_code_desc_64,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const uint8_t* __restrict__ a_scale,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    StreamkWorkspace ws,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
    constexpr int kNS = 3;
    constexpr int kTileN = 256;
    constexpr int kCH = 128;
    constexpr int kProdThreads = 128;
    constexpr int kMPerWarp = TileM / 32;  // 1 for 32, 2 for 64, 4 for 128
    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);
    constexpr bool kTwoTerm = (Terms == 2);
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    static_assert(!(kTwoTerm && Policy::kIsW4A8), "Terms=2 is for NVFP4/MXFP4, not W4A8");
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;
    constexpr int kWsStagesPerTma = Policy::kWsStagesPerTma;
    constexpr int kWsMask = kWsStagesPerTma - 1;

    if (num_experts <= 0 || N <= 0 || K <= 0) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }
    const int n_tiles = (N + kTileN - 1) / kTileN;
    const int k_tiles = K >> Policy::kStageKShift;
    const int64_t nk_tiles = static_cast<int64_t>(n_tiles) * k_tiles;
    if (nk_tiles <= 0) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4TmaShared<TileM, kNS, kTileN>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNumWarps = 12;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.full[s], kProdThreads + 1);
            tma_mbar_init(&sh.empty[s], 8);
        }
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    // Wait for prior kernel's activation / routing writes before reading expert_offsets.
    arbi_pdl_wait();

    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += 384) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        sh.s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    long long total_m_tiles = 0;
    for (int w_i = 0; w_i < kNumWarps; ++w_i) {
        total_m_tiles += sh.s_wsum[w_i];
    }
    const int64_t W = static_cast<int64_t>(total_m_tiles) * nk_tiles;
    if (W <= 0) {
        arbi_pdl_release();
        return;
    }
    const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                          ? static_cast<int>(gridDim.x)
                          : ws.max_ctas;
    const int total_units_i = static_cast<int>(total_m_tiles) * n_tiles;
    const int cta = static_cast<int>(blockIdx.x);
    if (max_p <= 0 || cta >= max_p) {
        arbi_pdl_release();
        return;
    }
    const bool whole_unit_dp = (total_units_i >= max_p);
    // In whole-unit DP mode, stride unit indices by P (u = cta, cta + P, ...) for zero-contention
    // continuous 3-stage TMA pipelining across units while spreading hot skewed experts evenly
    // across all SMs, with adaptive per-unit M-bucketing (32 / 64 / 128) for small experts.
    if (whole_unit_dp) {
        const int P_dp = max_p;
        const int ld_scale = K >> Policy::kScaleShift;
        const int64_t a_scale_plane_stride = static_cast<int64_t>(M_total) * ld_scale;
        const int pair = kFused ? (N >> 1) : kCH;
        const int half2 = kFused ? pair : kCH;
        const int64_t scale_e_stride = static_cast<int64_t>(N) * ld_scale;

        auto advance_expert = [&](int& e_cur, int& e_u0, int& e_u1, int& t_off, int& t_cnt,
                                  int target_u) {
            while (target_u >= e_u1) {
                e_u0 = e_u1;
                ++e_cur;
                t_off = expert_offsets[e_cur];
                t_cnt = expert_offsets[e_cur + 1] - t_off;
                if (t_cnt > 0) {
                    e_u1 += ((t_cnt + TileM - 1) / TileM) * n_tiles;
                }
            }
        };

        if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
            const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
            const CUtensorMap* ac_map_32 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_32);
            const CUtensorMap* ac_map_64 = reinterpret_cast<const CUtensorMap*>(&a_code_desc_64);
            const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
            const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
            int g_ks = 0;
            int ws_seq = 0;
            [[maybe_unused]] int b_seq = 0;
            int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

            for (int u = cta; u < total_units_i; u += P_dp) {
                advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
                const int local_u = u - e_u0;
                const int m_tile = local_u / n_tiles;
                const int n_tile = local_u % n_tiles;
                const int m_start = m_tile * TileM;
                const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
                const int row_base = t_off + m_start;
                const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

                const bool use_a32 = (TileM > 32) && (m_valid <= 32);
                const bool use_a64 = (TileM == 128) && (!use_a32) && (m_valid <= 64);
                const CUtensorMap* ac_use = use_a32 ? ac_map_32 : (use_a64 ? ac_map_64 : ac_map);
                const uint32_t tx_a = use_a32 ? (32u * 64u)
                                              : (use_a64 ? (64u * 64u)
                                                         : static_cast<uint32_t>(TileM * 64));

                const bool a_sc_ok = (tid < TileM) && (tid < m_valid);
                const uint8_t* as_base =
                    a_sc_ok ? (a_scale + static_cast<int64_t>(row_base + tid) * ld_scale) : nullptr;
                const uint8_t* ws_e = w_scale + static_cast<int64_t>(e_cur) * scale_e_stride;
                const int wn0 = n0 + tid;
                const int wn1 = n0 + half2 + tid;

                #pragma unroll 1
                for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                    const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                    const int term = kTwoTerm ? (ks2 & 1) : 0;
                    const int stage = g_ks % kNS;
                    tma_mbar_wait(&sh.empty[stage], 1u ^ ((g_ks / kNS) & 1u));
                    const bool load_b =
                        kTwoTerm ? (term == 0) : ((!Policy::kIsW4A8) || ((ks & 1) == 0));
                    int b_slot = stage;
                    if constexpr (kTwoTerm || Policy::kIsW4A8) {
                        if (load_b) {
                            b_slot = b_seq % kNS;
                            ++b_seq;
                        }
                    }
                    const bool load_ws = UseWScaleTma && (term == 0) && ((ks & kWsMask) == 0);
                    int sc_slot = 0;
                    if (load_ws) {
                        sc_slot = ws_seq & 3;
                        ++ws_seq;
                    }
                    if (tid == 0) {
                        constexpr uint32_t kTxBCode = 2u * 128u * 64u;
                        constexpr uint32_t kTxBScale = 2u * 128u * 16u;
                        tma_mbar_expect_tx(
                            &sh.full[stage],
                            tx_a + (load_b ? kTxBCode : 0u) + (load_ws ? kTxBScale : 0u));
                        tma_load_3d(
                            sh.a_codes[stage], ac_use, ks * 64, row_base, term, &sh.full[stage]);
                        if (load_b) {
                            const int c0_b = Policy::kIsW4A8 ? ((ks & ~1) * 32) : (ks * 64);
                            tma_load_3d(
                                sh.b_codes[b_slot], wc_map, c0_b, n0, e_cur, &sh.full[stage]);
                            tma_load_3d(
                                sh.b_codes[b_slot] + 128 * 64, wc_map, c0_b, n0 + half2, e_cur,
                                &sh.full[stage]);
                        }
                        if constexpr (UseWScaleTma) {
                            if (load_ws) {
                                const int c0_sc = ks * kScaleBytesStage;
                                tma_load_3d(
                                    sh.b_scales.tma[sc_slot], ws_map, c0_sc, n0, e_cur,
                                    &sh.full[stage]);
                                tma_load_3d(
                                    sh.b_scales.tma[sc_slot] + 128 * 16, ws_map, c0_sc,
                                    n0 + half2, e_cur, &sh.full[stage]);
                            }
                        }
                    }
                    if (a_sc_ok) {
                        copy_scale_stage<kScaleBytesStage>(
                            sh.a_scales[stage] + tid * kNvFp4ScaleSlotBytes,
                            as_base + (term ? a_scale_plane_stride : 0) + ks * kScaleBytesStage);
                    }
                    if constexpr (!UseWScaleTma) {
                        if (load_b) {
                            if (wn0 < N) {
                                copy_scale_stage<kScaleBytesStage>(
                                    sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                        tid * kNvFp4ScaleSlotBytes,
                                    ws_e + static_cast<int64_t>(wn0) * ld_scale +
                                        ks * kScaleBytesStage);
                            }
                            if (wn1 < N) {
                                copy_scale_stage<kScaleBytesStage>(
                                    sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                        (tid + 128) * kNvFp4ScaleSlotBytes,
                                    ws_e + static_cast<int64_t>(wn1) * ld_scale +
                                        ks * kScaleBytesStage);
                            }
                        }
                    }
                    if constexpr (kScaleBytesStage >= 4) {
                        tma_cp_mbar_arrive(&sh.full[stage]);
                    } else {
                        tma_mbar_arrive(&sh.full[stage]);
                    }
                    ++g_ks;
                }
            }
            arbi_pdl_release();
            return;
        }

#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
        const int ct = tid - kProdThreads;
        const int c_lane = ct & 31;
        const int c_warp = ct >> 5;
        const int warp_m = c_warp >> 2;
        const int warp_n = c_warp & 3;
        const int g = c_lane >> 2;
        const int mi = c_lane >> 3;
        const int ri = c_lane & 7;
        const int la_chunk = mi >> 1;
        const int lb_off = ((mi >> 1) << 3) + ri;

        int b_base[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            b_base[p] = kFused ? ((p < 2 ? 0 : 128) + warp_n * 32 + (p & 1) * 16)
                               : (warp_n * 64 + p * 16);
        }
        uint32_t b_off[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
        }

        int g_ks = 0;
        int ws_seq = 0;
        [[maybe_unused]] int b_seq = 0;
        int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

        for (int u = cta; u < total_units_i; u += P_dp) {
            advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
            const int local_u = u - e_u0;
            const int m_tile = local_u / n_tiles;
            const int n_tile = local_u % n_tiles;
            const int m_start = m_tile * TileM;
            const int n_start = n_tile * kTileN;
            const MoeUnit unit{
                e_cur, t_off, t_cnt, m_tile, n_tile, m_start,
                (m_start + TileM < t_cnt) ? (m_start + TileM) : t_cnt,
                n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
            const int m_valid = unit.m_end - unit.m_start;
            const int n0 = kFused ? (n_tile * kCH) : n_start;

            // Adaptive per-unit M-bucketing: split small experts across both warp_m halves!
            int eff_m0 = warp_m * (kMPerWarp * 16);
            int eff_m_lim = kMPerWarp;
            if constexpr (TileM > 32) {
                if (m_valid <= 32) {
                    eff_m0 = warp_m * 16;
                    eff_m_lim = 1;
                } else if constexpr (TileM == 128) {
                    if (m_valid <= 64) {
                        eff_m0 = warp_m * 32;
                        eff_m_lim = 2;
                    }
                }
            }
            const int la_row = eff_m0 + ri + ((mi & 1) << 3);
            const int sfa_row = eff_m0 + g + ((c_lane & 1) << 3);
            uint32_t a_off[2];
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
            }

            float acc[kMPerWarp][8][4];
            #pragma unroll
            for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    acc[m_i][nb][0] = 0.0f;
                    acc[m_i][nb][1] = 0.0f;
                    acc[m_i][nb][2] = 0.0f;
                    acc[m_i][nb][3] = 0.0f;
                }
            }
            int live_cnt = (m_valid - eff_m0 + 15) >> 4;
            if (live_cnt > eff_m_lim) {
                live_cnt = eff_m_lim;
            }
            const int warp_col0 = kFused ? (n0 + warp_n * 32) : (n0 + warp_n * 64);
            if (live_cnt < 0 || warp_col0 >= (kFused ? pair : N)) {
                live_cnt = 0;
            }
            if (live_cnt == 0) {
                #pragma unroll 1
                for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                    const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                    const int term = kTwoTerm ? (ks2 & 1) : 0;
                    const int stage = g_ks % kNS;
                    if constexpr (kTwoTerm || Policy::kIsW4A8) {
                        if (kTwoTerm ? (term == 0) : ((ks & 1) == 0)) {
                            ++b_seq;
                        }
                    }
                    if (UseWScaleTma && (term == 0) && ((ks & kWsMask) == 0)) {
                        ++ws_seq;
                    }
                    tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                    tma_fence_async_reads();
                    __syncwarp();
                    if (c_lane == 0) {
                        tma_mbar_arrive(&sh.empty[stage]);
                    }
                    ++g_ks;
                }
            } else {
                const auto run_live = [&](const auto lm_tag) {
                    constexpr int kLM = decltype(lm_tag)::value;
                    [[maybe_unused]] int sc_slot = (ws_seq > 0) ? ((ws_seq - 1) & 3) : 0;
                    [[maybe_unused]] int b_slot = (b_seq > 0) ? ((b_seq - 1) % kNS) : 0;
                    #pragma unroll 1
                    for (int ks2 = 0; ks2 < k_tiles * Terms; ++ks2) {
                        const int ks = kTwoTerm ? (ks2 >> 1) : ks2;
                        const int term = kTwoTerm ? (ks2 & 1) : 0;
                        const int stage = g_ks % kNS;
                        if constexpr (kTwoTerm || Policy::kIsW4A8) {
                            if (kTwoTerm ? (term == 0) : ((ks & 1) == 0)) {
                                b_slot = b_seq % kNS;
                                ++b_seq;
                            }
                        }
                        if constexpr (UseWScaleTma) {
                            if ((term == 0) && ((ks & kWsMask) == 0)) {
                                sc_slot = ws_seq & 3;
                                ++ws_seq;
                            }
                        }
                        tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                        const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                        const uint32_t b_base_sm = smem_u32addr(
                            sh.b_codes[(kTwoTerm || Policy::kIsW4A8) ? b_slot : stage]);

                        #pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            uint32_t bf[4][4];
                            uint32_t sfb0[4], sfb1[4];
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                if constexpr (Policy::kIsW4A8) {
                                    uint32_t bf_raw_p[4];
                                    const uint32_t b_off_ks = (ks & 1) ? b_off[1] : b_off[0];
                                    nvfp4_ldmatrix_x4_u32(
                                        bf_raw_p, b_base_sm + b_off_ks + b_base[p] * 64);
                                    Policy::unpack_b_quad(bf_raw_p[s], bf[p][0], bf[p][1]);
                                    Policy::unpack_b_quad(bf_raw_p[2 + s], bf[p][2], bf[p][3]);
                                } else {
                                    nvfp4_ldmatrix_x4_u32(
                                        bf[p], b_base_sm + b_off[s] + b_base[p] * 64);
                                }
                                if constexpr (UseWScaleTma) {
                                    const uint8_t* bs_sc =
                                        sh.b_scales.tma[sc_slot] +
                                        ((ks & kWsMask) * kScaleBytesStage);
                                    sfb0[p] =
                                        Policy::load_scale_step(bs_sc + (b_base[p] + g) * 16, s);
                                    sfb1[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + 8 + g) * 16, s);
                                } else {
                                    const uint8_t* bs_sc =
                                        sh.b_scales.cp[kTwoTerm ? b_slot : stage];
                                    sfb0[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + g) * kNvFp4ScaleSlotBytes, s);
                                    sfb1[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + 8 + g) * kNvFp4ScaleSlotBytes, s);
                                }
                            }
                            #pragma unroll
                            for (int m_i = 0; m_i < kLM; ++m_i) {
                                uint32_t af[4];
                                nvfp4_ldmatrix_x4_u32(af, a_base + a_off[s] + m_i * 16 * 64);
                                const uint32_t sfa_s = Policy::load_scale_step(
                                    sh.a_scales[stage] +
                                        (sfa_row + m_i * 16) * kNvFp4ScaleSlotBytes,
                                    s);
                                #pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    Policy::mma_inplace(
                                        acc[m_i][2 * p], af, bf[p][0], bf[p][1], sfa_s, sfb0[p]);
                                    Policy::mma_inplace(
                                        acc[m_i][2 * p + 1], af, bf[p][2], bf[p][3], sfa_s,
                                        sfb1[p]);
                                }
                            }
                        }
                        tma_fence_async_reads();
                        __syncwarp();
                        if (c_lane == 0) {
                            tma_mbar_arrive(&sh.empty[stage]);
                        }
                        ++g_ks;
                    }
                };
                tma_with_live<kMPerWarp>(live_cnt, run_live);
            }

            // Release PDL dependents right before the final unit's epilogue so w2's launch
            // overlaps with w13's FusedSiluMul epilogue!
            if (u + P_dp >= total_units_i) {
                arbi_pdl_release();
            }

            if constexpr (EpilogueMode == 0) {
                RegStoreBf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 1) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false> ep{
                    out, a_gs, w_gs, N >> 1, w_groups};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 3) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, true> ep{
                    out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 4) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false, float> ep{
                    reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 5) {
                RegClampedRelu2Bf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, N, M_total, w_groups, act_p0};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 6) {
                RegClampedRelu2MxFp8Epilogue<TileM, kTileN, 2, 4> ep{
                    reinterpret_cast<uint8_t*>(out),
                    const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(routing_weights)),
                    a_gs, w_gs, N, M_total, w_groups, act_p0};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else if constexpr (EpilogueMode == 7) {
                RegFusedSiluMulNvFp4Epilogue<TileM, kTileN, 2, 4, Terms> ep{
                    reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1,
                    w_groups, act_p0};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            } else {
                RegWeightedScatterAddBf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, token_ids, routing_weights, N, w_groups};
                ep(unit, acc, ct, eff_m0, eff_m_lim);
            }
        }
        return;
    }
    const int64_t work_p = (W + 5) / 6;
    const int64_t clamped_p = (work_p < W) ? work_p : W;
    const int P = whole_unit_dp
                      ? max_p
                      : static_cast<int>((static_cast<int64_t>(max_p) < clamped_p) ? max_p
                                                                                   : clamped_p);
    if (P <= 0 || cta >= P) {
        arbi_pdl_release();
        return;
    }
    const int64_t a0 = whole_unit_dp
                           ? (static_cast<int64_t>((static_cast<int64_t>(cta) * total_units_i) / P) *
                              k_tiles)
                           : cta_start(cta, W, P);
    const int64_t a1 =
        whole_unit_dp
            ? (static_cast<int64_t>((static_cast<int64_t>(cta + 1) * total_units_i) / P) * k_tiles)
            : cta_start(cta + 1, W, P);
    if (a1 <= a0) {
        arbi_pdl_release();
        return;
    }

    if (warp == 0) {
        int64_t run = 0;
        int64_t base = 0;
        int found = -1;
        for (int e0 = 0; e0 < num_experts && found < 0; e0 += 32) {
            const int ee = e0 + lane;
            int64_t ew = 0;
            if (ee < num_experts) {
                const int tok_cnt = expert_offsets[ee + 1] - expert_offsets[ee];
                if (tok_cnt > 0) {
                    ew = static_cast<int64_t>((tok_cnt + TileM - 1) / TileM) * nk_tiles;
                }
            }
            int64_t inc = ew;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int64_t y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) {
                    inc += y;
                }
            }
            const unsigned int hit = __ballot_sync(0xffffffffu, ew > 0 && (run + inc) > a0);
            if (hit) {
                const int l = __ffs(static_cast<int>(hit)) - 1;
                found = e0 + l;
                base = run + __shfl_sync(0xffffffffu, inc - ew, l);
            }
            run += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) {
            sh.s_start[0] = found;
            sh.s_start[1] = base;
            sh.s_meta[0] = static_cast<int>(W);
            sh.s_meta[1] = P;
            sh.s_meta[2] = static_cast<int>(a0);
            sh.s_meta[3] = static_cast<int>(a1);
            sh.s_meta[4] = static_cast<int>(nk_tiles);
            sh.s_meta[5] = k_tiles;
        }
    }
    __syncthreads();

    const int ld_scale = K >> Policy::kScaleShift;
    const int64_t a_scale_plane_stride = static_cast<int64_t>(M_total) * ld_scale;
    const int pair = kFused ? (N >> 1) : kCH;
    const int half2 = kFused ? pair : kCH;
    const int64_t scale_e_stride = static_cast<int64_t>(N) * ld_scale;

    int e = static_cast<int>(sh.s_start[0]);
    int e_base = static_cast<int>(sh.s_start[1]);
    int tok_off = expert_offsets[e];
    int tok_cnt = expert_offsets[e + 1] - tok_off;
    int e_m_tiles = (tok_cnt + TileM - 1) / TileM;
    const int start_unit_in_e = (sh.s_meta[2] - e_base) / sh.s_meta[5];
    int m_tile = start_unit_in_e / n_tiles;
    int n_tile = start_unit_in_e % n_tiles;
    int pos = sh.s_meta[2];

    if (tid < kProdThreads) {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
        const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
        const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
        const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
        int g_ks = 0;
        int ws_seq = 0;
        [[maybe_unused]] int b_seq = 0;

        while (pos < sh.s_meta[3]) {
            const int kt = sh.s_meta[5];
            const int unit_in_e = m_tile * n_tiles + n_tile;
            const int p_u = e_base + unit_in_e * kt;
            const int s0 = pos - p_u;
            const int rem = sh.s_meta[3] - p_u;
            const int s1 = (rem < kt) ? rem : kt;

            const int m_start = m_tile * TileM;
            const int m_valid = (m_start + TileM < tok_cnt) ? TileM : (tok_cnt - m_start);
            const int row_base = tok_off + m_start;
            const int n0 = kFused ? (n_tile * kCH) : (n_tile * kTileN);

            const bool a_sc_ok = (tid < TileM) && (tid < m_valid);
            const uint8_t* as_base =
                a_sc_ok ? (a_scale + static_cast<int64_t>(row_base + tid) * ld_scale) : nullptr;
            const uint8_t* ws_e = w_scale + static_cast<int64_t>(e) * scale_e_stride;
            const int wn0 = n0 + tid;
            const int wn1 = n0 + half2 + tid;

            #pragma unroll 1
            for (int ks = s0; ks < s1; ++ks) {
                #pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    const int stage = g_ks % kNS;
                    tma_mbar_wait(&sh.empty[stage], 1u ^ ((g_ks / kNS) & 1u));
                    const bool load_b =
                        kTwoTerm ? (term == 0) : ((!Policy::kIsW4A8) || (ks == s0) || ((ks & 1) == 0));
                    int b_slot = stage;
                    if constexpr (kTwoTerm || Policy::kIsW4A8) {
                        if (load_b) {
                            b_slot = b_seq % kNS;
                            ++b_seq;
                        }
                    }
                    const bool load_ws =
                        UseWScaleTma && (term == 0) && ((ks == s0) || ((ks & kWsMask) == 0));
                    int sc_slot = 0;
                    if (load_ws) {
                        sc_slot = ws_seq & 3;
                        ++ws_seq;
                    }
                    if (tid == 0) {
                        constexpr uint32_t kTxACode = static_cast<uint32_t>(TileM * 64);
                        constexpr uint32_t kTxBCode = 2u * 128u * 64u;
                        constexpr uint32_t kTxBScale = 2u * 128u * 16u;
                        tma_mbar_expect_tx(
                            &sh.full[stage],
                            kTxACode + (load_b ? kTxBCode : 0u) + (load_ws ? kTxBScale : 0u));
                        tma_load_3d(
                            sh.a_codes[stage], ac_map, ks * 64, row_base, term, &sh.full[stage]);
                        if (load_b) {
                            const int c0_b = Policy::kIsW4A8 ? ((ks & ~1) * 32) : (ks * 64);
                            tma_load_3d(sh.b_codes[b_slot], wc_map, c0_b, n0, e, &sh.full[stage]);
                            tma_load_3d(
                                sh.b_codes[b_slot] + 128 * 64, wc_map, c0_b, n0 + half2, e,
                                &sh.full[stage]);
                        }
                        if constexpr (UseWScaleTma) {
                            if (load_ws) {
                                const int c0_sc = (ks & ~kWsMask) * kScaleBytesStage;
                                tma_load_3d(
                                    sh.b_scales.tma[sc_slot], ws_map, c0_sc, n0, e,
                                    &sh.full[stage]);
                                tma_load_3d(
                                    sh.b_scales.tma[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + half2,
                                    e, &sh.full[stage]);
                            }
                        }
                    }
                    if (a_sc_ok) {
                        copy_scale_stage<kScaleBytesStage>(
                            sh.a_scales[stage] + tid * kNvFp4ScaleSlotBytes,
                            as_base + (term ? a_scale_plane_stride : 0) + ks * kScaleBytesStage);
                    }
                    if constexpr (!UseWScaleTma) {
                        if (load_b) {
                            if (tid < kTileN && wn0 < N) {
                                copy_scale_stage<kScaleBytesStage>(
                                    sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                        tid * kNvFp4ScaleSlotBytes,
                                    ws_e + static_cast<int64_t>(wn0) * ld_scale +
                                        ks * kScaleBytesStage);
                            }
                            if (wn1 < N) {
                                copy_scale_stage<kScaleBytesStage>(
                                    sh.b_scales.cp[kTwoTerm ? b_slot : stage] +
                                        (tid + 128) * kNvFp4ScaleSlotBytes,
                                    ws_e + static_cast<int64_t>(wn1) * ld_scale +
                                        ks * kScaleBytesStage);
                            }
                        }
                    }
                    if constexpr (kScaleBytesStage >= 4) {
                        tma_cp_mbar_arrive(&sh.full[stage]);
                    } else {
                        tma_mbar_arrive(&sh.full[stage]);
                    }
                    ++g_ks;
                }
            }

            pos = p_u + s1;
            if (pos >= sh.s_meta[3]) {
                break;
            }
            if (++n_tile >= n_tiles) {
                n_tile = 0;
                if (++m_tile >= e_m_tiles) {
                    m_tile = 0;
                    e_base += e_m_tiles * sh.s_meta[4];
                    do {
                        ++e;
                        tok_off = expert_offsets[e];
                        tok_cnt = expert_offsets[e + 1] - tok_off;
                    } while (tok_cnt <= 0);
                    e_m_tiles = (tok_cnt + TileM - 1) / TileM;
                }
            }
        }
        arbi_pdl_release();
        return;
    }

    // 8 Consumer Warps (256 threads)
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
    const int ct = tid - kProdThreads;
    const int c_lane = ct & 31;
    const int c_warp = ct >> 5;
    const int warp_m = c_warp >> 2;
    const int warp_n = c_warp & 3;
    const int m0 = warp_m * (kMPerWarp * 16);
    const int g = c_lane >> 2;
    const int mi = c_lane >> 3;
    const int ri = c_lane & 7;
    const int la_row = m0 + ri + ((mi & 1) << 3);
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;
    const int sfa_row = m0 + g + ((c_lane & 1) << 3);

    int b_base[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        b_base[p] = kFused ? ((p < 2 ? 0 : 128) + warp_n * 32 + (p & 1) * 16)
                           : (warp_n * 64 + p * 16);
    }
    uint32_t a_off[2], b_off[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        a_off[s] = static_cast<uint32_t>(nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        b_off[s] = static_cast<uint32_t>(nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }

    int g_ks = 0;
    int ws_seq = 0;
    [[maybe_unused]] int b_seq = 0;
    while (pos < sh.s_meta[3]) {
        const int kt = sh.s_meta[5];
        const int unit_in_e = m_tile * n_tiles + n_tile;
        const int p_u = e_base + unit_in_e * kt;
        const int s0 = pos - p_u;
        const int rem = sh.s_meta[3] - p_u;
        const int s1 = (rem < kt) ? rem : kt;

        const int m_start = m_tile * TileM;
        const int n_start = n_tile * kTileN;
        const MoeUnit unit{
            e, tok_off, tok_cnt, m_tile, n_tile, m_start,
            (m_start + TileM < tok_cnt) ? (m_start + TileM) : tok_cnt,
            n_start, (n_start + kTileN < N) ? (n_start + kTileN) : N};
        const int m_valid = unit.m_end - unit.m_start;
        const int n0 = kFused ? (n_tile * kCH) : n_start;

        float acc[kMPerWarp][8][4];
        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                acc[m_i][nb][0] = 0.0f;
                acc[m_i][nb][1] = 0.0f;
                acc[m_i][nb][2] = 0.0f;
                acc[m_i][nb][3] = 0.0f;
            }
        }

        int live_cnt = (m_valid - m0 + 15) >> 4;
        if (live_cnt > kMPerWarp) {
            live_cnt = kMPerWarp;
        }
        const int warp_col0 = kFused ? (n0 + warp_n * 32) : (n0 + warp_n * 64);
        if (live_cnt < 0 || warp_col0 >= (kFused ? pair : N)) {
            live_cnt = 0;
        }

        if (live_cnt == 0) {
            #pragma unroll 1
            for (int ks = s0; ks < s1; ++ks) {
                #pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    const int stage = g_ks % kNS;
                    if constexpr (kTwoTerm || Policy::kIsW4A8) {
                        if (kTwoTerm ? (term == 0) : ((ks == s0) || ((ks & 1) == 0))) {
                            ++b_seq;
                        }
                    }
                    if (UseWScaleTma && (term == 0) && ((ks == s0) || ((ks & kWsMask) == 0))) {
                        ++ws_seq;
                    }
                    tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);
                    tma_fence_async_reads();
                    __syncwarp();
                    if (c_lane == 0) {
                        tma_mbar_arrive(&sh.empty[stage]);
                    }
                    ++g_ks;
                }
            }
        } else {
            const auto run_live = [&](const auto lm_tag) {
                constexpr int kLM = decltype(lm_tag)::value;
                [[maybe_unused]] int sc_slot = (ws_seq > 0) ? ((ws_seq - 1) & 3) : 0;
                [[maybe_unused]] int b_slot = (b_seq > 0) ? ((b_seq - 1) % kNS) : 0;
                #pragma unroll 1
                for (int ks = s0; ks < s1; ++ks) {
                    #pragma unroll
                    for (int term = 0; term < Terms; ++term) {
                        const int stage = g_ks % kNS;
                        if constexpr (kTwoTerm || Policy::kIsW4A8) {
                            if (kTwoTerm ? (term == 0) : ((ks == s0) || ((ks & 1) == 0))) {
                                b_slot = b_seq % kNS;
                                ++b_seq;
                            }
                        }
                        if constexpr (UseWScaleTma) {
                            if ((term == 0) && ((ks == s0) || ((ks & kWsMask) == 0))) {
                                sc_slot = ws_seq & 3;
                                ++ws_seq;
                            }
                        }
                        tma_mbar_wait(&sh.full[stage], (g_ks / kNS) & 1u);

                        const uint32_t a_base = smem_u32addr(sh.a_codes[stage]);
                        const uint32_t b_base_sm = smem_u32addr(
                            sh.b_codes[(kTwoTerm || Policy::kIsW4A8) ? b_slot : stage]);

                        #pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            uint32_t bf[4][4];
                            uint32_t sfb0[4], sfb1[4];
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                if constexpr (Policy::kIsW4A8) {
                                    uint32_t bf_raw_p[4];
                                    const uint32_t b_off_ks = (ks & 1) ? b_off[1] : b_off[0];
                                    nvfp4_ldmatrix_x4_u32(
                                        bf_raw_p, b_base_sm + b_off_ks + b_base[p] * 64);
                                    Policy::unpack_b_quad(bf_raw_p[s], bf[p][0], bf[p][1]);
                                    Policy::unpack_b_quad(bf_raw_p[2 + s], bf[p][2], bf[p][3]);
                                } else {
                                    nvfp4_ldmatrix_x4_u32(
                                        bf[p], b_base_sm + b_off[s] + b_base[p] * 64);
                                }
                                if constexpr (UseWScaleTma) {
                                    const uint8_t* bs_sc =
                                        sh.b_scales.tma[sc_slot] +
                                        ((ks & kWsMask) * kScaleBytesStage);
                                    sfb0[p] =
                                        Policy::load_scale_step(bs_sc + (b_base[p] + g) * 16, s);
                                    sfb1[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + 8 + g) * 16, s);
                                } else {
                                    const uint8_t* bs_sc =
                                        sh.b_scales.cp[kTwoTerm ? b_slot : stage];
                                    sfb0[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + g) * kNvFp4ScaleSlotBytes, s);
                                    sfb1[p] = Policy::load_scale_step(
                                        bs_sc + (b_base[p] + 8 + g) * kNvFp4ScaleSlotBytes, s);
                                }
                            }
                            #pragma unroll
                            for (int m_i = 0; m_i < kLM; ++m_i) {
                                uint32_t af[4];
                                nvfp4_ldmatrix_x4_u32(af, a_base + a_off[s] + m_i * 16 * 64);
                                const uint32_t sfa_s = Policy::load_scale_step(
                                    sh.a_scales[stage] +
                                        (sfa_row + m_i * 16) * kNvFp4ScaleSlotBytes,
                                    s);
                                #pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    Policy::mma_inplace(
                                        acc[m_i][2 * p], af, bf[p][0], bf[p][1], sfa_s, sfb0[p]);
                                    Policy::mma_inplace(
                                        acc[m_i][2 * p + 1], af, bf[p][2], bf[p][3], sfa_s,
                                        sfb1[p]);
                                }
                            }
                        }
                        tma_fence_async_reads();
                        __syncwarp();
                        if (c_lane == 0) {
                            tma_mbar_arrive(&sh.empty[stage]);
                        }
                        ++g_ks;
                    }
                }
            };
            tma_with_live<kMPerWarp>(live_cnt, run_live);
        }

        auto write_epilogue = [&](const MoeUnit& u_ref, const float (&acc_ref)[kMPerWarp][8][4],
                                  int ctid) {
            if constexpr (EpilogueMode == 0) {
                RegStoreBf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, nullptr, N, M_total, w_groups, 0, 1.0f};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 1) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false> ep{
                    out, a_gs, w_gs, N >> 1, w_groups};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 3) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, true> ep{
                    out, a_gs, w_gs, N >> 1, w_groups, act_p0, act_p1};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 4) {
                RegFusedSiluMulBf16Epilogue<TileM, kTileN, 2, 4, false, float> ep{
                    reinterpret_cast<float*>(out), a_gs, w_gs, N >> 1, w_groups};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 5) {
                RegClampedRelu2Bf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, N, M_total, w_groups, act_p0};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 6) {
                RegClampedRelu2MxFp8Epilogue<TileM, kTileN, 2, 4> ep{
                    reinterpret_cast<uint8_t*>(out),
                    const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(routing_weights)),
                    a_gs, w_gs, N, M_total, w_groups, act_p0};
                ep(u_ref, acc_ref, ctid);
            } else if constexpr (EpilogueMode == 7) {
                RegFusedSiluMulNvFp4Epilogue<TileM, kTileN, 2, 4, Terms> ep{
                    reinterpret_cast<uint8_t*>(out), out_scale, a_gs, w_gs, M_total, N >> 1,
                    w_groups, act_p0};
                ep(u_ref, acc_ref, ctid);
            } else {
                RegWeightedScatterAddBf16Epilogue<TileM, kTileN, 2, 4> ep{
                    out, a_gs, w_gs, token_ids, routing_weights, N, w_groups};
                ep(u_ref, acc_ref, ctid);
            }
        };

        if (s0 == 0 && s1 == kt) {
            write_epilogue(unit, acc, ct);
        } else {
            const int W_i = sh.s_meta[0];
            const int P_i = sh.s_meta[1];
            const int i0 = cta_of(p_u, W_i, P_i);
            const int i1 = cta_of(p_u + kt - 1, W_i, P_i);
            arbi::streamk::detail::finish_unit_reg_256<TileM, kTileN, 2, 4, kDefaultFanIn>(
                unit, cta, i0, i1, p_u, W_i, P_i, ws, acc, sh.s_x, sh.s_flag, ct, write_epilogue);
        }

        pos = p_u + s1;
        if (pos >= sh.s_meta[3]) {
            break;
        }
        if (++n_tile >= n_tiles) {
            n_tile = 0;
            if (++m_tile >= e_m_tiles) {
                m_tile = 0;
                e_base += e_m_tiles * sh.s_meta[4];
                do {
                    ++e;
                    tok_off = expert_offsets[e];
                    tok_cnt = expert_offsets[e + 1] - tok_off;
                } while (tok_cnt <= 0);
                e_m_tiles = (tok_cnt + TileM - 1) / TileM;
            }
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Host 3D TMA Descriptor Cache (driver entry point, zero extra link flags)
// ---------------------------------------------------------------------------
using TmaEncodeTiledFn = CUresult(CUDAAPI*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TmaEncodeTiledFn get_tma_encode_fn()
{
    static const TmaEncodeTiledFn fn = []() -> TmaEncodeTiledFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion(
                "cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) != cudaSuccess ||
            !fp) {
            return nullptr;
        }
        return reinterpret_cast<TmaEncodeTiledFn>(fp);
    }();
    return fn;
}

inline bool get_tma_desc_3d(
    NvFp4TmaDesc* out,
    const void* base,
    uint64_t d0,
    uint64_t d1,
    uint64_t d2,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle)
{
    const TmaEncodeTiledFn f = get_tma_encode_fn();
    if (!f) {
        return false;
    }
    struct Entry {
        const void* base = nullptr;
        uint64_t d0 = 0, d1 = 0, d2 = 0;
        uint32_t box0 = 0, box1 = 0;
        CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
        NvFp4TmaDesc desc{};
    };
    static constexpr int kCap = 256;
    static Entry cache[kCap];
    static int next_evict = 0;
    static std::mutex mu;

    std::lock_guard<std::mutex> lock(mu);
    for (int i = 0; i < kCap; ++i) {
        const Entry& e = cache[i];
        if (e.base == base && e.d0 == d0 && e.d1 == d1 && e.d2 == d2 && e.box0 == box0 &&
            e.box1 == box1 && e.swizzle == swizzle) {
            *out = e.desc;
            return true;
        }
    }

    CUtensorMap m{};
    const cuuint64_t dim[3] = {d0, d1, d2};
    const cuuint64_t str[2] = {d0, d0 * d1};
    const cuuint32_t box[3] = {box0, box1, 1u};
    const cuuint32_t es[3] = {1u, 1u, 1u};
    const CUresult rc = f(
        &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(base), dim, str, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) {
        return false;
    }
    Entry& slot = cache[next_evict];
    next_evict = (next_evict + 1) % kCap;
    slot.base = base;
    slot.d0 = d0;
    slot.d1 = d1;
    slot.d2 = d2;
    slot.box0 = box0;
    slot.box1 = box1;
    slot.swizzle = swizzle;
    std::memcpy(&slot.desc, &m, sizeof m);
    *out = slot.desc;
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic SMEM opt-in helper (configured once per kernel, CUDAGraph-safe)
// ---------------------------------------------------------------------------
template <typename KernelT>
inline void ensure_smem(KernelT kernel, int smem_bytes)
{
    if (smem_bytes <= 48 * 1024) {
        return;
    }
    static std::mutex mu;
    static std::unordered_map<const void*, int> configured;
    const void* key = reinterpret_cast<const void*>(kernel);
    std::lock_guard<std::mutex> lock(mu);
    auto it = configured.find(key);
    if (it == configured.end() || it->second < smem_bytes) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        configured[key] = smem_bytes;
    }
}


// Cross-TU launch entry points (compiled in parallel by bake_units)
bool launch_moe_tma_nvfp4(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int M_total, int N, int K, int w_groups,
    int tile_m, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    StreamkWorkspace ws, cudaStream_t stream, uint8_t* out_scale = nullptr);

bool launch_moe_tma_nvfp4_t2(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int M_total, int N, int K, int w_groups,
    int tile_m, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    StreamkWorkspace ws, cudaStream_t stream, uint8_t* out_scale = nullptr);

bool launch_moe_tma_nvfp4_gather(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int A_rows, int M_total, int N, int K, int w_groups,
    int tile_m, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    cudaStream_t stream, uint8_t* out_scale = nullptr);

bool launch_moe_tma_nvfp4_gather_t2(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int A_rows, int M_total, int N, int K, int w_groups,
    int tile_m, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    cudaStream_t stream, uint8_t* out_scale = nullptr);

void launch_dense_mxfp4(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const __nv_bfloat16* bias, __nv_bfloat16* out,
    int M, int N, int K, int w_groups, float alpha_f,
    int tile_m, int tile_n, int tile_k, int g_ctas, StreamkWorkspace ws, cudaStream_t stream);

void launch_moe_mxfp4(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int M_total, int N, int K, int w_groups,
    int tile_m, int tile_n, int tile_k, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    StreamkWorkspace ws, cudaStream_t stream);

void launch_moe_mxfp8(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int M_total, int N, int K, int w_groups,
    int tile_m, int tile_n, int tile_k, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    StreamkWorkspace ws, cudaStream_t stream);

void launch_dense_mxfp4_w4a8(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const __nv_bfloat16* bias, __nv_bfloat16* out,
    int M, int N, int K, int w_groups, float alpha_f,
    int tile_m, int tile_n, int tile_k, int g_ctas, StreamkWorkspace ws, cudaStream_t stream);

void launch_moe_mxfp4_w4a8(
    const uint8_t* a_code, const uint8_t* a_scale, const float* a_gs,
    const uint8_t* w_code, const uint8_t* w_scale, const float* w_gs,
    const int32_t* expert_offsets, const int32_t* token_ids, const float* routing_weights,
    __nv_bfloat16* out, int num_experts, int M_total, int N, int K, int w_groups,
    int tile_m, int tile_n, int tile_k, int g_ctas, int epilogue_mode, float act_p0, float act_p1,
    StreamkWorkspace ws, cudaStream_t stream, uint8_t* out_scale = nullptr);

}  // namespace arbi_streamk_nvfp4
