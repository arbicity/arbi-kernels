// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Separate compilation unit for Blackwell sm_120a 3D-TMA Warp-Specialized
// 2-term residual NVFP4 Grouped-MoE kernels (TileM in {32, 64, 128}, Terms=2)
// so ninja compiles Terms=1 and Terms=2 TMA units in parallel.

#include "moe/nvfp4/_streamk_nvfp4_tma_kernels.cuh"

namespace arbi_streamk_nvfp4 {

bool launch_moe_tma_nvfp4_t2(
    const uint8_t* a_code,
    const uint8_t* a_scale,
    const float* a_gs,
    const uint8_t* w_code,
    const uint8_t* w_scale,
    const float* w_gs,
    const int32_t* expert_offsets,
    const int32_t* token_ids,
    const float* routing_weights,
    __nv_bfloat16* out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    int tile_m,
    int g_ctas,
    int epilogue_mode,
    float act_p0,
    float act_p1,
    StreamkWorkspace ws,
    cudaStream_t stream,
    uint8_t* out_scale)
{
    using Policy = MmaPolicyNvFp4;
    if ((K & 127) != 0) {
        return false;
    }
    const uint64_t d0_code = static_cast<uint64_t>(K >> 1);
    if (((reinterpret_cast<uintptr_t>(a_code) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_code) & 15u) != 0u) || ((d0_code & 63u) != 0u)) {
        return false;
    }

    auto try_tm = [&]<int TM>() -> bool {
        NvFp4TmaDesc ac_desc{}, ac_desc_32{}, ac_desc_64{}, wc_desc{}, ws_desc{};
        // 3D TMA descriptor with d2 = 2 (plane 0 = primary E2M1, plane 1 = residual E2M1).
        if (!get_tma_desc_3d(
                &ac_desc, a_code, d0_code, static_cast<uint64_t>(M_total), 2u, 64u,
                static_cast<uint32_t>(TM), CU_TENSOR_MAP_SWIZZLE_64B)) {
            return false;
        }
        if constexpr (TM > 32) {
            if (!get_tma_desc_3d(
                    &ac_desc_32, a_code, d0_code, static_cast<uint64_t>(M_total), 2u, 64u, 32u,
                    CU_TENSOR_MAP_SWIZZLE_64B)) {
                return false;
            }
        } else {
            ac_desc_32 = ac_desc;
        }
        if constexpr (TM == 128) {
            if (!get_tma_desc_3d(
                    &ac_desc_64, a_code, d0_code, static_cast<uint64_t>(M_total), 2u, 64u, 64u,
                    CU_TENSOR_MAP_SWIZZLE_64B)) {
                return false;
            }
        } else {
            ac_desc_64 = ac_desc;
        }
        if (!get_tma_desc_3d(
                &wc_desc, w_code, d0_code, static_cast<uint64_t>(N),
                static_cast<uint64_t>(num_experts), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) {
            return false;
        }
        constexpr int kSmem = static_cast<int>(sizeof(NvFp4TmaShared<TM, 3, 256>));
        const uint64_t d0_sc = static_cast<uint64_t>(K >> Policy::kScaleShift);
        const bool try_ws_tma =
            ((K & 255) == 0) && ((d0_sc & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_scale) & 15u) == 0u);
        const bool use_ws_tma =
            try_ws_tma &&
            get_tma_desc_3d(
                &ws_desc, w_scale, d0_sc, static_cast<uint64_t>(N),
                static_cast<uint64_t>(num_experts), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE);

        const int min_units = ((M_total + TM - 1) / TM) * ((N + 255) / 256);
        const bool guaranteed_dp = (min_units >= g_ctas);

        if (guaranteed_dp && use_ws_tma &&
            ((reinterpret_cast<uintptr_t>(a_scale) & 15u) == 0u)) {
            NvFp4TmaDesc as_desc{}, as_desc_32{}, as_desc_64{};
            bool as_ok = get_tma_desc_3d(
                &as_desc, a_scale, d0_sc, static_cast<uint64_t>(M_total), 2u, 16u,
                static_cast<uint32_t>(TM), CU_TENSOR_MAP_SWIZZLE_NONE);
            if (as_ok) {
                if constexpr (TM > 32) {
                    as_ok = get_tma_desc_3d(
                        &as_desc_32, a_scale, d0_sc, static_cast<uint64_t>(M_total), 2u, 16u, 32u,
                        CU_TENSOR_MAP_SWIZZLE_NONE);
                } else {
                    as_desc_32 = as_desc;
                }
            }
            if (as_ok) {
                if constexpr (TM == 128) {
                    as_ok = get_tma_desc_3d(
                        &as_desc_64, a_scale, d0_sc, static_cast<uint64_t>(M_total), 2u, 16u, 64u,
                        CU_TENSOR_MAP_SWIZZLE_NONE);
                } else {
                    as_desc_64 = as_desc;
                }
            }
            if (as_ok) {
                constexpr int kFastNS = (TM == 128) ? 2 : 3;
                constexpr int kFastSmem =
                    static_cast<int>(sizeof(NvFp4TmaMoeDpShared<TM, kFastNS, 2>));
                auto run_fast = [&]<int Mode>() {
                    auto kernel = streamk_nvfp4_tma_moe_dp_fast_kernel<TM, Mode, Policy, 2, false>;
                    ensure_smem(kernel, kFastSmem);
                    const NvFp4TmaASrc a_src{
                        ac_desc, ac_desc_32, ac_desc_64, as_desc, as_desc_32, as_desc_64};
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kFastSmem, stream, a_src, wc_desc,
                        ws_desc, a_gs, w_gs, expert_offsets, token_ids, routing_weights, out,
                        num_experts, M_total, N, K, w_groups, act_p0, act_p1, out_scale);
                };
                if (epilogue_mode == 0) run_fast.template operator()<0>();
                else if (epilogue_mode == 1) run_fast.template operator()<1>();
                else if (epilogue_mode == 2) run_fast.template operator()<2>();
                else if (epilogue_mode == 3) run_fast.template operator()<3>();
                else if (epilogue_mode == 4) run_fast.template operator()<4>();
                else if (epilogue_mode == 7) run_fast.template operator()<7>();
                else TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
                return true;
            }
        }

        auto dispatch_mode = [&]<bool UseWs>() {
            auto run_dp = [&]<int Mode>() {
                auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, Mode, Policy, 2>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, act_p0,
                    act_p1, out_scale);
            };
            auto run_sk = [&]<int Mode>() {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, Mode, Policy, 2>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1, out_scale);
            };
            if (guaranteed_dp) {
                if (epilogue_mode == 0) run_dp.template operator()<0>();
                else if (epilogue_mode == 1) run_dp.template operator()<1>();
                else if (epilogue_mode == 2) run_dp.template operator()<2>();
                else if (epilogue_mode == 3) run_dp.template operator()<3>();
                else if (epilogue_mode == 4) run_dp.template operator()<4>();
                else if (epilogue_mode == 7) run_dp.template operator()<7>();
                else TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
                return;
            }
            if (epilogue_mode == 0) run_sk.template operator()<0>();
            else if (epilogue_mode == 1) run_sk.template operator()<1>();
            else if (epilogue_mode == 2) run_sk.template operator()<2>();
            else if (epilogue_mode == 3) run_sk.template operator()<3>();
            else if (epilogue_mode == 4) run_sk.template operator()<4>();
            else if (epilogue_mode == 7) run_sk.template operator()<7>();
            else TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
        };
        if (use_ws_tma) {
            dispatch_mode.template operator()<true>();
        } else {
            dispatch_mode.template operator()<false>();
        }
        return true;
    };

    if (tile_m == 32) {
        return try_tm.template operator()<32>();
    }
    if (tile_m == 64) {
        return try_tm.template operator()<64>();
    }
    if (tile_m == 128) {
        return try_tm.template operator()<128>();
    }
    return false;
}

bool launch_moe_tma_nvfp4_gather_t2(
    const uint8_t* a_code,
    const uint8_t* a_scale,
    const float* a_gs,
    const uint8_t* w_code,
    const uint8_t* w_scale,
    const float* w_gs,
    const int32_t* expert_offsets,
    const int32_t* token_ids,
    const float* routing_weights,
    __nv_bfloat16* out,
    int num_experts,
    int A_rows,
    int M_total,
    int N,
    int K,
    int w_groups,
    int tile_m,
    int g_ctas,
    int epilogue_mode,
    float act_p0,
    float act_p1,
    cudaStream_t stream,
    uint8_t* out_scale)
{
    using Policy = MmaPolicyNvFp4;
    if (token_ids == nullptr || (K & 255) != 0) {
        return false;
    }
    const uint64_t d0_code = static_cast<uint64_t>(K >> 1);
    const uint64_t d0_sc = static_cast<uint64_t>(K >> Policy::kScaleShift);
    if (((reinterpret_cast<uintptr_t>(a_code) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(a_scale) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_code) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_scale) & 15u) != 0u) ||
        ((d0_code & 63u) != 0u) || ((d0_sc & 15u) != 0u)) {
        return false;
    }
    if (epilogue_mode != 0 && epilogue_mode != 1 && epilogue_mode != 3 && epilogue_mode != 4 &&
        epilogue_mode != 7) {
        return false;
    }

    auto try_tm = [&]<int TM>() -> bool {
        const int min_units = ((M_total + TM - 1) / TM) * ((N + 255) / 256);
        if (min_units < g_ctas) {
            return false;
        }
        NvFp4TmaDesc wc_desc{}, ws_desc{};
        if (!get_tma_desc_3d(
                &wc_desc, w_code, d0_code, static_cast<uint64_t>(N),
                static_cast<uint64_t>(num_experts), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) {
            return false;
        }
        if (!get_tma_desc_3d(
                &ws_desc, w_scale, d0_sc, static_cast<uint64_t>(N),
                static_cast<uint64_t>(num_experts), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) {
            return false;
        }
        constexpr int kFastNS = (TM == 128) ? 2 : 3;
        constexpr int kFastSmem = static_cast<int>(sizeof(NvFp4TmaMoeDpShared<TM, kFastNS, 2>));
        auto run = [&]<int Mode>() {
            auto kernel = streamk_nvfp4_tma_moe_dp_fast_kernel<TM, Mode, Policy, 2, true>;
            ensure_smem(kernel, kFastSmem);
            const NvFp4GatherASrc a_src{a_code, a_scale, A_rows};
            ARBI_PDL_LAUNCH(
                kernel, dim3(g_ctas), dim3(384), kFastSmem, stream, a_src, wc_desc, ws_desc, a_gs,
                w_gs, expert_offsets, token_ids, routing_weights, out, num_experts, M_total, N, K,
                w_groups, act_p0, act_p1, out_scale);
        };
        if (epilogue_mode == 0) run.template operator()<0>();
        else if (epilogue_mode == 1) run.template operator()<1>();
        else if (epilogue_mode == 3) run.template operator()<3>();
        else if (epilogue_mode == 4) run.template operator()<4>();
        else if (epilogue_mode == 7) run.template operator()<7>();
        return true;
    };

    if (tile_m == 32) return try_tm.template operator()<32>();
    if (tile_m == 64) return try_tm.template operator()<64>();
    if (tile_m == 128) return try_tm.template operator()<128>();
    return false;
}

}  // namespace arbi_streamk_nvfp4
