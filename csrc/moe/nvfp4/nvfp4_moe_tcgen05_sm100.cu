// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Separate compilation unit for Blackwell DC (sm_100a, B200 / GB200)
// 3D-TMA + tcgen05.mma block-scaled NVFP4 Grouped-MoE prefill kernels
// (TileM in {32, 64, 128}, TileN=256, TileK=128, Terms in {1, 2}).

#include "moe/nvfp4/_streamk_nvfp4_tma_kernels.cuh"
#include "moe/nvfp4/_streamk_nvfp4_tcgen05_sm100.cuh"

namespace arbi_streamk_nvfp4 {

namespace {

inline std::pair<int, int> current_device_cc()
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return {0, 0};
    }
    static std::mutex mu;
    static std::unordered_map<int, std::pair<int, int>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) {
        return it->second;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return {0, 0};
    }
    cache.emplace(dev, std::make_pair(major, minor));
    return {major, minor};
}

template <typename KernelT>
inline int kernel_binary_version(KernelT kernel)
{
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(kernel)) != cudaSuccess) {
        return 0;
    }
    return fa.binaryVersion;
}

}  // namespace

bool launch_moe_tcgen05_sm100(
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
    int terms,
    float act_p0,
    float act_p1,
    cudaStream_t stream,
    uint8_t* out_scale)
{
    using namespace arbi::streamk::sm100_tcgen05;

    const auto [cc_major, cc_minor] = current_device_cc();
    if (cc_major != 10 || cc_minor != 0) {
        return false;
    }
    if (terms != 1 && terms != 2) {
        return false;
    }
    if ((K & 255) != 0) {
        return false;
    }
    const uint64_t d0_code = static_cast<uint64_t>(K >> 1);
    const uint64_t d0_sc = static_cast<uint64_t>(K >> 4);
    if (((reinterpret_cast<uintptr_t>(a_code) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_code) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(a_scale) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_scale) & 15u) != 0u) ||
        ((d0_code & 63u) != 0u) || ((d0_sc & 15u) != 0u)) {
        return false;
    }

    auto try_launch = [&]<int TM, int TR>() -> bool {
        const int min_units = ((M_total + TM - 1) / TM) * ((N + kMmaN - 1) / kMmaN);
        if (min_units < g_ctas) {
            return false;
        }
        NvFp4TmaDesc ac_desc{}, as_desc{}, wc_desc{}, ws_desc{};
        if (!get_tma_desc_3d(
                &ac_desc, a_code, d0_code, static_cast<uint64_t>(M_total),
                static_cast<uint64_t>(TR), 64u, static_cast<uint32_t>(TM),
                CU_TENSOR_MAP_SWIZZLE_64B)) {
            return false;
        }
        if (!get_tma_desc_3d(
                &as_desc, a_scale, d0_sc, static_cast<uint64_t>(M_total),
                static_cast<uint64_t>(TR), 16u, static_cast<uint32_t>(TM),
                CU_TENSOR_MAP_SWIZZLE_NONE)) {
            return false;
        }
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

        constexpr int kSmem = static_cast<int>(sizeof(NvFp4Tcgen05Shared<TM, 4, TR>));
        auto run_mode = [&]<int Mode>() -> bool {
            auto kernel = streamk_nvfp4_tcgen05_moe_dp_kernel<TM, Mode, TR>;
            const int bin_ver = kernel_binary_version(kernel);
            if (!should_dispatch_sm100_tcgen05(
                    cc_major, cc_minor, bin_ver, TM, kMmaN, kStageK, K)) {
                return false;
            }
            ensure_smem(kernel, kSmem);
            ARBI_PDL_LAUNCH(
                kernel, dim3(g_ctas), dim3(256), kSmem, stream, ac_desc, as_desc, wc_desc, ws_desc,
                a_gs, w_gs, expert_offsets, token_ids, routing_weights, out, num_experts, M_total,
                N, K, w_groups, act_p0, act_p1, out_scale);
            return true;
        };

        if (epilogue_mode == 0) return run_mode.template operator()<0>();
        if (epilogue_mode == 1) return run_mode.template operator()<1>();
        if (epilogue_mode == 2) return run_mode.template operator()<2>();
        if (epilogue_mode == 3) return run_mode.template operator()<3>();
        if (epilogue_mode == 4) return run_mode.template operator()<4>();
        if (epilogue_mode == 7) return run_mode.template operator()<7>();
        return false;
    };

    auto dispatch_terms = [&]<int TM>() -> bool {
        if (terms == 2) {
            return try_launch.template operator()<TM, 2>();
        }
        return try_launch.template operator()<TM, 1>();
    };

    if (tile_m == 32) return dispatch_terms.template operator()<32>();
    if (tile_m == 64) return dispatch_terms.template operator()<64>();
    if (tile_m == 128) return dispatch_terms.template operator()<128>();
    return false;
}

}  // namespace arbi_streamk_nvfp4
