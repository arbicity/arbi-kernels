// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Separate compilation unit for Blackwell sm_120a / sm_121a hardware block-scaled
// MXFP8 (kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32, ue8m0 per-32)
// Grouped-MoE Stream-K kernels, dynamic MXFP8 quantizer, and W8A16 decode/verify:
//   - launch_moe_mxfp8:      3D-TMA WarpSpec (TM in {32, 64, 128}) + reg fallback
//   - mxfp8_quant_scatter:   1-launch PDL-chained MXFP8 quant + expert-slot scatter
//   - mxfp8_quant_rows:      1-launch PDL-chained MXFP8 row quantizer
//   - w8a16_moe_decode:      T=1..64 zero-quant W8A16 MXFP8 MoE decode & verify

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "moe/nvfp4/_streamk_mxfp8_w8a16_moe_decode.cuh"
#include "moe/nvfp4/_streamk_nvfp4_moe_prep.cuh"
#include "moe/nvfp4/_streamk_nvfp4_tma_kernels.cuh"

namespace arbi_streamk_nvfp4 {

void launch_moe_mxfp8(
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
    int tile_n,
    int tile_k,
    int g_ctas,
    int epilogue_mode,
    float act_p0,
    float act_p1,
    StreamkWorkspace ws,
    cudaStream_t stream)
{
    using Policy = MmaPolicyMxFp8;

    auto launch_reg_mode = [&]<int TM, int TN, int ST, int WM, int WN, int MB, int MODE>() {
        constexpr int kSmem = nvfp4_reg_smem_bytes<TM, TN, ST>();
        auto kernel = streamk_nvfp4_moe_reg_kernel<TM, TN, ST, WM, WN, MB, MODE, Policy>;
        ensure_smem(kernel, kSmem);
        ARBI_PDL_LAUNCH(
            kernel, dim3(g_ctas), dim3(WM * WN * 32), kSmem, stream, a_code, a_scale, a_gs, w_code,
            w_scale, w_gs, expert_offsets, token_ids, routing_weights, out, num_experts, M_total,
            N, K, w_groups, ws, act_p0, act_p1);
    };

    auto launch_reg = [&]<int TM, int TN, int ST, int WM, int WN, int MB>() {
        if (epilogue_mode == 0) {
            launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 0>();
        } else if (epilogue_mode == 1) {
            launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 1>();
        } else if (epilogue_mode == 2) {
            launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 2>();
        } else if (epilogue_mode == 3) {
            launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 3>();
        } else if (epilogue_mode == 4) {
            launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 4>();
        } else {
            TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
        }
    };

    auto try_tma = [&]<int TM>() -> bool {
        if ((K & 63) != 0) {
            return false;
        }
        const uint64_t d0_code = static_cast<uint64_t>(K);
        if (((reinterpret_cast<uintptr_t>(a_code) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_code) & 15u) != 0u) || ((d0_code & 63u) != 0u)) {
            return false;
        }
        NvFp4TmaDesc ac_desc{}, ac_desc_32{}, ac_desc_64{}, wc_desc{}, ws_desc{};
        if (!get_tma_desc_3d(
                &ac_desc, a_code, d0_code, static_cast<uint64_t>(M_total), 1u, 64u,
                static_cast<uint32_t>(TM), CU_TENSOR_MAP_SWIZZLE_64B)) {
            return false;
        }
        if constexpr (TM > 32) {
            if (!get_tma_desc_3d(
                    &ac_desc_32, a_code, d0_code, static_cast<uint64_t>(M_total), 1u, 64u, 32u,
                    CU_TENSOR_MAP_SWIZZLE_64B)) {
                return false;
            }
        } else {
            ac_desc_32 = ac_desc;
        }
        if constexpr (TM == 128) {
            if (!get_tma_desc_3d(
                    &ac_desc_64, a_code, d0_code, static_cast<uint64_t>(M_total), 1u, 64u, 64u,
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
            ((K & 511) == 0) && ((d0_sc & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_scale) & 15u) == 0u);
        const bool use_ws_tma =
            try_ws_tma &&
            get_tma_desc_3d(
                &ws_desc, w_scale, d0_sc, static_cast<uint64_t>(N),
                static_cast<uint64_t>(num_experts), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE);

        const int min_units = ((M_total + TM - 1) / TM) * ((N + 255) / 256);
        const bool guaranteed_dp = (min_units >= g_ctas);

        auto dispatch_mode = [&]<bool UseWs>() {
            if (guaranteed_dp) {
                if (epilogue_mode == 0) {
                    auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, 0, Policy>;
                    ensure_smem(kernel, kSmem);
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                        ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                        token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups,
                        act_p0, act_p1);
                } else if (epilogue_mode == 1) {
                    auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, 1, Policy>;
                    ensure_smem(kernel, kSmem);
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                        ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                        token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups,
                        act_p0, act_p1);
                } else if (epilogue_mode == 2) {
                    auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, 2, Policy>;
                    ensure_smem(kernel, kSmem);
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                        ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                        token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups,
                        act_p0, act_p1);
                } else if (epilogue_mode == 3) {
                    auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, 3, Policy>;
                    ensure_smem(kernel, kSmem);
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                        ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                        token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups,
                        act_p0, act_p1);
                } else if (epilogue_mode == 4) {
                    auto kernel = streamk_nvfp4_tma_moe_dp_kernel<TM, UseWs, 4, Policy>;
                    ensure_smem(kernel, kSmem);
                    ARBI_PDL_LAUNCH(
                        kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                        ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                        token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups,
                        act_p0, act_p1);
                } else {
                    TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
                }
                return;
            }
            if (epilogue_mode == 0) {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, 0, Policy>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1);
            } else if (epilogue_mode == 1) {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, 1, Policy>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1);
            } else if (epilogue_mode == 2) {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, 2, Policy>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1);
            } else if (epilogue_mode == 3) {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, 3, Policy>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1);
            } else if (epilogue_mode == 4) {
                auto kernel = streamk_nvfp4_tma_moe_kernel<TM, UseWs, 4, Policy>;
                ensure_smem(kernel, kSmem);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(g_ctas), dim3(384), kSmem, stream, ac_desc, ac_desc_32,
                    ac_desc_64, wc_desc, ws_desc, a_scale, a_gs, w_scale, w_gs, expert_offsets,
                    token_ids, routing_weights, out, num_experts, M_total, N, K, w_groups, ws,
                    act_p0, act_p1);
            } else {
                TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
            }
        };
        if (use_ws_tma) {
            dispatch_mode.template operator()<true>();
        } else {
            dispatch_mode.template operator()<false>();
        }
        return true;
    };

    if (tile_m == 16 && tile_n == 64 && tile_k == 64) {
        launch_reg.template operator()<16, 64, 3, 1, 4, 2>();
    } else if (tile_m == 32 && tile_n == 128 && tile_k == 64) {
        launch_reg.template operator()<32, 128, 3, 1, 4, 2>();
    } else if (tile_m == 32 && tile_n == 256 && tile_k == 64) {
        if (!try_tma.template operator()<32>()) {
            launch_reg.template operator()<32, 128, 3, 1, 4, 2>();
        }
    } else if (tile_m == 64 && tile_n == 128 && tile_k == 64) {
        launch_reg.template operator()<64, 128, 3, 2, 4, 2>();
    } else if ((tile_m == 64 || tile_m == 128) && tile_n == 256 && tile_k == 64) {
        if (!try_tma.template operator()<64>()) {
            launch_reg.template operator()<64, 128, 3, 2, 4, 2>();
        }
    } else if (tile_m == 128 && tile_n == 128 && tile_k == 64) {
        launch_reg.template operator()<128, 128, 3, 4, 2, 1>();
    } else {
        TORCH_CHECK(false, "Unsupported Stream-K MXFP8 MoE tile (",
                    tile_m, ", ", tile_n, ", ", tile_k, ")");
    }
}

// ---------------------------------------------------------------------------
// Host launch: mxfp8_quant_scatter (PDL-chained)
// ---------------------------------------------------------------------------
void mxfp8_quant_scatter(
    const at::Tensor& x,
    const at::Tensor& slot_pos,
    int64_t top_k,
    at::Tensor& out_code,
    at::Tensor& out_scale)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2,
                "mxfp8_quant_scatter: x must be contiguous CUDA 2D");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 32) == 0 && (K >> 4) <= kQuantMaxThreads,
                "mxfp8_quant_scatter: K must be a positive multiple of 32 <= 16384, got ", K);
    TORCH_CHECK(slot_pos.is_cuda() && slot_pos.is_contiguous() && slot_pos.dtype() == at::kInt &&
                    slot_pos.numel() == rows * top_k,
                "mxfp8_quant_scatter: slot_pos shape/dtype mismatch");
    TORCH_CHECK(out_code.is_cuda() && out_code.is_contiguous() && out_code.dtype() == at::kByte &&
                    out_code.size(0) == rows * top_k && out_code.size(1) == K,
                "mxfp8_quant_scatter: out_code shape/dtype mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kByte && out_scale.size(0) == rows * top_k &&
                    out_scale.size(1) == K / 32,
                "mxfp8_quant_scatter: out_scale shape/dtype mismatch");
    if (rows == 0 || top_k == 0) {
        return;
    }

    const int n_chunks = static_cast<int>(K >> 4);
    const int threads = ((n_chunks + 31) / 32) * 32;
    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto launch = [&]<typename SrcT>() {
        if (threads <= 256) {
            ARBI_PDL_LAUNCH(
                (streamk_mxfp8_quant_kernel<SrcT, true, 256>), dim3(static_cast<unsigned>(rows)),
                dim3(static_cast<unsigned>(threads)), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K),
                slot_pos.data_ptr<int32_t>(), static_cast<int>(top_k), nullptr,
                out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>());
        } else {
            ARBI_PDL_LAUNCH(
                (streamk_mxfp8_quant_kernel<SrcT, true, kQuantMaxThreads>),
                dim3(static_cast<unsigned>(rows)), dim3(static_cast<unsigned>(threads)), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K),
                slot_pos.data_ptr<int32_t>(), static_cast<int>(top_k), nullptr,
                out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>());
        }
    };
    if (x.dtype() == at::kBFloat16) {
        launch.template operator()<__nv_bfloat16>();
    } else if (x.dtype() == at::kHalf) {
        launch.template operator()<__half>();
    } else if (x.dtype() == at::kFloat) {
        launch.template operator()<float>();
    } else {
        TORCH_CHECK(false, "mxfp8_quant_scatter: unsupported x dtype ", x.dtype());
    }
}

// ---------------------------------------------------------------------------
// Host launch: mxfp8_quant_rows (PDL-chained)
// ---------------------------------------------------------------------------
void mxfp8_quant_rows(
    const at::Tensor& x,
    const std::optional<at::Tensor>& expert_offsets,
    at::Tensor& out_code,
    at::Tensor& out_scale)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2,
                "mxfp8_quant_rows: x must be contiguous CUDA 2D");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 32) == 0 && (K >> 4) <= kQuantMaxThreads,
                "mxfp8_quant_rows: K must be a positive multiple of 32 <= 16384, got ", K);
    TORCH_CHECK(out_code.is_cuda() && out_code.is_contiguous() && out_code.dtype() == at::kByte &&
                    out_code.size(0) == rows && out_code.size(1) == K,
                "mxfp8_quant_rows: out_code shape/dtype mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kByte && out_scale.size(0) == rows &&
                    out_scale.size(1) == K / 32,
                "mxfp8_quant_rows: out_scale shape/dtype mismatch");
    const int32_t* valid_rows_ptr = nullptr;
    if (expert_offsets.has_value()) {
        TORCH_CHECK(expert_offsets->is_cuda() && expert_offsets->is_contiguous() &&
                        expert_offsets->dtype() == at::kInt && expert_offsets->numel() >= 2,
                    "mxfp8_quant_rows: expert_offsets must be contiguous CUDA int32 [E + 1]");
        valid_rows_ptr = expert_offsets->data_ptr<int32_t>() + (expert_offsets->numel() - 1);
    }
    if (rows == 0) {
        return;
    }

    const int n_chunks = static_cast<int>(K >> 4);
    const int threads = ((n_chunks + 31) / 32) * 32;
    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto launch = [&]<typename SrcT>() {
        if (threads <= 256) {
            ARBI_PDL_LAUNCH(
                (streamk_mxfp8_quant_kernel<SrcT, false, 256>), dim3(static_cast<unsigned>(rows)),
                dim3(static_cast<unsigned>(threads)), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K), nullptr, 1,
                valid_rows_ptr, out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>());
        } else {
            ARBI_PDL_LAUNCH(
                (streamk_mxfp8_quant_kernel<SrcT, false, kQuantMaxThreads>),
                dim3(static_cast<unsigned>(rows)), dim3(static_cast<unsigned>(threads)), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K), nullptr, 1,
                valid_rows_ptr, out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>());
        }
    };
    if (x.dtype() == at::kBFloat16) {
        launch.template operator()<__nv_bfloat16>();
    } else if (x.dtype() == at::kHalf) {
        launch.template operator()<__half>();
    } else if (x.dtype() == at::kFloat) {
        launch.template operator()<float>();
    } else {
        TORCH_CHECK(false, "mxfp8_quant_rows: unsupported x dtype ", x.dtype());
    }
}

// ---------------------------------------------------------------------------
// Host launch: w8a16_moe_decode (T = 1..64, zero activation quantization)
// ---------------------------------------------------------------------------
void w8a16_moe_decode(
    const at::Tensor& x,
    const at::Tensor& weights,
    const at::Tensor& topk_ids,
    const at::Tensor& w13_code,
    const at::Tensor& w13_scale,
    const at::Tensor& w2_code,
    const at::Tensor& w2_scale,
    const std::optional<at::Tensor>& shared,
    at::Tensor& i32_scratch,
    at::Tensor& h_mid_buf,
    at::Tensor& slot_out_buf,
    at::Tensor& out,
    int64_t act,
    double p0,
    double p1)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                    (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
                "w8a16_moe_decode: x must be contiguous CUDA bf16/fp16 [T, H]");
    const int T = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    TORCH_CHECK(H > 0 && (H % 128) == 0, "w8a16_moe_decode: H must be a multiple of 128, got ", H);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == at::kInt &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == T,
                "w8a16_moe_decode: topk_ids must be contiguous CUDA int32 [T, top_k]");
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dtype() == at::kFloat &&
                    weights.sizes() == topk_ids.sizes(),
                "w8a16_moe_decode: weights must be contiguous CUDA fp32 [T, top_k]");
    TORCH_CHECK(w13_code.is_cuda() && w13_code.is_contiguous() && w13_code.dtype() == at::kByte &&
                    w13_code.dim() == 3,
                "w8a16_moe_decode: w13_code must be contiguous CUDA uint8 [E, 2*I, H]");
    const int E = static_cast<int>(w13_code.size(0));
    const int inter = static_cast<int>(w2_code.size(2));
    TORCH_CHECK(E >= 1 && E <= kW4A16MaxExperts,
                "w8a16_moe_decode: n_experts must be in 1..", kW4A16MaxExperts);
    TORCH_CHECK(inter > 0 && (inter % 128) == 0,
                "w8a16_moe_decode: intermediate must be a multiple of 128");
    TORCH_CHECK(w13_code.size(1) == 2 * inter && w13_code.size(2) == H,
                "w8a16_moe_decode: w13_code shape mismatch");
    TORCH_CHECK(w13_scale.is_cuda() && w13_scale.is_contiguous() &&
                    w13_scale.dtype() == at::kByte && w13_scale.size(0) == E &&
                    w13_scale.size(1) == 2 * inter && w13_scale.size(2) == H / 32,
                "w8a16_moe_decode: w13_scale shape mismatch");
    TORCH_CHECK(w2_code.is_cuda() && w2_code.is_contiguous() && w2_code.dtype() == at::kByte &&
                    w2_code.size(0) == E && w2_code.size(1) == H && w2_code.size(2) == inter,
                "w8a16_moe_decode: w2_code shape mismatch");
    TORCH_CHECK(w2_scale.is_cuda() && w2_scale.is_contiguous() && w2_scale.dtype() == at::kByte &&
                    w2_scale.size(0) == E && w2_scale.size(1) == H &&
                    w2_scale.size(2) == inter / 32,
                "w8a16_moe_decode: w2_scale shape mismatch");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.sizes() == x.sizes() &&
                    (out.dtype() == at::kBFloat16 || out.dtype() == at::kHalf ||
                     out.dtype() == at::kFloat),
                "w8a16_moe_decode: out must be contiguous CUDA bf16/fp16/fp32 [T, H]");

    const void* shared_ptr = nullptr;
    if (shared.has_value()) {
        TORCH_CHECK(shared->is_cuda() && shared->is_contiguous() &&
                        shared->scalar_type() == out.scalar_type() &&
                        shared->sizes() == out.sizes(),
                    "w8a16_moe_decode: shared must match out shape, dtype, and contiguity");
        shared_ptr = shared->data_ptr();
    }

    if (T == 0 || top_k == 0) {
        if (shared.has_value()) {
            out.copy_(*shared);
        } else {
            out.zero_();
        }
        return;
    }

    const int slots = T * top_k;
    const float p0f = static_cast<float>(p0);
    const float p1f = static_cast<float>(p1);
    const float inv_p0 = (act == kActSoftcap && p0f != 0.0f) ? (1.0f / p0f) : 0.0f;
    const float inv_p1 = (act == kActSoftcap && p1f != 0.0f) ? (1.0f / p1f) : 0.0f;

    TORCH_CHECK(h_mid_buf.is_cuda() && h_mid_buf.element_size() == 2 &&
                    h_mid_buf.numel() >= static_cast<int64_t>(slots) * inter,
                "w8a16_moe_decode: h_mid_buf too small");

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto* h_ptr = reinterpret_cast<__nv_bfloat16*>(h_mid_buf.data_ptr());

    // -----------------------------------------------------------------------
    // Path A: T == 1 (2 PDL-chained launches, zero plan, zero slot_out)
    // -----------------------------------------------------------------------
    if (T == 1) {
        const dim3 gu_grid(static_cast<unsigned>(inter / 8), static_cast<unsigned>(top_k));
        if (x.dtype() == at::kBFloat16) {
            ARBI_PDL_LAUNCH(
                w8a16_moe_t1_gate_up_kernel<true>, gu_grid, dim3(128u), 0, stream,
                topk_ids.data_ptr<int32_t>(), w13_code.data_ptr<uint8_t>(),
                w13_scale.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(x.data_ptr()),
                h_ptr, H, inter, E, static_cast<int>(act), p0f, p1f, inv_p0, inv_p1);
        } else {
            ARBI_PDL_LAUNCH(
                w8a16_moe_t1_gate_up_kernel<false>, gu_grid, dim3(128u), 0, stream,
                topk_ids.data_ptr<int32_t>(), w13_code.data_ptr<uint8_t>(),
                w13_scale.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(x.data_ptr()),
                h_ptr, H, inter, E, static_cast<int>(act), p0f, p1f, inv_p0, inv_p1);
        }

        const dim3 dn_grid(static_cast<unsigned>(H / 2));
        auto launch_t1_down = [&]<typename OutT, bool HasShared>() {
            ARBI_PDL_LAUNCH(
                (w8a16_moe_t1_down_combine_kernel<OutT, HasShared>), dn_grid, dim3(64u), 0, stream,
                topk_ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
                w2_code.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>(), h_ptr,
                reinterpret_cast<const OutT*>(shared_ptr), reinterpret_cast<OutT*>(out.data_ptr()),
                top_k, E, inter, H);
        };
        auto dispatch_t1_down = [&]<typename OutT>() {
            if (shared_ptr != nullptr) {
                launch_t1_down.template operator()<OutT, true>();
            } else {
                launch_t1_down.template operator()<OutT, false>();
            }
        };
        if (out.dtype() == at::kBFloat16) {
            dispatch_t1_down.template operator()<__nv_bfloat16>();
        } else if (out.dtype() == at::kHalf) {
            dispatch_t1_down.template operator()<__half>();
        } else {
            dispatch_t1_down.template operator()<float>();
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Path B: T >= 2 (4 PDL-chained launches, 3 CTAs/SM XOR-swizzled BF16 MMA)
    // -----------------------------------------------------------------------
    const int max_tiles = std::min(slots, E + slots / kW4A16TT);
    const int64_t need_i32 = static_cast<int64_t>(3 * max_tiles + 2 * slots + 1);
    TORCH_CHECK(i32_scratch.is_cuda() && i32_scratch.dtype() == at::kInt &&
                    i32_scratch.numel() >= need_i32,
                "w8a16_moe_decode: i32_scratch too small");
    TORCH_CHECK(slot_out_buf.is_cuda() && slot_out_buf.dtype() == at::kFloat &&
                    slot_out_buf.numel() >= static_cast<int64_t>(slots) * H,
                "w8a16_moe_decode: slot_out_buf too small");

    int32_t* i32_ptr = i32_scratch.data_ptr<int32_t>();
    int32_t* tile_expert = i32_ptr;
    int32_t* tile_start = tile_expert + max_tiles;
    int32_t* tile_count = tile_start + max_tiles;
    int32_t* tok = tile_count + max_tiles;
    int32_t* dst = tok + slots;
    int32_t* total_tiles_ptr = dst + slots;

    at::Tensor x_bf16_holder;
    const __nv_bfloat16* x_bf16_ptr = nullptr;
    if (x.dtype() == at::kBFloat16) {
        x_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    } else {
        x_bf16_holder = x.to(at::kBFloat16).contiguous();
        x_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16_holder.data_ptr<at::BFloat16>());
    }

    // 1. Plan kernel (reused verbatim, zero X conversion when BF16)
    ARBI_PDL_LAUNCH(
        w4a16_moe_plan_kernel, dim3(1u), dim3(256u), 0, stream, topk_ids.data_ptr<int32_t>(), slots,
        top_k, E, tile_expert, tile_start, tile_count, tok, dst, total_tiles_ptr, nullptr, nullptr,
        0, nullptr, true, nullptr, false, nullptr, T, H);

    // 2. Gate/Up + Fused Activation (KChunk=128, NS=3 -> 32,640 B -> 3 CTAs/SM)
    constexpr size_t kSmem128 = static_cast<size_t>(W8A16StageCfg<128, 3>::smem_bytes);
    const unsigned gu_grid_x = static_cast<unsigned>(max_tiles * ((2 * inter) / kW4A16Rows));
    ARBI_PDL_LAUNCH(
        (w8a16_moe_gate_up_kernel<128, 3>), dim3(gu_grid_x), dim3(kW4A16Threads), kSmem128, stream,
        tile_expert, tile_start, tile_count, tok, total_tiles_ptr, w13_code.data_ptr<uint8_t>(),
        w13_scale.data_ptr<uint8_t>(), x_bf16_ptr, h_ptr, H, inter, static_cast<int>(act), p0f,
        p1f, inv_p0, inv_p1);

    // 3. Down Projection ONLY (pre-PDL-wait w2 prefetch, compact BF16 slot_out, 3 CTAs/SM)
    const unsigned dn_grid_x = static_cast<unsigned>(max_tiles * (H / kW4A16Rows));
    auto* slot_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(slot_out_buf.data_ptr());
    ARBI_PDL_LAUNCH(
        (w8a16_moe_down_kernel<128, 3>), dim3(dn_grid_x), dim3(kW4A16Threads), kSmem128, stream,
        tile_expert, tile_start, tile_count, dst, total_tiles_ptr, w2_code.data_ptr<uint8_t>(),
        w2_scale.data_ptr<uint8_t>(), h_ptr, slot_bf16_ptr, inter, H);

    // 4. Multi-CTA 1-Warp Zero-SMEM Vectorized PDL Combine (reused verbatim!)
    const dim3 comb_grid(static_cast<unsigned>(H / 128), static_cast<unsigned>(T));
    auto launch_comb = [&]<typename OutT, bool HasShared>() {
        ARBI_PDL_LAUNCH(
            (w4a16_moe_vec_combine_kernel<OutT, HasShared>), comb_grid, dim3(32u), 0, stream,
            slot_bf16_ptr, topk_ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
            reinterpret_cast<const OutT*>(shared_ptr), static_cast<const __nv_bfloat16*>(nullptr),
            reinterpret_cast<OutT*>(out.data_ptr()), top_k, E, H);
    };
    auto dispatch_comb = [&]<typename OutT>() {
        if (shared_ptr != nullptr) {
            launch_comb.template operator()<OutT, true>();
        } else {
            launch_comb.template operator()<OutT, false>();
        }
    };
    if (out.dtype() == at::kBFloat16) {
        dispatch_comb.template operator()<__nv_bfloat16>();
    } else if (out.dtype() == at::kHalf) {
        dispatch_comb.template operator()<__half>();
    } else {
        dispatch_comb.template operator()<float>();
    }
}

}  // namespace arbi_streamk_nvfp4

void mxfp8_quant_scatter_meta(const at::Tensor&, const at::Tensor&, int64_t, at::Tensor&, at::Tensor&) {}
void mxfp8_quant_rows_meta(const at::Tensor&, const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&) {}
void mxfp8_w8a16_moe_decode_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int64_t, double, double) {}

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "mxfp8_quant_scatter(Tensor x, Tensor slot_pos, int top_k, Tensor(a!) out_code, "
        "Tensor(b!) out_scale) -> ()");
    m.def(
        "mxfp8_quant_rows(Tensor x, Tensor? expert_offsets, Tensor(a!) out_code, "
        "Tensor(b!) out_scale) -> ()");
    m.def(
        "mxfp8_w8a16_moe_decode(Tensor x, Tensor weights, Tensor topk_ids, Tensor w13_code, "
        "Tensor w13_scale, Tensor w2_code, Tensor w2_scale, Tensor? shared, "
        "Tensor(a!) i32_scratch, Tensor(b!) h_mid_buf, Tensor(c!) slot_out_buf, "
        "Tensor(d!) out, int act=0, float p0=0.0, float p1=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("mxfp8_quant_scatter", &arbi_streamk_nvfp4::mxfp8_quant_scatter);
    m.impl("mxfp8_quant_rows", &arbi_streamk_nvfp4::mxfp8_quant_rows);
    m.impl("mxfp8_w8a16_moe_decode", &arbi_streamk_nvfp4::w8a16_moe_decode);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("mxfp8_quant_scatter", &mxfp8_quant_scatter_meta);
    m.impl("mxfp8_quant_rows", &mxfp8_quant_rows_meta);
    m.impl("mxfp8_w8a16_moe_decode", &mxfp8_w8a16_moe_decode_meta);
}
