// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// PyTorch CUDA bindings for full-rate IMMA (m16n8k32.s8->s32) NVFP4 MoE prefill
// on pre-Blackwell GPUs (sm_80 / sm_86 / sm_89 / sm_90).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>

#include "moe/nvfp4/_imma_nvfp4_moe_prefill.cuh"

namespace arbi_imma_nvfp4 {

void nvfp4_imma_quant_rows(
    const at::Tensor& x,
    at::Tensor& out_i8,
    at::Tensor& out_scale)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2,
                "nvfp4_imma_quant_rows: x must be contiguous CUDA 2D [rows, K]");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 64) == 0, "nvfp4_imma_quant_rows: K must be a multiple of 64");
    TORCH_CHECK(out_i8.is_cuda() && out_i8.is_contiguous() && out_i8.dtype() == at::kChar &&
                    out_i8.numel() == rows * K,
                "nvfp4_imma_quant_rows: out_i8 must be contiguous CUDA int8 [rows, K]");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() && out_scale.dtype() == at::kFloat &&
                    out_scale.numel() == rows * (K / 64),
                "nvfp4_imma_quant_rows: out_scale must be contiguous CUDA float32 [rows, K/64]");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t total_groups = rows * (K / 64);
    const unsigned grid = static_cast<unsigned>((total_groups + 3) / 4);

    if (x.scalar_type() == at::kBFloat16) {
        auto k = nvfp4_imma_quant_rows_kernel<__nv_bfloat16>;
        ARBI_PDL_LAUNCH(
            k, dim3(grid), dim3(128u), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            out_i8.data_ptr<int8_t>(), out_scale.data_ptr<float>(),
            static_cast<int>(rows), static_cast<int>(K));
    } else if (x.scalar_type() == at::kHalf) {
        auto k = nvfp4_imma_quant_rows_kernel<__half>;
        ARBI_PDL_LAUNCH(
            k, dim3(grid), dim3(128u), 0, stream,
            reinterpret_cast<const __half*>(x.data_ptr()),
            out_i8.data_ptr<int8_t>(), out_scale.data_ptr<float>(),
            static_cast<int>(rows), static_cast<int>(K));
    } else if (x.scalar_type() == at::kFloat) {
        auto k = nvfp4_imma_quant_rows_kernel<float>;
        ARBI_PDL_LAUNCH(
            k, dim3(grid), dim3(128u), 0, stream,
            x.data_ptr<float>(),
            out_i8.data_ptr<int8_t>(), out_scale.data_ptr<float>(),
            static_cast<int>(rows), static_cast<int>(K));
    } else {
        TORCH_CHECK(false, "nvfp4_imma_quant_rows: x must be bf16, fp16, or fp32");
    }
}

void nvfp4_imma_build_tiles(
    const at::Tensor& expert_offsets,
    int64_t tile_m,
    at::Tensor& tile_expert,
    at::Tensor& tile_m_start,
    at::Tensor& tile_m_end,
    at::Tensor& total_m_tiles)
{
    TORCH_CHECK(expert_offsets.is_cuda() && expert_offsets.is_contiguous() &&
                    expert_offsets.dtype() == at::kInt && expert_offsets.numel() >= 2,
                "nvfp4_imma_build_tiles: expert_offsets must be contiguous CUDA int32 [E+1]");
    const int num_experts = static_cast<int>(expert_offsets.numel() - 1);
    const int max_tiles = static_cast<int>(tile_expert.numel());
    TORCH_CHECK(tile_expert.is_cuda() && tile_expert.is_contiguous() &&
                    tile_expert.dtype() == at::kInt &&
                    tile_m_start.is_cuda() && tile_m_start.is_contiguous() &&
                    tile_m_start.dtype() == at::kInt && tile_m_start.numel() >= max_tiles &&
                    tile_m_end.is_cuda() && tile_m_end.is_contiguous() &&
                    tile_m_end.dtype() == at::kInt && tile_m_end.numel() >= max_tiles &&
                    total_m_tiles.is_cuda() && total_m_tiles.is_contiguous() &&
                    total_m_tiles.dtype() == at::kInt && total_m_tiles.numel() >= 1,
                "nvfp4_imma_build_tiles: tile descriptor buffers must be contiguous CUDA int32");

    const at::cuda::CUDAGuard guard(expert_offsets.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ARBI_PDL_LAUNCH(
        nvfp4_imma_build_tiles_kernel, dim3(1u), dim3(32u), 0, stream,
        expert_offsets.data_ptr<int32_t>(), num_experts, static_cast<int>(tile_m), max_tiles,
        tile_expert.data_ptr<int32_t>(), tile_m_start.data_ptr<int32_t>(),
        tile_m_end.data_ptr<int32_t>(), total_m_tiles.data_ptr<int32_t>());
}

void nvfp4_imma_moe_gemm(
    const at::Tensor& a_i8,
    const at::Tensor& a_scale,
    const at::Tensor& w_code,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& w_gs,
    const at::Tensor& tile_expert,
    const at::Tensor& tile_m_start,
    const at::Tensor& tile_m_end,
    const at::Tensor& total_m_tiles,
    const std::optional<at::Tensor>& sorted_token_ids,
    const std::optional<at::Tensor>& sorted_weights,
    at::Tensor& out,
    const std::optional<at::Tensor>& out_scale,
    int64_t tile_m,
    int64_t epilogue_mode,
    bool gather_a,
    double act_p0,
    double act_p1)
{
    TORCH_CHECK(a_i8.is_cuda() && a_i8.is_contiguous() && a_i8.dtype() == at::kChar &&
                    a_i8.dim() == 2,
                "nvfp4_imma_moe_gemm: a_i8 must be contiguous CUDA int8 [rows, K]");
    const int K = static_cast<int>(a_i8.size(1));
    TORCH_CHECK(K > 0 && (K % 64) == 0, "nvfp4_imma_moe_gemm: K must be a multiple of 64");
    TORCH_CHECK(a_scale.is_cuda() && a_scale.is_contiguous() && a_scale.dtype() == at::kFloat &&
                    a_scale.dim() == 2 && a_scale.size(0) == a_i8.size(0) &&
                    a_scale.size(1) == (K / 64),
                "nvfp4_imma_moe_gemm: a_scale must be contiguous CUDA float32 [rows, K/64]");
    TORCH_CHECK(w_code.is_cuda() && w_code.is_contiguous() && w_code.dtype() == at::kByte &&
                    w_code.dim() == 3 && w_code.size(2) * 2 == K,
                "nvfp4_imma_moe_gemm: w_code must be contiguous CUDA uint8 [E, N, K/2]");
    const int N = static_cast<int>(w_code.size(1));
    TORCH_CHECK(N > 0 && (N % 128) == 0, "nvfp4_imma_moe_gemm: N must be a multiple of 128");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.is_contiguous() && w_scale.dtype() == at::kByte &&
                    w_scale.dim() == 3 && w_scale.size(0) == w_code.size(0) &&
                    w_scale.size(1) == N && w_scale.size(2) * 16 == K,
                "nvfp4_imma_moe_gemm: w_scale must be contiguous CUDA uint8 [E, N, K/16]");
    TORCH_CHECK(tile_m == 32 || tile_m == 64, "nvfp4_imma_moe_gemm: tile_m must be 32 or 64");

    const float* w_gs_ptr = nullptr;
    int w_groups = 1;
    if (w_gs.has_value()) {
        TORCH_CHECK(w_gs->is_cuda() && w_gs->is_contiguous() && w_gs->dtype() == at::kFloat);
        w_gs_ptr = w_gs->data_ptr<float>();
        w_groups = (w_gs->dim() >= 2) ? static_cast<int>(w_gs->size(1)) : 1;
    }

    const int32_t* tok_ptr = nullptr;
    if (sorted_token_ids.has_value()) {
        TORCH_CHECK(sorted_token_ids->is_cuda() && sorted_token_ids->is_contiguous() &&
                    sorted_token_ids->dtype() == at::kInt);
        tok_ptr = sorted_token_ids->data_ptr<int32_t>();
    }
    const float* rw_ptr = nullptr;
    if (sorted_weights.has_value()) {
        TORCH_CHECK(sorted_weights->is_cuda() && sorted_weights->is_contiguous() &&
                    sorted_weights->dtype() == at::kFloat);
        rw_ptr = sorted_weights->data_ptr<float>();
    }
    if (gather_a || epilogue_mode == kImmaEpiDownScatterAdd) {
        TORCH_CHECK(tok_ptr != nullptr, "nvfp4_imma_moe_gemm: sorted_token_ids required");
    }
    if (epilogue_mode == kImmaEpiDownScatterAdd) {
        TORCH_CHECK(rw_ptr != nullptr, "nvfp4_imma_moe_gemm: sorted_weights required");
    }

    float* out_scale_ptr = nullptr;
    if (epilogue_mode == kImmaEpiSwiGluQuantI8) {
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == at::kChar,
                    "nvfp4_imma_moe_gemm: epilogue_mode=7 requires int8 out");
        TORCH_CHECK(out_scale.has_value() && out_scale->is_cuda() && out_scale->is_contiguous() &&
                        out_scale->dtype() == at::kFloat,
                    "nvfp4_imma_moe_gemm: epilogue_mode=7 requires float32 out_scale");
        out_scale_ptr = out_scale->data_ptr<float>();
    } else {
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == at::kBFloat16,
                    "nvfp4_imma_moe_gemm: out must be contiguous CUDA bfloat16");
    }

    const at::cuda::CUDAGuard guard(a_i8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int grid_ctas = (tile_m == 32) ? (sm_count * 4) : (sm_count * 2);
    const float p0f = static_cast<float>(act_p0);
    const float p1f = static_cast<float>(act_p1);

    auto launch = [&]<int TM, int EPI, bool GA>() {
        constexpr int kStages = 3;
        constexpr int kSmem = ImmaStageCfg<TM, kStages>::kTotalSmemBytes;
        auto kernel = nvfp4_imma_moe_gemm_kernel<TM, kStages, EPI, GA>;
        if constexpr (kSmem > 48 * 1024) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        }
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid_ctas)), dim3(kImmaThreads), kSmem, stream,
            a_i8.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
            w_code.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), w_gs_ptr,
            tile_expert.data_ptr<int32_t>(), tile_m_start.data_ptr<int32_t>(),
            tile_m_end.data_ptr<int32_t>(), total_m_tiles.data_ptr<int32_t>(),
            tok_ptr, rw_ptr, out.data_ptr(), out_scale_ptr,
            N, K, w_groups, p0f, p1f);
    };

    auto dispatch_ga = [&]<int TM, int EPI>() {
        if (gather_a) {
            launch.template operator()<TM, EPI, true>();
        } else {
            launch.template operator()<TM, EPI, false>();
        }
    };

    auto dispatch_epi = [&]<int TM>() {
        if (epilogue_mode == kImmaEpiPlain) {
            dispatch_ga.template operator()<TM, kImmaEpiPlain>();
        } else if (epilogue_mode == kImmaEpiSwiGluBf16) {
            dispatch_ga.template operator()<TM, kImmaEpiSwiGluBf16>();
        } else if (epilogue_mode == kImmaEpiDownScatterAdd) {
            dispatch_ga.template operator()<TM, kImmaEpiDownScatterAdd>();
        } else if (epilogue_mode == kImmaEpiSwiGluSoftcapBf16) {
            dispatch_ga.template operator()<TM, kImmaEpiSwiGluSoftcapBf16>();
        } else if (epilogue_mode == kImmaEpiSwiGluQuantI8) {
            dispatch_ga.template operator()<TM, kImmaEpiSwiGluQuantI8>();
        } else {
            TORCH_CHECK(false, "nvfp4_imma_moe_gemm: unsupported epilogue_mode=", epilogue_mode);
        }
    };

    if (tile_m == 32) {
        dispatch_epi.template operator()<32>();
    } else {
        dispatch_epi.template operator()<64>();
    }
}

void nvfp4_imma_quant_rows_meta(const at::Tensor&, at::Tensor&, at::Tensor&) {}
void nvfp4_imma_build_tiles_meta(
    const at::Tensor&, int64_t, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&) {}
void nvfp4_imma_moe_gemm_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    at::Tensor&, const std::optional<at::Tensor>&, int64_t, int64_t, bool, double, double) {}

}  // namespace arbi_imma_nvfp4

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "nvfp4_imma_quant_rows(Tensor x, Tensor(a!) out_i8, Tensor(b!) out_scale) -> ()");
    m.def(
        "nvfp4_imma_build_tiles(Tensor expert_offsets, int tile_m, "
        "Tensor(a!) tile_expert, Tensor(b!) tile_m_start, Tensor(c!) tile_m_end, "
        "Tensor(d!) total_m_tiles) -> ()");
    m.def(
        "nvfp4_imma_moe_gemm(Tensor a_i8, Tensor a_scale, Tensor w_code, Tensor w_scale, "
        "Tensor? w_gs, Tensor tile_expert, Tensor tile_m_start, Tensor tile_m_end, "
        "Tensor total_m_tiles, Tensor? sorted_token_ids, Tensor? sorted_weights, "
        "Tensor(a!) out, Tensor(b!)? out_scale=None, int tile_m=64, int epilogue_mode=0, "
        "bool gather_a=False, float act_p0=0.0, float act_p1=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("nvfp4_imma_quant_rows", &arbi_imma_nvfp4::nvfp4_imma_quant_rows);
    m.impl("nvfp4_imma_build_tiles", &arbi_imma_nvfp4::nvfp4_imma_build_tiles);
    m.impl("nvfp4_imma_moe_gemm", &arbi_imma_nvfp4::nvfp4_imma_moe_gemm);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("nvfp4_imma_quant_rows", &arbi_imma_nvfp4::nvfp4_imma_quant_rows_meta);
    m.impl("nvfp4_imma_build_tiles", &arbi_imma_nvfp4::nvfp4_imma_build_tiles_meta);
    m.impl("nvfp4_imma_moe_gemm", &arbi_imma_nvfp4::nvfp4_imma_moe_gemm_meta);
}
