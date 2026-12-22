// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Arch #11: Epilogue-Fused RMSNorm+Quant & SwiGLU+Quant (NVFP4 & FP8 E4M3FN)
// registered under `torch.ops.arbi_kernels.*`.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <optional>

#include "moe/nvfp4/_streamk_nvfp4_moe_prep.cuh"

namespace arbi_streamk_nvfp4 {

static unsigned fused_quant_block_threads(int64_t k)
{
    return static_cast<unsigned>((((k >> 4) + 31) / 32) * 32);
}

void add_rmsnorm_nvfp4_quant(
    const at::Tensor& x,
    const std::optional<at::Tensor>& residual,
    const at::Tensor& norm_weight,
    double eps,
    double weight_offset,
    at::Tensor& out_code,
    at::Tensor& out_scale,
    at::Tensor& out_gs,
    bool search = true,
    int64_t terms = 1)
{
    TORCH_CHECK(terms == 1 || terms == 2,
                "add_rmsnorm_nvfp4_quant: terms must be 1 or 2, got ", terms);
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
                "add_rmsnorm_nvfp4_quant: x must be contiguous CUDA 2D [rows, K]");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 16) == 0 && K <= 16 * kQuantMaxThreads,
                "add_rmsnorm_nvfp4_quant: K must be a positive multiple of 16 <= ",
                16 * kQuantMaxThreads, ", got ", K);
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.numel() == K,
                "add_rmsnorm_nvfp4_quant: norm_weight must be contiguous CUDA [K]");
    const bool has_res = residual.has_value();
    if (has_res) {
        TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                        residual->scalar_type() == x.scalar_type() &&
                        residual->sizes() == x.sizes(),
                    "add_rmsnorm_nvfp4_quant: residual must match x shape, dtype, and contiguity");
    }
    TORCH_CHECK(out_code.is_cuda() && out_code.is_contiguous() && out_code.dtype() == at::kByte &&
                    out_code.numel() == terms * rows * (K / 2),
                "add_rmsnorm_nvfp4_quant: out_code shape/dtype mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kByte &&
                    out_scale.numel() == terms * rows * (K / 16),
                "add_rmsnorm_nvfp4_quant: out_scale shape/dtype mismatch");
    TORCH_CHECK(out_gs.is_cuda() && out_gs.is_contiguous() && out_gs.dtype() == at::kFloat &&
                    out_gs.numel() == rows,
                "add_rmsnorm_nvfp4_quant: out_gs shape/dtype mismatch");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned threads = fused_quant_block_threads(K);
    const float eps_f = static_cast<float>(eps);
    const float w_off_f = static_cast<float>(weight_offset);
    void* res_ptr = has_res ? residual->data_ptr() : nullptr;

    auto launch = [&]<typename SrcT, typename WT, bool HasRes, int TR>() {
        auto kernel =
            streamk_add_rmsnorm_nvfp4_quant_kernel<SrcT, WT, HasRes, kQuantMaxThreads, TR>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
            reinterpret_cast<const SrcT*>(x.data_ptr()),
            reinterpret_cast<SrcT*>(res_ptr),
            reinterpret_cast<const WT*>(norm_weight.data_ptr()),
            static_cast<int>(K), static_cast<int>(rows), eps_f, w_off_f,
            out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>(),
            out_gs.data_ptr<float>(), search);
    };

    auto dispatch_res = [&]<typename SrcT, typename WT, int TR>() {
        if (has_res) {
            launch.template operator()<SrcT, WT, true, TR>();
        } else {
            launch.template operator()<SrcT, WT, false, TR>();
        }
    };

    auto dispatch_wt = [&]<typename SrcT, int TR>() {
        if (norm_weight.scalar_type() == at::kBFloat16) {
            dispatch_res.template operator()<SrcT, __nv_bfloat16, TR>();
        } else if (norm_weight.scalar_type() == at::kHalf) {
            dispatch_res.template operator()<SrcT, __half, TR>();
        } else if (norm_weight.scalar_type() == at::kFloat) {
            dispatch_res.template operator()<SrcT, float, TR>();
        } else {
            TORCH_CHECK(false, "add_rmsnorm_nvfp4_quant: norm_weight must be bf16, fp16, or fp32");
        }
    };

    auto dispatch_src = [&]<int TR>() {
        if (x.scalar_type() == at::kBFloat16) {
            dispatch_wt.template operator()<__nv_bfloat16, TR>();
        } else if (x.scalar_type() == at::kHalf) {
            dispatch_wt.template operator()<__half, TR>();
        } else if (x.scalar_type() == at::kFloat) {
            dispatch_wt.template operator()<float, TR>();
        } else {
            TORCH_CHECK(false, "add_rmsnorm_nvfp4_quant: x must be bf16, fp16, or fp32");
        }
    };

    if (terms == 2) {
        dispatch_src.template operator()<2>();
    } else {
        dispatch_src.template operator()<1>();
    }
}

void swiglu_nvfp4_quant(
    const at::Tensor& x,
    const std::optional<at::Tensor>& up,
    const std::optional<at::Tensor>& expert_offsets,
    at::Tensor& out_code,
    at::Tensor& out_scale,
    at::Tensor& out_gs,
    bool search = true,
    int64_t terms = 1,
    double clamp_limit = 0.0)
{
    TORCH_CHECK(terms == 1 || terms == 2,
                "swiglu_nvfp4_quant: terms must be 1 or 2, got ", terms);
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
                "swiglu_nvfp4_quant: x must be contiguous CUDA 2D");
    const bool has_up = up.has_value();
    const int64_t rows = x.size(0);
    int64_t I = 0;
    if (has_up) {
        TORCH_CHECK(up->is_cuda() && up->is_contiguous() && up->scalar_type() == x.scalar_type() &&
                        up->sizes() == x.sizes(),
                    "swiglu_nvfp4_quant: up must match x shape, dtype, and contiguity");
        I = x.size(1);
    } else {
        TORCH_CHECK((x.size(1) % 2) == 0,
                    "swiglu_nvfp4_quant: fused [gate|up] x.size(1) must be even, got ", x.size(1));
        I = x.size(1) / 2;
    }
    TORCH_CHECK(I > 0 && (I % 16) == 0 && I <= 16 * kQuantMaxThreads,
                "swiglu_nvfp4_quant: I must be a positive multiple of 16 <= ",
                16 * kQuantMaxThreads, ", got ", I);
    const int32_t* valid_rows_ptr = nullptr;
    if (expert_offsets.has_value()) {
        TORCH_CHECK(expert_offsets->is_cuda() && expert_offsets->is_contiguous() &&
                        expert_offsets->dtype() == at::kInt && expert_offsets->numel() >= 1,
                    "swiglu_nvfp4_quant: expert_offsets must be contiguous CUDA int32 [E + 1]");
        valid_rows_ptr = expert_offsets->data_ptr<int32_t>() + (expert_offsets->numel() - 1);
    }
    TORCH_CHECK(out_code.is_cuda() && out_code.is_contiguous() && out_code.dtype() == at::kByte &&
                    out_code.numel() == terms * rows * (I / 2),
                "swiglu_nvfp4_quant: out_code shape/dtype mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kByte &&
                    out_scale.numel() == terms * rows * (I / 16),
                "swiglu_nvfp4_quant: out_scale shape/dtype mismatch");
    TORCH_CHECK(out_gs.is_cuda() && out_gs.is_contiguous() && out_gs.dtype() == at::kFloat &&
                    out_gs.numel() == rows,
                "swiglu_nvfp4_quant: out_gs shape/dtype mismatch");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned threads = fused_quant_block_threads(I);
    const float clamp_f = static_cast<float>(clamp_limit);
    const void* up_ptr = has_up ? up->data_ptr() : nullptr;

    auto launch = [&]<typename SrcT, bool HasUp, int TR>() {
        auto kernel = streamk_swiglu_nvfp4_quant_kernel<SrcT, HasUp, kQuantMaxThreads, TR>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
            reinterpret_cast<const SrcT*>(x.data_ptr()),
            reinterpret_cast<const SrcT*>(up_ptr),
            static_cast<int>(I), valid_rows_ptr, static_cast<int>(rows), clamp_f,
            out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>(),
            out_gs.data_ptr<float>(), search);
    };

    auto dispatch_up = [&]<typename SrcT, int TR>() {
        if (has_up) {
            launch.template operator()<SrcT, true, TR>();
        } else {
            launch.template operator()<SrcT, false, TR>();
        }
    };

    auto dispatch_src = [&]<int TR>() {
        if (x.scalar_type() == at::kBFloat16) {
            dispatch_up.template operator()<__nv_bfloat16, TR>();
        } else if (x.scalar_type() == at::kHalf) {
            dispatch_up.template operator()<__half, TR>();
        } else if (x.scalar_type() == at::kFloat) {
            dispatch_up.template operator()<float, TR>();
        } else {
            TORCH_CHECK(false, "swiglu_nvfp4_quant: x must be bf16, fp16, or fp32");
        }
    };

    if (terms == 2) {
        dispatch_src.template operator()<2>();
    } else {
        dispatch_src.template operator()<1>();
    }
}

void add_rmsnorm_fp8_quant(
    const at::Tensor& x,
    const std::optional<at::Tensor>& residual,
    const std::optional<at::Tensor>& norm_weight,
    double eps,
    double weight_offset,
    at::Tensor& out_fp8,
    at::Tensor& out_scale)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
                "add_rmsnorm_fp8_quant: x must be contiguous CUDA 2D [rows, K]");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 16) == 0,
                "add_rmsnorm_fp8_quant: K must be a positive multiple of 16, got ", K);
    const bool has_norm = norm_weight.has_value();
    const bool has_res = residual.has_value();
    if (has_norm) {
        TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                        norm_weight->numel() == K,
                    "add_rmsnorm_fp8_quant: norm_weight must be contiguous CUDA [K]");
    }
    if (has_res) {
        TORCH_CHECK(has_norm,
                    "add_rmsnorm_fp8_quant: residual requires norm_weight to be provided");
        TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                        residual->scalar_type() == x.scalar_type() &&
                        residual->sizes() == x.sizes(),
                    "add_rmsnorm_fp8_quant: residual must match x shape, dtype, and contiguity");
    }
    TORCH_CHECK(out_fp8.is_cuda() && out_fp8.is_contiguous() &&
                    (out_fp8.dtype() == at::kFloat8_e4m3fn || out_fp8.dtype() == at::kByte) &&
                    out_fp8.numel() == rows * K,
                "add_rmsnorm_fp8_quant: out_fp8 must be contiguous CUDA fp8_e4m3fn/uint8 [rows, K]");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kFloat && out_scale.numel() == rows,
                "add_rmsnorm_fp8_quant: out_scale must be contiguous CUDA float32 [rows]");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool single_pass = (K <= 16 * kQuantMaxThreads);
    const unsigned threads =
        single_pass ? fused_quant_block_threads(K) : static_cast<unsigned>(kQuantMaxThreads);
    const float eps_f = static_cast<float>(eps);
    const float w_off_f = static_cast<float>(weight_offset);
    void* res_ptr = has_res ? residual->data_ptr() : nullptr;
    const void* w_ptr = has_norm ? norm_weight->data_ptr() : nullptr;
    uint8_t* out_fp8_ptr = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());

    auto launch = [&]<typename SrcT, typename WT, bool HasRes, bool HasNorm, bool Single>() {
        auto kernel = streamk_add_rmsnorm_fp8_quant_kernel<
            SrcT, WT, HasRes, HasNorm, Single, kQuantMaxThreads>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
            reinterpret_cast<const SrcT*>(x.data_ptr()),
            reinterpret_cast<SrcT*>(res_ptr),
            reinterpret_cast<const WT*>(w_ptr),
            static_cast<int>(K), eps_f, w_off_f, out_fp8_ptr,
            out_scale.data_ptr<float>());
    };

    auto dispatch_mode = [&]<typename SrcT, typename WT>() {
        if (single_pass) {
            if (!has_norm) {
                launch.template operator()<SrcT, WT, false, false, true>();
            } else if (has_res) {
                launch.template operator()<SrcT, WT, true, true, true>();
            } else {
                launch.template operator()<SrcT, WT, false, true, true>();
            }
        } else {
            if (!has_norm) {
                launch.template operator()<SrcT, WT, false, false, false>();
            } else if (has_res) {
                launch.template operator()<SrcT, WT, true, true, false>();
            } else {
                launch.template operator()<SrcT, WT, false, true, false>();
            }
        }
    };

    auto dispatch_wt = [&]<typename SrcT>() {
        if (!has_norm) {
            dispatch_mode.template operator()<SrcT, float>();
        } else if (norm_weight->scalar_type() == at::kBFloat16) {
            dispatch_mode.template operator()<SrcT, __nv_bfloat16>();
        } else if (norm_weight->scalar_type() == at::kHalf) {
            dispatch_mode.template operator()<SrcT, __half>();
        } else if (norm_weight->scalar_type() == at::kFloat) {
            dispatch_mode.template operator()<SrcT, float>();
        } else {
            TORCH_CHECK(false, "add_rmsnorm_fp8_quant: norm_weight must be bf16, fp16, or fp32");
        }
    };

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_wt.template operator()<__nv_bfloat16>();
    } else if (x.scalar_type() == at::kHalf) {
        dispatch_wt.template operator()<__half>();
    } else if (x.scalar_type() == at::kFloat) {
        dispatch_wt.template operator()<float>();
    } else {
        TORCH_CHECK(false, "add_rmsnorm_fp8_quant: x must be bf16, fp16, or fp32");
    }
}

void swiglu_fp8_quant(
    const at::Tensor& x,
    const std::optional<at::Tensor>& up,
    at::Tensor& out_fp8,
    at::Tensor& out_scale,
    double clamp_limit = 0.0)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
                "swiglu_fp8_quant: x must be contiguous CUDA 2D");
    const bool has_up = up.has_value();
    const int64_t rows = x.size(0);
    int64_t I = 0;
    if (has_up) {
        TORCH_CHECK(up->is_cuda() && up->is_contiguous() && up->scalar_type() == x.scalar_type() &&
                        up->sizes() == x.sizes(),
                    "swiglu_fp8_quant: up must match x shape, dtype, and contiguity");
        I = x.size(1);
    } else {
        TORCH_CHECK((x.size(1) % 2) == 0,
                    "swiglu_fp8_quant: fused [gate|up] x.size(1) must be even, got ", x.size(1));
        I = x.size(1) / 2;
    }
    TORCH_CHECK(I > 0 && (I % 16) == 0,
                "swiglu_fp8_quant: I must be a positive multiple of 16, got ", I);
    TORCH_CHECK(out_fp8.is_cuda() && out_fp8.is_contiguous() &&
                    (out_fp8.dtype() == at::kFloat8_e4m3fn || out_fp8.dtype() == at::kByte) &&
                    out_fp8.numel() == rows * I,
                "swiglu_fp8_quant: out_fp8 must be contiguous CUDA fp8_e4m3fn/uint8 [rows, I]");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kFloat && out_scale.numel() == rows,
                "swiglu_fp8_quant: out_scale must be contiguous CUDA float32 [rows]");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool single_pass = (I <= 16 * kQuantMaxThreads);
    const unsigned threads =
        single_pass ? fused_quant_block_threads(I) : static_cast<unsigned>(kQuantMaxThreads);
    const float clamp_f = static_cast<float>(clamp_limit);
    const void* up_ptr = has_up ? up->data_ptr() : nullptr;
    uint8_t* out_fp8_ptr = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());

    auto launch = [&]<typename SrcT, bool HasUp, bool Single>() {
        auto kernel = streamk_swiglu_fp8_quant_kernel<SrcT, HasUp, Single, kQuantMaxThreads>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
            reinterpret_cast<const SrcT*>(x.data_ptr()),
            reinterpret_cast<const SrcT*>(up_ptr),
            static_cast<int>(I), clamp_f, out_fp8_ptr, out_scale.data_ptr<float>());
    };

    auto dispatch_mode = [&]<typename SrcT>() {
        if (single_pass) {
            if (has_up) {
                launch.template operator()<SrcT, true, true>();
            } else {
                launch.template operator()<SrcT, false, true>();
            }
        } else {
            if (has_up) {
                launch.template operator()<SrcT, true, false>();
            } else {
                launch.template operator()<SrcT, false, false>();
            }
        }
    };

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_mode.template operator()<__nv_bfloat16>();
    } else if (x.scalar_type() == at::kHalf) {
        dispatch_mode.template operator()<__half>();
    } else if (x.scalar_type() == at::kFloat) {
        dispatch_mode.template operator()<float>();
    } else {
        TORCH_CHECK(false, "swiglu_fp8_quant: x must be bf16, fp16, or fp32");
    }
}

void add_rmsnorm_nvfp4_quant_meta(
    const at::Tensor&, const std::optional<at::Tensor>&, const at::Tensor&,
    double, double, at::Tensor&, at::Tensor&, at::Tensor&, bool, int64_t) {}
void swiglu_nvfp4_quant_meta(
    const at::Tensor&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, at::Tensor&, bool, int64_t, double) {}
void add_rmsnorm_fp8_quant_meta(
    const at::Tensor&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    double, double, at::Tensor&, at::Tensor&) {}
void swiglu_fp8_quant_meta(
    const at::Tensor&, const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&, double) {}

}  // namespace arbi_streamk_nvfp4

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "add_rmsnorm_nvfp4_quant(Tensor x, Tensor(a!)? residual, Tensor norm_weight, "
        "float eps, float weight_offset, Tensor(b!) out_code, Tensor(c!) out_scale, "
        "Tensor(d!) out_gs, bool search=True, int terms=1) -> ()");
    m.def(
        "swiglu_nvfp4_quant(Tensor x, Tensor? up, Tensor? expert_offsets, "
        "Tensor(a!) out_code, Tensor(b!) out_scale, Tensor(c!) out_gs, "
        "bool search=True, int terms=1, float clamp_limit=0.0) -> ()");
    m.def(
        "add_rmsnorm_fp8_quant(Tensor x, Tensor(a!)? residual, Tensor? norm_weight, "
        "float eps, float weight_offset, Tensor(b!) out_fp8, Tensor(c!) out_scale) -> ()");
    m.def(
        "swiglu_fp8_quant(Tensor x, Tensor? up, Tensor(a!) out_fp8, Tensor(b!) out_scale, "
        "float clamp_limit=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("add_rmsnorm_nvfp4_quant", &arbi_streamk_nvfp4::add_rmsnorm_nvfp4_quant);
    m.impl("swiglu_nvfp4_quant", &arbi_streamk_nvfp4::swiglu_nvfp4_quant);
    m.impl("add_rmsnorm_fp8_quant", &arbi_streamk_nvfp4::add_rmsnorm_fp8_quant);
    m.impl("swiglu_fp8_quant", &arbi_streamk_nvfp4::swiglu_fp8_quant);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("add_rmsnorm_nvfp4_quant", &arbi_streamk_nvfp4::add_rmsnorm_nvfp4_quant_meta);
    m.impl("swiglu_nvfp4_quant", &arbi_streamk_nvfp4::swiglu_nvfp4_quant_meta);
    m.impl("add_rmsnorm_fp8_quant", &arbi_streamk_nvfp4::add_rmsnorm_fp8_quant_meta);
    m.impl("swiglu_fp8_quant", &arbi_streamk_nvfp4::swiglu_fp8_quant_meta);
}
