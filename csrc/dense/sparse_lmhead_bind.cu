// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// PyTorch CUDA/Meta op registrations for Grammar-Masked Sparse LM-Head Projection:
//   - torch.ops.arbi_kernels.bitmask_to_allowed_ids
//   - torch.ops.arbi_kernels.sparse_lmhead_bf16
//   - torch.ops.arbi_kernels.sparse_lmhead_nvfp4

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>

#include "dense/sparse_lmhead.cuh"

namespace arbi_kernels::sparse_lmhead {
namespace {

int get_sm_count(int device)
{
    static std::mutex mtx;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int sm_count = std::max(1, prop.multiProcessorCount);
    cache[device] = sm_count;
    return sm_count;
}

template <typename KernelT>
void maybe_opt_in_smem(KernelT kernel, size_t smem_bytes)
{
    if (smem_bytes > 48u * 1024u) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }
}

void bitmask_to_allowed_ids_cuda(
    const at::Tensor& bitmask,
    at::Tensor allowed_ids,
    at::Tensor num_allowed,
    int64_t vocab_size,
    int64_t max_allowed,
    const std::optional<at::Tensor>& active_flag)
{
    TORCH_CHECK(bitmask.is_cuda() && bitmask.scalar_type() == at::kInt,
                "bitmask_to_allowed_ids: bitmask must be CUDA int32");
    TORCH_CHECK(bitmask.dim() == 2 && bitmask.is_contiguous(),
                "bitmask_to_allowed_ids: bitmask must be contiguous 2D [M, ld_words]");
    TORCH_CHECK(allowed_ids.is_cuda() && allowed_ids.scalar_type() == at::kInt &&
                    allowed_ids.is_contiguous() && allowed_ids.numel() >= max_allowed,
                "bitmask_to_allowed_ids: allowed_ids must be contiguous CUDA int32 with numel >= max_allowed");
    TORCH_CHECK(num_allowed.is_cuda() && num_allowed.scalar_type() == at::kInt &&
                    num_allowed.is_contiguous() && num_allowed.numel() >= 1,
                "bitmask_to_allowed_ids: num_allowed must be contiguous CUDA int32[1]");
    const int M = static_cast<int>(bitmask.size(0));
    const int ld_words = static_cast<int>(bitmask.size(1));
    const int V = static_cast<int>(vocab_size);
    const int max_k = static_cast<int>(max_allowed);
    TORCH_CHECK(M >= 1 && V >= 1 && max_k >= 1,
                "bitmask_to_allowed_ids: M, vocab_size, max_allowed must be >= 1");
    TORCH_CHECK(ld_words >= (V + 31) / 32,
                "bitmask_to_allowed_ids: bitmask width ", ld_words, " < ceil(V/32)");

    const int32_t* active_ptr = nullptr;
    if (active_flag.has_value() && active_flag->defined()) {
        TORCH_CHECK(active_flag->is_cuda() && active_flag->scalar_type() == at::kInt &&
                        active_flag->numel() >= 1,
                    "bitmask_to_allowed_ids: active_flag must be CUDA int32[1]");
        active_ptr = active_flag->data_ptr<int32_t>();
    }

    c10::cuda::CUDAGuard device_guard(bitmask.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bitmask_to_allowed_ids_kernel<<<1, 256, 0, stream>>>(
        bitmask.data_ptr<int32_t>(),
        allowed_ids.data_ptr<int32_t>(),
        num_allowed.data_ptr<int32_t>(),
        active_ptr,
        M,
        V,
        ld_words,
        max_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT>
void launch_fill_neg_inf(
    OutT* out_ptr,
    const int32_t* num_allowed_ptr,
    int64_t total_elems,
    int max_allowed,
    int sm_count,
    cudaStream_t stream)
{
    constexpr int kElemsPerVec = static_cast<int>(sizeof(uint4) / sizeof(OutT));
    const int64_t vec_count = (total_elems + kElemsPerVec - 1) / kElemsPerVec;
    const int grid = static_cast<int>(
        std::min<int64_t>(static_cast<int64_t>(sm_count) * 4, (vec_count + 255) / 256));
    fill_neg_inf_predicated_kernel<OutT><<<std::max(1, grid), 256, 0, stream>>>(
        out_ptr, num_allowed_ptr, total_elems, max_allowed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename ActT, typename OutT>
void launch_sparse_bf16_typed(
    const ActT* x_ptr,
    const ActT* w_ptr,
    const ActT* bias_ptr,
    const int32_t* allowed_ptr,
    const int32_t* num_allowed_ptr,
    OutT* out_ptr,
    int M,
    int V,
    int K,
    int max_allowed,
    int sm_count,
    cudaStream_t stream)
{
    launch_fill_neg_inf<OutT>(
        out_ptr, num_allowed_ptr, static_cast<int64_t>(M) * V, max_allowed, sm_count, stream);

    constexpr int kBlockThreads = 256;
    constexpr int kWarps = kBlockThreads / 32;
    const int max_ctas_needed = (max_allowed + kWarps - 1) / kWarps;
    const int grid = std::max(1, std::min(sm_count * 2, max_ctas_needed));
    const size_t smem_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(ActT);

    auto run_m = [&]<int MaxM>() {
        auto kernel = sparse_lmhead_bf16_kernel<ActT, OutT, MaxM, kBlockThreads>;
        maybe_opt_in_smem(kernel, smem_bytes);
        kernel<<<grid, kBlockThreads, smem_bytes, stream>>>(
            x_ptr, w_ptr, bias_ptr, allowed_ptr, num_allowed_ptr, out_ptr,
            M, V, K, max_allowed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (M == 1) {
        run_m.template operator()<1>();
    } else if (M <= 4) {
        run_m.template operator()<4>();
    } else if (M <= 8) {
        run_m.template operator()<8>();
    } else {
        run_m.template operator()<16>();
    }
}

void sparse_lmhead_bf16_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& allowed_ids,
    const at::Tensor& num_allowed,
    at::Tensor out,
    const std::optional<at::Tensor>& bias,
    int64_t max_allowed)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda(),
                "sparse_lmhead_bf16: x, weight, out must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
                "sparse_lmhead_bf16: x [M, K], weight [V, K], out [M, V] must be 2D");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
                "sparse_lmhead_bf16: x, weight, out must be contiguous");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type() &&
                    (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf),
                "sparse_lmhead_bf16: x and weight must have matching BF16 or FP16 dtype");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf ||
                    out.scalar_type() == at::kFloat,
                "sparse_lmhead_bf16: out must be BF16, FP16, or FP32");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int V = static_cast<int>(weight.size(0));
    const int max_k = static_cast<int>(max_allowed);

    TORCH_CHECK(M >= 1 && M <= 16, "sparse_lmhead_bf16: M must be in 1..16, got ", M);
    TORCH_CHECK(K > 0 && (K % 8) == 0, "sparse_lmhead_bf16: K must be divisible by 8, got ", K);
    TORCH_CHECK(weight.size(1) == K, "sparse_lmhead_bf16: weight.size(1) != K");
    TORCH_CHECK(out.size(0) == M && out.size(1) == V,
                "sparse_lmhead_bf16: out shape must be [M, V]");
    TORCH_CHECK(allowed_ids.is_cuda() && allowed_ids.scalar_type() == at::kInt &&
                    allowed_ids.is_contiguous() && allowed_ids.numel() >= max_k,
                "sparse_lmhead_bf16: allowed_ids must be contiguous CUDA int32[>= max_allowed]");
    TORCH_CHECK(num_allowed.is_cuda() && num_allowed.scalar_type() == at::kInt &&
                    num_allowed.is_contiguous() && num_allowed.numel() >= 1,
                "sparse_lmhead_bf16: num_allowed must be contiguous CUDA int32[1]");

    const void* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                        bias->scalar_type() == x.scalar_type() && bias->numel() == V,
                    "sparse_lmhead_bf16: bias must be contiguous CUDA [V] matching x dtype");
        bias_ptr = bias->data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int sm_count = get_sm_count(x.device().index());

    auto dispatch_out = [&]<typename ActT>() {
        const ActT* xp = reinterpret_cast<const ActT*>(x.data_ptr());
        const ActT* wp = reinterpret_cast<const ActT*>(weight.data_ptr());
        const ActT* bp = reinterpret_cast<const ActT*>(bias_ptr);
        const int32_t* ap = allowed_ids.data_ptr<int32_t>();
        const int32_t* np = num_allowed.data_ptr<int32_t>();
        if (out.scalar_type() == at::kBFloat16) {
            launch_sparse_bf16_typed<ActT, __nv_bfloat16>(
                xp, wp, bp, ap, np, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                M, V, K, max_k, sm_count, stream);
        } else if (out.scalar_type() == at::kHalf) {
            launch_sparse_bf16_typed<ActT, __half>(
                xp, wp, bp, ap, np, reinterpret_cast<__half*>(out.data_ptr()),
                M, V, K, max_k, sm_count, stream);
        } else {
            launch_sparse_bf16_typed<ActT, float>(
                xp, wp, bp, ap, np, out.data_ptr<float>(),
                M, V, K, max_k, sm_count, stream);
        }
    };

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_out.template operator()<__nv_bfloat16>();
    } else {
        dispatch_out.template operator()<__half>();
    }
}

template <typename ActT, typename OutT>
void launch_sparse_nvfp4_typed(
    const ActT* x_ptr,
    const uint8_t* w_code_ptr,
    const uint8_t* w_scale_ptr,
    const float* w_gs_ptr,
    const ActT* bias_ptr,
    const int32_t* allowed_ptr,
    const int32_t* num_allowed_ptr,
    OutT* out_ptr,
    int M,
    int V,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    int max_allowed,
    int sm_count,
    cudaStream_t stream)
{
    launch_fill_neg_inf<OutT>(
        out_ptr, num_allowed_ptr, static_cast<int64_t>(M) * V, max_allowed, sm_count, stream);

    constexpr int kBlockThreads = 256;
    constexpr int kWarps = kBlockThreads / 32;
    const int max_ctas_needed = (max_allowed + kWarps - 1) / kWarps;
    const int grid = std::max(1, std::min(sm_count * 2, max_ctas_needed));
    const size_t smem_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);

    auto run_m = [&]<int MaxM>() {
        auto kernel = sparse_lmhead_nvfp4_kernel<ActT, OutT, MaxM, kBlockThreads>;
        maybe_opt_in_smem(kernel, smem_bytes);
        kernel<<<grid, kBlockThreads, smem_bytes, stream>>>(
            x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr,
            allowed_ptr, num_allowed_ptr, out_ptr,
            M, V, K, ld_scale, w_groups, alpha, max_allowed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (M == 1) {
        run_m.template operator()<1>();
    } else if (M <= 4) {
        run_m.template operator()<4>();
    } else if (M <= 8) {
        run_m.template operator()<8>();
    } else {
        run_m.template operator()<16>();
    }
}

void sparse_lmhead_nvfp4_cuda(
    const at::Tensor& x,
    const at::Tensor& w_code,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& w_gs,
    const at::Tensor& allowed_ids,
    const at::Tensor& num_allowed,
    at::Tensor out,
    const std::optional<at::Tensor>& bias,
    double alpha,
    int64_t max_allowed)
{
    TORCH_CHECK(x.is_cuda() && w_code.is_cuda() && w_scale.is_cuda() && out.is_cuda(),
                "sparse_lmhead_nvfp4: x, w_code, w_scale, out must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && w_code.dim() == 2 && w_scale.dim() == 2 && out.dim() == 2,
                "sparse_lmhead_nvfp4: x, w_code, w_scale, out must be 2D");
    TORCH_CHECK(x.is_contiguous() && w_code.is_contiguous() && w_scale.is_contiguous() &&
                    out.is_contiguous(),
                "sparse_lmhead_nvfp4: x, w_code, w_scale, out must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "sparse_lmhead_nvfp4: x must be BF16 or FP16");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf ||
                    out.scalar_type() == at::kFloat,
                "sparse_lmhead_nvfp4: out must be BF16, FP16, or FP32");
    TORCH_CHECK(w_code.scalar_type() == at::kByte,
                "sparse_lmhead_nvfp4: w_code must be uint8");
    TORCH_CHECK(w_scale.scalar_type() == at::kByte ||
                    w_scale.scalar_type() == at::kFloat8_e4m3fn,
                "sparse_lmhead_nvfp4: w_scale must be uint8 or float8_e4m3fn");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int V = static_cast<int>(w_code.size(0));
    const int ld_scale = static_cast<int>(w_scale.size(1));
    const int max_k = static_cast<int>(max_allowed);

    TORCH_CHECK(M >= 1 && M <= 16, "sparse_lmhead_nvfp4: M must be in 1..16, got ", M);
    TORCH_CHECK(K > 0 && (K % 32) == 0, "sparse_lmhead_nvfp4: K must be divisible by 32, got ", K);
    TORCH_CHECK(w_code.size(1) == K / 2, "sparse_lmhead_nvfp4: w_code.size(1) != K / 2");
    TORCH_CHECK(w_scale.size(0) == V && ld_scale >= K / 16 && (ld_scale % 2) == 0,
                "sparse_lmhead_nvfp4: w_scale shape mismatch");
    TORCH_CHECK(out.size(0) == M && out.size(1) == V,
                "sparse_lmhead_nvfp4: out shape must be [M, V]");
    TORCH_CHECK(allowed_ids.is_cuda() && allowed_ids.scalar_type() == at::kInt &&
                    allowed_ids.is_contiguous() && allowed_ids.numel() >= max_k,
                "sparse_lmhead_nvfp4: allowed_ids must be contiguous CUDA int32[>= max_allowed]");
    TORCH_CHECK(num_allowed.is_cuda() && num_allowed.scalar_type() == at::kInt &&
                    num_allowed.is_contiguous() && num_allowed.numel() >= 1,
                "sparse_lmhead_nvfp4: num_allowed must be contiguous CUDA int32[1]");

    const float* w_gs_ptr = nullptr;
    int w_groups = 1;
    if (w_gs.has_value() && w_gs->defined()) {
        TORCH_CHECK(w_gs->is_cuda() && w_gs->is_contiguous() && w_gs->scalar_type() == at::kFloat,
                    "sparse_lmhead_nvfp4: w_gs must be contiguous CUDA float32");
        w_gs_ptr = w_gs->data_ptr<float>();
        w_groups = static_cast<int>(w_gs->numel());
        TORCH_CHECK(w_groups >= 1 && (V % w_groups) == 0,
                    "sparse_lmhead_nvfp4: V must be divisible by w_gs.numel()");
    }

    const void* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                        bias->scalar_type() == x.scalar_type() && bias->numel() == V,
                    "sparse_lmhead_nvfp4: bias must be contiguous CUDA [V] matching x dtype");
        bias_ptr = bias->data_ptr();
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int sm_count = get_sm_count(x.device().index());

    auto dispatch_out = [&]<typename ActT>() {
        const ActT* xp = reinterpret_cast<const ActT*>(x.data_ptr());
        const uint8_t* wcp = w_code.data_ptr<uint8_t>();
        const uint8_t* wsp = reinterpret_cast<const uint8_t*>(w_scale.data_ptr());
        const ActT* bp = reinterpret_cast<const ActT*>(bias_ptr);
        const int32_t* ap = allowed_ids.data_ptr<int32_t>();
        const int32_t* np = num_allowed.data_ptr<int32_t>();
        if (out.scalar_type() == at::kBFloat16) {
            launch_sparse_nvfp4_typed<ActT, __nv_bfloat16>(
                xp, wcp, wsp, w_gs_ptr, bp, ap, np,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                M, V, K, ld_scale, w_groups, static_cast<float>(alpha), max_k, sm_count, stream);
        } else if (out.scalar_type() == at::kHalf) {
            launch_sparse_nvfp4_typed<ActT, __half>(
                xp, wcp, wsp, w_gs_ptr, bp, ap, np,
                reinterpret_cast<__half*>(out.data_ptr()),
                M, V, K, ld_scale, w_groups, static_cast<float>(alpha), max_k, sm_count, stream);
        } else {
            launch_sparse_nvfp4_typed<ActT, float>(
                xp, wcp, wsp, w_gs_ptr, bp, ap, np,
                out.data_ptr<float>(),
                M, V, K, ld_scale, w_groups, static_cast<float>(alpha), max_k, sm_count, stream);
        }
    };

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_out.template operator()<__nv_bfloat16>();
    } else {
        dispatch_out.template operator()<__half>();
    }
}

void bitmask_to_allowed_ids_meta(
    const at::Tensor&, at::Tensor, at::Tensor, int64_t, int64_t, const std::optional<at::Tensor>&)
{
}

void sparse_lmhead_bf16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor,
    const std::optional<at::Tensor>&, int64_t)
{
}

void sparse_lmhead_nvfp4_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, at::Tensor, const std::optional<at::Tensor>&,
    double, int64_t)
{
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "bitmask_to_allowed_ids(Tensor bitmask, Tensor(a!) allowed_ids, Tensor(b!) num_allowed, "
        "int vocab_size, int max_allowed, Tensor? active_flag=None) -> ()");
    m.def(
        "sparse_lmhead_bf16(Tensor x, Tensor weight, Tensor allowed_ids, Tensor num_allowed, "
        "Tensor(a!) out, Tensor? bias=None, int max_allowed=8192) -> ()");
    m.def(
        "sparse_lmhead_nvfp4(Tensor x, Tensor w_code, Tensor w_scale, Tensor? w_gs, "
        "Tensor allowed_ids, Tensor num_allowed, Tensor(a!) out, Tensor? bias=None, "
        "float alpha=1.0, int max_allowed=8192) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("bitmask_to_allowed_ids", bitmask_to_allowed_ids_cuda);
    m.impl("sparse_lmhead_bf16", sparse_lmhead_bf16_cuda);
    m.impl("sparse_lmhead_nvfp4", sparse_lmhead_nvfp4_cuda);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("bitmask_to_allowed_ids", bitmask_to_allowed_ids_meta);
    m.impl("sparse_lmhead_bf16", sparse_lmhead_bf16_meta);
    m.impl("sparse_lmhead_nvfp4", sparse_lmhead_nvfp4_meta);
}

}  // namespace arbi_kernels::sparse_lmhead
