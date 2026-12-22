// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// PyTorch CUDA/Meta op registration for FP8 E4M3FN W8A16 Dense Decode (`M = 1..16`, BF16/FP16):
//   - torch.ops.arbi_kernels.fp8_w8a16_dense_decode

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

#include "dense/fp8_w8a16_dense_decode.cuh"

namespace arbi_kernels::fp8_dense {
namespace {

struct Fp8StreamkWs {
    at::Tensor partial_acc;
    at::Tensor tree_counters;
    at::Tensor tree_slots;
    int max_ctas = 0;
    int sm_count = 0;
};

Fp8StreamkWs& get_fp8_ws(int device)
{
    static std::mutex mtx;
    static std::map<int, Fp8StreamkWs> cache;
    std::lock_guard<std::mutex> lock(mtx);
    Fp8StreamkWs& ws = cache[device];
    if (ws.max_ctas == 0) {
        cudaDeviceProp prop{};
        C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        ws.sm_count = std::max(1, prop.multiProcessorCount);
        ws.max_ctas = ws.sm_count * 2;
        constexpr int kSlotElems = 16 * 64;  // supports both TileM=8 and TileM=16
        const auto opt = at::TensorOptions().device(at::kCUDA, device);
        ws.partial_acc =
            at::empty({2 * ws.max_ctas, kSlotElems}, opt.dtype(at::kFloat));
        ws.tree_counters = at::zeros(
            {static_cast<int64_t>(StreamkWorkspace::tree_counter_elems(ws.max_ctas))},
            opt.dtype(at::kInt));
        ws.tree_slots = at::zeros(
            {static_cast<int64_t>(StreamkWorkspace::tree_slot_elems(ws.max_ctas))},
            opt.dtype(at::kInt));
    }
    return ws;
}

template <typename ActT, int ScaleMode>
void launch_typed(
    const ActT* x_ptr,
    const uint8_t* w_fp8_ptr,
    const float* w_scale_ptr,
    const ActT* bias_ptr,
    ActT* out_ptr,
    int M,
    int N,
    int K,
    int block_n,
    int block_k,
    int ld_scale,
    float alpha,
    Fp8StreamkWs& ws_buf,
    cudaStream_t stream)
{
    const int sm_count = ws_buf.sm_count;

    // Path 1: M == 1 persistent zero-sync warp-local 2-row GEMV.
    if (M == 1 && K <= 16384 && N >= sm_count * 4) {
        constexpr int kBlockThreads = 256;
        const int max_groups = (N + 7) / 8;
        const int grid = std::min(sm_count * 2, max_groups);
        const size_t smem_bytes = static_cast<size_t>(K) * sizeof(__half);
        auto kernel = fp8_w8a16_dense_m1_kernel<ActT, ScaleMode, kBlockThreads>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlockThreads), smem_bytes, stream,
            x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
            N, K, block_n, block_k, ld_scale, alpha);
        return;
    }

    // Path 2: M = 2..16 (and M == 1 fallback) 1-Wave Stream-K Transposed FP16 MMA.
    const int n_tiles = (N + 63) / 64;
    const int k_tiles = (K + 127) / 128;
    const int64_t total_work = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(k_tiles);
    const int grid = static_cast<int>(
        std::min<int64_t>(static_cast<int64_t>(ws_buf.max_ctas), total_work));
    const StreamkWorkspace ws{
        ws_buf.partial_acc.data_ptr<float>(),
        ws_buf.tree_counters.data_ptr<int32_t>(),
        ws_buf.tree_slots.data_ptr<int32_t>(),
        ws_buf.max_ctas,
        16 * 64,
    };
    if (M <= 8) {
        constexpr size_t kSmemBytes = sizeof(DenseFp8Shared<8>);
        auto kernel = fp8_w8a16_dense_tc_kernel<ActT, ScaleMode, 8>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid)), dim3(256u), kSmemBytes, stream,
            x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
            M, N, K, block_n, block_k, ld_scale, alpha, ws);
    } else {
        constexpr size_t kSmemBytes = sizeof(DenseFp8Shared<16>);
        auto kernel = fp8_w8a16_dense_tc_kernel<ActT, ScaleMode, 16>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid)), dim3(256u), kSmemBytes, stream,
            x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
            M, N, K, block_n, block_k, ld_scale, alpha, ws);
    }
}

at::Tensor fp8_w8a16_dense_decode_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& bias,
    int64_t block_n,
    int64_t block_k,
    double alpha)
{
    TORCH_CHECK(
        x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
            (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
        "fp8_w8a16_dense_decode: x must be contiguous CUDA bf16/fp16 [M, K]");
    TORCH_CHECK(
        w_fp8.is_cuda() && w_fp8.dim() == 2 && w_fp8.is_contiguous() &&
            (w_fp8.dtype() == at::kFloat8_e4m3fn || w_fp8.dtype() == at::kByte),
        "fp8_w8a16_dense_decode: w_fp8 must be contiguous CUDA float8_e4m3fn/uint8 [N, K]");
    TORCH_CHECK(
        w_scale.is_cuda() && w_scale.is_contiguous() && w_scale.dtype() == at::kFloat,
        "fp8_w8a16_dense_decode: w_scale must be contiguous CUDA float32");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_fp8.size(0));
    TORCH_CHECK(M >= 1 && M <= 16, "fp8_w8a16_dense_decode: M must be in 1..16, got ", M);
    TORCH_CHECK(K > 0 && (K % 128) == 0,
                "fp8_w8a16_dense_decode: K must be positive and divisible by 128, got ", K);
    TORCH_CHECK(N > 0 && (N % 16) == 0,
                "fp8_w8a16_dense_decode: N must be positive and divisible by 16, got ", N);
    TORCH_CHECK(w_fp8.size(1) == K,
                "fp8_w8a16_dense_decode: w_fp8.size(1)=", w_fp8.size(1), " != K=", K);

    int scale_mode = 0;
    int bn = static_cast<int>(block_n);
    int bk = static_cast<int>(block_k);
    int ld_scale = 1;
    if (bn > 0 && bk > 0) {
        TORCH_CHECK(bk % 128 == 0,
                    "fp8_w8a16_dense_decode: block_k must be divisible by 128, got ", bk);
        const int expected_gn = (N + bn - 1) / bn;
        const int expected_gk = (K + bk - 1) / bk;
        TORCH_CHECK(w_scale.dim() == 2 && w_scale.size(0) == expected_gn &&
                        w_scale.size(1) == expected_gk,
                    "fp8_w8a16_dense_decode: block w_scale must have shape [", expected_gn, ", ",
                    expected_gk, "]");
        scale_mode = 2;
        ld_scale = expected_gk;
    } else if (w_scale.numel() == 1) {
        scale_mode = 0;
    } else if (w_scale.numel() == N) {
        scale_mode = 1;
    } else {
        TORCH_CHECK(
            false,
            "fp8_w8a16_dense_decode: w_scale must have numel 1 (per-tensor), N (per-channel), "
            "or specify block_n > 0 and block_k > 0");
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor out = at::empty({M, N}, x.options());
    Fp8StreamkWs& ws_buf = get_fp8_ws(x.get_device());
    const auto* w_fp8_ptr = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
    const float* w_scale_ptr = w_scale.data_ptr<float>();
    const float alpha_f = static_cast<float>(alpha);

    auto dispatch_mode = [&](auto act_tag) {
        using ActT = typename decltype(act_tag)::type;
        const ActT* x_ptr = reinterpret_cast<const ActT*>(x.data_ptr());
        ActT* out_ptr = reinterpret_cast<ActT*>(out.data_ptr());
        const ActT* bias_ptr = nullptr;
        if (bias.has_value()) {
            TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                            bias->dtype() == x.dtype() && bias->numel() == N,
                        "fp8_w8a16_dense_decode: bias must be contiguous CUDA [N] matching x.dtype");
            bias_ptr = reinterpret_cast<const ActT*>(bias->data_ptr());
        }
        if (scale_mode == 0) {
            launch_typed<ActT, 0>(
                x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
                M, N, K, bn, bk, ld_scale, alpha_f, ws_buf, stream);
        } else if (scale_mode == 1) {
            launch_typed<ActT, 1>(
                x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
                M, N, K, bn, bk, ld_scale, alpha_f, ws_buf, stream);
        } else {
            launch_typed<ActT, 2>(
                x_ptr, w_fp8_ptr, w_scale_ptr, bias_ptr, out_ptr,
                M, N, K, bn, bk, ld_scale, alpha_f, ws_buf, stream);
        }
    };

    if (x.dtype() == at::kBFloat16) {
        dispatch_mode(std::type_identity<__nv_bfloat16>{});
    } else {
        dispatch_mode(std::type_identity<__half>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor fp8_w8a16_dense_decode_meta(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& /*w_scale*/,
    const std::optional<at::Tensor>& /*bias*/,
    int64_t /*block_n*/,
    int64_t /*block_k*/,
    double /*alpha*/)
{
    return x.new_empty({x.size(0), w_fp8.size(0)});
}

}  // namespace
}  // namespace arbi_kernels::fp8_dense

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "fp8_w8a16_dense_decode(Tensor x, Tensor w_fp8, Tensor w_scale, "
        "Tensor? bias=None, int block_n=0, int block_k=0, float alpha=1.0) -> Tensor");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("fp8_w8a16_dense_decode",
           &arbi_kernels::fp8_dense::fp8_w8a16_dense_decode_cuda);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("fp8_w8a16_dense_decode",
           &arbi_kernels::fp8_dense::fp8_w8a16_dense_decode_meta);
}
