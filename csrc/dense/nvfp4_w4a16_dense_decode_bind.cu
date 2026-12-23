// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// PyTorch CUDA op registration for NVFP4 W4A16 Dense Decode (`M = 1..8`, BF16/FP16):
//   - torch.ops.arbi_kernels.nvfp4_w4a16_dense_decode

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

#include "dense/nvfp4_w4a16_dense_decode.cuh"

namespace arbi_kernels::nvfp4_dense {
namespace {

struct DenseStreamkWs {
    at::Tensor partial_acc;
    at::Tensor tree_counters;
    at::Tensor tree_slots;
    at::Tensor argmax_vals;
    at::Tensor argmax_idxs;
    int max_ctas = 0;
    int max_argmax_blocks = 0;
    int sm_count = 0;
    int cc_major = 0;
};

DenseStreamkWs& get_dense_ws(int device)
{
    static std::mutex mtx;
    static std::map<int, DenseStreamkWs> cache;
    std::lock_guard<std::mutex> lock(mtx);
    DenseStreamkWs& ws = cache[device];
    if (ws.max_ctas == 0) {
        cudaDeviceProp prop{};
        C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        ws.sm_count = std::max(1, prop.multiProcessorCount);
        ws.cc_major = prop.major;
        ws.max_ctas = ws.sm_count * 2;
        ws.max_argmax_blocks = ws.sm_count * 6;
        constexpr int kSlotElems = 16 * 64;
        const auto opt = at::TensorOptions().device(at::kCUDA, device);
        ws.partial_acc =
            at::empty({2 * ws.max_ctas, kSlotElems}, opt.dtype(at::kFloat));
        ws.tree_counters = at::zeros(
            {static_cast<int64_t>(StreamkWorkspace::tree_counter_elems(ws.max_ctas))},
            opt.dtype(at::kInt));
        ws.tree_slots = at::zeros(
            {static_cast<int64_t>(StreamkWorkspace::tree_slot_elems(ws.max_ctas))},
            opt.dtype(at::kInt));
        ws.argmax_vals = at::empty({32, ws.max_argmax_blocks}, opt.dtype(at::kFloat));
        ws.argmax_idxs = at::empty({32, ws.max_argmax_blocks}, opt.dtype(at::kInt));
    }
    return ws;
}

template <typename ActT>
void launch_typed(
    const ActT* x_ptr,
    const uint8_t* w_code_ptr,
    const uint8_t* w_scale_ptr,
    const float* w_gs_ptr,
    const ActT* bias_ptr,
    const ActT* norm_weight_ptr,
    ActT* out_ptr,
    int M,
    int N,
    int K,
    int ld_scale,
    int w_groups,
    float alpha,
    float rms_eps,
    DenseStreamkWs& ws_buf,
    cudaStream_t stream)
{
    const int sm_count = ws_buf.sm_count;
    const bool is_blackwell = (ws_buf.cc_major >= 12);
    const bool has_norm = (norm_weight_ptr != nullptr);

    // Path 1: M == 1 high-occupancy GEMV (zero-workspace, zero-atomic).
    // - Path 1B (KSplit=4 half-warp, 2 rows/CTA, zero SMEM): fires for narrow-to-medium N
    //   where 8-row CTAs under-fill the GPU (on sm_120+ up to 4*sm_count 8-row groups;
    //   on sm_89 and older when N/8 < sm_count).
    // - Path 1A: on sm_120+, 128-thread (4 warps/CTA, 6 CTAs/SM, up to 12*sm_count CTAs)
    //   hits 84-90% of GDDR7 HBM roofline; on sm_89 and older, 256-thread 2*sm_count
    //   preserves peak L2/SMEM efficiency with zero regression.
    const int ks4_max_groups8 = is_blackwell ? (sm_count * 4) : sm_count;
    if (M == 1 && !has_norm && K >= 2048 && (N / 8) < ks4_max_groups8) {
        const int grid = N / 2;
        auto kernel = nvfp4_w4a16_dense_m1_ks4_kernel<ActT>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid)), dim3(128u), 0, stream,
            x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, out_ptr,
            N, K, ld_scale, w_groups, alpha);
        return;
    }
    if (M == 1 && K <= 16384) {
        const int max_groups8 = (N + 7) / 8;
        const size_t smem_bytes = static_cast<size_t>(K) * sizeof(__half);
        if (is_blackwell) {
            constexpr int kBlockThreads = 128;
            const int grid = std::min(sm_count * 12, max_groups8);
            if (has_norm) {
                auto kernel = nvfp4_w4a16_dense_m1_kernel<ActT, kBlockThreads, true>;
                ARBI_PDL_LAUNCH(
                    kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlockThreads), smem_bytes,
                    stream, x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr,
                    out_ptr, N, K, ld_scale, w_groups, alpha, rms_eps);
            } else {
                auto kernel = nvfp4_w4a16_dense_m1_kernel<ActT, kBlockThreads, false>;
                ARBI_PDL_LAUNCH(
                    kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlockThreads), smem_bytes,
                    stream, x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr,
                    out_ptr, N, K, ld_scale, w_groups, alpha, rms_eps);
            }
        } else {
            constexpr int kBlockThreads = 256;
            const int grid = std::min(sm_count * 2, max_groups8);
            if (has_norm) {
                auto kernel = nvfp4_w4a16_dense_m1_kernel<ActT, kBlockThreads, true>;
                ARBI_PDL_LAUNCH(
                    kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlockThreads), smem_bytes,
                    stream, x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr,
                    out_ptr, N, K, ld_scale, w_groups, alpha, rms_eps);
            } else {
                auto kernel = nvfp4_w4a16_dense_m1_kernel<ActT, kBlockThreads, false>;
                ARBI_PDL_LAUNCH(
                    kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlockThreads), smem_bytes,
                    stream, x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr,
                    out_ptr, N, K, ld_scale, w_groups, alpha, rms_eps);
            }
        }
        return;
    }

    // Path 2B: M = 2..32 Zero-Atomic N-Tiled High-Occupancy Verify Kernel.
    // Fires on sm_120+ whenever n_tiles >= sm_count * 2 (large-N dense like GDN
    // in_proj_qkvz, Attn q_proj, lm_head) OR whenever M > 16 (--spec 32!).
    // 128 threads, 6 CTAs/SM = 24 warps/SM, zero Stream-K atomics, L1::evict_first, late PDL.
    const int n_tiles = (N + 63) / 64;
    if (M > 16 || (is_blackwell && M >= 2 && n_tiles >= sm_count * 2)) {
        const int grid = std::min(n_tiles, sm_count * 6);
        auto launch_nt = [&]<int TileM, bool HasNorm>() {
            auto kernel = nvfp4_w4a16_dense_m_ntiled_kernel<ActT, TileM, HasNorm>;
            ARBI_PDL_LAUNCH(
                kernel, dim3(static_cast<unsigned>(grid)), dim3(128u), 0, stream,
                x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr, out_ptr,
                M, N, K, ld_scale, w_groups, alpha, rms_eps);
        };
        if (M <= 8) {
            if (has_norm) {
                launch_nt.template operator()<8, true>();
            } else {
                launch_nt.template operator()<8, false>();
            }
        } else {
            if (has_norm) {
                launch_nt.template operator()<16, true>();
            } else {
                launch_nt.template operator()<16, false>();
            }
        }
        return;
    }

    // Path 2A: M = 2..16 (and M == 1 fallback) 1-Wave Stream-K Transposed FP16 MMA.
    const int k_tiles = (K + 127) / 128;
    const int64_t total_work = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(k_tiles);
    const int grid = static_cast<int>(
        std::min<int64_t>(static_cast<int64_t>(ws_buf.max_ctas), total_work));
    auto launch_m = [&]<int TileM, bool HasNorm>() {
        const StreamkWorkspace ws{
            ws_buf.partial_acc.data_ptr<float>(),
            ws_buf.tree_counters.data_ptr<int32_t>(),
            ws_buf.tree_slots.data_ptr<int32_t>(),
            ws_buf.max_ctas,
            TileM * 64,
        };
        constexpr size_t kSmemBytes = sizeof(DenseW4A16Shared<TileM>);
        auto kernel = nvfp4_w4a16_dense_m_kernel<ActT, TileM, HasNorm>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(grid)), dim3(256u), kSmemBytes, stream,
            x_ptr, w_code_ptr, w_scale_ptr, w_gs_ptr, bias_ptr, norm_weight_ptr, out_ptr,
            M, N, K, ld_scale, w_groups, alpha, rms_eps, ws);
    };
    if (M <= 8) {
        if (has_norm) {
            launch_m.template operator()<8, true>();
        } else {
            launch_m.template operator()<8, false>();
        }
    } else {
        if (has_norm) {
            launch_m.template operator()<16, true>();
        } else {
            launch_m.template operator()<16, false>();
        }
    }
}

at::Tensor nvfp4_w4a16_dense_decode_cuda(
    const at::Tensor& x,
    const at::Tensor& w_packed,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& w_global_scale,
    const std::optional<at::Tensor>& bias,
    double alpha,
    const std::optional<at::Tensor>& norm_weight,
    double rms_eps)
{
    TORCH_CHECK(
        x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
            (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
        "nvfp4_w4a16_dense_decode: x must be contiguous CUDA bf16/fp16 [M, K]");
    TORCH_CHECK(
        w_packed.is_cuda() && w_packed.dim() == 2 && w_packed.is_contiguous() &&
            w_packed.dtype() == at::kByte,
        "nvfp4_w4a16_dense_decode: w_packed must be contiguous CUDA uint8 [N, K/2]");
    TORCH_CHECK(
        w_scale.is_cuda() && w_scale.dim() == 2 && w_scale.stride(1) == 1 &&
            (w_scale.dtype() == at::kByte || w_scale.dtype() == at::kFloat8_e4m3fn),
        "nvfp4_w4a16_dense_decode: w_scale must be row-major CUDA uint8/float8_e4m3fn [N, K/16]");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_packed.size(0));
    TORCH_CHECK(M >= 1 && M <= 32, "nvfp4_w4a16_dense_decode: M must be in 1..32, got ", M);
    TORCH_CHECK(K > 0 && (K % 128) == 0,
                "nvfp4_w4a16_dense_decode: K must be positive and divisible by 128, got ", K);
    TORCH_CHECK(N > 0 && (N % 16) == 0,
                "nvfp4_w4a16_dense_decode: N must be positive and divisible by 16, got ", N);
    TORCH_CHECK(w_packed.size(1) == K / 2,
                "nvfp4_w4a16_dense_decode: w_packed.size(1)=", w_packed.size(1),
                " != K/2=", K / 2);
    TORCH_CHECK(w_scale.size(0) >= N && w_scale.size(1) >= K / 16,
                "nvfp4_w4a16_dense_decode: w_scale shape [", w_scale.size(0), ", ",
                w_scale.size(1), "] smaller than [", N, ", ", K / 16, "]");
    const int ld_scale = static_cast<int>(w_scale.stride(0));
    TORCH_CHECK((ld_scale & 7) == 0,
                "nvfp4_w4a16_dense_decode: w_scale row stride must be a multiple of 8, got ",
                ld_scale);

    const float* w_gs_ptr = nullptr;
    int w_groups = 1;
    if (w_global_scale.has_value()) {
        TORCH_CHECK(w_global_scale->is_cuda() && w_global_scale->is_contiguous() &&
                        w_global_scale->dtype() == at::kFloat && w_global_scale->numel() >= 1,
                    "nvfp4_w4a16_dense_decode: w_global_scale must be contiguous CUDA float32");
        w_gs_ptr = w_global_scale->data_ptr<float>();
        w_groups = static_cast<int>(w_global_scale->numel());
        TORCH_CHECK(N % w_groups == 0,
                    "nvfp4_w4a16_dense_decode: N=", N, " not divisible by w_groups=", w_groups);
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor out = at::empty({M, N}, x.options());
    DenseStreamkWs& ws_buf = get_dense_ws(x.get_device());
    const auto* w_scale_ptr = reinterpret_cast<const uint8_t*>(w_scale.data_ptr());
    const float alpha_f = static_cast<float>(alpha);
    const float rms_eps_f = static_cast<float>(rms_eps);

    if (x.dtype() == at::kBFloat16) {
        const __nv_bfloat16* bias_ptr = nullptr;
        if (bias.has_value()) {
            TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                            bias->dtype() == at::kBFloat16 && bias->numel() == N,
                        "nvfp4_w4a16_dense_decode: bias must be contiguous CUDA bf16 [N]");
            bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>());
        }
        const __nv_bfloat16* nw_ptr = nullptr;
        if (norm_weight.has_value()) {
            TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                            norm_weight->dtype() == at::kBFloat16 && norm_weight->numel() == K,
                        "nvfp4_w4a16_dense_decode: norm_weight must be contiguous CUDA bf16 [K]");
            nw_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight->data_ptr<at::BFloat16>());
        }
        launch_typed<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr, nw_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, N, K, ld_scale, w_groups, alpha_f, rms_eps_f, ws_buf, stream);
    } else {
        const __half* bias_ptr = nullptr;
        if (bias.has_value()) {
            TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->dtype() == at::kHalf &&
                            bias->numel() == N,
                        "nvfp4_w4a16_dense_decode: bias must be contiguous CUDA fp16 [N]");
            bias_ptr = reinterpret_cast<const __half*>(bias->data_ptr<at::Half>());
        }
        const __half* nw_ptr = nullptr;
        if (norm_weight.has_value()) {
            TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                            norm_weight->dtype() == at::kHalf && norm_weight->numel() == K,
                        "nvfp4_w4a16_dense_decode: norm_weight must be contiguous CUDA fp16 [K]");
            nw_ptr = reinterpret_cast<const __half*>(norm_weight->data_ptr<at::Half>());
        }
        launch_typed<__half>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr, nw_ptr,
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            M, N, K, ld_scale, w_groups, alpha_f, rms_eps_f, ws_buf, stream);
    }
    return out;
}

at::Tensor nvfp4_w4a16_dense_decode_meta(
    const at::Tensor& x,
    const at::Tensor& w_packed,
    const at::Tensor& /*w_scale*/,
    const std::optional<at::Tensor>& /*w_global_scale*/,
    const std::optional<at::Tensor>& /*bias*/,
    double /*alpha*/,
    const std::optional<at::Tensor>& /*norm_weight*/,
    double /*rms_eps*/)
{
    return x.new_empty({x.size(0), w_packed.size(0)});
}

std::tuple<at::Tensor, at::Tensor> nvfp4_w4a16_dense_argmax_cuda(
    const at::Tensor& x,
    const at::Tensor& w_packed,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& w_global_scale,
    const std::optional<at::Tensor>& bias,
    double alpha)
{
    TORCH_CHECK(
        x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
            (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
        "nvfp4_w4a16_dense_argmax: x must be contiguous CUDA bf16/fp16 [M, K]");
    TORCH_CHECK(
        w_packed.is_cuda() && w_packed.dim() == 2 && w_packed.is_contiguous() &&
            w_packed.dtype() == at::kByte,
        "nvfp4_w4a16_dense_argmax: w_packed must be contiguous CUDA uint8 [N, K/2]");
    TORCH_CHECK(
        w_scale.is_cuda() && w_scale.dim() == 2 && w_scale.stride(1) == 1 &&
            (w_scale.dtype() == at::kByte || w_scale.dtype() == at::kFloat8_e4m3fn),
        "nvfp4_w4a16_dense_argmax: w_scale must be row-major CUDA uint8/float8_e4m3fn [N, K/16]");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_packed.size(0));
    TORCH_CHECK(M >= 1 && M <= 32, "nvfp4_w4a16_dense_argmax: M must be in 1..32, got ", M);
    TORCH_CHECK(K > 0 && (K % 128) == 0, "nvfp4_w4a16_dense_argmax: K must be divisible by 128");
    TORCH_CHECK(N > 0 && (N % 16) == 0, "nvfp4_w4a16_dense_argmax: N must be divisible by 16");
    TORCH_CHECK(w_packed.size(1) == K / 2, "nvfp4_w4a16_dense_argmax: w_packed shape mismatch");
    const int ld_scale = static_cast<int>(w_scale.stride(0));
    TORCH_CHECK((ld_scale & 7) == 0, "nvfp4_w4a16_dense_argmax: w_scale stride must be % 8 == 0");

    const float* w_gs_ptr = nullptr;
    int w_groups = 1;
    if (w_global_scale.has_value()) {
        TORCH_CHECK(w_global_scale->is_cuda() && w_global_scale->is_contiguous() &&
                        w_global_scale->dtype() == at::kFloat && w_global_scale->numel() >= 1);
        w_gs_ptr = w_global_scale->data_ptr<float>();
        w_groups = static_cast<int>(w_global_scale->numel());
        TORCH_CHECK(N % w_groups == 0);
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    DenseStreamkWs& ws_buf = get_dense_ws(x.get_device());
    const int n_tiles = (N + 63) / 64;
    const int num_blocks = std::min(n_tiles, ws_buf.max_argmax_blocks);
    const auto* w_scale_ptr = reinterpret_cast<const uint8_t*>(w_scale.data_ptr());
    const float alpha_f = static_cast<float>(alpha);

    float* bv_ptr = ws_buf.argmax_vals.data_ptr<float>();
    int32_t* bi_ptr = ws_buf.argmax_idxs.data_ptr<int32_t>();

    if (x.dtype() == at::kBFloat16) {
        const __nv_bfloat16* bias_ptr =
            bias.has_value()
                ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
                : nullptr;
        auto x_p = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        if (M <= 8) {
            ARBI_PDL_LAUNCH(
                (nvfp4_w4a16_dense_argmax_stage1_kernel<__nv_bfloat16, 8>),
                dim3(static_cast<unsigned>(num_blocks)), dim3(128u), 0, stream,
                x_p, w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr,
                bv_ptr, bi_ptr, M, N, K, ld_scale, w_groups, alpha_f);
        } else {
            ARBI_PDL_LAUNCH(
                (nvfp4_w4a16_dense_argmax_stage1_kernel<__nv_bfloat16, 16>),
                dim3(static_cast<unsigned>(num_blocks)), dim3(128u), 0, stream,
                x_p, w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr,
                bv_ptr, bi_ptr, M, N, K, ld_scale, w_groups, alpha_f);
        }
    } else {
        const __half* bias_ptr =
            bias.has_value() ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
                             : nullptr;
        auto x_p = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        if (M <= 8) {
            ARBI_PDL_LAUNCH(
                (nvfp4_w4a16_dense_argmax_stage1_kernel<__half, 8>),
                dim3(static_cast<unsigned>(num_blocks)), dim3(128u), 0, stream,
                x_p, w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr,
                bv_ptr, bi_ptr, M, N, K, ld_scale, w_groups, alpha_f);
        } else {
            ARBI_PDL_LAUNCH(
                (nvfp4_w4a16_dense_argmax_stage1_kernel<__half, 16>),
                dim3(static_cast<unsigned>(num_blocks)), dim3(128u), 0, stream,
                x_p, w_packed.data_ptr<uint8_t>(), w_scale_ptr, w_gs_ptr, bias_ptr,
                bv_ptr, bi_ptr, M, N, K, ld_scale, w_groups, alpha_f);
        }
    }

    const auto opt = at::TensorOptions().device(x.device());
    at::Tensor out_ids = at::empty({M}, opt.dtype(at::kLong));
    at::Tensor out_vals = at::empty({M}, opt.dtype(at::kFloat));
    ARBI_PDL_LAUNCH(
        lmhead_argmax_stage2_kernel, dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream,
        bv_ptr, bi_ptr, out_ids.data_ptr<int64_t>(), out_vals.data_ptr<float>(), M, num_blocks);
    return {out_ids, out_vals};
}

std::tuple<at::Tensor, at::Tensor> nvfp4_w4a16_dense_argmax_meta(
    const at::Tensor& x,
    const at::Tensor& /*w_packed*/,
    const at::Tensor& /*w_scale*/,
    const std::optional<at::Tensor>& /*w_global_scale*/,
    const std::optional<at::Tensor>& /*bias*/,
    double /*alpha*/)
{
    return {x.new_empty({x.size(0)}, x.options().dtype(at::kLong)),
            x.new_empty({x.size(0)}, x.options().dtype(at::kFloat))};
}

}  // namespace
}  // namespace arbi_kernels::nvfp4_dense

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "nvfp4_w4a16_dense_decode(Tensor x, Tensor w_packed, Tensor w_scale, "
        "Tensor? w_global_scale=None, Tensor? bias=None, float alpha=1.0, "
        "Tensor? norm_weight=None, float rms_eps=1e-6) -> Tensor");
    m.def(
        "nvfp4_w4a16_dense_argmax(Tensor x, Tensor w_packed, Tensor w_scale, "
        "Tensor? w_global_scale=None, Tensor? bias=None, float alpha=1.0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("nvfp4_w4a16_dense_decode",
           &arbi_kernels::nvfp4_dense::nvfp4_w4a16_dense_decode_cuda);
    m.impl("nvfp4_w4a16_dense_argmax",
           &arbi_kernels::nvfp4_dense::nvfp4_w4a16_dense_argmax_cuda);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("nvfp4_w4a16_dense_decode",
           &arbi_kernels::nvfp4_dense::nvfp4_w4a16_dense_decode_meta);
    m.impl("nvfp4_w4a16_dense_argmax",
           &arbi_kernels::nvfp4_dense::nvfp4_w4a16_dense_argmax_meta);
}
