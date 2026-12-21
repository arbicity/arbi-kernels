// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// PyTorch CUDA/Meta bindings for generalized `fractional_q4` (INT4w x INT8a -> INT32,
// affine group-wise INT4 with fractional float16 zero-point) decode + prefill linear op:
//   torch.ops.arbi_kernels.fractional_q4_linear(
//       x, w_packed, w_so, group_size=256, n_out=-1,
//       partials=None, tile_done=None, out=None) -> Tensor
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <unordered_map>

#include "dense/fractional_q4_prefill.cuh"
#include "dense/streamk/_streamk_decode_ring.cuh"
#include "dense/streamk/_streamk_fractional_q4_loader.cuh"

namespace arbi::fq4 {

namespace {

inline int cached_sm_count(int dev)
{
    static std::mutex mu;
    static std::unordered_map<int, int> cache;
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(dev); it != cache.end()) return it->second;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cache[dev] = sms;
    return sms;
}

template <typename KernelT>
inline void ensure_smem(KernelT kernel, int dev, int smem_bytes)
{
    if (smem_bytes <= 48 * 1024) return;
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, int> limits;
    const auto key = std::make_pair(reinterpret_cast<const void*>(kernel), dev);
    std::lock_guard<std::mutex> lock(mu);
    int& cur = limits[key];
    if (smem_bytes > cur) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        cur = smem_bytes;
    }
}

struct ScratchBuffers {
    at::Tensor partials;
    at::Tensor tile_done;
    at::Tensor a_i8;
    at::Tensor a_scale_sum;
    at::Tensor split_buf;
};

ScratchBuffers& device_scratch(int dev)
{
    static std::mutex mu;
    static std::unordered_map<int, ScratchBuffers> pool;
    std::lock_guard<std::mutex> lock(mu);
    return pool[dev];
}

template <int GroupSize, typename InT, typename OutT>
void launch_fq4_decode(
    const InT* x_ptr,
    const uint8_t* w_packed,
    const half2* w_so,
    float* partials_ptr,
    int* done_ptr,
    OutT* out_ptr,
    int M,
    int N,
    int K,
    int N_pad16,
    int sms,
    cudaStream_t stream)
{
    using Loader = arbi::streamk::FractionalQ4WeightLoader<GroupSize, InT>;
    Loader loader;
    loader.w_packed = w_packed;
    loader.w_so = w_so;
    loader.N_pad16 = N_pad16;

    auto go = [&](auto rows_c) {
        constexpr int ROWS = decltype(rows_c)::value;
        const bool ok = arbi::streamk::launch_decode_ring<
            Loader, ROWS, arbi::streamk::RingBody::DP4A, false, OutT, InT>(
            loader, x_ptr, partials_ptr, done_ptr, out_ptr, N, K, sms, stream);
        TORCH_CHECK(ok, "fractional_q4 decode ring failed to plan for M=", M, " N=", N, " K=", K, " G=", GroupSize);
    };
    switch (M) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        default: TORCH_CHECK(false, "invalid decode M=", M);
    }
}

template <int GroupSize, int TileM, int TileN, int WarpsM, int WarpsN, int Stages, typename OutT>
void launch_fq4_prefill_cfg(
    const int8_t* a_i8,
    const float2* a_scale_sum,
    const uint8_t* w_packed,
    const half2* w_so,
    OutT* out_ptr,
    float* split_buf,
    int M,
    int N,
    int K,
    int N_pad16,
    int m_stride,
    int split_k,
    int dev,
    cudaStream_t stream)
{
    const int grid_m = (M + TileM - 1) / TileM;
    const int grid_n = (N + TileN - 1) / TileN;
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kSmemBytes = Stages * (TileM * 64 + TileN * 32);

    if (split_k <= 1) {
        auto kernel = fractional_q4_prefill_gemm_kernel<GroupSize, TileM, TileN, WarpsM, WarpsN, Stages, OutT, false>;
        ensure_smem(kernel, dev, kSmemBytes);
        kernel<<<dim3(grid_m * grid_n, 1), kThreads, kSmemBytes, stream>>>(
            a_i8, a_scale_sum, w_packed, w_so, out_ptr, nullptr,
            M, N, K, N_pad16, m_stride, grid_m, grid_n, 1);
    } else {
        auto kernel = fractional_q4_prefill_gemm_kernel<GroupSize, TileM, TileN, WarpsM, WarpsN, Stages, OutT, true>;
        ensure_smem(kernel, dev, kSmemBytes);
        kernel<<<dim3(grid_m * grid_n, split_k), kThreads, kSmemBytes, stream>>>(
            a_i8, a_scale_sum, w_packed, w_so, nullptr, split_buf,
            M, N, K, N_pad16, m_stride, grid_m, grid_n, split_k);
        const int64_t total_elems = static_cast<int64_t>(M) * N;
        const int epi_blocks = static_cast<int>((total_elems + 1023) / 1024);
        fq4_splitk_epilogue_kernel<OutT><<<epi_blocks, 256, 0, stream>>>(split_buf, out_ptr, total_elems);
    }
}

template <int GroupSize, typename InT, typename OutT>
void launch_fq4_prefill(
    const InT* x_ptr,
    const uint8_t* w_packed,
    const half2* w_so,
    OutT* out_ptr,
    int M,
    int N,
    int K,
    int N_pad16,
    int dev,
    int sms,
    const at::TensorOptions& dev_opts,
    cudaStream_t stream)
{
    const int num_g = K / GroupSize;
    const int m_stride = (M + 3) & ~3;
    auto& sc = device_scratch(dev);

    const int64_t need_a = static_cast<int64_t>(M) * K;
    if (!sc.a_i8.defined() || sc.a_i8.numel() < need_a) {
        sc.a_i8 = at::empty({need_a}, dev_opts.dtype(at::kChar));
    }
    const int64_t need_ss = static_cast<int64_t>(num_g) * m_stride * 2;
    if (!sc.a_scale_sum.defined() || sc.a_scale_sum.numel() < need_ss) {
        sc.a_scale_sum = at::empty({need_ss}, dev_opts.dtype(at::kFloat));
    }

    int8_t* a_i8_ptr = sc.a_i8.data_ptr<int8_t>();
    float2* a_ss_ptr = reinterpret_cast<float2*>(sc.a_scale_sum.data_ptr<float>());

    const int total_warps = M * num_g;
    const int prep_blocks = (total_warps + 3) / 4;
    prep_fractional_q4_act_kernel<GroupSize, InT><<<prep_blocks, 128, 0, stream>>>(
        x_ptr, a_i8_ptr, a_ss_ptr, M, K, m_stride);

    // Choose tile geometry by M and compute optional Split-K when tiles < sms.
    const int tile_m = (M <= 32) ? 32 : (M <= 64) ? 64 : 128;
    const int grid_m = (M + tile_m - 1) / tile_m;
    const int grid_n = (N + 127) / 128;
    const int base_tiles = grid_m * grid_n;
    const int num_kt = (K + 63) / 64;
    constexpr int kUnitKt = (GroupSize > 64) ? (GroupSize / 64) : 1;
    const int total_units = (num_kt + kUnitKt - 1) / kUnitKt;

    int split_k = 1;
    if (base_tiles < sms && total_units > 1) {
        const int target_ctas = (tile_m < 128) ? (sms * 2) : sms;
        split_k = std::min(total_units, std::min(8, std::max(1, target_ctas / base_tiles)));
        if (split_k < 2) split_k = 1;
    }

    float* split_ptr = nullptr;
    if (split_k > 1) {
        const int64_t need_split = static_cast<int64_t>(M) * N;
        if (!sc.split_buf.defined() || sc.split_buf.numel() < need_split) {
            sc.split_buf = at::zeros({need_split}, dev_opts.dtype(at::kFloat));
        }
        split_ptr = sc.split_buf.data_ptr<float>();
    }

    if (tile_m == 32) {
        launch_fq4_prefill_cfg<GroupSize, 32, 128, 1, 4, 3, OutT>(
            a_i8_ptr, a_ss_ptr, w_packed, w_so, out_ptr, split_ptr,
            M, N, K, N_pad16, m_stride, split_k, dev, stream);
    } else if (tile_m == 64) {
        launch_fq4_prefill_cfg<GroupSize, 64, 128, 2, 4, 3, OutT>(
            a_i8_ptr, a_ss_ptr, w_packed, w_so, out_ptr, split_ptr,
            M, N, K, N_pad16, m_stride, split_k, dev, stream);
    } else {
        if constexpr (GroupSize >= 128) {
            constexpr int kStages = 3;
            constexpr int kSmemBytes = kStages * (128 * 128 + 128 * 64);
            if (split_k <= 1) {
                auto kernel = fractional_q4_prefill_k128_kernel<GroupSize, kStages, OutT, false>;
                ensure_smem(kernel, dev, kSmemBytes);
                kernel<<<dim3(grid_m * grid_n, 1), 256, kSmemBytes, stream>>>(
                    a_i8_ptr, a_ss_ptr, w_packed, w_so, out_ptr, nullptr,
                    M, N, K, N_pad16, m_stride, grid_m, grid_n, 1);
            } else {
                auto kernel = fractional_q4_prefill_k128_kernel<GroupSize, kStages, OutT, true>;
                ensure_smem(kernel, dev, kSmemBytes);
                kernel<<<dim3(grid_m * grid_n, split_k), 256, kSmemBytes, stream>>>(
                    a_i8_ptr, a_ss_ptr, w_packed, w_so, nullptr, split_ptr,
                    M, N, K, N_pad16, m_stride, grid_m, grid_n, split_k);
                const int64_t total_elems = static_cast<int64_t>(M) * N;
                const int epi_blocks = static_cast<int>((total_elems + 1023) / 1024);
                fq4_splitk_epilogue_kernel<OutT><<<epi_blocks, 256, 0, stream>>>(split_ptr, out_ptr, total_elems);
            }
        } else {
            launch_fq4_prefill_cfg<GroupSize, 128, 128, 2, 4, 4, OutT>(
                a_i8_ptr, a_ss_ptr, w_packed, w_so, out_ptr, split_ptr,
                M, N, K, N_pad16, m_stride, split_k, dev, stream);
        }
    }
}

at::Tensor fractional_q4_linear_cuda(
    at::Tensor x,
    at::Tensor w_packed,
    at::Tensor w_so,
    int64_t group_size,
    int64_t n_out,
    c10::optional<at::Tensor> partials_opt,
    c10::optional<at::Tensor> tile_done_opt,
    c10::optional<at::Tensor> out_opt)
{
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int dev = x.get_device();

    TORCH_CHECK(x.is_cuda() && w_packed.is_cuda() && w_so.is_cuda(),
                "fractional_q4_linear: x, w_packed, w_so must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "fractional_q4_linear: x must be contiguous 2D [M, K]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "fractional_q4_linear: x must be bfloat16 or float16");
    TORCH_CHECK(w_packed.dtype() == at::kByte && w_packed.dim() == 4 && w_packed.is_contiguous() &&
                    w_packed.size(2) == 16 && w_packed.size(3) == 16,
                "fractional_q4_linear: w_packed must be contiguous uint8 [N_pad16/16, K/32, 16, 16]");
    TORCH_CHECK(w_so.dtype() == at::kHalf && w_so.dim() == 3 && w_so.is_contiguous() && w_so.size(2) == 2,
                "fractional_q4_linear: w_so must be contiguous float16 [K/group_size, N_pad16, 2]");
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128 || group_size == 256,
                "fractional_q4_linear: group_size must be 32, 64, 128, or 256, got ", group_size);

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N_pad16 = static_cast<int>(w_packed.size(0)) * 16;
    const int N = (n_out > 0) ? static_cast<int>(n_out) : N_pad16;
    TORCH_CHECK(K > 0 && K % group_size == 0 && w_packed.size(1) == K / 32,
                "fractional_q4_linear: K=", K, " incompatible with w_packed/group_size=", group_size);
    TORCH_CHECK(w_so.size(0) == K / group_size && w_so.size(1) == N_pad16,
                "fractional_q4_linear: w_so shape mismatch");
    TORCH_CHECK(N > 0 && N <= N_pad16, "fractional_q4_linear: invalid n_out=", N, " vs N_pad16=", N_pad16);

    at::Tensor out;
    if (out_opt.has_value() && out_opt->defined()) {
        out = *out_opt;
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                        out.size(0) == M && out.size(1) == N,
                    "fractional_q4_linear: out must be contiguous CUDA [M, N]");
        TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf,
                    "fractional_q4_linear: out must be bfloat16 or float16");
    } else {
        out = at::empty({M, N}, x.options());
    }
    if (M == 0) return out;

    const auto* wp_ptr = w_packed.data_ptr<uint8_t>();
    const auto* wso_ptr = reinterpret_cast<const half2*>(w_so.data_ptr<at::Half>());
    const int sms = cached_sm_count(dev);

    const bool use_decode = (M >= 1 && M <= 7) && (K % 128 == 0);
    float* partials_ptr = nullptr;
    int* done_ptr = nullptr;
    if (use_decode) {
        const int num_tiles = (N + 127) >> 7;
        const int64_t need_p = static_cast<int64_t>(num_tiles) * M * 128;
        if (partials_opt.has_value() && partials_opt->defined() &&
            tile_done_opt.has_value() && tile_done_opt->defined()) {
            TORCH_CHECK(partials_opt->numel() >= need_p && tile_done_opt->numel() >= num_tiles,
                        "fractional_q4_linear: provided decode scratch too small");
            partials_ptr = partials_opt->data_ptr<float>();
            done_ptr = tile_done_opt->data_ptr<int>();
        } else {
            auto& sc = device_scratch(dev);
            if (!sc.partials.defined() || sc.partials.numel() < need_p) {
                sc.partials = at::zeros({need_p}, x.options().dtype(at::kFloat));
            }
            if (!sc.tile_done.defined() || sc.tile_done.numel() < num_tiles) {
                sc.tile_done = at::zeros({num_tiles}, x.options().dtype(at::kInt));
            }
            partials_ptr = sc.partials.data_ptr<float>();
            done_ptr = sc.tile_done.data_ptr<int>();
        }
    }

    auto dispatch_types = [&](auto g_c) {
        constexpr int G = decltype(g_c)::value;
        auto dispatch_out = [&](auto in_tag) {
            using InT = typename decltype(in_tag)::type;
            const auto* x_ptr = reinterpret_cast<const InT*>(x.data_ptr());
            if (out.scalar_type() == at::kBFloat16) {
                auto* c_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
                if (use_decode) {
                    launch_fq4_decode<G, InT, __nv_bfloat16>(
                        x_ptr, wp_ptr, wso_ptr, partials_ptr, done_ptr, c_ptr, M, N, K, N_pad16, sms, stream);
                } else {
                    launch_fq4_prefill<G, InT, __nv_bfloat16>(
                        x_ptr, wp_ptr, wso_ptr, c_ptr, M, N, K, N_pad16, dev, sms, x.options(), stream);
                }
            } else {
                auto* c_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
                if (use_decode) {
                    launch_fq4_decode<G, InT, __half>(
                        x_ptr, wp_ptr, wso_ptr, partials_ptr, done_ptr, c_ptr, M, N, K, N_pad16, sms, stream);
                } else {
                    launch_fq4_prefill<G, InT, __half>(
                        x_ptr, wp_ptr, wso_ptr, c_ptr, M, N, K, N_pad16, dev, sms, x.options(), stream);
                }
            }
        };
        if (x.scalar_type() == at::kBFloat16) dispatch_out(std::type_identity<__nv_bfloat16>{});
        else dispatch_out(std::type_identity<__half>{});
    };

    switch (group_size) {
        case 32: dispatch_types(std::integral_constant<int, 32>{}); break;
        case 64: dispatch_types(std::integral_constant<int, 64>{}); break;
        case 128: dispatch_types(std::integral_constant<int, 128>{}); break;
        case 256: dispatch_types(std::integral_constant<int, 256>{}); break;
        default: TORCH_CHECK(false, "unsupported group_size=", group_size);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor fractional_q4_linear_meta(
    at::Tensor x,
    at::Tensor w_packed,
    at::Tensor /*w_so*/,
    int64_t /*group_size*/,
    int64_t n_out,
    c10::optional<at::Tensor> /*partials_opt*/,
    c10::optional<at::Tensor> /*tile_done_opt*/,
    c10::optional<at::Tensor> out_opt)
{
    if (out_opt.has_value() && out_opt->defined()) return *out_opt;
    const int64_t N = (n_out > 0) ? n_out : w_packed.size(0) * 16;
    return at::empty({x.size(0), N}, x.options());
}

}  // namespace

}  // namespace arbi::fq4

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "fractional_q4_linear(Tensor x, Tensor w_packed, Tensor w_so, "
        "int group_size=256, int n_out=-1, "
        "Tensor? partials=None, Tensor? tile_done=None, Tensor? out=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("fractional_q4_linear", &arbi::fq4::fractional_q4_linear_cuda);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("fractional_q4_linear", &arbi::fq4::fractional_q4_linear_meta);
}
