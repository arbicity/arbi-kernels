// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Generalized low-batch (M = 1..64) dense tensor-core decode engine (`arbi_dense_decode`),
// parameterized on `arbi::wf::WeightFormat` (`ArbiTrellisPolicy<R, CB>`).
// Registered under `torch.ops.arbi_kernels.arbi_dense_decode`.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "dense/arbi_dense_decode.cuh"
#include "format/gguf_policy.cuh"
#include "format/trellis_policy.cuh"

namespace arbi_kernels::dense {
namespace {

using namespace arbi::wf;

int in_tag(const at::Tensor& a) {
    const at::ScalarType t = a.scalar_type();
    if (t == at::kFloat) return AG_IN_F32;
    if (t == at::kHalf) return AG_IN_F16;
    if (t == at::kBFloat16) return AG_IN_BF16;
    TORCH_CHECK(false, "arbi_dense_decode reads float32, float16 or bfloat16 activations, not ", t);
}

int out_tag(const at::Tensor& c) {
    const at::ScalarType t = c.scalar_type();
    if (t == at::kHalf) return AG_OUT_F16;
    if (t == at::kBFloat16) return AG_OUT_BF16;
    if (t == at::kFloat) return AG_OUT_F32;
    TORCH_CHECK(false, "arbi_dense_decode writes float16, bfloat16 or float32, not ", t);
}

struct DenseDecodeCall {
    const void* a;
    void* c;
    int* ctr;
    int size_k, size_n, mrows, kc, splits, in_dtype, out_dtype;
    at::TensorOptions opt;
    cudaStream_t stream;
};

template <class P, int NT>
void launch_nt(const typename P::Planes& pl, const DenseDecodeCall& k) {
    const int groups = (k.mrows + 8 * NT - 1) / (8 * NT);
    const int bands = k.size_n / AG_I8_WF_BAND;
    at::Tensor partial;
    if (k.splits > 1) {
        partial = at::empty({static_cast<int64_t>(k.splits) * k.mrows * k.size_n},
                            k.opt.dtype(at::kFloat));
    }
    ag_i8_wf_kernel<P, NT><<<dim3(bands * groups, k.splits), 32 * AG_I8_WF_WARPS, 0, k.stream>>>(
        pl, k.a, k.c, k.splits > 1 ? partial.data_ptr<float>() : nullptr, k.ctr, k.size_k,
        k.size_n, k.kc, k.splits, k.mrows, k.size_k, k.size_n, k.in_dtype, k.out_dtype, groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <class P>
void launch(const typename P::Planes& pl, const DenseDecodeCall& k) {
    const int g = (k.mrows + 7) / 8;
    if (g <= 1) {
        launch_nt<P, 1>(pl, k);
    } else if (g <= 2) {
        launch_nt<P, 2>(pl, k);
    } else if (g <= 4) {
        launch_nt<P, 4>(pl, k);
    } else {
        launch_nt<P, 8>(pl, k);
    }
}

template <class P>
void check_tiles(const at::Tensor& tiles, int size_k, int size_n) {
    const int64_t want = static_cast<int64_t>(size_n / 16) * (size_k / 16) * P::kTileWords * 4;
    TORCH_CHECK(tiles.nbytes() == static_cast<size_t>(want), "the tiles hold ", tiles.nbytes(),
                " bytes and the policy reads ", want);
}

void arbi_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor scale, at::Tensor ctr,
                       at::Tensor C, int64_t r_bits, int64_t codebook, bool dual_had,
                       int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    const int mrows = static_cast<int>(X.size(0));
    const int size_k = static_cast<int>(X.size(1));
    const int size_n = static_cast<int>(C.size(1));
    TORCH_CHECK(X.is_cuda() && X.dim() == 2 && X.is_contiguous(),
                "X must be a contiguous 2D CUDA tensor");
    TORCH_CHECK(mrows >= 1 && mrows <= AG_I8_WF_MAX_ROWS, "arbi_dense_decode takes 1..",
                AG_I8_WF_MAX_ROWS, " rows; got ", mrows);
    TORCH_CHECK(size_k % 128 == 0 && size_n % 128 == 0,
                "arbi_dense_decode needs K and N multiples of 128");
    TORCH_CHECK(C.is_contiguous() && C.size(0) == mrows,
                "C must be a contiguous (rows, N) matrix");
    TORCH_CHECK(tiles.is_contiguous() && (reinterpret_cast<uintptr_t>(tiles.data_ptr()) & 3) == 0,
                "tiles must be contiguous and 4-byte aligned");
    TORCH_CHECK(scale.scalar_type() == at::kHalf && scale.is_contiguous() &&
                    scale.numel() == size_n,
                "scale must be contiguous fp16 of length N");
    const int bands = size_n / AG_I8_WF_BAND;
    TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= bands,
                "ctr must be a zeroed int32 buffer of at least one slot per band");

    const auto plan = ag_i8_plan(size_k, size_n,
                                 at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                                 static_cast<int>(force_splits));
    const DenseDecodeCall k{X.data_ptr(),
                            C.data_ptr(),
                            ctr.data_ptr<int>(),
                            size_k,
                            size_n,
                            mrows,
                            plan.first,
                            plan.second,
                            in_tag(X),
                            out_tag(C),
                            X.options(),
                            at::cuda::getCurrentCUDAStream().stream()};

    // lut=nullptr lets ArbiTrellisPolicy<R, 3>::load_table use builtin_lut() (kArbiLloydW20LutDev).
    const ArbiTrellisPlanes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                               reinterpret_cast<const __half*>(scale.data_ptr()), nullptr,
                               dual_had, size_k};

#define AK_DENSE_DECODE_RATE(R_)                                                          \
    if (r_bits == R_) {                                                                   \
        if (codebook == kArbiCbW20LloydTb) {                                              \
            check_tiles<ArbiTrellisPolicy<R_, kArbiCbW20LloydTb>>(tiles, size_k, size_n); \
            return launch<ArbiTrellisPolicy<R_, kArbiCbW20LloydTb>>(pl, k);               \
        }                                                                                 \
        if (codebook == kArbiCbIh4) {                                                     \
            check_tiles<ArbiTrellisPolicy<R_, kArbiCbIh4>>(tiles, size_k, size_n);        \
            return launch<ArbiTrellisPolicy<R_, kArbiCbIh4>>(pl, k);                      \
        }                                                                                 \
    }
    AK_DENSE_DECODE_RATE(6)
    AK_DENSE_DECODE_RATE(7)
    AK_DENSE_DECODE_RATE(8)
    AK_DENSE_DECODE_RATE(9)
    AK_DENSE_DECODE_RATE(10)
#undef AK_DENSE_DECODE_RATE

    TORCH_CHECK(false, "arbi_dense_decode supports rates 6..10 with codebook 3 (w20lloyd-tb) or "
                       "0 (ih4); got r_bits=",
                r_bits, " codebook=", codebook);
}

void gguf_q8_0_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor d, at::Tensor ctr,
                            at::Tensor C, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    const int mrows = static_cast<int>(X.size(0));
    const int size_k = static_cast<int>(X.size(1));
    const int size_n = static_cast<int>(C.size(1));
    TORCH_CHECK(X.is_cuda() && X.dim() == 2 && X.is_contiguous(),
                "X must be a contiguous 2D CUDA tensor");
    TORCH_CHECK(mrows >= 1 && mrows <= AG_I8_WF_MAX_ROWS, "gguf_q8_0_dense_decode takes 1..",
                AG_I8_WF_MAX_ROWS, " rows; got ", mrows);
    TORCH_CHECK(size_k % 128 == 0 && size_n % 128 == 0,
                "gguf_q8_0_dense_decode needs K and N multiples of 128");
    TORCH_CHECK(C.is_contiguous() && C.size(0) == mrows,
                "C must be a contiguous (rows, N) matrix");
    TORCH_CHECK(tiles.is_contiguous() && (reinterpret_cast<uintptr_t>(tiles.data_ptr()) & 3) == 0,
                "tiles must be contiguous and 4-byte aligned");
    check_tiles<GgufPolicy<Q8_0>>(tiles, size_k, size_n);
    const int64_t want_d = static_cast<int64_t>(size_k / 32) * size_n;
    TORCH_CHECK(d.scalar_type() == at::kHalf && d.is_contiguous() && d.numel() == want_d,
                "d must be contiguous fp16 of length (K/32)*N=", want_d, "; got ", d.numel());
    const int bands = size_n / AG_I8_WF_BAND;
    TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= bands,
                "ctr must be a zeroed int32 buffer of at least one slot per band");

    const auto plan = ag_i8_plan(size_k, size_n,
                                 at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                                 static_cast<int>(force_splits));
    const DenseDecodeCall k{X.data_ptr(),
                            C.data_ptr(),
                            ctr.data_ptr<int>(),
                            size_k,
                            size_n,
                            mrows,
                            plan.first,
                            plan.second,
                            in_tag(X),
                            out_tag(C),
                            X.options(),
                            at::cuda::getCurrentCUDAStream().stream()};

    const GgufPlanes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                        reinterpret_cast<const __half*>(d.data_ptr()),
                        nullptr,
                        nullptr,
                        nullptr,
                        size_n};
    launch<GgufPolicy<Q8_0>>(pl, k);
}

void arbi_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t,
                            int64_t, bool, int64_t) {}

void gguf_q8_0_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                 int64_t) {}

}  // namespace
}  // namespace arbi_kernels::dense

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "arbi_dense_decode(Tensor X, Tensor tiles, Tensor scale, Tensor(a!) ctr, Tensor(b!) C, "
        "int r_bits, int codebook, bool dual_had, int force_splits=0) -> ()");
    m.def(
        "gguf_q8_0_dense_decode(Tensor X, Tensor tiles, Tensor d, Tensor(a!) ctr, Tensor(b!) C, "
        "int force_splits=0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("arbi_dense_decode", &arbi_kernels::dense::arbi_dense_decode);
    m.impl("gguf_q8_0_dense_decode", &arbi_kernels::dense::gguf_q8_0_dense_decode);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("arbi_dense_decode", &arbi_kernels::dense::arbi_dense_decode_meta);
    m.impl("gguf_q8_0_dense_decode", &arbi_kernels::dense::gguf_q8_0_dense_decode_meta);
}
