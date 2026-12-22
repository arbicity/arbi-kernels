// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// PyTorch CUDA op registrations for FP16-operand `WeightFormat` dense decode engines:
//   - torch.ops.arbi_kernels.gguf_q4_k_dense_decode
//   - torch.ops.arbi_kernels.gguf_q6_k_dense_decode
//   - torch.ops.arbi_kernels.awq_int4_dense_decode
//   - torch.ops.arbi_kernels.gptq_int4_dense_decode
//   - torch.ops.arbi_kernels.nvfp4_dense_decode
//   - torch.ops.arbi_kernels.mxfp8_dense_decode

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "dense/wf_fp16_dense_decode.cuh"
#include "format/fp4_fp8_policy.cuh"
#include "format/gguf_policy.cuh"
#include "format/int4_group_policy.cuh"

namespace arbi_kernels::dense_fp16 {
namespace {

using namespace arbi::wf;

int in_tag(const at::Tensor& a) {
    const at::ScalarType t = a.scalar_type();
    if (t == at::kFloat) return AG_IN_F32;
    if (t == at::kHalf) return AG_IN_F16;
    if (t == at::kBFloat16) return AG_IN_BF16;
    TORCH_CHECK(false, "wf_fp16_dense_decode reads float32, float16 or bfloat16 activations, not ",
                t);
}

int out_tag(const at::Tensor& c) {
    const at::ScalarType t = c.scalar_type();
    if (t == at::kHalf) return AG_OUT_F16;
    if (t == at::kBFloat16) return AG_OUT_BF16;
    if (t == at::kFloat) return AG_OUT_F32;
    TORCH_CHECK(false, "wf_fp16_dense_decode writes float16, bfloat16 or float32, not ", t);
}

struct Fp16DecodeCall {
    const void* a;
    void* c;
    int* ctr;
    int size_k, size_n, mrows, kc, splits, in_dtype, out_dtype;
    at::TensorOptions opt;
    cudaStream_t stream;
};

template <class P, int NT>
void launch_nt(const typename P::Planes& pl, const Fp16DecodeCall& k) {
    const int groups = (k.mrows + 8 * NT - 1) / (8 * NT);
    const int bands = k.size_n / AK_FP16_WF_BAND;
    at::Tensor partial;
    if (k.splits > 1) {
        partial = at::empty({static_cast<int64_t>(k.splits) * k.mrows * k.size_n},
                            k.opt.dtype(at::kFloat));
    }
    wf_fp16_dense_decode_kernel<P, NT>
        <<<dim3(bands * groups, k.splits), 32 * AK_FP16_WF_WARPS, 0, k.stream>>>(
            pl, k.a, k.c, k.splits > 1 ? partial.data_ptr<float>() : nullptr, k.ctr, k.size_k,
            k.size_n, k.kc, k.splits, k.mrows, k.size_k, k.size_n, k.in_dtype, k.out_dtype,
            groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <class P>
void launch(const typename P::Planes& pl, const Fp16DecodeCall& k) {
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

std::pair<int, int> wf_fp16_plan(int size_k, int size_n, int n_sms, int force_splits,
                                 int k_align) {
    const int blocks = size_k / k_align;
    const int bands = size_n / AK_FP16_WF_BAND;
    int sp;
    if (force_splits > 0) {
        sp = force_splits < blocks ? force_splits : blocks;
    } else {
        // Target ~2 CTAs per SM without oversubscribing wide-N matrices into 8+ splits.
        sp = (2 * n_sms + bands - 1) / bands;
        if (sp < 1) sp = 1;
        if (sp > 8) sp = 8;
        if (sp > blocks) sp = blocks;
    }
    const int kc = ((blocks + sp - 1) / sp) * k_align;
    return {kc, (size_k + kc - 1) / kc};
}

Fp16DecodeCall make_call(const char* name, const at::Tensor& X, const at::Tensor& tiles,
                         const at::Tensor& ctr, const at::Tensor& C, int64_t tile_words,
                         int64_t force_splits, int& size_k, int& size_n, int k_align = 128) {
    const int mrows = static_cast<int>(X.size(0));
    size_k = static_cast<int>(X.size(1));
    size_n = static_cast<int>(C.size(1));
    TORCH_CHECK(X.is_cuda() && X.dim() == 2 && X.is_contiguous(), name,
                ": X must be a contiguous 2D CUDA tensor");
    TORCH_CHECK(mrows >= 1 && mrows <= AK_FP16_WF_MAX_ROWS, name, ": rows must be in 1..",
                AK_FP16_WF_MAX_ROWS, "; got ", mrows);
    TORCH_CHECK(size_k % 128 == 0 && size_n % 128 == 0, name,
                ": K and N must be multiples of 128; got K=", size_k, " N=", size_n);
    TORCH_CHECK(C.is_contiguous() && C.size(0) == mrows, name,
                ": C must be contiguous [rows, N]");
    TORCH_CHECK(tiles.is_contiguous() && (reinterpret_cast<uintptr_t>(tiles.data_ptr()) & 3) == 0,
                name, ": tiles must be contiguous and 4-byte aligned");
    const int64_t want_bytes =
        static_cast<int64_t>(size_k / 16) * (size_n / 16) * tile_words * 4;
    TORCH_CHECK(static_cast<int64_t>(tiles.nbytes()) == want_bytes, name,
                ": tiles has ", tiles.nbytes(), " bytes, expected ", want_bytes);
    const int bands = size_n / AK_FP16_WF_BAND;
    TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= bands, name,
                ": ctr must be a zeroed int32 buffer of at least ", bands, " slots");
    const auto plan = wf_fp16_plan(size_k, size_n,
                                   at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                                   static_cast<int>(force_splits), k_align);
    return Fp16DecodeCall{X.data_ptr(),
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
}

void gguf_q4_k_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor d, at::Tensor dmin,
                            at::Tensor sub_scale, at::Tensor sub_min, at::Tensor ctr, at::Tensor C,
                            int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("gguf_q4_k_dense_decode", X, tiles, ctr, C,
                             GgufPolicy<Q4_K>::kTileWords, force_splits, size_k, size_n, 256);
    TORCH_CHECK(size_k % 256 == 0, "gguf_q4_k_dense_decode: K must be a multiple of 256");
    TORCH_CHECK(d.scalar_type() == at::kHalf && d.is_contiguous() &&
                    d.numel() == static_cast<int64_t>(size_k / 256) * size_n,
                "gguf_q4_k_dense_decode: d must be contiguous fp16 [K/256, N]");
    TORCH_CHECK(dmin.scalar_type() == at::kHalf && dmin.is_contiguous() &&
                    dmin.numel() == static_cast<int64_t>(size_k / 256) * size_n,
                "gguf_q4_k_dense_decode: dmin must be contiguous fp16 [K/256, N]");
    TORCH_CHECK(sub_scale.scalar_type() == at::kByte && sub_scale.is_contiguous() &&
                    sub_scale.numel() == static_cast<int64_t>(size_k / 32) * size_n,
                "gguf_q4_k_dense_decode: sub_scale must be contiguous uint8 [K/32, N]");
    TORCH_CHECK(sub_min.scalar_type() == at::kByte && sub_min.is_contiguous() &&
                    sub_min.numel() == static_cast<int64_t>(size_k / 32) * (size_n * 6 / 8),
                "gguf_q4_k_dense_decode: sub_min must be contiguous uint8 [K/32, N*6/8]");
    const GgufPlanes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                        reinterpret_cast<const __half*>(d.data_ptr()),
                        sub_scale.data_ptr<uint8_t>(),
                        reinterpret_cast<const __half*>(dmin.data_ptr()),
                        sub_min.data_ptr<uint8_t>(),
                        size_n};
    launch<GgufPolicy<Q4_K>>(pl, k);
}

void gguf_q6_k_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor d, at::Tensor sub_scale,
                            at::Tensor ctr, at::Tensor C, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("gguf_q6_k_dense_decode", X, tiles, ctr, C,
                             GgufPolicy<Q6_K>::kTileWords, force_splits, size_k, size_n, 256);
    TORCH_CHECK(size_k % 256 == 0, "gguf_q6_k_dense_decode: K must be a multiple of 256");
    TORCH_CHECK(d.scalar_type() == at::kHalf && d.is_contiguous() &&
                    d.numel() == static_cast<int64_t>(size_k / 256) * size_n,
                "gguf_q6_k_dense_decode: d must be contiguous fp16 [K/256, N]");
    TORCH_CHECK((sub_scale.scalar_type() == at::kChar || sub_scale.scalar_type() == at::kByte) &&
                    sub_scale.is_contiguous() &&
                    sub_scale.numel() == static_cast<int64_t>(size_k / 16) * size_n,
                "gguf_q6_k_dense_decode: sub_scale must be contiguous int8/uint8 [K/16, N]");
    const GgufPlanes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                        reinterpret_cast<const __half*>(d.data_ptr()),
                        reinterpret_cast<const uint8_t*>(sub_scale.data_ptr()),
                        nullptr,
                        nullptr,
                        size_n};
    launch<GgufPolicy<Q6_K>>(pl, k);
}

void awq_int4_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor scales,
                           const c10::optional<at::Tensor>& qzeros, at::Tensor ctr, at::Tensor C,
                           int64_t group_size, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("awq_int4_dense_decode", X, tiles, ctr, C,
                             AwqInt4Policy<128>::kTileWords, force_splits, size_k, size_n);
    TORCH_CHECK(group_size == 16 || group_size == 32 || group_size == 64 || group_size == 128,
                "awq_int4_dense_decode: group_size must be 16, 32, 64, or 128; got ", group_size);
    const int64_t n_groups = size_k / group_size;
    TORCH_CHECK(scales.scalar_type() == at::kHalf && scales.is_contiguous() &&
                    scales.numel() == n_groups * size_n,
                "awq_int4_dense_decode: scales must be contiguous fp16 [K/G, N]");
    const uint32_t* qz_ptr = nullptr;
    if (qzeros.has_value()) {
        TORCH_CHECK(qzeros->is_contiguous() &&
                        static_cast<int64_t>(qzeros->nbytes()) == n_groups * (size_n / 8) * 4,
                    "awq_int4_dense_decode: qzeros must be contiguous int32/uint32 [K/G, N/8]");
        qz_ptr = reinterpret_cast<const uint32_t*>(qzeros->data_ptr());
    }
    const AwqInt4Planes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                           reinterpret_cast<const __half*>(scales.data_ptr()), qz_ptr, size_n};
    if (group_size == 16) return launch<AwqInt4Policy<16>>(pl, k);
    if (group_size == 32) return launch<AwqInt4Policy<32>>(pl, k);
    if (group_size == 64) return launch<AwqInt4Policy<64>>(pl, k);
    return launch<AwqInt4Policy<128>>(pl, k);
}

void gptq_int4_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor scales,
                            const c10::optional<at::Tensor>& qzeros, at::Tensor ctr, at::Tensor C,
                            int64_t group_size, bool v1_zero, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("gptq_int4_dense_decode", X, tiles, ctr, C,
                             GptqInt4Policy<128>::kTileWords, force_splits, size_k, size_n);
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "gptq_int4_dense_decode: group_size must be 32, 64, or 128; got ", group_size);
    const int64_t n_groups = size_k / group_size;
    TORCH_CHECK(scales.scalar_type() == at::kHalf && scales.is_contiguous() &&
                    scales.numel() == n_groups * size_n,
                "gptq_int4_dense_decode: scales must be contiguous fp16 [K/G, N]");
    const uint32_t* qz_ptr = nullptr;
    if (qzeros.has_value()) {
        TORCH_CHECK(qzeros->is_contiguous() &&
                        static_cast<int64_t>(qzeros->nbytes()) == n_groups * (size_n / 8) * 4,
                    "gptq_int4_dense_decode: qzeros must be contiguous int32/uint32 [K/G, N/8]");
        qz_ptr = reinterpret_cast<const uint32_t*>(qzeros->data_ptr());
    }
    const GptqInt4Planes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                            reinterpret_cast<const __half*>(scales.data_ptr()), qz_ptr, nullptr,
                            size_n};
    if (v1_zero) {
        if (group_size == 32) return launch<GptqInt4Policy<32, true>>(pl, k);
        if (group_size == 64) return launch<GptqInt4Policy<64, true>>(pl, k);
        return launch<GptqInt4Policy<128, true>>(pl, k);
    } else {
        if (group_size == 32) return launch<GptqInt4Policy<32, false>>(pl, k);
        if (group_size == 64) return launch<GptqInt4Policy<64, false>>(pl, k);
        return launch<GptqInt4Policy<128, false>>(pl, k);
    }
}

void nvfp4_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor scales, at::Tensor global_scale,
                        at::Tensor ctr, at::Tensor C, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("nvfp4_dense_decode", X, tiles, ctr, C, NvFp4Policy::kTileWords,
                             force_splits, size_k, size_n);
    const int64_t want_sc =
        static_cast<int64_t>(size_k / 16) * (size_n / 16) * NvFp4Policy::kMetaTileBytes;
    TORCH_CHECK(scales.is_contiguous() && static_cast<int64_t>(scales.nbytes()) == want_sc,
                "nvfp4_dense_decode: scales must be contiguous [K/16, N/16, 16] uint8");
    TORCH_CHECK(global_scale.scalar_type() == at::kFloat && global_scale.is_contiguous() &&
                    global_scale.numel() >= 1,
                "nvfp4_dense_decode: global_scale must be contiguous fp32 scalar tensor");
    const NvFp4Planes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                         reinterpret_cast<const uint16_t*>(scales.data_ptr()),
                         global_scale.data_ptr<float>(), size_n / 16};
    launch<NvFp4Policy>(pl, k);
}

void mxfp8_dense_decode(at::Tensor X, at::Tensor tiles, at::Tensor scales, at::Tensor ctr,
                        at::Tensor C, int64_t force_splits) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    int size_k = 0, size_n = 0;
    const auto k = make_call("mxfp8_dense_decode", X, tiles, ctr, C, MxFp8Policy::kTileWords,
                             force_splits, size_k, size_n);
    TORCH_CHECK(scales.scalar_type() == at::kByte && scales.is_contiguous() &&
                    scales.numel() == static_cast<int64_t>(size_k / 32) * size_n,
                "mxfp8_dense_decode: scales must be contiguous uint8 [K/32, N]");
    const MxFp8Planes pl{reinterpret_cast<const uint32_t*>(tiles.data_ptr()),
                         scales.data_ptr<uint8_t>(), size_n};
    launch<MxFp8Policy>(pl, k);
}

void gguf_q4_k_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                 at::Tensor, at::Tensor, at::Tensor, int64_t) {}
void gguf_q6_k_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                 at::Tensor, int64_t) {}
void awq_int4_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor,
                                const c10::optional<at::Tensor>&, at::Tensor, at::Tensor, int64_t,
                                int64_t) {}
void gptq_int4_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor,
                                 const c10::optional<at::Tensor>&, at::Tensor, at::Tensor, int64_t,
                                 bool, int64_t) {}
void nvfp4_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                             int64_t) {}
void mxfp8_dense_decode_meta(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t) {}

}  // namespace
}  // namespace arbi_kernels::dense_fp16

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "gguf_q4_k_dense_decode(Tensor X, Tensor tiles, Tensor d, Tensor dmin, "
        "Tensor sub_scale, Tensor sub_min, Tensor(a!) ctr, Tensor(b!) C, "
        "int force_splits=0) -> ()");
    m.def(
        "gguf_q6_k_dense_decode(Tensor X, Tensor tiles, Tensor d, Tensor sub_scale, "
        "Tensor(a!) ctr, Tensor(b!) C, int force_splits=0) -> ()");
    m.def(
        "awq_int4_dense_decode(Tensor X, Tensor tiles, Tensor scales, Tensor? qzeros, "
        "Tensor(a!) ctr, Tensor(b!) C, int group_size=128, int force_splits=0) -> ()");
    m.def(
        "gptq_int4_dense_decode(Tensor X, Tensor tiles, Tensor scales, Tensor? qzeros, "
        "Tensor(a!) ctr, Tensor(b!) C, int group_size=128, bool v1_zero=True, "
        "int force_splits=0) -> ()");
    m.def(
        "nvfp4_dense_decode(Tensor X, Tensor tiles, Tensor scales, Tensor global_scale, "
        "Tensor(a!) ctr, Tensor(b!) C, int force_splits=0) -> ()");
    m.def(
        "mxfp8_dense_decode(Tensor X, Tensor tiles, Tensor scales, "
        "Tensor(a!) ctr, Tensor(b!) C, int force_splits=0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("gguf_q4_k_dense_decode", &arbi_kernels::dense_fp16::gguf_q4_k_dense_decode);
    m.impl("gguf_q6_k_dense_decode", &arbi_kernels::dense_fp16::gguf_q6_k_dense_decode);
    m.impl("awq_int4_dense_decode", &arbi_kernels::dense_fp16::awq_int4_dense_decode);
    m.impl("gptq_int4_dense_decode", &arbi_kernels::dense_fp16::gptq_int4_dense_decode);
    m.impl("nvfp4_dense_decode", &arbi_kernels::dense_fp16::nvfp4_dense_decode);
    m.impl("mxfp8_dense_decode", &arbi_kernels::dense_fp16::mxfp8_dense_decode);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("gguf_q4_k_dense_decode", &arbi_kernels::dense_fp16::gguf_q4_k_dense_decode_meta);
    m.impl("gguf_q6_k_dense_decode", &arbi_kernels::dense_fp16::gguf_q6_k_dense_decode_meta);
    m.impl("awq_int4_dense_decode", &arbi_kernels::dense_fp16::awq_int4_dense_decode_meta);
    m.impl("gptq_int4_dense_decode", &arbi_kernels::dense_fp16::gptq_int4_dense_decode_meta);
    m.impl("nvfp4_dense_decode", &arbi_kernels::dense_fp16::nvfp4_dense_decode_meta);
    m.impl("mxfp8_dense_decode", &arbi_kernels::dense_fp16::mxfp8_dense_decode_meta);
}
