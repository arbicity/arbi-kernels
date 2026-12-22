// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Torch bindings for Unified `arbi::wf::WeightFormat` Fused MoE Decode & Prefill:
//   - arbi_kernels::bf16_moe_forward  (BF16 / FP16 dense MoE, T = 1..4096+)
//   - arbi_kernels::fp8_moe_forward   (FP8 E4M3FN per-tensor / per-channel / block-128x128 MoE)

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "moe/wf_moe_decode.cuh"

namespace arbi_kernels::wf_moe {

namespace {

int resolve_bias_dtype(const std::optional<at::Tensor>& bias)
{
    if (!bias.has_value()) {
        return 0;
    }
    if (bias->dtype() == at::kBFloat16) {
        return 1;
    }
    if (bias->dtype() == at::kFloat) {
        return 2;
    }
    TORCH_CHECK(bias->dtype() == at::kHalf, "wf_moe: bias must be bf16, fp16, or fp32");
    return 0;
}

int select_tt(int T, int slots, int E)
{
    if (T <= 16) {
        return 8;
    }
    const int avg_m = slots / std::max(1, E);
    if (avg_m >= 12) {
        return 32;
    }
    if (avg_m >= 4) {
        return 16;
    }
    return 8;
}

template <class P>
void launch_wf_moe_impl(
    const at::Tensor& x,
    const at::Tensor& weights,
    const at::Tensor& topk_ids,
    const at::Tensor& w13,
    WfScaleArgs w13_sc,
    const at::Tensor& w2,
    WfScaleArgs w2_sc,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<at::Tensor>& shared,
    at::Tensor& i32_scratch,
    at::Tensor* x_f16_buf,
    at::Tensor& h_mid_buf,
    at::Tensor& slot_out_buf,
    at::Tensor& out,
    int act,
    float p0,
    float p1)
{
    using Tr = WfMoeTraits<P>;
    using WeightT = typename Tr::WeightT;
    using ActT = typename Tr::ActT;

    const int T = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int top_k = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w13.size(0));
    const int inter = static_cast<int>(w2.size(2));

    TORCH_CHECK(E <= kWfMoeMaxExperts, "wf_moe: num_experts=", E, " > ", kWfMoeMaxExperts);
    TORCH_CHECK(top_k <= 32, "wf_moe: top_k=", top_k, " > 32");
    TORCH_CHECK(w13.size(1) == 2 * inter && w13.size(2) == H, "wf_moe: w13 shape mismatch");
    TORCH_CHECK(w2.size(0) == E && w2.size(1) == H, "wf_moe: w2 shape mismatch");
    TORCH_CHECK(out.size(0) == T && out.size(1) == H, "wf_moe: out shape mismatch");

    if (T == 0 || top_k == 0) {
        if (shared.has_value()) {
            out.copy_(*shared);
        } else {
            out.zero_();
        }
        return;
    }

    const int slots = T * top_k;
    const float inv_p0 = (act == kActSoftcap && p0 != 0.0f) ? (1.0f / p0) : 0.0f;
    const float inv_p1 = (act == kActSoftcap && p1 != 0.0f) ? (1.0f / p1) : 0.0f;

    const void* w13_b_ptr = w13_bias.has_value() ? w13_bias->data_ptr() : nullptr;
    const void* w2_b_ptr = w2_bias.has_value() ? w2_bias->data_ptr() : nullptr;
    const int w13_b_dt = resolve_bias_dtype(w13_bias);
    const int w2_b_dt = resolve_bias_dtype(w2_bias);
    const void* shared_ptr = nullptr;
    if (shared.has_value()) {
        TORCH_CHECK(shared->is_cuda() && shared->is_contiguous() && shared->dtype() == out.dtype() &&
                        shared->size(0) == T && shared->size(1) == H,
                    "wf_moe: shared must match out shape/dtype and be contiguous");
        shared_ptr = shared->data_ptr();
    }

    TORCH_CHECK(h_mid_buf.is_cuda() && h_mid_buf.element_size() >= 2 &&
                    static_cast<int64_t>(h_mid_buf.numel()) * h_mid_buf.element_size() >=
                        static_cast<int64_t>(slots) * inter * 2,
                "wf_moe: h_mid_buf too small");

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* w13_ptr = reinterpret_cast<const WeightT*>(w13.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const WeightT*>(w2.data_ptr());
    auto* h_ptr = reinterpret_cast<ActT*>(h_mid_buf.data_ptr());

    // -----------------------------------------------------------------------
    // Path A: T == 1 (2 launches, zero plan, zero slot_out)
    // -----------------------------------------------------------------------
    if (T == 1 && (H % 16 == 0) && (inter % 16 == 0) && (H * 2 <= 48 * 1024)) {
        const dim3 gu_grid(static_cast<unsigned>(inter / 8), static_cast<unsigned>(top_k));
        const size_t x_smem = static_cast<size_t>(H) * 2;
        if (x.dtype() == at::kBFloat16) {
            ARBI_PDL_LAUNCH(
                (wf_moe_t1_gate_up_kernel<P, true>), gu_grid, dim3(128u), x_smem, stream,
                topk_ids.data_ptr<int32_t>(), w13_ptr, w13_sc, w13_b_ptr, w13_b_dt,
                reinterpret_cast<const uint16_t*>(x.data_ptr()), h_ptr, H, inter, E, act, p0, p1,
                inv_p0, inv_p1);
        } else {
            ARBI_PDL_LAUNCH(
                (wf_moe_t1_gate_up_kernel<P, false>), gu_grid, dim3(128u), x_smem, stream,
                topk_ids.data_ptr<int32_t>(), w13_ptr, w13_sc, w13_b_ptr, w13_b_dt,
                reinterpret_cast<const uint16_t*>(x.data_ptr()), h_ptr, H, inter, E, act, p0, p1,
                inv_p0, inv_p1);
        }

        const dim3 dn_grid(static_cast<unsigned>((H + 1) / 2));
        auto launch_t1_down = [&]<typename OutT, bool HasShared>() {
            ARBI_PDL_LAUNCH(
                (wf_moe_t1_down_combine_kernel<P, OutT, HasShared>), dn_grid, dim3(64u), 0, stream,
                topk_ids.data_ptr<int32_t>(), weights.data_ptr<float>(), w2_ptr, w2_sc, w2_b_ptr,
                w2_b_dt, h_ptr, reinterpret_cast<const OutT*>(shared_ptr),
                reinterpret_cast<OutT*>(out.data_ptr()), top_k, E, inter, H);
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
    // Path B: T >= 2 (4 launches, TT in {8, 16, 32})
    // -----------------------------------------------------------------------
    TORCH_CHECK(H % Tr::kKChunk == 0 && inter % Tr::kKChunk == 0,
                "wf_moe: H=", H, " and inter=", inter, " must be multiples of ", Tr::kKChunk);
    TORCH_CHECK(H % kWfMoeRows == 0 && (2 * inter) % kWfMoeRows == 0,
                "wf_moe: H and 2*inter must be multiples of 64");

    const int tt = select_tt(T, slots, E);
    const int max_tiles = std::min(slots, E + slots / tt);
    const int64_t need_i32 = static_cast<int64_t>(3 * max_tiles + 2 * slots + 1);
    TORCH_CHECK(i32_scratch.is_cuda() && i32_scratch.dtype() == at::kInt &&
                    i32_scratch.numel() >= need_i32,
                "wf_moe: i32_scratch too small (need ", need_i32, ")");
    TORCH_CHECK(slot_out_buf.is_cuda() && slot_out_buf.element_size() >= 2 &&
                    static_cast<int64_t>(slot_out_buf.numel()) * slot_out_buf.element_size() >=
                        static_cast<int64_t>(slots) * H * 2,
                "wf_moe: slot_out_buf too small");

    int32_t* i32_ptr = i32_scratch.data_ptr<int32_t>();
    int32_t* tile_expert = i32_ptr;
    int32_t* tile_start = tile_expert + max_tiles;
    int32_t* tile_count = tile_start + max_tiles;
    int32_t* tok = tile_count + max_tiles;
    int32_t* dst = tok + slots;
    int32_t* total_tiles_ptr = dst + slots;

    const __nv_bfloat16* x_cast_src = nullptr;
    __half* x_cast_dst = nullptr;
    const ActT* x_act_ptr = nullptr;
    if constexpr (Tr::kIsFp8) {
        if (x.dtype() == at::kHalf) {
            x_act_ptr = reinterpret_cast<const __half*>(x.data_ptr());
        } else {
            TORCH_CHECK(x_f16_buf != nullptr && x_f16_buf->is_cuda() &&
                            x_f16_buf->element_size() >= 2 &&
                            static_cast<int64_t>(x_f16_buf->numel()) * x_f16_buf->element_size() >=
                                static_cast<int64_t>(T) * H * 2,
                        "wf_moe: x_f16_buf too small for BF16->FP16 cast");
            x_cast_src = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
            x_cast_dst = reinterpret_cast<__half*>(x_f16_buf->data_ptr());
            x_act_ptr = x_cast_dst;
        }
    } else {
        x_act_ptr = reinterpret_cast<const ActT*>(x.data_ptr());
    }

    auto* slot_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(slot_out_buf.data_ptr());

    auto launch_batched = [&]<int TT, int NS>() {
        constexpr int KC = Tr::kKChunk;
        constexpr size_t kSmem = static_cast<size_t>(WfStageCfg<TT, KC, NS>::smem_bytes);
        ARBI_PDL_LAUNCH(
            wf_moe_plan_kernel<TT>, dim3(1u), dim3(256u), 0, stream, topk_ids.data_ptr<int32_t>(),
            slots, top_k, E, tile_expert, tile_start, tile_count, tok, dst, total_tiles_ptr,
            x_cast_src, x_cast_dst, T, H);

        const unsigned gu_grid_x = static_cast<unsigned>(max_tiles * ((2 * inter) / kWfMoeRows));
        ARBI_PDL_LAUNCH(
            (wf_moe_gate_up_kernel<P, TT, KC, NS>), dim3(gu_grid_x), dim3(kWfMoeThreads), kSmem,
            stream, tile_expert, tile_start, tile_count, tok, total_tiles_ptr, w13_ptr, w13_sc,
            w13_b_ptr, w13_b_dt, x_act_ptr, h_ptr, H, inter, act, p0, p1, inv_p0, inv_p1);

        const unsigned dn_grid_x = static_cast<unsigned>(max_tiles * (H / kWfMoeRows));
        ARBI_PDL_LAUNCH(
            (wf_moe_down_kernel<P, TT, KC, NS>), dim3(dn_grid_x), dim3(kWfMoeThreads), kSmem,
            stream, tile_expert, tile_start, tile_count, dst, total_tiles_ptr, w2_ptr, w2_sc,
            w2_b_ptr, w2_b_dt, h_ptr, slot_bf16_ptr, inter, H);
    };

    if (tt == 32) {
        if constexpr (Tr::kIsFp8) {
            launch_batched.template operator()<32, 2>();
        } else {
            launch_batched.template operator()<32, 3>();
        }
    } else if (tt == 16) {
        launch_batched.template operator()<16, 3>();
    } else {
        launch_batched.template operator()<8, 3>();
    }

    const dim3 comb_grid(static_cast<unsigned>((H + 127) / 128), static_cast<unsigned>(T));
    auto launch_comb = [&]<typename OutT, bool HasShared>() {
        ARBI_PDL_LAUNCH(
            (wf_moe_vec_combine_kernel<OutT, HasShared>), comb_grid, dim3(32u), 0, stream,
            slot_bf16_ptr, topk_ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
            reinterpret_cast<const OutT*>(shared_ptr), reinterpret_cast<OutT*>(out.data_ptr()),
            top_k, E, H);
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

WfScaleArgs make_fp8_scale_args(
    const at::Tensor& sc, int scale_mode, int N, int K, int block_n, int block_k)
{
    WfScaleArgs a{};
    a.ptr = sc.data_ptr<float>();
    a.exp_stride = (sc.dim() >= 2) ? static_cast<size_t>(sc.stride(0)) : 1u;
    if (scale_mode == 2) {
        a.block_n = block_n;
        a.block_k = block_k;
        a.ld_scale = (K + block_k - 1) / block_k;
        TORCH_CHECK(sc.dim() == 3 && sc.size(1) == (N + block_n - 1) / block_n &&
                        sc.size(2) == a.ld_scale,
                    "fp8_moe_forward: block scale shape mismatch");
    } else {
        a.block_n = 0;
        a.block_k = 0;
        a.ld_scale = 0;
    }
    return a;
}

}  // namespace

void bf16_moe_forward(
    const at::Tensor& x,
    const at::Tensor& weights,
    const at::Tensor& topk_ids,
    const at::Tensor& w13,
    const at::Tensor& w2,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<at::Tensor>& shared,
    at::Tensor& i32_scratch,
    at::Tensor& h_mid_buf,
    at::Tensor& slot_out_buf,
    at::Tensor& out,
    int64_t act,
    double p0,
    double p1)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2,
                "bf16_moe_forward: x must be 2D contiguous CUDA");
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dtype() == at::kFloat,
                "bf16_moe_forward: weights must be float32 contiguous CUDA");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == at::kInt,
                "bf16_moe_forward: topk_ids must be int32 contiguous CUDA");
    TORCH_CHECK(w13.is_cuda() && w13.is_contiguous() && w2.is_cuda() && w2.is_contiguous(),
                "bf16_moe_forward: weights must be contiguous CUDA");
    TORCH_CHECK(w13.dtype() == w2.dtype() && x.dtype() == w13.dtype(),
                "bf16_moe_forward: x, w13, w2 dtypes must match (bf16 or fp16)");

    WfScaleArgs empty_sc{};
    if (w13.dtype() == at::kBFloat16) {
        launch_wf_moe_impl<arbi::wf::Bf16Policy>(
            x, weights, topk_ids, w13, empty_sc, w2, empty_sc, w13_bias, w2_bias, shared,
            i32_scratch, nullptr, h_mid_buf, slot_out_buf, out, static_cast<int>(act),
            static_cast<float>(p0), static_cast<float>(p1));
    } else {
        TORCH_CHECK(w13.dtype() == at::kHalf, "bf16_moe_forward: expected bf16 or fp16 weights");
        launch_wf_moe_impl<arbi::wf::Fp16Policy>(
            x, weights, topk_ids, w13, empty_sc, w2, empty_sc, w13_bias, w2_bias, shared,
            i32_scratch, nullptr, h_mid_buf, slot_out_buf, out, static_cast<int>(act),
            static_cast<float>(p0), static_cast<float>(p1));
    }
}

void fp8_moe_forward(
    const at::Tensor& x,
    const at::Tensor& weights,
    const at::Tensor& topk_ids,
    const at::Tensor& w13,
    const at::Tensor& w13_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<at::Tensor>& shared,
    at::Tensor& i32_scratch,
    at::Tensor& x_f16_buf,
    at::Tensor& h_mid_buf,
    at::Tensor& slot_out_buf,
    at::Tensor& out,
    int64_t block_n,
    int64_t block_k,
    int64_t act,
    double p0,
    double p1)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                    (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
                "fp8_moe_forward: x must be 2D contiguous bf16/fp16 CUDA");
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dtype() == at::kFloat,
                "fp8_moe_forward: weights must be float32 contiguous CUDA");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == at::kInt,
                "fp8_moe_forward: topk_ids must be int32 contiguous CUDA");
    TORCH_CHECK(w13.is_cuda() && w13.is_contiguous() && w13.element_size() == 1 &&
                    w2.is_cuda() && w2.is_contiguous() && w2.element_size() == 1,
                "fp8_moe_forward: w13/w2 must be 1-byte FP8 E4M3FN contiguous CUDA");
    TORCH_CHECK(w13_scale.is_cuda() && w13_scale.is_contiguous() && w13_scale.dtype() == at::kFloat &&
                    w2_scale.is_cuda() && w2_scale.is_contiguous() && w2_scale.dtype() == at::kFloat,
                "fp8_moe_forward: w13_scale/w2_scale must be float32 contiguous CUDA");

    const int H = static_cast<int>(x.size(1));
    const int inter = static_cast<int>(w2.size(2));
    const int bn = static_cast<int>(block_n);
    const int bk = static_cast<int>(block_k);

    int scale_mode = 0;
    if (bn > 0 && bk > 0) {
        TORCH_CHECK(bk % 128 == 0, "fp8_moe_forward: block_k must be a multiple of 128");
        scale_mode = 2;
    } else if (w13_scale.dim() == 2 && w13_scale.size(1) == 2 * inter) {
        scale_mode = 1;
    } else {
        scale_mode = 0;
    }

    WfScaleArgs s13 = make_fp8_scale_args(w13_scale, scale_mode, 2 * inter, H, bn, bk);
    WfScaleArgs s2 = make_fp8_scale_args(w2_scale, scale_mode, H, inter, bn, bk);

    if (scale_mode == 0) {
        launch_wf_moe_impl<arbi::wf::Fp8Policy<0>>(
            x, weights, topk_ids, w13, s13, w2, s2, w13_bias, w2_bias, shared, i32_scratch,
            &x_f16_buf, h_mid_buf, slot_out_buf, out, static_cast<int>(act),
            static_cast<float>(p0), static_cast<float>(p1));
    } else if (scale_mode == 1) {
        launch_wf_moe_impl<arbi::wf::Fp8Policy<1>>(
            x, weights, topk_ids, w13, s13, w2, s2, w13_bias, w2_bias, shared, i32_scratch,
            &x_f16_buf, h_mid_buf, slot_out_buf, out, static_cast<int>(act),
            static_cast<float>(p0), static_cast<float>(p1));
    } else {
        launch_wf_moe_impl<arbi::wf::Fp8Policy<2>>(
            x, weights, topk_ids, w13, s13, w2, s2, w13_bias, w2_bias, shared, i32_scratch,
            &x_f16_buf, h_mid_buf, slot_out_buf, out, static_cast<int>(act),
            static_cast<float>(p0), static_cast<float>(p1));
    }
}

}  // namespace arbi_kernels::wf_moe

void bf16_moe_forward_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, double, double) {}

void fp8_moe_forward_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, double, double) {}

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "bf16_moe_forward(Tensor x, Tensor weights, Tensor topk_ids, Tensor w13, Tensor w2, "
        "Tensor? w13_bias, Tensor? w2_bias, Tensor? shared, "
        "Tensor(a!) i32_scratch, Tensor(b!) h_mid_buf, Tensor(c!) slot_out_buf, "
        "Tensor(d!) out, int act=0, float p0=0.0, float p1=0.0) -> ()");
    m.def(
        "fp8_moe_forward(Tensor x, Tensor weights, Tensor topk_ids, Tensor w13, Tensor w13_scale, "
        "Tensor w2, Tensor w2_scale, Tensor? w13_bias, Tensor? w2_bias, Tensor? shared, "
        "Tensor(a!) i32_scratch, Tensor(b!) x_f16_buf, Tensor(c!) h_mid_buf, "
        "Tensor(d!) slot_out_buf, Tensor(e!) out, "
        "int block_n=0, int block_k=0, int act=0, float p0=0.0, float p1=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("bf16_moe_forward", &arbi_kernels::wf_moe::bf16_moe_forward);
    m.impl("fp8_moe_forward", &arbi_kernels::wf_moe::fp8_moe_forward);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("bf16_moe_forward", &bf16_moe_forward_meta);
    m.impl("fp8_moe_forward", &fp8_moe_forward_meta);
}
