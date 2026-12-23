// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// PyTorch CUDA op for Blackwell Zero-Barrier Register-Pipelined W4A16 NVFP4
// MoE Decode & Small-Batch Verify (`torch.ops.arbi_streamk_nvfp4.w4a16_moe_decode`).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>

#include "moe/nvfp4/_streamk_nvfp4_w4a16_moe_decode.cuh"

namespace arbi_streamk_nvfp4 {

namespace {
struct W4A16SharedWorkspace {
    at::Tensor sh_h;
    at::Tensor sh_gate_val;
    at::Tensor sh_out;
};

W4A16SharedWorkspace& get_shared_ws(int device, int T, int sh_inter, int H) {
    static std::mutex mtx;
    static std::map<int, W4A16SharedWorkspace> cache;
    std::lock_guard<std::mutex> lock(mtx);
    W4A16SharedWorkspace& ws = cache[device];
    const int64_t need_h = static_cast<int64_t>(T) * sh_inter;
    if (!ws.sh_h.defined() || ws.sh_h.numel() < need_h) {
        ws.sh_h = at::empty({std::max<int64_t>(need_h, 16 * 4096)},
                            at::TensorOptions().device(at::kCUDA, device).dtype(at::kHalf));
    }
    if (!ws.sh_gate_val.defined() || ws.sh_gate_val.numel() < T) {
        ws.sh_gate_val = at::empty({std::max<int64_t>(T, 64)},
                                   at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat));
    }
    const int64_t need_out = static_cast<int64_t>(T) * H;
    if (!ws.sh_out.defined() || ws.sh_out.numel() < need_out) {
        ws.sh_out = at::empty({std::max<int64_t>(need_out, 16 * 8192)},
                              at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16));
    }
    return ws;
}

W4A16SharedParams build_shared_params(
    int device,
    int T,
    int H,
    bool non_gated,
    const std::optional<at::Tensor>& sh_w13_code,
    const std::optional<at::Tensor>& sh_w13_scale,
    const std::optional<at::Tensor>& sh_w13_gs,
    const std::optional<at::Tensor>& sh_w2_code,
    const std::optional<at::Tensor>& sh_w2_scale,
    const std::optional<at::Tensor>& sh_w2_gs,
    const std::optional<at::Tensor>& sh_gate_weight)
{
    W4A16SharedParams sh = {};
    if (!(sh_w13_code.has_value() && sh_w2_code.has_value())) {
        return sh;
    }
    const bool is_f16 = (sh_w13_code->dtype() == at::kHalf && sh_w2_code->dtype() == at::kHalf);
    const bool is_fp8 = (sh_w13_code->dtype() == at::kFloat8_e4m3fn &&
                         sh_w2_code->dtype() == at::kFloat8_e4m3fn);
    if (is_f16) {
        sh.sh_fmt = kShFmtF16;
        TORCH_CHECK(sh_w13_code->is_cuda() && sh_w13_code->is_contiguous() &&
                        sh_w2_code->is_cuda() && sh_w2_code->is_contiguous(),
                    "w4a16_moe_decode: FP16 fused shared weights must be contiguous CUDA");
        sh.sh_inter = static_cast<int>(sh_w2_code->size(-1));
        TORCH_CHECK(sh.sh_inter > 0 && (sh.sh_inter % 128) == 0,
                    "w4a16_moe_decode: sh_inter must be a multiple of 128");
        sh.w13_code = reinterpret_cast<const uint8_t*>(sh_w13_code->data_ptr<at::Half>());
        sh.w2_code = reinterpret_cast<const uint8_t*>(sh_w2_code->data_ptr<at::Half>());
        sh.w13_groups = 1;
        sh.w2_groups = 1;
    } else if (is_fp8) {
        sh.sh_fmt = kShFmtFp8;
        TORCH_CHECK(sh_w13_code->is_cuda() && sh_w13_code->is_contiguous() &&
                        sh_w2_code->is_cuda() && sh_w2_code->is_contiguous(),
                    "w4a16_moe_decode: FP8 fused shared weights must be contiguous CUDA");
        sh.sh_inter = static_cast<int>(sh_w2_code->size(-1));
        TORCH_CHECK(sh.sh_inter > 0 && (sh.sh_inter % 128) == 0,
                    "w4a16_moe_decode: sh_inter must be a multiple of 128");
        const int sh_w13_rows = non_gated ? sh.sh_inter : (2 * sh.sh_inter);
        TORCH_CHECK(sh_w13_code->size(-2) == sh_w13_rows && sh_w13_code->size(-1) == H &&
                        sh_w2_code->size(-2) == H,
                    "w4a16_moe_decode: FP8 fused shared weights shape mismatch");
        sh.w13_code = reinterpret_cast<const uint8_t*>(sh_w13_code->data_ptr());
        sh.w2_code = reinterpret_cast<const uint8_t*>(sh_w2_code->data_ptr());
        if (sh_w13_scale.has_value()) {
            TORCH_CHECK(sh_w13_scale->is_cuda() && sh_w13_scale->is_contiguous() &&
                            sh_w13_scale->dtype() == at::kFloat,
                        "w4a16_moe_decode: FP8 sh_w13_scale must be contiguous fp32");
            sh.w13_fp8_scale = sh_w13_scale->data_ptr<float>();
            if (sh_w13_scale->numel() == sh_w13_rows) {
                sh.w13_fp8_k_blocks = 1;
            } else {
                TORCH_CHECK(sh_w13_scale->dim() == 2 && sh_w13_scale->size(0) == sh_w13_rows &&
                                sh_w13_scale->size(1) == (H / 128),
                            "w4a16_moe_decode: FP8 sh_w13_scale must be [rows] or [rows, H/128]");
                sh.w13_fp8_k_blocks = H / 128;
            }
        }
        if (sh_w2_scale.has_value()) {
            TORCH_CHECK(sh_w2_scale->is_cuda() && sh_w2_scale->is_contiguous() &&
                            sh_w2_scale->dtype() == at::kFloat,
                        "w4a16_moe_decode: FP8 sh_w2_scale must be contiguous fp32");
            sh.w2_fp8_scale = sh_w2_scale->data_ptr<float>();
            if (sh_w2_scale->numel() == H) {
                sh.w2_fp8_k_blocks = 1;
            } else {
                TORCH_CHECK(sh_w2_scale->dim() == 2 && sh_w2_scale->size(0) == H &&
                                sh_w2_scale->size(1) == (sh.sh_inter / 128),
                            "w4a16_moe_decode: FP8 sh_w2_scale must be [H] or [H, sh_inter/128]");
                sh.w2_fp8_k_blocks = sh.sh_inter / 128;
            }
        }
        sh.w13_gs = sh_w13_gs.has_value() ? sh_w13_gs->data_ptr<float>() : nullptr;
        sh.w13_groups = sh_w13_gs.has_value() ? static_cast<int>(sh_w13_gs->numel()) : 1;
        sh.w2_gs = sh_w2_gs.has_value() ? sh_w2_gs->data_ptr<float>() : nullptr;
        sh.w2_groups = sh_w2_gs.has_value() ? static_cast<int>(sh_w2_gs->numel()) : 1;
    } else {
        sh.sh_fmt = kShFmtFp4;
        TORCH_CHECK(sh_w13_scale.has_value() && sh_w2_scale.has_value(),
                    "w4a16_moe_decode: fused shared expert requires scale tensors");
        sh.sh_inter = static_cast<int>(sh_w2_code->size(-1) * 2);
        TORCH_CHECK(sh.sh_inter > 0 && (sh.sh_inter % 128) == 0,
                    "w4a16_moe_decode: sh_inter must be a multiple of 128");
        sh.w13_code = sh_w13_code->data_ptr<uint8_t>();
        sh.w13_scale = sh_w13_scale->data_ptr<uint8_t>();
        sh.w13_gs = sh_w13_gs.has_value() ? sh_w13_gs->data_ptr<float>() : nullptr;
        sh.w13_groups = sh_w13_gs.has_value() ? static_cast<int>(sh_w13_gs->numel()) : 1;
        sh.w2_code = sh_w2_code->data_ptr<uint8_t>();
        sh.w2_scale = sh_w2_scale->data_ptr<uint8_t>();
        sh.w2_gs = sh_w2_gs.has_value() ? sh_w2_gs->data_ptr<float>() : nullptr;
        sh.w2_groups = sh_w2_gs.has_value() ? static_cast<int>(sh_w2_gs->numel()) : 1;
    }
    if (sh_gate_weight.has_value()) {
        TORCH_CHECK(sh_gate_weight->is_contiguous() && sh_gate_weight->numel() == H &&
                        (sh_gate_weight->dtype() == at::kBFloat16 ||
                         sh_gate_weight->dtype() == at::kHalf),
                    "w4a16_moe_decode: sh_gate_weight must be contiguous bf16/fp16 [H]");
        sh.gate_w = sh_gate_weight->data_ptr();
        sh.gate_bf16 = (sh_gate_weight->dtype() == at::kBFloat16);
    }
    W4A16SharedWorkspace& sws = get_shared_ws(device, T, sh.sh_inter, H);
    sh.sh_h = reinterpret_cast<__half*>(sws.sh_h.data_ptr<at::Half>());
    sh.sh_gate_val = sws.sh_gate_val.data_ptr<float>();
    sh.sh_out = reinterpret_cast<__nv_bfloat16*>(sws.sh_out.data_ptr<at::BFloat16>());
    return sh;
}
}  // namespace

void w4a16_moe_decode(
    const at::Tensor& x,
    const at::Tensor& weights,
    const at::Tensor& topk_ids,
    const at::Tensor& w13_code,
    const at::Tensor& w13_scale,
    const std::optional<at::Tensor>& w13_gs,
    const at::Tensor& w2_code,
    const at::Tensor& w2_scale,
    const std::optional<at::Tensor>& w2_gs,
    const std::optional<at::Tensor>& shared,
    at::Tensor& i32_scratch,
    at::Tensor& x_f16_buf,
    at::Tensor& h_mid_buf,
    at::Tensor& slot_out_buf,
    at::Tensor& tickets,
    at::Tensor& out,
    int64_t act,
    double p0,
    double p1,
    int64_t fmt,
    const std::optional<at::Tensor>& sh_w13_code,
    const std::optional<at::Tensor>& sh_w13_scale,
    const std::optional<at::Tensor>& sh_w13_gs,
    const std::optional<at::Tensor>& sh_w2_code,
    const std::optional<at::Tensor>& sh_w2_scale,
    const std::optional<at::Tensor>& sh_w2_gs,
    const std::optional<at::Tensor>& sh_gate_weight)
{
    TORCH_CHECK(fmt == 0 || fmt == 1, "w4a16_moe_decode: fmt must be 0 (NVFP4) or 1 (MXFP4)");
    const bool is_mx = (fmt == 1);
    const bool non_gated = (act == kActClampedRelu2);
    const int scale_block_k = is_mx ? 32 : 16;
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                    (x.dtype() == at::kBFloat16 || x.dtype() == at::kHalf),
                "w4a16_moe_decode: x must be contiguous CUDA bf16/fp16 [T, H]");
    const int T = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    TORCH_CHECK(H > 0 && (H % 128) == 0, "w4a16_moe_decode: H must be a multiple of 128, got ", H);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == at::kInt &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == T,
                "w4a16_moe_decode: topk_ids must be contiguous CUDA int32 [T, top_k]");
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dtype() == at::kFloat &&
                    weights.sizes() == topk_ids.sizes(),
                "w4a16_moe_decode: weights must be contiguous CUDA fp32 [T, top_k]");
    TORCH_CHECK(w13_code.is_cuda() && w13_code.is_contiguous() && w13_code.dtype() == at::kByte &&
                    w13_code.dim() == 3,
                "w4a16_moe_decode: w13_code must be contiguous CUDA uint8 [E, (2*)I, H/2]");
    const int E = static_cast<int>(w13_code.size(0));
    const int inter = static_cast<int>(w2_code.size(2) * 2);
    const int w13_rows = non_gated ? inter : (2 * inter);
    TORCH_CHECK(E >= 1 && E <= kW4A16MaxExperts,
                "w4a16_moe_decode: n_experts must be in 1..", kW4A16MaxExperts);
    TORCH_CHECK(inter > 0 && (inter % 128) == 0,
                "w4a16_moe_decode: intermediate must be a multiple of 128");
    TORCH_CHECK(w13_code.size(1) == w13_rows && w13_code.size(2) == H / 2,
                "w4a16_moe_decode: w13_code shape mismatch");
    TORCH_CHECK(w13_scale.is_cuda() && w13_scale.is_contiguous() &&
                    w13_scale.dtype() == at::kByte && w13_scale.size(0) == E &&
                    w13_scale.size(1) == w13_rows && w13_scale.size(2) == H / scale_block_k,
                "w4a16_moe_decode: w13_scale shape mismatch");
    TORCH_CHECK(w2_code.is_cuda() && w2_code.is_contiguous() && w2_code.dtype() == at::kByte &&
                    w2_code.size(0) == E && w2_code.size(1) == H && w2_code.size(2) == inter / 2,
                "w4a16_moe_decode: w2_code shape mismatch");
    TORCH_CHECK(w2_scale.is_cuda() && w2_scale.is_contiguous() && w2_scale.dtype() == at::kByte &&
                    w2_scale.size(0) == E && w2_scale.size(1) == H &&
                    w2_scale.size(2) == inter / scale_block_k,
                "w4a16_moe_decode: w2_scale shape mismatch");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.sizes() == x.sizes() &&
                    (out.dtype() == at::kBFloat16 || out.dtype() == at::kHalf ||
                     out.dtype() == at::kFloat),
                "w4a16_moe_decode: out must be contiguous CUDA bf16/fp16/fp32 [T, H]");

    const void* shared_ptr = nullptr;
    if (shared.has_value()) {
        TORCH_CHECK(shared->is_cuda() && shared->is_contiguous() &&
                        shared->scalar_type() == out.scalar_type() &&
                        shared->sizes() == out.sizes(),
                    "w4a16_moe_decode: shared must match out shape, dtype, and contiguity");
        shared_ptr = shared->data_ptr();
    }

    const float* w13_gs_ptr = nullptr;
    int w13_groups = 1;
    if (w13_gs.has_value()) {
        TORCH_CHECK(w13_gs->is_cuda() && w13_gs->is_contiguous() && w13_gs->dtype() == at::kFloat);
        w13_gs_ptr = w13_gs->data_ptr<float>();
        w13_groups = static_cast<int>(w13_gs->size(1));
    }
    const float* w2_gs_ptr = nullptr;
    int w2_groups = 1;
    if (w2_gs.has_value()) {
        TORCH_CHECK(w2_gs->is_cuda() && w2_gs->is_contiguous() && w2_gs->dtype() == at::kFloat);
        w2_gs_ptr = w2_gs->data_ptr<float>();
        w2_groups = static_cast<int>(w2_gs->size(1));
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
    const float inv_p0 =
        ((act == kActSoftcap || act == kActClampedRelu2) && p0f != 0.0f) ? (1.0f / p0f) : 0.0f;
    const float inv_p1 = (act == kActSoftcap && p1f != 0.0f) ? (1.0f / p1f) : 0.0f;

    TORCH_CHECK(h_mid_buf.is_cuda() && h_mid_buf.dtype() == at::kHalf &&
                    h_mid_buf.numel() >= static_cast<int64_t>(slots) * inter,
                "w4a16_moe_decode: h_mid_buf too small");

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto* h_ptr = reinterpret_cast<__half*>(h_mid_buf.data_ptr<at::Half>());

    // -----------------------------------------------------------------------
    // Path A: T <= 2 (2 PDL-chained launches, zero plan, zero slot_out/tickets,
    //         optional fused shared_expert + shared_gate in registers!)
    // -----------------------------------------------------------------------
    const bool has_fused_sh = sh_w13_code.has_value() && sh_w2_code.has_value();
    const W4A16SharedParams sh = build_shared_params(
        x.get_device(), T, H, non_gated, sh_w13_code, sh_w13_scale, sh_w13_gs, sh_w2_code,
        sh_w2_scale, sh_w2_gs, sh_gate_weight);
    if (T <= 2) {
        const int routed_ctas_per_e = inter / 4;
        const int routed_ctas = top_k * routed_ctas_per_e;
        const int sh_ctas = has_fused_sh ? (sh.sh_inter / 4) : 0;
        const dim3 gu_grid(static_cast<unsigned>(sh_ctas + routed_ctas),
                           static_cast<unsigned>(T));
        const size_t gu_smem = static_cast<size_t>(H) * sizeof(__half);
        auto launch_t1_gu = [&]<bool IsBf16, bool IsMx, bool NonGated>() {
            ARBI_PDL_LAUNCH(
                (w4a16_moe_t1_gate_up_kernel<IsBf16, IsMx, NonGated>), gu_grid, dim3(128u),
                gu_smem, stream, topk_ids.data_ptr<int32_t>(), w13_code.data_ptr<uint8_t>(),
                w13_scale.data_ptr<uint8_t>(), w13_gs_ptr, w13_groups,
                reinterpret_cast<const uint16_t*>(x.data_ptr()), h_ptr, H, inter, top_k, E,
                static_cast<int>(act), p0f, p1f, inv_p0, inv_p1, sh, sh_ctas, routed_ctas_per_e);
        };
        auto dispatch_t1_gu = [&]<bool IsBf16>() {
            if (is_mx) {
                if (non_gated) {
                    launch_t1_gu.template operator()<IsBf16, true, true>();
                } else {
                    launch_t1_gu.template operator()<IsBf16, true, false>();
                }
            } else {
                if (non_gated) {
                    launch_t1_gu.template operator()<IsBf16, false, true>();
                } else {
                    launch_t1_gu.template operator()<IsBf16, false, false>();
                }
            }
        };
        if (x.dtype() == at::kBFloat16) {
            dispatch_t1_gu.template operator()<true>();
        } else {
            dispatch_t1_gu.template operator()<false>();
        }

        const bool use_half_warp = (inter < 1024);
        const bool use_ks8 = use_half_warp && (top_k >= 4);
        const bool use_ks8_2ch = use_ks8 && (T == 1) && ((H & 1) == 0);
        const bool fast_f16_acc = (act == kActSoftcap || act == kActSilu);
        const int total_ch = T * H;
        const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int dn_ctas;
        if (use_ks8_2ch) {
            dn_ctas = H >> 1;
        } else if (use_ks8) {
            const int min_ctas = (total_ch + 3) / 4;  // kMaxCh = 4 per CTA
            if (T == 1 && 4 * sm_count >= min_ctas) {
                dn_ctas = std::min(total_ch, 4 * sm_count);
            } else if (T == 1) {
                const int waves = (min_ctas + sm_count - 1) / sm_count;
                dn_ctas = std::min(total_ch, waves * sm_count);
            } else {
                dn_ctas = min_ctas;
            }
        } else {
            const int ch_per_cta = use_half_warp ? 8 : 4;
            const int needed_ctas = (total_ch + ch_per_cta - 1) / ch_per_cta;
            if (needed_ctas <= sm_count) {
                dn_ctas = std::min(total_ch, sm_count);
            } else {
                const int mult = std::min(6, (needed_ctas + sm_count - 1) / sm_count);
                dn_ctas = std::min(total_ch, mult * sm_count);
            }
        }
        const dim3 dn_grid(static_cast<unsigned>(dn_ctas));
        auto launch_t1_down = [&]<typename OutT, bool HalfWarp, bool HasShared, bool FastF16,
                                  bool IsMx>() {
            if constexpr (HalfWarp) {
                if (use_ks8_2ch) {
                    ARBI_PDL_LAUNCH(
                        (w4a16_moe_t1_down_combine_ks8_kernel<OutT, HasShared, FastF16, IsMx, 2,
                                                              true>),
                        dn_grid, dim3(128u), 0, stream, topk_ids.data_ptr<int32_t>(),
                        weights.data_ptr<float>(), w2_code.data_ptr<uint8_t>(),
                        w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups, h_ptr,
                        reinterpret_cast<const OutT*>(shared_ptr),
                        reinterpret_cast<OutT*>(out.data_ptr()), top_k, E, inter, H, T, sh);
                    return;
                }
                if (use_ks8) {
                    ARBI_PDL_LAUNCH(
                        (w4a16_moe_t1_down_combine_ks8_kernel<OutT, HasShared, FastF16, IsMx, 4,
                                                              false>),
                        dn_grid, dim3(128u), 0, stream, topk_ids.data_ptr<int32_t>(),
                        weights.data_ptr<float>(), w2_code.data_ptr<uint8_t>(),
                        w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups, h_ptr,
                        reinterpret_cast<const OutT*>(shared_ptr),
                        reinterpret_cast<OutT*>(out.data_ptr()), top_k, E, inter, H, T, sh);
                    return;
                }
            }
            ARBI_PDL_LAUNCH(
                (w4a16_moe_t1_down_combine_kernel<OutT, HalfWarp, HasShared, FastF16, IsMx>),
                dn_grid, dim3(128u), 0, stream, topk_ids.data_ptr<int32_t>(),
                weights.data_ptr<float>(), w2_code.data_ptr<uint8_t>(),
                w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups, h_ptr,
                reinterpret_cast<const OutT*>(shared_ptr),
                reinterpret_cast<OutT*>(out.data_ptr()), top_k, E, inter, H, T, sh);
        };
        auto dispatch_t1_down_mx = [&]<typename OutT, bool IsMx>() {
            if (use_half_warp) {
                if (shared_ptr != nullptr) {
                    if (fast_f16_acc) {
                        launch_t1_down.template operator()<OutT, true, true, true, IsMx>();
                    } else {
                        launch_t1_down.template operator()<OutT, true, true, false, IsMx>();
                    }
                } else {
                    if (fast_f16_acc) {
                        launch_t1_down.template operator()<OutT, true, false, true, IsMx>();
                    } else {
                        launch_t1_down.template operator()<OutT, true, false, false, IsMx>();
                    }
                }
            } else {
                if (shared_ptr != nullptr) {
                    if (fast_f16_acc) {
                        launch_t1_down.template operator()<OutT, false, true, true, IsMx>();
                    } else {
                        launch_t1_down.template operator()<OutT, false, true, false, IsMx>();
                    }
                } else {
                    if (fast_f16_acc) {
                        launch_t1_down.template operator()<OutT, false, false, true, IsMx>();
                    } else {
                        launch_t1_down.template operator()<OutT, false, false, false, IsMx>();
                    }
                }
            }
        };
        auto dispatch_t1_down = [&]<typename OutT>() {
            if (is_mx) {
                dispatch_t1_down_mx.template operator()<OutT, true>();
            } else {
                dispatch_t1_down_mx.template operator()<OutT, false>();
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
    // Path B: T >= 2 (3 PDL-chained launches, zero-barrier register-pipelined)
    // -----------------------------------------------------------------------
    const int max_tiles = std::min(slots, E + slots / kW4A16TT);
    const int64_t need_i32 = static_cast<int64_t>(3 * max_tiles + 2 * slots + 1);
    TORCH_CHECK(i32_scratch.is_cuda() && i32_scratch.dtype() == at::kInt &&
                    i32_scratch.numel() >= need_i32,
                "w4a16_moe_decode: i32_scratch too small");
    TORCH_CHECK(slot_out_buf.is_cuda() && slot_out_buf.dtype() == at::kFloat &&
                    slot_out_buf.numel() >= static_cast<int64_t>(slots) * H,
                "w4a16_moe_decode: slot_out_buf too small");
    TORCH_CHECK(tickets.is_cuda() && tickets.dtype() == at::kInt && tickets.numel() >= (H / 64),
                "w4a16_moe_decode: tickets too small");

    int32_t* i32_ptr = i32_scratch.data_ptr<int32_t>();
    int32_t* tile_expert = i32_ptr;
    int32_t* tile_start = tile_expert + max_tiles;
    int32_t* tile_count = tile_start + max_tiles;
    int32_t* tok = tile_count + max_tiles;
    int32_t* dst = tok + slots;
    int32_t* total_tiles_ptr = dst + slots;

    const __half* x_f16_ptr = nullptr;
    __half* x_f16_dst = nullptr;
    const __nv_bfloat16* x_bf16_src = nullptr;
    int x_pairs = 0;
    if (x.dtype() == at::kBFloat16) {
        TORCH_CHECK(x_f16_buf.is_cuda() && x_f16_buf.dtype() == at::kHalf &&
                        x_f16_buf.numel() >= static_cast<int64_t>(T) * H,
                    "w4a16_moe_decode: x_f16_buf too small");
        x_f16_dst = reinterpret_cast<__half*>(x_f16_buf.data_ptr<at::Half>());
        x_f16_ptr = x_f16_dst;
        x_bf16_src = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        x_pairs = (T * H) >> 1;
    } else {
        x_f16_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    }

    // 1. Plan kernel (single CTA; vectorized uint4 BF16->FP16 cast; sh_gate_val moved to
    //    gate_up CTA 0 so its latency is 100% hidden behind routed CTAs!)
    ARBI_PDL_LAUNCH(
        w4a16_moe_plan_kernel, dim3(1u), dim3(256u), 0, stream, topk_ids.data_ptr<int32_t>(), slots,
        top_k, E, tile_expert, tile_start, tile_count, tok, dst, total_tiles_ptr, x_bf16_src,
        x_f16_dst, x_pairs, x.data_ptr(), x.dtype() == at::kBFloat16, nullptr, false,
        nullptr, T, H);

    // 2. Gate/Up (or NonGated w1) + Fused Activation
    //    + Optional Fused Shared Expert FIRST in the grid (hides shared tail, zero extra launches!)
    //    On sm_120+:
    //      - Small-batch verify (slots <= 32, NVFP4 gated, FP4/no shared):
    //        Zero-SMEM register-pipelined 6-CTA/SM kernels (0 barriers, 0 B SMEM, 0 B spills;
    //        83.5% GDDR7 on gate_up, -0.31 to -0.52 ms/40L at M=4).
    //      - Larger verify (slots > 32):
    //        SMEM NS=3 L2::256B gate_up + KChunk=256 NS=2 L2::256B down (when inter % 256 == 0).
    //    On sm_89 and older: NS=4 (27.1 KiB SMEM -> 3 CTAs/SM) preserved for zero regression.
    const bool is_blackwell = (at::cuda::getCurrentDeviceProperties()->major >= 12);
    const int sh_t_tiles = has_fused_sh ? ((T + kW4A16TT - 1) / kW4A16TT) : 0;
    const int sh_w13_rows = has_fused_sh ? (non_gated ? sh.sh_inter : (2 * sh.sh_inter)) : 0;
    const int sh_gu_ctas = sh_t_tiles * (sh_w13_rows / kW4A16Rows);
    const int sh_dn_ctas = sh_t_tiles * (H / kW4A16Rows);
    const unsigned gu_grid_x =
        static_cast<unsigned>(max_tiles * (w13_rows / kW4A16Rows) + sh_gu_ctas);
    const unsigned dn_grid_x = static_cast<unsigned>(max_tiles * (H / kW4A16Rows) + sh_dn_ctas);
    auto* slot_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(slot_out_buf.data_ptr());

    const bool use_sm120_regpipe =
        is_blackwell && !is_mx && !non_gated && (slots <= 32) &&
        (!has_fused_sh || sh.sh_fmt == kShFmtFp4);
    if (use_sm120_regpipe) {
        ARBI_PDL_LAUNCH(
            w4a16_moe_gate_up_reg_kernel, dim3(gu_grid_x), dim3(kW4A16Threads), 0, stream,
            tile_expert, tile_start, tile_count, tok, total_tiles_ptr,
            w13_code.data_ptr<uint8_t>(), w13_scale.data_ptr<uint8_t>(), w13_gs_ptr, w13_groups,
            x_f16_ptr, h_ptr, H, inter, static_cast<int>(act), p0f, p1f, inv_p0, inv_p1, T, sh,
            sh_gu_ctas);
        ARBI_PDL_LAUNCH(
            w4a16_moe_down_reg_kernel, dim3(dn_grid_x), dim3(kW4A16Threads), 0, stream,
            tile_expert, tile_start, tile_count, dst, total_tiles_ptr,
            w2_code.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups,
            h_ptr, slot_bf16_ptr, inter, H, T, sh, sh_dn_ctas);
    } else {
        const bool use_sm120_dn_k256 =
            is_blackwell && !is_mx && ((inter % 256) == 0) &&
            (!has_fused_sh || (sh.sh_fmt == kShFmtFp4 && (sh.sh_inter % 256) == 0));
        auto launch_b_gu_dn = [&]<int NS, bool IsMx, bool NonGated>() {
            constexpr size_t kSmem128 = static_cast<size_t>(W4A16StageCfg<128, NS, IsMx>::smem_bytes);
            ARBI_PDL_LAUNCH(
                (w4a16_moe_gate_up_kernel<128, NS, IsMx, NonGated>), dim3(gu_grid_x),
                dim3(kW4A16Threads), kSmem128, stream, tile_expert, tile_start, tile_count, tok,
                total_tiles_ptr, w13_code.data_ptr<uint8_t>(), w13_scale.data_ptr<uint8_t>(),
                w13_gs_ptr, w13_groups, x_f16_ptr, h_ptr, H, inter, static_cast<int>(act), p0f, p1f,
                inv_p0, inv_p1, T, max_tiles, sh, sh_gu_ctas);

            // 3. Down Projection ONLY (zero __threadfence, zero ticket atomics, pre-PDL-wait w2 prefetch!)
            if constexpr (!IsMx && NS == 3) {
                if (use_sm120_dn_k256) {
                    constexpr size_t kSmem256_2 =
                        static_cast<size_t>(W4A16StageCfg<256, 2, false>::smem_bytes);
                    ARBI_PDL_LAUNCH(
                        (w4a16_moe_down_kernel<256, 2, false>), dim3(dn_grid_x),
                        dim3(kW4A16Threads), kSmem256_2, stream, tile_expert, tile_start,
                        tile_count, dst, total_tiles_ptr, w2_code.data_ptr<uint8_t>(),
                        w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups, h_ptr, slot_bf16_ptr,
                        inter, H, T, max_tiles, sh, sh_dn_ctas);
                    return;
                }
            }
            ARBI_PDL_LAUNCH(
                (w4a16_moe_down_kernel<128, NS, IsMx>), dim3(dn_grid_x), dim3(kW4A16Threads),
                kSmem128, stream, tile_expert, tile_start, tile_count, dst, total_tiles_ptr,
                w2_code.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>(), w2_gs_ptr, w2_groups,
                h_ptr, slot_bf16_ptr, inter, H, T, max_tiles, sh, sh_dn_ctas);
        };
        auto dispatch_b_ns = [&]<int NS>() {
            if (is_mx) {
                if (non_gated) {
                    launch_b_gu_dn.template operator()<NS, true, true>();
                } else {
                    launch_b_gu_dn.template operator()<NS, true, false>();
                }
            } else {
                if (non_gated) {
                    launch_b_gu_dn.template operator()<NS, false, true>();
                } else {
                    launch_b_gu_dn.template operator()<NS, false, false>();
                }
            }
        };
        if (is_blackwell) {
            dispatch_b_ns.template operator()<3>();
        } else {
            dispatch_b_ns.template operator()<4>();
        }
    }

    // 4. Multi-CTA 1-Warp Zero-SMEM Vectorized PDL Combine (dim3(H/128, T), 32 threads/CTA)
    const dim3 comb_grid(static_cast<unsigned>(H / 128), static_cast<unsigned>(T));
    const __nv_bfloat16* sh_out_ptr = has_fused_sh ? sh.sh_out : nullptr;
    auto launch_comb = [&]<typename OutT, bool HasShared>() {
        ARBI_PDL_LAUNCH(
            (w4a16_moe_vec_combine_kernel<OutT, HasShared>), comb_grid, dim3(32u), 0, stream,
            slot_bf16_ptr, topk_ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
            reinterpret_cast<const OutT*>(shared_ptr), sh_out_ptr,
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

void w4a16_moe_decode_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int64_t, double, double, int64_t, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&) {}

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "nvfp4_w4a16_moe_decode(Tensor x, Tensor weights, Tensor topk_ids, Tensor w13_code, "
        "Tensor w13_scale, Tensor? w13_gs, Tensor w2_code, Tensor w2_scale, Tensor? w2_gs, "
        "Tensor? shared, Tensor(a!) i32_scratch, Tensor(b!) x_f16_buf, Tensor(c!) h_mid_buf, "
        "Tensor(d!) slot_out_buf, Tensor(e!) tickets, Tensor(f!) out, "
        "int act=0, float p0=0.0, float p1=0.0, int fmt=0, "
        "Tensor? sh_w13_code=None, Tensor? sh_w13_scale=None, Tensor? sh_w13_gs=None, "
        "Tensor? sh_w2_code=None, Tensor? sh_w2_scale=None, Tensor? sh_w2_gs=None, "
        "Tensor? sh_gate_weight=None) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("nvfp4_w4a16_moe_decode", &arbi_streamk_nvfp4::w4a16_moe_decode);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("nvfp4_w4a16_moe_decode", &w4a16_moe_decode_meta);
}
