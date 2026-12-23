// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Blackwell NVFP4 / MXFP8 grouped-MoE prefill (3D-TMA WarpSpec + reg fallback),
// routing sort, activation quantization, and combine ops registered under
// `torch.ops.arbi_kernels.*`.

#include "moe/nvfp4/_streamk_nvfp4_moe_prep.cuh"
#include "moe/nvfp4/_streamk_nvfp4_tma_kernels.cuh"

namespace arbi_streamk_nvfp4 {


static StreamkWorkspace make_workspace(
    const at::Tensor& partial_acc,
    const at::Tensor& tree_counters,
    const at::Tensor& tree_slots,
    int grid_ctas,
    int tile_m,
    int tile_n)
{
    TORCH_CHECK(partial_acc.is_cuda() && partial_acc.dtype() == at::kFloat,
                "partial_acc must be CUDA float32");
    TORCH_CHECK(tree_counters.is_cuda() && tree_counters.dtype() == at::kInt,
                "tree_counters must be CUDA int32");
    TORCH_CHECK(tree_slots.is_cuda() && tree_slots.dtype() == at::kInt,
                "tree_slots must be CUDA int32");
    TORCH_CHECK(partial_acc.dim() == 2, "partial_acc must be 2D [2 * max_ctas, slot_elems]");

    const int max_ctas = static_cast<int>(partial_acc.size(0) / 2);
    const int slot_elems = static_cast<int>(partial_acc.size(1));
    TORCH_CHECK(max_ctas >= grid_ctas,
                "workspace max_ctas (", max_ctas, ") < grid_ctas (", grid_ctas, ")");
    TORCH_CHECK(slot_elems >= tile_m * tile_n,
                "workspace slot_elems (", slot_elems, ") < tile_m * tile_n (", tile_m * tile_n, ")");
    TORCH_CHECK(tree_counters.numel() >=
                    static_cast<int64_t>(StreamkWorkspace::tree_counter_elems(max_ctas)),
                "tree_counters too small: need ", StreamkWorkspace::tree_counter_elems(max_ctas),
                ", got ", tree_counters.numel());
    TORCH_CHECK(tree_slots.numel() >=
                    static_cast<int64_t>(StreamkWorkspace::tree_slot_elems(max_ctas)),
                "tree_slots too small");

    return StreamkWorkspace{
        partial_acc.data_ptr<float>(),
        tree_counters.data_ptr<int32_t>(),
        tree_slots.data_ptr<int32_t>(),
        max_ctas,
        slot_elems,
    };
}


void moe_gemm(
    const at::Tensor& a_code,
    const at::Tensor& a_scale,
    const std::optional<at::Tensor>& a_gs,
    const at::Tensor& w_code,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& w_gs,
    const at::Tensor& expert_offsets,
    const std::optional<at::Tensor>& token_ids,
    const std::optional<at::Tensor>& routing_weights,
    at::Tensor& out,
    at::Tensor& partial_acc,
    at::Tensor& tree_counters,
    at::Tensor& tree_slots,
    int64_t tile_m,
    int64_t tile_n,
    int64_t tile_k,
    int64_t grid_ctas,
    int64_t epilogue_mode,
    int64_t fmt,
    double act_p0,
    double act_p1,
    const std::optional<at::Tensor>& out_scale = std::nullopt,
    int64_t terms = 1)
{
    TORCH_CHECK(
        fmt == kFmtNvFp4 || fmt == kFmtMxFp4 || fmt == kFmtMxFp8 || fmt == kFmtMxFp4W4A8,
        "fmt must be 0 (NVFP4), 1 (MXFP4), 2 (MXFP8), or 3 (MXFP4_W4A8)");
    TORCH_CHECK(terms == 1 || terms == 2, "nvfp4_moe_gemm: terms must be 1 or 2, got ", terms);
    TORCH_CHECK(
        terms == 1 || fmt == kFmtNvFp4,
        "nvfp4_moe_gemm: terms=2 is currently supported for fmt=0 (NVFP4)");
    const int scale_block_k = (fmt == kFmtNvFp4) ? 16 : 32;
    const int a_vpb = (fmt == kFmtMxFp8 || fmt == kFmtMxFp4W4A8) ? 1 : 2;
    const int w_vpb = (fmt == kFmtMxFp8) ? 1 : 2;

    TORCH_CHECK(a_code.is_cuda() && a_code.is_contiguous() && a_code.dtype() == at::kByte,
                "a_code must be contiguous CUDA uint8 [M_total, K/a_vpb] (or [2, M_total, K/a_vpb] for terms=2)");
    TORCH_CHECK(a_scale.is_cuda() && a_scale.is_contiguous() && a_scale.dtype() == at::kByte,
                "a_scale must be contiguous CUDA uint8 [M_total, K/block_k] (or [2, M_total, K/block_k] for terms=2)");
    TORCH_CHECK(w_code.is_cuda() && w_code.is_contiguous() && w_code.dtype() == at::kByte,
                "w_code must be contiguous CUDA uint8 [E, N, K/w_vpb]");
    TORCH_CHECK(w_scale.is_cuda() && w_scale.is_contiguous() && w_scale.dtype() == at::kByte,
                "w_scale must be contiguous CUDA uint8 [E, N, K/block_k]");
    TORCH_CHECK(expert_offsets.is_cuda() && expert_offsets.is_contiguous() &&
                    expert_offsets.dtype() == at::kInt,
                "expert_offsets must be contiguous CUDA int32 [E + 1]");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() &&
                    ((epilogue_mode == 4 && out.dtype() == at::kFloat) ||
                     ((epilogue_mode == 6 || epilogue_mode == 7) && out.dtype() == at::kByte) ||
                     (epilogue_mode != 4 && epilogue_mode != 6 && epilogue_mode != 7 &&
                      out.dtype() == at::kBFloat16)),
                "out must be contiguous CUDA float32 (epilogue_mode=4), uint8 (epilogue_mode=6/7), "
                "or bfloat16");

    const int num_experts = static_cast<int>(w_code.size(0));
    const int N = static_cast<int>(w_code.size(1));
    const int K = static_cast<int>(w_code.size(2) * w_vpb);
    int A_rows = 0;
    if (terms == 2) {
        TORCH_CHECK(a_code.dim() == 3 && a_code.size(0) == 2 && a_code.size(2) * a_vpb == K,
                    "terms=2 requires a_code shape [2, A_rows, K/a_vpb]");
        A_rows = static_cast<int>(a_code.size(1));
        TORCH_CHECK(a_scale.dim() == 3 && a_scale.size(0) == 2 && a_scale.size(1) == A_rows &&
                        a_scale.size(2) * scale_block_k == K,
                    "terms=2 requires a_scale shape [2, A_rows, K/block_k]");
    } else {
        TORCH_CHECK(a_code.dim() == 2 && a_code.size(1) * a_vpb == K, "a_code K mismatch");
        A_rows = static_cast<int>(a_code.size(0));
        TORCH_CHECK(a_scale.dim() == 2 && a_scale.size(0) == A_rows &&
                        a_scale.size(1) * scale_block_k == K,
                    "a_scale K mismatch");
    }
    const bool gather_a =
        (token_ids.has_value() && epilogue_mode != 2 && token_ids->numel() > A_rows);
    const int M_total = gather_a ? static_cast<int>(token_ids->numel()) : A_rows;
    TORCH_CHECK(expert_offsets.numel() == num_experts + 1, "expert_offsets size mismatch");
    TORCH_CHECK(w_scale.size(2) * scale_block_k == K, "w_scale K mismatch");
    TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");

    const float* a_gs_ptr = nullptr;
    if (a_gs.has_value()) {
        TORCH_CHECK(a_gs->is_cuda() && a_gs->is_contiguous() && a_gs->dtype() == at::kFloat);
        a_gs_ptr = a_gs->data_ptr<float>();
    }
    const float* w_gs_ptr = nullptr;
    int w_groups = 1;
    if (w_gs.has_value()) {
        TORCH_CHECK(w_gs->is_cuda() && w_gs->is_contiguous() && w_gs->dtype() == at::kFloat);
        w_gs_ptr = w_gs->data_ptr<float>();
        w_groups = (w_gs->dim() >= 2) ? static_cast<int>(w_gs->size(1)) : 1;
    }
    const int32_t* tok_ids_ptr = nullptr;
    if (token_ids.has_value()) {
        TORCH_CHECK(token_ids->is_cuda() && token_ids->is_contiguous() &&
                    token_ids->dtype() == at::kInt);
        tok_ids_ptr = token_ids->data_ptr<int32_t>();
    }
    const float* route_w_ptr = nullptr;
    if (routing_weights.has_value()) {
        TORCH_CHECK(routing_weights->is_cuda() && routing_weights->is_contiguous() &&
                    routing_weights->dtype() == at::kFloat);
        route_w_ptr = routing_weights->data_ptr<float>();
    }
    if (epilogue_mode == 2) {
        TORCH_CHECK(tok_ids_ptr != nullptr, "scatter_add epilogue requires token_ids");
    }
    if (epilogue_mode == 3) {
        TORCH_CHECK(act_p0 > 0.0 && act_p1 > 0.0,
                    "softcap SwiGLU epilogue requires act_p0 > 0 and act_p1 > 0");
    }
    uint8_t* out_scale_ptr = nullptr;
    if (epilogue_mode == 6) {
        TORCH_CHECK(N % 32 == 0, "epilogue_mode=6 (MXFP8) requires N % 32 == 0, got N=", N);
        TORCH_CHECK(out_scale.has_value() && out_scale->is_cuda() && out_scale->is_contiguous() &&
                        out_scale->dtype() == at::kByte && out_scale->dim() == 2 &&
                        out_scale->size(0) == M_total && out_scale->size(1) == (N / 32),
                    "epilogue_mode=6 requires contiguous CUDA uint8 out_scale [M_total, N/32]");
        out_scale_ptr = out_scale->data_ptr<uint8_t>();
    } else if (epilogue_mode == 7) {
        TORCH_CHECK(N % 32 == 0, "epilogue_mode=7 (NVFP4 SwiGLU+Quant) requires N % 32 == 0, got N=", N);
        const int64_t inter = N / 2;
        TORCH_CHECK(out.numel() == terms * static_cast<int64_t>(M_total) * (inter / 2),
                    "epilogue_mode=7 out (a2_code) numel mismatch");
        TORCH_CHECK(out_scale.has_value() && out_scale->is_cuda() && out_scale->is_contiguous() &&
                        out_scale->dtype() == at::kByte &&
                        out_scale->numel() == terms * static_cast<int64_t>(M_total) * (inter / 16),
                    "epilogue_mode=7 requires contiguous CUDA uint8 out_scale [terms, M_total, I/16]");
        out_scale_ptr = out_scale->data_ptr<uint8_t>();
    }
    const float act_p0_f = static_cast<float>(act_p0);
    const float act_p1_f = static_cast<float>(act_p1);

    const int g_ctas = static_cast<int>(grid_ctas);
    const StreamkWorkspace ws = make_workspace(
        partial_acc, tree_counters, tree_slots, g_ctas,
        static_cast<int>(tile_m), static_cast<int>(tile_n));

    const at::cuda::CUDAGuard guard(a_code.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    TORCH_CHECK(fmt != kFmtMxFp4, "nvfp4_moe_gemm: MXFP4 (fmt=1) not yet enabled; use fmt=0 (NVFP4) or fmt=2 (MXFP8)");
    if (fmt == kFmtMxFp8) {
        launch_moe_mxfp8(
            a_code.data_ptr<uint8_t>(), a_scale.data_ptr<uint8_t>(), a_gs_ptr,
            w_code.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), w_gs_ptr,
            expert_offsets.data_ptr<int32_t>(), tok_ids_ptr, route_w_ptr, out_ptr, num_experts,
            M_total, N, K, w_groups, static_cast<int>(tile_m), static_cast<int>(tile_n),
            static_cast<int>(tile_k), g_ctas, static_cast<int>(epilogue_mode), act_p0_f, act_p1_f,
            ws, stream);
        return;
    }
    (void)out_scale_ptr;
    TORCH_CHECK(fmt != kFmtMxFp4W4A8, "nvfp4_moe_gemm: MXFP4_W4A8 (fmt=3) not yet enabled; use fmt=0 (NVFP4) or fmt=2 (MXFP8)");

    using Policy = MmaPolicyNvFp4;
    auto launch_reg_mode = [&]<int TM, int TN, int ST, int WM, int WN, int MB, int MODE, int TR>() {
        constexpr int kSmem = nvfp4_reg_smem_bytes<TM, TN, ST>();
        auto kernel = streamk_nvfp4_moe_reg_kernel<TM, TN, ST, WM, WN, MB, MODE, Policy, TR>;
        ensure_smem(kernel, kSmem);
        ARBI_PDL_LAUNCH(
            kernel, dim3(g_ctas), dim3(WM * WN * 32), kSmem, stream, a_code.data_ptr<uint8_t>(),
            a_scale.data_ptr<uint8_t>(), a_gs_ptr, w_code.data_ptr<uint8_t>(),
            w_scale.data_ptr<uint8_t>(), w_gs_ptr, expert_offsets.data_ptr<int32_t>(),
            tok_ids_ptr, route_w_ptr, out_ptr, num_experts, M_total, N, K, w_groups, ws, act_p0_f,
            act_p1_f, out_scale_ptr);
    };

    auto launch_reg = [&]<int TM, int TN, int ST, int WM, int WN, int MB>() {
        auto dispatch_tr = [&]<int TR>() {
            if (epilogue_mode == 0) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 0, TR>();
            } else if (epilogue_mode == 1) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 1, TR>();
            } else if (epilogue_mode == 2) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 2, TR>();
            } else if (epilogue_mode == 3) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 3, TR>();
            } else if (epilogue_mode == 4) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 4, TR>();
            } else if (epilogue_mode == 7) {
                launch_reg_mode.template operator()<TM, TN, ST, WM, WN, MB, 7, TR>();
            } else {
                TORCH_CHECK(false, "Invalid epilogue_mode: ", epilogue_mode);
            }
        };
        if (terms == 2) {
            dispatch_tr.template operator()<2>();
        } else {
            dispatch_tr.template operator()<1>();
        }
    };

    const bool is_sm120 = (at::cuda::getCurrentDeviceProperties()->major >= 12);
    auto launch_tma = [&](int tm) -> bool {
        if (!is_sm120) {
            return false;
        }
        if (gather_a) {
            auto fn = (terms == 2) ? &launch_moe_tma_nvfp4_gather_t2 : &launch_moe_tma_nvfp4_gather;
            return fn(
                a_code.data_ptr<uint8_t>(), a_scale.data_ptr<uint8_t>(), a_gs_ptr,
                w_code.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), w_gs_ptr,
                expert_offsets.data_ptr<int32_t>(), tok_ids_ptr, route_w_ptr, out_ptr, num_experts,
                A_rows, M_total, N, K, w_groups, tm, g_ctas, static_cast<int>(epilogue_mode),
                act_p0_f, act_p1_f, stream, out_scale_ptr);
        }
        auto fn = (terms == 2) ? &launch_moe_tma_nvfp4_t2 : &launch_moe_tma_nvfp4;
        return fn(
            a_code.data_ptr<uint8_t>(), a_scale.data_ptr<uint8_t>(), a_gs_ptr,
            w_code.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), w_gs_ptr,
            expert_offsets.data_ptr<int32_t>(), tok_ids_ptr, route_w_ptr, out_ptr, num_experts,
            M_total, N, K, w_groups, tm, g_ctas, static_cast<int>(epilogue_mode), act_p0_f,
            act_p1_f, ws, stream, out_scale_ptr);
    };

    if (gather_a) {
        TORCH_CHECK(
            tile_n == 256 && tile_k == 128 && launch_tma(static_cast<int>(tile_m)),
            "nvfp4_moe_gemm: token-indexed gather_a requires sm_120+ TMA DP fast path");
        return;
    }

    if (tile_m == 16 && tile_n == 64 && tile_k == 128) {
        launch_reg.template operator()<16, 64, 3, 1, 4, 2>();
    } else if (tile_m == 32 && tile_n == 128 && tile_k == 128) {
        launch_reg.template operator()<32, 128, 3, 1, 4, 2>();
    } else if (tile_m == 32 && tile_n == 256 && tile_k == 128) {
        if (!launch_tma(32)) {
            launch_reg.template operator()<32, 128, 3, 1, 4, 2>();
        }
    } else if (tile_m == 64 && tile_n == 128 && tile_k == 128) {
        launch_reg.template operator()<64, 128, 3, 2, 4, 2>();
    } else if (tile_m == 64 && tile_n == 256 && tile_k == 128) {
        if (!launch_tma(64)) {
            launch_reg.template operator()<64, 256, 2, 2, 4, 2>();
        }
    } else if (tile_m == 128 && tile_n == 128 && tile_k == 128) {
        launch_reg.template operator()<128, 128, 3, 4, 2, 1>();
    } else if (tile_m == 128 && tile_n == 256 && tile_k == 128) {
        if (!launch_tma(128)) {
            launch_reg.template operator()<128, 256, 3, 2, 4, 1>();
        }
    } else {
        TORCH_CHECK(false, "Unsupported Stream-K NVFP4 MoE tile (",
                    tile_m, ", ", tile_n, ", ", tile_k, ")");
    }
}

// ---------------------------------------------------------------------------



// ---------------------------------------------------------------------------
// Host launch: moe_route_sort (1 CTA, zero host syncs, PDL)
// ---------------------------------------------------------------------------
void moe_route_sort(
    const at::Tensor& indices,
    const at::Tensor& weights,
    int64_t n_experts,
    at::Tensor& expert_offsets,
    at::Tensor& slot_pos,
    at::Tensor& sorted_token_ids,
    at::Tensor& sorted_weights)
{
    TORCH_CHECK(indices.is_cuda() && indices.is_contiguous(),
                "moe_route_sort: indices must be contiguous CUDA");
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous(),
                "moe_route_sort: weights must be contiguous CUDA");
    TORCH_CHECK(n_experts > 0 && n_experts <= kMaxRouteExperts,
                "moe_route_sort: n_experts must be in [1, ", kMaxRouteExperts, "], got ",
                n_experts);
    const int64_t slots = indices.numel();
    const int64_t top_k = indices.dim() >= 2 ? indices.size(-1) : 1;
    TORCH_CHECK(weights.numel() == slots, "moe_route_sort: weights numel mismatch");
    TORCH_CHECK(expert_offsets.is_cuda() && expert_offsets.is_contiguous() &&
                    expert_offsets.dtype() == at::kInt && expert_offsets.numel() == n_experts + 1,
                "moe_route_sort: expert_offsets must be contiguous CUDA int32 [E + 1]");
    TORCH_CHECK(slot_pos.is_cuda() && slot_pos.is_contiguous() && slot_pos.dtype() == at::kInt &&
                    slot_pos.numel() == slots,
                "moe_route_sort: slot_pos must be contiguous CUDA int32 [slots]");
    TORCH_CHECK(sorted_token_ids.is_cuda() && sorted_token_ids.is_contiguous() &&
                    sorted_token_ids.dtype() == at::kInt && sorted_token_ids.numel() == slots,
                "moe_route_sort: sorted_token_ids must be contiguous CUDA int32 [slots]");
    TORCH_CHECK(sorted_weights.is_cuda() && sorted_weights.is_contiguous() &&
                    sorted_weights.dtype() == at::kFloat && sorted_weights.numel() == slots,
                "moe_route_sort: sorted_weights must be contiguous CUDA float32 [slots]");

    const at::cuda::CUDAGuard guard(indices.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // Cached static per-device scratch for multi-CTA route_sort (CUDAGraph-safe after first call).
    auto get_route_scratch = [&](c10::Device dev) -> int32_t* {
        static std::mutex mu;
        static std::unordered_map<int, at::Tensor> pool;
        const int idx_dev = static_cast<int>(dev.index());
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(idx_dev);
        if (it == pool.end()) {
            auto t = at::empty(
                {static_cast<int64_t>(kRouteMultiCtas) * kMaxRouteExperts},
                at::TensorOptions().dtype(at::kInt).device(dev));
            it = pool.emplace(idx_dev, std::move(t)).first;
        }
        return it->second.data_ptr<int32_t>();
    };

    auto launch = [&]<typename IdxT, typename WT>() {
        if (slots > 4096) {
            int32_t* scratch = get_route_scratch(indices.device());
            auto hist_k = streamk_moe_route_hist_kernel<IdxT>;
            auto scan_k = streamk_moe_route_scan_kernel<kMaxRouteExperts>;
            auto scat_k = streamk_moe_route_scatter_kernel<IdxT, WT>;
            ARBI_PDL_LAUNCH(
                hist_k, dim3(kRouteMultiCtas), dim3(256), 0, stream,
                reinterpret_cast<const IdxT*>(indices.data_ptr()), static_cast<int>(slots),
                static_cast<int>(n_experts), scratch);
            ARBI_PDL_LAUNCH(
                scan_k, dim3(1), dim3(256), 0, stream, static_cast<int>(n_experts),
                kRouteMultiCtas, scratch, expert_offsets.data_ptr<int32_t>());
            ARBI_PDL_LAUNCH(
                scat_k, dim3(kRouteMultiCtas), dim3(256), 0, stream,
                reinterpret_cast<const IdxT*>(indices.data_ptr()),
                reinterpret_cast<const WT*>(weights.data_ptr()), static_cast<int>(slots),
                static_cast<int>(top_k), static_cast<int>(n_experts),
                expert_offsets.data_ptr<int32_t>(), scratch, slot_pos.data_ptr<int32_t>(),
                sorted_token_ids.data_ptr<int32_t>(), sorted_weights.data_ptr<float>());
            return;
        }
        auto kernel = streamk_moe_route_sort_kernel<IdxT, WT>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(1), dim3(512), 0, stream,
            reinterpret_cast<const IdxT*>(indices.data_ptr()),
            reinterpret_cast<const WT*>(weights.data_ptr()),
            static_cast<int>(slots), static_cast<int>(top_k), static_cast<int>(n_experts),
            expert_offsets.data_ptr<int32_t>(), slot_pos.data_ptr<int32_t>(),
            sorted_token_ids.data_ptr<int32_t>(), sorted_weights.data_ptr<float>());
    };

    auto dispatch_w = [&]<typename IdxT>() {
        if (weights.scalar_type() == at::kFloat) {
            launch.template operator()<IdxT, float>();
        } else if (weights.scalar_type() == at::kBFloat16) {
            launch.template operator()<IdxT, __nv_bfloat16>();
        } else if (weights.scalar_type() == at::kHalf) {
            launch.template operator()<IdxT, __half>();
        } else {
            TORCH_CHECK(false, "moe_route_sort: weights must be fp32, bf16, or fp16");
        }
    };

    if (indices.scalar_type() == at::kLong) {
        dispatch_w.template operator()<int64_t>();
    } else if (indices.scalar_type() == at::kInt) {
        dispatch_w.template operator()<int32_t>();
    } else {
        TORCH_CHECK(false, "moe_route_sort: indices must be int64 or int32");
    }
}

static unsigned quant_block_threads(int64_t k)
{
    return static_cast<unsigned>((((k >> 4) + 31) / 32) * 32);
}

template <bool IsScatter>
static void launch_nvfp4_quant_impl(
    const at::Tensor& x,
    const int32_t* slot_pos_ptr,
    int64_t top_k,
    const int32_t* valid_rows_ptr,
    at::Tensor& out_code,
    at::Tensor& out_scale,
    at::Tensor& out_gs,
    bool search,
    int64_t terms)
{
    TORCH_CHECK(terms == 1 || terms == 2, "nvfp4_quant: terms must be 1 or 2, got ", terms);
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(),
                "nvfp4_quant: x must be contiguous CUDA 2D [rows, K]");
    const int64_t rows = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K > 0 && (K % 16) == 0 && K <= 16 * kQuantMaxThreads,
                "nvfp4_quant: K must be a positive multiple of 16 <= ", 16 * kQuantMaxThreads,
                ", got ", K);
    const int64_t out_rows = IsScatter ? (rows * top_k) : rows;
    TORCH_CHECK(out_code.is_cuda() && out_code.is_contiguous() && out_code.dtype() == at::kByte &&
                    out_code.numel() == terms * out_rows * (K / 2),
                "nvfp4_quant: out_code shape/dtype mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() &&
                    out_scale.dtype() == at::kByte &&
                    out_scale.numel() == terms * out_rows * (K / 16),
                "nvfp4_quant: out_scale shape/dtype mismatch");
    TORCH_CHECK(out_gs.is_cuda() && out_gs.is_contiguous() && out_gs.dtype() == at::kFloat &&
                    out_gs.numel() == out_rows,
                "nvfp4_quant: out_gs shape/dtype mismatch");
    if (rows == 0) {
        return;
    }

    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned threads = quant_block_threads(K);

    auto launch = [&]<typename SrcT, int TR>() {
        if constexpr (!IsScatter) {
            if (K <= 512) {
                auto kernel = streamk_nvfp4_quant_rows_warp_kernel<SrcT, TR>;
                const unsigned grid_rows = static_cast<unsigned>((rows + 3) / 4);
                ARBI_PDL_LAUNCH(
                    kernel, dim3(grid_rows), dim3(128), 0, stream,
                    reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(rows),
                    static_cast<int>(K), valid_rows_ptr, out_code.data_ptr<uint8_t>(),
                    out_scale.data_ptr<uint8_t>(), out_gs.data_ptr<float>(), search);
                return;
            }
        }
        if (threads <= 256) {
            auto kernel = streamk_nvfp4_quant_kernel<SrcT, IsScatter, 256, TR>;
            ARBI_PDL_LAUNCH(
                kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K), slot_pos_ptr,
                static_cast<int>(top_k), valid_rows_ptr, static_cast<int>(out_rows),
                out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>(),
                out_gs.data_ptr<float>(), search);
        } else {
            auto kernel = streamk_nvfp4_quant_kernel<SrcT, IsScatter, kQuantMaxThreads, TR>;
            ARBI_PDL_LAUNCH(
                kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
                reinterpret_cast<const SrcT*>(x.data_ptr()), static_cast<int>(K), slot_pos_ptr,
                static_cast<int>(top_k), valid_rows_ptr, static_cast<int>(out_rows),
                out_code.data_ptr<uint8_t>(), out_scale.data_ptr<uint8_t>(),
                out_gs.data_ptr<float>(), search);
        }
    };

    auto dispatch_src = [&]<int TR>() {
        if (x.scalar_type() == at::kBFloat16) {
            launch.template operator()<__nv_bfloat16, TR>();
        } else if (x.scalar_type() == at::kHalf) {
            launch.template operator()<__half, TR>();
        } else if (x.scalar_type() == at::kFloat) {
            launch.template operator()<float, TR>();
        } else {
            TORCH_CHECK(false, "nvfp4_quant: x must be bf16, fp16, or fp32");
        }
    };

    if (terms == 2) {
        dispatch_src.template operator()<2>();
    } else {
        dispatch_src.template operator()<1>();
    }
}

void nvfp4_quant_scatter(
    const at::Tensor& x,
    const at::Tensor& slot_pos,
    int64_t top_k,
    at::Tensor& out_code,
    at::Tensor& out_scale,
    at::Tensor& out_gs,
    bool search,
    int64_t terms = 1)
{
    TORCH_CHECK(slot_pos.is_cuda() && slot_pos.is_contiguous() && slot_pos.dtype() == at::kInt &&
                    slot_pos.numel() == x.size(0) * top_k,
                "nvfp4_quant_scatter: slot_pos must be contiguous CUDA int32 [T * top_k]");
    launch_nvfp4_quant_impl<true>(
        x, slot_pos.data_ptr<int32_t>(), top_k, nullptr, out_code, out_scale, out_gs, search,
        terms);
}

void nvfp4_quant_rows(
    const at::Tensor& x,
    const std::optional<at::Tensor>& expert_offsets,
    at::Tensor& out_code,
    at::Tensor& out_scale,
    at::Tensor& out_gs,
    bool search,
    int64_t terms = 1)
{
    const int32_t* valid_rows_ptr = nullptr;
    if (expert_offsets.has_value()) {
        TORCH_CHECK(expert_offsets->is_cuda() && expert_offsets->is_contiguous() &&
                        expert_offsets->dtype() == at::kInt && expert_offsets->numel() >= 1,
                    "nvfp4_quant_rows: expert_offsets must be contiguous CUDA int32 [E + 1]");
        valid_rows_ptr = expert_offsets->data_ptr<int32_t>() + (expert_offsets->numel() - 1);
    }
    launch_nvfp4_quant_impl<false>(
        x, nullptr, 1, valid_rows_ptr, out_code, out_scale, out_gs, search, terms);
}

void moe_combine(
    const at::Tensor& y,
    const at::Tensor& slot_pos,
    const at::Tensor& weights,
    const std::optional<at::Tensor>& shared,
    at::Tensor& out)
{
    TORCH_CHECK(y.is_cuda() && y.dim() == 2 && y.is_contiguous() && y.dtype() == at::kBFloat16,
                "moe_combine: y must be contiguous CUDA bfloat16 [slots, H]");
    TORCH_CHECK(slot_pos.is_cuda() && slot_pos.is_contiguous() && slot_pos.dtype() == at::kInt,
                "moe_combine: slot_pos must be contiguous CUDA int32 [T * top_k]");
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous(),
                "moe_combine: weights must be contiguous CUDA");
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.is_contiguous(),
                "moe_combine: out must be contiguous CUDA [T, H]");
    const int64_t rows = out.size(0);
    const int64_t H = out.size(1);
    TORCH_CHECK(y.size(1) == H && (H % 8) == 0,
                "moe_combine: H must match y.size(1) and be a multiple of 8");
    const int64_t slots = slot_pos.numel();
    TORCH_CHECK(rows > 0 && slots % rows == 0 && weights.numel() == slots,
                "moe_combine: slots/weights shape mismatch");
    const int64_t top_k = slots / rows;

    const void* shared_ptr = nullptr;
    if (shared.has_value()) {
        TORCH_CHECK(shared->is_cuda() && shared->is_contiguous() &&
                        shared->scalar_type() == out.scalar_type() && shared->sizes() == out.sizes(),
                    "moe_combine: shared must match out shape, dtype, and contiguity");
        shared_ptr = shared->data_ptr();
    }

    const at::cuda::CUDAGuard guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned h8 = static_cast<unsigned>(H >> 3);
    const unsigned threads = std::min<unsigned>(512u, ((h8 + 31u) / 32u) * 32u);

    auto launch = [&]<typename OutT, typename WT>() {
        auto kernel = streamk_moe_combine_kernel<OutT, WT>;
        ARBI_PDL_LAUNCH(
            kernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            slot_pos.data_ptr<int32_t>(), reinterpret_cast<const WT*>(weights.data_ptr()),
            reinterpret_cast<const OutT*>(shared_ptr), reinterpret_cast<OutT*>(out.data_ptr()),
            static_cast<int>(H), static_cast<int>(top_k));
    };

    auto dispatch_w = [&]<typename OutT>() {
        if (weights.scalar_type() == at::kFloat) {
            launch.template operator()<OutT, float>();
        } else if (weights.scalar_type() == at::kBFloat16) {
            launch.template operator()<OutT, __nv_bfloat16>();
        } else if (weights.scalar_type() == at::kHalf) {
            launch.template operator()<OutT, __half>();
        } else {
            TORCH_CHECK(false, "moe_combine: weights must be fp32, bf16, or fp16");
        }
    };

    if (out.scalar_type() == at::kBFloat16) {
        dispatch_w.template operator()<__nv_bfloat16>();
    } else if (out.scalar_type() == at::kHalf) {
        dispatch_w.template operator()<__half>();
    } else {
        TORCH_CHECK(false, "moe_combine: out must be bf16 or fp16");
    }
}

void nvfp4_moe_gemm_meta(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double, double,
    const std::optional<at::Tensor>&, int64_t) {}
void nvfp4_moe_route_sort_meta(
    const at::Tensor&, const at::Tensor&, int64_t,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&) {}
void nvfp4_quant_scatter_meta(
    const at::Tensor&, const at::Tensor&, int64_t,
    at::Tensor&, at::Tensor&, at::Tensor&, bool, int64_t) {}
void nvfp4_quant_rows_meta(
    const at::Tensor&, const std::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, at::Tensor&, bool, int64_t) {}
void nvfp4_moe_combine_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, at::Tensor&) {}

}  // namespace arbi_streamk_nvfp4

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "nvfp4_moe_gemm(Tensor a_code, Tensor a_scale, Tensor? a_gs, Tensor w_code, Tensor w_scale, "
        "Tensor? w_gs, Tensor expert_offsets, Tensor? token_ids, Tensor? routing_weights, "
        "Tensor(a!) out, Tensor(b!) partial_acc, Tensor(c!) tree_counters, Tensor(d!) tree_slots, "
        "int tile_m, int tile_n, int tile_k, int grid_ctas, int epilogue_mode, int fmt=0, "
        "float act_p0=0.0, float act_p1=0.0, Tensor(e!)? out_scale=None, int terms=1) -> ()");
    m.def(
        "nvfp4_moe_route_sort(Tensor indices, Tensor weights, int n_experts, "
        "Tensor(a!) expert_offsets, Tensor(b!) slot_pos, Tensor(c!) sorted_token_ids, "
        "Tensor(d!) sorted_weights) -> ()");
    m.def(
        "nvfp4_quant_scatter(Tensor x, Tensor slot_pos, int top_k, "
        "Tensor(a!) out_code, Tensor(b!) out_scale, Tensor(c!) out_gs, bool search=True, "
        "int terms=1) -> ()");
    m.def(
        "nvfp4_quant_rows(Tensor x, Tensor? expert_offsets, "
        "Tensor(a!) out_code, Tensor(b!) out_scale, Tensor(c!) out_gs, bool search=True, "
        "int terms=1) -> ()");
    m.def(
        "nvfp4_moe_combine(Tensor y, Tensor slot_pos, Tensor weights, Tensor? shared, "
        "Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("nvfp4_moe_gemm", &arbi_streamk_nvfp4::moe_gemm);
    m.impl("nvfp4_moe_route_sort", &arbi_streamk_nvfp4::moe_route_sort);
    m.impl("nvfp4_quant_scatter", &arbi_streamk_nvfp4::nvfp4_quant_scatter);
    m.impl("nvfp4_quant_rows", &arbi_streamk_nvfp4::nvfp4_quant_rows);
    m.impl("nvfp4_moe_combine", &arbi_streamk_nvfp4::moe_combine);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("nvfp4_moe_gemm", &arbi_streamk_nvfp4::nvfp4_moe_gemm_meta);
    m.impl("nvfp4_moe_route_sort", &arbi_streamk_nvfp4::nvfp4_moe_route_sort_meta);
    m.impl("nvfp4_quant_scatter", &arbi_streamk_nvfp4::nvfp4_quant_scatter_meta);
    m.impl("nvfp4_quant_rows", &arbi_streamk_nvfp4::nvfp4_quant_rows_meta);
    m.impl("nvfp4_moe_combine", &arbi_streamk_nvfp4::nvfp4_moe_combine_meta);
}
