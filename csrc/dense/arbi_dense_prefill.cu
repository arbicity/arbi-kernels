// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The trellis prefill ops of the streamk arbi extension (registered in streamk_arbi_ops.cu): the dequant, the
// 128- and 256-row GEMMs and the skinny GEMM behind dense_trellis_zerodrain, the exact form and its preps, the
// one-row GEMV and the MoE GEMV.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <mutex>
#include <tuple>
#include <unordered_map>

#include "dense/streamk/_streamk_arbi_trellis_common.cuh"
#include "dense/streamk/_streamk_arbi_trellis_ops.h"
#include "dense/streamk/_streamk_trellis_prefill.cuh"
#include "dense/streamk/_streamk_trellis_prefill_exact.cuh"
#include "dense/streamk/_streamk_trellis_prefill_sm90.cuh"
#include "dense/streamk/_streamk_trellis_short_prefill.cuh"
#include "dense/streamk/_streamk_trellis_split.h"
#include "common/had128.cuh"
#include "common/pdl.cuh"

namespace arbi::streamk {

void streamk_arbi_trellis_dequant(
    at::Tensor w_main, at::Tensor out_i8, int64_t r_bits, int64_t codebook_id)
{
    c10::cuda::CUDAGuard guard(w_main.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int N = static_cast<int>(out_i8.size(0));
    const int K = static_cast<int>(out_i8.size(1));
    const int n_tiles = (N >> 4) * (K >> 4);
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_CB(codebook_id, {
            trellis_2d_l16_dequant_kernel<R_BITS, CODEBOOK><<<n_tiles, 64, 0, stream>>>(
                w_main.data_ptr<uint8_t>(), out_i8.data_ptr<int8_t>(), N, K);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Which prefill kernel runs a shape, from the tile counts on this card (fitted to timings of the
// 27B's projection shapes over prompt sizes). The 256x128 tile halves the decode per MMA, so it runs
// from 256 rows, except where its padding rows are a large share of a short grid (the last 256-row
// tile at most half full and under two waves). The nibble-sum codebook's decode is cheap enough that
// the 128x128 kernel keeps it below 2048 rows.
// Whole waves of 256x128 tiles run one CTA a tile and the tiles past them stream their K steps over at
// most one wave of CTAs (trellis_split: which tiles, and how many CTAs share them).
// Up to kTrellisSkinnyRows rows, the skinny kernel decodes each weight fragment once for all the rows,
// where a 128-row tile spends most of its MMAs on padding. The 128x128 kernel streams K over every
// SM only below two waves, and then only for a long K, under half a wave of tiles, or one or two rows
// of tiles that would stack two CTAs on a few SMs.
constexpr int kTrellisSkinnyRows = 64;

struct TrellisPrefillPlan {
    bool tile256 = false;
    int dp_tiles = 0;    // tile256: tiles computed whole, one CTA each
    int sk_ctas = 0;     // tile256: CTAs the remaining tiles stream over (0: none remain)
    bool streamk = false;  // 128x128: stream K over the CTAs
    bool skinny = false;   // the skinny kernel, rows <= kTrellisSkinnyRows
};

static TrellisPrefillPlan plan_trellis_prefill(
    int M, int N, int K, int codebook_id, int sm_count, int max_slots_256, bool streamk_slots_ok,
    bool force256 = false, int min_whole_steps = trellis_split::kMinWholeSteps)
{
    TrellisPrefillPlan plan;
    const int S = sm_count;
    const int k_tiles = K >> 6;
    const int grid_n = (N + 127) / 128;
    const int t256 = ((M + 255) / 256) * grid_n;
    const int t128 = ((M + 127) / 128) * grid_n;
    const bool padded = (M % 256 != 0) && (M % 256 <= 128);
    bool use256 = M >= 256 && !(padded && t256 < 2 * S);
    if (codebook_id == 0 && M < 2048) use256 = false;
    if (force256) use256 = true;
    if (use256) {
        plan.tile256 = true;
        const int sk_tiles = max_slots_256 < 1 ? 0 : trellis_split::sk_tiles(t256, k_tiles, S, force256, min_whole_steps);
        plan.dp_tiles = t256 - sk_tiles;
        plan.sk_ctas = trellis_split::sk_ctas(sk_tiles, k_tiles, S, max_slots_256);
        return plan;
    }
    if (M <= kTrellisSkinnyRows && K % 128 == 0) {
        plan.skinny = true;
        return plan;
    }
    plan.streamk = streamk_slots_ok && (t128 % (2 * S) != 0) && t128 < 4 * S &&
                   (k_tiles >= 128 || 2 * t128 <= S || (M <= 256 && t128 > S && t128 < 2 * S));
    return plan;
}

// ACT is the activations' scale form (trellis_prefill::kActRow or kActBlock, whose [K / 128, a_scale_stride]
// table the kernels read a block at a time). OutT is C's element: bf16, or fp16 for a head's logits.
template <int R_BITS, bool DUAL_HAD, int CODEBOOK, int ACT, class OutT = __nv_bfloat16>
static void launch_trellis_prefill_256(
    const TrellisPrefillPlan& plan, int dev, cudaStream_t stream,
    const int8_t* A, const float* a_scale, const uint8_t* w_main, const half* w_scale,
    int* partials_i32, int* tile_done, OutT* C, int M, int N, int K, int a_scale_stride)
{
    namespace tp = trellis_prefill;
    const int grid_m = (M + tp::kTileM - 1) / tp::kTileM;
    const int grid_n = (N + tp::kTileN - 1) / tp::kTileN;
    if constexpr (ACT == tp::kActRow && R_BITS >= 6 && R_BITS <= 10) {
        namespace sm90 = trellis_sm90;
        const int max_smem_optin = _cached_trellis_max_smem_optin(dev);
        if (sm90::sm90_wgmma_eligible(_cached_trellis_cc(dev), R_BITS, ACT, K, max_smem_optin) &&
            sm90::sm90_smem_fits<R_BITS>(max_smem_optin)) {
            auto dp_k = sm90::gemm_dp_sm90_kernel<R_BITS, DUAL_HAD, CODEBOOK, OutT>;
            auto sk_k = sm90::gemm_sk_sm90_kernel<R_BITS, DUAL_HAD, CODEBOOK, OutT>;
            sm90::TrellisTmaDesc a_desc{};
            if (sm90::sm90a_kernel_is_built(dp_k, dev) &&
                sm90::get_trellis_a_tma_desc_2d(&a_desc, A, M, K)) {
                constexpr int smem = sm90::sm90_dynamic_smem_bytes<R_BITS>();
                if (plan.dp_tiles > 0) {
                    _ensure_trellis_smem(dp_k, dev, smem);
                    ARBI_PDL_LAUNCH(dp_k, dim3(static_cast<unsigned>(plan.dp_tiles)), dim3(sm90::kThreads), smem, stream,
                        a_desc, a_scale, w_main, w_scale, C, M, N, K, grid_m, grid_n);
                }
                if (plan.sk_ctas > 0) {
                    _ensure_trellis_smem(sk_k, dev, smem);
                    ARBI_PDL_LAUNCH(sk_k, dim3(static_cast<unsigned>(plan.sk_ctas)), dim3(sm90::kThreads), smem, stream,
                        a_desc, a_scale, w_main, w_scale, partials_i32, tile_done, C, M, N, K, grid_m, grid_n, plan.dp_tiles);
                }
                return;
            }
        }
    }
    if (plan.dp_tiles > 0) {
        const int max_smem_optin = _cached_trellis_max_smem_optin(dev);
        if (tp::dp_fits<R_BITS, ACT>(max_smem_optin)) {
            constexpr int smem = tp::dp_smem_bytes<R_BITS>();
            bool launched_persist = false;
            if constexpr (ACT == tp::kActRow && R_BITS == 8) {
                const int sm_count = _cached_trellis_sm_count(dev);
                const int k_tiles = K >> 6;
                if (_cached_trellis_cc(dev) == 89 && k_tiles >= 16 && k_tiles <= 32 &&
                    plan.dp_tiles >= 8 * sm_count) {
                    auto pkernel = tp::gemm_dp_persist_kernel<R_BITS, DUAL_HAD, CODEBOOK, OutT>;
                    _ensure_trellis_smem(pkernel, dev, smem);
                    ARBI_PDL_LAUNCH(pkernel, dim3(static_cast<unsigned>(sm_count)), dim3(tp::kThreads), smem, stream,
                        A, a_scale, w_main, w_scale, C, M, N, K, grid_m, grid_n, plan.dp_tiles);
                    launched_persist = true;
                }
            }
            if (!launched_persist) {
                auto kernel = tp::gemm_dp_kernel<R_BITS, DUAL_HAD, CODEBOOK, ACT, OutT>;
                _ensure_trellis_smem(kernel, dev, smem);
                ARBI_PDL_LAUNCH(kernel, dim3(static_cast<unsigned>(plan.dp_tiles)), dim3(tp::kThreads), smem, stream,
                    A, a_scale, w_main, w_scale, C, M, N, K, grid_m, grid_n, a_scale_stride);
            }
        } else {
            TORCH_CHECK(false, "trellis prefill: no whole-tile kernel fits this width's group form");
        }
    }
    if (plan.sk_ctas > 0) {
        constexpr int smem = tp::sk_smem_bytes<R_BITS, ACT>();
        auto kernel = tp::gemm_sk_kernel<R_BITS, DUAL_HAD, CODEBOOK, ACT, OutT>;
        _ensure_trellis_smem(kernel, dev, smem);
        ARBI_PDL_LAUNCH(kernel, dim3(static_cast<unsigned>(plan.sk_ctas)), dim3(tp::kThreads), smem, stream,
            A, a_scale, w_main, w_scale, partials_i32, tile_done, C, M, N, K, grid_m, grid_n, plan.dp_tiles,
            a_scale_stride);
    }
}

// One CTA an SM, two stages: at these sizes the weights' DRAM stream is the bound, and a second CTA or a deeper
// pipeline on an SM adds requests in flight that the DRAM serves less efficiently. A cut tile's partials live in the
// slot of the CTA holding its first K step, so there are no more CTAs than slots.
template <int R_BITS, int CODEBOOK, int MT, bool BLOCK_SCALE, typename OutT>
static void launch_trellis_skinny_mt(
    int dev, cudaStream_t stream, const int8_t* A, const float* a_scale, const uint8_t* w_main,
    const half* w_scale, int* partials_i32, int64_t partial_ints, int* tile_done, int64_t done_count,
    OutT* C, int M, int N, int K, int sm_count, bool dual_had)
{
    constexpr int kStages = 2;
    using Smem = TrellisSkinnySmem<R_BITS, MT, kStages>;
    auto kernel = trellis_2d_l16_skinny_i8_kernel<R_BITS, CODEBOOK, MT, kStages, BLOCK_SCALE, OutT>;
    _ensure_trellis_smem(kernel, dev, Smem::kBytes);
    const int total_work = ((N + 127) / 128) * (K >> 7);
    const int64_t slots = std::min<int64_t>(partial_ints / Smem::kSlotInts, done_count);
    const int ctas = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(std::min(sm_count, total_work), slots)));
    kernel<<<ctas, 256, Smem::kBytes, stream>>>(
        A, a_scale, w_main, w_scale, partials_i32, tile_done, C, M, N, K, total_work, dual_had);
}

template <int R_BITS, int CODEBOOK, typename OutT>
static void launch_trellis_skinny(
    int dev, cudaStream_t stream, const int8_t* A, const float* a_scale, const uint8_t* w_main,
    const half* w_scale, int* partials_i32, int64_t partial_ints, int* tile_done, int64_t done_count,
    OutT* C, int M, int N, int K, int sm_count, bool dual_had, int block_stride)
{
    // A per-block scale table's row slots set the row fragments the kernel carries.
    if (block_stride == 16) {
        launch_trellis_skinny_mt<R_BITS, CODEBOOK, 1, true>(
            dev, stream, A, a_scale, w_main, w_scale, partials_i32, partial_ints, tile_done, done_count,
            C, M, N, K, sm_count, dual_had);
    } else if (block_stride == 32) {
        launch_trellis_skinny_mt<R_BITS, CODEBOOK, 2, true>(
            dev, stream, A, a_scale, w_main, w_scale, partials_i32, partial_ints, tile_done, done_count,
            C, M, N, K, sm_count, dual_had);
    } else {
        launch_trellis_skinny_mt<R_BITS, CODEBOOK, kTrellisSkinnyRows / 16, false>(
            dev, stream, A, a_scale, w_main, w_scale, partials_i32, partial_ints, tile_done, done_count,
            C, M, N, K, sm_count, dual_had);
    }
}

// The activation scale group a [K / G, S] table names past the skinny rows (128, 64 or 32), 128 for the skinny
// kernel's [K / 128, S], 0 for a row's [M].
static int trellis_scale_group(const at::Tensor& a_scale, int M, int K)
{
    if (a_scale.dim() != 2 || K % 128 != 0) return 0;
    const int rows = static_cast<int>(a_scale.size(0));
    if (rows == K / 128) return 128;
    const int S = static_cast<int>(a_scale.size(1));
    TORCH_CHECK(M > trellis_pb::kBlockScaleRows && (rows == K / 64 || rows == K / 32) && S >= M && S % 4 == 0 &&
                    a_scale.is_contiguous(),
                "group scales must be a contiguous [K / G, S], G = 128, or past ", trellis_pb::kBlockScaleRows,
                " rows 64 or 32 with S a multiple of 4 at least M, got ",
                a_scale.sizes(), " for M=", M, " K=", K);
    return K / rows;
}

static bool trellis_group_dp_fits(int r_bits, int group, int max_smem_optin)
{
    namespace tp = trellis_prefill;
    bool fits = true;
    DISPATCH_TRELLIS_R(r_bits, {
        fits = group == 64 ? tp::dp_fits<R_BITS, tp::kActB64>(max_smem_optin)
                           : tp::dp_fits<R_BITS, tp::kActB32>(max_smem_optin);
    });
    return fits;
}

template <class T>
struct OutTag {
    using type = T;
};

// Short-prefill variant IDs (exposed via dense_trellis_zerodrain_variant for boot-race selection):
//   0 = auto (empirical default per card/shape/M)
//   1 = legacy (existing tile256 / skinny / 128x128 dispatch)
//   2 = nt128_dp (Arm A: 128x128 non-transposed DP, row + G=128 block scale)
//   3 = nt128_sk (Arm A: 128x128 non-transposed Stream-K, row + G=128 block scale)
//   4 = tr32_dp  (Arm B: 32x128 transposed m16n8k32 DP, row + G=128 block scale)
//   5 = tr32_sk  (Arm B: 32x128 transposed m16n8k32 Stream-K, row + G=128 block scale)
//   6 = tr64_dp  (Arm B: 64x128 transposed m16n8k32 DP, row + G=128 block scale)
//   7 = tr64_sk  (Arm B: 64x128 transposed m16n8k32 Stream-K, row + G=128 block scale)
static int select_short_prefill_variant(
    int M, int N, int K, int sm_count, bool is_block128, bool sk_ok)
{
    if (M <= 16 || M > 512 || (K & 127) != 0) return 1;
    const int grid_n = (N + 127) / 128;
    const int k_tiles = K >> 6;
    // Small-N / short-K (e.g. Qwen4 2048x1536): transposed 32/64-row tiles saturate SMs cleanly.
    if (grid_n <= 16 && k_tiles <= 32) {
        if (M <= 64) return sk_ok ? 5 : 4;
        if (M <= 128) return sk_ok ? 7 : 6;
        if (M <= 256) return 4;
        return 6;
    }
    if (M <= 32) {
        if (grid_n >= 2 * sm_count) return 4;
        if (grid_n <= 32 && sk_ok) return 5;
        return 1;
    }
    if (M <= 64) {
        return (is_block128 && sk_ok) ? 7 : 1;
    }
    if (M <= 128) {
        if (is_block128 && (grid_n >= sm_count || k_tiles >= 256)) return sk_ok ? 3 : 2;
        if (grid_n < sm_count && k_tiles < 256) return sk_ok ? 7 : 6;
        return 1;
    }
    return 1;
}

static void dispatch_short_prefill_variant(
    int variant, int dev, cudaStream_t stream,
    const int8_t* a_ptr, const float* as_ptr, const uint8_t* w_ptr, const half* ws_ptr,
    float* p_ptr, int64_t p_elems, int* d_ptr, int64_t d_cnt, __nv_bfloat16* c_ptr,
    int M, int N, int K, int sm_count, int a_scale_stride,
    int64_t r_bits, bool dual_had, int64_t codebook_id, bool is_block);

static void streamk_arbi_dense_trellis_zerodrain_impl(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, int64_t stages, bool dual_had, int64_t codebook_id, int64_t variant)
{
    c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int dev = A.get_device();
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(C.size(1));
    const int sm_count = _cached_trellis_sm_count(dev);
    // Both supported codebooks are bounded by 120, including the Gaussian LUT.
    TORCH_CHECK(K <= INT32_MAX / (128 * 120), "trellis prefill K exceeds safe INT8 to INT32 accumulation range");
    // A [K / 128, S] scale table is the preps' per-block form, which the skinny kernel reads; past its rows a
    // [K / 64, S] or [K / 32, S] table is a finer group form of the 256-row kernels.
    const int group = trellis_scale_group(a_scale, M, K);
    const int block_stride = group == 128 ? block_scale_stride(a_scale, M, K) : group > 0 ? static_cast<int>(a_scale.size(1)) : 0;
    TORCH_CHECK(a_scale.dim() == 1 || block_stride > 0, "a_scale must be [M] or [K / G, S]");
    const bool out_f16 = C.scalar_type() == at::kHalf;
    check_trellis_out(C, r_bits, codebook_id);

    // Short-prefill fast path (Arm A nt128 + Arm B transposed 32/64) for served codebooks, bf16 out, row or G=128 block scale.
    const bool short_eligible = !out_f16 && trellis_served_cb(codebook_id) && (group == 0 || group == 128) && (K & 127) == 0;
    const bool sk_ok = partials_f32.numel() >= 128 * 128 && tile_done.numel() >= 1;
    int chosen = static_cast<int>(variant);
    if (chosen == 0 && short_eligible) {
        chosen = select_short_prefill_variant(M, N, K, sm_count, group == 128, sk_ok);
    }
    if (chosen >= 2 && chosen <= 7) {
        TORCH_CHECK(short_eligible, "short-prefill variant ", chosen,
                    " requires bf16 output, served codebook (2 or 3), K%128==0, and row or G=128 block scale");
        dispatch_short_prefill_variant(
            chosen, dev, stream,
            A.data_ptr<int8_t>(), a_scale.data_ptr<float>(), w_main.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
            partials_f32.data_ptr<float>(), partials_f32.numel(),
            tile_done.data_ptr<int>(), tile_done.numel(),
            reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
            M, N, K, sm_count, group == 128 ? static_cast<int>(a_scale.size(1)) : 0,
            r_bits, dual_had, codebook_id, group == 128);
        return;
    }

    const int k_tiles = K >> 6;
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const int total_tiles = grid_m * grid_n;
    const int total_work = total_tiles * k_tiles;
    const int wave_ctas = sm_count * 2;
    const int max_slots = std::min(
        static_cast<int>(partials_f32.numel() / (128 * 128)),
        static_cast<int>(tile_done.numel()));
    // The 256x128 stream-K launch reuses the same self-zeroing int32 partials, one 256x128 slot a CTA.
    const int max_slots_256 = std::min(
        static_cast<int>(partials_f32.numel() / (256 * 128)),
        static_cast<int>(tile_done.numel()));
    // Past the skinny kernel's per-block rows, per-block scales are read by the 256-row kernels at every row count.
    const bool block_wide = block_stride > 0 && M > trellis_pb::kBlockScaleRows;
    // On Blackwell (sm_120+), single-launch 0-spill gemm_sk_kernel avoids the 2-launch DP+SK wave-drain
    // gap for grids up to ~6 waves; require >= 256 whole K-steps before splitting into 2 launches.
    const int min_whole_steps = (_cached_trellis_cc(dev) >= 120) ? 256 : trellis_split::kMinWholeSteps;
    TrellisPrefillPlan plan = plan_trellis_prefill(
        M, N, K, static_cast<int>(codebook_id), sm_count, max_slots_256,
        max_slots >= std::min(wave_ctas, total_work), block_wide, min_whole_steps);
    const int max_smem_optin = _cached_trellis_max_smem_optin(dev);
    if (block_wide && group < 128 && plan.dp_tiles > 0 &&
        !trellis_group_dp_fits(static_cast<int>(r_bits), group, max_smem_optin)) {
        plan.dp_tiles = 0;
        plan.sk_ctas = std::max(1, std::min(sm_count, max_slots_256));
    }
    TORCH_CHECK(group >= 128 || group == 0 || trellis_served_cb(codebook_id), "per-", group,
                " activation scales are built for the served codebooks (2, 3)");
    (void)stages;
    TORCH_CHECK(block_stride == 0 || plan.skinny || block_wide, "per-block activation scales past ",
                trellis_pb::kBlockScaleRows, " rows need the 256-row kernels");
    // An fp16 C is a head's logits (check_trellis_out): the skinny kernel stores it in either scale form, the 128-
    // and 256-row kernels in the per-row form.
    TORCH_CHECK(!out_f16 || plan.skinny || block_stride == 0,
                "an fp16 C past the skinny kernel's rows is built for per-row activation scales; got ", M,
                " rows with group scales");
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_CB(codebook_id, {
            if (plan.tile256) {
                const auto* a_ptr = A.data_ptr<int8_t>();
                const auto* as_ptr = a_scale.data_ptr<float>();
                const auto* w_ptr = w_main.data_ptr<uint8_t>();
                const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
                auto* p_ptr = reinterpret_cast<int*>(partials_f32.data_ptr<float>());
                auto* d_ptr = tile_done.data_ptr<int>();
                namespace tp = trellis_prefill;
                if (out_f16) {
                    if constexpr (kTrellisOutBuilt<half, R_BITS, CODEBOOK>) {
                        auto* h_ptr = reinterpret_cast<half*>(C.data_ptr<at::Half>());
                        if (dual_had) {
                            launch_trellis_prefill_256<R_BITS, true, CODEBOOK, tp::kActRow, half>(
                                plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, h_ptr, M, N, K, 0);
                        } else {
                            launch_trellis_prefill_256<R_BITS, false, CODEBOOK, tp::kActRow, half>(
                                plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, h_ptr, M, N, K, 0);
                        }
                    }
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return;
                }
                auto* c_ptr = reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>());
                // The 64- and 32-point forms are built for the served codebooks only (checked above); a discarded
                // branch of this template body is never instantiated.
                auto go = [&](auto act_c) {
                    constexpr int ACT = decltype(act_c)::value;
                    if constexpr (ACT == tp::kActBlock || kTrellisServedCb<CODEBOOK>) {
                        if (dual_had) {
                            launch_trellis_prefill_256<R_BITS, true, CODEBOOK, ACT>(
                                plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, c_ptr, M, N, K, block_stride);
                        } else {
                            launch_trellis_prefill_256<R_BITS, false, CODEBOOK, ACT>(
                                plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, c_ptr, M, N, K, block_stride);
                        }
                    }
                };
                if (block_wide && group == 128) {
                    go(std::integral_constant<int, tp::kActBlock>{});
                } else if (block_wide && group == 64) {
                    go(std::integral_constant<int, tp::kActB64>{});
                } else if (block_wide) {
                    go(std::integral_constant<int, tp::kActB32>{});
                } else if (dual_had) {
                    launch_trellis_prefill_256<R_BITS, true, CODEBOOK, tp::kActRow>(
                        plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, c_ptr, M, N, K, 0);
                } else {
                    launch_trellis_prefill_256<R_BITS, false, CODEBOOK, tp::kActRow>(
                        plan, dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, c_ptr, M, N, K, 0);
                }
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }
            if (plan.skinny) {
                auto skinny = [&](auto* c_out) {
                    launch_trellis_skinny<R_BITS, CODEBOOK>(
                        dev, stream, A.data_ptr<int8_t>(), a_scale.data_ptr<float>(), w_main.data_ptr<uint8_t>(),
                        reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                        reinterpret_cast<int*>(partials_f32.data_ptr<float>()), partials_f32.numel(),
                        tile_done.data_ptr<int>(), tile_done.numel(), c_out, M, N, K, sm_count, dual_had,
                        block_stride);
                };
                if (!out_f16) {
                    skinny(reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()));
                } else if constexpr (kTrellisOutBuilt<half, R_BITS, CODEBOOK>) {
                    skinny(reinterpret_cast<__half*>(C.data_ptr()));
                }
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }
            auto run128 = [&](auto out_c) {
                using OutT = typename decltype(out_c)::type;
                OutT* c_out = reinterpret_cast<OutT*>(C.data_ptr());
                constexpr int smem = 2 * (128 * 64 + 512 * R_BITS + 128 * 64);
                if (plan.streamk) {
                    const int num_ctas = std::min(std::min(wave_ctas, total_work), max_slots);
                    if (dual_had) {
                        _ensure_trellis_smem(trellis_2d_l16_gemm_128x128_kernel<R_BITS, true, true, CODEBOOK, OutT>, dev, smem);
                        trellis_2d_l16_gemm_128x128_kernel<R_BITS, true, true, CODEBOOK, OutT><<<num_ctas, 256, smem, stream>>>(
                            A.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
                            w_main.data_ptr<uint8_t>(),
                            reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                            partials_f32.data_ptr<float>(), tile_done.data_ptr<int>(),
                            c_out,
                            M, N, K, grid_m, grid_n, total_work);
                    } else {
                        _ensure_trellis_smem(trellis_2d_l16_gemm_128x128_kernel<R_BITS, false, true, CODEBOOK, OutT>, dev, smem);
                        trellis_2d_l16_gemm_128x128_kernel<R_BITS, false, true, CODEBOOK, OutT><<<num_ctas, 256, smem, stream>>>(
                            A.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
                            w_main.data_ptr<uint8_t>(),
                            reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                            partials_f32.data_ptr<float>(), tile_done.data_ptr<int>(),
                            c_out,
                            M, N, K, grid_m, grid_n, total_work);
                    }
                } else {
                    dim3 grid(grid_n, grid_m);
                    if (dual_had) {
                        _ensure_trellis_smem(trellis_2d_l16_gemm_128x128_kernel<R_BITS, true, false, CODEBOOK, OutT>, dev, smem);
                        trellis_2d_l16_gemm_128x128_kernel<R_BITS, true, false, CODEBOOK, OutT><<<grid, 256, smem, stream>>>(
                            A.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
                            w_main.data_ptr<uint8_t>(),
                            reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                            partials_f32.data_ptr<float>(), tile_done.data_ptr<int>(),
                            c_out,
                            M, N, K, grid_m, grid_n, total_work);
                    } else {
                        _ensure_trellis_smem(trellis_2d_l16_gemm_128x128_kernel<R_BITS, false, false, CODEBOOK, OutT>, dev, smem);
                        trellis_2d_l16_gemm_128x128_kernel<R_BITS, false, false, CODEBOOK, OutT><<<grid, 256, smem, stream>>>(
                            A.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
                            w_main.data_ptr<uint8_t>(),
                            reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                            partials_f32.data_ptr<float>(), tile_done.data_ptr<int>(),
                            c_out,
                            M, N, K, grid_m, grid_n, total_work);
                    }
                }
            };
            if (!out_f16) {
                run128(OutTag<__nv_bfloat16>{});
            } else if constexpr (kTrellisOutBuilt<half, R_BITS, CODEBOOK>) {
                run128(OutTag<half>{});
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void streamk_arbi_moe_trellis_gemv(
    at::Tensor X, at::Tensor src_idx, at::Tensor expert_ids,
    at::Tensor w_main, at::Tensor w_scale, at::Tensor C, int64_t r_bits, int64_t codebook_id)
{
    c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int M_slots = static_cast<int>(expert_ids.size(0));
    if (M_slots == 0) return;
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(C.size(1));
    dim3 grid(((N >> 4) + 7) / 8, M_slots);
    const int32_t* src_ptr = (src_idx.numel() > 0) ? src_idx.data_ptr<int32_t>() : nullptr;
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_CB(codebook_id, {
            trellis_2d_l16_moe_gemv_kernel<R_BITS, CODEBOOK><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
                src_ptr, expert_ids.data_ptr<int32_t>(),
                w_main.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
                M_slots, N, K);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The exact form's activations: kind 0 x as it is, 1 silu(gate) * up of a [M, 2K] gate_up, 2 x * sigmoid(y),
// 3 the per-head gated RMSNorm of x by y (whose rows may be strided) times weight [128].
// The past-32-row preps' sources (kind): 0 x as it is; 1 silu(gate) * up of a [M, 2K] gate_up; 2 x * sigmoid(y);
// 3 the per-head gated RMSNorm of x by y, times a [128] weight. Calls fn with the source.
template <class Fn>
static void with_prep_source(int64_t kind, const at::Tensor& x, const at::Tensor& y, const at::Tensor& weight, double eps,
                             int M, int K, Fn&& fn)
{
    TORCH_CHECK(x.is_cuda() && x.dtype() == at::kBFloat16 && x.is_contiguous(), "x must be contiguous CUDA bf16");
    TORCH_CHECK((K & 127) == 0, "K must be divisible by 128, got ", K);
    TORCH_CHECK(x.size(0) == M && x.size(1) == (kind == 1 ? 2 * K : K), "x does not match the output for kind ", kind);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    if (kind == 0) {
        fn(trellis_pb::SrcPlain{xp});
    } else if (kind == 1) {
        fn(trellis_pb::SrcSiluMul{xp});
    } else if (kind == 2) {
        TORCH_CHECK(y.dtype() == at::kBFloat16 && y.is_contiguous() && y.size(0) == M && y.size(1) == K,
                    "y must be contiguous bf16 [M, K]");
        fn(trellis_pb::SrcMulSigmoid{xp, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr())});
    } else {
        TORCH_CHECK(kind == 3, "the prep source kind must be 0..3, got ", kind);
        TORCH_CHECK(y.dtype() == at::kBFloat16 && y.size(0) == M && y.stride(-1) == 1 &&
                        ((y.dim() == 2 && y.size(1) == K) ||
                         (y.dim() == 3 && y.size(1) * y.size(2) == K && y.stride(1) == y.size(2))),
                    "y must be bf16 [M, K] or [M, H, 128] with contiguous rows of K");
        TORCH_CHECK(weight.numel() == 128 && weight.is_contiguous() &&
                        (weight.dtype() == at::kFloat || weight.dtype() == at::kBFloat16),
                    "weight must be a contiguous bf16 or fp32 [128]");
        const auto* yp = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr());
        const int64_t y_stride = y.stride(0);
        if (weight.dtype() == at::kFloat) {
            fn(trellis_pb::SrcRmsnormGated<float>{xp, yp, weight.data_ptr<float>(), static_cast<float>(eps), y_stride});
        } else {
            fn(trellis_pb::SrcRmsnormGated<__nv_bfloat16>{
                xp, yp, reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()), static_cast<float>(eps), y_stride});
        }
    }
}

void streamk_arbi_prep_exact_bf16(
    int64_t kind, at::Tensor x, at::Tensor y, at::Tensor weight, double eps, at::Tensor out)
{
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(out.is_cuda() && out.dtype() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2,
                "out must be contiguous CUDA bf16 [M, K]");
    const int M = static_cast<int>(out.size(0));
    const int K = static_cast<int>(out.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (M * (K >> 7) + 7) / 8;
    auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    with_prep_source(kind, x, y, weight, eps, M, K, [&](auto src) {
        if (M > 0) {
            auto kernel = trellis_prefill::prep_exact_bf16_kernel<decltype(src)>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream, src, o, M, K);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The finer int8 forms' prep: int8 rows [M, K] and their [K / G, S] scales, G = 32, 64 or 128 read off s_out.
void streamk_arbi_prep_group_int8(
    int64_t kind, at::Tensor x, at::Tensor y, at::Tensor weight, double eps, at::Tensor a_out, at::Tensor s_out)
{
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(a_out.is_cuda() && a_out.dtype() == at::kChar && a_out.is_contiguous() && a_out.dim() == 2,
                "a_out must be contiguous CUDA int8 [M, K]");
    const int M = static_cast<int>(a_out.size(0));
    const int K = static_cast<int>(a_out.size(1));
    TORCH_CHECK(s_out.is_cuda() && s_out.dtype() == at::kFloat && s_out.is_contiguous() && s_out.dim() == 2 &&
                    s_out.size(0) > 0 && K % s_out.size(0) == 0 && s_out.size(1) >= M,
                "s_out must be contiguous CUDA float32 [K / G, S], S at least M");
    const int G = K / static_cast<int>(s_out.size(0));
    TORCH_CHECK(G == 32 || G == 64 || G == 128, "a scale group is 32, 64 or 128 values, got ", G);
    const int S = static_cast<int>(s_out.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (M * (K >> 7) + 7) / 8;
    auto* a = reinterpret_cast<int8_t*>(a_out.data_ptr());
    float* sp = s_out.data_ptr<float>();
    namespace tp = trellis_prefill;
    with_prep_source(kind, x, y, weight, eps, M, K, [&](auto src) {
        if (M == 0) return;
        using SrcT = decltype(src);
        if (G == 32) {
            auto kernel = tp::prep_group_int8_kernel<32, SrcT>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream, src, a, sp, S, M, K);
        } else if (G == 64) {
            auto kernel = tp::prep_group_int8_kernel<64, SrcT>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream, src, a, sp, S, M, K);
        } else {
            auto kernel = tp::prep_group_int8_kernel<128, SrcT>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream, src, a, sp, S, M, K);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Convenience online H_128 + dynamic INT8 activation prep (bit-exact with arbi-serve's prep_group_int8).
// Returns (a_i8 [M, K] int8, a_scale [K / group_size, s_stride] float32) ready for dense_trellis_zerodrain.
std::tuple<at::Tensor, at::Tensor> streamk_arbi_prep_h128_int8(at::Tensor x, int64_t group_size)
{
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "prep_h128_int8 expects a contiguous 2D CUDA bfloat16 tensor [M, K]");
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "prep_h128_int8 group_size must be 32, 64, or 128, got ", group_size);
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK((K & 127) == 0, "prep_h128_int8 requires K divisible by 128, got ", K);
    int64_t s_stride;
    if (group_size == 128 && M <= 16) {
        s_stride = 16;
    } else if (group_size == 128 && M <= 32) {
        s_stride = 32;
    } else {
        s_stride = (M + 3) & ~int64_t(3);
    }
    at::Tensor a_out = at::empty({M, K}, x.options().dtype(at::kChar));
    at::Tensor s_out = at::empty({K / group_size, s_stride}, x.options().dtype(at::kFloat));
    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int blocks = static_cast<int>((M * (K >> 7) + 7) / 8);
        auto* a = a_out.data_ptr<int8_t>();
        float* sp = s_out.data_ptr<float>();
        trellis_pb::SrcPlain src{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr())};
        namespace tp = trellis_prefill;
        if (group_size == 32) {
            auto kernel = tp::prep_group_int8_kernel<32, trellis_pb::SrcPlain>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream,
                src, a, sp, static_cast<int>(s_stride), static_cast<int>(M), static_cast<int>(K));
        } else if (group_size == 64) {
            auto kernel = tp::prep_group_int8_kernel<64, trellis_pb::SrcPlain>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream,
                src, a, sp, static_cast<int>(s_stride), static_cast<int>(M), static_cast<int>(K));
        } else {
            auto kernel = tp::prep_group_int8_kernel<128, trellis_pb::SrcPlain>;
            ARBI_PDL_LAUNCH(kernel, dim3(blocks), dim3(256), 0, stream,
                src, a, sp, static_cast<int>(s_stride), static_cast<int>(M), static_cast<int>(K));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {a_out, s_out};
}

std::tuple<at::Tensor, at::Tensor> streamk_arbi_prep_h128_int8_meta(at::Tensor x, int64_t group_size)
{
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t s_stride = (group_size == 128 && M <= 16) ? 16
                           : (group_size == 128 && M <= 32) ? 32
                           : ((M + 3) & ~int64_t(3));
    return {
        at::empty({M, K}, x.options().dtype(at::kChar)),
        at::empty({K / group_size, s_stride}, x.options().dtype(at::kFloat)),
    };
}

// Every tile streams, one CTA an SM: each CTA's range needs one 256x128 partial slot and one flag.
void streamk_arbi_dense_trellis_exact_gemm(
    at::Tensor A, at::Tensor w_main, at::Tensor w_scale, at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, bool dual_had, int64_t codebook_id)
{
    c10::cuda::CUDAGuard guard(A.device());
    TORCH_CHECK(A.is_cuda() && A.dtype() == at::kBFloat16 && A.is_contiguous(), "A must be contiguous CUDA bf16");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int dev = A.get_device();
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(C.size(1));
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0, "exact trellis GEMM needs K and N divisible by 128");
    if (M == 0) return;
    namespace tp = trellis_prefill;
    const int grid_m = (M + tp::kTileM - 1) / tp::kTileM;
    const int grid_n = N / tp::kTileN;
    const int64_t work = static_cast<int64_t>(grid_m) * grid_n * (K >> 5);
    const int64_t slots = std::min<int64_t>(partials_f32.numel() / (tp::kTileM * tp::kTileN), tile_done.numel());
    const int ctas = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>(std::min<int64_t>(_cached_trellis_sm_count(dev), work), slots)));
    const auto* a_ptr = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
    const auto* w_ptr = w_main.data_ptr<uint8_t>();
    const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
    auto* p_ptr = reinterpret_cast<int*>(partials_f32.data_ptr<float>());
    auto* d_ptr = tile_done.data_ptr<int>();
    auto* c_ptr = reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>());
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_CB(codebook_id, {
            constexpr int smem = tp::exact_smem_bytes<R_BITS>();
            auto kernel = dual_had ? tp::gemm_exact_kernel<R_BITS, true, CODEBOOK>
                                   : tp::gemm_exact_kernel<R_BITS, false, CODEBOOK>;
            _ensure_trellis_smem(kernel, dev, smem);
            kernel<<<ctas, tp::kThreads, smem, stream>>>(
                a_ptr, w_ptr, ws_ptr, p_ptr, d_ptr, c_ptr, M, N, K, grid_m, grid_n);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int TILE_M, int R_BITS, bool DUAL_HAD, bool STREAMK, bool BLOCK_SCALE, int CODEBOOK, class OutT>
static void launch_nt_short(
    int dev, cudaStream_t stream,
    const int8_t* A, const float* a_scale, const uint8_t* w_main, const half* w_scale,
    float* partials_f32, int64_t partial_elems, int* tile_done, int64_t done_count,
    OutT* C, int M, int N, int K, int sm_count, int a_scale_stride)
{
    namespace sp = short_prefill;
    constexpr int smem = sp::nt_smem_bytes<TILE_M, R_BITS>();
    const int grid_m = (M + TILE_M - 1) / TILE_M;
    const int grid_n = (N + 127) / 128;
    const int k_tiles = K >> 6;
    const int total_work = grid_m * grid_n * k_tiles;
    auto kernel = sp::trellis_gemm_nt_kernel<TILE_M, R_BITS, DUAL_HAD, STREAMK, BLOCK_SCALE, CODEBOOK, OutT>;
    _ensure_trellis_smem(kernel, dev, smem);
    if constexpr (STREAMK) {
        const int max_slots = static_cast<int>(std::min<int64_t>(partial_elems / (TILE_M * 128), done_count));
        const int num_ctas = std::max(1, std::min(std::min(sm_count * 2, total_work), max_slots));
        kernel<<<num_ctas, 256, smem, stream>>>(
            A, a_scale, w_main, w_scale, partials_f32, tile_done, C, M, N, K, grid_m, grid_n, total_work, a_scale_stride);
    } else {
        dim3 grid(grid_n, grid_m);
        kernel<<<grid, 256, smem, stream>>>(
            A, a_scale, w_main, w_scale, partials_f32, tile_done, C, M, N, K, grid_m, grid_n, total_work, a_scale_stride);
    }
}

template <int TILE_M, int R_BITS, bool DUAL_HAD, bool STREAMK, bool BLOCK_SCALE, int CODEBOOK, class OutT>
static void launch_tr_short(
    int dev, cudaStream_t stream,
    const int8_t* A, const float* a_scale, const uint8_t* w_main, const half* w_scale,
    float* partials_f32, int64_t partial_elems, int* tile_done, int64_t done_count,
    OutT* C, int M, int N, int K, int sm_count, int a_scale_stride)
{
    namespace sp = short_prefill;
    constexpr int smem = sp::tr_smem_bytes<TILE_M, R_BITS>();
    const int grid_m = (M + TILE_M - 1) / TILE_M;
    const int grid_n = (N + 127) / 128;
    const int k_tiles = K >> 6;
    const int total_work = grid_m * grid_n * k_tiles;
    auto kernel = sp::trellis_gemm_transposed_kernel<TILE_M, R_BITS, DUAL_HAD, STREAMK, BLOCK_SCALE, CODEBOOK, OutT>;
    _ensure_trellis_smem(kernel, dev, smem);
    if constexpr (STREAMK) {
        const int max_slots = static_cast<int>(std::min<int64_t>(partial_elems / (TILE_M * 128), done_count));
        const int wave_mult = (TILE_M == 32) ? 2 : 2;
        const int step_cap = std::max(sm_count, total_work / 8);
        const int num_ctas = std::max(1, std::min(std::min(std::min(sm_count * wave_mult, step_cap), total_work), max_slots));
        kernel<<<num_ctas, 256, smem, stream>>>(
            A, a_scale, w_main, w_scale, partials_f32, tile_done, C, M, N, K, grid_m, grid_n, total_work, a_scale_stride);
    } else {
        dim3 grid(grid_n, grid_m);
        kernel<<<grid, 256, smem, stream>>>(
            A, a_scale, w_main, w_scale, partials_f32, tile_done, C, M, N, K, grid_m, grid_n, total_work, a_scale_stride);
    }
}

static void dispatch_short_prefill_variant(
    int variant, int dev, cudaStream_t stream,
    const int8_t* a_ptr, const float* as_ptr, const uint8_t* w_ptr, const half* ws_ptr,
    float* p_ptr, int64_t p_elems, int* d_ptr, int64_t d_cnt, __nv_bfloat16* c_ptr,
    int M, int N, int K, int sm_count, int a_scale_stride,
    int64_t r_bits, bool dual_had, int64_t codebook_id, bool is_block)
{
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_SERVED_CB(codebook_id, {
            auto run = [&](auto dh_c, auto blk_c) {
                constexpr bool DH = decltype(dh_c)::value;
                constexpr bool BLK = decltype(blk_c)::value;
                if (variant == 2) {
                    launch_nt_short<128, R_BITS, DH, false, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else if (variant == 3) {
                    launch_nt_short<128, R_BITS, DH, true, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else if (variant == 4) {
                    launch_tr_short<32, R_BITS, DH, false, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else if (variant == 5) {
                    launch_tr_short<32, R_BITS, DH, true, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else if (variant == 6) {
                    launch_tr_short<64, R_BITS, DH, false, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else if (variant == 7) {
                    launch_tr_short<64, R_BITS, DH, true, BLK, CODEBOOK, __nv_bfloat16>(
                        dev, stream, a_ptr, as_ptr, w_ptr, ws_ptr, p_ptr, p_elems, d_ptr, d_cnt, c_ptr, M, N, K, sm_count, a_scale_stride);
                } else {
                    TORCH_CHECK(false, "unknown dense_trellis_zerodrain_variant: ", variant);
                }
            };
            if (dual_had && is_block) run(std::true_type{}, std::true_type{});
            else if (dual_had && !is_block) run(std::true_type{}, std::false_type{});
            else if (!dual_had && is_block) run(std::false_type{}, std::true_type{});
            else run(std::false_type{}, std::false_type{});
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void streamk_arbi_dense_trellis_zerodrain(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, int64_t stages, bool dual_had, int64_t codebook_id)
{
    streamk_arbi_dense_trellis_zerodrain_impl(
        A, a_scale, w_main, w_scale, partials_f32, tile_done, C, r_bits, stages, dual_had, codebook_id, 0);
}

void streamk_arbi_dense_trellis_zerodrain_variant(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, int64_t stages, bool dual_had, int64_t codebook_id, int64_t variant)
{
    streamk_arbi_dense_trellis_zerodrain_impl(
        A, a_scale, w_main, w_scale, partials_f32, tile_done, C, r_bits, stages, dual_had, codebook_id, variant);
}

void streamk_arbi_dense_trellis_zerodrain_variant_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    int64_t, int64_t, bool, int64_t, int64_t) {}

void streamk_arbi_trellis_dequant_meta(at::Tensor, at::Tensor, int64_t, int64_t) {}
void streamk_arbi_dense_trellis_zerodrain_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    int64_t, int64_t, bool, int64_t) {}
void streamk_arbi_prep_exact_bf16_meta(int64_t, at::Tensor, at::Tensor, at::Tensor, double, at::Tensor) {}
void streamk_arbi_prep_group_int8_meta(int64_t, at::Tensor, at::Tensor, at::Tensor, double, at::Tensor, at::Tensor) {}
void streamk_arbi_dense_trellis_exact_gemm_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, bool, int64_t) {}
void streamk_arbi_moe_trellis_gemv_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t) {}

}  // namespace arbi::streamk

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def("trellis_dequant(Tensor w_main, Tensor(a!) out_i8, int r_bits, int codebook_id=3) -> ()");
    m.def(
        "dense_trellis_zerodrain(Tensor A, Tensor a_scale, Tensor w_main, Tensor w_scale, "
        "Tensor(a!) partials_f32, Tensor(b!) tile_done, Tensor(c!) C, "
        "int r_bits, int stages, bool dual_had, int codebook_id=3) -> ()");
    m.def(
        "dense_trellis_zerodrain_variant(Tensor A, Tensor a_scale, Tensor w_main, Tensor w_scale, "
        "Tensor(a!) partials_f32, Tensor(b!) tile_done, Tensor(c!) C, "
        "int r_bits, int stages, bool dual_had, int codebook_id, int variant) -> ()");
    m.def("prep_exact_bf16(int kind, Tensor x, Tensor y, Tensor weight, float eps, Tensor(a!) out) -> ()");
    m.def("prep_group_int8(int kind, Tensor x, Tensor y, Tensor weight, float eps, Tensor(a!) a_out, Tensor(b!) s_out) -> ()");
    m.def("prep_h128_int8(Tensor x, int group_size=128) -> (Tensor, Tensor)");
    m.def(
        "dense_trellis_exact_gemm(Tensor A, Tensor w_main, Tensor w_scale, "
        "Tensor(a!) partials_f32, Tensor(b!) tile_done, Tensor(c!) C, "
        "int r_bits, bool dual_had, int codebook_id=3) -> ()");
    m.def(
        "moe_trellis_gemv(Tensor X, Tensor src_idx, Tensor expert_ids, Tensor w_main, "
        "Tensor w_scale, Tensor(a!) C, int r_bits, int codebook_id=3) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("trellis_dequant", &arbi::streamk::streamk_arbi_trellis_dequant);
    m.impl("dense_trellis_zerodrain", &arbi::streamk::streamk_arbi_dense_trellis_zerodrain);
    m.impl("dense_trellis_zerodrain_variant", &arbi::streamk::streamk_arbi_dense_trellis_zerodrain_variant);
    m.impl("prep_exact_bf16", &arbi::streamk::streamk_arbi_prep_exact_bf16);
    m.impl("prep_group_int8", &arbi::streamk::streamk_arbi_prep_group_int8);
    m.impl("prep_h128_int8", &arbi::streamk::streamk_arbi_prep_h128_int8);
    m.impl("dense_trellis_exact_gemm", &arbi::streamk::streamk_arbi_dense_trellis_exact_gemm);
    m.impl("moe_trellis_gemv", &arbi::streamk::streamk_arbi_moe_trellis_gemv);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("trellis_dequant", &arbi::streamk::streamk_arbi_trellis_dequant_meta);
    m.impl("dense_trellis_zerodrain", &arbi::streamk::streamk_arbi_dense_trellis_zerodrain_meta);
    m.impl("dense_trellis_zerodrain_variant", &arbi::streamk::streamk_arbi_dense_trellis_zerodrain_variant_meta);
    m.impl("prep_exact_bf16", &arbi::streamk::streamk_arbi_prep_exact_bf16_meta);
    m.impl("prep_group_int8", &arbi::streamk::streamk_arbi_prep_group_int8_meta);
    m.impl("prep_h128_int8", &arbi::streamk::streamk_arbi_prep_h128_int8_meta);
    m.impl("dense_trellis_exact_gemm", &arbi::streamk::streamk_arbi_dense_trellis_exact_gemm_meta);
    m.impl("moe_trellis_gemv", &arbi::streamk::streamk_arbi_moe_trellis_gemv_meta);
}
