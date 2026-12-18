// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The trellis decode ops of the streamk arbi extension (registered in streamk_arbi_ops.cu): dense_trellis_decode_i8_tc
// (the decode ring, the cold GEMVs and the in-kernel-staging GEMM, up to 16 rows) and dense_trellis_decode_prepped
// (the ring over a fused prologue's int8 rows), with the next-head prefetch links between ring launches.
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
#include <unordered_map>

#include "dense/streamk/_streamk_arbi_trellis_common.cuh"
#include "dense/streamk/_streamk_arbi_trellis_ops.h"
#include "dense/streamk/_streamk_decode_ring.cuh"
#include "dense/streamk/_streamk_trellis_loader.cuh"

namespace arbi::streamk {

// Which ring launch follows which, learned from the launches themselves: each ring launch links the previous one
// on its device to its own weights, and gets the share heads of the launch that followed it last time, for its
// kernel to prefetch into L2 (ring::NextHeads). A model's GEMVs run in the same order every step, so the
// eager warmup a graph capture follows has linked them before the capture bakes the links into the graph, and no
// model code names its successor. A link holds weak references: a freed weight is never prefetched nor kept, and
// a link whose weights moved is dropped. A wrong successor (another model's launch, the next step's first GEMV)
// costs only the L2 lines it pulls. Each launch states its own share heads as its launcher plans its grid, so a
// ring over prepared rows (one CTA a SM) is prefetched where its shares start.
namespace trellis_next {

using WeakStorage = c10::weak_intrusive_ptr<c10::StorageImpl>;

struct Link {
    WeakStorage key;
    WeakStorage w;
    ring::NextHeads heads;
};

struct Prev {
    const void* key = nullptr;
    WeakStorage st{c10::intrusive_ptr<c10::StorageImpl>()};
};

inline bool holds(const c10::intrusive_ptr<c10::StorageImpl>& st, const void* p)
{
    const auto* base = static_cast<const uint8_t*>(st->data());
    const auto* q = static_cast<const uint8_t*>(p);
    return q >= base && q < base + st->nbytes();
}

// ``mine``: this launch's own share heads (its loader's heads_layout at its grid), for the launch before it.
inline ring::NextHeads step(const at::Tensor& w, const ring::NextHeads& mine, int dev)
{
    static std::mutex mu;
    static std::unordered_map<const void*, Link> links;
    static std::unordered_map<int, Prev> prev;
    const void* key = w.data_ptr();
    const c10::Storage& storage = w.storage();
    std::lock_guard<std::mutex> lock(mu);
    Prev& pv = prev[dev];
    if (pv.key != nullptr && pv.key != key && !pv.st.expired()) {
        links.insert_or_assign(pv.key, Link{pv.st, storage.getWeakStorageImpl(), mine});
    }
    pv.key = key;
    pv.st = storage.getWeakStorageImpl();
    if (links.size() > 4096) {
        for (auto it = links.begin(); it != links.end();) it = it->second.key.expired() || it->second.w.expired() ? links.erase(it) : std::next(it);
    }
    const auto it = links.find(key);
    if (it == links.end()) return {};
    const Link& l = it->second;
    const auto k_alive = l.key.lock();
    const auto w_alive = l.w.lock();
    if (!k_alive || k_alive.get() != storage.unsafeGetStorageImpl() || !w_alive || !holds(w_alive, l.heads.at.w)) {
        links.erase(it);
        return {};
    }
    return l.heads;
}

}  // namespace trellis_next

// One decode ring launch over arbi trellis weights: R bits a pair, codebook CB, ROWS rows.
template <int R_BITS, int CB, int ROWS, typename OutT>
static void launch_trellis_ring(
    const at::Tensor& w_main, const half* ws_ptr, const __nv_bfloat16* X_ptr, float* part_ptr, int* done_ptr,
    OutT* C_ptr, int N, int K, bool dual_had, int dev, int sms, cudaStream_t stream)
{
    const auto* W_ptr = w_main.data_ptr<uint8_t>();
    const ring::NextHeads next = trellis_next::step(
        w_main, ring::next_heads(ArbiTrellisWeightLoader<R_BITS, CB>::heads_layout(W_ptr, N, K), N, K, sms), dev);
    const bool launched = dual_had
        ? launch_decode_ring<ArbiTrellisWeightLoader<R_BITS, CB, true>, ROWS>(
              {W_ptr, ws_ptr}, X_ptr, part_ptr, done_ptr, C_ptr, N, K, sms, stream, next)
        : launch_decode_ring<ArbiTrellisWeightLoader<R_BITS, CB, false>, ROWS>(
              {W_ptr, ws_ptr}, X_ptr, part_ptr, done_ptr, C_ptr, N, K, sms, stream, next);
    TORCH_CHECK(launched, "trellis decode ring: ", ROWS, " rows of ", N, " x ", K, " stage past the block's shared memory");
}

template <bool ORDERED, typename OutT>
void launch_trellis_decode(
    at::Tensor X, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done, at::Tensor C,
    int64_t r_bits, int64_t ctas_per_sm, bool dual_had, int64_t codebook_id)
{
    c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int dev = X.get_device();
    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(C.size(1));
    const int num_n_tiles = (N + 127) / 128;
    const int n_k128 = K >> 7;
    const int sm_count = _cached_trellis_sm_count(dev);

    TORCH_CHECK(M >= 1 && M <= 16 && N > 0 && N % 16 == 0 && K > 0 && K % 128 == 0,
                "invalid trellis decode geometry");
    const int waves = M <= 8 && N % 128 == 0 ? 3 : static_cast<int>(ctas_per_sm);
    const int slots = ORDERED
        ? num_n_tiles + std::max(num_n_tiles, std::min(waves * sm_count, num_n_tiles * n_k128))
        : num_n_tiles;
    TORCH_CHECK(waves > 0 && partials_f32.numel() >= int64_t(slots) * M * 128 &&
                tile_done.numel() >= num_n_tiles && partials_f32.is_contiguous() &&
                tile_done.is_contiguous() && partials_f32.device() == X.device() &&
                tile_done.device() == X.device(), "invalid trellis decode workspace");

    if (!ORDERED && M == 1 && (N & 127) == 0) {
        const auto* X_ptr = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
        auto* C_ptr = reinterpret_cast<OutT*>(C.data_ptr());
        const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
        DISPATCH_TRELLIS_R(r_bits, {
            DISPATCH_TRELLIS_CB(codebook_id, {
                if constexpr (kTrellisOutBuilt<OutT, R_BITS, CODEBOOK>) {
                    launch_trellis_ring<R_BITS, CODEBOOK, 1>(w_main, ws_ptr, X_ptr, partials_f32.data_ptr<float>(),
                        tile_done.data_ptr<int>(), C_ptr, N, K, dual_had, dev, sm_count, stream);
                }
            });
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Two to seven rows take the same stream-K ring, built for the served codebook only. On sm_89 its equal
    // shares and in-flight rings beat the cold GEMV's per-tile CTAs wherever the tiles are few enough to
    // leave that grid a tail, and below 8 bits on wide N too. Wide N at 8 bits and up keeps the cold GEMV,
    // whose one CTA a tile already balances. More rows mean more decode work a weight byte, which the
    // ring's register budget pays for: three rows gain only to 9 bits, four only at 6 and below, except on
    // short shares, where the other routes' fixed costs (the cold GEMV's tail, the row GEMV's, the skinny
    // GEMM's separate prep) weigh more: there the ring keeps five rows from 6 bits and seven from 7 bits
    // (trellis_ring_rows in _arbi_ops_trellis.py routes those rows here). sm_86's decode is bound by its
    // ALUs well below its DRAM speed, and there the ring's leaner step wins at every width up to four rows.
    const int ring_cc = _cached_trellis_cc(dev);
    if (!ORDERED && M >= 2 && M <= 7 && (N & 127) == 0 && trellis_served_cb(codebook_id) &&
        (ring_cc == 89 || ring_cc == 86)) {
        const bool wide = num_n_tiles >= sm_count * 2;
        const bool short_shares = ring::short_shares(N, K, sm_count);
        bool served = false;
        DISPATCH_TRELLIS_R(r_bits, { DISPATCH_TRELLIS_SERVED_CB(codebook_id, {
            const bool take = ring_cc == 86
                ? M <= 4
                : (short_shares && R_BITS >= 6 && (M <= 5 || R_BITS >= 7)) ||
                      (M <= 4 && !(wide && R_BITS >= 8) && (M == 2 || (M == 3 && R_BITS <= 9) || R_BITS <= 6));
            if (take && kTrellisOutBuilt<OutT, R_BITS, CODEBOOK>) {
                const auto* X_ptr = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
                const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
                auto* C_ptr = reinterpret_cast<OutT*>(C.data_ptr());
                float* part_ptr = partials_f32.data_ptr<float>();
                int* done_ptr = tile_done.data_ptr<int>();
                auto go = [&](auto rows_c) {
                    if constexpr (kTrellisOutBuilt<OutT, R_BITS, CODEBOOK>) {
                        launch_trellis_ring<R_BITS, CODEBOOK, decltype(rows_c)::value>(
                            w_main, ws_ptr, X_ptr, part_ptr, done_ptr, C_ptr, N, K, dual_had, dev, sm_count, stream);
                        served = true;
                    }
                };
                switch (M) {
                    case 2: go(std::integral_constant<int, 2>{}); break;
                    case 3: go(std::integral_constant<int, 3>{}); break;
                    case 4: go(std::integral_constant<int, 4>{}); break;
                    case 5: if constexpr (R_BITS >= 6) go(std::integral_constant<int, 5>{}); break;
                    case 6: if constexpr (R_BITS >= 7) go(std::integral_constant<int, 6>{}); break;
                    case 7: if constexpr (R_BITS >= 7) go(std::integral_constant<int, 7>{}); break;
                    default: break;
                }
            }
        }); });
        if (served) {
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }

    // Fast cold-HBM 915 GB/s LDG.CS.128 + __dp4a warp-GEMV path for M in {1..8}, ALL R in {6..10}:
    if (M >= 1 && M <= 8 && (N & 127) == 0 && (K & 127) == 0) {
        const auto* X_ptr = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
        const auto* W_ptr = w_main.data_ptr<uint8_t>();
        const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
        auto* part_ptr = partials_f32.data_ptr<float>();
        auto* done_ptr = tile_done.data_ptr<int>();
        auto* C_ptr = reinterpret_cast<OutT*>(C.data_ptr());
        #define LAUNCH_COLD_GEMV(MF) do { \
            if (dual_had) { \
                trellis_r8_cold_gemv_dp4a_kernel<ORDERED, MF, true, CODEBOOK, R_BITS, OutT><<<grid, 256, 0, stream>>>( \
                    X_ptr, W_ptr, ws_ptr, part_ptr, done_ptr, C_ptr, N, K, split_k, MF); \
            } else { \
                trellis_r8_cold_gemv_dp4a_kernel<ORDERED, MF, false, CODEBOOK, R_BITS, OutT><<<grid, 256, 0, stream>>>( \
                    X_ptr, W_ptr, ws_ptr, part_ptr, done_ptr, C_ptr, N, K, split_k, MF); \
            } \
        } while (0)
        DISPATCH_TRELLIS_R(r_bits, {
            DISPATCH_TRELLIS_CB(codebook_id, { if constexpr (kTrellisOutBuilt<OutT, R_BITS, CODEBOOK>) {
                // Both rules below hold only where the SMs outrun DRAM (sm_89). On sm_86 these kernels
                // are bound by their decode work, which the cold GEMV and a third CTA a SM hide better.
                const bool sm89 = _cached_trellis_cc(dev) == 89;
                // Below 8 bits a tile's whole K per CTA (the cold GEMV's grid on wide N) cannot decode
                // as fast as its few bytes arrive, so wide N takes the stream-K shares from 2 rows.
                const bool streamk_rows =
                    M >= 5 || (!ORDERED && sm89 && R_BITS < 8 && num_n_tiles >= sm_count * 2);
                if (streamk_rows) {
                    const int total_work = num_n_tiles * n_k128;
                    // Two CTAs a SM from 8 bits: their longer shares end fewer tile segments (fewer
                    // partial-sum atomics and arrival chains) and still keep DRAM busy; narrower steps
                    // carry fewer bytes and need a third CTA's loads in flight. The ordered reduction
                    // keeps the grid its scratch is sized for.
                    const int per_sm = (!ORDERED && sm89 && R_BITS >= 8) ? 2 : 3;
                    const int num_ctas = std::min(sm_count * per_sm, total_work);
                    if (dual_had) {
                        trellis_r8_cold_gemv_streamk_m8_kernel<ORDERED, true, CODEBOOK, R_BITS, OutT><<<num_ctas, 256, 0, stream>>>(
                            X_ptr, W_ptr, ws_ptr, part_ptr, done_ptr, C_ptr, N, K, total_work, M);
                    } else {
                        trellis_r8_cold_gemv_streamk_m8_kernel<ORDERED, false, CODEBOOK, R_BITS, OutT><<<num_ctas, 256, 0, stream>>>(
                            X_ptr, W_ptr, ws_ptr, part_ptr, done_ptr, C_ptr, N, K, total_work, M);
                    }
                } else {
                    int split_k;
                    if (num_n_tiles >= sm_count * 2) {
                        split_k = (M == 1) ? std::min(n_k128, 2) : 1;
                    } else {
                        split_k = std::max(1, std::min(n_k128, std::min(6, (sm_count * 3) / num_n_tiles)));
                    }
                    dim3 grid(num_n_tiles, split_k);
                    switch (M) {
                        case 1: LAUNCH_COLD_GEMV(1); break;
                        case 2: LAUNCH_COLD_GEMV(2); break;
                        case 3: LAUNCH_COLD_GEMV(3); break;
                        case 4: LAUNCH_COLD_GEMV(4); break;
                    }
                }
            } });
        });
        #undef LAUNCH_COLD_GEMV
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const int total_work = num_n_tiles * n_k128;
    const int num_ctas = std::min(sm_count * static_cast<int>(ctas_per_sm), total_work);
    DISPATCH_TRELLIS_R(r_bits, {
        DISPATCH_TRELLIS_CB(codebook_id, { if constexpr (kTrellisOutBuilt<OutT, R_BITS, CODEBOOK>) {
            constexpr int smem = TrellisDecodeI8Smem<R_BITS>::kBytes;
            _ensure_trellis_smem(trellis_2d_l16_dense_decode_i8_tc_kernel<ORDERED, R_BITS, CODEBOOK, OutT>, dev, smem);
            trellis_2d_l16_dense_decode_i8_tc_kernel<ORDERED, R_BITS, CODEBOOK, OutT><<<num_ctas, 256, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
                w_main.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>()),
                partials_f32.data_ptr<float>(), tile_done.data_ptr<int>(),
                reinterpret_cast<OutT*>(C.data_ptr()),
                M, N, K, num_n_tiles, total_work, dual_had);
        } });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void streamk_arbi_dense_trellis_decode_i8_tc(
    at::Tensor X, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done, at::Tensor C,
    int64_t r_bits, int64_t ctas_per_sm, bool dual_had, int64_t codebook_id, bool ordered)
{
    check_trellis_out(C, r_bits, codebook_id);
    const auto launch = C.dtype() == at::kHalf
        ? (ordered ? launch_trellis_decode<true, __half> : launch_trellis_decode<false, __half>)
        : (ordered ? launch_trellis_decode<true, __nv_bfloat16> : launch_trellis_decode<false, __nv_bfloat16>);
    launch(X, w_main, w_scale, partials_f32, tile_done, C, r_bits, ctas_per_sm, dual_had, codebook_id);
}

// Rows prepared upstream (a fused prologue's int8 rows, rotated, with their per-block scales [K / 128, 16 or 32])
// through the decode ring at one CTA a SM: a CTA that stages nothing takes fewer, longer shares. ``body`` 0 is the
// DP4A ring built for 1, 2 or 4 rows (up to 4 rows), 1 and 2 the int8 MMA ring built for 8 and 16 rows. Built for
// the served codebook and the rates whose decode routes were measured (_PREPPED_RATES in _arbi_ops_trellis.py);
// the launch links into trellis_next as the served ring's do.
template <int R_BITS, int CB, bool DUAL, int ROWS, RingBody BODY, typename OutT>
static void launch_trellis_ring_prepped(
    const at::Tensor& w_main, const half* ws_ptr, const int8_t* a_ptr, const float* xs, int xs_stride, int M,
    float* part_ptr, int* done_ptr, OutT* C_ptr, int N, int K, int dev, int sms, cudaStream_t stream)
{
    using L = ArbiTrellisWeightLoader<R_BITS, CB, DUAL>;
    const auto* W_ptr = w_main.data_ptr<uint8_t>();
    const int nk = K >> 7, total = (N >> 7) * nk;
    const ring::NextHeads mine{L::heads_layout(W_ptr, N, K), nk, total, std::min(total, sms), ring::kNextHeadUnits};
    const ring::NextHeads next = trellis_next::step(w_main, mine, dev);
    const bool launched = launch_decode_ring_prepped<L, ROWS, BODY, 1>(
        L{W_ptr, ws_ptr}, a_ptr, xs, xs_stride, M, part_ptr, done_ptr, C_ptr, N, K, sms, 1, stream, next);
    TORCH_CHECK(launched, "trellis prepared-row ring: ", M, " rows of ", N, " x ", K, " did not plan");
}

void streamk_arbi_dense_trellis_decode_prepped(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done, at::Tensor C,
    int64_t r_bits, int64_t body, bool dual_had, int64_t codebook_id)
{
    c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int dev = A.get_device();
    TORCH_CHECK(A.is_cuda() && A.dtype() == at::kChar && A.is_contiguous() && A.dim() == 2,
                "A must be contiguous CUDA int8 [M, K]");
    TORCH_CHECK(C.is_cuda() && C.is_contiguous() && C.dim() == 2, "C must be contiguous CUDA [M, N]");
    check_trellis_out(C, r_bits, codebook_id);
    TORCH_CHECK(a_scale.is_cuda() && a_scale.dtype() == at::kFloat, "a_scale must be CUDA float32");
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(C.size(1));
    TORCH_CHECK(C.size(0) == M && w_scale.numel() == N && w_scale.dtype() == at::kHalf,
                "C [M, N] and w_scale [N] fp16 must agree with A");
    TORCH_CHECK(trellis_served_cb(codebook_id),
                "the prepared-row ring is built for the served codebooks (2, 3) only, got ", codebook_id);
    TORCH_CHECK(M >= 1 && M <= 16 && N % 128 == 0 && K % 128 == 0, "invalid prepared-row decode geometry ", M, " x ",
                N, " x ", K);
    TORCH_CHECK(body >= 0 && body <= 2, "body must be 0 (DP4A), 1 (int8 MMA, 8 rows) or 2 (int8 MMA, 16 rows)");
    const int rows_built = body == 0 ? (M <= 1 ? 1 : M <= 2 ? 2 : 4) : body == 1 ? 8 : 16;
    TORCH_CHECK(M <= rows_built, M, " rows past the build's ", rows_built);
    const int S = block_scale_stride(a_scale, M, K);
    TORCH_CHECK(S > 0, "the prepared-row ring reads per-block scales [K / 128, S]");
    const int tiles = N >> 7;
    TORCH_CHECK(partials_f32.is_contiguous() && tile_done.is_contiguous() &&
                    partials_f32.numel() >= int64_t(tiles) * rows_built * 128 && tile_done.numel() >= tiles &&
                    partials_f32.device() == A.device() && tile_done.device() == A.device(),
                "invalid prepared-row decode workspace: ", tiles, " x ", rows_built, " x 128 partials and ", tiles,
                " flags");
    const int sms = _cached_trellis_sm_count(dev);
    const auto* ws_ptr = reinterpret_cast<const half*>(w_scale.data_ptr<at::Half>());
    const auto* a_ptr = A.data_ptr<int8_t>();
    const float* xs = a_scale.data_ptr<float>();
    float* part_ptr = partials_f32.data_ptr<float>();
    int* done_ptr = tile_done.data_ptr<int>();
    const bool fp16_out = C.dtype() == at::kHalf;
    auto go = [&](auto r_c, auto cb_c, auto dual_c) {
        constexpr int R = decltype(r_c)::value;
        constexpr int CB = decltype(cb_c)::value;
        constexpr bool D = decltype(dual_c)::value;
        auto run = [&](auto rows_c, auto body_c) {
            constexpr int ROWS = decltype(rows_c)::value;
            constexpr RingBody BODY = decltype(body_c)::value;
            if (fp16_out) {
                launch_trellis_ring_prepped<R, CB, D, ROWS, BODY>(w_main, ws_ptr, a_ptr, xs, S, M, part_ptr,
                                                                 done_ptr, reinterpret_cast<__half*>(C.data_ptr()),
                                                                 N, K, dev, sms, stream);
            } else {
                launch_trellis_ring_prepped<R, CB, D, ROWS, BODY>(
                    w_main, ws_ptr, a_ptr, xs, S, M, part_ptr, done_ptr,
                    reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), N, K, dev, sms, stream);
            }
        };
        using DP4A = std::integral_constant<RingBody, RingBody::DP4A>;
        using MMA = std::integral_constant<RingBody, RingBody::I8_MMA>;
        switch (rows_built) {
            case 1: run(std::integral_constant<int, 1>{}, DP4A{}); break;
            case 2: run(std::integral_constant<int, 2>{}, DP4A{}); break;
            case 4: run(std::integral_constant<int, 4>{}, DP4A{}); break;
            case 8: run(std::integral_constant<int, 8>{}, MMA{}); break;
            default: run(std::integral_constant<int, 16>{}, MMA{}); break;
        }
    };
    auto by_dual = [&](auto r_c) {
        auto by_cb = [&](auto cb_c) {
            if (dual_had) go(r_c, cb_c, std::true_type{});
            else go(r_c, cb_c, std::false_type{});
        };
        using W20 = std::integral_constant<int, trellis_detail::kCbW20LloydTb>;
        using W24 = std::integral_constant<int, trellis_detail::kCbGauss256W>;
        if (codebook_id == trellis_detail::kCbW20LloydTb) by_cb(W20{});
        else by_cb(W24{});
    };
    switch (r_bits) {
        case 7: by_dual(std::integral_constant<int, 7>{}); break;
        case 8: by_dual(std::integral_constant<int, 8>{}); break;
        case 9: by_dual(std::integral_constant<int, 9>{}); break;
        default: TORCH_CHECK(false, "the prepared-row ring is built for rates 7, 8 and 9, got ", r_bits);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void streamk_arbi_dense_trellis_decode_i8_tc_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    int64_t, int64_t, bool, int64_t, bool) {}
void streamk_arbi_dense_trellis_decode_prepped_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    int64_t, int64_t, bool, int64_t) {}

}  // namespace arbi::streamk

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "dense_trellis_decode_i8_tc(Tensor X, Tensor w_main, Tensor w_scale, "
        "Tensor(a!) partials_f32, Tensor(b!) tile_done, Tensor(c!) C, "
        "int r_bits, int ctas_per_sm, bool dual_had, int codebook_id=3, bool ordered=False) -> ()");
    m.def(
        "dense_trellis_decode_prepped(Tensor A, Tensor a_scale, Tensor w_main, Tensor w_scale, "
        "Tensor(a!) partials_f32, Tensor(b!) tile_done, Tensor(c!) C, "
        "int r_bits, int body, bool dual_had, int codebook_id=3) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("dense_trellis_decode_i8_tc", &arbi::streamk::streamk_arbi_dense_trellis_decode_i8_tc);
    m.impl("dense_trellis_decode_prepped", &arbi::streamk::streamk_arbi_dense_trellis_decode_prepped);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("dense_trellis_decode_i8_tc", &arbi::streamk::streamk_arbi_dense_trellis_decode_i8_tc_meta);
    m.impl("dense_trellis_decode_prepped", &arbi::streamk::streamk_arbi_dense_trellis_decode_prepped_meta);
}
