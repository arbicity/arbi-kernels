// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// What the streamk arbi extension's translation units share for the trellis ops: the rate and codebook dispatch,
// the served-codebook and fp16-output rules, the per-device SM-count, compute-capability and shared-memory caches,
// and the activation-scale stride check. The trellis ops are split over units (streamk_arbi_trellis_prefill.cu,
// streamk_arbi_trellis_decode.cu) so that no unit compiles every rate and codebook's kernels at once; each unit
// holds its own copy of these helpers and of the codebook tables.
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "_streamk_trellis_prep_block.cuh"
#include "_streamk_trellis_zerodrain.cuh"

namespace arbi::streamk {
namespace {

// The prep ops' s_out picks the scale granularity: [M] a scale per row, or [K / 128, S] a scale per (row,
// 128-point block), a k step's S row slots side by side: S = 16 or trellis_pb::kBlockScaleRows (the rows one or
// two of the skinny GEMM's 16-row fragments hold), or past those rows any S >= M that is a multiple of 4 (the
// 256-row prefill kernels copy 4 rows' scales at a time).
inline int block_scale_stride(const at::Tensor& s_out, int M, int K)
{
    if (s_out.dim() != 2) return 0;
    const int S = static_cast<int>(s_out.size(1));
    const bool skinny_form = (S == 16 || S == trellis_pb::kBlockScaleRows) && M <= S;
    const bool wide_form = M > trellis_pb::kBlockScaleRows && S >= M && S % 4 == 0;
    TORCH_CHECK((skinny_form || wide_form) && s_out.size(0) == K / 128 && s_out.is_contiguous(),
                "per-block scales must be a contiguous [K / 128, S], S = 16 or ", trellis_pb::kBlockScaleRows,
                " and at least M, or past ", trellis_pb::kBlockScaleRows, " rows a multiple of 4 at least M, got ",
                s_out.sizes(), " for M=", M, " K=", K);
    return S;
}

#ifdef ARBI_TRELLIS_ALL_CODEBOOKS
#define DISPATCH_TRELLIS_R(R_VAL, ...)                                      \
    switch (R_VAL) {                                                        \
        case 4:  { constexpr int R_BITS = 4;  __VA_ARGS__; break; }         \
        case 5:  { constexpr int R_BITS = 5;  __VA_ARGS__; break; }         \
        case 6:  { constexpr int R_BITS = 6;  __VA_ARGS__; break; }         \
        case 7:  { constexpr int R_BITS = 7;  __VA_ARGS__; break; }         \
        case 8:  { constexpr int R_BITS = 8;  __VA_ARGS__; break; }         \
        case 9:  { constexpr int R_BITS = 9;  __VA_ARGS__; break; }         \
        case 10: { constexpr int R_BITS = 10; __VA_ARGS__; break; }         \
        case 11: { constexpr int R_BITS = 11; __VA_ARGS__; break; }         \
        case 12: { constexpr int R_BITS = 12; __VA_ARGS__; break; }         \
        default: TORCH_CHECK(false, "trellis r_bits must be in {4..12}, got ", R_VAL); \
    }

#define DISPATCH_TRELLIS_CB(CB_VAL, ...)                                      \
    switch (static_cast<int>(CB_VAL)) {                                       \
        case 0:  { constexpr int CODEBOOK = 0; __VA_ARGS__; break; }          \
        case 1:  { constexpr int CODEBOOK = 1; __VA_ARGS__; break; }          \
        case 2:  { constexpr int CODEBOOK = 2; __VA_ARGS__; break; }          \
        case 3:  { constexpr int CODEBOOK = 3;                                \
            if constexpr (trellis_detail::codebook_built(R_BITS, CODEBOOK)) { __VA_ARGS__; } \
            else { TORCH_CHECK(false, "trellis codebook 3 (w20lloyd-tb) is built at rates ",   \
                               trellis_detail::kW20RateLo, " to ", trellis_detail::kW20RateHi, ", got ", R_BITS); } \
            break; }                                                          \
        default: TORCH_CHECK(false, "trellis codebook_id must be 0 (ih4), 1 (gauss256), 2 (gauss256w) or 3 " \
                             "(w20lloyd-tb), got ", CB_VAL);                  \
    }
#else
#define DISPATCH_TRELLIS_R(R_VAL, ...)                                      \
    switch (R_VAL) {                                                        \
        case 4:  { constexpr int R_BITS = 4;  __VA_ARGS__; break; }         \
        case 5:  { constexpr int R_BITS = 5;  __VA_ARGS__; break; }         \
        case 6:  { constexpr int R_BITS = 6;  __VA_ARGS__; break; }         \
        case 7:  { constexpr int R_BITS = 7;  __VA_ARGS__; break; }         \
        case 8:  { constexpr int R_BITS = 8;  __VA_ARGS__; break; }         \
        case 9:  { constexpr int R_BITS = 9;  __VA_ARGS__; break; }         \
        case 10: { constexpr int R_BITS = 10; __VA_ARGS__; break; }         \
        case 11: { constexpr int R_BITS = 11; __VA_ARGS__; break; }         \
        case 12: { constexpr int R_BITS = 12; __VA_ARGS__; break; }         \
        default: TORCH_CHECK(false, "trellis r_bits must be in {4..12}, got ", R_VAL); \
    }

#define DISPATCH_TRELLIS_CB(CB_VAL, ...)                                      \
    switch (static_cast<int>(CB_VAL)) {                                       \
        case 3:  { constexpr int CODEBOOK = 3;                                \
            if constexpr (trellis_detail::codebook_built(R_BITS, CODEBOOK)) { __VA_ARGS__; } \
            else { TORCH_CHECK(false, "trellis codebook 3 (w20lloyd-tb) is built at rates ",   \
                               trellis_detail::kW20RateLo, " to ", trellis_detail::kW20RateHi, ", got ", R_BITS); } \
            break; }                                                          \
        default: TORCH_CHECK(false, "arbi-kernels default build compiles codebook 3 (w20lloyd-tb); " \
                             "define ARBI_TRELLIS_ALL_CODEBOOKS for legacy codebooks 0..2, got ", CB_VAL); \
    }
#endif

// The wide codebooks a bake serves: the decode ring's row builds, the prepared-row ring and the fp16 store are built
// for these alone (at the rates codebook_built gives each), inside DISPATCH_TRELLIS_R.
inline bool trellis_served_cb(int64_t cb)
{
    return cb == trellis_detail::kCbGauss256W || cb == trellis_detail::kCbW20LloydTb;
}
template <int CB>
inline constexpr bool kTrellisServedCb = CB == trellis_detail::kCbGauss256W || CB == trellis_detail::kCbW20LloydTb;
#define DISPATCH_TRELLIS_SERVED_CB(CB_VAL, ...)                               \
    switch (static_cast<int>(CB_VAL)) {                                       \
        case trellis_detail::kCbGauss256W: {                                  \
            constexpr int CODEBOOK = trellis_detail::kCbGauss256W; __VA_ARGS__; break; } \
        case trellis_detail::kCbW20LloydTb: { constexpr int CODEBOOK = trellis_detail::kCbW20LloydTb; \
            if constexpr (trellis_detail::codebook_built(R_BITS, CODEBOOK)) { __VA_ARGS__; } break; } \
        default: break;                                                       \
    }

// An fp16 C is the LM head's logits, so the decode family, the skinny GEMM and the prefill kernels build it at the
// head's rates (6 to 12 bits) on the served codebooks only; bf16 is built at every rate and codebook. A refused pair
// is named before any launch.
template <typename OutT, int R_BITS, int CB>
inline constexpr bool kTrellisOutBuilt =
    std::is_same_v<OutT, __nv_bfloat16> ||
    (R_BITS >= 6 && kTrellisServedCb<CB> && trellis_detail::codebook_built(R_BITS, CB));

inline void check_trellis_out(const at::Tensor& C, int64_t r_bits, int64_t codebook_id)
{
    TORCH_CHECK(C.dtype() == at::kBFloat16 || C.dtype() == at::kHalf, "C must be bf16 or fp16, got ", C.dtype());
    TORCH_CHECK(C.dtype() == at::kBFloat16 ||
                    (r_bits >= 6 && r_bits <= 12 && trellis_served_cb(codebook_id) &&
                     trellis_detail::codebook_built(static_cast<int>(r_bits), static_cast<int>(codebook_id))),
                "an fp16 C is built for trellis rates 6 to 12 on the served codebooks (2, and 3 at its rates), got R",
                r_bits, " codebook ", codebook_id);
}

inline int _cached_trellis_sm_count(int dev) {
    static int cache[16] = {0};
    if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
    int sm = 128;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    if (dev >= 0 && dev < 16) cache[dev] = sm;
    return sm;
}

inline int _cached_trellis_max_smem_optin(int dev) {
    static int cache[16] = {0};
    if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
    int optin = 99 * 1024;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0) {
        optin = 99 * 1024;
    }
    if (dev >= 0 && dev < 16) cache[dev] = optin;
    return optin;
}

// Compute capability as major * 10 + minor.
inline int _cached_trellis_cc(int dev) {
    static int cache[16] = {0};
    if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = major * 10 + minor;
    if (dev >= 0 && dev < 16) cache[dev] = cc;
    return cc;
}

template <typename KernelT>
inline void _ensure_trellis_smem(KernelT kernel, int dev, int smem) {
    static const void* keys[16][128] = {{nullptr}};
    static int counts[16] = {0};
    const void* key = reinterpret_cast<const void*>(kernel);
    if (dev >= 0 && dev < 16) {
        const int n = counts[dev];
        for (int i = 0; i < n; ++i) {
            if (keys[dev][i] == key) return;
        }
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (n < 128) keys[dev][counts[dev]++] = key;
    } else {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
}

}  // namespace
}  // namespace arbi::streamk
