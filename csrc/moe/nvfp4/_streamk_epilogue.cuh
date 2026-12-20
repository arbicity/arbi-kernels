// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Pluggable root-merge epilogues for 1-Wave Stream-K GEMM & Grouped-MoE:
// - StoreBf16Epilogue: dense or MoE BF16 store with optional bias & alpha scale.
// - FusedSiluMulBf16Epilogue: MoE gate+up fused SiLU(gate) * up -> BF16.
// - WeightedScatterAddBf16Epilogue: MoE down_proj weighted scatter-add into
//   [num_tokens, hidden_dim] BF16 (or FP32) output.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi::streamk {

namespace detail {

template <typename UnitT>
__device__ __forceinline__ int unit_row_base(const UnitT& unit)
{
    if constexpr (requires { unit.tok_offset; }) {
        return unit.tok_offset;
    } else {
        return 0;
    }
}

template <typename UnitT>
__device__ __forceinline__ int unit_expert_id(const UnitT& unit)
{
    if constexpr (requires { unit.expert_id; }) {
        return unit.expert_id;
    } else {
        return 0;
    }
}

__device__ __forceinline__ float silu_f32(float x)
{
    return x / (1.0f + __expf(-x));
}

}  // namespace detail

// ---------------------------------------------------------------------------
// StoreBf16Epilogue: writes FP32 acc_smem[TileM, TileN] -> BF16 output.
// Optional per-column bias (shape [N] for dense or [E, N] for MoE), alpha,
// and optional residual [M, N] add (supports both out-of-place and in-place
// out == residual since every thread owns disjoint (row, col) coordinates).
// ---------------------------------------------------------------------------
template <int TileM, int TileN>
struct StoreBf16Epilogue {
    __nv_bfloat16* out = nullptr;
    int ld_out = 0;
    const __nv_bfloat16* bias = nullptr;      // optional [E, N] or [N]
    int bias_stride = 0;                      // N when per-expert, 0 when shared
    float alpha = 1.0f;
    const __nv_bfloat16* residual = nullptr;  // optional [M, N] residual add
    int ld_residual = 0;                      // defaults to ld_out when 0

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(
            threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
        const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);
        const int m_valid = unit.m_end - unit.m_start;
        const int n_valid = unit.n_end - unit.n_start;
        const int row_base = detail::unit_row_base(unit) + unit.m_start;
        const int expert = detail::unit_expert_id(unit);
        const int res_ld = (ld_residual > 0) ? ld_residual : ld_out;
        const int total = m_valid * n_valid;

        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            float v = acc_smem[r * TileN + c] * alpha;
            if (bias != nullptr) {
                const int64_t b_off = static_cast<int64_t>(expert) * bias_stride + (unit.n_start + c);
                v += __bfloat162float(bias[b_off]);
            }
            if (residual != nullptr) {
                const int64_t res_off =
                    static_cast<int64_t>(row_base + r) * res_ld + (unit.n_start + c);
                v += __bfloat162float(residual[res_off]);
            }
            const int64_t out_off = static_cast<int64_t>(row_base + r) * ld_out + (unit.n_start + c);
            out[out_off] = __float2bfloat16_rn(v);
        }
    }
};

// ---------------------------------------------------------------------------
// FusedSiluMulBf16Epilogue: MoE gate+up fused SiLU(gate) * up -> BF16.
// Expects acc_smem[TileM, TileN] with TileN even, where columns [0, TileN/2)
// hold `gate` and columns [TileN/2, TileN) hold `up` for the same output
// columns [unit.n_tile * (TileN/2), (unit.n_tile + 1) * (TileN/2)).
// ---------------------------------------------------------------------------
template <int TileM, int TileN>
struct FusedSiluMulBf16Epilogue {
    static_assert((TileN & 1) == 0, "FusedSiluMulBf16Epilogue requires even TileN");
    static constexpr int kHalfN = TileN / 2;

    __nv_bfloat16* out = nullptr;
    int ld_out = 0;     // intermediate_size (half of gate+up N)
    int out_n = 0;      // logical output columns (intermediate_size)

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(
            threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
        const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);
        const int m_valid = unit.m_end - unit.m_start;
        const int out_col_start = unit.n_tile * kHalfN;
        const int out_col_end = (out_col_start + kHalfN < out_n) ? (out_col_start + kHalfN) : out_n;
        const int n_valid = out_col_end - out_col_start;
        if (m_valid <= 0 || n_valid <= 0) {
            return;
        }

        const int row_base = detail::unit_row_base(unit) + unit.m_start;
        const int total = m_valid * n_valid;
        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const float g = acc_smem[r * TileN + c];
            const float u = acc_smem[r * TileN + kHalfN + c];
            const float y = detail::silu_f32(g) * u;
            const int64_t out_off = static_cast<int64_t>(row_base + r) * ld_out + (out_col_start + c);
            out[out_off] = __float2bfloat16_rn(y);
        }
    }
};

// ---------------------------------------------------------------------------
// WeightedScatterAddBf16Epilogue: MoE down_proj weighted scatter-add.
// Maps sorted expert row (tok_offset + m_start + r) via token_ids[row] to
// destination token index, scales by routing_weights[row], and atomically
// accumulates into out[dst_tok, col].
// Supports OutT = __nv_bfloat16 (hardware bf16 atomicAdd on sm_80+) or float.
// ---------------------------------------------------------------------------
template <int TileM, int TileN, typename OutT = __nv_bfloat16>
struct WeightedScatterAddBf16Epilogue {
    OutT* out = nullptr;                    // [num_tokens, hidden_dim], zero-init
    int ld_out = 0;                         // hidden_dim
    const int32_t* token_ids = nullptr;     // [total_routed_tokens]
    const float* routing_weights = nullptr; // [total_routed_tokens], optional (1.0f if null)

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit, const float* __restrict__ acc_smem) const
    {
        const int tid = static_cast<int>(
            threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
        const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);
        const int m_valid = unit.m_end - unit.m_start;
        const int n_valid = unit.n_end - unit.n_start;
        const int row_base = detail::unit_row_base(unit) + unit.m_start;
        const int total = m_valid * n_valid;

        for (int idx = tid; idx < total; idx += num_threads) {
            const int r = idx / n_valid;
            const int c = idx % n_valid;
            const int sorted_row = row_base + r;
            const int dst_tok = token_ids[sorted_row];
            if (dst_tok < 0) {
                continue;
            }
            const float w = (routing_weights != nullptr) ? routing_weights[sorted_row] : 1.0f;
            const float val = acc_smem[r * TileN + c] * w;
            const int64_t out_off = static_cast<int64_t>(dst_tok) * ld_out + (unit.n_start + c);
            if constexpr (sizeof(OutT) == 4) {
                atomicAdd(reinterpret_cast<float*>(out) + out_off, val);
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                atomicAdd(reinterpret_cast<__nv_bfloat16*>(out) + out_off, __float2bfloat16_rn(val));
#else
                out[out_off] = __float2bfloat16_rn(__bfloat162float(out[out_off]) + val);
#endif
            }
        }
    }
};

}  // namespace arbi::streamk
