// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The output store of the trellis decode-family kernels (the decode ring, the cold decode kernels, the skinny
// GEMM), by the output's element type, chosen at compile time: bf16 for every linear, fp16 where the caller asks for
// it (the LM head's logits, whose range fp16's mantissa resolves more finely). Both round to nearest even from the
// fp32 sums, so no cast kernel follows.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace arbi::streamk {

template <typename OutT>
inline constexpr bool kOutElem = std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>;

template <typename OutT>
__device__ __forceinline__ OutT out_cast(float v)
{
    static_assert(kOutElem<OutT>, "the output is bf16 or fp16");
    if constexpr (std::is_same_v<OutT, __half>) return __float2half_rn(v);
    else return __float2bfloat16_rn(v);
}

// Two adjacent outputs as one 32-bit store; dst is 4-byte aligned.
template <typename OutT>
__device__ __forceinline__ void out_store2(OutT* dst, float v0, float v1)
{
    static_assert(kOutElem<OutT>, "the output is bf16 or fp16");
    if constexpr (std::is_same_v<OutT, __half>) *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(v0, v1);
    else *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
}

// Four adjacent outputs as one 64-bit store; dst is 8-byte aligned.
template <typename OutT>
__device__ __forceinline__ void out_store4(OutT* dst, float v0, float v1, float v2, float v3)
{
    static_assert(kOutElem<OutT>, "the output is bf16 or fp16");
    uint2 packed;
    if constexpr (std::is_same_v<OutT, __half>) {
        const __half2 o0 = __floats2half2_rn(v0, v1);
        const __half2 o1 = __floats2half2_rn(v2, v3);
        packed.x = *reinterpret_cast<const uint32_t*>(&o0);
        packed.y = *reinterpret_cast<const uint32_t*>(&o1);
    } else {
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
        packed.x = *reinterpret_cast<const uint32_t*>(&o0);
        packed.y = *reinterpret_cast<const uint32_t*>(&o1);
    }
    *reinterpret_cast<uint2*>(dst) = packed;
}

// Two adjacent outputs as one value, for a store written at the call site:
//     *reinterpret_cast<out_vec2_t<OutT>*>(dst) = out_pack2<OutT>(v0, v1);
// keeps a kernel's bf16 instance the instructions it had with a bf16-only store, where out_store2 inside a predicated
// epilogue lets the compiler schedule its address and scale loads differently.
template <typename OutT>
using out_vec2_t = std::conditional_t<std::is_same_v<OutT, __half>, __half2, __nv_bfloat162>;

template <typename OutT>
__device__ __forceinline__ out_vec2_t<OutT> out_pack2(float v0, float v1)
{
    if constexpr (std::is_same_v<OutT, __half>) return __floats2half2_rn(v0, v1);
    else return __floats2bfloat162_rn(v0, v1);
}

}  // namespace arbi::streamk
