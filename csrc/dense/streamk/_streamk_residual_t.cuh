// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The residual stream's elements as the fused add + RMSNorm prologues read and store them. The stream's
// dtype (bf16, fp16 or fp32) is the model's choice and independent of the norm input's: a prologue forms
// residual + x in fp32 and rounds the sum once, to the stream's own dtype, so a wider stream loses less
// at every layer and an fp32 one loses nothing.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace arbi::streamk::residual_t {

// Four consecutive elements: Packed is what one aligned load or store of them moves.
template <typename T>
struct Res;

template <>
struct Res<__nv_bfloat16> {
    using Packed = uint2;
    static __device__ __forceinline__ void unpack(Packed raw, float v[4])
    {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
    // Elements (0, 1) of d, rounded from a and b; put_hi sets (2, 3).
    static __device__ __forceinline__ void put_lo(Packed& d, float a, float b)
    {
        const __nv_bfloat162 t = __floats2bfloat162_rn(a, b);
        d.x = *reinterpret_cast<const uint32_t*>(&t);
    }
    static __device__ __forceinline__ void put_hi(Packed& d, float a, float b)
    {
        const __nv_bfloat162 t = __floats2bfloat162_rn(a, b);
        d.y = *reinterpret_cast<const uint32_t*>(&t);
    }
};

template <>
struct Res<__half> {
    using Packed = uint2;
    static __device__ __forceinline__ void unpack(Packed raw, float v[4])
    {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
    static __device__ __forceinline__ void put_lo(Packed& d, float a, float b)
    {
        const __half2 t = __floats2half2_rn(a, b);
        d.x = *reinterpret_cast<const uint32_t*>(&t);
    }
    static __device__ __forceinline__ void put_hi(Packed& d, float a, float b)
    {
        const __half2 t = __floats2half2_rn(a, b);
        d.y = *reinterpret_cast<const uint32_t*>(&t);
    }
};

template <>
struct Res<float> {
    using Packed = float4;
    static __device__ __forceinline__ void unpack(Packed raw, float v[4])
    {
        v[0] = raw.x; v[1] = raw.y; v[2] = raw.z; v[3] = raw.w;
    }
    static __device__ __forceinline__ void put_lo(Packed& d, float a, float b) { d.x = a; d.y = b; }
    static __device__ __forceinline__ void put_hi(Packed& d, float a, float b) { d.z = a; d.w = b; }
};

template <typename T>
__device__ __forceinline__ void load4(const T* p, float v[4])
{
    Res<T>::unpack(*reinterpret_cast<const typename Res<T>::Packed*>(p), v);
}

// bf16 slots of shared memory for a row of K staged as T and then rewritten as rotated bf16 rows. A 2-byte
// stream's slots take the rotated rows in place (each lane rewrites only the slots it read); a wider one's
// rotated rows sit past it, at slot (result - K).
template <typename T>
__host__ __device__ constexpr int rotated_after_elems(int K)
{
    return sizeof(T) == 2 ? K : K * static_cast<int>(sizeof(T) / 2) + K;
}

}  // namespace arbi::streamk::residual_t
