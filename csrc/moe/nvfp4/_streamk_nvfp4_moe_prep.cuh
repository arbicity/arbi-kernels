// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Fused Blackwell (sm_120a / sm_121a) CUDA prep kernels for Stream-K NVFP4 Grouped-MoE:
//   1. streamk_moe_route_sort_kernel: single-CTA zero-sync routing histogram,
//      exclusive prefix sum (`expert_offsets`), and slot scatter (`slot_pos`,
//      `sorted_token_ids`, `sorted_weights`). Replaces ~20 PyTorch ops + argsort.
//   2. streamk_nvfp4_quant_kernel<SrcT, IsScatter, MaxThreads>:
//      single-launch PDL-chained NVFP4 dynamic quantizer using native sm_120a
//      `cvt.rn.satfinite.e2m1x2.f32` hardware PTX + 1-step MSE UE4M3 scale search.
//      - IsScatter=true:  quantizes x [T, H] ONCE in registers and scatters directly
//                         into expert-sorted [T*top_k, H/2] via slot_pos (0 gather copies).
//      - IsScatter=false: quantizes Stage-1 activated intermediate [M, I] -> NVFP4
//                         in 1 launch (replaces 2 Triton kernels).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "common/pdl.cuh"

namespace arbi_streamk_nvfp4 {

constexpr int kMaxRouteExperts = 2048;
constexpr int kQuantMaxThreads = 1024;  // supports K up to 16 * 1024 = 16384

template <typename T>
__device__ __forceinline__ float scalar_to_f32(T v)
{
    return static_cast<float>(v);
}

template <>
__device__ __forceinline__ float scalar_to_f32<__nv_bfloat16>(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float scalar_to_f32<__half>(__half v)
{
    return __half2float(v);
}

// ---------------------------------------------------------------------------
// 1. Single-CTA Fused Routing & Expert-Offset Kernel (zero host syncs, PDL)
// ---------------------------------------------------------------------------
template <typename IdxT, typename WT>
__global__ __launch_bounds__(512, 1) void streamk_moe_route_sort_kernel(
    const IdxT* __restrict__ indices,
    const WT* __restrict__ weights,
    int slots,
    int top_k,
    int n_experts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ slot_pos,
    int32_t* __restrict__ sorted_token_ids,
    float* __restrict__ sorted_weights)
{
    __shared__ int sh_count[kMaxRouteExperts];
    __shared__ int sh_cursor[kMaxRouteExperts];
    __shared__ int sh_warp[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;

    arbi_pdl_wait();

    for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
        sh_count[e] = 0;
    }
    __syncthreads();

    for (int s = tid; s < slots; s += static_cast<int>(blockDim.x)) {
        const int64_t e = static_cast<int64_t>(indices[s]);
        if (e >= 0 && e < n_experts) {
            atomicAdd(&sh_count[e], 1);
        }
    }
    __syncthreads();

    int running = 0;
    for (int base = 0; base < n_experts; base += static_cast<int>(blockDim.x)) {
        const int e = base + tid;
        const int val = (e < n_experts) ? sh_count[e] : 0;
        int x = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) {
                x += n;
            }
        }
        if (lane == 31) {
            sh_warp[warp] = x;
        }
        __syncthreads();
        if (warp == 0) {
            int w = (lane < nwarps) ? sh_warp[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) {
                    w += n;
                }
            }
            if (lane < nwarps) {
                sh_warp[lane] = w;
            }
        }
        __syncthreads();
        const int warp_prefix = (warp > 0) ? sh_warp[warp - 1] : 0;
        const int excl = running + warp_prefix + x - val;
        if (e < n_experts) {
            sh_cursor[e] = excl;
            expert_offsets[e] = excl;
        }
        running += sh_warp[nwarps - 1];
        __syncthreads();
    }
    if (tid == 0) {
        expert_offsets[n_experts] = running;
    }
    __syncthreads();

    for (int s = tid; s < slots; s += static_cast<int>(blockDim.x)) {
        const int64_t e = static_cast<int64_t>(indices[s]);
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&sh_cursor[e], 1);
            slot_pos[s] = pos;
            sorted_token_ids[pos] = s / top_k;
            sorted_weights[pos] = scalar_to_f32(weights[s]);
        } else {
            slot_pos[s] = -1;
        }
    }
    for (int pos = running + tid; pos < slots; pos += static_cast<int>(blockDim.x)) {
        sorted_token_ids[pos] = -1;
        sorted_weights[pos] = 0.0f;
    }

    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 1b. Multi-CTA Routing & Expert-Offset Kernels for Large Prefill (slots > 4096)
//     32 CTAs parallel histogram -> 1 CTA prefix scan -> 32 CTAs parallel scatter.
//     Zero host syncs, CUDAGraph-safe (uses cached static per-device scratch).
// ---------------------------------------------------------------------------
constexpr int kRouteMultiCtas = 32;

template <typename IdxT>
__global__ __launch_bounds__(256, 2) void streamk_moe_route_hist_kernel(
    const IdxT* __restrict__ indices,
    int slots,
    int n_experts,
    int32_t* __restrict__ block_counts)
{
    __shared__ int sh_count[kMaxRouteExperts];
    const int tid = static_cast<int>(threadIdx.x);
    const int cta = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);

    arbi_pdl_wait();

    for (int e = tid; e < n_experts; e += 256) {
        sh_count[e] = 0;
    }
    __syncthreads();

    const int chunk = (slots + n_ctas - 1) / n_ctas;
    const int s0 = cta * chunk;
    const int s1 = (s0 + chunk < slots) ? (s0 + chunk) : slots;
    for (int s = s0 + tid; s < s1; s += 256) {
        const int64_t e = static_cast<int64_t>(indices[s]);
        if (e >= 0 && e < n_experts) {
            atomicAdd(&sh_count[e], 1);
        }
    }
    __syncthreads();

    int32_t* dst = block_counts + static_cast<int64_t>(cta) * n_experts;
    for (int e = tid; e < n_experts; e += 256) {
        dst[e] = sh_count[e];
    }
    arbi_pdl_release();
}

template <int MaxExperts = kMaxRouteExperts>
__global__ __launch_bounds__(256, 1) void streamk_moe_route_scan_kernel(
    int n_experts,
    int n_ctas,
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ expert_offsets)
{
    __shared__ int sh_tot[MaxExperts];
    __shared__ int sh_warp[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = 8;

    arbi_pdl_wait();

    for (int e = tid; e < n_experts; e += 256) {
        int sum = 0;
        for (int c = 0; c < n_ctas; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * n_experts + e;
            const int v = block_counts[idx];
            block_counts[idx] = sum;
            sum += v;
        }
        sh_tot[e] = sum;
    }
    __syncthreads();

    int running = 0;
    for (int base = 0; base < n_experts; base += 256) {
        const int e = base + tid;
        const int val = (e < n_experts) ? sh_tot[e] : 0;
        int x = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) {
                x += n;
            }
        }
        if (lane == 31) {
            sh_warp[warp] = x;
        }
        __syncthreads();
        if (warp == 0) {
            int w = (lane < nwarps) ? sh_warp[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) {
                    w += n;
                }
            }
            if (lane < nwarps) {
                sh_warp[lane] = w;
            }
        }
        __syncthreads();
        const int warp_prefix = (warp > 0) ? sh_warp[warp - 1] : 0;
        const int excl = running + warp_prefix + x - val;
        if (e < n_experts) {
            expert_offsets[e] = excl;
            for (int c = 0; c < n_ctas; ++c) {
                block_counts[static_cast<int64_t>(c) * n_experts + e] += excl;
            }
        }
        running += sh_warp[nwarps - 1];
        __syncthreads();
    }
    if (tid == 0) {
        expert_offsets[n_experts] = running;
    }
    arbi_pdl_release();
}

template <typename IdxT, typename WT>
__global__ __launch_bounds__(256, 2) void streamk_moe_route_scatter_kernel(
    const IdxT* __restrict__ indices,
    const WT* __restrict__ weights,
    int slots,
    int top_k,
    int n_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ slot_pos,
    int32_t* __restrict__ sorted_token_ids,
    float* __restrict__ sorted_weights)
{
    __shared__ int sh_cursor[kMaxRouteExperts];
    const int tid = static_cast<int>(threadIdx.x);
    const int cta = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);

    arbi_pdl_wait();

    const int32_t* src = block_offsets + static_cast<int64_t>(cta) * n_experts;
    for (int e = tid; e < n_experts; e += 256) {
        sh_cursor[e] = src[e];
    }
    __syncthreads();

    const int chunk = (slots + n_ctas - 1) / n_ctas;
    const int s0 = cta * chunk;
    const int s1 = (s0 + chunk < slots) ? (s0 + chunk) : slots;
    for (int s = s0 + tid; s < s1; s += 256) {
        const int64_t e = static_cast<int64_t>(indices[s]);
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&sh_cursor[e], 1);
            slot_pos[s] = pos;
            sorted_token_ids[pos] = s / top_k;
            sorted_weights[pos] = scalar_to_f32(weights[s]);
        } else {
            slot_pos[s] = -1;
        }
    }
    if (cta == 0) {
        const int running = expert_offsets[n_experts];
        for (int pos = running + tid; pos < slots; pos += 256) {
            sorted_token_ids[pos] = -1;
            sorted_weights[pos] = 0.0f;
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 2. Hardware Blackwell NVFP4 Quantization Primitives (sm_120a / sm_121a)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float prep_ue4m3_value(int b)
{
    const int ex = b >> 3;
    const int m = b & 7;
    if (ex == 0) {
        return static_cast<float>(m) * (1.0f / 512.0f);
    }
    return __uint_as_float((static_cast<uint32_t>(ex + 120) << 23) | (static_cast<uint32_t>(m) << 20));
}

__device__ __forceinline__ int prep_ue4m3_ceil(float t)
{
    if (!(t > 0.0f)) {
        return 0;
    }
    if (t >= 448.0f) {
        return 0x7e;
    }
    const uint32_t u = __float_as_uint(t);
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
    if (exp < -6) {
        const int m = static_cast<int>(ceilf(t * 512.0f));
        return m >= 8 ? 0x08 : (m < 1 ? 1 : m);
    }
    int E = exp;
    int m = static_cast<int>(((u & 0x7fffffu) + 0x0fffffu) >> 20);
    if (m == 8) {
        m = 0;
        ++E;
    }
    return E > 8 ? 0x7e : (((E + 7) << 3) | m);
}

__device__ __forceinline__ uint8_t prep_cvt_f32x2_to_e2m1x2(float a, float b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "mov.b16 %0, {byte0, 0};\n\t"
        "}\n"
        : "=h"(out)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(out);
#else
    auto q1 = [](float x) -> uint8_t {
        const uint8_t s = (x < 0.0f) ? 8u : 0u;
        const float ax = fabsf(x);
        uint8_t c;
        if (ax < 0.25f) c = 0u;
        else if (ax < 0.75f) c = 1u;
        else if (ax < 1.25f) c = 2u;
        else if (ax < 1.75f) c = 3u;
        else if (ax < 2.5f) c = 4u;
        else if (ax < 3.5f) c = 5u;
        else if (ax < 5.0f) c = 6u;
        else c = 7u;
        return s | c;
    };
    return static_cast<uint8_t>(q1(a) | (q1(b) << 4));
#endif
}

__device__ __forceinline__ float2 prep_cvt_e2m1x2_to_f32x2(uint8_t packed)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    uint16_t in = packed;
    asm("{\n\t"
        ".reg .b8 byte0, byte1;\n\t"
        "mov.b16 {byte0, byte1}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, byte0;\n\t"
        "}\n"
        : "=r"(h2)
        : "h"(in));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return make_float2(kLut[packed & 0xfu], kLut[(packed >> 4) & 0xfu]);
#endif
}

__device__ __forceinline__ float prep_e2m1_err16(
    const float* v, float step, float inv, uint64_t* packed)
{
    float err = 0.0f;
    uint8_t bytes[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v0 = v[2 * i];
        const float v1 = v[2 * i + 1];
        const uint8_t b = prep_cvt_f32x2_to_e2m1x2(v0 * inv, v1 * inv);
        bytes[i] = b;
        const float2 q = prep_cvt_e2m1x2_to_f32x2(b);
        const float d0 = v0 - q.x * step;
        const float d1 = v1 - q.y * step;
        err += d0 * d0 + d1 * d1;
    }
    *packed = *reinterpret_cast<const uint64_t*>(bytes);
    return err;
}

template <typename SrcT>
__device__ __forceinline__ void prep_load16_f32(const SrcT* __restrict__ ptr, float* out);

template <>
__device__ __forceinline__ void prep_load16_f32<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__ ptr, float* out)
{
    const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
    const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        out[2 * i] = f0.x;
        out[2 * i + 1] = f0.y;
        out[8 + 2 * i] = f1.x;
        out[8 + 2 * i + 1] = f1.y;
    }
}

template <>
__device__ __forceinline__ void prep_load16_f32<__half>(
    const __half* __restrict__ ptr, float* out)
{
    const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
    const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __half22float2(h0[i]);
        const float2 f1 = __half22float2(h1[i]);
        out[2 * i] = f0.x;
        out[2 * i + 1] = f0.y;
        out[8 + 2 * i] = f1.x;
        out[8 + 2 * i + 1] = f1.y;
    }
}

template <>
__device__ __forceinline__ void prep_load16_f32<float>(const float* __restrict__ ptr, float* out)
{
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = p4[i];
        out[4 * i + 0] = f.x;
        out[4 * i + 1] = f.y;
        out[4 * i + 2] = f.z;
        out[4 * i + 3] = f.w;
    }
}

template <typename DstT>
__device__ __forceinline__ void prep_store16_f32(DstT* __restrict__ ptr, const float* in);

template <>
__device__ __forceinline__ void prep_store16_f32<__nv_bfloat16>(
    __nv_bfloat16* __restrict__ ptr, const float* in)
{
    uint4 v0, v1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b0[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
        b1[i] = __float22bfloat162_rn(make_float2(in[8 + 2 * i], in[8 + 2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(ptr) = v0;
    *reinterpret_cast<uint4*>(ptr + 8) = v1;
}

template <>
__device__ __forceinline__ void prep_store16_f32<__half>(
    __half* __restrict__ ptr, const float* in)
{
    uint4 v0, v1;
    __half2* h0 = reinterpret_cast<__half2*>(&v0);
    __half2* h1 = reinterpret_cast<__half2*>(&v1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h0[i] = __float22half2_rn(make_float2(in[2 * i], in[2 * i + 1]));
        h1[i] = __float22half2_rn(make_float2(in[8 + 2 * i], in[8 + 2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(ptr) = v0;
    *reinterpret_cast<uint4*>(ptr + 8) = v1;
}

template <>
__device__ __forceinline__ void prep_store16_f32<float>(float* __restrict__ ptr, const float* in)
{
    float4* p4 = reinterpret_cast<float4*>(ptr);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p4[i] = make_float4(in[4 * i + 0], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3]);
    }
}

__device__ __forceinline__ float prep_cta_sum(float v, float* sh)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 32; ++w) {
        if (w < nwarps) {
            s += sh[w];
        }
    }
    return s;
}

__device__ __forceinline__ float prep_cta_max(float v, float* sh)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (nwarps <= 1) {
        return v;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 32; ++w) {
        if (w < nwarps) {
            m = fmaxf(m, sh[w]);
        }
    }
    return m;
}

// Fast 4-rows-per-CTA (1 warp/row, zero __syncthreads) quant_rows for K <= 512.
template <typename SrcT, int Terms = 1>
__global__ __launch_bounds__(128) void streamk_nvfp4_quant_rows_warp_kernel(
    const SrcT* __restrict__ x,
    int rows,
    int K,
    const int32_t* __restrict__ valid_rows_ptr,
    uint8_t* __restrict__ out_code,
    uint8_t* __restrict__ out_scale,
    float* __restrict__ out_gs,
    bool search)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int b = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    arbi_pdl_wait();

    if (row >= rows || (valid_rows_ptr != nullptr && row >= *valid_rows_ptr)) {
        arbi_pdl_release();
        return;
    }

    const int n_blocks = K >> 4;
    const bool mine = (b < n_blocks);
    float v[16];
    float blk_amax = 0.0f;
    if (mine) {
        prep_load16_f32<SrcT>(x + static_cast<size_t>(row) * K + (b << 4), v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            blk_amax = fmaxf(blk_amax, fabsf(v[i]));
        }
    }

    float row_amax = blk_amax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
    }
    const float gs = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;

    uint64_t packed8 = 0ull;
    uint8_t sb_u8 = 0u;
    uint64_t packed8_1 = 0ull;
    uint8_t sb_u8_1 = 0u;
    if (mine) {
        const float inv_gs = 1.0f / gs;
        const float want = blk_amax * inv_gs / 6.0f;
        int sb = prep_ue4m3_ceil(want);
        float step = prep_ue4m3_value(sb) * gs;
        const float inv = (blk_amax > 0.0f && step != 0.0f) ? (1.0f / step) : 0.0f;
        if (search && blk_amax > 0.0f && sb > 1) {
            const float e_hi = prep_e2m1_err16(v, step, inv, &packed8);
            const float lower = prep_ue4m3_value(sb - 1) * gs;
            if (lower > 0.0f) {
                uint64_t packed_lo = 0ull;
                const float e_lo = prep_e2m1_err16(v, lower, 1.0f / lower, &packed_lo);
                if (e_lo < e_hi) {
                    --sb;
                    step = lower;
                    packed8 = packed_lo;
                }
            }
        } else {
            uint8_t bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bytes[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv);
            }
            packed8 = *reinterpret_cast<const uint64_t*>(bytes);
        }
        sb_u8 = static_cast<uint8_t>(inv != 0.0f ? sb : 0);

        if constexpr (Terms == 2) {
            float r_amax = 0.0f;
            if (inv != 0.0f && step > 0.0f) {
                const uint8_t* bytes0 = reinterpret_cast<const uint8_t*>(&packed8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 q = prep_cvt_e2m1x2_to_f32x2(bytes0[i]);
                    v[2 * i] -= q.x * step;
                    v[2 * i + 1] -= q.y * step;
                    r_amax = fmaxf(r_amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
                }
            }
            const float want1 = r_amax * inv_gs / 6.0f;
            int sb1 = prep_ue4m3_ceil(want1);
            float step1 = prep_ue4m3_value(sb1) * gs;
            const float inv1 = (r_amax > 0.0f && step1 != 0.0f) ? (1.0f / step1) : 0.0f;
            if (search && r_amax > 0.0f && sb1 > 1) {
                const float e_hi1 = prep_e2m1_err16(v, step1, inv1, &packed8_1);
                const float lower1 = prep_ue4m3_value(sb1 - 1) * gs;
                if (lower1 > 0.0f) {
                    uint64_t packed_lo1 = 0ull;
                    const float e_lo1 = prep_e2m1_err16(v, lower1, 1.0f / lower1, &packed_lo1);
                    if (e_lo1 < e_hi1) {
                        --sb1;
                        packed8_1 = packed_lo1;
                    }
                }
            } else if (inv1 != 0.0f) {
                uint8_t bytes1[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bytes1[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv1, v[2 * i + 1] * inv1);
                }
                packed8_1 = *reinterpret_cast<const uint64_t*>(bytes1);
            }
            sb_u8_1 = static_cast<uint8_t>(inv1 != 0.0f ? sb1 : 0);
        }
    }

    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t scale_stride = static_cast<size_t>(n_blocks);
    const size_t code_plane_stride = static_cast<size_t>(rows) * code_stride;
    const size_t scale_plane_stride = static_cast<size_t>(rows) * scale_stride;
    if (mine) {
        reinterpret_cast<uint64_t*>(out_code + static_cast<size_t>(row) * code_stride)[b] = packed8;
        out_scale[static_cast<size_t>(row) * scale_stride + b] = sb_u8;
        if constexpr (Terms == 2) {
            reinterpret_cast<uint64_t*>(
                out_code + code_plane_stride + static_cast<size_t>(row) * code_stride)[b] =
                packed8_1;
            out_scale[scale_plane_stride + static_cast<size_t>(row) * scale_stride + b] = sb_u8_1;
        }
    }
    if (b == 0) {
        out_gs[row] = gs;
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 3. Fused NVFP4 Quantize + Optional Expert-Slot Scatter Kernel (PDL-chained)
//    Terms == 1: single E2M1 plane [out_rows, K/2] + [out_rows, K/16].
//    Terms == 2: two residual E2M1 planes [2, out_rows, K/2] + [2, out_rows, K/16]
//                sharing the per-row global scale out_gs [out_rows] (~8-bit acts).
// ---------------------------------------------------------------------------
template <typename SrcT, bool IsScatter, int MaxThreads, int Terms = 1>
__global__ __launch_bounds__(MaxThreads) void streamk_nvfp4_quant_kernel(
    const SrcT* __restrict__ x,
    int K,
    const int32_t* __restrict__ slot_pos,  // [T * top_k] when IsScatter, else nullptr
    int top_k,
    const int32_t* __restrict__ valid_rows_ptr,  // optional &expert_offsets[n_experts] when !IsScatter
    int out_rows,
    uint8_t* __restrict__ out_code,
    uint8_t* __restrict__ out_scale,
    float* __restrict__ out_gs,
    bool search)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    __shared__ float sh_max[32];
    __shared__ int sh_pos[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);

    arbi_pdl_wait();

    if constexpr (!IsScatter) {
        if (valid_rows_ptr != nullptr && row >= *valid_rows_ptr) {
            arbi_pdl_release();
            return;
        }
    }

    if constexpr (IsScatter) {
        if (b < top_k && b < 32) {
            sh_pos[b] = slot_pos[row * top_k + b];
        }
    }

    const int n_blocks = K >> 4;
    const bool mine = (b < n_blocks);
    float v[16];
    float blk_amax = 0.0f;
    if (mine) {
        prep_load16_f32<SrcT>(x + static_cast<size_t>(row) * K + (b << 4), v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            blk_amax = fmaxf(blk_amax, fabsf(v[i]));
        }
    }

    // prep_cta_max includes __syncthreads(), which also publishes sh_pos[].
    const float row_amax = prep_cta_max(blk_amax, sh_max);
    const float gs = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;

    uint64_t packed8 = 0ull;
    uint8_t sb_u8 = 0u;
    uint64_t packed8_1 = 0ull;
    uint8_t sb_u8_1 = 0u;
    if (mine) {
        const float inv_gs = 1.0f / gs;
        const float want = blk_amax * inv_gs / 6.0f;
        int sb = prep_ue4m3_ceil(want);
        float step = prep_ue4m3_value(sb) * gs;
        const float inv = (blk_amax > 0.0f && step != 0.0f) ? (1.0f / step) : 0.0f;
        if (search && blk_amax > 0.0f && sb > 1) {
            const float e_hi = prep_e2m1_err16(v, step, inv, &packed8);
            const float lower = prep_ue4m3_value(sb - 1) * gs;
            if (lower > 0.0f) {
                uint64_t packed_lo = 0ull;
                const float e_lo = prep_e2m1_err16(v, lower, 1.0f / lower, &packed_lo);
                if (e_lo < e_hi) {
                    --sb;
                    step = lower;
                    packed8 = packed_lo;
                }
            }
        } else {
            uint8_t bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bytes[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv);
            }
            packed8 = *reinterpret_cast<const uint64_t*>(bytes);
        }
        sb_u8 = static_cast<uint8_t>(inv != 0.0f ? sb : 0);

        if constexpr (Terms == 2) {
            float r_amax = 0.0f;
            if (inv != 0.0f && step > 0.0f) {
                const uint8_t* bytes0 = reinterpret_cast<const uint8_t*>(&packed8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 q = prep_cvt_e2m1x2_to_f32x2(bytes0[i]);
                    v[2 * i] -= q.x * step;
                    v[2 * i + 1] -= q.y * step;
                    r_amax = fmaxf(r_amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
                }
            }
            const float want1 = r_amax * inv_gs / 6.0f;
            int sb1 = prep_ue4m3_ceil(want1);
            float step1 = prep_ue4m3_value(sb1) * gs;
            const float inv1 = (r_amax > 0.0f && step1 != 0.0f) ? (1.0f / step1) : 0.0f;
            if (search && r_amax > 0.0f && sb1 > 1) {
                const float e_hi1 = prep_e2m1_err16(v, step1, inv1, &packed8_1);
                const float lower1 = prep_ue4m3_value(sb1 - 1) * gs;
                if (lower1 > 0.0f) {
                    uint64_t packed_lo1 = 0ull;
                    const float e_lo1 = prep_e2m1_err16(v, lower1, 1.0f / lower1, &packed_lo1);
                    if (e_lo1 < e_hi1) {
                        --sb1;
                        packed8_1 = packed_lo1;
                    }
                }
            } else if (inv1 != 0.0f) {
                uint8_t bytes1[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bytes1[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv1, v[2 * i + 1] * inv1);
                }
                packed8_1 = *reinterpret_cast<const uint64_t*>(bytes1);
            }
            sb_u8_1 = static_cast<uint8_t>(inv1 != 0.0f ? sb1 : 0);
        }
    }

    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t scale_stride = static_cast<size_t>(n_blocks);
    const size_t code_plane_stride = static_cast<size_t>(out_rows) * code_stride;
    const size_t scale_plane_stride = static_cast<size_t>(out_rows) * scale_stride;

    if constexpr (IsScatter) {
        for (int k = 0; k < top_k; ++k) {
            const int pos = (k < 32) ? sh_pos[k] : slot_pos[row * top_k + k];
            if (pos >= 0) {
                if (mine) {
                    reinterpret_cast<uint64_t*>(
                        out_code + static_cast<size_t>(pos) * code_stride)[b] = packed8;
                    out_scale[static_cast<size_t>(pos) * scale_stride + b] = sb_u8;
                    if constexpr (Terms == 2) {
                        reinterpret_cast<uint64_t*>(
                            out_code + code_plane_stride +
                            static_cast<size_t>(pos) * code_stride)[b] = packed8_1;
                        out_scale[scale_plane_stride + static_cast<size_t>(pos) * scale_stride + b] =
                            sb_u8_1;
                    }
                }
                if (b == 0) {
                    out_gs[pos] = gs;
                }
            }
        }
    } else {
        if (mine) {
            reinterpret_cast<uint64_t*>(out_code + static_cast<size_t>(row) * code_stride)[b] =
                packed8;
            out_scale[static_cast<size_t>(row) * scale_stride + b] = sb_u8;
            if constexpr (Terms == 2) {
                reinterpret_cast<uint64_t*>(
                    out_code + code_plane_stride + static_cast<size_t>(row) * code_stride)[b] =
                    packed8_1;
                out_scale[scale_plane_stride + static_cast<size_t>(row) * scale_stride + b] =
                    sb_u8_1;
            }
        }
        if (b == 0) {
            out_gs[row] = gs;
        }
    }

    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 4. Deterministic Weighted MoE Combine Kernel (FP32 accum, fused shared add, PDL)
//    One CTA per token, 128-bit vectorized loads/stores (8 BF16/FP16 per thread).
//    Sums each token's top_k slots in fixed k = 0..top_k-1 order -> bit-exact
//    reproducibility across CUDAGraph replays (max_abs_diff == 0.0).
// ---------------------------------------------------------------------------
template <typename OutT, typename WT>
__global__ __launch_bounds__(512) void streamk_moe_combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int32_t* __restrict__ slot_pos,
    const WT* __restrict__ weights,
    const OutT* __restrict__ shared,
    OutT* __restrict__ out,
    int H,
    int top_k)
{
    __shared__ int sh_pos[32];
    __shared__ float sh_w[32];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    arbi_pdl_wait();

    if (tid < top_k && tid < 32) {
        const int s = tok * top_k + tid;
        sh_pos[tid] = slot_pos[s];
        sh_w[tid] = scalar_to_f32(weights[s]);
    }
    __syncthreads();

    const int h8 = H >> 3;
    for (int col8 = tid; col8 < h8; col8 += static_cast<int>(blockDim.x)) {
        float acc[8];
        if (shared != nullptr) {
            const uint4 sv = reinterpret_cast<const uint4*>(
                shared + static_cast<size_t>(tok) * H)[col8];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(b2[i]);
                    acc[2 * i] = f.x;
                    acc[2 * i + 1] = f.y;
                }
            } else {
                const __half2* h2 = reinterpret_cast<const __half2*>(&sv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(h2[i]);
                    acc[2 * i] = f.x;
                    acc[2 * i + 1] = f.y;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = 0.0f;
            }
        }

        for (int k = 0; k < top_k; ++k) {
            const int pos = (k < 32) ? sh_pos[k] : slot_pos[tok * top_k + k];
            if (pos < 0) {
                continue;
            }
            const float w = (k < 32) ? sh_w[k] : scalar_to_f32(weights[tok * top_k + k]);
            const uint4 yv = reinterpret_cast<const uint4*>(
                y + static_cast<size_t>(pos) * H)[col8];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                acc[2 * i] = fmaf(f.x, w, acc[2 * i]);
                acc[2 * i + 1] = fmaf(f.y, w, acc[2 * i + 1]);
            }
        }

        uint4 ov;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ob2[i] = __float22bfloat162_rn(make_float2(acc[2 * i], acc[2 * i + 1]));
            }
        } else {
            __half2* oh2 = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                oh2[i] = __float22half2_rn(make_float2(acc[2 * i], acc[2 * i + 1]));
            }
        }
        reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * H)[col8] = ov;
    }

    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 5. Hardware Blackwell MXFP8 Quantize + Optional Expert-Slot Scatter (PDL)
//    Zero CTA reduction (gs=1.0f, UE8M0 per-32 block scale, E4M3FN codes).
//    16 elements/thread, warp shuffle across adjacent pairs (b ^ 1) for 32-elem
//    block amax, native cvt.rn.satfinite.e4m3x2.f32, coalesced uint4 stores.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float prep_ue8m0_value(int b)
{
    if (b == 0) {
        return __uint_as_float(0x00400000u);  // 2^-127
    }
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ int prep_ue8m0_ceil(float t)
{
    if (!(t > 0.0f)) {
        return 0;
    }
    const uint32_t u = __float_as_uint(t);
    const uint32_t exp_bits = (u >> 23) & 0xffu;
    if (exp_bits == 0u) {
        return u > 0x00400000u ? 1 : 0;
    }
    const int E = static_cast<int>(exp_bits) - 127 + ((u & 0x7fffffu) != 0u ? 1 : 0);
    return E < -127 ? 0 : (E > 127 ? 254 : E + 127);
}

__device__ __forceinline__ uint16_t prep_cvt_f32x2_to_e4m3x2(float a, float b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    const __nv_fp8_storage_t lo = __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t hi = __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
#endif
}

template <typename SrcT, bool IsScatter, int MaxThreads>
__global__ __launch_bounds__(MaxThreads) void streamk_mxfp8_quant_kernel(
    const SrcT* __restrict__ x,
    int K,
    const int32_t* __restrict__ slot_pos,  // [T * top_k] when IsScatter, else nullptr
    int top_k,
    const int32_t* __restrict__ valid_rows_ptr,  // optional &expert_offsets[n_experts] when !IsScatter
    uint8_t* __restrict__ out_code,
    uint8_t* __restrict__ out_scale)
{
    __shared__ int sh_pos[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);

    arbi_pdl_wait();

    if constexpr (!IsScatter) {
        if (valid_rows_ptr != nullptr && row >= *valid_rows_ptr) {
            arbi_pdl_release();
            return;
        }
    }

    if constexpr (IsScatter) {
        if (b < top_k && b < 32) {
            sh_pos[b] = slot_pos[row * top_k + b];
        }
        __syncthreads();
    }

    const int n_chunks16 = K >> 4;
    const bool mine = (b < n_chunks16);
    float v[16];
    float amax = 0.0f;
    if (mine) {
        prep_load16_f32<SrcT>(x + static_cast<size_t>(row) * K + (b << 4), v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(v[i]));
        }
    }
    // Exchange across adjacent 16-element halves (b and b ^ 1) to form 32-element block amax.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint4 packed16 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sbyte = 127u;
    if (mine) {
        const float want = amax * (1.0f / 448.0f);
        const int sb = prep_ue8m0_ceil(want);
        const float step = prep_ue8m0_value(sb);
        const float inv = (amax > 0.0f && step != 0.0f) ? (1.0f / step) : 0.0f;
        uint16_t out16[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out16[i] = prep_cvt_f32x2_to_e4m3x2(v[2 * i] * inv, v[2 * i + 1] * inv);
        }
        packed16 = *reinterpret_cast<const uint4*>(out16);
        sbyte = static_cast<uint8_t>(inv != 0.0f ? sb : 127);
    }

    const size_t code_stride = static_cast<size_t>(K);
    const size_t scale_stride = static_cast<size_t>(K >> 5);

    if constexpr (IsScatter) {
        for (int k = 0; k < top_k; ++k) {
            const int pos = (k < 32) ? sh_pos[k] : slot_pos[row * top_k + k];
            if (pos >= 0 && mine) {
                reinterpret_cast<uint4*>(out_code + static_cast<size_t>(pos) * code_stride)[b] =
                    packed16;
                if ((b & 1) == 0) {
                    out_scale[static_cast<size_t>(pos) * scale_stride + (b >> 1)] = sbyte;
                }
            }
        }
    } else {
        if (mine) {
            reinterpret_cast<uint4*>(out_code + static_cast<size_t>(row) * code_stride)[b] =
                packed16;
            if ((b & 1) == 0) {
                out_scale[static_cast<size_t>(row) * scale_stride + (b >> 1)] = sbyte;
            }
        }
    }

    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// 6. Arch #11: Epilogue-Fused RMSNorm+Quant & SwiGLU+Quant (NVFP4 & FP8)
//    Eliminates intermediate BF16 HBM round-trips and extra kernel launches.
// ---------------------------------------------------------------------------
template <int Terms>
__device__ __forceinline__ void prep_quant16_nvfp4(
    float* v,
    float blk_amax,
    float gs,
    bool search,
    uint64_t& packed8,
    uint8_t& sb_u8,
    uint64_t& packed8_1,
    uint8_t& sb_u8_1)
{
    const float inv_gs = 1.0f / gs;
    const float want = blk_amax * inv_gs / 6.0f;
    int sb = prep_ue4m3_ceil(want);
    float step = prep_ue4m3_value(sb) * gs;
    const float inv = (blk_amax > 0.0f && step != 0.0f) ? (1.0f / step) : 0.0f;
    if (search && blk_amax > 0.0f && sb > 1) {
        const float e_hi = prep_e2m1_err16(v, step, inv, &packed8);
        const float lower = prep_ue4m3_value(sb - 1) * gs;
        if (lower > 0.0f) {
            uint64_t packed_lo = 0ull;
            const float e_lo = prep_e2m1_err16(v, lower, 1.0f / lower, &packed_lo);
            if (e_lo < e_hi) {
                --sb;
                step = lower;
                packed8 = packed_lo;
            }
        }
    } else {
        uint8_t bytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bytes[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv);
        }
        packed8 = *reinterpret_cast<const uint64_t*>(bytes);
    }
    sb_u8 = static_cast<uint8_t>(inv != 0.0f ? sb : 0);

    if constexpr (Terms == 2) {
        float r_amax = 0.0f;
        if (inv != 0.0f && step > 0.0f) {
            const uint8_t* bytes0 = reinterpret_cast<const uint8_t*>(&packed8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 q = prep_cvt_e2m1x2_to_f32x2(bytes0[i]);
                v[2 * i] -= q.x * step;
                v[2 * i + 1] -= q.y * step;
                r_amax = fmaxf(r_amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
            }
        }
        const float want1 = r_amax * inv_gs / 6.0f;
        int sb1 = prep_ue4m3_ceil(want1);
        float step1 = prep_ue4m3_value(sb1) * gs;
        const float inv1 = (r_amax > 0.0f && step1 != 0.0f) ? (1.0f / step1) : 0.0f;
        if (search && r_amax > 0.0f && sb1 > 1) {
            const float e_hi1 = prep_e2m1_err16(v, step1, inv1, &packed8_1);
            const float lower1 = prep_ue4m3_value(sb1 - 1) * gs;
            if (lower1 > 0.0f) {
                uint64_t packed_lo1 = 0ull;
                const float e_lo1 = prep_e2m1_err16(v, lower1, 1.0f / lower1, &packed_lo1);
                if (e_lo1 < e_hi1) {
                    --sb1;
                    packed8_1 = packed_lo1;
                }
            }
        } else if (inv1 != 0.0f) {
            uint8_t bytes1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bytes1[i] = prep_cvt_f32x2_to_e2m1x2(v[2 * i] * inv1, v[2 * i + 1] * inv1);
            }
            packed8_1 = *reinterpret_cast<const uint64_t*>(bytes1);
        }
        sb_u8_1 = static_cast<uint8_t>(inv1 != 0.0f ? sb1 : 0);
    }
}

// 6a. Fused [Optional Residual Add] + RMSNorm + NVFP4 Quant (1 CTA/row, zero BF16 HBM round-trip)
template <typename SrcT, typename WT, bool HasResidual, int MaxThreads, int Terms = 1>
__global__ __launch_bounds__(MaxThreads) void streamk_add_rmsnorm_nvfp4_quant_kernel(
    const SrcT* __restrict__ x,
    SrcT* __restrict__ residual,  // in-place updated to residual + x when HasResidual
    const WT* __restrict__ norm_weight,
    int K,
    int out_rows,
    float eps,
    float weight_offset,
    uint8_t* __restrict__ out_code,
    uint8_t* __restrict__ out_scale,
    float* __restrict__ out_gs,
    bool search)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    __shared__ float sh_sum[32];
    __shared__ float sh_max[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);
    const int n_blocks = K >> 4;
    const bool mine = (b < n_blocks);

    arbi_pdl_wait();

    float v[16];
    float sq = 0.0f;
    if (mine) {
        const size_t off = static_cast<size_t>(row) * K + (b << 4);
        prep_load16_f32<SrcT>(x + off, v);
        if constexpr (HasResidual) {
            float r[16];
            prep_load16_f32<SrcT>(residual + off, r);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] += r[i];
            }
            prep_store16_f32<SrcT>(residual + off, v);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            sq = fmaf(v[i], v[i], sq);
        }
    }

    const float total_sq = prep_cta_sum(sq, sh_sum);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

    float blk_amax = 0.0f;
    if (mine) {
        float w[16];
        prep_load16_f32<WT>(norm_weight + (b << 4), w);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = v[i] * inv_rms * (w[i] + weight_offset);
            blk_amax = fmaxf(blk_amax, fabsf(v[i]));
        }
    }

    const float row_amax = prep_cta_max(blk_amax, sh_max);
    const float gs = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;

    if (mine) {
        uint64_t packed8 = 0ull;
        uint8_t sb_u8 = 0u;
        uint64_t packed8_1 = 0ull;
        uint8_t sb_u8_1 = 0u;
        prep_quant16_nvfp4<Terms>(v, blk_amax, gs, search, packed8, sb_u8, packed8_1, sb_u8_1);

        const size_t code_stride = static_cast<size_t>(K >> 1);
        const size_t scale_stride = static_cast<size_t>(n_blocks);
        reinterpret_cast<uint64_t*>(out_code + static_cast<size_t>(row) * code_stride)[b] = packed8;
        out_scale[static_cast<size_t>(row) * scale_stride + b] = sb_u8;
        if constexpr (Terms == 2) {
            const size_t code_plane_stride = static_cast<size_t>(out_rows) * code_stride;
            const size_t scale_plane_stride = static_cast<size_t>(out_rows) * scale_stride;
            reinterpret_cast<uint64_t*>(
                out_code + code_plane_stride + static_cast<size_t>(row) * code_stride)[b] =
                packed8_1;
            out_scale[scale_plane_stride + static_cast<size_t>(row) * scale_stride + b] = sb_u8_1;
        }
    }
    if (b == 0) {
        out_gs[row] = gs;
    }

    arbi_pdl_release();
}

// 6b. Fused SwiGLU + NVFP4 Quant (1 CTA/row, reads [gate | up] or separate gate/up once)
template <typename SrcT, bool HasSeparateUp, int MaxThreads, int Terms = 1>
__global__ __launch_bounds__(MaxThreads) void streamk_swiglu_nvfp4_quant_kernel(
    const SrcT* __restrict__ x,
    const SrcT* __restrict__ up,
    int I,
    const int32_t* __restrict__ valid_rows_ptr,
    int out_rows,
    float clamp_limit,
    uint8_t* __restrict__ out_code,
    uint8_t* __restrict__ out_scale,
    float* __restrict__ out_gs,
    bool search)
{
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    __shared__ float sh_max[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);

    arbi_pdl_wait();

    if (valid_rows_ptr != nullptr && row >= *valid_rows_ptr) {
        arbi_pdl_release();
        return;
    }

    const int n_blocks = I >> 4;
    const bool mine = (b < n_blocks);
    float v[16];
    float blk_amax = 0.0f;
    if (mine) {
        float g[16];
        float u[16];
        if constexpr (HasSeparateUp) {
            const size_t off = static_cast<size_t>(row) * I + (b << 4);
            prep_load16_f32<SrcT>(x + off, g);
            prep_load16_f32<SrcT>(up + off, u);
        } else {
            const size_t row_off = static_cast<size_t>(row) * (2 * I);
            prep_load16_f32<SrcT>(x + row_off + (b << 4), g);
            prep_load16_f32<SrcT>(x + row_off + I + (b << 4), u);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float gi = g[i];
            float ui = u[i];
            if (clamp_limit > 0.0f) {
                gi = fminf(gi, clamp_limit);
                ui = fmaxf(-clamp_limit, fminf(clamp_limit, ui));
            }
            const float s = gi / (1.0f + __expf(-gi));
            v[i] = s * ui;
            blk_amax = fmaxf(blk_amax, fabsf(v[i]));
        }
    }

    const float row_amax = prep_cta_max(blk_amax, sh_max);
    const float gs = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;

    if (mine) {
        uint64_t packed8 = 0ull;
        uint8_t sb_u8 = 0u;
        uint64_t packed8_1 = 0ull;
        uint8_t sb_u8_1 = 0u;
        prep_quant16_nvfp4<Terms>(v, blk_amax, gs, search, packed8, sb_u8, packed8_1, sb_u8_1);

        const size_t code_stride = static_cast<size_t>(I >> 1);
        const size_t scale_stride = static_cast<size_t>(n_blocks);
        reinterpret_cast<uint64_t*>(out_code + static_cast<size_t>(row) * code_stride)[b] = packed8;
        out_scale[static_cast<size_t>(row) * scale_stride + b] = sb_u8;
        if constexpr (Terms == 2) {
            const size_t code_plane_stride = static_cast<size_t>(out_rows) * code_stride;
            const size_t scale_plane_stride = static_cast<size_t>(out_rows) * scale_stride;
            reinterpret_cast<uint64_t*>(
                out_code + code_plane_stride + static_cast<size_t>(row) * code_stride)[b] =
                packed8_1;
            out_scale[scale_plane_stride + static_cast<size_t>(row) * scale_stride + b] = sb_u8_1;
        }
    }
    if (b == 0) {
        out_gs[row] = gs;
    }

    arbi_pdl_release();
}

// 6c. Fused [Optional Residual Add] + [Optional RMSNorm] + Per-Token Dynamic FP8 E4M3FN Quant
//     SinglePass=true (K <= 16384): 1 HBM read of x, 0 BF16 round-trips.
//     SinglePass=false (K > 16384): multi-chunk CTA loop for arbitrarily wide K.
template <typename SrcT, typename WT, bool HasResidual, bool HasNorm, bool SinglePass, int MaxThreads>
__global__ __launch_bounds__(MaxThreads) void streamk_add_rmsnorm_fp8_quant_kernel(
    const SrcT* __restrict__ x,
    SrcT* __restrict__ residual,
    const WT* __restrict__ norm_weight,
    int K,
    float eps,
    float weight_offset,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale)
{
    __shared__ float sh_sum[32];
    __shared__ float sh_max[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);
    const int n_blocks = K >> 4;

    arbi_pdl_wait();

    if constexpr (SinglePass) {
        const bool mine = (b < n_blocks);
        float v[16];
        float blk_amax = 0.0f;
        if constexpr (HasNorm) {
            float sq = 0.0f;
            if (mine) {
                const size_t off = static_cast<size_t>(row) * K + (b << 4);
                prep_load16_f32<SrcT>(x + off, v);
                if constexpr (HasResidual) {
                    float r[16];
                    prep_load16_f32<SrcT>(residual + off, r);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        v[i] += r[i];
                    }
                    prep_store16_f32<SrcT>(residual + off, v);
                }
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq = fmaf(v[i], v[i], sq);
                }
            }
            const float total_sq = prep_cta_sum(sq, sh_sum);
            const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
            if (mine) {
                float w[16];
                prep_load16_f32<WT>(norm_weight + (b << 4), w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] = v[i] * inv_rms * (w[i] + weight_offset);
                    blk_amax = fmaxf(blk_amax, fabsf(v[i]));
                }
            }
        } else {
            if (mine) {
                const size_t off = static_cast<size_t>(row) * K + (b << 4);
                prep_load16_f32<SrcT>(x + off, v);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    blk_amax = fmaxf(blk_amax, fabsf(v[i]));
                }
            }
        }

        const float row_amax = prep_cta_max(blk_amax, sh_max);
        const float sa = fmaxf(row_amax * (1.0f / 448.0f), 1e-6f);
        const float inv_sa = 1.0f / sa;

        if (mine) {
            uint16_t out16[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out16[i] = prep_cvt_f32x2_to_e4m3x2(v[2 * i] * inv_sa, v[2 * i + 1] * inv_sa);
            }
            reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(row) * K)[b] =
                *reinterpret_cast<const uint4*>(out16);
        }
        if (b == 0) {
            out_scale[row] = sa;
        }
    } else {
        float inv_rms = 1.0f;
        if constexpr (HasNorm) {
            float sq = 0.0f;
            for (int c = b; c < n_blocks; c += static_cast<int>(blockDim.x)) {
                float v[16];
                const size_t off = static_cast<size_t>(row) * K + (c << 4);
                prep_load16_f32<SrcT>(x + off, v);
                if constexpr (HasResidual) {
                    float r[16];
                    prep_load16_f32<SrcT>(residual + off, r);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        v[i] += r[i];
                    }
                }
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq = fmaf(v[i], v[i], sq);
                }
            }
            const float total_sq = prep_cta_sum(sq, sh_sum);
            inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
        }

        float blk_amax = 0.0f;
        for (int c = b; c < n_blocks; c += static_cast<int>(blockDim.x)) {
            float v[16];
            const size_t off = static_cast<size_t>(row) * K + (c << 4);
            prep_load16_f32<SrcT>(x + off, v);
            if constexpr (HasNorm && HasResidual) {
                float r[16];
                prep_load16_f32<SrcT>(residual + off, r);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] += r[i];
                }
            }
            if constexpr (HasNorm) {
                float w[16];
                prep_load16_f32<WT>(norm_weight + (c << 4), w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] = v[i] * inv_rms * (w[i] + weight_offset);
                    blk_amax = fmaxf(blk_amax, fabsf(v[i]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    blk_amax = fmaxf(blk_amax, fabsf(v[i]));
                }
            }
        }
        const float row_amax = prep_cta_max(blk_amax, sh_max);
        const float sa = fmaxf(row_amax * (1.0f / 448.0f), 1e-6f);
        const float inv_sa = 1.0f / sa;

        for (int c = b; c < n_blocks; c += static_cast<int>(blockDim.x)) {
            float v[16];
            const size_t off = static_cast<size_t>(row) * K + (c << 4);
            prep_load16_f32<SrcT>(x + off, v);
            if constexpr (HasNorm && HasResidual) {
                float r[16];
                prep_load16_f32<SrcT>(residual + off, r);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] += r[i];
                }
                prep_store16_f32<SrcT>(residual + off, v);
            }
            if constexpr (HasNorm) {
                float w[16];
                prep_load16_f32<WT>(norm_weight + (c << 4), w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] = v[i] * inv_rms * (w[i] + weight_offset);
                }
            }
            uint16_t out16[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out16[i] = prep_cvt_f32x2_to_e4m3x2(v[2 * i] * inv_sa, v[2 * i + 1] * inv_sa);
            }
            reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(row) * K)[c] =
                *reinterpret_cast<const uint4*>(out16);
        }
        if (b == 0) {
            out_scale[row] = sa;
        }
    }

    arbi_pdl_release();
}

// 6d. Fused SwiGLU + Per-Token Dynamic FP8 E4M3FN Quant (1 CTA/row)
template <typename SrcT, bool HasSeparateUp, bool SinglePass, int MaxThreads>
__global__ __launch_bounds__(MaxThreads) void streamk_swiglu_fp8_quant_kernel(
    const SrcT* __restrict__ x,
    const SrcT* __restrict__ up,
    int I,
    float clamp_limit,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale)
{
    __shared__ float sh_max[32];

    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x);
    const int n_blocks = I >> 4;

    arbi_pdl_wait();

    if constexpr (SinglePass) {
        const bool mine = (b < n_blocks);
        float v[16];
        float blk_amax = 0.0f;
        if (mine) {
            float g[16];
            float u[16];
            if constexpr (HasSeparateUp) {
                const size_t off = static_cast<size_t>(row) * I + (b << 4);
                prep_load16_f32<SrcT>(x + off, g);
                prep_load16_f32<SrcT>(up + off, u);
            } else {
                const size_t row_off = static_cast<size_t>(row) * (2 * I);
                prep_load16_f32<SrcT>(x + row_off + (b << 4), g);
                prep_load16_f32<SrcT>(x + row_off + I + (b << 4), u);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float gi = g[i];
                float ui = u[i];
                if (clamp_limit > 0.0f) {
                    gi = fminf(gi, clamp_limit);
                    ui = fmaxf(-clamp_limit, fminf(clamp_limit, ui));
                }
                const float s = gi / (1.0f + __expf(-gi));
                v[i] = s * ui;
                blk_amax = fmaxf(blk_amax, fabsf(v[i]));
            }
        }
        const float row_amax = prep_cta_max(blk_amax, sh_max);
        const float sa = fmaxf(row_amax * (1.0f / 448.0f), 1e-6f);
        const float inv_sa = 1.0f / sa;

        if (mine) {
            uint16_t out16[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out16[i] = prep_cvt_f32x2_to_e4m3x2(v[2 * i] * inv_sa, v[2 * i + 1] * inv_sa);
            }
            reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(row) * I)[b] =
                *reinterpret_cast<const uint4*>(out16);
        }
        if (b == 0) {
            out_scale[row] = sa;
        }
    } else {
        float blk_amax = 0.0f;
        for (int c = b; c < n_blocks; c += static_cast<int>(blockDim.x)) {
            float g[16];
            float u[16];
            if constexpr (HasSeparateUp) {
                const size_t off = static_cast<size_t>(row) * I + (c << 4);
                prep_load16_f32<SrcT>(x + off, g);
                prep_load16_f32<SrcT>(up + off, u);
            } else {
                const size_t row_off = static_cast<size_t>(row) * (2 * I);
                prep_load16_f32<SrcT>(x + row_off + (c << 4), g);
                prep_load16_f32<SrcT>(x + row_off + I + (c << 4), u);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float gi = g[i];
                float ui = u[i];
                if (clamp_limit > 0.0f) {
                    gi = fminf(gi, clamp_limit);
                    ui = fmaxf(-clamp_limit, fminf(clamp_limit, ui));
                }
                const float s = gi / (1.0f + __expf(-gi));
                blk_amax = fmaxf(blk_amax, fabsf(s * ui));
            }
        }
        const float row_amax = prep_cta_max(blk_amax, sh_max);
        const float sa = fmaxf(row_amax * (1.0f / 448.0f), 1e-6f);
        const float inv_sa = 1.0f / sa;

        for (int c = b; c < n_blocks; c += static_cast<int>(blockDim.x)) {
            float g[16];
            float u[16];
            float v[16];
            if constexpr (HasSeparateUp) {
                const size_t off = static_cast<size_t>(row) * I + (c << 4);
                prep_load16_f32<SrcT>(x + off, g);
                prep_load16_f32<SrcT>(up + off, u);
            } else {
                const size_t row_off = static_cast<size_t>(row) * (2 * I);
                prep_load16_f32<SrcT>(x + row_off + (c << 4), g);
                prep_load16_f32<SrcT>(x + row_off + I + (c << 4), u);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float gi = g[i];
                float ui = u[i];
                if (clamp_limit > 0.0f) {
                    gi = fminf(gi, clamp_limit);
                    ui = fmaxf(-clamp_limit, fminf(clamp_limit, ui));
                }
                const float s = gi / (1.0f + __expf(-gi));
                v[i] = s * ui;
            }
            uint16_t out16[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out16[i] = prep_cvt_f32x2_to_e4m3x2(v[2 * i] * inv_sa, v[2 * i + 1] * inv_sa);
            }
            reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(row) * I)[c] =
                *reinterpret_cast<const uint4*>(out16);
        }
        if (b == 0) {
            out_scale[row] = sa;
        }
    }

    arbi_pdl_release();
}

}  // namespace arbi_streamk_nvfp4
