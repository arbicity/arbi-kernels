// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Activation prep for the skinny trellis GEMM's per-block form (up to kBlockScaleRows rows): rotated
// (H_128) and quantized to int8 with a scale per (row, 128-point block), the decode kernels' granularity.
//
// A block's scale needs only that block, so a warp takes one (row, block) and the launch spreads over the
// card, where a per-row scale makes one CTA walk each whole row and the launch is bound by that walk. The
// fused forms (SiLU-mul, sigmoid gate, per-head gated RMSNorm) read their inputs block by block too; only
// the residual RMSNorm needs a whole-row sum first, so it keeps a CTA a row and quantizes each block as
// soon as it is normalized.
//
// Scales are [K / 128, stride]: one k step's rows side by side, as the GEMM reads them.
#pragma once

#include <type_traits>

#include "_streamk_residual_t.cuh"
#include "_streamk_trellis_loader.cuh"

namespace arbi::streamk {
namespace trellis_pb {

// The widest row count the per-block form serves: two of the skinny kernel's 16-row fragments, the
// speculative verify widths; wider steps keep the per-row form.
constexpr int kBlockScaleRows = 32;

__device__ __forceinline__ void bf16x4(uint2 raw, float v[4])
{
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

template <typename WType>
__device__ __forceinline__ void weight4(const WType* w, float v[4])
{
    if constexpr (std::is_same_v<WType, float>) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(w));
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        bf16x4(__ldg(reinterpret_cast<const uint2*>(w)), v);
    }
}

struct SrcPlain {
    const __nv_bfloat16* x;
    __device__ __forceinline__ void load(int row, int K, int off, int, float v[4]) const
    {
        bf16x4(__ldg(reinterpret_cast<const uint2*>(x + static_cast<int64_t>(row) * K + off)), v);
    }
};

// gate_up [M, 2K]: silu(gate) * up.
struct SrcSiluMul {
    const __nv_bfloat16* gate_up;
    __device__ __forceinline__ void load(int row, int K, int off, int, float v[4]) const
    {
        const __nv_bfloat16* g = gate_up + static_cast<int64_t>(row) * (2 * K) + off;
        float gv[4], uv[4];
        bf16x4(__ldg(reinterpret_cast<const uint2*>(g)), gv);
        bf16x4(__ldg(reinterpret_cast<const uint2*>(g + K)), uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = (gv[j] / (1.0f + expf(-gv[j]))) * uv[j];
    }
};

// x * sigmoid(gate), both [M, K].
struct SrcMulSigmoid {
    const __nv_bfloat16* x;
    const __nv_bfloat16* gate;
    __device__ __forceinline__ void load(int row, int K, int off, int, float v[4]) const
    {
        const int64_t o = static_cast<int64_t>(row) * K + off;
        float xv[4], gv[4];
        bf16x4(__ldg(reinterpret_cast<const uint2*>(x + o)), xv);
        bf16x4(__ldg(reinterpret_cast<const uint2*>(gate + o)), gv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xv[j] * (1.0f / (1.0f + __expf(-gv[j])));
    }
};

// RMSNorm of each 128-wide head of core, times weight [128], gated by z * sigmoid(z); z may be row-strided.
template <typename WType>
struct SrcRmsnormGated {
    const __nv_bfloat16* core;
    const __nv_bfloat16* z;
    const WType* weight;
    float eps;
    int64_t z_stride_m;
    __device__ __forceinline__ void load(int row, int K, int off, int lane, float v[4]) const
    {
        float cv[4], zv[4], wv[4];
        bf16x4(__ldg(reinterpret_cast<const uint2*>(core + static_cast<int64_t>(row) * K + off)), cv);
        bf16x4(__ldg(reinterpret_cast<const uint2*>(z + static_cast<int64_t>(row) * z_stride_m + off)), zv);
        weight4(weight + (lane << 2), wv);
        float ss = cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2] + cv[3] * cv[3];
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float n_bf16 = __bfloat162float(__float2bfloat16_rn(cv[j] * inv_rms));
            v[j] = (n_bf16 * wv[j]) * (zv[j] * (1.0f / (1.0f + __expf(-zv[j]))));
        }
    }
};

}  // namespace trellis_pb

// A warp a (row, 128-point block), row-major, so a CTA's warps read one row's consecutive blocks.
template <class Src>
__global__ __launch_bounds__(256) void trellis_prep_block_kernel(
    Src src, int8_t* __restrict__ a_out, float* __restrict__ s_out, int M, int K, int s_stride)
{
    const int n_blk = K >> 7;
    const int pair = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (pair >= M * n_blk) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = pair / n_blk;
    const int blk = pair - row * n_blk;
    float v[4];
    src.load(row, K, (blk << 7) + (lane << 2), lane, v);
    trellis_detail::quant_block_f(v[0], v[1], v[2], v[3], lane,
        reinterpret_cast<uint32_t*>(a_out + static_cast<int64_t>(row) * K + (blk << 7)), s_out + blk * s_stride + row);
}

template <class Src>
inline void launch_trellis_prep_block(
    const Src& src, int8_t* a_out, float* s_out, int M, int K, int s_stride, cudaStream_t stream)
{
    const int pairs = M * (K >> 7);
    trellis_prep_block_kernel<Src><<<(pairs + 7) / 8, 256, 0, stream>>>(src, a_out, s_out, M, K, s_stride);
}

// residual = residual_in (or residual) + x, then RMSNorm(residual) * (weight [+ 1]) quantized by block; the
// normalized rows also go to norm_out when given. The row's sum of squares comes first, so a CTA takes a
// row; it stages the sum, rounded to the stream's dtype, in shared memory (K elements of ResT) and quantizes
// each block straight from its warp's registers.
constexpr int kAddRmsThreads = 1024;

template <typename WType, typename ResT = __nv_bfloat16>
__global__ __launch_bounds__(kAddRmsThreads) void trellis_prep_add_rmsnorm_block_kernel(
    const __nv_bfloat16* __restrict__ x, ResT* __restrict__ residual, const ResT* __restrict__ residual_in,
    const WType* __restrict__ weight, float eps, bool add_one, int8_t* __restrict__ a_out,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ norm_out, int K, int s_stride)
{
    using Res = residual_t::Res<ResT>;
    constexpr int kWarpsHere = kAddRmsThreads / 32;
    extern __shared__ __align__(16) __nv_bfloat16 s_raw[];
    ResT* s_sum = reinterpret_cast<ResT*>(s_raw);
    __shared__ float s_red[kWarpsHere];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(row) * K;
    ResT* res_dst = residual + base;
    const ResT* res_src = residual_in != nullptr ? residual_in + base : res_dst;

    float ss = 0.0f;
    for (int off = tid * 4; off < K; off += kAddRmsThreads * 4) {
        float xv[4], rv[4];
        trellis_pb::bf16x4(*reinterpret_cast<const uint2*>(x + base + off), xv);
        residual_t::load4(res_src + off, rv);
        typename Res::Packed d;
        Res::put_lo(d, xv[0] + rv[0], xv[1] + rv[1]);
        Res::put_hi(d, xv[2] + rv[2], xv[3] + rv[3]);
        *reinterpret_cast<typename Res::Packed*>(res_dst + off) = d;
        *reinterpret_cast<typename Res::Packed*>(s_sum + off) = d;
        float s[4];
        Res::unpack(d, s);
        ss = fmaf(s[0], s[0], ss); ss = fmaf(s[1], s[1], ss);
        ss = fmaf(s[2], s[2], ss); ss = fmaf(s[3], s[3], ss);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    float tot = lane < kWarpsHere ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    const float inv_rms = rsqrtf(tot / static_cast<float>(K) + eps);
    const float bias = add_one ? 1.0f : 0.0f;

    const int n_blk = K >> 7;
    for (int blk = warp; blk < n_blk; blk += kWarpsHere) {
        const int off = (blk << 7) + (lane << 2);
        float sv[4], wv[4], v[4];
        residual_t::load4(s_sum + off, sv);
        trellis_pb::weight4(weight + off, wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sv[j] * inv_rms * (wv[j] + bias);
        if (norm_out != nullptr) {
            const __nv_bfloat162 n0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 n1 = __floats2bfloat162_rn(v[2], v[3]);
            uint2 d;
            d.x = *reinterpret_cast<const uint32_t*>(&n0);
            d.y = *reinterpret_cast<const uint32_t*>(&n1);
            *reinterpret_cast<uint2*>(norm_out + base + off) = d;
        }
        trellis_detail::quant_block_f(v[0], v[1], v[2], v[3], lane,
            reinterpret_cast<uint32_t*>(a_out + base + (blk << 7)), s_out + blk * s_stride + row);
    }
}

}  // namespace arbi::streamk
