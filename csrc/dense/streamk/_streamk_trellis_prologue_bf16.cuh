// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The fused prologues' sources written as bf16 rows, for the decode cells where a fused op keeps the route that
// reads bf16 (the decode kernels stage and rotate their own activations): one launch, as the model's compiled
// glue is one kernel there.
//
// The residual add and RMSNorm follows the model's two _forward_fused_add conventions (models/layers.py):
// with add_one (Qwen3_5RMSNorm) it normalizes the fp32 sum and multiplies by (1 + w) in fp32; without it
// (RMSNorm) it normalizes the rounded sum and multiplies the rounded result by w. Either way the residual keeps the
// rounded sum. A row's sum of squares comes first, so a CTA takes a row and holds the sum in shared memory. The other sources (_streamk_trellis_prep_block.cuh's
// SrcSiluMul, SrcMulSigmoid, SrcRmsnormGated) read block by block, a warp a (row, 128-point block).
#pragma once

#include "_streamk_trellis_prep_block.cuh"

namespace arbi::streamk {

template <class Src>
__global__ __launch_bounds__(256) void trellis_prologue_bf16_kernel(
    Src src, __nv_bfloat16* __restrict__ out, int M, int K)
{
    const int n_blk = K >> 7;
    const int pair = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (pair >= M * n_blk) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = pair / n_blk;
    const int off = ((pair - row * n_blk) << 7) + (lane << 2);
    float v[4];
    src.load(row, K, off, lane, v);
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 d;
    d.x = *reinterpret_cast<const uint32_t*>(&a);
    d.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * K + off) = d;
}

template <class Src>
inline void launch_trellis_prologue_bf16(const Src& src, __nv_bfloat16* out, int M, int K, cudaStream_t stream)
{
    const int pairs = M * (K >> 7);
    trellis_prologue_bf16_kernel<Src><<<(pairs + 7) / 8, 256, 0, stream>>>(src, out, M, K);
}

constexpr int kAddRmsBf16Threads = 1024;

// residual = residual_in (or residual) + x, rounded to the stream's dtype; out = the row's RMSNorm, as above.
// Shared memory: K floats.
template <typename WType, typename ResT = __nv_bfloat16>
__global__ __launch_bounds__(kAddRmsBf16Threads) void trellis_add_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, ResT* __restrict__ residual, const ResT* __restrict__ residual_in,
    const WType* __restrict__ weight, float eps, bool add_one, __nv_bfloat16* __restrict__ out, int K)
{
    using Res = residual_t::Res<ResT>;
    constexpr int kWarpsHere = kAddRmsBf16Threads / 32;
    extern __shared__ __align__(16) float s_sum32[];
    __shared__ float s_red[kWarpsHere];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(row) * K;
    ResT* res_dst = residual + base;
    const ResT* res_src = residual_in != nullptr ? residual_in + base : res_dst;

    float ss = 0.0f;
    for (int off = tid * 4; off < K; off += kAddRmsBf16Threads * 4) {
        float xv[4], rv[4];
        trellis_pb::bf16x4(*reinterpret_cast<const uint2*>(x + base + off), xv);
        residual_t::load4(res_src + off, rv);
        float4 s = make_float4(rv[0] + xv[0], rv[1] + xv[1], rv[2] + xv[2], rv[3] + xv[3]);
        typename Res::Packed d;
        Res::put_lo(d, s.x, s.y);
        Res::put_hi(d, s.z, s.w);
        if (!add_one) {
            float r[4];
            Res::unpack(d, r);
            s = make_float4(r[0], r[1], r[2], r[3]);
        }
        *reinterpret_cast<typename Res::Packed*>(res_dst + off) = d;
        *reinterpret_cast<float4*>(s_sum32 + off) = s;
        ss = fmaf(s.x, s.x, ss); ss = fmaf(s.y, s.y, ss);
        ss = fmaf(s.z, s.z, ss); ss = fmaf(s.w, s.w, ss);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    float tot = lane < kWarpsHere ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    const float inv_rms = rsqrtf(tot / static_cast<float>(K) + eps);
    for (int off = tid * 4; off < K; off += kAddRmsBf16Threads * 4) {
        const float4 s = *reinterpret_cast<const float4*>(s_sum32 + off);
        float wv[4], v[4] = {s.x * inv_rms, s.y * inv_rms, s.z * inv_rms, s.w * inv_rms};
        trellis_pb::weight4(weight + off, wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = add_one ? v[j] * (wv[j] + 1.0f) : __bfloat162float(__float2bfloat16_rn(v[j])) * wv[j];
        }
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 d;
        d.x = *reinterpret_cast<const uint32_t*>(&n0);
        d.y = *reinterpret_cast<const uint32_t*>(&n1);
        *reinterpret_cast<uint2*>(out + base + off) = d;
    }
}

// K floats of shared memory a CTA; past the default 48 KB the caller raises the kernel's limit once.
template <typename WType, typename ResT = __nv_bfloat16>
inline void launch_trellis_add_rmsnorm_bf16(
    const __nv_bfloat16* x, ResT* residual, const ResT* residual_in, const WType* weight, float eps, bool add_one,
    __nv_bfloat16* out, int M, int K, cudaStream_t stream)
{
    const int smem = K * static_cast<int>(sizeof(float));
    trellis_add_rmsnorm_bf16_kernel<WType, ResT><<<M, kAddRmsBf16Threads, smem, stream>>>(
        x, residual, residual_in, weight, eps, add_one, out, K);
}

}  // namespace arbi::streamk
