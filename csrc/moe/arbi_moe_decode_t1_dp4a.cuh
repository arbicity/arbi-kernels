// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Generalized T == 1 (bsz == 1) two-kernel PDL-chained INT8 __dp4a MoE decode
// for ARBI trellis_2d_l16 weights (R in {6..10}, codebook 3).
//
// Architecture:
//   1. arbi_moe_t1_gu_dp4a_kernel<R, CB>:
//      - Tile-aligned grid: grid_a = topk * nproj * (I / 128) * ks_a, where ks_a divides Hi / 128
//        (so every CTA owns one contiguous K-slice of ONE (slot, tile_i, proj): zero div/mod
//        and zero cross-tile arrivals; 4 CTAs/SM via __launch_bounds__(256, 4)).
//      - Last arrival per (slot, tile_i) runs H_128 + w_scale + act_gate + H_128 + int8 quant
//        directly in warp 0 registers, writing act_i8 [topk, I] + act_scale [topk, I/128].
//   2. arbi_moe_t1_down_dp4a_kernel<R, CB>:
//      - Tile-aligned grid: grid_b = topk * (Ho / 128) * ks_b, where ks_b divides I / 128.
//      - Overlaps STAGES-1 d_words cp.async prefetches + LUT load BEFORE arbi_pdl_wait().
//      - Reads act_i8 directly via __ldg (zero activation SMEM staging, zero mainloop barriers).
//      - When ks_b == 1 (whole-tile fast path): zero part_b traffic and zero ctr_b atomics —
//        reduces directly via 512B sOut[128] -> H_128 + d_svh + * rw -> atomicAdd into out_f32.
//      - Last slot arrival per tile_h adds optional sh_out + residual and writes BF16/FP16/FP32 out.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/glu_clamped.cuh"
#include "common/pdl.cuh"
#include "dense/streamk/_streamk_decode_ring.cuh"
#include "dense/streamk/_streamk_trellis_loader.cuh"
#include "moe/arbi_moe_decode_params.cuh"

namespace arbi_kernels::moe {

struct ArbiMoeT1Params {
    const void* x;
    bool x_bf16;
    const int64_t* sel;
    const void* rw;
    bool rw_bf16;

    const int64_t* g_words;
    const int64_t* g_svh;
    const int64_t* u_words;
    const int64_t* u_svh;
    const int64_t* d_words;
    const int64_t* d_svh;

    int topk;
    int n_local;
    int min_expert;
    int max_expert;
    int H;
    int Hi;
    int I;
    int Ho;
    int H_out;

    int act;
    float act_p0;
    float act_p1;
    bool gated;
    bool out_had;

    // Zero-at-rest workspace
    float* part_a;      // [topk * nproj * I]
    int* ctr_a;         // [topk * (I / 128)]
    uint32_t* act_i8;   // [topk * (I / 4)]
    float* act_scale;   // [topk * (I / 128)]
    float* part_b;      // [topk * Ho]
    int* ctr_b;         // [topk * (Ho / 128)]
    float* out_f32;     // [Ho]
    int* ctr_out;       // [Ho / 128]

    // Output (exactly one non-null)
    float* out_fp32;
    half* out_fp16;
    __nv_bfloat16* out_bf16;

    // Optional fused shared expert output (at most one non-null)
    const float* sh_fp32;
    const half* sh_fp16;
    const __nv_bfloat16* sh_bf16;

    // Optional fused BF16 residual
    const __nv_bfloat16* res_bf16;

    int* ovf;
};

namespace t1_detail {

__device__ __forceinline__ float slot_rw(const ArbiMoeT1Params& p, int s) {
    return p.rw_bf16
               ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.rw)[s])
               : __half2float(reinterpret_cast<const half*>(p.rw)[s]);
}

__device__ __forceinline__ int slot_local(const ArbiMoeT1Params& p, int s) {
    const int64_t e = p.sel[s];
    if (slot_rw(p, s) == 0.0f) return -1;
    if (p.min_expert >= 0 && (e < p.min_expert || e >= p.max_expert)) return -1;
    const int loc = p.min_expert >= 0 ? static_cast<int>(e - p.min_expert) : static_cast<int>(e);
    return (loc >= 0 && loc < p.n_local) ? loc : -1;
}

__device__ __forceinline__ float act_silu(float x) {
    return x * __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float act_gelu(float x) {
    constexpr float c = 0.797884560803f;
    float t = c * (x + 0.044715f * x * x * x);
    float r;
    asm("tanh.approx.f32 %0,%1;\n\t" : "=f"(r) : "f"(t));
    return 0.5f * x * (1.0f + r);
}

__device__ __forceinline__ float act_softcap(float gc, float uc, float g, float u) {
    return (gc * tanhf(g / gc)) * __fdividef(1.0f, 1.0f + __expf(-g)) * (uc * tanhf(u / uc));
}

__device__ __forceinline__ float act_gate(int act, float p0, float p1, bool gated, float g, float u) {
    if (!gated) return fmaxf(0.0f, u) * u;
    if (act == MOE_COOP2_ACT_SILU) return act_silu(g) * u;
    if (act == MOE_COOP2_ACT_POST_SILU_CLIP)
        return arbi_glu::clamp_gate(act_silu(g), p0) * arbi_glu::clamp_up(u, p0);
    if (act == MOE_COOP2_ACT_SOFTCAP) return act_softcap(p0, p1, g, u);
    if (act == MOE_COOP2_ACT_CLAMPED)
        return arbi_glu::glu_clamped(g, u, p0, p1, 0.0f,
                                     [](float x, float ax) { return x * __fdividef(1.0f, 1.0f + __expf(-ax)); });
    if (act == MOE_COOP2_ACT_CLAMPED_SHIFTED)
        return arbi_glu::glu_clamped(g, u, p0, p1, 1.0f,
                                     [](float x, float ax) { return x * __fdividef(1.0f, 1.0f + __expf(-ax)); });
    if (act == MOE_COOP2_ACT_GELU) return act_gelu(g) * u;
    const float r = fmaxf(0.0f, g);
    return r * r * u;
}

__device__ __forceinline__ void scale_h4(const half* ptr, float& v0, float& v1, float& v2, float& v3) {
    const __half2 s01 = __ldg(reinterpret_cast<const __half2*>(ptr));
    const __half2 s23 = __ldg(reinterpret_cast<const __half2*>(ptr) + 1);
    v0 *= __low2float(s01);
    v1 *= __high2float(s01);
    v2 *= __low2float(s23);
    v3 *= __high2float(s23);
}

__device__ __forceinline__ bool nonfinite4(float a, float b, float c, float d) {
    constexpr float m = 3.0e38f;
    return !(fabsf(a) <= m) || !(fabsf(b) <= m) || !(fabsf(c) <= m) || !(fabsf(d) <= m);
}

__device__ __forceinline__ void count_ovf(const ArbiMoeT1Params& p, bool bad, int lane) {
    if (!p.ovf) return;
    if (__ballot_sync(0xFFFFFFFFu, bad) && lane == 0) atomicAdd(p.ovf, 1);
}

__device__ __forceinline__ void load_x4(const ArbiMoeT1Params& p, int col,
                                        float& v0, float& v1, float& v2, float& v3) {
    v0 = v1 = v2 = v3 = 0.0f;
    if (col + 3 < p.H) {
        const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
            reinterpret_cast<const uint16_t*>(p.x) + col));
        if (p.x_bf16) {
            arbi::streamk::ring::bf16x4(raw, v0, v1, v2, v3);
        } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw));
            const float2 f1 = __half22float2(*(reinterpret_cast<const __half2*>(&raw) + 1));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        }
    } else if (col < p.H) {
        if (p.x_bf16) {
            const auto* xp = reinterpret_cast<const __nv_bfloat16*>(p.x) + col;
            if (col + 0 < p.H) v0 = __bfloat162float(xp[0]);
            if (col + 1 < p.H) v1 = __bfloat162float(xp[1]);
            if (col + 2 < p.H) v2 = __bfloat162float(xp[2]);
        } else {
            const auto* xp = reinterpret_cast<const half*>(p.x) + col;
            if (col + 0 < p.H) v0 = __half2float(xp[0]);
            if (col + 1 < p.H) v1 = __half2float(xp[1]);
            if (col + 2 < p.H) v2 = __half2float(xp[2]);
        }
    }
}

__device__ __forceinline__ void finish_out_tile(const ArbiMoeT1Params& p, int th_f, int lane) {
    namespace ring = arbi::streamk::ring;
    const int col = th_f * 128 + (lane << 2);
    float4* po = reinterpret_cast<float4*>(p.out_f32 + col);
    const float4 vo = __ldcg(po);
    __stcg(po, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    float o0 = vo.x, o1 = vo.y, o2 = vo.z, o3 = vo.w;
    if (col < p.H) {
        if (p.sh_bf16) {
            if (col + 3 < p.H) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(p.sh_bf16 + col));
                float s0, s1, s2, s3;
                ring::bf16x4(raw, s0, s1, s2, s3);
                o0 += s0; o1 += s1; o2 += s2; o3 += s3;
            } else {
                if (col + 0 < p.H) o0 += __bfloat162float(p.sh_bf16[col + 0]);
                if (col + 1 < p.H) o1 += __bfloat162float(p.sh_bf16[col + 1]);
                if (col + 2 < p.H) o2 += __bfloat162float(p.sh_bf16[col + 2]);
            }
        } else if (p.sh_fp16) {
            if (col + 0 < p.H) o0 += __half2float(p.sh_fp16[col + 0]);
            if (col + 1 < p.H) o1 += __half2float(p.sh_fp16[col + 1]);
            if (col + 2 < p.H) o2 += __half2float(p.sh_fp16[col + 2]);
            if (col + 3 < p.H) o3 += __half2float(p.sh_fp16[col + 3]);
        } else if (p.sh_fp32) {
            if (col + 0 < p.H) o0 += p.sh_fp32[col + 0];
            if (col + 1 < p.H) o1 += p.sh_fp32[col + 1];
            if (col + 2 < p.H) o2 += p.sh_fp32[col + 2];
            if (col + 3 < p.H) o3 += p.sh_fp32[col + 3];
        }
        if (p.res_bf16) {
            if (col + 3 < p.H) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(p.res_bf16 + col));
                float r0, r1, r2, r3;
                ring::bf16x4(raw, r0, r1, r2, r3);
                o0 += r0; o1 += r1; o2 += r2; o3 += r3;
            } else {
                if (col + 0 < p.H) o0 += __bfloat162float(p.res_bf16[col + 0]);
                if (col + 1 < p.H) o1 += __bfloat162float(p.res_bf16[col + 1]);
                if (col + 2 < p.H) o2 += __bfloat162float(p.res_bf16[col + 2]);
            }
        }
    }
    count_ovf(p, nonfinite4(o0, o1, o2, o3), lane);
    if (col < p.H_out) {
        const int rem = p.H_out - col;
        if (p.out_bf16) {
            if (rem >= 4) {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(o0, o1);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(o2, o3);
                *reinterpret_cast<uint2*>(p.out_bf16 + col) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                               *reinterpret_cast<const uint32_t*>(&p1));
            } else {
                p.out_bf16[col + 0] = __float2bfloat16_rn(o0);
                if (rem > 1) p.out_bf16[col + 1] = __float2bfloat16_rn(o1);
                if (rem > 2) p.out_bf16[col + 2] = __float2bfloat16_rn(o2);
            }
        } else if (p.out_fp16) {
            p.out_fp16[col + 0] = __float2half_rn(o0);
            if (rem > 1) p.out_fp16[col + 1] = __float2half_rn(o1);
            if (rem > 2) p.out_fp16[col + 2] = __float2half_rn(o2);
            if (rem > 3) p.out_fp16[col + 3] = __float2half_rn(o3);
        } else {
            if (rem >= 4) *reinterpret_cast<float4*>(p.out_fp32 + col) = make_float4(o0, o1, o2, o3);
            else {
                p.out_fp32[col + 0] = o0;
                if (rem > 1) p.out_fp32[col + 1] = o1;
                if (rem > 2) p.out_fp32[col + 2] = o2;
            }
        }
    }
    if (lane == 0) p.ctr_out[th_f] = 0;
}

}  // namespace t1_detail

// -----------------------------------------------------------------------------
// Kernel 1: Tile-aligned T == 1 Gate/Up + Fused Activation + H_128 + INT8 Quant
// Grid = topk * nproj * (I / 128) * ks_a, where ks_a divides (Hi / 128).
// Each CTA owns one contiguous slice [kt0, kt0 + k_per) of ONE (slot, tile_i, proj).
// -----------------------------------------------------------------------------
template <int R_BITS, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_gu_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_a, int k_per)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    extern __shared__ __align__(16) uint8_t smem_ring[];
    uint32_t* sX = reinterpret_cast<uint32_t*>(smem_ring + ring::ring_bytes<kStep, STAGES>());
    float* sS = reinterpret_cast<float*>(sX + k_per * 32);
    __shared__ typename Loader::Tables tables;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_i_tiles = p.I >> 7;
    const int nproj = p.gated ? 2 : 1;

    int tmp = static_cast<int>(blockIdx.x);
    const int ks = tmp % ks_a; tmp /= ks_a;
    const int proj = tmp % nproj; tmp /= nproj;
    const int tile_i = tmp % num_i_tiles;
    const int slot = tmp / num_i_tiles;
    const int kt0 = ks * k_per;

    Loader loader{};
    loader.init_tables(tables, tid);
    // Wait for router (sel, rw) and x before reading them.
    arbi_pdl_wait();

    const int e = t1_detail::slot_local(p, slot);
    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (e >= 0) {
        const bool is_gate = p.gated && proj == 0;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>((is_gate ? p.g_words : p.u_words)[e]);
        const int64_t strip_bytes = static_cast<int64_t>(p.Hi) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_i * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && e >= 0) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    // Stage the k_per 128-point blocks of x[0, :] needed by this CTA.
    if (e >= 0) {
        for (int sl = warp; sl < k_per; sl += ring::kWarps) {
            float v0, v1, v2, v3;
            t1_detail::load_x4(p, ((kt0 + sl) << 7) + (lane << 2), v0, v1, v2, v3);
            arbi::streamk::trellis_detail::quant_block_f(v0, v1, v2, v3, lane, sX + sl * 32, sS + sl);
        }
    }
    __syncthreads();

    float facc0 = 0.0f, facc1 = 0.0f;
    if (e >= 0) {
        #pragma unroll 1
        for (int i = 0; i < k_per; ++i) {
            ring::cp_async_wait<STAGES - 2>();
            __syncwarp();
            if (i + STAGES - 1 < k_per) {
                ring::copy_run<kStep>(ring_w + ((i + STAGES - 1) % STAGES) * kStep,
                                      w_ptr + static_cast<int64_t>(i + STAGES - 1) * kStep, lane, pol);
            }
            ring::cp_async_commit();

            const uint8_t* stage = ring_w + (i % STAGES) * kStep;
            int iacc0 = 0, iacc1 = 0;
            #pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                uint32_t q0[4], q1[4];
                loader.unpack_strip_i8(stage, tables, lane, half_idx, q0, q1);
                const int aw = Loader::act_word(lane, half_idx);
                const uint4 a = *reinterpret_cast<const uint4*>(sX + i * 32 + aw);
                int i0 = 0, i1 = 0;
                i0 = __dp4a(static_cast<int>(a.x), static_cast<int>(q0[0]), i0);
                i0 = __dp4a(static_cast<int>(a.y), static_cast<int>(q0[1]), i0);
                i0 = __dp4a(static_cast<int>(a.z), static_cast<int>(q0[2]), i0);
                i0 = __dp4a(static_cast<int>(a.w), static_cast<int>(q0[3]), i0);
                i1 = __dp4a(static_cast<int>(a.x), static_cast<int>(q1[0]), i1);
                i1 = __dp4a(static_cast<int>(a.y), static_cast<int>(q1[1]), i1);
                i1 = __dp4a(static_cast<int>(a.z), static_cast<int>(q1[2]), i1);
                i1 = __dp4a(static_cast<int>(a.w), static_cast<int>(q1[3]), i1);
                iacc0 = half_idx ? iacc0 + i0 : i0;
                iacc1 = half_idx ? iacc1 + i1 : i1;
            }
            const float sc = sS[i];
            facc0 = fmaf(static_cast<float>(iacc0), sc, facc0);
            facc1 = fmaf(static_cast<float>(iacc1), sc, facc1);
        }

        facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, Loader::kSumXor0);
        facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, Loader::kSumXor1);
        facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, Loader::kSumXor0);
        facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, Loader::kSumXor1);
        if ((lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
            const int c0 = warp * 16 + Loader::strip_col(lane);
            float* part = p.part_a + (static_cast<int64_t>(slot) * nproj + proj) * p.I + tile_i * 128;
            atomicAdd(part + c0, facc0);
            atomicAdd(part + c0 + Loader::kColStride, facc1);
        }
    }

    ring::cp_async_wait<0>();
    // Release Kernel 2 before epilogue so its d_words cp.async prefetches overlap our SiLU epilogue.
    arbi_pdl_release();
    __syncthreads();
    if (warp != 0) return;

    const int gf = slot * num_i_tiles + tile_i;
    int last = 0;
    if (lane == 0) {
        last = (ring::arrive(p.ctr_a[gf], 1) + 1 == nproj * ks_a) ? 1 : 0;
    }
    last = __shfl_sync(0xFFFFFFFFu, last, 0);
    if (!last) return;

    const int col = tile_i * 128 + (lane << 2);
    const int up_proj = p.gated ? 1 : 0;
    float4* pu = reinterpret_cast<float4*>(p.part_a + (static_cast<int64_t>(slot) * nproj + up_proj) * p.I + col);
    const float4 vu = __ldcg(pu);
    __stcg(pu, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    float u0_v = vu.x, u1_v = vu.y, u2_v = vu.z, u3_v = vu.w;
    if (e >= 0) {
        if (p.out_had) arbi::streamk::trellis_detail::had128_warp_4(u0_v, u1_v, u2_v, u3_v, lane);
        t1_detail::scale_h4(reinterpret_cast<const half*>(p.u_svh[e]) + col, u0_v, u1_v, u2_v, u3_v);
    }

    float g0_v = u0_v, g1_v = u1_v, g2_v = u2_v, g3_v = u3_v;
    if (p.gated) {
        float4* pg = reinterpret_cast<float4*>(p.part_a + (static_cast<int64_t>(slot) * nproj) * p.I + col);
        const float4 vg = __ldcg(pg);
        __stcg(pg, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        g0_v = vg.x; g1_v = vg.y; g2_v = vg.z; g3_v = vg.w;
        if (e >= 0) {
            if (p.out_had) arbi::streamk::trellis_detail::had128_warp_4(g0_v, g1_v, g2_v, g3_v, lane);
            t1_detail::scale_h4(reinterpret_cast<const half*>(p.g_svh[e]) + col, g0_v, g1_v, g2_v, g3_v);
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (e >= 0) {
        a0 = t1_detail::act_gate(p.act, p.act_p0, p.act_p1, p.gated, g0_v, u0_v);
        a1 = t1_detail::act_gate(p.act, p.act_p0, p.act_p1, p.gated, g1_v, u1_v);
        a2 = t1_detail::act_gate(p.act, p.act_p0, p.act_p1, p.gated, g2_v, u2_v);
        a3 = t1_detail::act_gate(p.act, p.act_p0, p.act_p1, p.gated, g3_v, u3_v);
    }
    t1_detail::count_ovf(p, t1_detail::nonfinite4(a0, a1, a2, a3), lane);
    arbi::streamk::trellis_detail::quant_block_f(
        a0, a1, a2, a3, lane,
        p.act_i8 + (static_cast<int64_t>(slot) * p.I >> 2) + tile_i * 32,
        p.act_scale + static_cast<int64_t>(slot) * num_i_tiles + tile_i);
    if (lane == 0) p.ctr_a[gf] = 0;
}

// -----------------------------------------------------------------------------
// Kernel 2: Tile-aligned T == 1 Down + Combine + Optional sh_out + Residual + Store
// Grid = topk * (Ho / 128) * ks_b, where ks_b divides (I / 128).
// When ks_b == 1: zero part_b and zero ctr_b — reduces directly via 512B sOut[128]!
// -----------------------------------------------------------------------------
template <int R_BITS, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_down_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_b, int k_per)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    extern __shared__ __align__(16) uint8_t smem_ring[];
    __shared__ typename Loader::Tables tables;
    __shared__ float sOut[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nk = p.I >> 7;
    const int num_h_tiles = p.Ho >> 7;

    int tmp = static_cast<int>(blockIdx.x);
    const int ks = tmp % ks_b; tmp /= ks_b;
    const int tile_h = tmp % num_h_tiles;
    const int slot = tmp / num_h_tiles;
    const int kt0 = ks * k_per;

    Loader loader{};
    loader.init_tables(tables, tid);

    const int e = t1_detail::slot_local(p, slot);
    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (e >= 0) {
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(p.d_words[e]);
        const int64_t strip_bytes = static_cast<int64_t>(p.I) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_h * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    // sel/rw were written before Kernel 1, so we can prefetch STAGES-1 d_words slices
    // BEFORE arbi_pdl_wait(), overlapping HBM weight latency with Kernel 1's SiLU epilogue!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && e >= 0) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    // Wait for Kernel 1's act_i8 and act_scale, and release next model kernel early.
    arbi_pdl_enter();
    __syncthreads();  // ensures tables[] is visible to all warps

    const int c0 = warp * 16 + Loader::strip_col(lane);
    float facc0 = 0.0f, facc1 = 0.0f;
    if (e >= 0) {
        const uint32_t* act_slot = p.act_i8 + (static_cast<int64_t>(slot) * p.I >> 2);
        const float* scale_slot = p.act_scale + static_cast<int64_t>(slot) * nk;

        #pragma unroll 1
        for (int i = 0; i < k_per; ++i) {
            ring::cp_async_wait<STAGES - 2>();
            __syncwarp();
            if (i + STAGES - 1 < k_per) {
                ring::copy_run<kStep>(ring_w + ((i + STAGES - 1) % STAGES) * kStep,
                                      w_ptr + static_cast<int64_t>(i + STAGES - 1) * kStep, lane, pol);
            }
            ring::cp_async_commit();

            const uint8_t* stage = ring_w + (i % STAGES) * kStep;
            const uint32_t* act_base = act_slot + (kt0 + i) * 32;
            int iacc0 = 0, iacc1 = 0;
            #pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                uint32_t q0[4], q1[4];
                loader.unpack_strip_i8(stage, tables, lane, half_idx, q0, q1);
                const int aw = Loader::act_word(lane, half_idx);
                const uint4 a = __ldg(reinterpret_cast<const uint4*>(act_base + aw));
                int i0 = 0, i1 = 0;
                i0 = __dp4a(static_cast<int>(a.x), static_cast<int>(q0[0]), i0);
                i0 = __dp4a(static_cast<int>(a.y), static_cast<int>(q0[1]), i0);
                i0 = __dp4a(static_cast<int>(a.z), static_cast<int>(q0[2]), i0);
                i0 = __dp4a(static_cast<int>(a.w), static_cast<int>(q0[3]), i0);
                i1 = __dp4a(static_cast<int>(a.x), static_cast<int>(q1[0]), i1);
                i1 = __dp4a(static_cast<int>(a.y), static_cast<int>(q1[1]), i1);
                i1 = __dp4a(static_cast<int>(a.z), static_cast<int>(q1[2]), i1);
                i1 = __dp4a(static_cast<int>(a.w), static_cast<int>(q1[3]), i1);
                iacc0 = half_idx ? iacc0 + i0 : i0;
                iacc1 = half_idx ? iacc1 + i1 : i1;
            }
            const float sc = __ldg(scale_slot + kt0 + i);
            facc0 = fmaf(static_cast<float>(iacc0), sc, facc0);
            facc1 = fmaf(static_cast<float>(iacc1), sc, facc1);
        }

        facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, Loader::kSumXor0);
        facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, Loader::kSumXor1);
        facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, Loader::kSumXor0);
        facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, Loader::kSumXor1);
    }

    ring::cp_async_wait<0>();

    if (ks_b == 1) {
        // Whole-tile zero-part_b / zero-ctr_b fast path!
        if (e >= 0 && (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
            sOut[c0] = facc0;
            sOut[c0 + Loader::kColStride] = facc1;
        }
        __syncthreads();
        if (warp != 0) return;

        const int col = tile_h * 128 + (lane << 2);
        if (e >= 0) {
            const float4 vb = reinterpret_cast<const float4*>(sOut)[lane];
            float v0 = vb.x, v1 = vb.y, v2 = vb.z, v3 = vb.w;
            if (p.out_had) arbi::streamk::trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
            t1_detail::scale_h4(reinterpret_cast<const half*>(p.d_svh[e]) + col, v0, v1, v2, v3);
            const float w = t1_detail::slot_rw(p, slot);
            v0 *= w; v1 *= w; v2 *= w; v3 *= w;
            float* dst = p.out_f32 + col;
            atomicAdd(dst + 0, v0);
            atomicAdd(dst + 1, v1);
            atomicAdd(dst + 2, v2);
            atomicAdd(dst + 3, v3);
        }
        __syncwarp();
        __threadfence();
        int out_last = 0;
        if (lane == 0) out_last = (ring::arrive(p.ctr_out[tile_h], 1) + 1 == p.topk) ? 1 : 0;
        out_last = __shfl_sync(0xFFFFFFFFu, out_last, 0);
        if (out_last) t1_detail::finish_out_tile(p, tile_h, lane);
        return;
    }

    // Split-K down path (ks_b > 1): atomicAdd into part_b, arrive on ctr_b.
    if (e >= 0 && (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
        float* part = p.part_b + static_cast<int64_t>(slot) * p.Ho + tile_h * 128;
        atomicAdd(part + c0, facc0);
        atomicAdd(part + c0 + Loader::kColStride, facc1);
    }
    __syncthreads();
    if (warp != 0) return;

    const int gf = slot * num_h_tiles + tile_h;
    int last = 0;
    if (lane == 0) last = (ring::arrive(p.ctr_b[gf], 1) + 1 == ks_b) ? 1 : 0;
    last = __shfl_sync(0xFFFFFFFFu, last, 0);
    if (!last) return;

    const int col = tile_h * 128 + (lane << 2);
    float4* pb = reinterpret_cast<float4*>(p.part_b + static_cast<int64_t>(slot) * p.Ho + col);
    const float4 vb = __ldcg(pb);
    __stcg(pb, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    if (e >= 0) {
        float v0 = vb.x, v1 = vb.y, v2 = vb.z, v3 = vb.w;
        if (p.out_had) arbi::streamk::trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
        t1_detail::scale_h4(reinterpret_cast<const half*>(p.d_svh[e]) + col, v0, v1, v2, v3);
        const float w = t1_detail::slot_rw(p, slot);
        v0 *= w; v1 *= w; v2 *= w; v3 *= w;
        float* dst = p.out_f32 + col;
        atomicAdd(dst + 0, v0);
        atomicAdd(dst + 1, v1);
        atomicAdd(dst + 2, v2);
        atomicAdd(dst + 3, v3);
    }
    if (lane == 0) p.ctr_b[gf] = 0;
    __syncwarp();
    __threadfence();
    int out_last = 0;
    if (lane == 0) out_last = (ring::arrive(p.ctr_out[tile_h], 1) + 1 == p.topk) ? 1 : 0;
    out_last = __shfl_sync(0xFFFFFFFFu, out_last, 0);
    if (out_last) t1_detail::finish_out_tile(p, tile_h, lane);
}

}  // namespace arbi_kernels::moe
