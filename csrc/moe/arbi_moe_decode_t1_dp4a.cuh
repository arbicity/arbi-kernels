// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Generalized small-batch (bsz in 1..8) two-kernel PDL-chained INT8 __dp4a MoE decode
// with optional fused shared expert (sh_gu + act + sh_down + optional sigmoid(sh_gate))
// for ARBI trellis_2d_l16 weights (R in {6..10}, codebook 3).
//
// Architecture:
//   1. arbi_moe_t1_gu_dp4a_kernel<R_BITS, R_SH, CB>:
//      - Routed CTAs [0, routed_grid): tile-aligned grid = (bsz * topk) * nproj * (I/128) * ks_a
//      - Optional Shared CTAs [routed_grid, routed_grid + shared_grid):
//          bsz * nproj * (I_sh/128) * ks_a_sh decoding shared gate/up at rate R_SH in parallel!
//          CTA routed_grid (warp 0) also computes optional sigmoid(dot(x[row], sh_gate_w)).
//      - Last arrival per (slot, tile_i) runs H_128 + w_scale + act_gate + H_128 + int8 quant
//        directly in warp 0 registers, writing act_i8 + act_scale.
//   2. arbi_moe_t1_down_dp4a_kernel<R_BITS, R_SH, CB>:
//      - Overlaps STAGES-1 d_words (and sh_d_words) cp.async prefetches + LUT load BEFORE
//        arbi_pdl_wait().
//      - Routed CTAs [0, routed_grid) + optional Shared CTAs [routed_grid, routed_grid + shared_grid)
//        both accumulate into out_f32[row, tile_h] and arrive on ctr_out[row, tile_h]
//        (target = topk + has_shared).
//      - Whole-tile fast path (ks_b == 1): zero part_b and zero ctr_b traffic via 512B sOut[128].
//      - Last arrival per (row, tile_h) adds optional external sh_out + residual and writes
//        BF16/FP16/FP32 out directly.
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
    int x_stride;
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

    int bsz;
    int topk;
    int n_local;
    int min_expert;
    int max_expert;
    int H;
    int Hi;
    int I;
    int Ho;
    int H_out;
    int out_stride;

    int act;
    float act_p0;
    float act_p1;
    bool gated;
    bool out_had;

    // Optional fused shared expert
    bool has_shared;
    bool sh_dual_had;
    int I_sh;
    const uint8_t* sh_g_words;
    const half* sh_g_svh;
    const uint8_t* sh_u_words;
    const half* sh_u_svh;
    const uint8_t* sh_d_words;
    const half* sh_d_svh;
    const void* sh_gate_w;      // optional [H] bf16/fp16 vector
    bool sh_gate_bf16;

    // Zero-at-rest workspace (routed)
    float* part_a;      // [bsz * topk * nproj * I]
    int* ctr_a;         // [bsz * topk * (I / 128)]
    uint32_t* act_i8;   // [bsz * topk * (I / 4)]
    float* act_scale;   // [bsz * topk * (I / 128)]
    float* part_b;      // [bsz * topk * Ho]
    int* ctr_b;         // [bsz * topk * (Ho / 128)]
    float* out_f32;     // [bsz * Ho]
    int* ctr_out;       // [bsz * (Ho / 128)]

    // Zero-at-rest workspace (shared expert)
    float* sh_part_a;      // [bsz * nproj * I_sh]
    int* sh_ctr_a;         // [bsz * (I_sh / 128)]
    uint32_t* sh_act_i8;   // [bsz * (I_sh / 4)]
    float* sh_act_scale;   // [bsz * (I_sh / 128)]
    float* sh_part_b;      // [bsz * Ho]
    int* sh_ctr_b;         // [bsz * (Ho / 128)]
    float* sh_gate_val;    // [bsz]

    // Grouped-expert workspace (used when bsz in 2..8, overwritten each call)
    uint32_t* x_i8;        // [bsz * (Hi / 4)]
    float* x_scale;        // [bsz * (Hi / 128)]
    int* grp_expert;       // [max_groups] local expert id (>=0) or -1 for inactive
    int* grp_count;        // [max_groups] slots in group (1..4)
    int* grp_slots;        // [max_groups * 4] original slot indices
    int* num_groups;       // [1]

    // Output (exactly one non-null)
    float* out_fp32;
    half* out_fp16;
    __nv_bfloat16* out_bf16;

    // Optional external shared expert output (used when !has_shared)
    const float* sh_fp32;
    const half* sh_fp16;
    const __nv_bfloat16* sh_bf16;

    // Optional fused BF16 residual [bsz, H]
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

__device__ __forceinline__ void load_x4(const ArbiMoeT1Params& p, int row, int col,
                                        float& v0, float& v1, float& v2, float& v3) {
    v0 = v1 = v2 = v3 = 0.0f;
    const size_t base = static_cast<size_t>(row) * p.x_stride + col;
    if (col + 3 < p.H) {
        const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
            reinterpret_cast<const uint16_t*>(p.x) + base));
        if (p.x_bf16) {
            arbi::streamk::ring::bf16x4(raw, v0, v1, v2, v3);
        } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw));
            const float2 f1 = __half22float2(*(reinterpret_cast<const __half2*>(&raw) + 1));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        }
    } else if (col < p.H) {
        if (p.x_bf16) {
            const auto* xp = reinterpret_cast<const __nv_bfloat16*>(p.x) + base;
            if (col + 0 < p.H) v0 = __bfloat162float(xp[0]);
            if (col + 1 < p.H) v1 = __bfloat162float(xp[1]);
            if (col + 2 < p.H) v2 = __bfloat162float(xp[2]);
        } else {
            const auto* xp = reinterpret_cast<const half*>(p.x) + base;
            if (col + 0 < p.H) v0 = __half2float(xp[0]);
            if (col + 1 < p.H) v1 = __half2float(xp[1]);
            if (col + 2 < p.H) v2 = __half2float(xp[2]);
        }
    }
}

__device__ __forceinline__ void finish_out_tile(const ArbiMoeT1Params& p, int row, int th_f, int lane) {
    namespace ring = arbi::streamk::ring;
    const int num_h_tiles = p.Ho >> 7;
    const int col = th_f * 128 + (lane << 2);
    float4* po = reinterpret_cast<float4*>(p.out_f32 + static_cast<size_t>(row) * p.Ho + col);
    const float4 vo = __ldcg(po);
    __stcg(po, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    float o0 = vo.x, o1 = vo.y, o2 = vo.z, o3 = vo.w;
    if (col < p.H) {
        const size_t rpos = static_cast<size_t>(row) * p.H + col;
        if (!p.has_shared) {
            if (p.sh_bf16) {
                if (col + 3 < p.H) {
                    const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(p.sh_bf16 + rpos));
                    float s0, s1, s2, s3;
                    ring::bf16x4(raw, s0, s1, s2, s3);
                    o0 += s0; o1 += s1; o2 += s2; o3 += s3;
                } else {
                    if (col + 0 < p.H) o0 += __bfloat162float(p.sh_bf16[rpos + 0]);
                    if (col + 1 < p.H) o1 += __bfloat162float(p.sh_bf16[rpos + 1]);
                    if (col + 2 < p.H) o2 += __bfloat162float(p.sh_bf16[rpos + 2]);
                }
            } else if (p.sh_fp16) {
                if (col + 0 < p.H) o0 += __half2float(p.sh_fp16[rpos + 0]);
                if (col + 1 < p.H) o1 += __half2float(p.sh_fp16[rpos + 1]);
                if (col + 2 < p.H) o2 += __half2float(p.sh_fp16[rpos + 2]);
                if (col + 3 < p.H) o3 += __half2float(p.sh_fp16[rpos + 3]);
            } else if (p.sh_fp32) {
                if (col + 0 < p.H) o0 += p.sh_fp32[rpos + 0];
                if (col + 1 < p.H) o1 += p.sh_fp32[rpos + 1];
                if (col + 2 < p.H) o2 += p.sh_fp32[rpos + 2];
                if (col + 3 < p.H) o3 += p.sh_fp32[rpos + 3];
            }
        }
        if (p.res_bf16) {
            if (col + 3 < p.H) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(p.res_bf16 + rpos));
                float r0, r1, r2, r3;
                ring::bf16x4(raw, r0, r1, r2, r3);
                o0 += r0; o1 += r1; o2 += r2; o3 += r3;
            } else {
                if (col + 0 < p.H) o0 += __bfloat162float(p.res_bf16[rpos + 0]);
                if (col + 1 < p.H) o1 += __bfloat162float(p.res_bf16[rpos + 1]);
                if (col + 2 < p.H) o2 += __bfloat162float(p.res_bf16[rpos + 2]);
            }
        }
    }
    count_ovf(p, nonfinite4(o0, o1, o2, o3), lane);
    if (col < p.H_out) {
        const int rem = p.H_out - col;
        const size_t opos = static_cast<size_t>(row) * p.out_stride + col;
        if (p.out_bf16) {
            if (rem >= 4) {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(o0, o1);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(o2, o3);
                *reinterpret_cast<uint2*>(p.out_bf16 + opos) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                               *reinterpret_cast<const uint32_t*>(&p1));
            } else {
                p.out_bf16[opos + 0] = __float2bfloat16_rn(o0);
                if (rem > 1) p.out_bf16[opos + 1] = __float2bfloat16_rn(o1);
                if (rem > 2) p.out_bf16[opos + 2] = __float2bfloat16_rn(o2);
            }
        } else if (p.out_fp16) {
            p.out_fp16[opos + 0] = __float2half_rn(o0);
            if (rem > 1) p.out_fp16[opos + 1] = __float2half_rn(o1);
            if (rem > 2) p.out_fp16[opos + 2] = __float2half_rn(o2);
            if (rem > 3) p.out_fp16[opos + 3] = __float2half_rn(o3);
        } else {
            if (rem >= 4) *reinterpret_cast<float4*>(p.out_fp32 + opos) = make_float4(o0, o1, o2, o3);
            else {
                p.out_fp32[opos + 0] = o0;
                if (rem > 1) p.out_fp32[opos + 1] = o1;
                if (rem > 2) p.out_fp32[opos + 2] = o2;
            }
        }
    }
    if (lane == 0) p.ctr_out[row * num_h_tiles + th_f] = 0;
}

template <int R_BITS, int CB>
__device__ __forceinline__ void run_gu_cta(
    const ArbiMoeT1Params& p, uint8_t* smem_ring,
    typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    int slot, int row, int tile_i, int proj, int ks, int ks_a, int k_per,
    int I_dim, bool active, bool dual_had,
    const uint8_t* w_base, const half* g_svh, const half* u_svh,
    float* part_a_base, int* ctr_a_base, uint32_t* act_i8_base, float* act_scale_base)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nproj = p.gated ? 2 : 1;
    const int num_i_tiles = I_dim >> 7;
    const int kt0 = ks * k_per;

    uint32_t* sX = reinterpret_cast<uint32_t*>(smem_ring + ring::ring_bytes<kStep, STAGES>());
    float* sS = reinterpret_cast<float*>(sX + k_per * 32);
    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (active) {
        const int64_t strip_bytes = static_cast<int64_t>(p.Hi) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_i * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && active) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    if (active) {
        for (int sl = warp; sl < k_per; sl += ring::kWarps) {
            float v0, v1, v2, v3;
            load_x4(p, row, ((kt0 + sl) << 7) + (lane << 2), v0, v1, v2, v3);
            arbi::streamk::trellis_detail::quant_block_f(v0, v1, v2, v3, lane, sX + sl * 32, sS + sl);
        }
    }
    __syncthreads();

    Loader loader{};
    float facc0 = 0.0f, facc1 = 0.0f;
    if (active) {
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
            float* part = part_a_base + (static_cast<int64_t>(slot) * nproj + proj) * I_dim + tile_i * 128;
            atomicAdd(part + c0, facc0);
            atomicAdd(part + c0 + Loader::kColStride, facc1);
        }
    }

    ring::cp_async_wait<0>();
    arbi_pdl_release();
    __syncthreads();
    if (warp != 0) return;

    const int gf = slot * num_i_tiles + tile_i;
    int last = 0;
    if (lane == 0) last = (ring::arrive(ctr_a_base[gf], 1) + 1 == nproj * ks_a) ? 1 : 0;
    last = __shfl_sync(0xFFFFFFFFu, last, 0);
    if (!last) return;

    const int col = tile_i * 128 + (lane << 2);
    const int up_proj = p.gated ? 1 : 0;
    float4* pu = reinterpret_cast<float4*>(part_a_base + (static_cast<int64_t>(slot) * nproj + up_proj) * I_dim + col);
    const float4 vu = __ldcg(pu);
    __stcg(pu, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    float u0_v = vu.x, u1_v = vu.y, u2_v = vu.z, u3_v = vu.w;
    if (active) {
        if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(u0_v, u1_v, u2_v, u3_v, lane);
        scale_h4(u_svh + col, u0_v, u1_v, u2_v, u3_v);
    }

    float g0_v = u0_v, g1_v = u1_v, g2_v = u2_v, g3_v = u3_v;
    if (p.gated) {
        float4* pg = reinterpret_cast<float4*>(part_a_base + (static_cast<int64_t>(slot) * nproj) * I_dim + col);
        const float4 vg = __ldcg(pg);
        __stcg(pg, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        g0_v = vg.x; g1_v = vg.y; g2_v = vg.z; g3_v = vg.w;
        if (active) {
            if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(g0_v, g1_v, g2_v, g3_v, lane);
            scale_h4(g_svh + col, g0_v, g1_v, g2_v, g3_v);
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (active) {
        a0 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g0_v, u0_v);
        a1 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g1_v, u1_v);
        a2 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g2_v, u2_v);
        a3 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g3_v, u3_v);
    }
    count_ovf(p, nonfinite4(a0, a1, a2, a3), lane);
    arbi::streamk::trellis_detail::quant_block_f(
        a0, a1, a2, a3, lane,
        act_i8_base + (static_cast<int64_t>(slot) * I_dim >> 2) + tile_i * 32,
        act_scale_base + static_cast<int64_t>(slot) * num_i_tiles + tile_i);
    if (lane == 0) ctr_a_base[gf] = 0;
}

template <int R_BITS, int CB>
__device__ __forceinline__ void run_down_cta(
    const ArbiMoeT1Params& p, uint8_t* smem_ring,
    typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    float* sOut, int slot, int row, int tile_h, int ks, int ks_b, int k_per,
    int I_dim, bool active, bool dual_had, bool is_shared,
    const uint8_t* w_base, const half* d_svh,
    const uint32_t* act_i8_base, const float* act_scale_base,
    float* part_b_base, int* ctr_b_base)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nk = I_dim >> 7;
    const int num_h_tiles = p.Ho >> 7;
    const int kt0 = ks * k_per;

    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (active) {
        const int64_t strip_bytes = static_cast<int64_t>(I_dim) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_h * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    // Prefetch STAGES-1 d_words slices BEFORE arbi_pdl_wait().
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && active) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    // Wait for Kernel 1's act_i8 / act_scale / sh_gate_val, and release next kernel early.
    arbi_pdl_enter();
    __syncthreads();

    Loader loader{};
    const int c0 = warp * 16 + Loader::strip_col(lane);
    float facc0 = 0.0f, facc1 = 0.0f;
    if (active) {
        const uint32_t* act_slot = act_i8_base + (static_cast<int64_t>(slot) * I_dim >> 2);
        const float* scale_slot = act_scale_base + static_cast<int64_t>(slot) * nk;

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
    const int expected_out = p.topk + (p.has_shared ? 1 : 0);

    auto emit_and_arrive = [&](float v0, float v1, float v2, float v3) {
        const int col = tile_h * 128 + (lane << 2);
        if (active) {
            if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
            scale_h4(d_svh + col, v0, v1, v2, v3);
            const float w = is_shared ? (p.sh_gate_w ? p.sh_gate_val[row] : 1.0f) : slot_rw(p, slot);
            v0 *= w; v1 *= w; v2 *= w; v3 *= w;
            float* dst = p.out_f32 + static_cast<size_t>(row) * p.Ho + col;
            atomicAdd(dst + 0, v0);
            atomicAdd(dst + 1, v1);
            atomicAdd(dst + 2, v2);
            atomicAdd(dst + 3, v3);
        }
        __syncwarp();
        __threadfence();
        int out_last = 0;
        if (lane == 0) {
            out_last = (ring::arrive(p.ctr_out[row * num_h_tiles + tile_h], 1) + 1 == expected_out) ? 1 : 0;
        }
        out_last = __shfl_sync(0xFFFFFFFFu, out_last, 0);
        if (out_last) finish_out_tile(p, row, tile_h, lane);
    };

    if (ks_b == 1) {
        if (active && (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
            sOut[c0] = facc0;
            sOut[c0 + Loader::kColStride] = facc1;
        }
        __syncthreads();
        if (warp != 0) return;
        const float4 vb = active ? reinterpret_cast<const float4*>(sOut)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        emit_and_arrive(vb.x, vb.y, vb.z, vb.w);
        return;
    }

    if (active && (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
        float* part = part_b_base + static_cast<int64_t>(slot) * p.Ho + tile_h * 128;
        atomicAdd(part + c0, facc0);
        atomicAdd(part + c0 + Loader::kColStride, facc1);
    }
    __syncthreads();
    if (warp != 0) return;

    const int gf = slot * num_h_tiles + tile_h;
    int last = 0;
    if (lane == 0) last = (ring::arrive(ctr_b_base[gf], 1) + 1 == ks_b) ? 1 : 0;
    last = __shfl_sync(0xFFFFFFFFu, last, 0);
    if (!last) return;

    const int col = tile_h * 128 + (lane << 2);
    float4* pb = reinterpret_cast<float4*>(part_b_base + static_cast<int64_t>(slot) * p.Ho + col);
    const float4 vb = __ldcg(pb);
    __stcg(pb, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    if (lane == 0) ctr_b_base[gf] = 0;
    emit_and_arrive(vb.x, vb.y, vb.z, vb.w);
}

// -----------------------------------------------------------------------------
// Grouped-expert (bsz in 2..8) Gate/Up and Down CTA bodies:
// Read each unique hit expert's trellis weights ONCE from HBM and compute dot
// products for up to MAX_G=4 tokens/slots routed to that expert in registers.
// Capping MAX_G=4 keeps register pressure well below 64 regs/thread (full ILP
// at 4 blocks/SM) and splits 5..8-token hot/shared experts across 2 SMs.
// -----------------------------------------------------------------------------
template <int R_BITS, int CB, int CNT>
__device__ __forceinline__ void run_gu_grouped_kloop(
    const ArbiMoeT1Params& p, uint8_t* ring_w, const uint8_t* w_ptr,
    const typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    const int* s_slots, const int* s_rows,
    int kt0, int k_per, int tile_i, int proj, int I_dim, float* part_a_base)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nproj = p.gated ? 2 : 1;
    const int nk_a = p.Hi >> 7;
    const int x_row_words = p.Hi >> 2;
    const uint64_t pol = ring::evict_first_policy();

    int rows[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; ++j) rows[j] = s_rows[j];

    Loader loader{};
    float facc0[CNT], facc1[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; ++j) {
        facc0[j] = 0.0f;
        facc1[j] = 0.0f;
    }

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
        const int kt = kt0 + i;
        float sc[CNT];
        #pragma unroll
        for (int j = 0; j < CNT; ++j) {
            sc[j] = __ldg(p.x_scale + static_cast<int64_t>(rows[j]) * nk_a + kt);
        }
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            uint32_t q0[4], q1[4];
            loader.unpack_strip_i8(stage, tables, lane, half_idx, q0, q1);
            const int aw = Loader::act_word(lane, half_idx);
            #pragma unroll
            for (int j = 0; j < CNT; ++j) {
                const uint4 a = __ldg(reinterpret_cast<const uint4*>(
                    p.x_i8 + static_cast<int64_t>(rows[j]) * x_row_words + kt * 32 + aw));
                int i0 = 0, i1 = 0;
                i0 = __dp4a(static_cast<int>(a.x), static_cast<int>(q0[0]), i0);
                i0 = __dp4a(static_cast<int>(a.y), static_cast<int>(q0[1]), i0);
                i0 = __dp4a(static_cast<int>(a.z), static_cast<int>(q0[2]), i0);
                i0 = __dp4a(static_cast<int>(a.w), static_cast<int>(q0[3]), i0);
                i1 = __dp4a(static_cast<int>(a.x), static_cast<int>(q1[0]), i1);
                i1 = __dp4a(static_cast<int>(a.y), static_cast<int>(q1[1]), i1);
                i1 = __dp4a(static_cast<int>(a.z), static_cast<int>(q1[2]), i1);
                i1 = __dp4a(static_cast<int>(a.w), static_cast<int>(q1[3]), i1);
                facc0[j] = fmaf(static_cast<float>(i0), sc[j], facc0[j]);
                facc1[j] = fmaf(static_cast<float>(i1), sc[j], facc1[j]);
            }
        }
    }

    const bool writer = (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0;
    const int c0 = warp * 16 + Loader::strip_col(lane);
    #pragma unroll
    for (int j = 0; j < CNT; ++j) {
        facc0[j] += __shfl_xor_sync(0xFFFFFFFFu, facc0[j], Loader::kSumXor0);
        facc0[j] += __shfl_xor_sync(0xFFFFFFFFu, facc0[j], Loader::kSumXor1);
        facc1[j] += __shfl_xor_sync(0xFFFFFFFFu, facc1[j], Loader::kSumXor0);
        facc1[j] += __shfl_xor_sync(0xFFFFFFFFu, facc1[j], Loader::kSumXor1);
        if (writer) {
            float* part = part_a_base +
                          (static_cast<int64_t>(s_slots[j]) * nproj + proj) * I_dim +
                          tile_i * 128;
            atomicAdd(part + c0, facc0[j]);
            atomicAdd(part + c0 + Loader::kColStride, facc1[j]);
        }
    }
}

template <int R_BITS, int CB>
__device__ __forceinline__ void run_gu_grouped_cta(
    const ArbiMoeT1Params& p, uint8_t* smem_ring,
    typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    const int* s_slots, const int* s_rows, int& s_last,
    int grp_id, int cnt, int tile_i, int proj, int ks, int ks_a, int k_per,
    int I_dim, bool active, bool dual_had,
    const uint8_t* w_base, const half* g_svh, const half* u_svh,
    float* part_a_base, int* ctr_a_base, uint32_t* act_i8_base, float* act_scale_base)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nproj = p.gated ? 2 : 1;
    const int num_i_tiles = I_dim >> 7;
    const int kt0 = ks * k_per;

    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (active) {
        const int64_t strip_bytes = static_cast<int64_t>(p.Hi) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_i * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && active) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    if (active) {
        if (cnt == 1) {
            run_gu_grouped_kloop<R_BITS, CB, 1>(p, ring_w, w_ptr, tables, s_slots, s_rows, kt0, k_per, tile_i, proj, I_dim, part_a_base);
        } else if (cnt == 2) {
            run_gu_grouped_kloop<R_BITS, CB, 2>(p, ring_w, w_ptr, tables, s_slots, s_rows, kt0, k_per, tile_i, proj, I_dim, part_a_base);
        } else if (cnt == 3) {
            run_gu_grouped_kloop<R_BITS, CB, 3>(p, ring_w, w_ptr, tables, s_slots, s_rows, kt0, k_per, tile_i, proj, I_dim, part_a_base);
        } else {
            run_gu_grouped_kloop<R_BITS, CB, 4>(p, ring_w, w_ptr, tables, s_slots, s_rows, kt0, k_per, tile_i, proj, I_dim, part_a_base);
        }
    }

    ring::cp_async_wait<0>();
    arbi_pdl_release();
    __syncthreads();

    const int gf = grp_id * num_i_tiles + tile_i;
    if (tid == 0) {
        s_last = (ring::arrive(ctr_a_base[gf], 1) + 1 == nproj * ks_a) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    // Parallel epilogue: warps 0..cnt-1 finalize s_slots[0..cnt-1] simultaneously.
    if (warp < cnt) {
        const int slot = s_slots[warp];
        const int col = tile_i * 128 + (lane << 2);
        const int up_proj = p.gated ? 1 : 0;
        float4* pu = reinterpret_cast<float4*>(
            part_a_base + (static_cast<int64_t>(slot) * nproj + up_proj) * I_dim + col);
        const float4 vu = __ldcg(pu);
        __stcg(pu, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        float u0_v = vu.x, u1_v = vu.y, u2_v = vu.z, u3_v = vu.w;
        if (active) {
            if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(u0_v, u1_v, u2_v, u3_v, lane);
            scale_h4(u_svh + col, u0_v, u1_v, u2_v, u3_v);
        }

        float g0_v = u0_v, g1_v = u1_v, g2_v = u2_v, g3_v = u3_v;
        if (p.gated) {
            float4* pg = reinterpret_cast<float4*>(
                part_a_base + (static_cast<int64_t>(slot) * nproj) * I_dim + col);
            const float4 vg = __ldcg(pg);
            __stcg(pg, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            g0_v = vg.x; g1_v = vg.y; g2_v = vg.z; g3_v = vg.w;
            if (active) {
                if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(g0_v, g1_v, g2_v, g3_v, lane);
                scale_h4(g_svh + col, g0_v, g1_v, g2_v, g3_v);
            }
        }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (active) {
            a0 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g0_v, u0_v);
            a1 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g1_v, u1_v);
            a2 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g2_v, u2_v);
            a3 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g3_v, u3_v);
        }
        count_ovf(p, nonfinite4(a0, a1, a2, a3), lane);
        arbi::streamk::trellis_detail::quant_block_f(
            a0, a1, a2, a3, lane,
            act_i8_base + (static_cast<int64_t>(slot) * I_dim >> 2) + tile_i * 32,
            act_scale_base + static_cast<int64_t>(slot) * num_i_tiles + tile_i);
    }
    if (tid == 0) ctr_a_base[gf] = 0;
}

template <int R_BITS, int CB, int CNT>
__device__ __forceinline__ void run_down_grouped_kloop(
    uint8_t* ring_w, const uint8_t* w_ptr,
    const typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    const int* s_slots, int kt0, int k_per, int I_dim,
    const uint32_t* act_i8_base, const float* act_scale_base,
    float (&facc0)[4], float (&facc1)[4])
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nk = I_dim >> 7;
    const int act_slot_words = I_dim >> 2;
    const uint64_t pol = ring::evict_first_policy();

    int slots[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; ++j) slots[j] = s_slots[j];

    Loader loader{};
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
        const int kt = kt0 + i;
        int iacc0[CNT], iacc1[CNT];
        #pragma unroll
        for (int j = 0; j < CNT; ++j) {
            iacc0[j] = 0;
            iacc1[j] = 0;
        }
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            uint32_t q0[4], q1[4];
            loader.unpack_strip_i8(stage, tables, lane, half_idx, q0, q1);
            const int aw = Loader::act_word(lane, half_idx);
            #pragma unroll
            for (int j = 0; j < CNT; ++j) {
                const uint4 a = __ldg(reinterpret_cast<const uint4*>(
                    act_i8_base + static_cast<int64_t>(slots[j]) * act_slot_words + kt * 32 + aw));
                iacc0[j] = __dp4a(static_cast<int>(a.x), static_cast<int>(q0[0]), iacc0[j]);
                iacc0[j] = __dp4a(static_cast<int>(a.y), static_cast<int>(q0[1]), iacc0[j]);
                iacc0[j] = __dp4a(static_cast<int>(a.z), static_cast<int>(q0[2]), iacc0[j]);
                iacc0[j] = __dp4a(static_cast<int>(a.w), static_cast<int>(q0[3]), iacc0[j]);
                iacc1[j] = __dp4a(static_cast<int>(a.x), static_cast<int>(q1[0]), iacc1[j]);
                iacc1[j] = __dp4a(static_cast<int>(a.y), static_cast<int>(q1[1]), iacc1[j]);
                iacc1[j] = __dp4a(static_cast<int>(a.z), static_cast<int>(q1[2]), iacc1[j]);
                iacc1[j] = __dp4a(static_cast<int>(a.w), static_cast<int>(q1[3]), iacc1[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < CNT; ++j) {
            const float sc = __ldg(act_scale_base + static_cast<int64_t>(slots[j]) * nk + kt);
            facc0[j] = fmaf(static_cast<float>(iacc0[j]), sc, facc0[j]);
            facc1[j] = fmaf(static_cast<float>(iacc1[j]), sc, facc1[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < CNT; ++j) {
        facc0[j] += __shfl_xor_sync(0xFFFFFFFFu, facc0[j], Loader::kSumXor0);
        facc0[j] += __shfl_xor_sync(0xFFFFFFFFu, facc0[j], Loader::kSumXor1);
        facc1[j] += __shfl_xor_sync(0xFFFFFFFFu, facc1[j], Loader::kSumXor0);
        facc1[j] += __shfl_xor_sync(0xFFFFFFFFu, facc1[j], Loader::kSumXor1);
    }
}

template <int R_BITS, int CB>
__device__ __forceinline__ void run_down_grouped_cta(
    const ArbiMoeT1Params& p, uint8_t* smem_ring,
    typename arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>::Tables& tables,
    const int* s_slots, const int* s_rows, int& s_last,
    int grp_id, int cnt, int tile_h, int ks, int ks_b, int k_per,
    int I_dim, bool active, bool dual_had, bool is_shared,
    const uint8_t* w_base, const half* d_svh,
    const uint32_t* act_i8_base, const float* act_scale_base,
    float* part_b_base, int* ctr_b_base)
{
    using Loader = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    namespace ring = arbi::streamk::ring;
    constexpr int STAGES = 2;
    constexpr int kStep = Loader::kStripStepBytes;
    constexpr int MAX_G = 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_h_tiles = p.Ho >> 7;
    const int kt0 = ks * k_per;

    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    const uint8_t* w_ptr = nullptr;
    if (active) {
        const int64_t strip_bytes = static_cast<int64_t>(I_dim) * R_BITS;
        w_ptr = w_base + static_cast<int64_t>(tile_h * 8 + warp) * strip_bytes +
                static_cast<int64_t>(kt0) * kStep;
    }

    // Prefetch STAGES-1 d_words slices BEFORE arbi_pdl_enter().
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_per && active) {
            ring::copy_run<kStep>(ring_w + s * kStep, w_ptr + static_cast<int64_t>(s) * kStep, lane, pol);
        }
        ring::cp_async_commit();
    }

    // Wait for Kernel 1's act_i8 / act_scale, and release next kernel early.
    arbi_pdl_enter();
    __syncthreads();

    const int c0 = warp * 16 + Loader::strip_col(lane);
    float facc0[MAX_G] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[MAX_G] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (active) {
        if (cnt == 1) {
            run_down_grouped_kloop<R_BITS, CB, 1>(ring_w, w_ptr, tables, s_slots, kt0, k_per, I_dim, act_i8_base, act_scale_base, facc0, facc1);
        } else if (cnt == 2) {
            run_down_grouped_kloop<R_BITS, CB, 2>(ring_w, w_ptr, tables, s_slots, kt0, k_per, I_dim, act_i8_base, act_scale_base, facc0, facc1);
        } else if (cnt == 3) {
            run_down_grouped_kloop<R_BITS, CB, 3>(ring_w, w_ptr, tables, s_slots, kt0, k_per, I_dim, act_i8_base, act_scale_base, facc0, facc1);
        } else {
            run_down_grouped_kloop<R_BITS, CB, 4>(ring_w, w_ptr, tables, s_slots, kt0, k_per, I_dim, act_i8_base, act_scale_base, facc0, facc1);
        }
    }

    ring::cp_async_wait<0>();
    const int expected_out = p.topk + (p.has_shared ? 1 : 0);

    auto emit_and_arrive = [&](int slot, int row, float v0, float v1, float v2, float v3) {
        const int col = tile_h * 128 + (lane << 2);
        if (active) {
            if (dual_had) arbi::streamk::trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
            scale_h4(d_svh + col, v0, v1, v2, v3);
            const float w = is_shared ? (p.sh_gate_w ? p.sh_gate_val[row] : 1.0f) : slot_rw(p, slot);
            v0 *= w; v1 *= w; v2 *= w; v3 *= w;
            float* dst = p.out_f32 + static_cast<size_t>(row) * p.Ho + col;
            atomicAdd(dst + 0, v0);
            atomicAdd(dst + 1, v1);
            atomicAdd(dst + 2, v2);
            atomicAdd(dst + 3, v3);
        }
        __syncwarp();
        __threadfence();
        int out_last = 0;
        if (lane == 0) {
            out_last = (ring::arrive(p.ctr_out[row * num_h_tiles + tile_h], 1) + 1 == expected_out) ? 1 : 0;
        }
        out_last = __shfl_sync(0xFFFFFFFFu, out_last, 0);
        if (out_last) finish_out_tile(p, row, tile_h, lane);
    };

    const bool writer = (lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0;
    if (ks_b == 1) {
        // Reuse smem_ring (>= 12 KB) as float sOut[4][128] (2 KB) after all warps finish K-loop.
        __syncthreads();
        float* sOut = reinterpret_cast<float*>(smem_ring);
        if (active && writer) {
            #pragma unroll
            for (int j = 0; j < MAX_G; ++j) {
                if (j < cnt) {
                    sOut[j * 128 + c0] = facc0[j];
                    sOut[j * 128 + c0 + Loader::kColStride] = facc1[j];
                }
            }
        }
        __syncthreads();
        if (warp < cnt) {
            const float4 vb = active
                ? reinterpret_cast<const float4*>(sOut + warp * 128)[lane]
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            emit_and_arrive(s_slots[warp], s_rows[warp], vb.x, vb.y, vb.z, vb.w);
        }
        return;
    }

    if (active && writer) {
        #pragma unroll
        for (int j = 0; j < MAX_G; ++j) {
            if (j < cnt) {
                float* part = part_b_base + static_cast<int64_t>(s_slots[j]) * p.Ho + tile_h * 128;
                atomicAdd(part + c0, facc0[j]);
                atomicAdd(part + c0 + Loader::kColStride, facc1[j]);
            }
        }
    }
    __syncthreads();

    const int gf = grp_id * num_h_tiles + tile_h;
    if (tid == 0) {
        s_last = (ring::arrive(ctr_b_base[gf], 1) + 1 == ks_b) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    if (warp < cnt) {
        const int slot = s_slots[warp];
        const int col = tile_h * 128 + (lane << 2);
        float4* pb = reinterpret_cast<float4*>(part_b_base + static_cast<int64_t>(slot) * p.Ho + col);
        const float4 vb = __ldcg(pb);
        __stcg(pb, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        emit_and_arrive(slot, s_rows[warp], vb.x, vb.y, vb.z, vb.w);
    }
    if (tid == 0) ctr_b_base[gf] = 0;
}

}  // namespace t1_detail

// -----------------------------------------------------------------------------
// Kernel 1: Small-Batch Gate/Up + Optional Fused Shared Expert + Shared Gate
// -----------------------------------------------------------------------------
template <int R_BITS, int R_SH, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_gu_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_a, int k_per, int routed_grid, int ks_a_sh, int k_per_sh)
{
    using LoaderR = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    using LoaderS = arbi::streamk::ArbiTrellisWeightLoader<R_SH, CB, false>;
    extern __shared__ __align__(16) uint8_t smem_ring[];
    __shared__ typename LoaderR::Tables tables_r;

    const int tid = static_cast<int>(threadIdx.x);
    LoaderR{}.init_tables(tables_r, tid);
    arbi_pdl_wait();

    const int nproj = p.gated ? 2 : 1;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < routed_grid) {
        const int num_i_tiles = p.I >> 7;
        int tmp = bid;
        const int ks = tmp % ks_a; tmp /= ks_a;
        const int proj = tmp % nproj; tmp /= nproj;
        const int tile_i = tmp % num_i_tiles;
        const int slot = tmp / num_i_tiles;
        const int row = slot / p.topk;
        const int e = t1_detail::slot_local(p, slot);
        const bool is_gate = p.gated && proj == 0;
        const uint8_t* w_base = (e >= 0) ? reinterpret_cast<const uint8_t*>((is_gate ? p.g_words : p.u_words)[e]) : nullptr;
        const half* g_svh = (e >= 0) ? reinterpret_cast<const half*>(p.g_svh[e]) : nullptr;
        const half* u_svh = (e >= 0) ? reinterpret_cast<const half*>(p.u_svh[e]) : nullptr;
        t1_detail::run_gu_cta<R_BITS, CB>(
            p, smem_ring, tables_r, slot, row, tile_i, proj, ks, ks_a, k_per,
            p.I, e >= 0, p.out_had, w_base, g_svh, u_svh,
            p.part_a, p.ctr_a, p.act_i8, p.act_scale);
        return;
    }

    // Fused shared expert CTA
    if (bid == routed_grid && p.sh_gate_w != nullptr) {
        // Compute sigmoid(dot(x[row], sh_gate_w)) for all rows in parallel across warps.
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int row = warp; row < p.bsz; row += 8) {
            float sum = 0.0f;
            for (int col = lane * 4; col < p.H; col += 128) {
                float x0, x1, x2, x3;
                t1_detail::load_x4(p, row, col, x0, x1, x2, x3);
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (col + 3 < p.H) {
                    const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                        reinterpret_cast<const uint16_t*>(p.sh_gate_w) + col));
                    if (p.sh_gate_bf16) {
                        arbi::streamk::ring::bf16x4(raw, w0, w1, w2, w3);
                    } else {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw));
                        const float2 f1 = __half22float2(*(reinterpret_cast<const __half2*>(&raw) + 1));
                        w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
                    }
                }
                sum += x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) p.sh_gate_val[row] = __fdividef(1.0f, 1.0f + __expf(-sum));
        }
    }

    const int num_i_tiles = p.I_sh >> 7;
    int tmp = bid - routed_grid;
    const int ks = tmp % ks_a_sh; tmp /= ks_a_sh;
    const int proj = tmp % nproj; tmp /= nproj;
    const int tile_i = tmp % num_i_tiles;
    const int row = tmp / num_i_tiles;
    const bool is_gate = p.gated && proj == 0;
    const uint8_t* w_base = is_gate ? p.sh_g_words : p.sh_u_words;
    // Tables layout is identical across R_BITS and R_SH for the same CB (both are int8_t[256]).
    auto& tables_s = *reinterpret_cast<typename LoaderS::Tables*>(&tables_r);
    t1_detail::run_gu_cta<R_SH, CB>(
        p, smem_ring, tables_s, row, row, tile_i, proj, ks, ks_a_sh, k_per_sh,
        p.I_sh, true, p.sh_dual_had, w_base, p.sh_g_svh, p.sh_u_svh,
        p.sh_part_a, p.sh_ctr_a, p.sh_act_i8, p.sh_act_scale);
}

// -----------------------------------------------------------------------------
// Kernel 2: Small-Batch Down + Optional Fused Shared Expert + Combine + Store
// -----------------------------------------------------------------------------
template <int R_BITS, int R_SH, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_down_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_b, int k_per, int routed_grid, int ks_b_sh, int k_per_sh)
{
    using LoaderR = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    using LoaderS = arbi::streamk::ArbiTrellisWeightLoader<R_SH, CB, false>;
    extern __shared__ __align__(16) uint8_t smem_ring[];
    __shared__ typename LoaderR::Tables tables_r;
    __shared__ float sOut[128];

    const int tid = static_cast<int>(threadIdx.x);
    LoaderR{}.init_tables(tables_r, tid);

    const int num_h_tiles = p.Ho >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < routed_grid) {
        int tmp = bid;
        const int ks = tmp % ks_b; tmp /= ks_b;
        const int tile_h = tmp % num_h_tiles;
        const int slot = tmp / num_h_tiles;
        const int row = slot / p.topk;
        const int e = t1_detail::slot_local(p, slot);
        const uint8_t* w_base = (e >= 0) ? reinterpret_cast<const uint8_t*>(p.d_words[e]) : nullptr;
        const half* d_svh = (e >= 0) ? reinterpret_cast<const half*>(p.d_svh[e]) : nullptr;
        t1_detail::run_down_cta<R_BITS, CB>(
            p, smem_ring, tables_r, sOut, slot, row, tile_h, ks, ks_b, k_per,
            p.I, e >= 0, p.out_had, false, w_base, d_svh,
            p.act_i8, p.act_scale, p.part_b, p.ctr_b);
        return;
    }

    int tmp = bid - routed_grid;
    const int ks = tmp % ks_b_sh; tmp /= ks_b_sh;
    const int tile_h = tmp % num_h_tiles;
    const int row = tmp / num_h_tiles;
    auto& tables_s = *reinterpret_cast<typename LoaderS::Tables*>(&tables_r);
    t1_detail::run_down_cta<R_SH, CB>(
        p, smem_ring, tables_s, sOut, row, row, tile_h, ks, ks_b_sh, k_per_sh,
        p.I_sh, true, p.sh_dual_had, true, p.sh_d_words, p.sh_d_svh,
        p.sh_act_i8, p.sh_act_scale, p.sh_part_b, p.sh_ctr_b);
}

// -----------------------------------------------------------------------------
// Grouped-Expert (bsz in 2..8) Kernels: Prep (declared), GU Grouped, Down Grouped
// -----------------------------------------------------------------------------
__global__ void arbi_moe_t1_group_prep_kernel(const ArbiMoeT1Params p);

template <int R_BITS, int R_SH, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_gu_grouped_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_a, int k_per, int shared_grid, int ks_a_sh, int k_per_sh)
{
    using LoaderR = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    using LoaderS = arbi::streamk::ArbiTrellisWeightLoader<R_SH, CB, false>;
    extern __shared__ __align__(16) uint8_t smem_ring[];
    __shared__ typename LoaderR::Tables tables_r;
    __shared__ int s_slots[4];
    __shared__ int s_rows[4];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int nproj = p.gated ? 2 : 1;
    const int bid = static_cast<int>(blockIdx.x);

    if (bid < shared_grid) {
        // Shared expert CTAs launched FIRST, split into groups of up to 4 tokens.
        const int num_i_tiles = p.I_sh >> 7;
        int tmp = bid;
        const int ks = tmp % ks_a_sh; tmp /= ks_a_sh;
        const int proj = tmp % nproj; tmp /= nproj;
        const int tile_i = tmp % num_i_tiles;
        const int sh_grp = tmp / num_i_tiles;
        const int r0 = sh_grp * 4;
        const int cnt = min(4, p.bsz - r0);
        LoaderR{}.init_tables(tables_r, tid);
        if (tid < cnt) {
            s_slots[tid] = r0 + tid;
            s_rows[tid] = r0 + tid;
        }
        __syncthreads();
        const bool is_gate = p.gated && proj == 0;
        const uint8_t* w_base = is_gate ? p.sh_g_words : p.sh_u_words;
        auto& tables_s = *reinterpret_cast<typename LoaderS::Tables*>(&tables_r);
        t1_detail::run_gu_grouped_cta<R_SH, CB>(
            p, smem_ring, tables_s, s_slots, s_rows, s_last,
            sh_grp, cnt, tile_i, proj, ks, ks_a_sh, k_per_sh,
            p.I_sh, true, p.sh_dual_had, w_base, p.sh_g_svh, p.sh_u_svh,
            p.sh_part_a, p.sh_ctr_a, p.sh_act_i8, p.sh_act_scale);
        return;
    }

    const int num_i_tiles = p.I >> 7;
    int tmp = bid - shared_grid;
    const int ks = tmp % ks_a; tmp /= ks_a;
    const int proj = tmp % nproj; tmp /= nproj;
    const int tile_i = tmp % num_i_tiles;
    const int grp_id = tmp / num_i_tiles;
    if (grp_id >= *p.num_groups) return;

    LoaderR{}.init_tables(tables_r, tid);
    const int cnt = p.grp_count[grp_id];
    if (tid < cnt) {
        const int sl = p.grp_slots[grp_id * 4 + tid];
        s_slots[tid] = sl;
        s_rows[tid] = sl / p.topk;
    }
    __syncthreads();

    const int e = p.grp_expert[grp_id];
    const bool is_gate = p.gated && proj == 0;
    const uint8_t* w_base = (e >= 0) ? reinterpret_cast<const uint8_t*>((is_gate ? p.g_words : p.u_words)[e]) : nullptr;
    const half* g_svh = (e >= 0) ? reinterpret_cast<const half*>(p.g_svh[e]) : nullptr;
    const half* u_svh = (e >= 0) ? reinterpret_cast<const half*>(p.u_svh[e]) : nullptr;
    t1_detail::run_gu_grouped_cta<R_BITS, CB>(
        p, smem_ring, tables_r, s_slots, s_rows, s_last,
        grp_id, cnt, tile_i, proj, ks, ks_a, k_per,
        p.I, e >= 0, p.out_had, w_base, g_svh, u_svh,
        p.part_a, p.ctr_a, p.act_i8, p.act_scale);
}

template <int R_BITS, int R_SH, int CB>
__global__ __launch_bounds__(256, 4) void arbi_moe_t1_down_grouped_dp4a_kernel(
    const ArbiMoeT1Params p, int ks_b, int k_per, int shared_grid, int ks_b_sh, int k_per_sh)
{
    using LoaderR = arbi::streamk::ArbiTrellisWeightLoader<R_BITS, CB, false>;
    using LoaderS = arbi::streamk::ArbiTrellisWeightLoader<R_SH, CB, false>;
    extern __shared__ __align__(16) uint8_t smem_ring[];
    __shared__ typename LoaderR::Tables tables_r;
    __shared__ int s_slots[4];
    __shared__ int s_rows[4];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int num_h_tiles = p.Ho >> 7;
    const int bid = static_cast<int>(blockIdx.x);

    if (bid < shared_grid) {
        int tmp = bid;
        const int ks = tmp % ks_b_sh; tmp /= ks_b_sh;
        const int tile_h = tmp % num_h_tiles;
        const int sh_grp = tmp / num_h_tiles;
        const int r0 = sh_grp * 4;
        const int cnt = min(4, p.bsz - r0);
        LoaderR{}.init_tables(tables_r, tid);
        if (tid < cnt) {
            s_slots[tid] = r0 + tid;
            s_rows[tid] = r0 + tid;
        }
        __syncthreads();
        auto& tables_s = *reinterpret_cast<typename LoaderS::Tables*>(&tables_r);
        t1_detail::run_down_grouped_cta<R_SH, CB>(
            p, smem_ring, tables_s, s_slots, s_rows, s_last,
            sh_grp, cnt, tile_h, ks, ks_b_sh, k_per_sh,
            p.I_sh, true, p.sh_dual_had, true, p.sh_d_words, p.sh_d_svh,
            p.sh_act_i8, p.sh_act_scale, p.sh_part_b, p.sh_ctr_b);
        return;
    }

    int tmp = bid - shared_grid;
    const int ks = tmp % ks_b; tmp /= ks_b;
    const int tile_h = tmp % num_h_tiles;
    const int grp_id = tmp / num_h_tiles;
    // Prep kernel ran before Kernel 1, so num_groups / grp_* are already ready before PDL wait.
    if (grp_id >= *p.num_groups) return;

    LoaderR{}.init_tables(tables_r, tid);
    const int cnt = p.grp_count[grp_id];
    if (tid < cnt) {
        const int sl = p.grp_slots[grp_id * 4 + tid];
        s_slots[tid] = sl;
        s_rows[tid] = sl / p.topk;
    }
    __syncthreads();

    const int e = p.grp_expert[grp_id];
    const uint8_t* w_base = (e >= 0) ? reinterpret_cast<const uint8_t*>(p.d_words[e]) : nullptr;
    const half* d_svh = (e >= 0) ? reinterpret_cast<const half*>(p.d_svh[e]) : nullptr;
    t1_detail::run_down_grouped_cta<R_BITS, CB>(
        p, smem_ring, tables_r, s_slots, s_rows, s_last,
        grp_id, cnt, tile_h, ks, ks_b, k_per,
        p.I, e >= 0, p.out_had, false, w_base, d_svh,
        p.act_i8, p.act_scale, p.part_b, p.ctr_b);
}

}  // namespace arbi_kernels::moe
