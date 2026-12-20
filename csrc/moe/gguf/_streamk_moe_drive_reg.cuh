// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Register-epilogue grouped-MoE 1-wave Stream-K driver, shared by every format's
// MoE kernel whose K-slice runner stores whole units to C and cut units to a slot.
#pragma once

#include <stdint.h>

#include "moe/nvfp4/_streamk_drive.cuh"

namespace arbi::streamk {

// ---------------------------------------------------------------------------
// Register-Epilogue Grouped-MoE 1-Wave Stream-K Driver (ZERO acc_smem!)
// ---------------------------------------------------------------------------
// Uses `scratch_smem` (which may alias the dynamic pipeline SMEM buffer) for
// startup work reduction (`s_wsum`, `s_start`) and cut-unit fan-in-8 tree
// metadata (`s_x`, `s_flag`), requiring ZERO extra static shared memory.
//
// `TileN` is the output N-tile stride (e.g. 128 for standard MoE, 64 for fused
// gate+up where each unit computes 64 gate + 64 up columns).
// `SlotTileN` is the partial-slot width in floats per row (defaults to `TileN`;
// set to `2 * TileN` for fused gate+up so both gate and up partials are summed
// linearly through the fan-in-8 arrival tree before applying SiLU*mul at root).
template <
    int TileM,
    int TileN,
    int TileK,
    int SlotTileN = TileN,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSliceReg,
    typename MergeToFinal>
__device__ __forceinline__ void streamk_moe_drive_reg(
    const int32_t* __restrict__ expert_offsets,
    int num_experts,
    int N,
    int K,
    const StreamkWorkspace& ws,
    int* scratch_smem,
    RunKSliceReg&& run_k_slice_reg,
    MergeToFinal&& merge_to_final)
{
    static_assert(TileM > 0 && TileN > 0 && TileK > 0 && SlotTileN > 0, "Tile sizes must be positive");
    static_assert(FanIn >= 2 && FanIn <= 32, "FanIn must be in [2, 32]");

    if (num_experts <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const int n_tiles = (N + TileN - 1) / TileN;
    const int k_tiles = (K + TileK - 1) / TileK;
    const int64_t nk_tiles = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(k_tiles);
    if (nk_tiles <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
    const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (num_threads + 31) >> 5;

    // Startup scratch lives at the base of scratch_smem (reclaimed before the loop).
    long long* const s_wsum = reinterpret_cast<long long*>(scratch_smem);
    long long* const s_start = s_wsum + 32;

    // 1. Cooperative on-device total work W across all experts (zero host syncs).
    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += num_threads) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    long long total_m_tiles = 0;
    for (int w_i = 0; w_i < num_warps; ++w_i) {
        total_m_tiles += s_wsum[w_i];
    }
    const int64_t W = static_cast<int64_t>(total_m_tiles) * nk_tiles;
    if (W <= 0) {
        return;
    }

    const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                    ? static_cast<int>(gridDim.x)
                    : ws.max_ctas;
    const int64_t work_p = (W + MinTilesPerCta - 1) / MinTilesPerCta;
    const int64_t clamped_p = (work_p < W) ? work_p : W;
    const int P = static_cast<int>((static_cast<int64_t>(max_p) < clamped_p) ? max_p : clamped_p);
    const int cta = static_cast<int>(blockIdx.x);
    if (P <= 0 || cta >= P) {
        return;
    }

    const int64_t a0 = cta_start(cta, W, P);
    const int64_t a1 = cta_start(cta + 1, W, P);
    if (a1 <= a0) {
        return;
    }

    // 2. Warp 0 prefix-scans experts (32 per round) to locate the expert holding a0.
    if (warp == 0) {
        int64_t run = 0;
        int64_t base = 0;
        int found = -1;
        for (int e0 = 0; e0 < num_experts && found < 0; e0 += 32) {
            const int ee = e0 + lane;
            int64_t ew = 0;
            if (ee < num_experts) {
                const int tok_cnt = expert_offsets[ee + 1] - expert_offsets[ee];
                if (tok_cnt > 0) {
                    ew = static_cast<int64_t>((tok_cnt + TileM - 1) / TileM) * nk_tiles;
                }
            }
            int64_t inc = ew;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int64_t y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) {
                    inc += y;
                }
            }
            const unsigned int hit = __ballot_sync(0xffffffffu, ew > 0 && (run + inc) > a0);
            if (hit) {
                const int l = __ffs(static_cast<int>(hit)) - 1;
                found = e0 + l;
                base = run + __shfl_sync(0xffffffffu, inc - ew, l);
            }
            run += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) {
            s_start[0] = found;
            s_start[1] = base;
        }
    }
    __syncthreads();

    int e = static_cast<int>(s_start[0]);
    int64_t e_base = static_cast<int64_t>(s_start[1]);
    // Ensure all threads have read s_start before pipeline SMEM overwrites scratch_smem.
    __syncthreads();

    int tok_off = expert_offsets[e];
    int tok_cnt = expert_offsets[e + 1] - tok_off;
    int e_m_tiles = (tok_cnt + TileM - 1) / TileM;
    int64_t e_units = static_cast<int64_t>(e_m_tiles) * n_tiles;
    int64_t unit_in_e = (a0 - e_base) / k_tiles;
    int64_t pos = a0;

    int* const s_x = scratch_smem;
    volatile int* const s_flag = scratch_smem + FanIn;
    constexpr int kTileElems = TileM * SlotTileN;
    constexpr int kSwizzleM = 8;

    // 3. Walk this CTA's contiguous K-tile slice [a0, a1) across active experts.
    while (pos < a1) {
        const int64_t p_u = e_base + unit_in_e * k_tiles;
        const int s0 = static_cast<int>(pos - p_u);
        const int64_t rem = a1 - p_u;
        const int s1 = (rem < k_tiles) ? static_cast<int>(rem) : k_tiles;

        // L2-friendly CTA swizzle within expert e (group up to 8 M-tiles per N-tile).
        const int bpg = kSwizzleM * n_tiles;
        const int gid = static_cast<int>(unit_in_e / bpg);
        const int first_m = gid * kSwizzleM;
        const int gsz = (e_m_tiles - first_m < kSwizzleM) ? (e_m_tiles - first_m) : kSwizzleM;
        const int rem_u = static_cast<int>(unit_in_e - static_cast<int64_t>(gid) * bpg);
        const int m_tile = first_m + (rem_u % gsz);
        const int n_tile = rem_u / gsz;

        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const MoeUnit unit{
            e,
            tok_off,
            tok_cnt,
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < tok_cnt) ? (m_start + TileM) : tok_cnt,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };

        const int i0 = cta_of(p_u, W, P);
        const int i1 = cta_of(p_u + k_tiles - 1, W, P);
        const int c_u = i1 - i0 + 1;
        float* my_dst = (c_u > 1)
            ? (ws.partial_acc + static_cast<int64_t>(partial_slot_of(cta, i0, p_u, W, P)) * ws.slot_elems)
            : nullptr;

        run_k_slice_reg(unit, s0, s1, my_dst);

        if (my_dst != nullptr) {
            const int i0_post = cta_of(p_u, W, P);
            const int i1_post = cta_of(p_u + k_tiles - 1, W, P);
            const int c_u_post = i1_post - i0_post + 1;
            const int my_slot = partial_slot_of(cta, i0_post, p_u, W, P);
            if (tid == 0 && ws.tree_slots != nullptr) {
                ws.tree_slots[my_slot] = my_slot;
            }
            int n = cta - i0_post;
            int n_nodes = c_u_post;
            int span = 1;
            #pragma unroll 1
            for (int lvl = 1; n_nodes > 1; ++lvl) {
                const int grpn = n / FanIn;
                const int m0 = grpn * FanIn;
                const int cnt = (n_nodes - m0 < FanIn) ? (n_nodes - m0) : FanIn;
                const int first_cta = i0_post + m0 * span;
                const int dst_slot = partial_slot_of(first_cta, i0_post, p_u, W, P);
                int* counter = ws.tree_counters + static_cast<int64_t>(dst_slot) * kTreeMaxLevels + lvl;

                if (!detail::tree_arrive(counter, cnt, s_flag, tid)) {
                    break;
                }

                const int n_next = (n_nodes + FanIn - 1) / FanIn;
                if (tid < FanIn) {
                    s_x[tid] = (tid < cnt) ? partial_slot_of(i0_post + (m0 + tid) * span, i0_post, p_u, W, P) : 0;
                }
                __syncthreads();

                if (n_next == 1) {
                    merge_to_final(unit, s_x, cnt);
                    __syncthreads();
                    break;
                }

                if (cnt > 1) {
                    float* dst_global = ws.partial_acc + static_cast<int64_t>(dst_slot) * ws.slot_elems;
                    detail::merge_slots_cg<kTileElems, FanIn, true>(
                        ws.partial_acc, ws.slot_elems, s_x, cnt, dst_global, tid, num_threads);
                }
                n = grpn;
                n_nodes = n_next;
                span *= FanIn;
            }
        }
        __syncthreads();

        pos = p_u + s1;
        if (pos >= a1) {
            break;
        }

        if (++unit_in_e >= e_units) {
            unit_in_e = 0;
            e_base += e_units * k_tiles;
            do {
                ++e;
                tok_off = expert_offsets[e];
                tok_cnt = expert_offsets[e + 1] - tok_off;
            } while (tok_cnt <= 0);
            e_m_tiles = (tok_cnt + TileM - 1) / TileM;
            e_units = static_cast<int64_t>(e_m_tiles) * n_tiles;
        }
    }
}

}  // namespace arbi::streamk
