// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Core 1-Wave Stream-K persistent work-distribution and arrival-ordered
// fan-in-8 merge-tree driver for dense GEMM and Grouped-MoE kernels.
//
// Modeled directly on turbo-attn's Stream-K design:
// - Persistent 1-wave grid: gridDim.x = P (fixed constant => 100% CUDAGraph-safe).
// - Each CTA i takes contiguous K-tile slice [i * W / P, (i + 1) * W / P).
// - Bounded 2 * P partial slots: slot 2*i for CTA i's first cut unit,
//   2*i + 1 for its last cut unit.
// - Units fully inside 1 CTA call write_final directly from SMEM (zero fixup).
// - Cut units write FP32 partials via L1-bypassing __stcg and merge in an
//   arrival-ordered fan-in-8 tree (SK_FANIN = 8) using __ldcg + one acq_rel atomic per CTA:
//   no separate reduce kernel, no CTA ever spins waiting for another CTA, and
//   the last arriver at each node resets its own counter to 0 (zero memset
//   between CUDAGraph replays).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace arbi::streamk {

constexpr int kDefaultFanIn = 8;
constexpr int kTreeMaxLevels = 8;  // 8^8 = 16,777,216 CTAs max per unit

// Bounded, zero-dynamic-alloc workspace for 1-Wave Stream-K.
// Pre-allocate once at engine init; tree_counters must be zero-initialized once
// (self-resetting on every root/node arrival, so zero memset between launches).
struct StreamkWorkspace {
    float* partial_acc = nullptr;      // [2 * max_ctas, slot_elems], 16B aligned
    int32_t* tree_counters = nullptr;  // [2 * max_ctas * kTreeMaxLevels], zero-init
    int32_t* tree_slots = nullptr;     // [2 * max_ctas], optional slot metadata
    int max_ctas = 0;                  // P_max = num_SMs * MINB
    int slot_elems = 0;                // >= TileM * TileN (multiple of 4 recommended)

    __host__ __device__ static constexpr size_t partial_acc_elems(int max_ctas_v, int slot_elems_v)
    {
        return static_cast<size_t>(2) * static_cast<size_t>(max_ctas_v)
             * static_cast<size_t>(slot_elems_v);
    }

    __host__ __device__ static constexpr size_t tree_counter_elems(int max_ctas_v)
    {
        return static_cast<size_t>(2) * static_cast<size_t>(max_ctas_v)
             * static_cast<size_t>(kTreeMaxLevels);
    }

    __host__ __device__ static constexpr size_t tree_slot_elems(int max_ctas_v)
    {
        return static_cast<size_t>(2) * static_cast<size_t>(max_ctas_v);
    }
};

//: floor(n / d) for n >= 0 and d > 0. The plain 64-bit `/` compiles to an inline 32-bit
//: fast path plus a software-division CALL for wide operands, whose ABI pins every value
//: live across it to a callee-saved register or the stack: free beside a light epilogue,
//: a spill beside a register-bound one. `Inline` (a drive's write_final with
//: `kInlineDiv`, see `inline_div_v`) keeps the CALL out: the inline 32-bit division, the
//: drive's operands in practice, and a reciprocal-estimate loop for wider ones.
template <bool Inline = false>
__host__ __device__ __forceinline__ int64_t floordiv_nonneg(int64_t n, int64_t d)
{
    if constexpr (!Inline) {
        return n / d;
    } else {
#ifdef __CUDA_ARCH__
        const float rd = __fdividef(1.0f, static_cast<float>(d)) * (1.0f - 0x1p-19f);
#else
        const float rd = (1.0f / static_cast<float>(d)) * (1.0f - 0x1p-19f);
#endif
        if ((static_cast<uint64_t>(n) | static_cast<uint64_t>(d)) <= 0xffffffffull) {
            return static_cast<uint32_t>(n) / static_cast<uint32_t>(d);
        }
        //: wider: a float reciprocal estimates the quotient from below (its error is under
        //: 2^-21, the margin 2^-19) and exact integer steps take the remainder down, ~19
        //: bits per pass
        int64_t q = 0;
        int64_t r = n;
        #pragma unroll 1
        while (r >= d) {
            const int64_t e = static_cast<int64_t>(static_cast<float>(r) * rd);
            const int64_t step = e > 0 ? e : 1;
            q += step;
            r -= step * d;
        }
        return q;
    }
}

//: Whether a drive's write_final asks for the CALL-free division (`floordiv_nonneg`).
template <typename T>
__host__ __device__ constexpr bool inline_div_of()
{
    if constexpr (requires { T::kInlineDiv; }) {
        return T::kInlineDiv;
    } else {
        return false;
    }
}
template <typename T>
inline constexpr bool inline_div_v = inline_div_of<T>();

// First K-tile owned by CTA i out of W total K-tiles across P active CTAs.
template <bool Inline = false>
__host__ __device__ __forceinline__ int64_t cta_start(int i, int64_t W, int P)
{
    return floordiv_nonneg<Inline>(static_cast<int64_t>(i) * W, P);
}

// Unique CTA index owning K-tile x (requires 1 <= P <= W and 0 <= x < W).
template <bool Inline = false>
__host__ __device__ __forceinline__ int cta_of(int64_t x, int64_t W, int P)
{
    return static_cast<int>(floordiv_nonneg<Inline>((x + 1) * P - 1, W));
}

// Partial slot index for CTA x contributing to a cut unit starting at K-tile p_u.
// Slot 2*x holds CTA x's first cut unit; slot 2*x + 1 holds its last cut unit.
template <bool Inline = false>
__host__ __device__ __forceinline__ int partial_slot_of(
    int x, int i0, int64_t p_u, int64_t W, int P)
{
    return 2 * x + ((x == i0 && cta_start<Inline>(x, W, P) < p_u) ? 1 : 0);
}

struct DenseUnit {
    int m_tile;
    int n_tile;
    int m_start;
    int m_end;
    int n_start;
    int n_end;
};

struct MoeUnit {
    int expert_id;
    int tok_offset;
    int tok_count;
    int m_tile;
    int n_tile;
    int m_start;
    int m_end;
    int n_start;
    int n_end;
};

namespace detail {

// One CTA's arrival at a merge-tree node; returns (in every thread) whether it arrived last.
// The CTA barrier orders every thread's partial stores before thread 0's acq_rel atomic
// (release is cumulative over the barrier), and the last arriver's acquire plus the second
// barrier make all peers' partials visible to every thread. No per-thread fence, so non-last
// arrivers leave without waiting for their stores to drain.
__device__ __forceinline__ bool tree_arrive(int* counter, int cnt, volatile int* s_flag, int tid)
{
    __syncthreads();
    if (tid == 0) {
        int prev;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                     : "=r"(prev) : "l"(counter) : "memory");
        const int is_last = (prev == cnt - 1) ? 1 : 0;
        if (is_last) {
            asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(counter) : "memory");
        }
        *s_flag = is_last;
    }
    __syncthreads();
    return *s_flag != 0;
}

// Flush CTA-local FP32 accumulator tile [TileM * TileN] to global partial slot
// using L1-bypassing __stcg stores.
template <int TileElems>
__device__ __forceinline__ void store_partial_cg(
    float* __restrict__ dst_global, const float* __restrict__ src_smem,
    int tid, int num_threads)
{
    if constexpr ((TileElems & 3) == 0) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst_global) & 15u) == 0u)
                            && ((reinterpret_cast<uintptr_t>(src_smem) & 15u) == 0u);
        if (aligned16) {
            constexpr int kVec4 = TileElems / 4;
            float4* dst4 = reinterpret_cast<float4*>(dst_global);
            const float4* src4 = reinterpret_cast<const float4*>(src_smem);
            for (int e = tid; e < kVec4; e += num_threads) {
                __stcg(dst4 + e, src4[e]);
            }
            return;
        }
    }
    for (int e = tid; e < TileElems; e += num_threads) {
        __stcg(dst_global + e, src_smem[e]);
    }
}

// Sum `cnt` partial slots s_x[0..cnt-1] via L1-bypassing __ldcg into either:
// - `dst_smem` (when ToGlobal == false, root merge before write_final), or
// - `dst_global` (when ToGlobal == true, intermediate tree node via __stcg).
// When ToGlobal == true, dst_global may alias s_x[0]: each thread reads its
// own element(s) from all cnt slots into registers before storing to dst_global.
template <int TileElems, int FanIn, bool ToGlobal>
__device__ __forceinline__ void merge_slots_cg(
    const float* __restrict__ partial_acc, int slot_elems,
    const int* __restrict__ s_x, int cnt,
    float* __restrict__ dst_ptr, int tid, int num_threads)
{
    if constexpr ((TileElems & 3) == 0) {
        const bool aligned16 = ((slot_elems & 3) == 0)
                            && ((reinterpret_cast<uintptr_t>(partial_acc) & 15u) == 0u)
                            && ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u);
        if (aligned16) {
            constexpr int kVec4 = TileElems / 4;
            const int slot_vec4 = slot_elems / 4;
            const float4* base4 = reinterpret_cast<const float4*>(partial_acc);
            float4* dst4 = reinterpret_cast<float4*>(dst_ptr);
            for (int e = tid; e < kVec4; e += num_threads) {
                float4 v[FanIn];
                #pragma unroll
                for (int k = 0; k < FanIn; ++k) {
                    if (k < cnt) {
                        v[k] = __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + e);
                    } else {
                        v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < FanIn; ++k) {
                    acc.x += v[k].x;
                    acc.y += v[k].y;
                    acc.z += v[k].z;
                    acc.w += v[k].w;
                }
                if constexpr (ToGlobal) {
                    __stcg(dst4 + e, acc);
                } else {
                    dst4[e] = acc;
                }
            }
            return;
        }
    }
    for (int e = tid; e < TileElems; e += num_threads) {
        float v[FanIn];
        #pragma unroll
        for (int k = 0; k < FanIn; ++k) {
            v[k] = (k < cnt)
                 ? __ldcg(partial_acc + static_cast<int64_t>(s_x[k]) * slot_elems + e)
                 : 0.0f;
        }
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < FanIn; ++k) {
            acc += v[k];
        }
        if constexpr (ToGlobal) {
            __stcg(dst_ptr + e, acc);
        } else {
            dst_ptr[e] = acc;
        }
    }
}

// Arrival-ordered fan-in-FanIn merge tree for a single cut unit [p_u, p_u + k_tiles).
// Zero spin-waiting: only the last arriver of each group advances to the next level.
template <int TileM, int TileN, int FanIn, bool InlineDiv = false, typename UnitT, typename WriteFinal>
__device__ __forceinline__ void finish_unit(
    const UnitT& unit, int cta, int i0, int i1, int64_t p_u, int64_t W, int P,
    const StreamkWorkspace& ws, float* __restrict__ acc_smem,
    int* __restrict__ s_x, int& s_flag, int tid, int num_threads,
    WriteFinal&& write_final)
{
    constexpr int kTileElems = TileM * TileN;
    const int c_u = i1 - i0 + 1;

    if (c_u == 1) {
        // Unit lives completely inside this CTA: write directly from SMEM (zero fixup!).
        __syncthreads();
        write_final(unit, acc_smem);
        __syncthreads();
        return;
    }

    // Cut unit: spill partial FP32 tile from SMEM to our dedicated global slot.
    __syncthreads();
    const int my_slot = partial_slot_of<InlineDiv>(cta, i0, p_u, W, P);
    float* my_dst = ws.partial_acc + static_cast<int64_t>(my_slot) * ws.slot_elems;
    store_partial_cg<kTileElems>(my_dst, acc_smem, tid, num_threads);
    if (tid == 0 && ws.tree_slots != nullptr) {
        ws.tree_slots[my_slot] = my_slot;
    }

    int n = cta - i0;
    int n_nodes = c_u;
    int span = 1;
    #pragma unroll 1
    for (int lvl = 1; n_nodes > 1; ++lvl) {
        const int grpn = n / FanIn;
        const int m0 = grpn * FanIn;
        const int cnt = (n_nodes - m0 < FanIn) ? (n_nodes - m0) : FanIn;
        const int first_cta = i0 + m0 * span;
        const int dst_slot = partial_slot_of<InlineDiv>(first_cta, i0, p_u, W, P);
        int* counter = ws.tree_counters + static_cast<int64_t>(dst_slot) * kTreeMaxLevels + lvl;

        if (!tree_arrive(counter, cnt, &s_flag, tid)) {
            break;
        }

        const int n_next = (n_nodes + FanIn - 1) / FanIn;
        if (tid < FanIn) {
            s_x[tid] = (tid < cnt) ? partial_slot_of<InlineDiv>(i0 + (m0 + tid) * span, i0, p_u, W, P) : 0;
        }
        __syncthreads();

        if (n_next == 1) {
            merge_slots_cg<kTileElems, FanIn, false>(
                ws.partial_acc, ws.slot_elems, s_x, cnt, acc_smem, tid, num_threads);
            __syncthreads();
            write_final(unit, acc_smem);
            __syncthreads();
            break;
        }

        if (cnt > 1) {
            float* dst_global = ws.partial_acc + static_cast<int64_t>(dst_slot) * ws.slot_elems;
            merge_slots_cg<kTileElems, FanIn, true>(
                ws.partial_acc, ws.slot_elems, s_x, cnt, dst_global, tid, num_threads);
        }
        n = grpn;
        n_nodes = n_next;
        span *= FanIn;
    }
    __syncthreads();
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Dense 1-Wave Stream-K Driver
// ---------------------------------------------------------------------------
// Lays all (m_tile, n_tile) output tiles end-to-end into W = m_tiles * n_tiles * k_tiles
// total K-tiles and distributes them evenly across P active CTAs in 1 wave.
//
// Callbacks:
//   run_k_slice(const DenseUnit& unit, int k_tile_start, int k_tile_end, float* acc_smem)
//     Computes the FP32 partial [TileM, TileN] for K-tiles [k_tile_start, k_tile_end)
//     and stores it into acc_smem (row-major [TileM, TileN]).
//   write_final(const DenseUnit& unit, const float* acc_smem)
//     Applies epilogue and writes final output for `unit` from acc_smem.
template <
    int TileM,
    int TileN,
    int TileK,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSlice,
    typename WriteFinal>
__device__ __forceinline__ void streamk_dense_drive(
    int M, int N, int K,
    const StreamkWorkspace& ws,
    float* __restrict__ acc_smem,
    RunKSlice&& run_k_slice,
    WriteFinal&& write_final)
{
    static_assert(TileM > 0 && TileN > 0 && TileK > 0, "Tile sizes must be positive");
    static_assert(FanIn >= 2 && FanIn <= 32, "FanIn must be in [2, 32]");

    constexpr bool kInlineDiv = inline_div_v<std::remove_cvref_t<WriteFinal>>;
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    const int m_tiles = (M + TileM - 1) / TileM;
    const int n_tiles = (N + TileN - 1) / TileN;
    const int k_tiles = (K + TileK - 1) / TileK;
    const int64_t total_units = static_cast<int64_t>(m_tiles) * static_cast<int64_t>(n_tiles);
    const int64_t W = total_units * static_cast<int64_t>(k_tiles);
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

    const int64_t a0 = cta_start<kInlineDiv>(cta, W, P);
    const int64_t a1 = cta_start<kInlineDiv>(cta + 1, W, P);
    if (a1 <= a0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
    const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);

    __shared__ int s_x[FanIn];
    __shared__ int s_flag;

    int64_t pos = a0;
    while (pos < a1) {
        const int64_t unit_idx = pos / k_tiles;
        const int64_t p_u = unit_idx * k_tiles;
        const int s0 = static_cast<int>(pos - p_u);
        const int64_t rem = a1 - p_u;
        const int s1 = (rem < k_tiles) ? static_cast<int>(rem) : k_tiles;

        // L2-friendly CTA swizzle (group up to 8 M-tiles per N-tile, bijection on unit_idx)
        // so concurrently resident CTAs share the same B weight tiles in L2 cache.
        constexpr int kSwizzleM = 8;
        const int bpg = kSwizzleM * n_tiles;
        const int gid = static_cast<int>(unit_idx / bpg);
        const int first_m = gid * kSwizzleM;
        const int gsz = (m_tiles - first_m < kSwizzleM) ? (m_tiles - first_m) : kSwizzleM;
        const int rem_u = static_cast<int>(unit_idx - static_cast<int64_t>(gid) * bpg);
        const int m_tile = first_m + (rem_u % gsz);
        const int n_tile = rem_u / gsz;
        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const DenseUnit unit{
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < M) ? (m_start + TileM) : M,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };

        run_k_slice(unit, s0, s1, acc_smem);

        const int i0 = cta_of<kInlineDiv>(p_u, W, P);
        const int i1 = cta_of<kInlineDiv>(p_u + k_tiles - 1, W, P);
        detail::finish_unit<TileM, TileN, FanIn, kInlineDiv>(
            unit, cta, i0, i1, p_u, W, P, ws, acc_smem, s_x, s_flag, tid, num_threads, write_final);

        pos = p_u + s1;
    }
}

// Register-epilogue Dense 1-Wave Stream-K Driver (ZERO acc_smem required!).
// Enables 2 CTAs/SM on TileM=128, TileN=128 (49 KiB pipeline SMEM <= 49.5 KiB/CTA)
// by writing whole tiles directly from registers to C and spilling cut tiles
// directly from registers to ws.partial_acc via __stcg, then merging root cut
// tiles directly from ws.partial_acc to C (zero 64 KiB acc_smem buffer).
template <
    int TileM,
    int TileN,
    int TileK,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSliceReg,
    typename MergeToFinal>
__device__ __forceinline__ void streamk_dense_drive_reg(
    int M, int N, int K,
    const StreamkWorkspace& ws,
    int* scratch_smem,
    RunKSliceReg&& run_k_slice_reg,
    MergeToFinal&& merge_to_final)
{
    static_assert(TileM > 0 && TileN > 0 && TileK > 0, "Tile sizes must be positive");
    static_assert(FanIn >= 2 && FanIn <= 32, "FanIn must be in [2, 32]");

    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    const int m_tiles = (M + TileM - 1) / TileM;
    const int n_tiles = (N + TileN - 1) / TileN;
    const int k_tiles = (K + TileK - 1) / TileK;
    const int64_t total_units = static_cast<int64_t>(m_tiles) * static_cast<int64_t>(n_tiles);
    const int64_t W = total_units * static_cast<int64_t>(k_tiles);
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

    const int tid = static_cast<int>(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
    const int num_threads = static_cast<int>(blockDim.x * blockDim.y * blockDim.z);

    int* const s_x = scratch_smem;
    volatile int* const s_flag = scratch_smem + FanIn;

    constexpr int kTileElems = TileM * TileN;
    constexpr int kSwizzleM = 8;

    int64_t pos = a0;
    while (pos < a1) {
        const int64_t unit_idx = pos / k_tiles;
        const int64_t p_u = unit_idx * k_tiles;
        const int s0 = static_cast<int>(pos - p_u);
        const int64_t rem = a1 - p_u;
        const int s1 = (rem < k_tiles) ? static_cast<int>(rem) : k_tiles;

        const int bpg = kSwizzleM * n_tiles;
        const int gid = static_cast<int>(unit_idx / bpg);
        const int first_m = gid * kSwizzleM;
        const int gsz = (m_tiles - first_m < kSwizzleM) ? (m_tiles - first_m) : kSwizzleM;
        const int rem_u = static_cast<int>(unit_idx - static_cast<int64_t>(gid) * bpg);
        const int m_tile = first_m + (rem_u % gsz);
        const int n_tile = rem_u / gsz;
        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const DenseUnit unit{
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < M) ? (m_start + TileM) : M,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };

        const int i0 = cta_of(p_u, W, P);
        const int i1 = cta_of(p_u + k_tiles - 1, W, P);
        const int c_u = i1 - i0 + 1;
        float* my_dst = (c_u > 1)
            ? (ws.partial_acc + static_cast<int64_t>(partial_slot_of(cta, i0, p_u, W, P)) * ws.slot_elems)
            : nullptr;

        // Compute K-slice in registers; write directly to C (when my_dst == nullptr)
        // or directly to my_dst via __stcg (when my_dst != nullptr).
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
    }
}

// Convenience overload with internal __shared__ acc_smem[TileM * TileN].
template <
    int TileM,
    int TileN,
    int TileK,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSlice,
    typename WriteFinal>
__device__ __forceinline__ void streamk_dense_drive(
    int M, int N, int K,
    const StreamkWorkspace& ws,
    RunKSlice&& run_k_slice,
    WriteFinal&& write_final)
{
    __shared__ __align__(16) float acc_smem[TileM * TileN];
    streamk_dense_drive<TileM, TileN, TileK, FanIn, MinTilesPerCta>(
        M, N, K, ws, acc_smem, run_k_slice, write_final);
}

// ---------------------------------------------------------------------------
// Grouped-MoE 1-Wave Stream-K Driver (Zero Host Syncs)
// ---------------------------------------------------------------------------
// Reads expert_offsets[0..num_experts] directly on-device, skips empty experts
// (tok_count == 0), lays active (expert_id, m_tile, n_tile) units end-to-end
// into W total K-tiles, and load-balances skewed experts across all P CTAs in
// a single persistent wave.
//
// Callbacks:
//   run_k_slice(const MoeUnit& unit, int k_tile_start, int k_tile_end, float* acc_smem)
//   write_final(const MoeUnit& unit, const float* acc_smem)
template <
    int TileM,
    int TileN,
    int TileK,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSlice,
    typename WriteFinal>
__device__ __forceinline__ void streamk_moe_drive(
    const int32_t* __restrict__ expert_offsets,
    int num_experts,
    int N,
    int K,
    const StreamkWorkspace& ws,
    float* __restrict__ acc_smem,
    RunKSlice&& run_k_slice,
    WriteFinal&& write_final)
{
    constexpr bool kInlineDiv = inline_div_v<std::remove_cvref_t<WriteFinal>>;
    static_assert(TileM > 0 && TileN > 0 && TileK > 0, "Tile sizes must be positive");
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

    __shared__ long long s_wsum[32];
    __shared__ long long s_start[2];  // [0]: starting expert_id, [1]: starting expert base K-tile
    __shared__ int s_x[FanIn];
    __shared__ int s_flag;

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

    const int64_t a0 = cta_start<kInlineDiv>(cta, W, P);
    const int64_t a1 = cta_start<kInlineDiv>(cta + 1, W, P);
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
    int tok_off = expert_offsets[e];
    int tok_cnt = expert_offsets[e + 1] - tok_off;
    int e_m_tiles = (tok_cnt + TileM - 1) / TileM;

    const int64_t start_unit_in_e = (a0 - e_base) / k_tiles;
    int m_tile = static_cast<int>(start_unit_in_e / n_tiles);
    int n_tile = static_cast<int>(start_unit_in_e % n_tiles);
    int64_t pos = a0;

    // 3. Walk this CTA's contiguous K-tile slice [a0, a1) across active experts.
    while (pos < a1) {
        const int64_t unit_in_e = static_cast<int64_t>(m_tile) * n_tiles + n_tile;
        const int64_t p_u = e_base + unit_in_e * k_tiles;
        const int s0 = static_cast<int>(pos - p_u);
        const int64_t rem = a1 - p_u;
        const int s1 = (rem < k_tiles) ? static_cast<int>(rem) : k_tiles;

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

        run_k_slice(unit, s0, s1, acc_smem);

        const int i0 = cta_of<kInlineDiv>(p_u, W, P);
        const int i1 = cta_of<kInlineDiv>(p_u + k_tiles - 1, W, P);
        detail::finish_unit<TileM, TileN, FanIn, kInlineDiv>(
            unit, cta, i0, i1, p_u, W, P, ws, acc_smem, s_x, s_flag, tid, num_threads, write_final);

        pos = p_u + s1;
        if (pos >= a1) {
            break;
        }

        // Advance to next (n_tile, m_tile, expert_id), skipping empty experts.
        if (++n_tile >= n_tiles) {
            n_tile = 0;
            if (++m_tile >= e_m_tiles) {
                m_tile = 0;
                e_base += static_cast<int64_t>(e_m_tiles) * nk_tiles;
                do {
                    ++e;
                    tok_off = expert_offsets[e];
                    tok_cnt = expert_offsets[e + 1] - tok_off;
                } while (tok_cnt <= 0);
                e_m_tiles = (tok_cnt + TileM - 1) / TileM;
            }
        }
    }
}

// Convenience overload with internal __shared__ acc_smem[TileM * TileN].
template <
    int TileM,
    int TileN,
    int TileK,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSlice,
    typename WriteFinal>
__device__ __forceinline__ void streamk_moe_drive(
    const int32_t* __restrict__ expert_offsets,
    int num_experts,
    int N,
    int K,
    const StreamkWorkspace& ws,
    RunKSlice&& run_k_slice,
    WriteFinal&& write_final)
{
    __shared__ __align__(16) float acc_smem[TileM * TileN];
    streamk_moe_drive<TileM, TileN, TileK, FanIn, MinTilesPerCta>(
        expert_offsets, num_experts, N, K, ws, acc_smem, run_k_slice, write_final);
}

}  // namespace arbi::streamk
