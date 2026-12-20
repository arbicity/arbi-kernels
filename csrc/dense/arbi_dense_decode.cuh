// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE INT8-OPERAND TENSOR-CORE WALK OVER ANY kInt8 WEIGHT-FORMAT POLICY, M = 1..64 rows a CTA.
//
// The Q8_0 walk (`_skinny_gemm_mma_i8.cuh`) stated for every `arbi::wf::WeightFormat` whose decode
// emits int8 and whose tiles are addressed (`P::tile`): arbi's trellis (a GATHER policy), its LUT
// modes and its 4-D VQ (SPAN policies over the load-time repack). The weight is the MMA's A operand
// (output columns on M), the activation its B (eight rows per n8 tile, NT tiles a CTA), eight warps
// across a 128-column band, one 16-column tile column each; each k32 step is two tiles decoded
// through `arbi::wf::decode_lane`, one `mma.m16n8k32.s32.s8.s8` per n8 tile into int32, folded once
// into fp32 (`weight_format_int8.cuh`). int8 weights are never widened to a float operand.
//
// WHAT THE POLICY BRINGS that Q8_0 has not, and where the walk takes it:
//
//   * the input rotation (`in_rotates`: arbi's H_128 over K) is the activation staging's: each warp
//     rotates one row's 128-point block in registers (`ag_had_r128_warp`) before it quantises;
//   * the activation is ONE int8 plane per (row, 32 k) (`I8ActMode::kBlock32`): q = rint(x 127/amax)
//     after the rotation, the arithmetic of the int8 GEMM's a_prep and the trellis prep;
//   * the decode reads its tile through a WORD SOURCE: the step's two tiles are copied from the
//     lane's register ring into a per-warp shared slot, so a gather decode reads any word of its
//     tile (and zeros past it, `tile_word`) without a warp-divergent shuffle;
//   * a table (`kTableBytes`: gauss256, a LUT, a VQ codebook) is loaded once per CTA;
//   * the scale: a grouped policy (`kGroupK` 32 or 128) folds `group_scale(n, g)` per k32 step; an
//     ungrouped one (the trellis) folds the activation scale alone and applies `out_scale` per
//     column in the epilogue, AFTER the output rotation when the policy has one (`out_rotates`:
//     arbi's dual-H). Both are linear, so a k slice's partial takes the same epilogue only once:
//     the last slice to arrive sums the slices in slice order, then rotates and scales.
//
// THE ARITHMETIC IS FIXED BY THE SHAPE (the k cut `ag_i8_plan`, which never reads the row count):
// within a slice the k32 steps fold in k order from zero and the slices add in slice order. NT and
// the row group are scheduling, so row r of an M-row call is bitwise row r of any other row count.
//
// ONE LAUNCH: the activation is staged per CTA, a 128-point block at a time into a double buffer
// (one barrier a block), and the k slices finish in-launch on an arrival counter that the last
// arrival resets. Torch-free: `weight_quant/arbi/csrc/arbi_i8_walk.cu` holds arbi's entry.

#pragma once

#include "common/tile_container.cuh"
#include "dense/arbi_dense_decode_plan.cuh"
#include "format/weight_format_mma.cuh"

//: Warps a CTA: one 16-column tile column each across the 128-column band.
#define AG_I8_WF_WARPS 8
#define AG_I8_WF_BAND 128
//: k32 steps a warp's weight ring holds in flight.
#ifndef AG_I8_WF_RING
#define AG_I8_WF_RING 4
#endif
//: The most rows one launch takes: decode and verify rows (the walk's k cut is row-count-free).
#define AG_I8_WF_MAX_ROWS 64

static_assert(AG_I8_WF_BAND == AG_HAD_R128_BLOCK, "a band is one output rotation block");

//: uint32 words a lane loads per k32 step (two tiles).
template <class P>
__host__ __device__ constexpr int ag_i8_wf_lane_words()
{
    return (2 * P::kTileWords + 31) / 32;
}

//: Words of one k32 step's activation record at NT n8 tiles: the B fragments, then 8 NT scales.
__host__ __device__ constexpr int ag_i8_wf_step_words(int nt) { return nt * 64 + 8 * nt; }

template <class P, int NT>
struct AgI8WfSmem {
    static constexpr int kStep = ag_i8_wf_step_words(NT);
    //: Two 128-point blocks of activation (four k32 steps each), double-buffered.
    static constexpr int kAct = 2 * 4 * kStep;
    //: The finished rows, aliased over the activation once the mainloop ends.
    static constexpr int kFin = 8 * NT * AG_I8_WF_BAND;
    static constexpr int kMain = kAct > kFin ? kAct : kFin;
    static constexpr int kSlot = 32 * ag_i8_wf_lane_words<P>();
    static constexpr int kTable = (P::kTableBytes + 3) / 4;
};

//: The epilogue of one finished row's 128 columns (lane holds columns 4 lane .. +3): the output
//: rotation, then the per-column scale, rounded once at the store.
template <class P>
__device__ __forceinline__ void ag_i8_wf_finish(float4 v, const typename P::Planes& pl, void* C,
                                                size_t at, int n0, int lane, int out_dtype)
{
    const __half* os = arbi::wf::out_scale<P>(pl);
    float s[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (os != nullptr) {
        const uint2 w = *(const uint2*)(os + n0 + 4 * lane);
        const __half2 s0 = *reinterpret_cast<const __half2*>(&w.x);
        const __half2 s1 = *reinterpret_cast<const __half2*>(&w.y);
        s[0] = __low2float(s0);
        s[1] = __high2float(s0);
        s[2] = __low2float(s1);
        s[3] = __high2float(s1);
    }
    if (arbi::wf::out_rotates<P>(pl)) {
        ag_had_r128_warp(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= AG_HAD_R128_RSCALE;
    }
    v.x *= s[0];
    v.y *= s[1];
    v.z *= s[2];
    v.w *= s[3];
    ag_store4(C, at + 4 * lane, v, out_dtype);
}

//: Stage one 128-point block of the row group's activation: every row of `8 NT` (zeros past
//: `mrows`), rotated when the policy rotates its input, quantised per 32 k into `buf`'s four steps.
template <class P, int NT>
__device__ __forceinline__ void ag_i8_wf_stage(const typename P::Planes& pl, const void* A,
                                               int lda, int in_dtype, int row0, int mrows, int kb,
                                               uint32_t* buf, int warp, int lane)
{
    constexpr int kSW = ag_i8_wf_step_words(NT);
    const int gi = lane >> 3;  // the group of 32 within the block
    const int j = lane & 7;    // this lane's four values within the group
    uint32_t* st = buf + gi * kSW;
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int r = warp + AG_I8_WF_WARPS * i;  // the CTA row, 0 .. 8 NT
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row0 + r < mrows) x = ag_load_a4(A, (size_t)(row0 + r) * lda + kb + 4 * lane, in_dtype);
        if (arbi::wf::in_rotates<P>(pl)) {
            ag_had_r128_warp(x, lane);
            x.x *= AG_HAD_R128_RSCALE;
            x.y *= AG_HAD_R128_RSCALE;
            x.z *= AG_HAD_R128_RSCALE;
            x.w *= AG_HAD_R128_RSCALE;
        }
        const float amax = arbi::wf::i8_group_amax8(x);
        uint32_t* hi = st + (r >> 3) * 64;
        const float s =
            arbi::wf::i8_stage_lane4<arbi::wf::I8ActMode::kBlock32>(x, amax, j, r & 7, hi);
        if (j == 0) reinterpret_cast<float*>(st + NT * 64)[r] = s;
    }
}

template <class P>
__host__ __device__ constexpr bool wf_is_nmajor()
{
    if constexpr (requires { P::kNMajor; })
        return P::kNMajor;
    else
        return true;
}

//: One CTA: band `blockIdx.x / groups`, row group `blockIdx.x % groups`, k slice `blockIdx.y`.
//: With more than one slice, each writes its rows to `partial[slice]` and arrives on
//: `ctr[blockIdx.x]`; the last arrival sums them in slice order and runs the epilogue.
template <class P, int NT>
__global__ __launch_bounds__(32 * AG_I8_WF_WARPS) void ag_i8_wf_kernel(
    const typename P::Planes pl, const void* __restrict__ A, void* __restrict__ C,
    float* __restrict__ partial, int* __restrict__ ctr, int size_k, int size_n, int kc, int splits,
    int mrows, int lda, int ldc, int in_dtype, int out_dtype, int groups)
{
    static_assert(P::kOperand == arbi::wf::Operand::kInt8 && arbi::wf::WeightFormat<P>
                      && arbi::wf::AddressedFormat<P>,
                  "the int8 walk takes an addressed int8 weight-format policy");
    static_assert(P::kGroupK == 0 || P::kGroupK % 32 == 0, "a scale group is whole k32 steps");
    using S = AgI8WfSmem<P, NT>;
    constexpr int kSW = S::kStep;
    constexpr int kL = ag_i8_wf_lane_words<P>();
    constexpr int kRun = 2 * P::kTileWords;
    constexpr int kR = AG_I8_WF_RING;
    __shared__ __align__(16) uint32_t sm_main[S::kMain];
    __shared__ __align__(16) uint32_t sm_slot[AG_I8_WF_WARPS][S::kSlot];
    __shared__ __align__(16) uint32_t sm_table[S::kTable > 0 ? S::kTable : 1];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx = (int)blockIdx.x / groups;
    const int bz = (int)blockIdx.x - bx * groups;
    const int by = (int)blockIdx.y;
    const int n0 = bx * AG_I8_WF_BAND;
    const int row0 = bz * 8 * NT;
    const int k0 = by * kc;
    const int k1 = min(k0 + kc, size_k);
    const int nst = (k1 - k0) / 32;
    const int nt = n0 / 16 + warp;
    const int col0 = n0 + warp * 16 + (lane >> 2);
    const bool stream = groups == 1;

    arbi::wf::load_table<P>(sm_table, pl, tid, 32 * AG_I8_WF_WARPS);

    // The weight ring: step s's two tiles (contiguous when N-major, strided when K-major).
    uint32_t wr[kR][kL];
    auto load = [&](int s, int slot) {
        if constexpr (wf_is_nmajor<P>()) {
            const uint32_t* p = P::tile(pl, nt, (k0 >> 4) + 2 * s);
            #pragma unroll
            for (int l = 0; l < kL; ++l) {
                const int i = lane + 32 * l;
                if (kRun % 32 == 0 || i < kRun) wr[slot][l] = stream ? __ldcs(p + i) : __ldg(p + i);
            }
        } else {
            const uint32_t* p0 = P::tile(pl, nt, (k0 >> 4) + 2 * s);
            const uint32_t* p1 = P::tile(pl, nt, (k0 >> 4) + 2 * s + 1);
            #pragma unroll
            for (int l = 0; l < kL; ++l) {
                const int i = lane + 32 * l;
                if (kRun % 32 == 0 || i < kRun) {
                    const uint32_t* src =
                        (i < P::kTileWords) ? (p0 + i) : (p1 + (i - P::kTileWords));
                    wr[slot][l] = stream ? __ldcs(src) : __ldg(src);
                }
            }
        }
    };
    #pragma unroll
    for (int s = 0; s < kR; ++s)
        if (s < nst) load(s, s);

    ag_i8_wf_stage<P, NT>(pl, A, lda, in_dtype, row0, mrows, k0, sm_main, warp, lane);
    __syncthreads();  // the table and the first block

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    uint32_t* const slot = sm_slot[warp];
    const void* table = S::kTable > 0 ? (const void*)sm_table : nullptr;
    const int nblk = nst / 4;
    for (int b = 0; b < nblk; ++b) {
        const uint32_t* blk = sm_main + (b & 1) * 4 * kSW;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = 4 * b + i;
            const int ri = s % kR;
            #pragma unroll
            for (int l = 0; l < kL; ++l) {
                const int w = lane + 32 * l;
                if (kRun % 32 == 0 || w < kRun) slot[w] = wr[ri][l];
            }
            __syncwarp();
            if (s + kR < nst) load(s + kR, ri);
            uint32_t v0[2], v1[2], a[4];
            arbi::wf::decode_lane<P>(lane, [&](int j) { return slot[j]; }, table, v0);
            arbi::wf::decode_lane<P>(lane, [&](int j) { return slot[P::kTileWords + j]; }, table,
                                     v1);
            __syncwarp();
            arbi::wf::a_frag_k32(v0, v1, a);
            float ws0 = 1.0f, ws1 = 1.0f;
            if constexpr (P::kGroupK > 0) {
                const int g = (k0 + 32 * s) / P::kGroupK;
                ws0 = P::group_scale(pl, col0, g);
                ws1 = P::group_scale(pl, col0 + 8, g);
            }
            const uint32_t* st = blk + i * kSW;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint2 bw = ((const uint2*)(st + t * 64))[lane];
                int32_t tv[4];
                arbi::wf::i8_mma_group<arbi::wf::I8ActMode::kBlock32>(tv, a, bw);
                const float2 sc = ((const float2*)(st + NT * 64 + 8 * t))[lane & 3];
                acc[t][0] = arbi::wf::i8_fold(acc[t][0], tv[0], sc.x, ws0);
                acc[t][1] = arbi::wf::i8_fold(acc[t][1], tv[1], sc.y, ws0);
                acc[t][2] = arbi::wf::i8_fold(acc[t][2], tv[2], sc.x, ws1);
                acc[t][3] = arbi::wf::i8_fold(acc[t][3], tv[3], sc.y, ws1);
            }
        }
        if (b + 1 < nblk)
            ag_i8_wf_stage<P, NT>(pl, A, lda, in_dtype, row0, mrows, k0 + 128 * (b + 1),
                                  sm_main + ((b + 1) & 1) * 4 * kSW, warp, lane);
        __syncthreads();
    }

    // The accumulator: register j of n8 tile t holds column `warp*16 + lane/4 + 8*(j/2)` and
    // CTA row `8*t + 2*(lane%4) + (j%2)`.
    float* fin = reinterpret_cast<float*>(sm_main);
    {
        const int cb = warp * 16 + (lane >> 2);
        const int rb = 2 * (lane & 3);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                fin[(8 * t + rb + (j & 1)) * AG_I8_WF_BAND + cb + 8 * (j >> 1)] = acc[t][j];
    }
    __syncthreads();
    const int rows_here = min(8 * NT, mrows - row0);
    if (splits == 1) {
        for (int r = warp; r < rows_here; r += AG_I8_WF_WARPS) {
            const float4 v = ((const float4*)(fin + r * AG_I8_WF_BAND))[lane];
            ag_i8_wf_finish<P>(v, pl, C, (size_t)(row0 + r) * ldc + n0, n0, lane, out_dtype);
        }
        return;
    }
    for (int r = warp; r < rows_here; r += AG_I8_WF_WARPS)
        __stcg((float4*)(partial + ((size_t)by * mrows + row0 + r) * size_n + n0) + lane,
               ((const float4*)(fin + r * AG_I8_WF_BAND))[lane]);

    // THE LAST SLICE TO ARRIVE FINISHES THE BAND'S ROWS, summing every slice in index order.
    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
        int* c = ctr + blockIdx.x;
        const int last = (ag_split_arrive(c) == splits - 1);
        is_last = last;
        if (last) __stcg(c, 0);
    }
    __syncthreads();
    if (!is_last) return;
    for (int r = warp; r < rows_here; r += AG_I8_WF_WARPS) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < splits; ++s) {
            const float4 p = __ldcg(
                (const float4*)(partial + ((size_t)s * mrows + row0 + r) * size_n + n0) + lane);
            v.x += p.x;
            v.y += p.y;
            v.z += p.z;
            v.w += p.w;
        }
        ag_i8_wf_finish<P>(v, pl, C, (size_t)(row0 + r) * ldc + n0, n0, lane, out_dtype);
    }
}
