// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE GROUPED (MIXTURE-OF-EXPERTS) LAUNCHER: the served dense mainloop, run over
// a table of expert segments instead of one weight.
//
// WHAT IS GROUPED AND WHAT IS NOT. The activation side is one padded buffer for
// the whole routed step: every expert's rows sit contiguously, each expert's run
// padded up to the TILE_M of the launch that serves it, so an m-tile never
// straddles two experts. Experts are split by row count into tile classes, one
// launch per class: a short expert takes a short tile instead of padding to a
// tall one, and a tall expert decodes its weight once per tall tile
// (`arbi_serve/weight_quant/int8/int8_moe.py` builds that layout on the device
// and preps it with `a_prep_moe_*`). A, its scale table and C are therefore
// ordinary dense operands whose rows happen to be grouped; only B and svh move
// per tile, and they are read through the expert's entry in a device pointer
// table. `tile_expert[m-tile]` names the expert and `tile_row0` where its rows
// start (a multiple of 16, the fragment layout's row block), and an m-tile past the step's
// last real one names none (a value outside [0, n_experts)) and exits before
// it touches anything -- which is what lets the grid be sized from the
// launch-static bound on m-tiles rather than from a count only the device holds.
//
// THE MAINLOOP IS THE DENSE ONE, UNCHANGED, and that is the point: every
// numerics and speed receipt the dense leg carries holds tile for tile. The
// body takes the tile's (block_m, block_n) as two trailing arguments that every
// other caller leaves at their -1 default; the rasterisation it would otherwise
// do has no rectangle to rasterise here.
//
// TWO PROJECTIONS PER LAUNCH (`gridDim.z`). A gated expert's gate and up read
// the same tokens through different `suh`, so their A fragments differ, but
// they share every dimension and run as one grid: one launch, one tail.
//
// THE LADDER IS REUSED, NOT RESTATED. The codebook and width dispatch below are
// the dense `LAUNCHC -> LAUNCHB` chain verbatim; only its leaf
// (`LAUNCH1`) is swapped for the grouped launch while the MoE cases expand, so a
// MoE shape id names exactly the geometry, accumulator form and served
// narrowing the same dense id names.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names these
// in cut order and every one of them is compiled once per exl3 width.
#pragma once
#include "arbi_i8_mainloop.cuh"

#define EXL3_I8_MOE_MAX_PROJ 2

struct I8MoeSeg
{
    const int8_t* A[EXL3_I8_MOE_MAX_PROJ];
    const float* a_scale[EXL3_I8_MOE_MAX_PROJ];
    OutC C[EXL3_I8_MOE_MAX_PROJ];
    //: per-expert trellis / svh device pointer tables, one per projection
    const int64_t* B_ptrs[EXL3_I8_MOE_MAX_PROJ];
    const int64_t* svh_ptrs[EXL3_I8_MOE_MAX_PROJ];
    //: [mt_max] expert owning each m-tile of this launch, and the m-tile's
    //: first row in the padded layout; an owner outside [0, n_experts) marks
    //: an m-tile past the step's last real one
    const int* tile_expert;
    const int* tile_row0;
    int n_experts;
    int mt_max;
    //: SPLIT operands: the byte offset of each A's lo plane past its hi plane
    //: (rows * K, the same for every projection of one launch); 0 = one plane.
    size_t a_lo;
    //: THE BALANCED WALK'S CONSTANTS (`arbi_i8_moe_walk`), named and read as
    //: `I8OneSeg`'s are (`arbi_i8_walk_tile`): m-tiles per raster band (0: the
    //: column walk), items per band, the launch's items (m-tile bound x n-tiles
    //: x projections), the projections as the walk's fastest axis (`splits`)
    //: and the reciprocals of the divisors.
    int band;
    int per_band;
    int items;
    int splits;
    float inv_splits;
    float inv_per_band;
    float inv_band;
    float inv_ntiles;
    //: the caller's walk (host side): -1 the planner's rule, 0 the column walk,
    //: 1 the balanced walk (a measurement or a test; both compute the same bits)
    int walk = -1;
};

//: ``q, r = divmod(x, d)`` for 0 <= x < 2^22, d >= 1, with ``inv`` ~ 1/d in fp32:
//: the product is within one of the quotient there, so one correction step
//: each way makes it exact. No integer divide (a subroutine call) is emitted.
__device__ __forceinline__ void arbi_i8_walk_divmod(int x, int d, float inv, int& q, int& r)
{
    q = __float2int_rz(__int2float_rn(x) * inv);
    r = x - q * d;
    if (r < 0) { --q; r += d; }
    else if (r >= d) { ++q; r -= d; }
}

#include "arbi_i8_moe_tma_sm120.cuh"

static inline int arbi_i8_device_cc_major()
{
    static thread_local int dev_cached = -1;
    static thread_local int major_cached = 0;
    int dev = 0;
    AT_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev != dev_cached)
    {
        AT_CUDA_CHECK(
            cudaDeviceGetAttribute(&major_cached, cudaDevAttrComputeCapabilityMajor, dev));
        dev_cached = dev;
    }
    return major_cached;
}

//: THE BALANCED WALK'S ITEM -> TILE, shared by the one-expert and the grouped
//: launches: item `w` of `seg.items` is slice / projection `z` (fastest) of
//: tile `u`, numbered in raster bands of `seg.band` m-tiles, m fastest inside
//: a band (`m_tiles` m-tiles in all). `b0` is the tile's band's first m-tile.
//: `Z`: the launch has the fastest axis (a walk without one carries no code for it).
template <bool Z, class SEG>
__device__ __forceinline__ void arbi_i8_walk_tile(const SEG& seg, int w, int m_tiles, int& u,
                                                  int& z, int& mt, int& nt, int& b0)
{
    z = 0;
    if (Z) arbi_i8_walk_divmod(w, seg.splits, seg.inv_splits, u, z);
    else u = w;
    int b, in, r;
    arbi_i8_walk_divmod(u, seg.per_band, seg.inv_per_band, b, in);
    b0 = b * seg.band;
    const int bh = min(seg.band, m_tiles - b0);
    arbi_i8_walk_divmod(in, bh, bh == seg.band ? seg.inv_band : __frcp_rn((float) bh), nt, r);
    mt = b0 + r;
}

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, bool DBUF = false, bool FOLD_HAD = false,
          bool FOLD_F32 = false, bool GROUP_SCALE = false, int GROUP_W = 128,
          int ACC_MODE = 1, int ILV = 0, int WGROUP_W = 0, bool WU8 = false,
          bool WMIN = false, bool WIFOLD = false, bool WMIN2 = false,
          int MIN2_MODE = 0, bool WSIGNED = false, int WD_W = 0,
          int MIN2_ZUP = 0, int MINBLK = 1, bool STREAM_K = false,
          bool WMIN2_U8 = false, int BAHEAD = 0, bool WARPSPEC = false, int WQB = 8,
          int EPI = 0, int FOLDV = 0, bool MIN2_TAIL = false, bool SPLIT = false,
          int WALK = 0>
__device__ __forceinline__ void arbi_i8_moe_body(const I8MoeSeg seg, int M, int K, int N, int ldc, int nt_full,
                        float w_scale, int a_ld)
{
    static_assert(!STREAM_K, "the grouped launch is data-parallel: its tiles are the segments");
    // n-tile fastest: an expert's m-tile is read by its N/TILE_N column CTAs
    // back to back, and the expert's next m-tile follows them, so both the A
    // tile and the expert's B column slice are re-read from L2 rather than DRAM.
    //
    // THE GRID IS ONE RESIDENT WAVE and each CTA strides over m-tiles: the
    // table's capacity is a launch-static bound, usually several times the
    // step's real m-tiles (and every tile class launches whether or not any
    // expert landed in it), so a grid sized to the capacity would spend whole
    // waves scheduling CTAs that only find an empty entry. The tables list the
    // real m-tiles first and mark every entry after them empty, so the first
    // empty entry a CTA meets ends its walk.
    //
    // THE BALANCED WALK (`WALK` 1, `arbi_i8_moe_walk`): the one-expert launch's
    // (`arbi_i8_one_kernel_mb`) over (projection, m-tile, n-tile) items,
    // projection fastest, in raster bands of m-tiles, every CTA taking every
    // gridDim.x-th item: no CTA holds more than one tile beyond any other, where
    // the column walk leaves a part-wave of CTAs walking whole columns of
    // m-tiles. The m-tile count is a launch-static bound (the real ones are a
    // prefix only the device knows), so an item past the real m-tiles is
    // skipped, and a band whose first m-tile is empty ends the walk: every later
    // item lies in a later band. A tile is computed exactly as by the column
    // walk, so the walk moves no bit.
    arbi_pdl_wait();
    const int n_tiles = N / TILE_N;
    if constexpr (WALK == 1)
    {
        // Hole-free linear mt-major walk: every real (mt, z, nt) item sits in a
        // contiguous prefix [0, mt_actual * cols), so the first empty tile_expert[mt]
        // immediately terminates the walk with optimal 1-tile load balance and all
        // n_tiles * n_proj CTAs of the same m-tile co-resident in L2.
        for (int j = 0;; ++j)
        {
            const int w = (int) blockIdx.x + j * (int) gridDim.x;
            if (w >= seg.items) break;
            int mt, rem;
            arbi_i8_walk_divmod(w, seg.per_band, seg.inv_per_band, mt, rem);
            const int e = seg.tile_expert[mt];
            if (e < 0 || e >= seg.n_experts) break;
            int z = 0, nt = rem;
            if (seg.splits > 1) arbi_i8_walk_divmod(rem, n_tiles, seg.inv_ntiles, z, nt);
            const uint32_t* B = (const uint32_t*) seg.B_ptrs[z][e];
            const half* svh = (const half*) seg.svh_ptrs[z][e];
            arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, SPLIT, false, false, false, false, OutC,
                              /*SKIP_PDL_WAIT=*/true>(
                seg.A[z], B, seg.a_scale[z], seg.C[z], svh, M, K, N, ldc, nt_full, w_scale, a_ld,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, seg.tile_row0[mt], nt * TILE_N, seg.a_lo, nullptr, 0, 0, 0, 0, 0,
                j == 0);
            __syncthreads();
        }
        return;
    }
    const int nt = (int) blockIdx.x % n_tiles;
    const int stride = (int) gridDim.x / n_tiles;
    const int z = (int) blockIdx.z;
    bool first_tile = true;
    for (int mt = (int) blockIdx.x / n_tiles; mt < seg.mt_max; mt += stride)
    {
        const int e = seg.tile_expert[mt];
        if (e < 0 || e >= seg.n_experts) break;
        const uint32_t* B = (const uint32_t*) seg.B_ptrs[z][e];
        const half* svh = (const half*) seg.svh_ptrs[z][e];
        arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, SPLIT, false, false, false, false, OutC,
                          /*SKIP_PDL_WAIT=*/true>(
            seg.A[z], B, seg.a_scale[z], seg.C[z], svh, M, K, N, ldc, nt_full, w_scale, a_ld,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, seg.tile_row0[mt], nt * TILE_N, seg.a_lo, nullptr, 0, 0, 0, 0, 0,
            first_tile);
        first_tile = false;
        // The body ends in its epilogue's shared-memory staging; the next
        // tile's prologue writes the same bytes.
        __syncthreads();
    }
}

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, bool DBUF = false, bool FOLD_HAD = false,
          bool FOLD_F32 = false, bool GROUP_SCALE = false, int GROUP_W = 128,
          int ACC_MODE = 1, int ILV = 0, int WGROUP_W = 0, bool WU8 = false,
          bool WMIN = false, bool WIFOLD = false, bool WMIN2 = false,
          int MIN2_MODE = 0, bool WSIGNED = false, int WD_W = 0,
          int MIN2_ZUP = 0, int MINBLK = 1, bool STREAM_K = false,
          bool WMIN2_U8 = false, int BAHEAD = 0, bool WARPSPEC = false, int WQB = 8,
          int EPI = 0, int FOLDV = 0, bool MIN2_TAIL = false, bool SPLIT = false,
          int WALK = 0>
__global__ EXL3_I8_LAUNCH_BOUNDS(32 * WARPS_M * WARPS_N, MINBLK)
void arbi_i8_moe_kernel(const I8MoeSeg seg, int M, int K, int N, int ldc, int nt_full,
                        float w_scale, int a_ld)
{
    arbi_i8_moe_body<BITS, CB, TILE_M, TILE_N, TILE_K, WARPS_M, WARPS_N, STAGES, SWIZZLE, NULL_DECODE, SHFL_NB, ELIDE_CLAMP, DBUF, FOLD_HAD, FOLD_F32, GROUP_SCALE, GROUP_W, ACC_MODE, ILV, WGROUP_W, WU8, WMIN, WIFOLD, WMIN2, MIN2_MODE, WSIGNED, WD_W, MIN2_ZUP, MINBLK, STREAM_K, WMIN2_U8, BAHEAD, WARPSPEC, WQB, EPI, FOLDV, MIN2_TAIL, SPLIT, WALK>(seg, M, K, N, ldc, nt_full, w_scale, a_ld);
    arbi_pdl_release();
}

//: The same launch with a residency floor in its bounds (`MINBLK` CTAs per SM), for the
//: split operands' 64-row tile, whose two int32 banks otherwise leave one CTA per SM.
//: A separate symbol because the floor is part of the attribute (`EXL3_I8_LAUNCH_BOUNDS`).
template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, bool DBUF = false, bool FOLD_HAD = false,
          bool FOLD_F32 = false, bool GROUP_SCALE = false, int GROUP_W = 128,
          int ACC_MODE = 1, int ILV = 0, int WGROUP_W = 0, bool WU8 = false,
          bool WMIN = false, bool WIFOLD = false, bool WMIN2 = false,
          int MIN2_MODE = 0, bool WSIGNED = false, int WD_W = 0,
          int MIN2_ZUP = 0, int MINBLK = 1, bool STREAM_K = false,
          bool WMIN2_U8 = false, int BAHEAD = 0, bool WARPSPEC = false, int WQB = 8,
          int EPI = 0, int FOLDV = 0, bool MIN2_TAIL = false, bool SPLIT = false,
          int WALK = 0>
__global__ __launch_bounds__(32 * WARPS_M * WARPS_N, MINBLK)
void arbi_i8_moe_kernel_mb(const I8MoeSeg seg, int M, int K, int N, int ldc, int nt_full,
                           float w_scale, int a_ld)
{
    arbi_i8_moe_body<BITS, CB, TILE_M, TILE_N, TILE_K, WARPS_M, WARPS_N, STAGES, SWIZZLE, NULL_DECODE, SHFL_NB, ELIDE_CLAMP, DBUF, FOLD_HAD, FOLD_F32, GROUP_SCALE, GROUP_W, ACC_MODE, ILV, WGROUP_W, WU8, WMIN, WIFOLD, WMIN2, MIN2_MODE, WSIGNED, WD_W, MIN2_ZUP, MINBLK, STREAM_K, WMIN2_U8, BAHEAD, WARPSPEC, WQB, EPI, FOLDV, MIN2_TAIL, SPLIT, WALK>(seg, M, K, N, ldc, nt_full, w_scale, a_ld);
    arbi_pdl_release();
}

//: ONE EXPERT, NO TABLES: a dense linear on the split operands
//: (`int8_split_dense.py`, the vision tower's projections). The layout of a
//: single expert is the identity, so the m-tile walk needs no owner table and
//: the weight no pointer table: tile `mt` starts at row `mt * TILE_M`, and B
//: and svh ride by value. The body is the grouped launch's, argument for
//: argument, with the ranged store (the mainloop's `RANGED`) in place of the
//: fp16 one, so the routed chain's separate combine pass is this launch's
//: epilogue. A separate symbol and a separate descriptor: the grouped kernels'
//: parameters and code do not move.
struct I8OneSeg
{
    const int8_t* A;
    const float* a_scale;
    OutC C;
    const uint32_t* B;
    const half* svh;
    //: [M] the prep's per-row power-of-two range, undone in the store
    const float* row_range;
    //: the caller's own rows and columns inside the padded (M, N)
    int rows;
    int cols;
    //: the byte offset of A's lo plane past its hi plane (M * K)
    size_t a_lo;
    //: THE WALK'S CONSTANTS, set by the launch (host side) so they are read from
    //: the parameter bank and hold no register across the mainloop: m-tiles per
    //: raster band (from the resident CTA count; 0 = the column walk), items
    //: per band (band x n-tiles; the column walk's m-tile stride when band is
    //: 0) and the launch's items (tiles x splits). See `arbi_i8_one_kernel_mb`.
    int band;
    int per_band;
    int items;
    //: float reciprocals of the walk's divisors (splits, per_band, band, and
    //: the n-tile count), so an item maps to its tile with no integer division
    //: in the loop (`arbi_i8_walk_divmod`)
    float inv_splits;
    float inv_per_band;
    float inv_band;
    float inv_ntiles;
    //: SPLIT-K (the launch's `SK` twin): K slices per tile (1: none), the
    //: slices' fp32 partials [tiles][splits][TILE_M * TILE_N] and one ticket
    //: counter per tile, zero between launches (the reducing CTA re-arms it)
    int splits;
    float* sk_part;
    int* sk_tile;
};

template <int BITS, int CB, int TILE_M, int TILE_N, int TILE_K, int WARPS_M, int WARPS_N,
          int STAGES, int SWIZZLE, bool NULL_DECODE = false, bool SHFL_NB = false,
          bool ELIDE_CLAMP = false, bool DBUF = false, bool FOLD_HAD = false,
          bool FOLD_F32 = false, bool GROUP_SCALE = false, int GROUP_W = 128,
          int ACC_MODE = 1, int ILV = 0, int WGROUP_W = 0, bool WU8 = false,
          bool WMIN = false, bool WIFOLD = false, bool WMIN2 = false,
          int MIN2_MODE = 0, bool WSIGNED = false, int WD_W = 0,
          int MIN2_ZUP = 0, int MINBLK = 1, bool STREAM_K = false,
          bool WMIN2_U8 = false, int BAHEAD = 0, bool WARPSPEC = false, int WQB = 8,
          int EPI = 0, int FOLDV = 0, bool MIN2_TAIL = false, bool SPLIT = false,
          int WALK = 0>
__global__ __launch_bounds__(32 * WARPS_M * WARPS_N, MINBLK)
void arbi_i8_one_kernel_mb(const I8OneSeg seg, int M, int K, int N, int ldc, int nt_full,
                           float w_scale, int a_ld)
{
    static_assert(SPLIT && !STREAM_K, "one expert runs the split operands, data-parallel");
    // ONE RESIDENT WAVE WALKING EVERY OUTPUT TILE, BALANCED TO ONE TILE.
    //
    // The grid is at most the card's resident CTAs and each CTA takes every
    // gridDim.x-th tile of the whole (M / TILE_M) x (N / TILE_N) set, so no
    // CTA holds more than one tile beyond any other. The walk this replaced
    // pinned each CTA to one n-tile column and strode over m-tiles: wherever
    // N / TILE_N did not divide the resident count, a part-wave of CTAs walked
    // a whole column of m-tiles after the rest of the card had gone idle
    // (52 columns on 48 SMs ran 4 CTAs alone for half the call).
    //
    // GROUPED RASTER: tiles are numbered in bands of `seg.band` m-tiles, m
    // fastest inside a band, so the CTAs resident at any moment share
    // `band` A row-tiles and grid / band B column slices, both re-read from
    // L2. The host derives `band` from the resident count alone.
    //
    // A tile is computed exactly as before (whole K, same order, same store),
    // so which CTA computes it moves no bit, at any row count.
    //
    // THE SK TWIN walks (tile, slice) items, slice fastest, so a tile's slices
    // run side by side and its partials meet in L2. The slice count is the
    // launch's (`seg.splits`), fixed by the caller's plan and never by the
    // rows, so the K boundaries -- and every bit -- are the same at any M.
    //
    // ONLY THE ITEM INDEX IS LIVE ACROSS THE MAINLOOP. Everything else the walk
    // reads is a launch constant in `seg` (the parameter bank), recomputed into
    // a tile per item, so the walk adds no register to the body it carries.
    //
    // THE COLUMN WALK (`seg.band == 0`): each CTA keeps one n-tile column and
    // strides its m-tiles, so it re-reads one B slice. The launch takes it
    // only where it holds no more tiles per CTA than the balanced walk would
    // (arbi_i8_one_walk), which is where a column-stationary grid is already
    // balanced; the tiles are the same, so the choice moves no bit.
    //
    // NO INTEGER DIVISION IN THE LOOP: a runtime divide is a subroutine call,
    // and a call in the loop that carries the mainloop costs the mainloop
    // registers. Each quotient is a multiply by the launch's reciprocal and one
    // correction (`arbi_i8_walk_divmod`); the loop carries one counter.
    //
    // ONE WALK PER KERNEL (`WALK`: 0 the column walk, 1 the balanced walk, 2
    // the balanced walk over split-K items), so each kernel carries the
    // mainloop at one call site: the column kernel is the previous kernel
    // instruction for instruction (two inlined call sites in one kernel cost
    // the column walk 3% on sm86 at the same schedule).
    constexpr bool SK = WALK == 2;
    const int n_tiles = N / TILE_N;
    if constexpr (WALK == 0)
    {
        {
            const int nt = (int) blockIdx.x % n_tiles;
            const int stride = (int) gridDim.x / n_tiles;
            for (int mt = (int) blockIdx.x / n_tiles; mt * TILE_M < M; mt += stride)
            {
                arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, SPLIT, /*LORA=*/false, /*IDV2=*/false,
                                  /*SPLITK=*/false, /*RANGED=*/true>(
                    seg.A, seg.B, seg.a_scale, seg.C, seg.svh, M, K, N, ldc, nt_full, w_scale,
                    a_ld, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, mt * TILE_M, nt * TILE_N, seg.a_lo, seg.row_range, seg.rows,
                    seg.cols);
                __syncthreads();
            }
        }
    }
    else
    for (int j = 0;; ++j)
    {
        const int w = (int) blockIdx.x + j * (int) gridDim.x;
        if (w >= seg.items) break;
        int u, z, mt, nt, b0;
        arbi_i8_walk_tile<SK>(seg, w, M / TILE_M, u, z, mt, nt, b0);
        arbi_i8_gemm_body<EXL3_I8_BODY_ARGS, SPLIT, /*LORA=*/false, /*IDV2=*/false,
                          /*SPLITK=*/SK, /*RANGED=*/true>(
            seg.A, seg.B, seg.a_scale, seg.C, seg.svh, M, K, N, ldc, nt_full, w_scale, a_ld,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            SK ? reinterpret_cast<int*>(seg.sk_part) : nullptr, SK ? seg.sk_tile : nullptr,
            nullptr, mt * TILE_M, nt * TILE_N, seg.a_lo, seg.row_range, seg.rows, seg.cols,
            z, SK ? seg.splits : 0, u);
        __syncthreads();
    }
}

//: m-tiles per raster band of the one-expert walk for `resident` co-resident
//: CTAs: the integer square root, so the resident set spans about as many A
//: row-tiles as B column slices, the squarest footprint a wave can read.
static inline int arbi_i8_raster_band(int resident)
{
    int b = 1;
    while ((b + 1) * (b + 1) <= resident) ++b;
    return b;
}

//: The balanced raster's constants for `m_tiles` x `n_tiles` tiles on
//: `resident` co-resident CTAs (both launches' `arbi_i8_walk_tile`).
template <class SEG>
static inline void arbi_i8_band_plan(SEG& seg, int m_tiles, int n_tiles, int resident)
{
    seg.band = std::max(1, std::min(arbi_i8_raster_band(resident), m_tiles));
    seg.per_band = seg.band * n_tiles;
    seg.inv_band = 1.0f / (float) seg.band;
    seg.inv_per_band = 1.0f / (float) seg.per_band;
}

//: The one-expert walk for `m_tiles` x `n_tiles` output tiles (x `seg.splits`
//: slices) on `resident` co-resident CTAs: sets the walk's constants in `seg`
//: and returns the grid. The column walk (each CTA one n-tile column, `rows`
//: CTA rows striding the m-tiles) when it needs no more tiles per CTA than the
//: balanced walk -- the most tiles any CTA holds, from the counts alone -- else
//: the balanced grouped raster.
static inline int arbi_i8_one_walk(I8OneSeg& seg, int m_tiles, int n_tiles, int resident)
{
    const int items = m_tiles * n_tiles * seg.splits;
    const int grid = std::max(1, std::min(items, resident));
    TORCH_CHECK(items < (1 << 22), "split dense int8 GEMM: ", items, " tile items exceed the walk's "
                "exact float divmod range (2^22); call it in row chunks");
    seg.items = items;
    seg.inv_splits = 1.0f / (float) seg.splits;
    seg.inv_ntiles = 1.0f / (float) n_tiles;
    if (seg.splits == 1 && n_tiles <= resident)
    {
        const int rows = std::max(1, std::min(m_tiles, resident / n_tiles));
        const int column_max = (m_tiles + rows - 1) / rows;
        const int balanced_max = (items + grid - 1) / grid;
        if (column_max <= balanced_max)
        {
            seg.band = 0;
            seg.per_band = rows;
            // the column walk's item w is CTA (w % grid)'s ((w / grid)-th) tile;
            // items past a column's last m-tile are skipped by the bound below
            seg.items = rows * n_tiles * column_max;
            return rows * n_tiles;
        }
    }
    arbi_i8_band_plan(seg, m_tiles, n_tiles, resident);
    return grid;
}

//: The grouped launch's walk for an m-tile bound of `seg.mt_max` x `n_tiles`
//: n-tiles x `n_proj` projections on `resident` co-resident CTAs: sets the
//: walk's constants in `seg` and returns the grid's x (its z is `n_proj` for
//: the column walk, 1 for the balanced one). The real m-tiles are a prefix of
//: the bound that only the device knows, so the two walks are compared at the
//: bound, by `arbi_i8_one_walk`'s rule: the column walk (today's grid of
//: ceil(resident / columns) CTA rows, each striding m-tiles) when its busiest
//: resident slot holds no more tiles than the balanced walk's, else the
//: balanced raster. Either computes every tile the same way.
static inline int arbi_i8_moe_walk(I8MoeSeg& seg, int n_tiles, int n_proj, int resident)
{
    const int m_tiles = std::max(1, seg.mt_max);
    const int cols = n_tiles * n_proj;
    const int items = m_tiles * cols;
    TORCH_CHECK(items < (1 << 22), "grouped int8 GEMM: ", items, " tile items exceed the walk's "
                "exact float divmod range (2^22); call it in row chunks");
    const int rows = std::max(1, std::min(m_tiles, (resident + cols - 1) / cols));
    const int column_waves = (rows * cols + resident - 1) / resident;
    const int column_max = column_waves * ((m_tiles + rows - 1) / rows);
    const int grid = std::max(1, std::min(items, resident));
    const int balanced_max = (items + grid - 1) / grid;
    seg.splits = n_proj;
    seg.inv_splits = 1.0f / (float) n_proj;
    seg.inv_ntiles = 1.0f / (float) n_tiles;
    seg.items = items;
    if (seg.walk == 0 || (seg.walk < 0 && column_max <= balanced_max))
    {
        seg.band = 0;
        return rows * n_tiles;
    }
    seg.band = 1;
    seg.per_band = cols;
    seg.inv_band = 1.0f;
    seg.inv_per_band = 1.0f / (float) cols;
    return grid;
}

//: The grouped leaf: what `LAUNCH1` is for the dense ladder. It reads the
//: dispatch function's own locals (`seg`, `n_proj`, `M`, ...), exactly as the
//: dense leaf reads its own.
#define EXL3_I8_MOE_LEAF(CBI, BI, TM, TN, TK, WM_, WN_, ST, SW, ND, SH, EC, DB, FD, F32, GS, \
                         GW, BA)                                                             \
    do {                                                                                     \
        TORCH_CHECK((FD) && (F32) && (TN) % 128 == 0,                                         \
                    "grouped int8 GEMM: shape_id ", shape_id, " is not a served-fold "       \
                    "shape; the grouped launch folds svh in fp32 and nothing else");          \
        TORCH_CHECK(!(GS) || (GW) == arbi_i8_group_width(shape_id),                           \
                    "shape_id ", shape_id, " is compiled at group width ", GW,                \
                    " but arbi_i8_group_width says ", arbi_i8_group_width(shape_id));         \
        TORCH_CHECK(!(GS) || K % (GW) == 0, "shape_id ", shape_id, " scales per ", GW,        \
                    " of k, which does not divide K=", K);                                    \
        TORCH_CHECK(tile_m == (TM), "grouped int8 GEMM: the layout was padded to ",           \
                    tile_m, "-row segments but shape_id ", shape_id, " tiles ", TM,           \
                    " rows; an m-tile would straddle two experts");                           \
        TORCH_CHECK(N % (TN) == 0, "grouped int8 GEMM: N=", N, " is not a multiple of "       \
                    "shape_id ", shape_id, "'s TILE_N=", TN);                                 \
        auto _go = [&](auto _sp, auto _one, auto _walk) {                                     \
        constexpr bool _SP = decltype(_sp)::value;                                            \
        constexpr bool _ONE = decltype(_one)::value;                                          \
        constexpr int _WALK = decltype(_walk)::value;                                         \
        if constexpr (is_arbi_trellis_cb(CBI) && !_ONE && !_SP && (TM) == 128 &&              \
                      (TN) == 128 && (TK) == 128 && (WM_) == 1 && (WN_) == 8 && (GS) &&       \
                      (GW) == 128 && (BA) == 2)                                               \
        {                                                                                     \
            if (!probe && arbi_i8_device_cc_major() >= 12)                                    \
            {                                                                                 \
                constexpr int _TMA_R = i8_rate_code(BI);                                      \
                constexpr int _TMA_ST = (_TMA_R <= 8) ? 2 : 3;                                \
                constexpr int _TMA_MINB = (_TMA_R <= 8) ? 2 : 1;                              \
                constexpr int _tma_smem =                                                     \
                    arbi_i8_tma::tma_sm120_smem_bytes<_TMA_R, _TMA_ST>();                     \
                I8MoeSeg _seg = seg;                                                          \
                if (_seg.walk < 0) _seg.walk = 1;                                             \
                if (_seg.walk != 0)                                                           \
                {                                                                             \
                    auto _kt = arbi_i8_tma::arbi_i8_moe_tma_sm120_kernel<_TMA_R, _TMA_ST,     \
                                                                         _TMA_MINB, 1>;       \
                    const int _tw = arbi_i8_moe_set_smem((const void*) _kt, _tma_smem, 256);  \
                    const int _grid = arbi_i8_moe_walk(_seg, N / 128, n_proj, _tw);           \
                    ARBI_PDL_LAUNCH(_kt, dim3((unsigned) _grid, 1, 1), dim3(256u),            \
                                    (size_t) _tma_smem, stream, _seg, M, K, N, ldc, w_scale,  \
                                    a_ld);                                                    \
                    return;                                                                   \
                }                                                                             \
                else                                                                          \
                {                                                                             \
                    auto _kt = arbi_i8_tma::arbi_i8_moe_tma_sm120_kernel<_TMA_R, _TMA_ST,     \
                                                                         _TMA_MINB, 0>;       \
                    const int _tw = arbi_i8_moe_set_smem((const void*) _kt, _tma_smem, 256);  \
                    const int _grid = arbi_i8_moe_walk(_seg, N / 128, n_proj, _tw);           \
                    ARBI_PDL_LAUNCH(_kt, dim3((unsigned) _grid, 1, (unsigned) n_proj),        \
                                    dim3(256u), (size_t) _tma_smem, stream, _seg, M, K, N,    \
                                    ldc, w_scale, a_ld);                                      \
                    return;                                                                   \
                }                                                                             \
            }                                                                                 \
        }                                                                                     \
        constexpr bool _MB = _SP && (TM) >= 64;                                               \
        constexpr int _STAGE_BYTES = (TM * TK) * (_SP ? 2 : 1) +                              \
                                     ((TK / 16) * (TN / 16) * (4 * tile_words<BI, CBI>())) +  \
                                     (((GS) && (BA) == 2) ? (TM) * 4 : 0);                    \
        /* 3-stage cp.async pipeline for ARBI trellis MoE where occupancy is preserved:          */ \
        /* (a) 2 CTAs/SM still fit in 99 KB (shapes 98, 94, and 85 at R<=8), OR                  */ \
        /* (b) 2 CTAs/SM already exceed 99 KB at 2 stages (e.g. shape 111 at R>=9) or 512T CTA.  */ \
        constexpr int _ST = (is_arbi_trellis_cb(CBI) && !_SP &&                               \
                             ((3 * _STAGE_BYTES <= 49152) ||                                  \
                              (2 * (2 * _STAGE_BYTES + 256) > 101376 &&                       \
                               3 * _STAGE_BYTES + 256 <= 98304) ||                            \
                              (32 * (WM_) * (WN_) >= 512 && 3 * _STAGE_BYTES <= 98304)))      \
                                ? 3                                                           \
                                : (ST);                                                       \
        /* two CTAs per SM where the register file allows it at 128 per thread */             \
        constexpr int _MINB = 32 * (WM_) * (WN_) <= 256 ? 2 : 1;                              \
        auto kern = [] {                                                                      \
            if constexpr (_ONE)                                                               \
                return arbi_i8_one_kernel_mb<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, SH, EC, \
                                             DB, FD, F32, GS, GW, BA, 0, 0, false, false,     \
                                             false, false, 0, false, 0, 0, _MINB, false,      \
                                             false, EXL3_I8_BAHEAD, false, 8, EXL3_I8_EPI,    \
                                             EXL3_I8_FOLDV, false, _SP, _WALK>;               \
            else if constexpr (_MB)                                                           \
                return arbi_i8_moe_kernel_mb<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, SH, EC, \
                                             DB, FD, F32, GS, GW, BA, 0, 0, false, false,     \
                                             false, false, 0, false, 0, 0, _MINB, false, false, \
                                             EXL3_I8_BAHEAD, false, 8, EXL3_I8_EPI,           \
                                             EXL3_I8_FOLDV, false, _SP>;                      \
            else                                                                              \
                return arbi_i8_moe_kernel<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, SH, EC,  \
                                          DB, FD, F32, GS, GW, BA, 0, 0, false, false, false, \
                                          false, 0, false, 0, 0, 1, false, false,             \
                                          EXL3_I8_BAHEAD, false, 8, EXL3_I8_EPI,              \
                                          EXL3_I8_FOLDV, false, _SP>;                         \
        }();                                                                                  \
        constexpr int _mainloop = (int) ((size_t) _ST * (TM * TK) * (_SP ? 2 : 1) +            \
                                         (size_t) _ST * ((TK / 16) * (TN / 16) *               \
                                                        (4 * tile_words<BI, CBI>())) +        \
                                         (size_t) gguf_grid_table_bytes(CBI) +                \
                                         (((GS) && (BA) == 2) ? (size_t) _ST * (TM) * 4 : 0)); \
        constexpr int _srow = (TN) + 8;                                                       \
        constexpr int _elt = (F32) ? 4 : 2;                                                   \
        constexpr int _cm = exl3_had128::exl3_had_fold_chunk((TM / WM_) / 16, WM_, _srow,     \
                                                             _elt, _mainloop);                \
        constexpr int _fold = (WM_) * _cm * 16 * _srow * _elt;                                \
        constexpr int smem = _mainloop > _fold ? _mainloop : _fold;                           \
        TORCH_CHECK(smem <= exl3_max_dyn_smem(), "shape_id ", shape_id, " at K=", (BI),      \
                    " needs ", smem, " B of dynamic shared memory; this device allows ",     \
                    exl3_max_dyn_smem());                                                     \
        constexpr int _threads = 32 * (WM_) * (WN_);                                          \
        if (probe)                                                                            \
        {                                                                                     \
            cudaFuncAttributes _fa{};                                                         \
            AT_CUDA_CHECK(cudaFuncGetAttributes(&_fa, (const void*) kern));                    \
            int _blocks = 0;                                                                  \
            AT_CUDA_CHECK(cudaFuncSetAttribute(                                               \
                kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));                    \
            AT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(                       \
                &_blocks, (const void*) kern, _threads, smem));                                \
            g_probe = {(int64_t) (BI), (int64_t) _threads, (int64_t) _fa.numRegs,             \
                       (int64_t) smem, (int64_t) _mainloop, (int64_t) _blocks,                \
                       (int64_t) _fa.localSizeBytes};                                         \
            return;                                                                           \
        }                                                                                     \
        const int _waves = arbi_i8_moe_set_smem((const void*) kern, smem, _threads);          \
        const int _nt = N / (TN);                                                             \
        if constexpr (_ONE)                                                                   \
        {                                                                                     \
            /* at most one resident wave over every tile (the kernel's walk) */              \
            I8OneSeg _one = *one;                                                             \
            if (_WALK != 2) _one.splits = 1;                                                  \
            const int _grid = arbi_i8_one_walk(_one, M / (TM), _nt, _waves);                  \
            dim3 grid((unsigned) _grid, 1, 1);                                                \
            if constexpr (_WALK == 0)                                                         \
            {                                                                                 \
                /* the walk chose the balanced raster: its own kernel, same residency */      \
                if (_one.band != 0)                                                           \
                {                                                                             \
                    auto _kb = arbi_i8_one_kernel_mb<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, \
                                                     SH, EC, DB, FD, F32, GS, GW, BA, 0, 0,   \
                                                     false, false, false, false, 0, false, 0, \
                                                     0, _MINB, false, false, EXL3_I8_BAHEAD,  \
                                                     false, 8, EXL3_I8_EPI, EXL3_I8_FOLDV,    \
                                                     false, _SP, 1>;                          \
                    arbi_i8_moe_set_smem((const void*) _kb, smem, _threads);                  \
                    _kb<<<grid, _threads, smem, stream>>>(_one, M, K, N, ldc, nt_full,        \
                                                          w_scale, a_ld);                     \
                    return;                                                                   \
                }                                                                             \
            }                                                                                 \
            kern<<<grid, _threads, smem, stream>>>(_one, M, K, N, ldc, nt_full, w_scale,      \
                                                   a_ld);                                     \
        }                                                                                     \
        else                                                                                  \
        {                                                                                     \
        /* one resident wave: the column walk across the n_proj planes, or the balanced  */   \
        /* walk over every (projection, tile) item, whichever arbi_i8_moe_walk picks.    */   \
        /* For ARBI trellis MoE, default planned walk (-1) to the hole-free linear       */   \
        /* mt-major balanced walk (1) so gate+up share a_in in L2 and partial waves      */   \
        /* stay 1-tile balanced regardless of the static mt_max bound.                   */   \
        I8MoeSeg _seg = seg;                                                                  \
        if constexpr (is_arbi_trellis_cb(CBI))                                                \
        {                                                                                     \
            if (_seg.walk < 0) _seg.walk = 1;                                                 \
        }                                                                                     \
        const int _grid = arbi_i8_moe_walk(_seg, _nt, n_proj, _waves);                        \
        if (_seg.band != 0)                                                                   \
        {                                                                                     \
            auto _kb = [] {                                                                   \
                if constexpr (_MB)                                                            \
                    return arbi_i8_moe_kernel_mb<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, SH, \
                                                 EC, DB, FD, F32, GS, GW, BA, 0, 0, false,     \
                                                 false, false, false, 0, false, 0, 0, _MINB,   \
                                                 false, false, EXL3_I8_BAHEAD, false, 8,       \
                                                 EXL3_I8_EPI, EXL3_I8_FOLDV, false, _SP, 1>;   \
                else                                                                          \
                    return arbi_i8_moe_kernel<BI, CBI, TM, TN, TK, WM_, WN_, _ST, SW, ND, SH, EC, \
                                              DB, FD, F32, GS, GW, BA, 0, 0, false, false,    \
                                              false, false, 0, false, 0, 0, 1, false, false,  \
                                              EXL3_I8_BAHEAD, false, 8, EXL3_I8_EPI,          \
                                              EXL3_I8_FOLDV, false, _SP, 1>;                  \
            }();                                                                              \
            arbi_i8_moe_set_smem((const void*) _kb, smem, _threads);                          \
            ARBI_PDL_LAUNCH(_kb, dim3((unsigned) _grid, 1, 1), dim3((unsigned) _threads),     \
                            (size_t) smem, stream, _seg, M, K, N, ldc, nt_full, w_scale,      \
                            a_ld);                                                            \
            return;                                                                           \
        }                                                                                     \
        dim3 grid((unsigned) _grid, 1, (unsigned) n_proj);                                    \
        ARBI_PDL_LAUNCH(kern, grid, dim3((unsigned) _threads), (size_t) smem, stream, _seg,   \
                        M, K, N, ldc, nt_full, w_scale, a_ld);                                \
        }                                                                                     \
        };                                                                                    \
        constexpr bool _SPLIT_OK = (BA) == 1 &&                                               \
                                   ((CBI) == EXL3_I8_CB_MCG || (CBI) == EXL3_I8_CB_MUL1);     \
        constexpr bool _ONE_OK = _SPLIT_OK && (TM) >= 64;                                     \
        if (one != nullptr)                                                                   \
        {                                                                                     \
            TORCH_CHECK(_ONE_OK, "split dense int8 GEMM: shape_id ", shape_id, " has no "     \
                        "one-expert form (the split operands' two-bank tiles of 64+ rows)");  \
            if (one->splits > 1)                                                              \
                _go(std::integral_constant<bool, _ONE_OK>{},                                  \
                    std::integral_constant<bool, _ONE_OK>{},                                  \
                    std::integral_constant<int, _ONE_OK ? 2 : 0>{});                          \
            else                                                                              \
                _go(std::integral_constant<bool, _ONE_OK>{},                                  \
                    std::integral_constant<bool, _ONE_OK>{}, std::integral_constant<int, 0>{});\
        }                                                                                     \
        else if (seg.a_lo)                                                                    \
        {                                                                                     \
            TORCH_CHECK(_SPLIT_OK, "grouped int8 GEMM: shape_id ", shape_id, " has no split " \
                        "operand form (the two-bank drain on a trellis codebook only)");      \
            _go(std::integral_constant<bool, _SPLIT_OK>{}, std::false_type{},                 \
                std::integral_constant<int, 0>{});                                            \
        }                                                                                     \
        else _go(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});     \
    } while (0)

//: `cudaFuncSetAttribute` once per kernel, not per call, and the kernel's
//: resident CTAs on the whole card (SMs x blocks per SM at this smem), which
//: sizes the grid. Keyed by the kernel's address, unique per instantiation.
static inline int arbi_i8_moe_set_smem(const void* kern, int smem, int threads)
{
    static thread_local const void* last_kern[16] = {};
    static thread_local int last_smem[16] = {};
    static thread_local int last_waves[16] = {};
    const int slot = (int) (((uintptr_t) kern >> 4) & 15);
    if (last_kern[slot] == kern && last_smem[slot] == smem) return last_waves[slot];
    AT_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int blocks = 0;
    AT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, threads, smem));
    last_kern[slot] = kern;
    last_smem[slot] = smem;
    last_waves[slot] = std::max(1, blocks) * exl3_sm_count();
    return last_waves[slot];
}

//: `rate` is the RATE CODE 2K (2..16 even for the whole rates, 3 / 5 / 7 for K = 1.5 / 2.5 / 3.5):
//: the one spelling of a trellis rate every layer above the cells uses. The hub maps it to a cell.
#define EXL3_I8_MOE_DISPATCH_PARAMS                                                          \
    int64_t shape_id, int rate, int cb, bool probe, const I8MoeSeg& seg, int n_proj,         \
        int tile_m, int M, int K, int N, int ldc, int nt_full, float w_scale, int a_ld,       \
        cudaStream_t stream, const I8OneSeg* one

#define EXL3_I8_MOE_DISPATCH_ARGS                                                            \
    shape_id, rate, cb, probe, seg, n_proj, tile_m, M, K, N, ldc, nt_full, w_scale, a_ld,    \
        stream, one

//: The MoE ladder: the dense ids whose geometry the grouped launch serves. Every
//: one is a group-scale (per-128) arm with the served fp32 fold; they differ in
//: TILE_M, which is what the route chooses by rows per expert.
//:   98  16-row  (verify-narrow grouped)        94  32-row (verify grouped)
//:   85  64-row  (1x8 warps, two banks)         118 32-row single-bank walk
//:   111 128-row single-bank walk (the dense prefill default)
//: `int8_moe.MOE_INT8_SHAPES` is the Python statement of this list, and the
//: served plan carries it, so a served build compiles these ids.
#if defined(EXL3_I8_TU_HUB)

#if EXL3_I8_SV_WIDTH(1)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k1(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(2)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k2(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(3)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k3(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(4)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k4(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(5)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k5(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(6)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k6(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(7)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k7(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_WIDTH(8)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_k8(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_HALF(3)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_h3(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_HALF(5)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_h5(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_HALF(7)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_h7(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_ARBI(6)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_arbi_r6(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_ARBI(7)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_arbi_r7(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_ARBI(8)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_arbi_r8(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_ARBI(9)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_arbi_r9(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif
#if EXL3_I8_SV_ARBI(10)
EXL3_I8_TU_LINK void arbi_i8_moe_dispatch_arbi_r10(EXL3_I8_MOE_DISPATCH_PARAMS);
#endif

static void arbi_i8_moe_dispatch(EXL3_I8_MOE_DISPATCH_PARAMS)
{
    if (is_arbi_trellis_cb(cb))
    {
        switch (rate)
        {
#if EXL3_I8_SV_ARBI(6)
            case 6: arbi_i8_moe_dispatch_arbi_r6(EXL3_I8_MOE_DISPATCH_ARGS); return;
#endif
#if EXL3_I8_SV_ARBI(7)
            case 7: arbi_i8_moe_dispatch_arbi_r7(EXL3_I8_MOE_DISPATCH_ARGS); return;
#endif
#if EXL3_I8_SV_ARBI(8)
            case 8: arbi_i8_moe_dispatch_arbi_r8(EXL3_I8_MOE_DISPATCH_ARGS); return;
#endif
#if EXL3_I8_SV_ARBI(9)
            case 9: arbi_i8_moe_dispatch_arbi_r9(EXL3_I8_MOE_DISPATCH_ARGS); return;
#endif
#if EXL3_I8_SV_ARBI(10)
            case 10: arbi_i8_moe_dispatch_arbi_r10(EXL3_I8_MOE_DISPATCH_ARGS); return;
#endif
            default:
                TORCH_CHECK(false, "grouped int8 GEMM: no ARBI trellis cell for R=", rate,
                            " cb=", cb, ", or this served build does not carry it");
        }
    }
    TORCH_CHECK(rate % 2 == 0 || cb == EXL3_I8_CB_MUL1,
                "grouped int8 GEMM: the half-integer rates exist in the mul1 codebook only; got "
                "rate code ", rate, " cb=", cb);
    switch (rate)
    {
#if EXL3_I8_SV_WIDTH(1)
        case 2: arbi_i8_moe_dispatch_k1(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(2)
        case 4: arbi_i8_moe_dispatch_k2(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(3)
        case 6: arbi_i8_moe_dispatch_k3(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(4)
        case 8: arbi_i8_moe_dispatch_k4(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(5)
        case 10: arbi_i8_moe_dispatch_k5(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(6)
        case 12: arbi_i8_moe_dispatch_k6(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(7)
        case 14: arbi_i8_moe_dispatch_k7(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_WIDTH(8)
        case 16: arbi_i8_moe_dispatch_k8(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_HALF(3)
        case 3: arbi_i8_moe_dispatch_h3(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_HALF(5)
        case 5: arbi_i8_moe_dispatch_h5(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
#if EXL3_I8_SV_HALF(7)
        case 7: arbi_i8_moe_dispatch_h7(EXL3_I8_MOE_DISPATCH_ARGS); break;
#endif
        default:
            TORCH_CHECK(false, "grouped int8 GEMM: no cell for rate code ", rate, " (2K: 2..16 even, "
                        "or 3, 5, 7 for the half rates 1.5, 2.5, 3.5), or this served build does not "
                        "carry it");
    }
}

#elif !defined(EXL3_I8_TU_LORA) && !(defined(EXL3_I8_TU_PART) && EXL3_I8_TU_PART == 1)
/* a cell, or the whole unit at once; a LoRA unit has no MoE arm, and a cut cell's part 0
   carries it: its codebooks are the trellis ones (`EXL3_I8_TU_CB_PART`) */

#if defined(EXL3_I8_TU_ARBI)
#define EXL3_I8_MOE_DISPATCH_NAME EXL3_I8_DISPATCH_CAT(arbi_i8_moe_dispatch_arbi_r, EXL3_I8_TU_ARBI_CELL)
#define EXL3_I8_MOE_DISPATCH_LINKAGE EXL3_I8_TU_LINK
//: An ARBI trellis cell launches the grouped leaf directly for `EXL3_I8_CB_ARBI_W20TB` at
//: `-EXL3_I8_TU_ARBI_CELL` so `i8_rate_code(BITS) == R` and `tile_words == 4 * R`.
#define EXL3_I8_MOE_ARBI_LAUNCH(TM, TN, TK, WM_, WN_, ST, SW, ND, SH, EC, DB, FD, F32, GS, GW, BA) \
    do {                                                                                           \
        TORCH_CHECK(rate == EXL3_I8_TU_ARBI_CELL && cb == EXL3_I8_CB_ARBI_W20TB,                   \
                    "int8 leg: the hub routed R=", rate, " cb=", cb, " into ARBI cell R=",          \
                    EXL3_I8_TU_ARBI_CELL);                                                          \
        EXL3_I8_MOE_LEAF(EXL3_I8_CB_ARBI_W20TB, -EXL3_I8_TU_ARBI_CELL, TM, TN, TK, WM_, WN_, ST,   \
                         SW, ND, SH, EC, DB, FD, F32, GS, GW, BA);                                  \
    } while (0)
#elif defined(EXL3_I8_TU_HALF)
#define EXL3_I8_MOE_DISPATCH_NAME EXL3_I8_DISPATCH_CAT(arbi_i8_moe_dispatch_h, EXL3_I8_TU_HALF_CELL)
#define EXL3_I8_MOE_DISPATCH_LINKAGE EXL3_I8_TU_LINK
//: A half-rate cell launches the grouped leaf directly: mul1, at the negative rate code, which is
//: the half width's template argument (`i8_half_rate`, `arbi_i8_unpack.cuh`). No codebook or width
//: ladder: the cell has exactly one of each.
#define EXL3_I8_MOE_HALF_LAUNCH(TM, TN, TK, WM_, WN_, ST, SW, ND, SH, EC, DB, FD, F32, GS, GW, BA) \
    do {                                                                                     \
        TORCH_CHECK(rate == EXL3_I8_TU_HALF_CELL && cb == EXL3_I8_CB_MUL1,                    \
                    "int8 leg: the hub routed rate code ", rate, " cb=", cb, " into the "      \
                    "half-rate cell ", EXL3_I8_TU_HALF_CELL, " (mul1 only)");                  \
        EXL3_I8_MOE_LEAF(EXL3_I8_CB_MUL1, -EXL3_I8_TU_HALF_CELL, TM, TN, TK, WM_, WN_, ST, SW, \
                         ND, SH, EC, DB, FD, F32, GS, GW, BA);                                 \
    } while (0)
#elif defined(EXL3_I8_TU_CELL)
#define EXL3_I8_MOE_DISPATCH_NAME EXL3_I8_DISPATCH_CAT(arbi_i8_moe_dispatch_k, EXL3_I8_TU_CELL)
#define EXL3_I8_MOE_DISPATCH_LINKAGE EXL3_I8_TU_LINK
//: Whole-rate EXL3 cell (K = 1..8): dispatches MCG (1) and MUL1 (2) directly without needing the
//: dense ladder's `LAUNCHC`.
#define EXL3_I8_MOE_WHOLE_LAUNCH(TM, TN, TK, WM_, WN_, ST, SW, ND, SH, EC, DB, FD, F32, GS, GW, BA) \
    do {                                                                                             \
        TORCH_CHECK(rate == 2 * EXL3_I8_TU_CELL,                                                     \
                    "int8 leg: the hub routed rate code ", rate, " into EXL3 cell K=",               \
                    EXL3_I8_TU_CELL);                                                                \
        switch (cb) {                                                                                \
            case EXL3_I8_CB_MCG:                                                                     \
                EXL3_I8_MOE_LEAF(EXL3_I8_CB_MCG, EXL3_I8_TU_CELL, TM, TN, TK, WM_, WN_, ST, SW, ND, \
                                 SH, EC, DB, FD, F32, GS, GW, BA);                                   \
                break;                                                                               \
            case EXL3_I8_CB_MUL1:                                                                    \
                EXL3_I8_MOE_LEAF(EXL3_I8_CB_MUL1, EXL3_I8_TU_CELL, TM, TN, TK, WM_, WN_, ST, SW,     \
                                 ND, SH, EC, DB, FD, F32, GS, GW, BA);                               \
                break;                                                                               \
            default:                                                                                 \
                TORCH_CHECK(false, "grouped int8 GEMM: unsupported EXL3 codebook ", cb,              \
                            " (expected 1=mcg or 2=mul1)");                                          \
        }                                                                                            \
    } while (0)
#else
#define EXL3_I8_MOE_DISPATCH_NAME arbi_i8_moe_dispatch
#define EXL3_I8_MOE_DISPATCH_LINKAGE static
#endif

#pragma push_macro("LAUNCH1")
#pragma push_macro("LAUNCHC")
#if defined(EXL3_I8_TU_ARBI)
#undef LAUNCHC
#define LAUNCHC EXL3_I8_MOE_ARBI_LAUNCH
#elif defined(EXL3_I8_TU_HALF)
//: a half-rate cell's `LAUNCHC` is the one leaf at its one width and codebook (see above)
#undef LAUNCHC
#define LAUNCHC EXL3_I8_MOE_HALF_LAUNCH
#elif defined(EXL3_I8_TU_CELL)
#undef LAUNCHC
#define LAUNCHC EXL3_I8_MOE_WHOLE_LAUNCH
#endif
#pragma push_macro("EXL3_I8_BAHEAD")
#pragma push_macro("EXL3_I8_EPI")
#pragma push_macro("EXL3_I8_FOLDV")
#undef LAUNCH1
#define LAUNCH1 EXL3_I8_MOE_LEAF
#undef EXL3_I8_BAHEAD
#define EXL3_I8_BAHEAD 0
#undef EXL3_I8_EPI
#define EXL3_I8_EPI 0
#undef EXL3_I8_FOLDV
#define EXL3_I8_FOLDV 0

EXL3_I8_MOE_DISPATCH_LINKAGE void EXL3_I8_MOE_DISPATCH_NAME(EXL3_I8_MOE_DISPATCH_PARAMS)
{
    // the whole-rate ladder below reads the width as `bits` (K); a half-rate cell never does
    [[maybe_unused]] const int bits = rate / 2;
    // Straight to the codebook dispatch with the served fold (fp32-staged svh
    // + output Hadamard) spelled in: the dense `LAUNCHX3` would also
    // instantiate the two measurement folds, which no grouped caller reaches.
    switch (shape_id)
    {
#if EXL3_I8_SV(98)
        case 98: LAUNCHC(16, 128, 128, 1, 8, 2, 8, false, false, true, false, true, true, true, 128, 1); break;
#endif
#if EXL3_I8_SV(94)
#if defined(EXL3_I8_TU_ARBI)
        // ARBI w20lloyd-tb: single-bank MSERIAL (BA=2) stages a_scale in SMEM instead of
        // per-k-tile global loads (3 stages, 37.5 KB SMEM -> 2 CTAs/SM, 0 spills, bit-exact).
        case 94: LAUNCHC(32, 128, 128, 1, 8, 2, 8, false, false, true, false, true, true, true, 128, 2); break;
#else
        case 94: LAUNCHC(32, 128, 128, 1, 8, 2, 8, false, false, true, false, true, true, true, 128, 1); break;
#endif
#endif
#if EXL3_I8_SV(85)
#if defined(EXL3_I8_TU_ARBI)
        // ARBI w20lloyd-tb: 1x4 warps (128T, WNT=2, WMT=4), single-bank MSERIAL (BA=2),
        // 2-stage cp.async (33.5 KB SMEM -> 2 CTAs/SM, 0 spills): halves sA shared loads per MMA
        // and eliminates per-k-tile global a_scale reads (+9.2% gu / +8.4% dn on sm_120,
        // +17.7% gu / +35.5% dn on sm_89, bit-exact).
        case 85: LAUNCHC(64, 128, 128, 1, 4, 2, 8, false, false, true, false, true, true, true, 128, 2); break;
#else
        case 85: LAUNCHC(64, 128, 128, 1, 8, 2, 8, false, false, true, false, true, true, true, 128, 1); break;
#endif
#endif
        // 83: the dense ladder's 128-row two-bank tile (2x8 warps, 64x16 each, the
        // 64-row tile's own warp footprint) -- the split operands' wide-row form
        // for the one-expert launch: twice the warps per SM at one CTA per SM.
#if EXL3_I8_SV(83)
        case 83: LAUNCHC(128, 128, 128, 2, 8, 2, 8, false, false, true, false, true, true, true, 128, 1); break;
#endif
#if EXL3_I8_SV(118)
        case 118: LAUNCHC(32, 128, 128, 1, 4, 2, 8, false, false, true, false, true, true, true, 128, 2); break;
#endif
#if EXL3_I8_SV(111)
#if defined(EXL3_I8_TU_ARBI)
        // ARBI w20lloyd-tb: 1x8 warps (256T, WNT=1, WMT=8) cuts fp accumulators in half (64 vs
        // 128 regs), eliminates register spills, doubles warps/SM (16 vs 8 at R<=8, 8 vs 4 at
        // R>=9), keeps 1x B-decode reuse across all 128 rows, and enables hoisted load_B for all R.
        case 111: LAUNCHC(128, 128, 128, 1, 8, 2, 8, false, false, true, false, true, true, true, 128, 2); break;
#else
        case 111: LAUNCHC(128, 128, 128, 1, 4, 2, 8, false, false, true, false, true, true, true, 128, 2); break;
#endif
#endif
        default:
            TORCH_CHECK(false, "grouped int8 GEMM: shape_id ", shape_id, " is not on the MoE "
                        "ladder (98, 94, 85, 83, 118, 111), or this served build does not carry it");
    }
}

#pragma pop_macro("EXL3_I8_FOLDV")
#pragma pop_macro("EXL3_I8_EPI")
#pragma pop_macro("EXL3_I8_BAHEAD")
#pragma pop_macro("LAUNCH1")
#pragma pop_macro("LAUNCHC")

#endif /* EXL3_I8_TU_HUB */
