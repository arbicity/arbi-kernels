// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE RUNTIME-LoRA EXPAND EPILOGUE, the one device primitive every GEMM route
// that serves an active adapter adds its delta with: the int8 ladder (data-parallel
// and split-K), Stream-K EXL3 and the skinny decode GEMM all include this header,
// so the arithmetic of the delta -- operand rounding, accumulation order within a
// rank chunk, the per-row slot walk -- is written once.
//
// For output row `t` and column `n` of a launch:
//
//     y[t, n] += sum_k xa[t, roff[(n_base + n) >> bn_shift] + k]
//                      * b[(slot[t] - 1) * b_slot + (n_base + n) * rb + k]
//
// over each rank group's live `k` (`rk`, below), for `slot[t] > 0` and a block
// offset `>= 0` (`-1`: no adapter targets that column block). `xa` is bf16: the
// PRODUCER of the GEMM's input writes it in the pass that already reads that input,
// already scaled per row, so the bf16 m16n8k16 MMA takes it as its A operand with no
// conversion. Accumulated in fp32 onto the caller's fp32 value, so the output is
// rounded once.
//
// SELF-CONTAINED ON PURPOSE: CUDA's own headers only. The extensions that include
// it carry their own async-copy and MMA helpers under clashing names and macros,
// so everything here is spelled under `outlora_`.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>

struct OutLora
{
    const __nv_bfloat16* __restrict__ xa;   //: (M, ldx) bf16, row-major
    const __nv_bfloat16* __restrict__ b;    //: (S, n_total, rb) bf16, contiguous
    const int* __restrict__ slot;           //: (M,) 0 = no delta
    const int* __restrict__ roff;           //: per column block, -1 = skip
    long long b_slot;                       //: elements per slot of b
    int ldx, rb, bn_shift, n_base;
    //: PER-SLOT RANK, the loop bound inside the padded `rb`: `rk[(s - 1) * rk_ld + g]`
    //: is slot s's rank (a multiple of 16, 0 = skip) in rank group g, the `rk_seg`
    //: columns of `xa` from `g * rk_seg`. A fixed-capacity bank pads every adapter to
    //: its max rank, and this keeps a rank-16 adapter at rank-16 work. `nullptr`:
    //: one group of `rb` for every slot.
    const int* __restrict__ rk;
    int rk_ld, rk_seg;
};

//: Slot `s`'s live rank in the rank group that starts at `xa` column `off + g`.
__device__ __forceinline__ int outlora_rank(const OutLora& L, int s, int off, int g)
{
    if (L.rk == nullptr) return L.rb;
    return L.rk[(long long) (s - 1) * L.rk_ld + (off + g) / L.rk_seg];
}

//: THIS THREAD'S INDEX IN THE (1-D) CTA, read where the epilogue uses it. The row-staged
//: form is inlined into persistent GEMM loops whose residency is set by their main loop;
//: an index read the compiler may hoist lets every lane-derived offset of the epilogue
//: move to the kernel's prologue, where it stays live across the main loop and spills.
//: An opaque read keeps those offsets inside the epilogue.
__device__ __forceinline__ int outlora_tid()
{
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

//: The width of `L`'s rank groups (`rb` without a per-slot table).
__device__ __forceinline__ int outlora_group(const OutLora& L)
{
    return L.rk == nullptr ? L.rb : L.rk_seg;
}

//: One bf16 m16n8k16 MMA, fp32 accumulate in place.
__device__ __forceinline__ void outlora_mma(float (&d)[4], uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3, uint32_t b0,
                                            uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//: The warp's minimum of `v`; every lane arrives (each caller's contract). Spelled in
//: PTX: the intrinsic, in code the compiler cannot prove converged, carries an
//: out-of-line fallback CALL whose ABI forces the epilogue's live values into
//: callee-saved registers -- in a kernel at its register bound, a spill.
__device__ __forceinline__ unsigned outlora_warp_min(unsigned v)
{
    unsigned r;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ uint32_t outlora_ld32(const __nv_bfloat16* p)
{
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void outlora_cp16(void* smem, const void* gmem, bool valid)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem),
                 "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void outlora_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void outlora_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void outlora_ldsm4(uint32_t (&r)[4], const void* p)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void outlora_ldsm2(uint32_t (&r)[2], const void* p)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(s));
}

// ---------------------------------------------------------------------------
// THE WARP FORM: one 16-row m-tile, operands straight from global memory.
// ---------------------------------------------------------------------------

//: THE WARP'S DELTA FOR ONE 16-ROW M-TILE, added into `v` -- its fp32 values in
//: the m16n8 C layout (`v[nn][h][2r + j]` is row `row0 + grp + 8r`, column
//: `col0 + nn*16 + h*8 + 2*tid + j`). Every lane of the warp must arrive: the
//: slot loop is a warp-wide min.
//:
//: PER-ROW SLOTS. A tile's rows can hold several adapters; it walks the
//: DISTINCT slots among its sixteen rows in ascending order, each pass reading
//: that slot's B and zeroing the A rows of every other slot. With bf16 `xa` an
//: A fragment register is one aligned 32-bit load of a row's pair.
template <int WNT>
__device__ __forceinline__ void outlora_tile(const OutLora& L, float (&v)[WNT][2][4],
                                             int row0, int col0, int M, int lane)
{
    const int grp = lane >> 2, tid = lane & 3;
    const int ra = row0 + grp, rb8 = ra + 8;
    const unsigned sa = ra < M ? (unsigned) L.slot[ra] : 0u;
    const unsigned sb = rb8 < M ? (unsigned) L.slot[rb8] : 0u;
    unsigned prev = 0u;
    const int gw = outlora_group(L);
    while (true)
    {
        unsigned c = min(sa > prev ? sa : 0xffffffffu, sb > prev ? sb : 0xffffffffu);
        c = outlora_warp_min(c);
        if (c == 0xffffffffu) break;
        prev = c;
        const bool ma = sa == c, mb = sb == c;
        const __nv_bfloat16* bs = L.b + (long long) (c - 1) * L.b_slot;
        #pragma unroll
        for (int nn = 0; nn < WNT; ++nn)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int n = L.n_base + col0 + nn * 16 + h * 8;
                const int off = L.roff[n >> L.bn_shift];
                if (off < 0) continue;  // warp-uniform, as n is
                const __nv_bfloat16* brow = bs + (size_t) (n + grp) * L.rb + 2 * tid;
                const __nv_bfloat16* xr = L.xa + (size_t) (ma ? ra : 0) * L.ldx + off + 2 * tid;
                const __nv_bfloat16* xs = L.xa + (size_t) (mb ? rb8 : 0) * L.ldx + off + 2 * tid;
                for (int g = 0; g < L.rb; g += gw)
                    for (int k = g, ke = g + outlora_rank(L, (int) c, off, g); k < ke; k += 16)
                        outlora_mma(v[nn][h], ma ? outlora_ld32(xr + k) : 0u,
                                    mb ? outlora_ld32(xs + k) : 0u,
                                    ma ? outlora_ld32(xr + k + 8) : 0u,
                                    mb ? outlora_ld32(xs + k + 8) : 0u,
                                    outlora_ld32(brow + k), outlora_ld32(brow + k + 8));
            }
    }
}

//: Requests into L2 the live rank of slot `c`'s 16 bank rows from global column `n`
//: (`off`: their block's `xa` offset): one register-free `prefetch` per 128-byte line,
//: lanes 0-15 one row each from the first line, lanes 16-31 from the second.
__device__ __forceinline__ void outlora_prefetch_rows(const OutLora& L, int c, int n, int off,
                                                      int lane)
{
    const __nv_bfloat16* pb = L.b + (long long) (c - 1) * L.b_slot
                              + (size_t) (n + (lane & 15)) * L.rb + 64 * (lane >> 4);
    const int gw = outlora_group(L);
    #pragma unroll 1
    for (int q = 0; q < L.rb; q += gw)
    {
        #pragma unroll 1
        for (int k = q, ke = q + outlora_rank(L, c, off, q) - 64 * (lane >> 4); k < ke; k += 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pb + k));
    }
}

//: THE TRANSPOSED WARP FORM, for a GEMM whose accumulator holds OUTPUT COLUMNS
//: in the MMA's M and ROWS in its N (a skinny decode GEMM: the weight is the A
//: operand). `v[g][4]` is a 16-column x 8-row C tile per row group `g`:
//: `v[g][2r + j]` is column `col0 + grp + 8r`, row `row0 + 8g + 2*tid + j`. The
//: bank's B rows are the A operand and `xa` the B operand, both one aligned 32-bit
//: load per register. The RG row groups share each A fragment, so a bank row is
//: read once per 8*RG output rows and every k-step issues RG independent MMAs.
//: Every lane must arrive; slots walked as in `outlora_tile`, across all groups.
//:
//: Row offsets into `xa` and the 8-row step of the bank are 32-bit. `LEAN`: the caller
//: runs it at a register bound its main loop set (a decode GEMM at the base kernel's
//: residency); the slot's 16-column bank block is first requested into L2
//: (`outlora_prefetch_rows`) so the k-loop's one step of loads at a time hits L2.
//: Otherwise two steps are in flight and need no request.
template <int RG = 1, bool LEAN = false>
__device__ __forceinline__ void outlora_tile_t(const OutLora& L, float (&v)[RG][4], int col0,
                                               int row0, int M, int lane)
{
    const int grp = lane >> 2, tid = lane & 3;
    const int n = L.n_base + col0;
    const int off = L.roff[n >> L.bn_shift];
    if (off < 0) return;  // warp-uniform
    //: the B operand's row is this lane's `grp`; the C rows are `2*tid + j`
    unsigned sx[RG];
    int xo[RG];
    #pragma unroll
    for (int g = 0; g < RG; ++g)
    {
        const int rx = row0 + 8 * g + grp;
        sx[g] = rx < M ? (unsigned) L.slot[rx] : 0u;
        xo[g] = (rx < M ? rx : 0) * L.ldx + off + 2 * tid;
    }
    const int rb8 = 8 * L.rb;
    unsigned prev = 0u;
    const int gw = outlora_group(L);
    while (true)
    {
        unsigned c = 0xffffffffu;
        #pragma unroll
        for (int g = 0; g < RG; ++g) c = min(c, sx[g] > prev ? sx[g] : 0xffffffffu);
        c = outlora_warp_min(c);
        if (c == 0xffffffffu) break;
        prev = c;
        const __nv_bfloat16* bc = L.b + (long long) (c - 1) * L.b_slot + (size_t) n * L.rb;
        if constexpr (LEAN) outlora_prefetch_rows(L, (int) c, n, off, lane);
        const __nv_bfloat16* b0 = bc + (size_t) grp * L.rb + 2 * tid;
        if constexpr (LEAN)
        {
            for (int q = 0; q < L.rb; q += gw)
            {
                #pragma unroll 1
                for (int k = q, ke = q + outlora_rank(L, (int) c, off, q); k < ke; k += 16)
                {
                    const uint32_t a0 = outlora_ld32(b0 + k), a1 = outlora_ld32(b0 + rb8 + k);
                    const uint32_t a2 = outlora_ld32(b0 + k + 8);
                    const uint32_t a3 = outlora_ld32(b0 + rb8 + k + 8);
                    #pragma unroll
                    for (int g = 0; g < RG; ++g)
                    {
                        const bool m = sx[g] == c;
                        const __nv_bfloat16* x = L.xa + xo[g] + k;
                        outlora_mma(v[g], a0, a1, a2, a3, m ? outlora_ld32(x) : 0u,
                                    m ? outlora_ld32(x + 8) : 0u);
                    }
                }
            }
        }
        else
        {
            //: registers to spare: a pointer per row group and the slot test out of the loop,
            //: so each step is its loads and MMAs
            const __nv_bfloat16* b8 = b0 + rb8;
            const __nv_bfloat16* xr[RG];
            bool mx[RG];
            #pragma unroll
            for (int g = 0; g < RG; ++g)
            {
                mx[g] = sx[g] == c;
                xr[g] = L.xa + xo[g];
            }
            for (int q = 0; q < L.rb; q += gw)
            {
                #pragma unroll 2
                for (int k = q, ke = q + outlora_rank(L, (int) c, off, q); k < ke; k += 16)
                {
                    const uint32_t a0 = outlora_ld32(b0 + k), a1 = outlora_ld32(b8 + k);
                    const uint32_t a2 = outlora_ld32(b0 + k + 8), a3 = outlora_ld32(b8 + k + 8);
                    #pragma unroll
                    for (int g = 0; g < RG; ++g)
                        outlora_mma(v[g], a0, a1, a2, a3, mx[g] ? outlora_ld32(xr[g] + k) : 0u,
                                    mx[g] ? outlora_ld32(xr[g] + k + 8) : 0u);
                }
            }
        }
    }
}

//: Row groups of eight that one warp's pass of `outlora_rows_add` covers, for a call
//: that hands at most `ROWS` rows: one group per 8 rows, at most four.
template <int ROWS>
__host__ __device__ constexpr int outlora_rows_rg()
{
    return ROWS <= 8 ? 1 : ROWS <= 16 ? 2 : 4;
}

//: THE ROW-STAGED FORM, for an epilogue that ends ROW-MAJOR: one warp per output
//: row, each lane holding contiguous columns after an output rotation (the skinny
//: decode GEMM, Stream-K EXL3). Such a store cannot take the delta in registers --
//: no lane holds an MMA tile -- so the caller stages its final fp32 values (rotated,
//: scaled, before any residual and before the one rounding) in shared memory, and
//: this adds the delta in place with the transposed tile form: warps take 16-column
//: x 8*RG-row tiles, so each bank row is read once per 8*RG output rows, not once
//: per row. `sY[r * ld + c]` is row `row0 + r`, launch column `n0 + c`, `c < ncols <=
//: MAXCOLS` (a multiple of 16), `r < rows <= MAXROWS`. `MAXROWS` sizes the row groups
//: (`outlora_rows_rg`): a decode tile of 8 rows runs one group, so it neither
//: multiplies 24 zero rows nor holds their registers. Every thread of the CTA must
//: arrive; the first barrier orders the caller's writes of `sY` and the last one
//: its reads. `LEAN`: as for `outlora_tile_t`, for a caller at its main loop's
//: register bound.
//:
//: Returns whether any row carries a delta (CTA-uniform): a tile of slot-0 rows
//: costs one `__syncthreads_or` and leaves `sY` untouched, so its output is the
//: base GEMM's bit for bit.
template <int NWARPS, int MAXROWS = 32, int MAXCOLS = 128, bool LEAN = false>
__device__ __forceinline__ bool outlora_rows_add(const OutLora& L, float* sY, int ld, int row0,
                                                 int rows, int n0, int ncols, int M, int t)
{
    constexpr int RG = outlora_rows_rg<MAXROWS>();
    t = outlora_tid();
    const int rend = min(M, row0 + rows);
    bool any = false;
    for (int r = row0 + t; r < rend; r += NWARPS * 32) any |= L.slot[r] > 0;
    if (!__syncthreads_or(any)) return false;
    const int lane = t & 31, warp = t >> 5;
    const int grp = lane >> 2, tid = lane & 3;
    //: lean: `MAXCOLS`/`MAXROWS` bound the pass count, so a decode tile's one pass per
    //: warp compiles as straight-line code
    constexpr int kPasses = ((MAXCOLS / 16) * ((MAXROWS + 8 * RG - 1) / (8 * RG)) + NWARPS - 1) / NWARPS;
    const int ct = ncols >> 4, live = rend - row0, rp = (live + 8 * RG - 1) / (8 * RG);
    const auto pass = [&](int it)
    {
        const int c = it % ct, r0 = 8 * RG * (it / ct);
        //: this lane's C element (g, j) is sY[(r0 + 8g + 2tid + (j & 1)) * ld + col(j)]
        float* const p = sY + (r0 + 2 * tid) * ld + 16 * c + grp;
        float v[RG][4];
        #pragma unroll
        for (int g = 0; g < RG; ++g)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v[g][j] = r0 + 8 * g + 2 * tid + (j & 1) < live
                              ? p[(8 * g + (j & 1)) * ld + 8 * (j >> 1)]
                              : 0.0f;
        outlora_tile_t<RG, LEAN>(L, v, n0 + 16 * c, row0 + r0, rend, lane);
        #pragma unroll
        for (int g = 0; g < RG; ++g)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (r0 + 8 * g + 2 * tid + (j & 1) < live)
                    p[(8 * g + (j & 1)) * ld + 8 * (j >> 1)] = v[g][j];
    };
    if constexpr (LEAN)
    {
        #pragma unroll 1
        for (int i = 0; i < kPasses; ++i)
        {
            const int it = warp + i * NWARPS;
            if (it >= ct * rp) break;
            pass(it);
        }
    }
    else
    {
        for (int it = warp; it < ct * rp; it += NWARPS) pass(it);
    }
    __syncthreads();
    return true;
}

// ---------------------------------------------------------------------------
// THE STAGED FORM: a whole CTA tile through shared memory.
// ---------------------------------------------------------------------------
//
// The warp form reads every operand straight from global memory: each of the
// CTA's warps re-reads the same `xa` rows, every load sits on the MMA's critical
// path, and at one block per SM there is nothing to hide that latency behind.
// Here the CTA copies each operand ONCE, coalesced, with `cp.async` into the
// caller's dead shared memory, in 32-wide rank chunks:
//
//   for each distinct slot s among the tile's rows (CTA-wide, ascending):
//     for each column sub-block (one rank offset; normally the whole tile):
//       for each 32 of rank:
//         A = xa[rows, off + k..] bf16, zero-filled where slot != s   TILE_M x 32
//         B = b[s - 1, cols, k..] bf16                                  SUB x 32
//         two m16n8k16 MMAs per accumulator tile, fragments by ldmatrix
//
// NO REGISTER STAGING, which is the point of `cp.async` here: a caller can sit at
// 255 registers with its whole accumulator live, and operands held in registers
// across a barrier would spill there.
//
// Rows are padded to 40 bf16 (80 bytes, five 16-byte units), so the eight row
// addresses of each ldmatrix phase land on eight distinct 4-bank groups.
constexpr int OUTLORA_KC = 32;               //: rank per staged chunk: two MMA k-steps
constexpr int OUTLORA_KP = OUTLORA_KC + 8;   //: a staged row, in bf16 (A and B alike)

template <int TILE_M, int TILE_N>
__host__ __device__ constexpr int outlora_chunk_bytes()
{
    return (TILE_M + TILE_N) * OUTLORA_KP * 2;
}

template <int TILE_M, int TILE_N>
__host__ __device__ constexpr int outlora_cta_bytes()
{
    return outlora_chunk_bytes<TILE_M, TILE_N>() + 64;
}

//: How many chunk buffers `SMEM` bytes hold, at most four: a rank-128 adapter's
//: whole rank is in flight at once.
template <int TILE_M, int TILE_N, int SMEM>
__host__ __device__ constexpr int outlora_bufs()
{
    constexpr int n = (SMEM - 64) / outlora_chunk_bytes<TILE_M, TILE_N>();
    return n > 4 ? 4 : n;
}

//: One chunk's copies, global -> shared, issued as one cp.async group: slot `s`,
//: rank offset `off`, delta columns from `n0` (`sub` of them), rank `k0..k0+kc`.
//: `masked` zero-fills every row whose slot is not `s`; rows past M are
//: zero-filled either way.
template <int TILE_M, int THREADS>
__device__ __forceinline__ void outlora_issue(const OutLora& L, __nv_bfloat16* sA,
                                             __nv_bfloat16* sB, int s, int off, int n0,
                                             int sub, int k0, int kc, bool masked,
                                             int block_m, int M, int t)
{
    for (int e = t; e < TILE_M * (OUTLORA_KC / 8); e += THREADS)
    {
        const int r = e / (OUTLORA_KC / 8), q = e % (OUTLORA_KC / 8);
        const int row = block_m + r;
        const bool ok = 8 * q < kc && row < M && (!masked || L.slot[row] == s);
        const __nv_bfloat16* src =
            L.xa + (size_t) (ok ? row : 0) * L.ldx + (ok ? off + k0 + 8 * q : 0);
        outlora_cp16(sA + r * OUTLORA_KP + 8 * q, src, ok);
    }
    const __nv_bfloat16* bs = L.b + (long long) (s - 1) * L.b_slot;
    for (int e = t; e < sub * (OUTLORA_KC / 8); e += THREADS)
    {
        const int r = e / (OUTLORA_KC / 8), q = e % (OUTLORA_KC / 8);
        const bool ok = 8 * q < kc;
        const __nv_bfloat16* src = bs + (size_t) (n0 + r) * L.rb + (ok ? k0 + 8 * q : 0);
        outlora_cp16(sB + r * OUTLORA_KP + 8 * q, src, ok);
    }
    outlora_commit();
}

//: One staged chunk's MMAs: every accumulator tile of this warp whose columns
//: lie in the sub-block starting at tile column `j0`.
template <int WM, int WN, int WMT, int WNT>
__device__ __forceinline__ void outlora_chunk_mma(float (&v)[WMT][WNT][2][4],
                                                  const __nv_bfloat16* sA,
                                                  const __nv_bfloat16* sB, int j0, int sub,
                                                  int warp_m, int warp_n, int lane)
{
    //: ldmatrix row addresses: A's x4 takes lanes 0-15 at k and 16-31 at k + 8 (a0..a3 in
    //: the MMA's order); B's x2 takes lanes 0-7 at k and 8-15 at k + 8.
    const int ar = lane & 15, ak = (lane >> 4) * 8;
    const int br = lane & 7, bk = ((lane >> 3) & 1) * 8;
    #pragma unroll
    for (int kk = 0; kk < OUTLORA_KC; kk += 16)
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
        {
            uint32_t a[4];
            outlora_ldsm4(a, sA + (warp_m * WM + mm * 16 + ar) * OUTLORA_KP + kk + ak);
            #pragma unroll
            for (int nn = 0; nn < WNT; ++nn)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int lc = warp_n * WN + nn * 16 + h * 8 - j0;  // warp-uniform
                    if (lc < 0 || lc >= sub) continue;
                    uint32_t b[2];
                    outlora_ldsm2(b, sB + (lc + br) * OUTLORA_KP + kk + bk);
                    outlora_mma(v[mm][nn][h], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
        }
}

//: The one-slot walk's chunks in order (column sub-block, rank group, 32 of rank),
//: so the copies of the next ones can be issued before this one's MMAs. CTA-uniform.
struct OutLoraChunk
{
    int j0, g, k0, ke, off;
    __device__ __forceinline__ bool live(int tile_n) const { return j0 < tile_n; }
};

__device__ __forceinline__ void outlora_next(const OutLora& L, OutLoraChunk& c, int s, int nb,
                                             int sub, int tile_n, bool fresh)
{
    const int gw = outlora_group(L);
    if (!fresh) c.k0 += OUTLORA_KC;
    while (c.j0 < tile_n)
    {
        if (fresh)
        {
            c.off = L.roff[(nb + c.j0) >> L.bn_shift];
            c.g = 0;
            if (c.off >= 0) c.k0 = 0, c.ke = outlora_rank(L, s, c.off, 0);
            fresh = false;
        }
        if (c.off >= 0)
        {
            while (c.k0 >= c.ke && c.g + gw < L.rb)
            {
                c.g += gw;
                c.k0 = c.g;
                c.ke = c.g + outlora_rank(L, s, c.off, c.g);
            }
            if (c.k0 < c.ke) return;
        }
        c.j0 += sub;
        fresh = true;
    }
}

//: Returns whether any row of the tile carries a delta (CTA-uniform).
//:
//: `v` is the CTA's fp32 accumulator set in the m16n8 C layout (the MMAs' C
//: operand); `smem` holds `SMEM >= outlora_cta_bytes` dead bytes and every thread
//: of the CTA must arrive (the loop is CTA-uniform, with barriers). The caller has
//: drained its own cp.async groups.
//:
//: THE COMMON CASE IS ONE SLOT PER TILE: every thread checks its rows against
//: the tile's first row's slot, and one `__syncthreads_and` answers "uniform?"
//: and orders the reuse of the caller's shared memory in the same barrier. A
//: tile with no LoRA row returns there. A tile that straddles adapters takes the
//: general loop: each distinct slot in ascending order, rows of other slots
//: zero-filled.
template <int TILE_M, int TILE_N, int WM, int WN, int WMT, int WNT, int THREADS,
          int SMEM = outlora_cta_bytes<TILE_M, TILE_N>()>
__device__ __forceinline__ bool outlora_cta(const OutLora& L, float (&v)[WMT][WNT][2][4],
                                            char* smem, int block_m, int block_n,
                                            int warp_m, int warp_n, int M, int t)
{
    constexpr int NWARPS = THREADS / 32;
    constexpr int NBUF = outlora_bufs<TILE_M, TILE_N, SMEM>();
    static_assert(NBUF >= 1, "outlora_cta: the shared memory holds no chunk");
    constexpr int ABUF = TILE_M * OUTLORA_KP;  //: bf16 per buffer's A
    constexpr int BBUF = TILE_N * OUTLORA_KP;  //: bf16 per buffer's B
    __nv_bfloat16* sA = (__nv_bfloat16*) smem;
    __nv_bfloat16* sB = sA + NBUF * ABUF;
    int* sred = (int*) (sB + NBUF * BBUF);  // NWARPS ints
    const int lane = t & 31, warp = t >> 5;
    //: the widest column run that shares one rank offset
    const int bn = 1 << L.bn_shift;
    const int sub = bn < TILE_N ? bn : TILE_N;
    const int nb = L.n_base + block_n;  // the tile's first delta column

    // ---- the one-slot fast path
    const int s0 = L.slot[block_m];
    bool same = true;
    for (int r = t; r < TILE_M; r += THREADS)
    {
        const int row = block_m + r;
        if (row < M && L.slot[row] != s0) same = false;
    }
    if (__syncthreads_and(same))
    {
        if (s0 <= 0) return false;
        // A ring of NBUF chunks: up to NBUF - 1 copies in flight past the one being
        // multiplied, so the rank's global reads overlap instead of queueing one by one.
        int qj[NBUF];  //: each buffer's column sub-block
        OutLoraChunk nx;
        nx.j0 = 0;
        outlora_next(L, nx, s0, nb, sub, TILE_N, true);
        int issued = 0;
        for (int i = 0;; ++i)
        {
            // pass i - 1 read buffer (issued % NBUF) last, and ended on a barrier
            while (nx.live(TILE_N) && issued < i + NBUF)
            {
                const int nbf = issued % NBUF;
                outlora_issue<TILE_M, THREADS>(L, sA + nbf * ABUF, sB + nbf * BBUF, s0, nx.off,
                                               nb + nx.j0, sub, nx.k0,
                                               min(OUTLORA_KC, nx.ke - nx.k0), false, block_m, M,
                                               t);
                qj[nbf] = nx.j0;
                ++issued;
                outlora_next(L, nx, s0, nb, sub, TILE_N, false);
            }
            if (i >= issued) break;
            switch (issued - 1 - i)  // groups still allowed in flight past chunk i
            {
                case 0: outlora_wait<0>(); break;
                case 1: outlora_wait<1>(); break;
                case 2: outlora_wait<2>(); break;
                default: outlora_wait<3>(); break;
            }
            __syncthreads();
            const int b = i % NBUF;
            outlora_chunk_mma<WM, WN, WMT, WNT>(v, sA + b * ABUF, sB + b * BBUF, qj[b], sub,
                                                warp_m, warp_n, lane);
            __syncthreads();  // buffer b is reissued by a later pass
        }
        return true;
    }

    // ---- the general loop: each distinct slot among the tile's rows
    int prev = 0;
    bool first = true;
    while (true)
    {
        int c = 0x7fffffff;
        for (int r = t; r < TILE_M; r += THREADS)
        {
            const int row = block_m + r;
            const int s = row < M ? L.slot[row] : 0;
            if (s > prev && s < c) c = s;
        }
        c = (int) outlora_warp_min((unsigned) c);
        __syncthreads();  // the previous pass's reads of sred/sA/sB are done
        if (lane == 0) sred[warp] = c;
        __syncthreads();
        c = sred[0];
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) c = min(c, sred[w]);
        if (c == 0x7fffffff) break;
        prev = c;
        first = true;
        for (int j0 = 0; j0 < TILE_N; j0 += sub)
        {
            const int off = L.roff[(nb + j0) >> L.bn_shift];
            if (off < 0) continue;  // CTA-uniform
            const int gw = outlora_group(L);
            for (int g = 0; g < L.rb; g += gw)
                for (int k0 = g, ke = g + outlora_rank(L, c, off, g); k0 < ke; k0 += OUTLORA_KC)
                {
                    //: a rank is a multiple of 16, so a last chunk may be half wide;
                    //: its other half is zero-filled, which adds nothing.
                    if (!first) __syncthreads();
                    first = false;
                    outlora_issue<TILE_M, THREADS>(L, sA, sB, c, off, nb + j0, sub, k0,
                                                   min(OUTLORA_KC, ke - k0), true, block_m, M, t);
                    outlora_wait<0>();
                    __syncthreads();
                    outlora_chunk_mma<WM, WN, WMT, WNT>(v, sA, sB, j0, sub, warp_m, warp_n,
                                                        lane);
                }
        }
    }
    __syncthreads();
    return true;
}

// ---------------------------------------------------------------------------
// THE SCALAR FORM: one element, for stores that are not in an MMA layout.
// ---------------------------------------------------------------------------

//: The delta of ONE element (a stream-K fixup's scalar store, a SIMT decode
//: lane's column), accumulated in fp32 in the staged form's operand rounding.
__device__ __forceinline__ float outlora_one(const OutLora& L, int row, int col)
{
    const int s = L.slot[row];
    if (s <= 0) return 0.0f;
    const int n = L.n_base + col;
    const int off = L.roff[n >> L.bn_shift];
    if (off < 0) return 0.0f;
    const __nv_bfloat162* xr = (const __nv_bfloat162*) (L.xa + (size_t) row * L.ldx + off);
    const __nv_bfloat162* br =
        (const __nv_bfloat162*) (L.b + (long long) (s - 1) * L.b_slot + (size_t) n * L.rb);
    float acc = 0.0f;
    const int gw = outlora_group(L);
    for (int g = 0; g < L.rb; g += gw)
        for (int k = g, ke = g + outlora_rank(L, s, off, g); k < ke; k += 2)
        {
            const float2 x = __bfloat1622float2(xr[k >> 1]);
            const float2 w = __bfloat1622float2(br[k >> 1]);
            acc = fmaf(x.x, w.x, acc);
            acc = fmaf(x.y, w.y, acc);
        }
    return acc;
}

//: Whether `L` carries a delta at all (`xa == nullptr`: the call every other caller makes).
__host__ __device__ __forceinline__ bool outlora_on(const OutLora& L) { return L.xa != nullptr; }
