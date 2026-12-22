// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE ROUTED-EXPERT SIDE OF THE int8 PREFILL: the glue around the grouped GEMM
// (`arbi_i8_moe_launch.cuh`) for one MoE block.
//
//   moe_layout   routing -> one padded row layout: every expert's slots
//                contiguous, each expert's run padded to the GEMM's TILE_M, so
//                an m-tile belongs to exactly one expert
//   moe_prep_in  token rows -> gate/up A fragments (suh, 128-Hadamard,
//                per-(row, 128) int8), gathered through the layout
//   moe_prep_dn  gate/up outputs -> silu(g)*u, relu(u)^2 or the soft-capped SwiGLU -> down A fragments
//   moe_combine  the down outputs, summed per token in top-k order
//   moe_dense_prep  moe_prep_in for a dense linear run as ONE expert: no routing
//                and no layout (row i IS slot i), one launch
//
// NO HOST SYNCHRONISATION AND NO DATA-DEPENDENT SHAPE anywhere: every buffer is
// sized from launch-static bounds (slots, experts, TILE_M) and the layout's
// real extent travels only in device memory, so the whole chain captures.
//
// THE ARITHMETIC IS THE DENSE PREP'S. moe_prep_in is `a_prep_kernel` with the
// grouped (per-128) quantiser and `SrcBf16`/`SrcHalf`, except that its input
// row is gathered and its `suh` is the row's expert's. moe_prep_dn forms the
// activation product in fp32 and keeps it there through the rotation -- the
// product of two fp16 projections overflows fp16 where its rotation does not,
// and the int8 quantiser takes its range from the rotated value anyway.
//
// PER-ROW RANGE, power-of-two and exact. The gate/up outputs are stored fp16
// by the GEMM's fold, so a row whose input peak is large is scaled down by a
// power of two at its scale table (the int8 codes do not change: the per-group
// amax absorbs it), and the down prep multiplies it back in fp32 before the
// activation. The down output gets the same treatment against the product's
// peak, undone in the combine. Identity on every row below the threshold.
#pragma once
#include "common/pdl.cuh"

// One CTA per row; each warp owns up to MOE_PREP_BLOCKS_PER_WARP 128-blocks of
// it, strided by the warp count. A row of at most MOE_PREP_MAX_WARPS blocks
// (size_k <= 4096) gives every warp exactly one block, the original layout and
// arithmetic; a wider row (the 27B vision tower's 4352 and 4608) spreads its
// blocks evenly over ceil(blocks / per) warps. The row's amax is order-free,
// so the block a warp holds changes no value.
#define MOE_PREP_MAX_WARPS 32
#define MOE_PREP_BLOCKS_PER_WARP 2
#define MOE_PREP_MAX_BLOCKS (MOE_PREP_MAX_WARPS * MOE_PREP_BLOCKS_PER_WARP)  // size_k <= 8192
// THE DENSE (ONE-EXPERT) PREP IS WIDER. A row past MOE_PREP_MAX_BLOCKS cannot take
// more warps (the CTA is already 1024 threads), so each warp holds more blocks:
// `moe_dense_prep` instantiates the in-prep at exactly ceil(blocks / 32) blocks per
// warp, the most warps per row that width allows. The ceiling is the register file:
// launch_bounds(1024) leaves 64 registers a thread, and every block a warp holds is
// two more (its two half2 of the row). The routed prep (in and down) keeps
// MOE_PREP_BLOCKS_PER_WARP, so every instantiation it had is the same code.
#define MOE_DENSE_PREP_MAX_BLOCKS_PER_WARP 8
#define MOE_DENSE_PREP_MAX_BLOCKS (MOE_PREP_MAX_WARPS * MOE_DENSE_PREP_MAX_BLOCKS_PER_WARP)  // size_k <= 32768
#define MOE_RANGE_LIMIT 256.0f   // the peak above which a row is ranged down

__device__ __forceinline__ float moe_pow2_range(float peak)
{
    // 1 / 2^ceil(log2(peak / LIMIT)) for a peak past the limit, else 1: exact
    // in both directions, so scaling and unscaling round nothing.
    if (!(peak > MOE_RANGE_LIMIT)) return 1.0f;
    int ex;
    frexpf(peak / MOE_RANGE_LIMIT, &ex);
    return ldexpf(1.0f, -ex);
}

// Block-wide max over `nwarps` warps' lane-reduced values; every thread gets it.
__device__ __forceinline__ float moe_block_max(float v, float* sh, int nwarps)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, i));
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float m = 0.0f;
    for (int w = 0; w < nwarps; ++w) m = fmaxf(m, sh[w]);
    return m;
}

// Quantise four ROTATED fp32 values of one 128-block (lane owns 4*lane..+3)
// against the block's amax, and store them as A fragments of row `row`. Writes
// the block's scale (times `scale_mul`) to the k-major table.
__device__ __forceinline__ void moe_quant_store(float t0, float t1, float t2, float t3,
                                                int row, int b, int lane, int size_k,
                                                int8_t* __restrict__ out,
                                                float* __restrict__ scale, int ld,
                                                float scale_mul, size_t lo_plane)
{
    constexpr float R_SCALE = exl3_had128::HAD_R_SCALE;
    const float h0 = t0 * R_SCALE, h1 = t1 * R_SCALE, h2 = t2 * R_SCALE, h3 = t3 * R_SCALE;
    float a = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    #pragma unroll
    for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    const float iv = a > 0.0f ? 127.0f / a : 0.0f;
    if (lane == 0) scale[(size_t) b * ld + row] = a * (1.0f / 127.0f) * scale_mul;
    const int q0 = max(-127, min(127, __float2int_rn(h0 * iv)));
    const int q1 = max(-127, min(127, __float2int_rn(h1 * iv)));
    const int q2 = max(-127, min(127, __float2int_rn(h2 * iv)));
    const int q3 = max(-127, min(127, __float2int_rn(h3 * iv)));
    const uint32_t packed = ((uint32_t) (q0 & 0xff)) | ((uint32_t) (q1 & 0xff) << 8)
                          | ((uint32_t) (q2 & 0xff) << 16) | ((uint32_t) (q3 & 0xff) << 24);
    const uint32_t w = sigma_gather(packed, lane);
    *((uint32_t*) (out + frag_offset(row, b, lane, size_k))) = w;
    if (lo_plane)
    {
        // The split operand's lo plane: the residual of the int8 grid, on a
        // grid 256x finer (|residual| <= half a step, so it fits +-127 but
        // for the exact half-step, which saturates), in the same fragment
        // layout `lo_plane` bytes past the hi plane, at the hi plane's scale.
        const int l0 = max(-127, min(127, __float2int_rn((h0 * iv - (float) q0) * 256.0f)));
        const int l1 = max(-127, min(127, __float2int_rn((h1 * iv - (float) q1) * 256.0f)));
        const int l2 = max(-127, min(127, __float2int_rn((h2 * iv - (float) q2) * 256.0f)));
        const int l3 = max(-127, min(127, __float2int_rn((h3 * iv - (float) q3) * 256.0f)));
        const uint32_t lp = ((uint32_t) (l0 & 0xff)) | ((uint32_t) (l1 & 0xff) << 8)
                          | ((uint32_t) (l2 & 0xff) << 16) | ((uint32_t) (l3 & 0xff) << 24);
        *((uint32_t*) (out + lo_plane + frag_offset(row, b, lane, size_k))) = sigma_gather(lp, lane);
    }
}

// Rotate four fp32 values of one 128-block, then quantise and store them
// (moe_quant_store). The gate/up prep's input: an fp16 product widened, which
// has no fp32 multiply for a compiler to fold into the rotation.
__device__ __forceinline__ void moe_rot_quant_store(float a0, float a1, float a2, float a3,
                                                    int row, int b, int lane, int size_k,
                                                    int8_t* __restrict__ out,
                                                    float* __restrict__ scale, int ld,
                                                    float scale_mul, size_t lo_plane = 0)
{
    float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
    exl3_had_128_f32(t0, t1, t2, t3, lane);
    moe_quant_store(t0, t1, t2, t3, row, b, lane, size_k, out, scale, ld, scale_mul, lo_plane);
}

// The down prep's form: rotate the fp32 product m (.) u, the multiply folded
// into the rotation's first stage (tkv::tq_had128_warp_scaled: the even
// element's product fused, the odd one's rounded), then quantise and store.
// Those are the words this site computed when it multiplied and then added on
// a private butterfly and nvcc contracted the pair; the shared primitive's
// correctly rounded adds forbid that contraction, so the fold is spelled here
// rather than left to the compiler.
__device__ __forceinline__ void moe_rot_quant_store_scaled(const float (&m)[4], const float (&u)[4],
                                                           int row, int b, int lane, int size_k,
                                                           int8_t* __restrict__ out,
                                                           float* __restrict__ scale, int ld,
                                                           float scale_mul, size_t lo_plane)
{
    float t[4] = {m[0], m[1], m[2], m[3]};
    arbi_kernels::had128_warp_scaled(t, u, lane);
    moe_quant_store(t[0], t[1], t[2], t[3], row, b, lane, size_k, out, scale, ld, scale_mul,
                    lo_plane);
}

// ---------------------------------------------------------------------------
// LAYOUT. One CTA: the slot count of a prefill step is a few thousand and the
// work per slot is two shared atomics, so a single block is far below the
// launch it saves. A slot's position inside its expert's run is the order its
// atomic landed in, which is not fixed -- and need not be: every row of the
// grouped GEMM is computed independently of its neighbours and of its place in
// the tile, and the combine reads each slot back by its recorded position, so
// the values the step produces do not depend on it.
//
// TILE CLASSES. An expert holding at most `class_max[c]` slots (the first class
// that admits it) is padded to `class_tile[c]` rows and its m-tiles are listed
// in class c's tables, which the class's own GEMM launch walks. Runs are laid
// end to end, so every run starts on a multiple of 16 (every tile is one).
// ---------------------------------------------------------------------------
#define MOE_LAYOUT_THREADS 1024
#define MOE_LAYOUT_MAX_EXPERTS 1024
#define MOE_MAX_CLASSES 4

struct MoeClasses
{
    int n;
    int tile[MOE_MAX_CLASSES];
    int max_count[MOE_MAX_CLASSES];  // the last class admits every count
    int mt_max[MOE_MAX_CLASSES];     // table capacity per class
    int mt_off[MOE_MAX_CLASSES];     // offset of the class's tables in the flat tables
};

// Block-wide exclusive prefix sum over one value per thread; `*total` gets the
// sum. Every thread of the block must call it.
__device__ __forceinline__ int moe_block_exscan(int v, int* sh_warp, int* total)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    int inc = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        const int o = __shfl_up_sync(0xffffffff, inc, d);
        if (lane >= d) inc += o;
    }
    if (lane == 31) sh_warp[warp] = inc;
    __syncthreads();
    if (warp == 0)
    {
        int w = lane < nwarps ? sh_warp[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            const int o = __shfl_up_sync(0xffffffff, w, d);
            if (lane >= d) w += o;
        }
        if (lane < nwarps) sh_warp[lane] = w;  // inclusive warp totals
    }
    __syncthreads();
    const int base = warp ? sh_warp[warp - 1] : 0;
    const int t = sh_warp[nwarps - 1];
    __syncthreads();  // sh_warp is reused by the next scan
    *total = t;
    return base + inc - v;
}

// One thread per expert (n_experts <= blockDim.x): count, class, padded run,
// then block scans place every run and every class's m-tiles in parallel.
// When `split_tails` is true and `cls.n >= 2`, an expert with `c_e > cls.max_count[cls.n - 2]`
// emits `c_e / tm_big` full tiles in the largest class (`cls.n - 1`) plus at most one smaller
// tail tile from `0..cls.n - 2` if `rem = c_e % tm_big` fits in `cls.max_count[k]` (else absorbs
// `rem` into one extra full tile). This cuts worst-case per-expert padding from `tm_big - 1`
// down to `cls.max_count[cls.n - 2]` (e.g. 127 -> 63 rows at 16/32/64/128), eliminating up to
// ~45% wasted GEMM rows at medium prefill chunk sizes (T=4096, E=256) while keeping every
// expert's rows contiguous and strictly within existing `moe_layout_rows` and `moe_mt_max` bounds.
template <bool SPLIT_TAILS = false>
__global__ __launch_bounds__(MOE_LAYOUT_THREADS)
void moe_layout_kernel(const int64_t* __restrict__ indices, int slots, int n_experts,
                       const MoeClasses cls, int* __restrict__ tile_expert,
                       int* __restrict__ tile_row0, int* __restrict__ slot_pos)
{
    __shared__ int count[MOE_LAYOUT_MAX_EXPERTS];
    __shared__ int start[MOE_LAYOUT_MAX_EXPERTS];
    __shared__ int sh_warp[32];
    const int t = threadIdx.x;
    if (t < n_experts) count[t] = 0;
    __syncthreads();
    arbi_pdl_wait();
    for (int s = t; s < slots; s += blockDim.x)
    {
        const int64_t e = indices[s];
        if (e >= 0 && e < n_experts) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    const int c_e = t < n_experts ? count[t] : 0;
    int total;
    if constexpr (!SPLIT_TAILS)
    {
        int c = 0;
        while (c < cls.n - 1 && c_e > cls.max_count[c]) ++c;
        const int tm = cls.tile[c];
        const int nt = (c_e + tm - 1) / tm;
        const int my_start = moe_block_exscan(nt * tm, sh_warp, &total);
        if (t < n_experts) start[t] = my_start;
        for (int k = 0; k < cls.n; ++k)
        {
            const int mine = (k == c) ? nt : 0;
            const int first = moe_block_exscan(mine, sh_warp, &total);
            for (int i = 0; i < mine; ++i)
            {
                if (first + i >= cls.mt_max[k]) break;
                tile_expert[cls.mt_off[k] + first + i] = t;
                tile_row0[cls.mt_off[k] + first + i] = my_start + i * tm;
            }
            for (int i = total + t; i < cls.mt_max[k]; i += blockDim.x)
                tile_expert[cls.mt_off[k] + i] = -1;
        }
    }
    else
    {
        const int last_c = cls.n - 1;
        const int tm_big = cls.tile[last_c];
        int n_big = c_e / tm_big;
        const int rem = c_e - n_big * tm_big;
        int tail_c = -1;
        if (rem > 0)
        {
            for (int k = 0; k < last_c; ++k)
            {
                if (rem <= cls.max_count[k]) { tail_c = k; break; }
            }
            if (tail_c < 0) ++n_big;
        }
        const int padded = n_big * tm_big + (tail_c >= 0 ? cls.tile[tail_c] : 0);
        const int my_start = moe_block_exscan(padded, sh_warp, &total);
        if (t < n_experts) start[t] = my_start;
        for (int k = 0; k < cls.n; ++k)
        {
            const int mine = (k == last_c) ? n_big : (k == tail_c ? 1 : 0);
            const int first = moe_block_exscan(mine, sh_warp, &total);
            const int row_base = (k == last_c) ? my_start : (my_start + n_big * tm_big);
            for (int i = 0; i < mine; ++i)
            {
                if (first + i >= cls.mt_max[k]) break;
                tile_expert[cls.mt_off[k] + first + i] = t;
                tile_row0[cls.mt_off[k] + first + i] = row_base + i * cls.tile[k];
            }
            for (int i = total + t; i < cls.mt_max[k]; i += blockDim.x)
                tile_expert[cls.mt_off[k] + i] = -1;
        }
    }
    if (t < n_experts) count[t] = 0;  // reused as the cursor
    __syncthreads();
    for (int s = t; s < slots; s += blockDim.x)
    {
        const int64_t e = indices[s];
        slot_pos[s] = (e >= 0 && e < n_experts) ? start[e] + atomicAdd(&count[e], 1) : -1;
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// GATE/UP PREP. One CTA per padded row, one warp per 128-block of the row.
// ---------------------------------------------------------------------------
// One CTA per TOKEN: its row is read once and rotated for each of its routed
// slots, into the slot's row of the layout. A padding row is written by nobody:
// every row of the grouped GEMM is computed independently of its neighbours
// (per-row scales, a per-row fold), and no later stage reads a padding row.
//
// ONE (a dense linear as one expert, `moe_dense_prep`): the layout a single
// expert gets is the identity up to the order its slots landed in, and no value
// depends on that order, so token `tok` is row `tok` and nothing is read from a
// routing table: `indices` and `slot_pos` are null, and `suh0` IS the expert's
// `suh` rather than a table of them. `x` holds `x_cols <= size_k` columns per
// row; the columns past them are the zeros a padded copy of `x` would hold.
// IDENT_SUH: when suh == 1 for every expert (ARBI dual_had trellis), the Hadamard
// transform and int8 quantization depend only on the token, not on the expert.
// Computing them ONCE per token (overlapped with `moe_layout` via PDL) and scattering
// the pre-quantized fragments + scales to all `top_k` slots eliminates (top_k - 1)/top_k
// of the compute and 100% of `suh` loads while producing bit-identical output.
template <typename T, int NPROJ, bool ONE = false, int BPW = MOE_PREP_BLOCKS_PER_WARP,
          bool IDENT_SUH = false>
__global__ __launch_bounds__(WARP * MOE_PREP_MAX_WARPS)
void moe_prep_in_kernel(const T* __restrict__ x, int size_k, const int64_t* __restrict__ indices,
                        const int* __restrict__ slot_pos, int top_k,
                        const int64_t* __restrict__ suh0, const int64_t* __restrict__ suh1,
                        int8_t* __restrict__ out0, int8_t* __restrict__ out1,
                        float* __restrict__ scale0, float* __restrict__ scale1, int ld,
                        float* __restrict__ row_range, size_t lo_plane, int x_cols)
{
    static_assert(!ONE || NPROJ == 1, "one expert is one projection");
    static_assert(!IDENT_SUH || (!ONE && NPROJ == 1), "IDENT_SUH is routed single-projection");
    static_assert(BPW == 1 || BPW == MOE_PREP_BLOCKS_PER_WARP ||
                      (ONE && BPW <= MOE_DENSE_PREP_MAX_BLOCKS_PER_WARP),
                  "a warp holds one block or MOE_PREP_BLOCKS_PER_WARP of them; only the dense "
                  "prep holds more");
    if constexpr (ONE) arbi_pdl_wait();
    __shared__ float sh[MOE_PREP_MAX_WARPS];
    const int tok = (int) blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nblocks = size_k >> 7;
    // The served conversion: bf16 -> fp16 round-to-nearest, as `SrcBf16` does.
    half2 x01[BPW], x23[BPW];
    float pk = 0.0f;
    #pragma unroll
    for (int j = 0; j < BPW; ++j)
    {
        const int b = warp + j * nwarps;
        if (b >= nblocks) break;
        float xv[4];
        if constexpr (ONE)
        {
            const int col = (b << 7) + (lane << 2);
            const T* xp = x + (size_t) tok * x_cols + col;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                xv[i] = col + i < x_cols ? __half2float(__float2half_rn(to_f32<T>(xp[i]))) : 0.0f;
        }
        else
        {
            const uint2 raw = *reinterpret_cast<const uint2*>(x + (size_t) tok * size_k + (b << 7) + (lane << 2));
            const T* xp = reinterpret_cast<const T*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = __half2float(__float2half_rn(to_f32<T>(xp[i])));
        }
        pk = fmaxf(pk, fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3]))));
        x01[j] = __floats2half2_rn(xv[0], xv[1]);
        x23[j] = __floats2half2_rn(xv[2], xv[3]);
    }
    const float r = moe_pow2_range(moe_block_max(pk, sh, nwarps));
    if constexpr (IDENT_SUH)
    {
        uint32_t w_hi[BPW];
        uint32_t w_lo[BPW];
        float sc[BPW];
        #pragma unroll
        for (int j = 0; j < BPW; ++j)
        {
            const int b = warp + j * nwarps;
            if (b >= nblocks) break;
            float t0 = __low2float(x01[j]), t1 = __high2float(x01[j]);
            float t2 = __low2float(x23[j]), t3 = __high2float(x23[j]);
            exl3_had_128_f32(t0, t1, t2, t3, lane);
            constexpr float R_SCALE = exl3_had128::HAD_R_SCALE;
            const float h0 = t0 * R_SCALE, h1 = t1 * R_SCALE, h2 = t2 * R_SCALE, h3 = t3 * R_SCALE;
            float a = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            #pragma unroll
            for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
            const float iv = a > 0.0f ? 127.0f / a : 0.0f;
            sc[j] = a * (1.0f / 127.0f) * r;
            const int q0 = max(-127, min(127, __float2int_rn(h0 * iv)));
            const int q1 = max(-127, min(127, __float2int_rn(h1 * iv)));
            const int q2 = max(-127, min(127, __float2int_rn(h2 * iv)));
            const int q3 = max(-127, min(127, __float2int_rn(h3 * iv)));
            const uint32_t packed = ((uint32_t) (q0 & 0xff)) | ((uint32_t) (q1 & 0xff) << 8)
                                  | ((uint32_t) (q2 & 0xff) << 16) | ((uint32_t) (q3 & 0xff) << 24);
            w_hi[j] = sigma_gather(packed, lane);
            if (lo_plane)
            {
                const int l0 = max(-127, min(127, __float2int_rn((h0 * iv - (float) q0) * 256.0f)));
                const int l1 = max(-127, min(127, __float2int_rn((h1 * iv - (float) q1) * 256.0f)));
                const int l2 = max(-127, min(127, __float2int_rn((h2 * iv - (float) q2) * 256.0f)));
                const int l3 = max(-127, min(127, __float2int_rn((h3 * iv - (float) q3) * 256.0f)));
                const uint32_t lp = ((uint32_t) (l0 & 0xff)) | ((uint32_t) (l1 & 0xff) << 8)
                                  | ((uint32_t) (l2 & 0xff) << 16) | ((uint32_t) (l3 & 0xff) << 24);
                w_lo[j] = sigma_gather(lp, lane);
            }
        }
        arbi_pdl_wait();  // entire token Hadamard + quant overlapped with moe_layout
        for (int k = 0; k < top_k; ++k)
        {
            const int row = slot_pos[tok * top_k + k];
            if (row < 0) continue;
            if (threadIdx.x == 0) row_range[row] = r;
            #pragma unroll
            for (int j = 0; j < BPW; ++j)
            {
                const int b = warp + j * nwarps;
                if (b >= nblocks) break;
                if (lane == 0) scale0[(size_t) b * ld + row] = sc[j];
                const size_t foff = frag_offset(row, b, lane, size_k);
                *((uint32_t*) (out0 + foff)) = w_hi[j];
                if (lo_plane) *((uint32_t*) (out0 + lo_plane + foff)) = w_lo[j];
            }
        }
        arbi_pdl_release();
        return;
    }
    if constexpr (!ONE) arbi_pdl_wait();  // x + row_range reduction overlapped with moe_layout tail
    for (int k = 0; k < top_k; ++k)
    {
        int row, e = 0;
        if constexpr (ONE) row = tok;
        else
        {
            row = slot_pos[tok * top_k + k];
            if (row < 0) continue;  // another shard's expert
            e = (int) indices[tok * top_k + k];
        }
        if (threadIdx.x == 0) row_range[row] = r;
        #pragma unroll
        for (int g = 0; g < NPROJ; ++g)
        {
            const half* suh;
            if constexpr (ONE) suh = (const half*) suh0;
            else suh = (const half*) (g == 0 ? suh0 : suh1)[e];
            #pragma unroll
            for (int j = 0; j < BPW; ++j)
            {
                const int b = warp + j * nwarps;
                if (b >= nblocks) break;
                const half2* sp = (const half2*) (suh + (b << 7) + (lane << 2));
                const half2 v0 = __hmul2(x01[j], sp[0]);
                const half2 v1 = __hmul2(x23[j], sp[1]);
                moe_rot_quant_store(__low2float(v0), __high2float(v0), __low2float(v1),
                                    __high2float(v1), row, b, lane, size_k, g == 0 ? out0 : out1,
                                    g == 0 ? scale0 : scale1, ld, r, lo_plane);
            }
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// DOWN PREP. `gate` is null for a non-gated (relu^2) expert.
// ---------------------------------------------------------------------------
// The activation is a RUNTIME selector (`MOE_PREP_ACT_*`, the values every MoE kernel
// and `moe_activation.py` share), so one build serves every activation. The soft-capped
// SwiGLU's caps ride as floats: gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap *
// tanh(u / up_cap), the sigmoid on the RAW gate (`ClippedSoftcapSwiGLU`).
#define MOE_PREP_ACT_SILU 0
#define MOE_PREP_ACT_RELU2 2
#define MOE_PREP_ACT_SOFTCAP 3
// The clamped SwiGLU (arbi_glu_clamped.cuh, included by a_prep.cu at global scope): swish_alpha(min(g, L)) * clamp(u, -L, L), the limit L in
// act_p0 and alpha in act_p1; the _SHIFTED form adds gpt-oss's unit offset to the clamped lift.
#define MOE_PREP_ACT_CLAMPED 4
#define MOE_PREP_ACT_CLAMPED_SHIFTED 5
#define MOE_PREP_ACT_POST_SILU_CLIP 6

// One CTA per routed SLOT, written at the slot's row of the layout. `BPW` as in
// the gate/up prep: the 128-blocks a warp holds, 1 whenever the row has fewer than
// MOE_PREP_MAX_WARPS of them (moe_prep_one_block_per_warp).
template <typename W, int BPW = MOE_PREP_BLOCKS_PER_WARP, bool IDENT_SUH = false>
__global__ __launch_bounds__(WARP * MOE_PREP_MAX_WARPS)
void moe_prep_dn_kernel(const half* __restrict__ gate, const half* __restrict__ up, int size_k,
                        const int64_t* __restrict__ indices, const W* __restrict__ weights,
                        const int* __restrict__ slot_pos, const int64_t* __restrict__ suh,
                        int8_t* __restrict__ out, float* __restrict__ scale, int ld,
                        const float* __restrict__ row_range, float* __restrict__ row_range_out,
                        size_t lo_plane, int act, float act_p0, float act_p1)
{
    __shared__ float sh[MOE_PREP_MAX_WARPS];
    const int slot = (int) blockIdx.x;
    arbi_pdl_wait();
    const int row = slot_pos[slot];
    if (row < 0) { arbi_pdl_release(); return; }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nblocks = size_k >> 7;
    const int e = IDENT_SUH ? 0 : (int) indices[slot];
    const float inv_r = 1.0f / row_range[row];
    float m[BPW][4];
    float pk = 0.0f;
    #pragma unroll
    for (int j = 0; j < BPW; ++j)
    {
        const int b = warp + j * nwarps;
        if (b >= nblocks) break;
        const size_t off = (size_t) row * size_k + (b << 7) + (lane << 2);
        const uint2 up_raw = *reinterpret_cast<const uint2*>(up + off);
        const half* up_h = reinterpret_cast<const half*>(&up_raw);
        uint2 gate_raw{};
        if (gate != nullptr) gate_raw = *reinterpret_cast<const uint2*>(gate + off);
        const half* gate_h = reinterpret_cast<const half*>(&gate_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float u = __half2float(up_h[i]) * inv_r;
            if (gate != nullptr)
            {
                const float g = __half2float(gate_h[i]) * inv_r;
                if (act == MOE_PREP_ACT_SOFTCAP)
                    m[j][i] = (act_p0 * tanhf(g / act_p0)) * sigmoid_f32(g) * (act_p1 * tanhf(u / act_p1));
                else if (act == MOE_PREP_ACT_POST_SILU_CLIP)
                    m[j][i] = arbi_glu::clamp_gate(g * sigmoid_f32(g), act_p0) * arbi_glu::clamp_up(u, act_p0);
                else if (act == MOE_PREP_ACT_CLAMPED || act == MOE_PREP_ACT_CLAMPED_SHIFTED)
                    m[j][i] = arbi_glu::glu_clamped(
                        g, u, act_p0, act_p1, act == MOE_PREP_ACT_CLAMPED_SHIFTED ? 1.0f : 0.0f,
                        [](float x, float ax) { return x * sigmoid_f32(ax); });
                else
                    m[j][i] = g * sigmoid_f32(g) * u;
            }
            else
            {
                const float rl = fmaxf(u, 0.0f);
                m[j][i] = rl * rl;
            }
        }
        pk = fmaxf(pk, fmaxf(fmaxf(fabsf(m[j][0]), fabsf(m[j][1])),
                             fmaxf(fabsf(m[j][2]), fabsf(m[j][3]))));
    }
    const float r = moe_pow2_range(moe_block_max(pk, sh, nwarps));
    if (threadIdx.x == 0) row_range_out[row] = r;
    // The routing weight rides the scale: the down output comes back already
    // weighted, so the combine is a plain sum.
    const float mul = r * to_f32<W>(weights[slot]);
    #pragma unroll
    for (int j = 0; j < BPW; ++j)
    {
        const int b = warp + j * nwarps;
        if (b >= nblocks) break;
        if constexpr (IDENT_SUH)
        {
            moe_rot_quant_store(m[j][0], m[j][1], m[j][2], m[j][3], row, b, lane, size_k, out,
                                scale, ld, mul, lo_plane);
        }
        else
        {
            const uint2 sp_raw = *reinterpret_cast<const uint2*>((const half*) suh[e] + (b << 7) + (lane << 2));
            const half* sp = reinterpret_cast<const half*>(&sp_raw);
            const float u[4] = {__half2float(sp[0]), __half2float(sp[1]), __half2float(sp[2]),
                                __half2float(sp[3])};
            moe_rot_quant_store_scaled(m[j], u, row, b, lane, size_k, out, scale, ld, mul, lo_plane);
        }
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// COMBINE. One CTA per token, the token's slots summed in top-k order in fp32:
// a fixed order, so the step is reproducible launch to launch. Optional
// `shared` and `residual` are accumulated in fp32 in the same single pass.
// ---------------------------------------------------------------------------
template <typename O>
__global__ __launch_bounds__(256)
void moe_combine_kernel(const half* __restrict__ y, int hidden, const int* __restrict__ slot_pos,
                        int top_k, const float* __restrict__ row_range, O* __restrict__ out,
                        const O* __restrict__ shared, const O* __restrict__ residual)
{
    const int tok = (int) blockIdx.x;
    arbi_pdl_wait();
    for (int c = threadIdx.x * 2; c < hidden; c += blockDim.x * 2)
    {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < top_k; ++k)
        {
            const int p = slot_pos[tok * top_k + k];
            if (p < 0) continue;
            const float inv_r = 1.0f / row_range[p];
            const half2 v = *((const half2*) (y + (size_t) p * hidden + c));
            s0 += __low2float(v) * inv_r;
            s1 += __high2float(v) * inv_r;
        }
        if (shared != nullptr)
        {
            s0 += to_f32<O>(shared[(size_t) tok * hidden + c]);
            s1 += to_f32<O>(shared[(size_t) tok * hidden + c + 1]);
        }
        if (residual != nullptr)
        {
            s0 += to_f32<O>(residual[(size_t) tok * hidden + c]);
            s1 += to_f32<O>(residual[(size_t) tok * hidden + c + 1]);
        }
        out[(size_t) tok * hidden + c] = from_f32<O>(s0);
        out[(size_t) tok * hidden + c + 1] = from_f32<O>(s1);
    }
    arbi_pdl_release();
}

// ---------------------------------------------------------------------------
// Host side.
// ---------------------------------------------------------------------------
// `class_tile`/`class_max` list the tile classes smallest first (the last
// admits every count); `tile_expert`/`tile_row0` hold every class's tables
// end to end, `class_mt[c]` entries each.
void moe_layout(const at::Tensor& indices, int64_t n_experts, at::IntArrayRef class_tile,
                at::IntArrayRef class_max, at::IntArrayRef class_mt,
                const at::Tensor& tile_expert, const at::Tensor& tile_row0,
                const at::Tensor& slot_pos, bool split_tails = false)
{
    TORCH_CHECK(indices.scalar_type() == at::kLong && indices.is_contiguous() && indices.dim() == 2,
                "moe_layout: indices must be contiguous int64 [tokens, top_k]");
    TORCH_CHECK(n_experts >= 1 && n_experts <= MOE_LAYOUT_MAX_EXPERTS,
                "moe_layout: 1..", MOE_LAYOUT_MAX_EXPERTS, " experts; got ", n_experts);
    const int n_cls = (int) class_tile.size();
    TORCH_CHECK(n_cls >= 1 && n_cls <= MOE_MAX_CLASSES && (int) class_max.size() == n_cls &&
                    (int) class_mt.size() == n_cls,
                "moe_layout: 1..", MOE_MAX_CLASSES, " tile classes, each with a tile, a max "
                "count and a table capacity");
    MoeClasses cls{};
    cls.n = n_cls;
    int off = 0;
    for (int c = 0; c < n_cls; ++c)
    {
        TORCH_CHECK(class_tile[c] > 0 && class_tile[c] % 16 == 0,
                    "moe_layout: a tile is a whole number of 16-row fragment blocks");
        cls.tile[c] = (int) class_tile[c];
        cls.max_count[c] = (int) class_max[c];
        cls.mt_max[c] = (int) class_mt[c];
        cls.mt_off[c] = off;
        off += (int) class_mt[c];
    }
    TORCH_CHECK(tile_expert.scalar_type() == at::kInt && tile_expert.is_contiguous() &&
                    tile_row0.scalar_type() == at::kInt && tile_row0.is_contiguous() &&
                    tile_expert.numel() == off && tile_row0.numel() == off,
                "moe_layout: tile tables must be int32 holding every class's capacity");
    TORCH_CHECK(slot_pos.scalar_type() == at::kInt && slot_pos.numel() == indices.numel(),
                "moe_layout: slot_pos must be int32, one per slot");
    const at::cuda::OptionalCUDAGuard guard(indices.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (split_tails && n_cls >= 2)
    {
        ARBI_PDL_LAUNCH((moe_layout_kernel<true>), dim3(1), dim3(MOE_LAYOUT_THREADS), 0, stream,
            indices.data_ptr<int64_t>(), (int) indices.numel(), (int) n_experts, cls,
            tile_expert.data_ptr<int>(), tile_row0.data_ptr<int>(), slot_pos.data_ptr<int>());
    }
    else
    {
        ARBI_PDL_LAUNCH((moe_layout_kernel<false>), dim3(1), dim3(MOE_LAYOUT_THREADS), 0, stream,
            indices.data_ptr<int64_t>(), (int) indices.numel(), (int) n_experts, cls,
            tile_expert.data_ptr<int>(), tile_row0.data_ptr<int>(), slot_pos.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Warps per CTA for a row of `size_k`: one per block up to MOE_PREP_MAX_WARPS
// blocks, else the fewest that hold MOE_PREP_BLOCKS_PER_WARP blocks each,
// spread evenly. Every block of the row is owned by exactly one warp.
static inline int moe_prep_warps(int64_t size_k)
{
    const int nblocks = (int) (size_k / 128);
    const int per = (nblocks + MOE_PREP_MAX_WARPS - 1) / MOE_PREP_MAX_WARPS;
    return (nblocks + per - 1) / per;
}

// Blocks per warp the preps instantiate for a row of `size_k`: 1 while one warp
// per block covers it with fewer than MOE_PREP_MAX_WARPS warps (size_k < 4096),
// else MOE_PREP_BLOCKS_PER_WARP.
// OCCUPANCY, NOT ARITHMETIC: at 1 the warp owns the same single block either
// way (moe_prep_warps gives one warp per block), so the words are the same;
// the 2-wide instantiation only adds the registers of a second block that is
// never live, and below a full 32-warp CTA those registers cost resident CTAs
// per SM. A full CTA is one per SM whatever its registers, so it keeps the
// 2-wide instantiation it always had.
static inline bool moe_prep_one_block_per_warp(int64_t size_k)
{
    return size_k / 128 < MOE_PREP_MAX_WARPS;
}

static inline void moe_check_frag(const at::Tensor& out, const at::Tensor& scale, int64_t rows,
                                  int64_t size_k, bool split)
{
    // The A-fragment store addresses whole 16-row m-blocks (frag_offset), and the lo plane
    // starts `rows * size_k` bytes in: a row count off the block grid writes past `out` (or the
    // hi plane over the lo one) into whatever the allocator placed next. moe_layout_rows pads.
    TORCH_CHECK(rows % 16 == 0,
                "moe prep: the layout's row count must be a multiple of the 16-row fragment "
                "block (moe_layout_rows pads it); got ", rows);
    TORCH_CHECK(out.scalar_type() == at::kChar && out.is_contiguous() &&
                    out.numel() >= (split ? 2 : 1) * rows * size_k,
                "moe prep: out must be contiguous int8 of at least rows x size_k per plane");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous() && scale.dim() == 2 &&
                    scale.size(0) == size_k / 128 && scale.size(1) == rows,
                "moe prep: scale must be the k-major per-128 table [size_k/128][rows]");
}

static inline void moe_check_slots(const at::Tensor& indices, const at::Tensor& slot_pos)
{
    TORCH_CHECK(indices.scalar_type() == at::kLong && indices.is_contiguous() && indices.dim() == 2,
                "moe prep: indices must be contiguous int64 [tokens, top_k]");
    TORCH_CHECK(slot_pos.scalar_type() == at::kInt && slot_pos.numel() == indices.numel(),
                "moe prep: slot_pos must be int32, one per slot");
}

void moe_prep_in(const at::Tensor& x, const at::Tensor& indices, const at::Tensor& slot_pos,
                 at::TensorList suh_ptrs, at::TensorList out, at::TensorList scale,
                 const at::Tensor& row_range, bool split, bool identity_suh = false)
{
    moe_check_slots(indices, slot_pos);
    const int64_t size_k = x.size(-1);
    const int64_t rows = row_range.numel();
    const int nproj = (int) out.size();
    TORCH_CHECK(nproj == 1 || nproj == 2, "moe_prep_in: one or two projections");
    TORCH_CHECK((int) scale.size() == nproj, "moe_prep_in: one out/scale per projection");
    if (!identity_suh) {
        TORCH_CHECK((int) suh_ptrs.size() == nproj, "moe_prep_in: one suh_ptrs per projection");
    } else {
        TORCH_CHECK(nproj == 1, "moe_prep_in: identity_suh requires single projection (nproj == 1)");
    }
    TORCH_CHECK(x.is_contiguous() && x.dim() == 2 && x.size(0) == indices.size(0),
                "moe_prep_in: x must be contiguous [tokens, size_k]");
    TORCH_CHECK(size_k % 128 == 0 && size_k / 128 <= MOE_PREP_MAX_BLOCKS,
                "moe_prep_in: size_k must be a multiple of 128 and at most ",
                MOE_PREP_MAX_BLOCKS * 128, "; got ", size_k);
    TORCH_CHECK(row_range.scalar_type() == at::kFloat, "moe_prep_in: row_range must be fp32");
    for (int g = 0; g < nproj; ++g)
    {
        moe_check_frag(out[g], scale[g], rows, size_k, split);
        if (!identity_suh)
            TORCH_CHECK(suh_ptrs[g].scalar_type() == at::kLong, "moe_prep_in: suh tables are int64");
    }
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t tokens = x.size(0);
    if (tokens == 0) return;
    const int threads = moe_prep_warps(size_k) * WARP;
    const int64_t* s0 = identity_suh ? nullptr : suh_ptrs[0].data_ptr<int64_t>();
    const int64_t* s1 = (!identity_suh && nproj > 1) ? suh_ptrs[1].data_ptr<int64_t>() : nullptr;
    int8_t* o1 = nproj > 1 ? (int8_t*) out[1].data_ptr() : nullptr;
    float* c1 = nproj > 1 ? scale[1].data_ptr<float>() : nullptr;
#define MOE_IN_LAUNCH_BPW(T, NP, BPW, IDS)                                                     \
    ARBI_PDL_LAUNCH((moe_prep_in_kernel<T, NP, false, BPW, IDS>), dim3((unsigned) tokens),     \
                    dim3((unsigned) threads), 0, stream,                                       \
        (const T*) x.data_ptr(), (int) size_k, indices.data_ptr<int64_t>(),                    \
        slot_pos.data_ptr<int>(), (int) indices.size(1), s0, s1,                               \
        (int8_t*) out[0].data_ptr(), o1, scale[0].data_ptr<float>(), c1, (int) rows,           \
        row_range.data_ptr<float>(), split ? (size_t) (rows * size_k) : 0, (int) size_k)
#define MOE_IN_LAUNCH(T, NP)                                                                   \
    do {                                                                                       \
        if (one_bpw) MOE_IN_LAUNCH_BPW(T, NP, 1, false);                                       \
        else MOE_IN_LAUNCH_BPW(T, NP, MOE_PREP_BLOCKS_PER_WARP, false);                        \
    } while (0)
#define MOE_IN_LAUNCH_IDS(T)                                                                   \
    do {                                                                                       \
        if (one_bpw) MOE_IN_LAUNCH_BPW(T, 1, 1, true);                                         \
        else MOE_IN_LAUNCH_BPW(T, 1, MOE_PREP_BLOCKS_PER_WARP, true);                          \
    } while (0)
    const bool one_bpw = moe_prep_one_block_per_warp(size_k);
    if (x.scalar_type() == at::kBFloat16)
    {
        if (identity_suh) MOE_IN_LAUNCH_IDS(__nv_bfloat16);
        else if (nproj == 2) MOE_IN_LAUNCH(__nv_bfloat16, 2);
        else MOE_IN_LAUNCH(__nv_bfloat16, 1);
    }
    else if (x.scalar_type() == at::kHalf)
    {
        if (identity_suh) MOE_IN_LAUNCH_IDS(half);
        else if (nproj == 2) MOE_IN_LAUNCH(half, 2);
        else MOE_IN_LAUNCH(half, 1);
    }
    else TORCH_CHECK(false, "moe_prep_in: x must be bf16 or fp16");
#undef MOE_IN_LAUNCH_IDS
#undef MOE_IN_LAUNCH
#undef MOE_IN_LAUNCH_BPW
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_prep_dn(const c10::optional<at::Tensor>& gate, const at::Tensor& up,
                 const at::Tensor& indices, const at::Tensor& weights, const at::Tensor& slot_pos,
                 const at::Tensor& suh_ptrs, const at::Tensor& out, const at::Tensor& scale,
                 const at::Tensor& row_range, const at::Tensor& row_range_out, bool split,
                 int64_t act, double act_p0, double act_p1, bool identity_suh = false)
{
    moe_check_slots(indices, slot_pos);
    TORCH_CHECK(weights.sizes() == indices.sizes() && weights.is_contiguous(),
                "moe_prep_dn: weights must match indices");
    // act < 0: the dense experts' forms, silu when gated, relu^2 when not.
    if (act < 0) act = gate.has_value() ? MOE_PREP_ACT_SILU : MOE_PREP_ACT_RELU2;
    TORCH_CHECK(gate.has_value() ? (act == MOE_PREP_ACT_SILU || act == MOE_PREP_ACT_SOFTCAP
                                                    || act == MOE_PREP_ACT_CLAMPED
                                                    || act == MOE_PREP_ACT_CLAMPED_SHIFTED
                                                    || act == MOE_PREP_ACT_POST_SILU_CLIP)
                                 : act == MOE_PREP_ACT_RELU2,
                "moe_prep_dn: activation ", act, " is not served by a ",
                gate.has_value() ? "gated" : "ungated", " expert");
    TORCH_CHECK(act != MOE_PREP_ACT_SOFTCAP || (act_p0 > 0.0 && act_p1 > 0.0),
                "moe_prep_dn: the soft-capped activation takes two positive caps");
    TORCH_CHECK((act != MOE_PREP_ACT_CLAMPED && act != MOE_PREP_ACT_CLAMPED_SHIFTED)
                    || (act_p0 > 0.0 && act_p1 > 0.0),
                "moe_prep_dn: the clamped activation takes a positive limit and alpha");
    const int64_t size_k = up.size(-1);
    const int64_t rows = row_range.numel();
    TORCH_CHECK(up.scalar_type() == at::kHalf && up.is_contiguous() && up.size(0) >= rows,
                "moe_prep_dn: up must be contiguous fp16 [>=rows, size_k]");
    if (gate.has_value())
        TORCH_CHECK(gate->sizes() == up.sizes() && gate->scalar_type() == at::kHalf &&
                        gate->is_contiguous(), "moe_prep_dn: gate must match up");
    TORCH_CHECK(size_k % 128 == 0 && size_k / 128 <= MOE_PREP_MAX_BLOCKS,
                "moe_prep_dn: size_k must be a multiple of 128 and at most ",
                MOE_PREP_MAX_BLOCKS * 128);
    moe_check_frag(out, scale, rows, size_k, split);
    TORCH_CHECK(row_range_out.numel() == rows, "moe_prep_dn: row tables must hold one per row");
    const at::cuda::OptionalCUDAGuard guard(up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t slots = indices.numel();
    if (slots == 0) return;
    const int64_t* suh_ptr = identity_suh ? nullptr : suh_ptrs.data_ptr<int64_t>();
#define MOE_DN_LAUNCH_BPW(WT, BPW, IDS)                                                        \
    ARBI_PDL_LAUNCH((moe_prep_dn_kernel<WT, BPW, IDS>), dim3((unsigned) slots),                \
                    dim3((unsigned) (moe_prep_warps(size_k) * WARP)), 0, stream,               \
        gate.has_value() ? (const half*) gate->data_ptr() : nullptr,                           \
        (const half*) up.data_ptr(), (int) size_k, indices.data_ptr<int64_t>(),                \
        (const WT*) weights.data_ptr(), slot_pos.data_ptr<int>(), suh_ptr,                     \
        (int8_t*) out.data_ptr(), scale.data_ptr<float>(), (int) rows,                         \
        row_range.data_ptr<float>(), row_range_out.data_ptr<float>(),                          \
        split ? (size_t) (rows * size_k) : 0, (int) act, (float) act_p0, (float) act_p1)
#define MOE_DN_LAUNCH(WT)                                                                      \
    do {                                                                                       \
        if (moe_prep_one_block_per_warp(size_k)) {                                             \
            if (identity_suh) MOE_DN_LAUNCH_BPW(WT, 1, true);                                  \
            else MOE_DN_LAUNCH_BPW(WT, 1, false);                                              \
        } else {                                                                               \
            if (identity_suh) MOE_DN_LAUNCH_BPW(WT, MOE_PREP_BLOCKS_PER_WARP, true);           \
            else MOE_DN_LAUNCH_BPW(WT, MOE_PREP_BLOCKS_PER_WARP, false);                       \
        }                                                                                      \
    } while (0)
    if (weights.scalar_type() == at::kFloat) MOE_DN_LAUNCH(float);
    else if (weights.scalar_type() == at::kBFloat16) MOE_DN_LAUNCH(__nv_bfloat16);
    else if (weights.scalar_type() == at::kHalf) MOE_DN_LAUNCH(half);
    else TORCH_CHECK(false, "moe_prep_dn: weights must be fp32, bf16 or fp16");
#undef MOE_DN_LAUNCH
#undef MOE_DN_LAUNCH_BPW
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_combine(const at::Tensor& y, const at::Tensor& slot_pos, const at::Tensor& row_range,
                 const at::Tensor& out, const c10::optional<at::Tensor>& shared,
                 const c10::optional<at::Tensor>& residual = c10::nullopt)
{
    TORCH_CHECK(y.scalar_type() == at::kHalf && y.is_contiguous() && y.dim() == 2,
                "moe_combine: y must be contiguous fp16 [rows, hidden]");
    TORCH_CHECK(out.is_contiguous() && out.dim() == 2 && out.size(1) == y.size(1),
                "moe_combine: out must be contiguous [tokens, hidden]");
    const int64_t tokens = out.size(0), hidden = out.size(1);
    TORCH_CHECK(hidden % 2 == 0, "moe_combine: hidden must be even");
    TORCH_CHECK(slot_pos.scalar_type() == at::kInt && slot_pos.numel() % std::max<int64_t>(tokens, 1) == 0,
                "moe_combine: slot_pos must be int32 [tokens * top_k]");
    if (shared.has_value())
        TORCH_CHECK(shared->sizes() == out.sizes() && shared->scalar_type() == out.scalar_type() &&
                        shared->is_contiguous(), "moe_combine: shared must match out");
    if (residual.has_value())
        TORCH_CHECK(residual->sizes() == out.sizes() && residual->scalar_type() == out.scalar_type() &&
                        residual->is_contiguous(), "moe_combine: residual must match out");
    const at::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (tokens == 0) return;
    const int top_k = (int) (slot_pos.numel() / tokens);
#define MOE_COMBINE_LAUNCH(O)                                                                  \
    ARBI_PDL_LAUNCH((moe_combine_kernel<O>), dim3((unsigned) tokens), dim3(256), 0, stream,    \
        (const half*) y.data_ptr(), (int) hidden, slot_pos.data_ptr<int>(), top_k,             \
        row_range.data_ptr<float>(), (O*) out.data_ptr(),                                      \
        shared.has_value() ? (const O*) shared->data_ptr() : nullptr,                          \
        residual.has_value() ? (const O*) residual->data_ptr() : nullptr)
    if (out.scalar_type() == at::kBFloat16) MOE_COMBINE_LAUNCH(__nv_bfloat16);
    else if (out.scalar_type() == at::kHalf) MOE_COMBINE_LAUNCH(half);
    else if (out.scalar_type() == at::kFloat) MOE_COMBINE_LAUNCH(float);
    else TORCH_CHECK(false, "moe_combine: out must be bf16, fp16 or fp32");
#undef MOE_COMBINE_LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// A DENSE LINEAR AS ONE EXPERT (int8_split_dense.py): `moe_prep_in_kernel`'s
// ONE instantiation, so the arithmetic of every row is the routed prep's. ONE
// LAUNCH and nothing else on the stream: no layout kernel, no routing or
// pointer tables. `x` is [rows, x_cols] with x_cols <= suh.numel(), the
// contraction's width; rows are padded to whole `tile`-row m-tiles, which is
// the leading dimension of the fragments and of the scale table.
// Returns (A planes, scale, row_range); the split GEMM's ranged epilogue
// (`split_dense_gemm` in the int8 GEMM module) consumes all three.
// ---------------------------------------------------------------------------
std::vector<at::Tensor> moe_dense_prep(const at::Tensor& x, const at::Tensor& suh, int64_t tile,
                                       bool split)
{
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "moe_dense_prep: x must be contiguous 2-D");
    const int64_t rows = x.size(0), x_cols = x.size(1), size_k = suh.numel();
    TORCH_CHECK(suh.scalar_type() == at::kHalf && suh.is_contiguous() && x_cols <= size_k,
                "moe_dense_prep: suh must be contiguous fp16 of at least x's width");
    TORCH_CHECK(size_k % 128 == 0 && size_k / 128 <= MOE_DENSE_PREP_MAX_BLOCKS,
                "moe_dense_prep: size_k must be a multiple of 128 and at most ",
                MOE_DENSE_PREP_MAX_BLOCKS * 128, "; got ", size_k);
    TORCH_CHECK(tile > 0 && tile % 16 == 0, "moe_dense_prep: tile is whole 16-row blocks");
    const auto dev = x.device();
    const int64_t p_pad = (rows + tile - 1) / tile * tile;
    at::Tensor a = at::empty({(split ? 2 : 1) * p_pad * size_k},
                             at::TensorOptions().dtype(at::kChar).device(dev));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    at::Tensor scale = at::empty({size_k / 128, p_pad}, f32);
    at::Tensor row_range = at::empty({p_pad}, f32);
    if (rows == 0) return {a, scale, row_range};
    const at::cuda::OptionalCUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    // Blocks per warp: up to MOE_PREP_MAX_BLOCKS the routed preps' choice (one block a
    // warp below a full CTA, moe_prep_one_block_per_warp, else 2), past it exactly the
    // ceil(blocks / 32) the warp count `moe_prep_warps` picks was sized for, so a wider
    // row loses no warps.
    const int per = (int) ((size_k / 128 + MOE_PREP_MAX_WARPS - 1) / MOE_PREP_MAX_WARPS);
#define MOE_ONE_LAUNCH_BPW(T, BPW)                                                             \
    moe_prep_in_kernel<T, 1, true, BPW><<<(unsigned) rows, moe_prep_warps(size_k) * WARP, 0,   \
                                          stream>>>(                                           \
        (const T*) x.data_ptr(), (int) size_k, nullptr, nullptr, 1,                            \
        (const int64_t*) suh.data_ptr(), nullptr, (int8_t*) a.data_ptr(), nullptr,             \
        scale.data_ptr<float>(), nullptr, (int) p_pad, row_range.data_ptr<float>(),            \
        split ? (size_t) (p_pad * size_k) : 0, (int) x_cols)
#define MOE_ONE_LAUNCH(T)                                                                      \
    do {                                                                                       \
    switch (per)                                                                               \
    {                                                                                          \
        case 0: case 1: case 2:                                                                \
            if (moe_prep_one_block_per_warp(size_k)) MOE_ONE_LAUNCH_BPW(T, 1);                 \
            else MOE_ONE_LAUNCH_BPW(T, MOE_PREP_BLOCKS_PER_WARP);                              \
            break;                                                                             \
        case 3: MOE_ONE_LAUNCH_BPW(T, 3); break;                                               \
        case 4: MOE_ONE_LAUNCH_BPW(T, 4); break;                                               \
        case 5: MOE_ONE_LAUNCH_BPW(T, 5); break;                                               \
        case 6: MOE_ONE_LAUNCH_BPW(T, 6); break;                                               \
        case 7: MOE_ONE_LAUNCH_BPW(T, 7); break;                                               \
        default: MOE_ONE_LAUNCH_BPW(T, MOE_DENSE_PREP_MAX_BLOCKS_PER_WARP); break;             \
    }                                                                                          \
    } while (0)
    static_assert(MOE_PREP_BLOCKS_PER_WARP == 2 && MOE_DENSE_PREP_MAX_BLOCKS_PER_WARP == 8,
                  "the blocks-per-warp switch above names every width between the two");
    if (x.scalar_type() == at::kBFloat16) MOE_ONE_LAUNCH(__nv_bfloat16);
    else if (x.scalar_type() == at::kHalf) MOE_ONE_LAUNCH(half);
    else TORCH_CHECK(false, "moe_dense_prep: x must be bf16 or fp16");
#undef MOE_ONE_LAUNCH
#undef MOE_ONE_LAUNCH_BPW
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {a, scale, row_range};
}
