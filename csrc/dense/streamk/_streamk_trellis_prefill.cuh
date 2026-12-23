// 256x128x64 trellis prefill GEMM: C = H128?(diag(a_scale) A W^T diag(w_scale)), W decoded from the 2D L=16
// trellis in shared memory, int8 MMAs. Each decoded weight tile feeds 256 rows, so the decode is half the work
// per MMA of a 128-row tile; 8 warps of 64x64, one CTA per SM.
//
// The decode writes output column c to MMA column perm_row(c), so each thread's accumulators hold 16 contiguous
// output columns of a row: the epilogue's 128-wide Hadamard runs its first four stages in registers, two over
// lanes and one over the warp pair, and stores whole 128-byte lines. Its rounding sequence is the per-column
// one (a_scale product, stages 0..6, 1/sqrt(128), w_scale, bf16), so the bytes equal a column-at-a-time
// epilogue's.
//
// Whole tiles (dp kernel): each 64-row band of A is loaded and read by one warp pair and each half of B decoded
// and read by one warp quad, handed over through mbarriers whose arrivals come about an iteration before the
// waits. A CTA-wide barrier per K step would stall all eight warps on the slowest; here a warp waits only on
// the producers of what it reads next.
// Stream-K (sk kernel): the K steps of the remaining tiles are shared evenly over at most one wave of CTAs.
// A CTA's first segment may start inside a tile: it stores that partial into the CTA's own slot, in its
// fragment order, and raises the CTA's flag. Each later segment starts at its tile's first K step; one that
// ends inside the tile waits for the higher CTAs holding the rest (their first segments, so no wait chains),
// adds their exact int32 partials and stores the tile, so a cut tile's bytes equal an uncut tile's. It zeroes
// what it read: the slots and flags are the 128x128 kernel's self-zeroing workspace too. Its segments are
// short, so it keeps one CTA barrier per K step, whose prologue costs less than the mbarrier ring's.
//
// Activation forms (ACT): kActRow, one int8 scale a row over the whole K, sums exact in int32 until the
// epilogue; the group forms, a scale per (row, G of K) for G = 128 (kActBlock, as the decode kernels use), 64 or 32,
// so an outlier group no longer coarsens a row's others. For G >= 64 both k steps of a K step chain in one MMA pair
// (an exact int32 sum of 64 products) folded into fp32 accumulators once a K step, fma(scale, I2FP(sum), acc), so 64
// costs what 128 does; G = 32 folds each MMA alone. The pair starts from zero:
// a magic-offset start (a C of 0x4B400000, whose bits read as 1.5 * 2^23 + the sum) would trade the I2FP for an
// FADD, or with the offsets cancelled across a block's two K steps for nothing, but its constant C quad does not
// fit beside the fp32 accumulators and is rebuilt with four MOVs per pair. A stream-K partial is then fp32, added
// by the finisher in CTA order, so the result is deterministic but a cut tile's bytes are no longer an uncut
// tile's.
#pragma once

#include <type_traits>

#include "common/arbi_alu_pipe.cuh"
#include "common/pdl.cuh"
#include "_streamk_out_store.cuh"
#include "_streamk_trellis_zerodrain.cuh"

namespace arbi::streamk::trellis_prefill {

using namespace trellis_detail;

// A 64-byte row holds four 16-byte chunks; XOR-ing the chunk with (row >> 1) & 3 puts the eight rows one
// ldmatrix phase reads on all 32 banks.
__device__ __forceinline__ int swz(int row, int chunk) { return (chunk ^ ((row >> 1) & 3)) << 4; }

constexpr int kTileM = 256;
constexpr int kTileN = 128;
constexpr int kTileK = 64;
constexpr int kThreads = 256;
constexpr int kMIters = 4;  // 16-row MMA rows of a warp's 64
constexpr int kNIters = 8;  // 8-column MMA columns of a warp's 64
constexpr int kGroupM = 8;  // tile rasterization: 8 row tiles share each column tile's weights in L2

// Output column c of a 128-column tile sits at MMA column (B tile row) perm_row(c):
// p = wn*64 + ni*8 + 2t + e  <->  c = wn*64 + t*16 + ni*2 + e.
__host__ __device__ constexpr int perm_row(int c)
{
    return (c & 64) | (((c >> 1) & 7) << 3) | (((c >> 4) & 3) << 1) | (c & 1);
}

// One butterfly stage across lanes or warps, each side keeping half of its 16 values: `lo` is the side whose
// columns have the stage bit clear. x[s] pairs with the partner's p[s]; afterwards x[i] = a + b and
// x[8 + i] = a - b, a the lo side's value.
__device__ __forceinline__ void keep_half(float (&x)[16], const float (&p)[8], bool lo)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float k = lo ? x[i] : x[8 + i];
        // a - b on both sides: negating k - p would turn a +0 difference into -0.
        x[i] = k + p[i];
        x[8 + i] = lo ? k - p[i] : p[i] - k;
    }
}
__device__ __forceinline__ void shfl_stage(float (&x)[16], int mask, bool lo)
{
    float p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = __shfl_xor_sync(0xFFFFFFFFu, lo ? x[8 + i] : x[i], mask);
    keep_half(x, p, lo);
}

constexpr int kActRow = 0;
constexpr int kActBlock = 1;  // a scale per (row, 128 of K)
constexpr int kActB64 = 2;    // per (row, 64 of K): one K step
constexpr int kActB32 = 3;    // per (row, 32 of K): one k step, so each MMA folds alone
template <int ACT>
__host__ __device__ constexpr int act_group() { return ACT == kActBlock ? 128 : ACT == kActB64 ? 64 : ACT == kActB32 ? 32 : 0; }

// The tile's row and column scales, staged with the tile's first loads so the epilogue never waits on global
// memory behind its barriers.
struct Scales {
    float as[kTileM];
    half ws[kTileN];
};
// The per-group forms' row scales and the column scales. A 128-point block's scales sit in two slots by block (the
// one being read and the next); a finer group's ride in their K step's A stage slot (three stages in both kernels'
// group forms), so the stage's barriers cover them too.
template <int ACT>
struct ScalesBlock {
    static constexpr int kSlots = ACT == kActBlock ? 2 : 3;
    static constexpr int kPer = ACT == kActB32 ? 2 : 1;  // groups a K step
    float bs[kSlots][kPer][kTileM];
    half ws[kTileN];
};
template <int ACT>
using ScalesFor = std::conditional_t<ACT == kActRow, Scales, ScalesBlock<ACT>>;
template <int ACT>
using AccFor = std::conditional_t<ACT == kActRow, int, float>;
struct FragOffsets;
struct FragOffsetsC;
template <int ACT>
using FragOffsetsFor = std::conditional_t<ACT == kActRow, FragOffsets, FragOffsetsC>;
template <int ACT, int R_BITS = 0>
__host__ __device__ constexpr bool sk_compact_offsets()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // On Blackwell (sm_120+), FragOffsetsC (2 regs vs 16 regs) frees 14 regs in gemm_sk_kernel,
    // allowing R=6/8/9/10 to run with 0 spills and full-iteration kSkABarrier prefetching.
    if constexpr (ACT == kActRow && (R_BITS == 6 || R_BITS == 8 || R_BITS == 9 || R_BITS == 10)) return true;
#endif
    return ACT != kActRow;
}
template <int ACT, int R_BITS = 0>
using SkFragOffsetsFor = std::conditional_t<sk_compact_offsets<ACT, R_BITS>(), FragOffsetsC, FragOffsets>;

template <class SC>
__device__ __forceinline__ void issue_scales(SC& s, const float* __restrict__ a_scale, const half* __restrict__ w_scale,
                                             int M, int N, int row0, int bn, int tid)
{
    if constexpr (std::is_same_v<SC, Scales>) {
        const int r = row0 + tid;
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(&s.as[tid]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(a_scale + (r < M ? r : 0)), "r"(r < M ? 4 : 0));
    }
    if (tid < kTileN / 8) {
        const int c = bn + tid * 8;
        cp_async_16_pred(&s.ws[tid * 8], w_scale + (c < N ? c : 0), c < N);
    }
}
// Rows [r, r + 4) of group g's scales ([K / G, stride] table) into a slot's rows.
__device__ __forceinline__ void issue_group_scales(float* slot, const float* __restrict__ a_scale, int stride, int g, int M,
                                                   int row0, int r)
{
    const int gr = row0 + r;
    cp_async_16_pred(&slot[r], a_scale + static_cast<int64_t>(g) * stride + (gr < M ? gr : 0), gr < M);
}
// K step `step`'s group scales for rows [r, r + 4): a 128-point block's with its first step in the segment (`first`),
// into slot block & 1; a finer group's every step, into the step's A stage slot.
template <int ACT>
__device__ __forceinline__ void issue_step_scales(ScalesBlock<ACT>& s, const float* __restrict__ a_scale, int stride, int step,
                                                  bool first, int stage, int M, int row0, int r)
{
    if constexpr (ACT == kActBlock) {
        if ((step & 1) == 0 || first) issue_group_scales(s.bs[(step >> 1) & 1][0], a_scale, stride, step >> 1, M, row0, r);
    } else {
        #pragma unroll
        for (int p = 0; p < ScalesBlock<ACT>::kPer; ++p)
            issue_group_scales(s.bs[stage][p], a_scale, stride, step * ScalesBlock<ACT>::kPer + p, M, row0, r);
    }
}
// The warp's row g of MMA row 0 in K step `step`'s first group (a finer form's second group follows kTileM later).
template <int ACT>
__device__ __forceinline__ const float* step_scales(const ScalesBlock<ACT>& s, int step, int stage, int wm, int lane)
{
    return &s.bs[ACT == kActBlock ? (step >> 1) & 1 : stage][0][wm * 64 + (lane >> 2)];
}

// Shared memory the DUAL_HAD epilogue's warp-pair exchange uses, over the pipeline's.
constexpr int kEpiSmem = 4 * 2 * 2 * 2 * 4 * 32 * 16;

// An int accumulator still owes its row scale; a float one (kActBlock, the exact form) carries it.
// When COMPACT_SMEM is true (used by gemm_dp_persist_kernel), rd = 0 and rd = 1 reuse a single 32 KB
// buffer (separated by a pair barrier) so sA[0] and sW_base remain free for next-tile prefetch, and
// C writes use cache-streaming __stcs stores.
template <bool DUAL_HAD, class OutT, bool COMPACT_SMEM = false, class AccT, class SC>
__device__ __forceinline__ void epilogue(
    AccT (&acc)[kMIters][kNIters][4], char* smem, const SC& sc,
    OutT* __restrict__ C, int M, int N, int row0, int bn, int warp, int lane)
{
    constexpr bool kRowScale = std::is_same_v<AccT, int>;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
    if constexpr (!DUAL_HAD) {
        const int col = bn + wn * 64 + t * 16;
        float ws[16];
        {
            const uint4 w0 = *reinterpret_cast<const uint4*>(&sc.ws[wn * 64 + t * 16]);
            const uint4 w1 = *reinterpret_cast<const uint4*>(&sc.ws[wn * 64 + t * 16 + 8]);
            const half* h0 = reinterpret_cast<const half*>(&w0);
            const half* h1 = reinterpret_cast<const half*>(&w1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ws[i] = __half2float(h0[i]);
                ws[8 + i] = __half2float(h1[i]);
            }
        }
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int gr = row0 + wm * 64 + mi * 16 + g + 8 * h;
                // N is a multiple of 16, so a 16-column run is whole or past the end.
                if (gr >= M || col >= N) continue;
                uint32_t o[8];
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    if constexpr (kRowScale) {
                        const float as = sc.as[wm * 64 + mi * 16 + g + 8 * h];
                        o[ni] = out_word2<OutT>(static_cast<float>(acc[mi][ni][2 * h]) * (as * ws[2 * ni]),
                                                static_cast<float>(acc[mi][ni][2 * h + 1]) * (as * ws[2 * ni + 1]));
                    } else {
                        o[ni] = out_word2<OutT>(acc[mi][ni][2 * h] * ws[2 * ni], acc[mi][ni][2 * h + 1] * ws[2 * ni + 1]);
                    }
                }
                uint4* dst = reinterpret_cast<uint4*>(C + static_cast<int64_t>(gr) * N + col);
                if constexpr (COMPACT_SMEM) {
                    __stcs(&dst[0], make_uint4(o[0], o[1], o[2], o[3]));
                    __stcs(&dst[1], make_uint4(o[4], o[5], o[6], o[7]));
                } else {
                    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
                    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
                }
            }
    } else {
        // Column stages 0-3 run in registers, 4-5 across lanes ^1 and ^2, and 6 across the warp pair, which
        // splits by rows: wn 0 finishes row g, wn 1 row g + 8, each over all 128 columns. N is a multiple of
        // 128 (the Hadamard's width), so a tile's columns are all in or all out.
        const bool cols_ok = bn < N;
        uint4 wsr[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) wsr[k] = *reinterpret_cast<const uint4*>(&sc.ws[8 * t + 32 * k]);
        float4* xbuf = reinterpret_cast<float4*>(smem);
        const bool lo = wn == 0;
        const bool upper = g < 4;
        // Two 16-row MMA rows at a time: both go through one exchange, so one pair barrier serves two.
        #pragma unroll
        for (int rd = 0; rd < kMIters / 2; ++rd) {
            if constexpr (COMPACT_SMEM) {
                if (rd > 0) asm volatile("bar.sync %0, 64;\n" :: "r"(1 + wm) : "memory");
            }
            float x[2][2][16];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int mi = 2 * rd + u;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if constexpr (kRowScale) {
                        const float as = sc.as[wm * 64 + mi * 16 + g + 8 * h];
                        // Rounded product, not fused into the first stage's add: the per-column order rounds it.
                        #pragma unroll
                        for (int ni = 0; ni < kNIters; ++ni) {
                            x[u][h][2 * ni] = __fmul_rn(static_cast<float>(acc[mi][ni][2 * h]), as);
                            x[u][h][2 * ni + 1] = __fmul_rn(static_cast<float>(acc[mi][ni][2 * h + 1]), as);
                        }
                    } else {
                        #pragma unroll
                        for (int ni = 0; ni < kNIters; ++ni) {
                            x[u][h][2 * ni] = acc[mi][ni][2 * h];
                            x[u][h][2 * ni + 1] = acc[mi][ni][2 * h + 1];
                        }
                    }
                    #pragma unroll
                    for (int b = 1; b < 16; b <<= 1)
                        #pragma unroll
                        for (int j = 0; j < 16; ++j)
                            if (!(j & b)) {
                                const float a = x[u][h][j], c = x[u][h][j | b];
                                x[u][h][j] = a + c;
                                x[u][h][j | b] = a - c;
                            }
                    shfl_stage(x[u][h], 1, (lane & 1) == 0);
                    shfl_stage(x[u][h], 2, (lane & 2) == 0);
                }
                // Slot s now holds column 8t + s (s < 8) or 32 + 8t + (s - 8), plus 64 * wn.
                float4* mine = COMPACT_SMEM ? (xbuf + ((wm * 2 + u) * 2 + wn) * 128 + lane)
                                            : (xbuf + (((wm * 2 + rd) * 2 + u) * 2 + wn) * 128 + lane);
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    mine[q * 32] = lo ? make_float4(x[u][1][4 * q], x[u][1][4 * q + 1], x[u][1][4 * q + 2], x[u][1][4 * q + 3])
                                      : make_float4(x[u][0][4 * q], x[u][0][4 * q + 1], x[u][0][4 * q + 2], x[u][0][4 * q + 3]);
            }
            asm volatile("bar.sync %0, 64;\n" :: "r"(1 + wm) : "memory");
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int mi = 2 * rd + u;
                const float4* theirs = COMPACT_SMEM ? (xbuf + ((wm * 2 + u) * 2 + (wn ^ 1)) * 128 + lane)
                                                    : (xbuf + (((wm * 2 + rd) * 2 + u) * 2 + (wn ^ 1)) * 128 + lane);
                float p[16];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = theirs[q * 32];
                    p[4 * q] = v.x;
                    p[4 * q + 1] = v.y;
                    p[4 * q + 2] = v.z;
                    p[4 * q + 3] = v.w;
                }
                // Runs k = 0..3: columns 32k + 8t + [0, 8); low outputs (bit 6 clear) fill runs 0-1, high runs 2-3.
                uint32_t run[4][4];
                #pragma unroll
                for (int s = 0; s < 16; s += 2) {
                    float o[2][2];
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float k = lo ? x[u][0][s + e] : x[u][1][s + e], pv = p[s + e];
                        o[0][e] = k + pv;
                        o[1][e] = lo ? k - pv : pv - k;
                    }
                    #pragma unroll
                    for (int hb = 0; hb < 2; ++hb) {
                        const int r = (s >> 3) + 2 * hb, w = (s & 7) >> 1;
                        // Element selects, not a runtime index: that would put wsr on the stack.
                        const uint32_t wv = w == 0 ? wsr[r].x : w == 1 ? wsr[r].y : w == 2 ? wsr[r].z : wsr[r].w;
                        const float w0 = __half2float(__ushort_as_half(static_cast<unsigned short>(wv & 0xFFFFu)));
                        const float w1 = __half2float(__ushort_as_half(static_cast<unsigned short>(wv >> 16)));
                        run[r][w] = out_word2<OutT>((o[hb][0] * kInvSqrt128) * w0, (o[hb][1] * kInvSqrt128) * w1);
                    }
                }
                // Rows g and g ^ 4 (lanes ^ 16) swap runs so that each store covers four rows' whole 128-byte lines.
                const int lrow = row0 + wm * 64 + mi * 16 + g + 8 * wn;
                #pragma unroll
                for (int pq = 0; pq < 2; ++pq) {
                    uint32_t rcv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) rcv[i] = __shfl_xor_sync(0xFFFFFFFFu, upper ? run[2 * pq + 1][i] : run[2 * pq][i], 16);
                    const int col = bn + 64 * pq + (upper ? 8 * t : 32 + 8 * t);
                    const int rA = upper ? lrow : lrow - 4, rB = upper ? lrow + 4 : lrow;
                    const uint4 dA = upper ? make_uint4(run[2 * pq][0], run[2 * pq][1], run[2 * pq][2], run[2 * pq][3])
                                           : make_uint4(rcv[0], rcv[1], rcv[2], rcv[3]);
                    const uint4 dB = upper ? make_uint4(rcv[0], rcv[1], rcv[2], rcv[3])
                                           : make_uint4(run[2 * pq + 1][0], run[2 * pq + 1][1], run[2 * pq + 1][2], run[2 * pq + 1][3]);
                    if constexpr (COMPACT_SMEM) {
                        if (cols_ok && rA < M) __stcs(reinterpret_cast<uint4*>(C + static_cast<int64_t>(rA) * N + col), dA);
                        if (cols_ok && rB < M) __stcs(reinterpret_cast<uint4*>(C + static_cast<int64_t>(rB) * N + col), dB);
                    } else {
                        if (cols_ok && rA < M) *reinterpret_cast<uint4*>(C + static_cast<int64_t>(rA) * N + col) = dA;
                        if (cols_ok && rB < M) *reinterpret_cast<uint4*>(C + static_cast<int64_t>(rB) * N + col) = dB;
                    }
                }
            }
        }
    }
}

// sm_80/sm_89 mbarriers: test_wait only (no try_wait), and arrivals with the default release semantics.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count)
{
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async_u32(uint32_t b_u)
{
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(b_u) : "memory");
}
// Predicated in the asm, so the arrival does not split the caller's basic block.
__device__ __forceinline__ void mbar_arrive_if(uint64_t* b, bool pred)
{
    asm volatile("{\n .reg .pred p;\n .reg .b64 st;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared.b64 st, [%0];\n}\n"
                 :: "r"(smem_u32(b)), "r"(static_cast<int>(pred)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if_u32(uint32_t b_u, bool pred)
{
    asm volatile("{\n .reg .pred p;\n .reg .b64 st;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared.b64 st, [%0];\n}\n"
                 :: "r"(b_u), "r"(static_cast<int>(pred)) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint64_t* b, uint32_t parity)
{
    uint32_t r;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(r) : "r"(smem_u32(b)), "r"(parity) : "memory");
    return r;
}
__device__ __forceinline__ uint32_t mbar_test_u32(uint32_t b_u, uint32_t parity)
{
    uint32_t r;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(r) : "r"(b_u), "r"(parity) : "memory");
    return r;
}
__device__ __forceinline__ void cp_async_16_pred_u32(uint32_t smem_addr, const void* gmem_ptr, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
    (void)smem_addr; (void)gmem_ptr; (void)pred;
#endif
}
__device__ __forceinline__ void st_shared_u4(uint32_t smem_addr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3)
{
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(smem_addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity)
{
    asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}

// Tile rasterization: groups of kGroupM row tiles walk the column tiles together.
__device__ __forceinline__ void tile_origin(int tile, int grid_m, int grid_n, int& row0, int& bn)
{
    const int num_in_group = kGroupM * grid_n;
    const int group_id = tile / num_in_group;
    const int first_m = group_id * kGroupM;
    const int gsm = min(grid_m - first_m, kGroupM);
    const int rem = tile - group_id * num_in_group;
    row0 = (first_m + (rem % gsm)) * kTileM;
    bn = (rem / gsm) * kTileN;
}

// A-fragment and B-fragment ldmatrix offsets of a warp, per k-step of a 64-deep tile.
struct FragOffsets {
    uint32_t a[2][kMIters], b[2][kNIters / 2];
    __device__ __forceinline__ FragOffsets(int wm, int wn, int lane)
    {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                const int r = wm * 64 + mi * 16 + (lane & 15);
                a[ks][mi] = r * kTileK + swz(r, (ks << 1) + (lane >> 4));
            }
            #pragma unroll
            for (int nj = 0; nj < kNIters / 2; ++nj) {
                const int r = wn * 64 + (nj * 2 + (lane >> 4)) * 8 + (lane & 7);
                b[ks][nj] = r * kTileK + swz(r, (ks << 1) + ((lane >> 3) & 1));
            }
        }
    }
    __device__ __forceinline__ uint32_t a_at(int ks, int mi) const { return a[ks][mi]; }
    __device__ __forceinline__ uint32_t b_at(int ks, int nj) const { return b[ks][nj]; }
};
// FragOffsets in two registers: the swizzle of a 16-row MMA row depends only on the lane, so MMA rows sit
// 16 rows (1 KB) apart, and the second k step flips chunk bit 1, address bit 5. The float accumulators of
// kActBlock need the registers; the int form keeps the table, whose schedule its timings were tuned on.
struct FragOffsetsC {
    uint32_t a0, b0;
    __device__ __forceinline__ FragOffsetsC(int wm, int wn, int lane)
    {
        const int ra = wm * 64 + (lane & 15), rb = wn * 64 + (lane >> 4) * 8 + (lane & 7);
        a0 = ra * kTileK + swz(ra, lane >> 4);
        b0 = rb * kTileK + swz(rb, (lane >> 3) & 1);
    }
    __device__ __forceinline__ uint32_t a_at(int ks, int mi) const { return (a0 ^ (ks << 5)) + mi * 16 * kTileK; }
    __device__ __forceinline__ uint32_t b_at(int ks, int nj) const { return (b0 ^ (ks << 5)) + nj * 16 * kTileK; }
};

struct Frags {
    uint32_t a[2][kMIters][4], b[2][kNIters][2];
    template <class Off>
    __device__ __forceinline__ void load(int buf, uint32_t a_base, uint32_t b_base, const Off& off, int ks)
    {
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a[buf][mi][0]), "=r"(a[buf][mi][1]), "=r"(a[buf][mi][2]), "=r"(a[buf][mi][3])
                         : "r"(a_base + off.a_at(ks, mi)));
        #pragma unroll
        for (int nj = 0; nj < kNIters / 2; ++nj)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[buf][2 * nj][0]), "=r"(b[buf][2 * nj][1]), "=r"(b[buf][2 * nj + 1][0]), "=r"(b[buf][2 * nj + 1][1])
                         : "r"(b_base + off.b_at(ks, nj)));
    }
    __device__ __forceinline__ void mma_row(int (&acc)[kMIters][kNIters][4], int buf, int mi) const
    {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni)
            mma_m16n8k32_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a[buf][mi][0], a[buf][mi][1], a[buf][mi][2], a[buf][mi][3], b[buf][ni][0], b[buf][ni][1],
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
    }
};

// A stream-K partial slot holds int32 sums or fp32 bit patterns (0 is 0.0f, so the slots self-zero either way).
__device__ __forceinline__ int bits(int v) { return v; }
__device__ __forceinline__ int bits(float v) { return __float_as_int(v); }
template <class T>
__device__ __forceinline__ T unbits(int v)
{
    if constexpr (std::is_same_v<T, float>) return __int_as_float(v);
    else return v;
}

// kActBlock fragments: every B fragment of both k steps, and A one MMA row (both k steps) at a time in two slots,
// loaded a row ahead so ldmatrix latency hides behind the previous row's MMAs.
struct FragsB {
    uint32_t a[2][2][4], b[2][kNIters][2];
    template <class Off>
    __device__ __forceinline__ void load_a(int slot, uint32_t a_base, const Off& off, int mi)
    {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a[slot][ks][0]), "=r"(a[slot][ks][1]), "=r"(a[slot][ks][2]), "=r"(a[slot][ks][3])
                         : "r"(a_base + off.a_at(ks, mi)));
    }
    template <class Off>
    __device__ __forceinline__ void load_b(uint32_t b_base, const Off& off, int nj)
    {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[ks][2 * nj][0]), "=r"(b[ks][2 * nj][1]), "=r"(b[ks][2 * nj + 1][0]), "=r"(b[ks][2 * nj + 1][1])
                         : "r"(b_base + off.b_at(ks, nj)));
    }
    // Rows g (lo) and g + 8 (hi) of MMA row mi: their scales for the K step's group, and for kActB32 its second k step's.
    struct RowScales {
        float lo, hi, lo1, hi1;
    };
    template <int ACT>
    __device__ __forceinline__ static RowScales row_scales(const float* p, int mi)
    {
        if constexpr (ACT == kActB32) return {p[mi * 16], p[mi * 16 + 8], p[kTileM + mi * 16], p[kTileM + mi * 16 + 8]};
        else return {p[mi * 16], p[mi * 16 + 8], 0.0f, 0.0f};
    }
    __device__ __forceinline__ static void fold(float (&c)[4], const int (&d)[4], float lo, float hi)
    {
        c[0] = fmaf(lo, __int2float_rn(d[0]), c[0]);
        c[1] = fmaf(lo, __int2float_rn(d[1]), c[1]);
        c[2] = fmaf(hi, __int2float_rn(d[2]), c[2]);
        c[3] = fmaf(hi, __int2float_rn(d[3]), c[3]);
    }
    // Output (mi, ni)'s sums, exact int32s, folded in scaled by rows g and g + 8: both k steps' chained into one for a
    // group of 64 or more, each k step's alone for kActB32.
    template <int ACT>
    __device__ __forceinline__ void mma_pair(float (&acc)[kMIters][kNIters][4], int slot, int mi, int ni, const RowScales& s) const
    {
        int d[4];
        mma_m16n8k32_s8(d[0], d[1], d[2], d[3], a[slot][0][0], a[slot][0][1], a[slot][0][2], a[slot][0][3], b[0][ni][0], b[0][ni][1],
                        0, 0, 0, 0);
        if constexpr (ACT == kActB32) {
            fold(acc[mi][ni], d, s.lo, s.hi);
            mma_m16n8k32_s8(d[0], d[1], d[2], d[3], a[slot][1][0], a[slot][1][1], a[slot][1][2], a[slot][1][3], b[1][ni][0],
                            b[1][ni][1], 0, 0, 0, 0);
            fold(acc[mi][ni], d, s.lo1, s.hi1);
        } else {
            mma_m16n8k32_s8(d[0], d[1], d[2], d[3], a[slot][1][0], a[slot][1][1], a[slot][1][2], a[slot][1][3], b[1][ni][0],
                            b[1][ni][1], d[0], d[1], d[2], d[3]);
            fold(acc[mi][ni], d, s.lo, s.hi);
        }
    }
    // MMA row mi (A in slot mi & 1), every output's pair; p: step_scales.
    template <int ACT>
    __device__ __forceinline__ void mma_row(float (&acc)[kMIters][kNIters][4], int mi, const float* p) const
    {
        const RowScales s = row_scales<ACT>(p, mi);
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni) mma_pair<ACT>(acc, mi & 1, mi, ni, s);
    }
};

// Whole-tile kernel rings: A[t] is issued an iteration and a half before it is read, tile t decoded two
// iterations before, and its trellis bytes issued two iterations before that.
constexpr int kDpStagesA = 3;
constexpr int kDpStagesB = 3;
constexpr int kDpRingW = 4;

// Where in the iteration the whole-tile kernel issues 16-byte chunk h (0: chunks 0-7, 1: chunks 8+) of each
// lane's trellis tile: -1 before the first k-step, or after that k-step's MMA row i. The points move ptxas's
// schedule of the whole loop, and the best ones depend on the width; picked per width by timing the 27B's
// projection shapes on sm_89.
template <int R_BITS>
__host__ __device__ constexpr int dp_w_issue_at(int h)
{
    if constexpr (R_BITS == 8) return 2;
    if constexpr (R_BITS == 12) return 3;
    if constexpr (R_BITS >= 9) return h == 0 ? -1 : 1;
    return -1;
}

// Stream-K kernel: decode one quarter of a row after each MMA row, or the last two together after row 2. A
// tail-biting codebook's row 0 takes its lead from the tile's last word, which moves the loop's register schedule,
// so this is picked per width and codebook.
template <int R_BITS, int CODEBOOK>
__host__ __device__ constexpr bool sk_quarter_per_row()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // On Blackwell (sm_120), decoding q2+q3 together on R=6/10 increases register pressure and spills.
    if constexpr (kCbRing<CODEBOOK> && (R_BITS == 6 || R_BITS == 10)) return true;
#endif
    if constexpr (kCbRing<CODEBOOK> && (R_BITS == 6 || R_BITS == 10)) return false;
    return R_BITS != 12;
}

// Which lanes decode which trellis rows and tiles. The column permutation puts the rows a lane group decodes
// on few banks; split, lanes 2i and 2i + 1 take rows of opposite parity and lane bits 1-2 the tile along K, so
// each 8-lane phase of the 16-byte decoded-row stores covers all 32 banks. The stream-K kernel keeps the plain
// order at the widths where the split order's schedule times slower.
__device__ __forceinline__ void decode_lanes(bool split, int lane, int& sub, int& kq)
{
    sub = split ? (((lane >> 3) << 1) | (lane & 1)) : lane & 7;
    kq = split ? (lane >> 1) & 3 : lane >> 3;
}
template <int R_BITS>
__host__ __device__ constexpr bool sk_split_lanes()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // On Blackwell (sm_120+), split lane order on R=8 eliminates STS.128 SMEM bank conflicts in
    // gemm_sk_kernel (at 0 spills with FragOffsetsC), while plain lane order keeps R=6/9 spill-free.
    if constexpr (R_BITS == 8) return true;
    if constexpr (R_BITS == 6 || R_BITS == 9) return false;
#endif
    return R_BITS != 8 && R_BITS != 11;
}

// The whole-tile kernel's A copy: one 32-bit offset from the tile's first A row held across the loop (the four
// chunks' offsets fit 32 bits: 256 rows of K), the four chunks' 64-bit addresses held, or each rebuilt from its row
// at the issue. At the 255-register cap each moves ptxas's schedule of the whole loop; picked per width by timing.
enum DpACopy { kDpAOffset, kDpAHeld, kDpARebuilt };
template <int R_BITS>
__host__ __device__ constexpr DpACopy dp_a_copy()
{
    if constexpr (R_BITS == 6 || R_BITS == 11) return kDpAHeld;
    if constexpr (R_BITS == 12) return kDpARebuilt;
    return kDpAOffset;
}

// When the stream-K row loop issues A[t] (two A stages unless noted), picked per width and codebook by timing with
// the image's nvcc (ptxas's schedule at the register cap moves with the toolkit); the outputs are the same bits:
//   kSkAMid      at the top of step t - 1, so it has half a step to land;
//   kSkABarrier  right after step t - 2's barrier, a whole step;
//   kSkASpread   the same, its four chunks spread over step t - 2's second-half MMA rows;
//   kSkAThree    at the top of step t - 2 into a third A stage, a step and a half.
enum SkASchedule { kSkAMid, kSkABarrier, kSkASpread, kSkAThree };
template <int R_BITS>
__host__ __device__ constexpr SkASchedule sk_a_schedule()
{
    if constexpr (R_BITS == 8) return kSkASpread;
    if constexpr (R_BITS == 9 || R_BITS == 11) return kSkABarrier;
    if constexpr (R_BITS == 7 || R_BITS == 12) return kSkAThree;
    return kSkAMid;
}
// A codebook's choice keeps its width's A stages, which size the kernel's shared memory (sk_smem_bytes).
template <int R_BITS, int CODEBOOK>
__host__ __device__ constexpr SkASchedule sk_a_schedule()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // On Blackwell (sm_120+), FragOffsetsC frees 14 regs so R=8/9/10 run kSkABarrier at 0 spills
    // (full-iteration A prefetch and cp_async_wait_g<1>/<5>, avoiding kSkAMid's cp_async_wait_g<0> drain).
    if constexpr (R_BITS == 8 || R_BITS == 9 || R_BITS == 10) return kSkABarrier;
#endif
    if constexpr (kCbRing<CODEBOOK> && R_BITS == 10) return kSkABarrier;
    return sk_a_schedule<R_BITS>();
}

template <int R_BITS>
__host__ __device__ constexpr int dp_smem_bytes()
{
    constexpr int pipe = kDpStagesA * kTileM * kTileK + kDpStagesB * kTileN * kTileK + kDpRingW * 32 * 16 * R_BITS;
    return pipe > kEpiSmem ? pipe : kEpiSmem;
}
// Total dynamic + static shared memory required by the whole-tile kernel for (R_BITS, ACT).
template <int R_BITS, int ACT>
__host__ __device__ constexpr int dp_total_smem_bytes()
{
    // Total dynamic + static shared memory required by the whole-tile kernel for (R_BITS, ACT).
    // R=8 kActRow pads the per-stage mbarrier stride from 3 to 4 (32B aligned) for LOP3 OR addressing.
    constexpr int bar_stride = (ACT == kActRow && R_BITS == 8) ? 4 : kDpStagesA;
    constexpr int bars = (2 * 4 * bar_stride + 2 * 2 * bar_stride) * 8;
    return dp_smem_bytes<R_BITS>() + 256 + static_cast<int>(sizeof(ScalesFor<ACT>)) + bars;
}
// Whether the whole-tile kernel's dynamic and static shared memory fit the device's opt-in SMEM
// limit (e.g. 99 KiB on sm_86/89/120, 163 KiB on sm_80, 227 KiB on sm_90/100/103).
template <int R_BITS, int ACT>
__host__ __device__ constexpr bool dp_fits(int max_smem_optin = 99 * 1024)
{
    return dp_total_smem_bytes<R_BITS, ACT>() <= max_smem_optin;
}

template <int R_BITS, bool DUAL_HAD, int CODEBOOK, int ACT = kActRow, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(kThreads, 1)
void gemm_dp_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // kActRow [M]; a group form [K / G, a_scale_stride]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int a_scale_stride)
{
    constexpr int kSA = kDpStagesA, kSB = kDpStagesB, kAW = kDpRingW;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int A_ST = kTileM * kTileK;
    constexpr int B_ST = kTileN * kTileK;
    constexpr int W_ST = 32 * kTileBytes;
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + kSA * A_ST);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + kSA * A_ST + kSB * B_ST);
    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) ScalesFor<ACT> sScale;
    // Per warp pair (A band) or quad (B half) and buffer: full = data in, empty = every reader is done with it.
    // Pad stride to 4 (32B aligned) for R=8 kActRow so bar_base | bar_off stays on the ALU pipe (LOP3).
    constexpr int kBarStride = (ACT == kActRow && R_BITS == 8) ? 4 : kSA;
    __shared__ alignas(32) uint64_t bar_a_full[4][kBarStride];
    __shared__ alignas(32) uint64_t bar_a_empty[4][kBarStride];
    __shared__ alignas(32) uint64_t bar_b_full[2][kBarStride];
    __shared__ alignas(32) uint64_t bar_b_empty[2][kBarStride];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    if (tid < 4 * kSA) {
        mbar_init(&bar_a_full[tid / kSA][tid % kSA], 64);
        mbar_init(&bar_a_empty[tid / kSA][tid % kSA], 2);
    } else if (tid >= 32 && tid < 32 + 2 * kSB) {
        mbar_init(&bar_b_full[(tid - 32) / kSB][(tid - 32) % kSB], 4);
        mbar_init(&bar_b_empty[(tid - 32) / kSB][(tid - 32) % kSB], 4);
    }
    // Every warp's first decode reads table entries the other warps wrote.
    __syncthreads();
    const int8_t* lut = kLut ? sLut : nullptr;
    const int nt_total = N >> 4, kt16_total = K >> 4, n_k = K >> 6;
    // Warp (wm, wn) decodes n-subtile 4 wn + wm, whose columns the permutation puts in the B half wn reads.
    int dec_sub, dec_kq;
    decode_lanes(true, lane, dec_sub, dec_kq);
    const int dec_ns = wn * 4 + wm;
    const int dec_tile = dec_ns * 4 + dec_kq;
    const int dec_p0 = perm_row(dec_ns * 16 + dec_sub), dec_p1 = perm_row(dec_ns * 16 + dec_sub + 8);
    const int dec_o0 = dec_p0 * kTileK + swz(dec_p0, dec_kq);
    const int dec_o1 = dec_p1 * kTileK + swz(dec_p1, dec_kq);
    const int pair_tid = ((warp & 1) << 5) | lane;
    const uint32_t sA_u = smem_u32(sA_base);
    const uint32_t sB_u = smem_u32(sB_base);
    const FragOffsetsFor<ACT> off(wm, wn, lane);

    int row0, bn;
    tile_origin(static_cast<int>(blockIdx.x), grid_m, grid_n, row0, bn);
    const int nt_base = bn >> 4;

    // A thread's four A chunks sit 16 rows apart in the tile and in A, under one swizzle.
    const int a_r0 = wm * 64 + (pair_tid >> 2), a_c = pair_tid & 3;
    const uint32_t a_dst0 = static_cast<uint32_t>(a_r0 * kTileK + swz(a_r0, a_c));
    const int8_t* a_src0 = A + static_cast<int64_t>(row0 + a_r0) * K + (a_c << 4);
    const int8_t* a_tile = A + static_cast<int64_t>(row0) * K;
    const uint32_t a_off0 = static_cast<uint32_t>(a_r0) * static_cast<uint32_t>(K) + static_cast<uint32_t>(a_c << 4);
    const int a_rows_in = M - (row0 + a_r0);  // chunk i is in while 16 i < a_rows_in
    auto issue_a = [&](int j, bool wait) {
        if (j >= n_k) return;
        const int s = j % kSA;
        if (wait) mbar_wait(&bar_a_empty[wm][s], ((j / kSA) & 1) ^ 1);
        int8_t* sA = sA_base + s * A_ST;
        const int k_off = j << 6;
        if constexpr (dp_a_copy<R_BITS>() == kDpAOffset) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool in = 16 * i < a_rows_in;
                const uint32_t o = a_off0 + static_cast<uint32_t>(16 * i) * static_cast<uint32_t>(K) + static_cast<uint32_t>(k_off);
                cp_async_16_pred(sA + a_dst0 + i * 16 * kTileK, a_tile + (in ? o : 0u), in);
            }
        } else if constexpr (dp_a_copy<R_BITS>() == kDpAHeld) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool in = 16 * i < a_rows_in;
                cp_async_16_pred(sA + a_dst0 + i * 16 * kTileK, in ? a_src0 + static_cast<int64_t>(16 * i) * K + k_off : A, in);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = pair_tid + i * 64;
                const int r = wm * 64 + (idx >> 2), c = idx & 3, gr = row0 + r;
                cp_async_16_pred(sA + r * kTileK + swz(r, c), A + static_cast<int64_t>(gr < M ? gr : 0) * K + k_off + (c << 4), gr < M);
            }
        }
        // A 128-point block's scales ride with its first K step, so the band's full barrier covers them; its
        // empty barrier, two K steps later, frees the slot they replace.
        if constexpr (ACT != kActRow)
            if (pair_tid < 16) issue_step_scales<ACT>(sScale, a_scale, a_scale_stride, j, false, s, M, row0, wm * 64 + pair_tid * 4);
        mbar_arrive_cp_async(&bar_a_full[wm][s]);
    };
    // One commit group per call, empty past the last tile, so the group counts stay fixed.
    auto issue_w = [&](int j) {
        if (j < n_k) {
            uint8_t* sW = sW_base + (j % kAW) * W_ST;
            const int gn_t = nt_base + dec_ns;
            const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + (j << 2) + dec_kq) * kTileBytes;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ch = dec_sub + h * 8;
                if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
            }
        }
        cp_async_commit_g();
    };
    // One chunk of issue_w's, without the commit.
    auto issue_w_chunk = [&](int j, int h) {
        if (j < n_k) {
            uint8_t* sW = sW_base + (j % kAW) * W_ST;
            const int gn_t = nt_base + dec_ns;
            const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + (j << 2) + dec_kq) * kTileBytes;
            const int ch = dec_sub + h * 8;
            if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
        }
    };
    auto w_tile = [&](int j) { return reinterpret_cast<const uint32_t*>(sW_base + (j % kAW) * W_ST + dec_tile * kTileBytes); };
    auto store_row = [&](int j, int o, const uint32_t (&q)[4]) {
        *reinterpret_cast<uint4*>(sB_base + (j % kSB) * B_ST + o) = make_uint4(q[0], q[1], q[2], q[3]);
    };
    Frags fr;
    auto load_frags = [&](int buf, int j, int ks) {
        fr.load(buf, sA_u + (j % kSA) * A_ST, sB_u + (j % kSB) * B_ST, off, ks);
    };

    AccFor<ACT> acc[kMIters][kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < kMIters; ++mi)
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

    // Commit groups: W[0..kAW-1], A[0], A[1], then per iteration j: W[j + kAW] at its start and A[j + 2] at
    // its middle. Tile t's row r0 is decoded in the second k-step of iteration t - 3 and row r1 in the first
    // of t - 2; both are stored in the middle of t - 2 and read from the middle of t - 1.
    // On sm_90+ (PDL), prefetch constant weights W[0..kAW-1] before waiting on the preceding kernel (prep).
    #pragma unroll
    for (int j = 0; j < kAW; ++j) issue_w(j);
    arbi_pdl_wait();
    issue_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
    issue_a(0, true);
    cp_async_commit_g();
    issue_a(1, true);
    cp_async_commit_g();
    cp_async_wait_g<3>();
    __syncwarp();
    uint32_t q0[4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j), dec_sub), r1(w_tile(j), dec_sub + 8);
        const uint32_t a0[4] = {r0.template quarter<0>(lut), r0.template quarter<1>(lut), r0.template quarter<2>(lut), r0.template quarter<3>(lut)};
        const uint32_t a1[4] = {r1.template quarter<0>(lut), r1.template quarter<1>(lut), r1.template quarter<2>(lut), r1.template quarter<3>(lut)};
        store_row(j, dec_o0, a0);
        store_row(j, dec_o1, a1);
        __syncwarp();
        mbar_arrive_if(&bar_b_full[wn][j], lane == 0 && j < n_k);
    }
    {
        const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(2), dec_sub, LeadOr{});
        q0[0] = r0.template quarter<0>(lut);
        q0[1] = r0.template quarter<1>(lut);
        q0[2] = r0.template quarter<2>(lut);
        q0[3] = r0.template quarter<3>(lut);
    }
    mbar_wait(&bar_a_full[wm][0], 0);
    mbar_wait(&bar_b_full[wn][0], 0);

    if constexpr (ACT == kActRow) {
    load_frags(0, 0, 0);
    if constexpr (R_BITS == 8) {
        // Off-FMA-pipe K-loop for R=8 kActRow: cyclic mod-3 bar_off (0/8/16) + parity induction variables,
        // 32B-aligned mbarrier LOP3 OR addressing, power-of-2 W ring, and running A pointer via arbi_alu_pipe.cuh.
        using namespace arbi::alu;
        const uint32_t bar_ae_u = smem_u32(&bar_a_empty[wm][0]);
        const uint32_t bar_be_u = smem_u32(&bar_b_empty[wn][0]);
        const uint32_t bar_af_u = smem_u32(&bar_a_full[wm][0]);
        const uint32_t bar_bf_u = smem_u32(&bar_b_full[wn][0]);
        const uint32_t a_dst_base = sA_u + a_dst0;
        const uint32_t a_stride16 = alu_shl<4>(static_cast<uint32_t>(K));
        const int8_t* a_cur = a_src0 + 2 * kTileK;
        const uint8_t* sW_tile_ptr = sW_base + dec_tile * kTileBytes;
        const uint32_t sB_o0_u = sB_u + static_cast<uint32_t>(dec_o0);
        const uint32_t sB_o1_u = sB_u + static_cast<uint32_t>(dec_o1);
        uint32_t bar_off0 = 0u, bar_off1 = 8u, bar_off2 = 16u;
        uint32_t par1 = 0u, par2 = 1u;
        uint32_t w_ring = 0u;
        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            fr.load(1, alu_add(sA_u, alu_shl<11>(bar_off0)), alu_add(sB_u, alu_shl<10>(bar_off0)), off, 1);
            uint32_t q1[4];
            {
                const RowDecoder<8, CODEBOOK> r1(reinterpret_cast<const uint32_t*>(sW_tile_ptr + alu_xor(w_ring, 0x2000u)), dec_sub + 8);
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 0, mi);
                    if (mi == 2) issue_w(j + kAW);
                    if (mi == 0) q1[0] = r1.template quarter<0>(lut);
                    if (mi == 1) q1[1] = r1.template quarter<1>(lut);
                    if (mi == 2) {
                        q1[2] = r1.template quarter<2>(lut);
                        q1[3] = r1.template quarter<3>(lut);
                    }
                }
            }
            {
                uint32_t dep = fr.b[1][1][1] ^ fr.b[1][3][1] ^ fr.b[1][5][1] ^ fr.b[1][7][1];
                dep ^= fr.a[1][0][3] ^ fr.a[1][1][3] ^ fr.a[1][2][3] ^ fr.a[1][3][3];
                asm volatile("" :: "r"(dep));
            }
            __syncwarp();
            mbar_arrive_if_u32(alu_or(bar_ae_u, bar_off0), lane == 0);
            mbar_arrive_if_u32(alu_or(bar_be_u, bar_off0), lane == 0);
            {
                const bool need = j + 1 < n_k;
                const uint32_t b_ae2 = alu_or(bar_ae_u, bar_off2), b_be2 = alu_or(bar_be_u, bar_off2);
                const uint32_t b_af1 = alu_or(bar_af_u, bar_off1), b_bf1 = alu_or(bar_bf_u, bar_off1);
                uint32_t ok;
                do {
                    ok = mbar_test_u32(b_ae2, par2) & mbar_test_u32(b_be2, par2);
                    if (need) ok &= mbar_test_u32(b_af1, par1) & mbar_test_u32(b_bf1, par1);
                } while (!ok);
            }
            const uint32_t sB_off2 = alu_shl<10>(bar_off2);
            st_shared_u4(alu_add(sB_o0_u, sB_off2), q0[0], q0[1], q0[2], q0[3]);
            st_shared_u4(alu_add(sB_o1_u, sB_off2), q1[0], q1[1], q1[2], q1[3]);
            __syncwarp();
            mbar_arrive_if_u32(alu_or(bar_bf_u, bar_off2), lane == 0 && j + 2 < n_k);
            if (j + 2 < n_k) {
                const uint32_t sA_dst = alu_add(a_dst_base, alu_shl<11>(bar_off2));
                const int8_t* p = a_cur;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const bool in = 16 * i < a_rows_in;
                    cp_async_16_pred_u32(sA_dst + i * 16 * kTileK, in ? p : A, in);
                    p += a_stride16;
                }
                mbar_arrive_cp_async_u32(alu_or(bar_af_u, bar_off2));
            }
            a_cur += kTileK;
            cp_async_commit_g();
            if (j + 1 < n_k)
                fr.load(0, alu_add(sA_u, alu_shl<11>(bar_off1)), alu_add(sB_u, alu_shl<10>(bar_off1)), off, 0);
            cp_async_wait_g<3>();
            __syncwarp();
            const uint32_t w_ring_next = alu_ring_inc(w_ring, 0x1000u, 0x3000u);
            {
                const RowDecoder<8, CODEBOOK> r0(reinterpret_cast<const uint32_t*>(sW_tile_ptr + alu_xor(w_ring_next, 0x2000u)), dec_sub, LeadOr{});
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 1, mi);
                    if (mi == 0) q0[0] = r0.template quarter<0>(lut);
                    if (mi == 1) q0[1] = r0.template quarter<1>(lut);
                    if (mi == 2) {
                        q0[2] = r0.template quarter<2>(lut);
                        q0[3] = r0.template quarter<3>(lut);
                    }
                }
            }
            w_ring = w_ring_next;
            const uint32_t tmp_b = bar_off0;
            bar_off0 = bar_off1;
            bar_off1 = bar_off2;
            bar_off2 = tmp_b;
            if (bar_off1 == 0u) par1 ^= 1u;
            if (bar_off2 == 0u) par2 ^= 1u;
        }
    } else {
    #pragma unroll 1
    for (int j = 0; j < n_k; ++j) {
        constexpr int kW0 = dp_w_issue_at<R_BITS>(0), kW1 = dp_w_issue_at<R_BITS>(1), kWC = kW0 > kW1 ? kW0 : kW1;
        auto issue_w_at = [&](int at) {
            if constexpr (kW0 == kW1) {
                if (at == kW0) issue_w(j + kAW);
            } else {
                if (at == kW0) issue_w_chunk(j + kAW, 0);
                if (at == kW1) issue_w_chunk(j + kAW, 1);
                if (at == kWC) cp_async_commit_g();
            }
        };
        issue_w_at(-1);
        load_frags(1, j, 1);
        uint32_t q1[4];
        {
            const RowDecoder<R_BITS, CODEBOOK> r1(w_tile(j + 2), dec_sub + 8);
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                fr.mma_row(acc, 0, mi);
                issue_w_at(mi);
                if (mi == 0) q1[0] = r1.template quarter<0>(lut);
                if (mi == 1) q1[1] = r1.template quarter<1>(lut);
                if (mi == 2) {
                    q1[2] = r1.template quarter<2>(lut);
                    q1[3] = r1.template quarter<3>(lut);
                }
            }
        }
        // Tile j's fragments are all in registers (an instruction reading the last of each ldmatrix waits
        // for it), so its A band and B half go back to their producers.
        {
            uint32_t dep = fr.b[1][1][1] ^ fr.b[1][3][1] ^ fr.b[1][5][1] ^ fr.b[1][7][1];
            dep ^= fr.a[1][0][3] ^ fr.a[1][1][3] ^ fr.a[1][2][3] ^ fr.a[1][3][3];
            asm volatile("" :: "r"(dep));
        }
        __syncwarp();
        mbar_arrive_if(&bar_a_empty[wm][j % kSA], lane == 0);
        mbar_arrive_if(&bar_b_empty[wn][j % kSB], lane == 0);
        // The one wait of the iteration, all four conditions in one poll: a loop per barrier splits the block
        // and costs the MMA schedule more than the extra tests. Tile j + 2's buffers are free and j + 1 is in.
        {
            const int jw = j + 2, jr = j + 1;
            const bool need = jr < n_k;
            uint32_t ok;
            do {
                ok = mbar_test(&bar_a_empty[wm][jw % kSA], ((jw / kSA) & 1) ^ 1) & mbar_test(&bar_b_empty[wn][jw % kSB], ((jw / kSB) & 1) ^ 1);
                if (need) ok &= mbar_test(&bar_a_full[wm][jr % kSA], (jr / kSA) & 1) & mbar_test(&bar_b_full[wn][jr % kSB], (jr / kSB) & 1);
            } while (!ok);
        }
        // Unconditional: past the last tile these write a buffer nobody reads again.
        store_row(j + 2, dec_o0, q0);
        store_row(j + 2, dec_o1, q1);
        __syncwarp();
        mbar_arrive_if(&bar_b_full[wn][(j + 2) % kSB], lane == 0 && j + 2 < n_k);
        issue_a(j + 2, false);
        cp_async_commit_g();
        if (j + 1 < n_k) load_frags(0, j + 1, 0);
        // W[j + 3] landed: three groups were committed after it.
        cp_async_wait_g<3>();
        __syncwarp();
        {
            const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j + 3), dec_sub, LeadOr{});
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) {
                fr.mma_row(acc, 1, mi);
                if (mi == 0) q0[0] = r0.template quarter<0>(lut);
                if (mi == 1) q0[1] = r0.template quarter<1>(lut);
                if (mi == 2) {
                    q0[2] = r0.template quarter<2>(lut);
                    q0[3] = r0.template quarter<3>(lut);
                }
            }
        }
    }
    }
    } else {
    // Block form: MMA rows 0-1 of a tile's pairs run before the iteration's wait, rows 2-3 after it; A comes a
    // row ahead, and tile j + 1's B fragments reload as row 3's pairs free them.
    FragsB fb;
    {
        const uint32_t a0 = sA_u, b0 = sB_u;
        #pragma unroll
        for (int nj = 0; nj < kNIters / 2; ++nj) fb.load_b(b0, off, nj);
        fb.load_a(0, a0, off, 0);
    }
    #pragma unroll 1
    for (int j = 0; j < n_k; ++j) {
        issue_w(j + kAW);
        const float* sp = step_scales<ACT>(sScale, j, j % kSA, wm, lane);
        const uint32_t a_cur = sA_u + (j % kSA) * A_ST;
        uint32_t q1[4];
        {
            const RowDecoder<R_BITS, CODEBOOK> r1(w_tile(j + 2), dec_sub + 8);
            fb.load_a(1, a_cur, off, 1);
            fb.template mma_row<ACT>(acc, 0, sp);
            {
                uint32_t dep = 0;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    #pragma unroll
                    for (int nj = 0; nj < kNIters / 2; ++nj) dep ^= fb.b[ks][2 * nj + 1][1];
                asm volatile("" :: "r"(dep));
            }
            __syncwarp();
            mbar_arrive_if(&bar_b_empty[wn][j % kSB], lane == 0);
            q1[0] = r1.template quarter<0>(lut);
            q1[1] = r1.template quarter<1>(lut);
            fb.load_a(0, a_cur, off, 2);
            fb.template mma_row<ACT>(acc, 1, sp);
            q1[2] = r1.template quarter<2>(lut);
            q1[3] = r1.template quarter<3>(lut);
        }
        {
            const int jw = j + 2, jr = j + 1;
            const bool need = jr < n_k;
            uint32_t ok;
            do {
                ok = mbar_test(&bar_a_empty[wm][jw % kSA], ((jw / kSA) & 1) ^ 1) & mbar_test(&bar_b_empty[wn][jw % kSB], ((jw / kSB) & 1) ^ 1);
                if (need) ok &= mbar_test(&bar_a_full[wm][jr % kSA], (jr / kSA) & 1) & mbar_test(&bar_b_full[wn][jr % kSB], (jr / kSB) & 1);
            } while (!ok);
        }
        store_row(j + 2, dec_o0, q0);
        store_row(j + 2, dec_o1, q1);
        __syncwarp();
        mbar_arrive_if(&bar_b_full[wn][(j + 2) % kSB], lane == 0 && j + 2 < n_k);
        issue_a(j + 2, false);
        cp_async_commit_g();
        cp_async_wait_g<3>();
        __syncwarp();
        {
            const bool more = j + 1 < n_k;
            const uint32_t a_nx = sA_u + ((j + 1) % kSA) * A_ST, b_nx = sB_u + ((j + 1) % kSB) * B_ST;
            const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j + 3), dec_sub, LeadOr{});
            fb.load_a(1, a_cur, off, 3);
            fb.template mma_row<ACT>(acc, 2, sp);
            if (more) fb.load_a(0, a_nx, off, 0);
            q0[0] = r0.template quarter<0>(lut);
            q0[1] = r0.template quarter<1>(lut);
            const FragsB::RowScales s3 = FragsB::row_scales<ACT>(sp, 3);
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni) {
                fb.template mma_pair<ACT>(acc, 1, 3, ni, s3);
                if ((ni & 1) && more) fb.load_b(b_nx, off, ni >> 1);
            }
            q0[2] = r0.template quarter<2>(lut);
            q0[3] = r0.template quarter<3>(lut);
        }
        __syncwarp();
        mbar_arrive_if(&bar_a_empty[wm][j % kSA], lane == 0);
    }
    }
    // The epilogue's exchange reuses the pipeline's shared memory.
    cp_async_wait_g<0>();
    __syncthreads();
    epilogue<DUAL_HAD, OutT>(acc, smem_raw, sScale, C, M, N, row0, bn, warp, lane);
    arbi_pdl_release();
}

// Persistent whole-tile kernel for Ada (sm_89) per-row activation scales on deep multi-wave grids
// (e.g. K=2048, >= 8 waves): keeps one CTA per SM and prefetches the next tile's W[0..kAW-1] and A[0]
// into sW_base [72+KB] and sA[0] [0..16KB] before running the 32 KB epilogue on smem_raw + A_ST [16..48KB],
// hiding wave-transition latency behind the epilogue.
template <int R_BITS, bool DUAL_HAD, int CODEBOOK, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(kThreads, 1)
void gemm_dp_persist_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // [M]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int dp_tiles)
{
    constexpr int kSA = kDpStagesA, kSB = kDpStagesB, kAW = kDpRingW;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int A_ST = kTileM * kTileK;
    constexpr int B_ST = kTileN * kTileK;
    constexpr int W_ST = 32 * kTileBytes;
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + kSA * A_ST);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + kSA * A_ST + kSB * B_ST);
    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) ScalesFor<kActRow> sScale;
    constexpr int kBarStride = (R_BITS == 8) ? 4 : kSA;
    __shared__ alignas(32) uint64_t bar_a_full[4][kBarStride];
    __shared__ alignas(32) uint64_t bar_a_empty[4][kBarStride];
    __shared__ alignas(32) uint64_t bar_b_full[2][kBarStride];
    __shared__ alignas(32) uint64_t bar_b_empty[2][kBarStride];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    if (tid < 4 * kSA) {
        mbar_init(&bar_a_full[tid / kSA][tid % kSA], 64);
        mbar_init(&bar_a_empty[tid / kSA][tid % kSA], 2);
    } else if (tid >= 32 && tid < 32 + 2 * kSB) {
        mbar_init(&bar_b_full[(tid - 32) / kSB][(tid - 32) % kSB], 4);
        mbar_init(&bar_b_empty[(tid - 32) / kSB][(tid - 32) % kSB], 4);
    }
    __syncthreads();
    const int8_t* lut = kLut ? sLut : nullptr;
    const int nt_total = N >> 4, kt16_total = K >> 4, n_k = K >> 6;
    int dec_sub, dec_kq;
    decode_lanes(true, lane, dec_sub, dec_kq);
    const int dec_ns = wn * 4 + wm;
    const int dec_tile = dec_ns * 4 + dec_kq;
    const int dec_p0 = perm_row(dec_ns * 16 + dec_sub), dec_p1 = perm_row(dec_ns * 16 + dec_sub + 8);
    const int dec_o0 = dec_p0 * kTileK + swz(dec_p0, dec_kq);
    const int dec_o1 = dec_p1 * kTileK + swz(dec_p1, dec_kq);
    const int pair_tid = ((warp & 1) << 5) | lane;
    const uint32_t sA_u = smem_u32(sA_base);
    const uint32_t sB_u = smem_u32(sB_base);
    const FragOffsets off(wm, wn, lane);

    bool w_prefetched = false;
    #pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < dp_tiles; tile += static_cast<int>(gridDim.x)) {
        int row0, bn;
        tile_origin(tile, grid_m, grid_n, row0, bn);
        const int nt_base = bn >> 4;
        const int a_r0 = wm * 64 + (pair_tid >> 2), a_c = pair_tid & 3;
        const uint32_t a_dst0 = static_cast<uint32_t>(a_r0 * kTileK + swz(a_r0, a_c));
        const int8_t* a_tile = A + static_cast<int64_t>(row0) * K;
        const uint32_t a_off0 = static_cast<uint32_t>(a_r0) * static_cast<uint32_t>(K) + static_cast<uint32_t>(a_c << 4);
        const int a_rows_in = M - (row0 + a_r0);
        auto issue_a = [&](int j, bool wait) {
            if (j >= n_k) return;
            const int s = j % kSA;
            if (wait) mbar_wait(&bar_a_empty[wm][s], ((j / kSA) & 1) ^ 1);
            int8_t* sA = sA_base + s * A_ST;
            const int k_off = j << 6;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool in = 16 * i < a_rows_in;
                const uint32_t o = a_off0 + static_cast<uint32_t>(16 * i) * static_cast<uint32_t>(K) + static_cast<uint32_t>(k_off);
                cp_async_16_pred(sA + a_dst0 + i * 16 * kTileK, a_tile + (in ? o : 0u), in);
            }
            mbar_arrive_cp_async(&bar_a_full[wm][s]);
        };
        auto issue_w = [&](int j) {
            if (j < n_k) {
                uint8_t* sW = sW_base + (j % kAW) * W_ST;
                const int gn_t = nt_base + dec_ns;
                const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + (j << 2) + dec_kq) * kTileBytes;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ch = dec_sub + h * 8;
                    if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
                }
            }
            cp_async_commit_g();
        };
        auto issue_w_chunk = [&](int j, int h) {
            if (j < n_k) {
                uint8_t* sW = sW_base + (j % kAW) * W_ST;
                const int gn_t = nt_base + dec_ns;
                const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + (j << 2) + dec_kq) * kTileBytes;
                const int ch = dec_sub + h * 8;
                if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
            }
        };
        auto w_tile = [&](int j) { return reinterpret_cast<const uint32_t*>(sW_base + (j % kAW) * W_ST + dec_tile * kTileBytes); };
        auto store_row = [&](int j, int o, const uint32_t (&q)[4]) {
            *reinterpret_cast<uint4*>(sB_base + (j % kSB) * B_ST + o) = make_uint4(q[0], q[1], q[2], q[3]);
        };
        Frags fr;
        auto load_frags = [&](int buf, int j, int ks) {
            fr.load(buf, sA_u + (j % kSA) * A_ST, sB_u + (j % kSB) * B_ST, off, ks);
        };

        int acc[kMIters][kNIters][4];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi)
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

        if (!w_prefetched) {
            #pragma unroll
            for (int j = 0; j < kAW; ++j) issue_w(j);
            arbi_pdl_wait();
            issue_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
            issue_a(0, true);
            cp_async_commit_g();
        } else {
            issue_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
        }
        issue_a(1, true);
        cp_async_commit_g();
        cp_async_wait_g<3>();
        __syncwarp();
        uint32_t q0[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j), dec_sub), r1(w_tile(j), dec_sub + 8);
            const uint32_t a0[4] = {r0.template quarter<0>(lut), r0.template quarter<1>(lut), r0.template quarter<2>(lut), r0.template quarter<3>(lut)};
            const uint32_t a1[4] = {r1.template quarter<0>(lut), r1.template quarter<1>(lut), r1.template quarter<2>(lut), r1.template quarter<3>(lut)};
            store_row(j, dec_o0, a0);
            store_row(j, dec_o1, a1);
            __syncwarp();
            mbar_arrive_if(&bar_b_full[wn][j], lane == 0 && j < n_k);
        }
        {
            const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(2), dec_sub, LeadOr{});
            q0[0] = r0.template quarter<0>(lut);
            q0[1] = r0.template quarter<1>(lut);
            q0[2] = r0.template quarter<2>(lut);
            q0[3] = r0.template quarter<3>(lut);
        }
        mbar_wait(&bar_a_full[wm][0], 0);
        mbar_wait(&bar_b_full[wn][0], 0);

        load_frags(0, 0, 0);
        if constexpr (R_BITS == 8) {
            using namespace arbi::alu;
            const uint32_t bar_ae_u = smem_u32(&bar_a_empty[wm][0]);
            const uint32_t bar_be_u = smem_u32(&bar_b_empty[wn][0]);
            const uint32_t bar_af_u = smem_u32(&bar_a_full[wm][0]);
            const uint32_t bar_bf_u = smem_u32(&bar_b_full[wn][0]);
            const uint32_t a_dst_base = sA_u + a_dst0;
            const uint32_t a_stride16 = alu_shl<4>(static_cast<uint32_t>(K));
            const int8_t* a_cur = A + static_cast<int64_t>(row0 + a_r0) * K + (a_c << 4) + 2 * kTileK;
            const int gn_t = nt_base + dec_ns;
            const bool w_in = gn_t < nt_total;
            const uint8_t* w_src = w_main + (static_cast<int64_t>(w_in ? gn_t : 0) * kt16_total + (kAW << 2) + dec_kq) * kTileBytes + dec_sub * 16;
            const uint8_t* sW_tile_ptr = sW_base + dec_tile * kTileBytes;
            const uint32_t sW_dst_u = smem_u32(sW_tile_ptr) + static_cast<uint32_t>(dec_sub << 4);
            const uint32_t sB_o0_u = sB_u + static_cast<uint32_t>(dec_o0);
            const uint32_t sB_o1_u = sB_u + static_cast<uint32_t>(dec_o1);
            uint32_t bar_off0 = 0u, bar_off1 = 8u, bar_off2 = 16u;
            uint32_t par1 = 0u, par2 = 1u;
            uint32_t w_ring = 0u;
            #pragma unroll 1
            for (int j = 0; j < n_k; ++j) {
                fr.load(1, alu_add(sA_u, alu_shl<11>(bar_off0)), alu_add(sB_u, alu_shl<10>(bar_off0)), off, 1);
                uint32_t q1[4];
                {
                    const RowDecoder<8, CODEBOOK> r1(reinterpret_cast<const uint32_t*>(sW_tile_ptr + alu_xor(w_ring, 0x2000u)), dec_sub + 8);
                    #pragma unroll
                    for (int mi = 0; mi < kMIters; ++mi) {
                        fr.mma_row(acc, 0, mi);
                        if (mi == 2) {
                            if (j + kAW < n_k) cp_async_16_pred_u32(alu_add(sW_dst_u, w_ring), w_src, w_in);
                            cp_async_commit_g();
                            w_src += 4 * kTileBytes;
                        }
                        if (mi == 0) q1[0] = r1.template quarter<0>(lut);
                        if (mi == 1) q1[1] = r1.template quarter<1>(lut);
                        if (mi == 2) {
                            q1[2] = r1.template quarter<2>(lut);
                            q1[3] = r1.template quarter<3>(lut);
                        }
                    }
                }
                {
                    uint32_t dep = fr.b[1][1][1] ^ fr.b[1][3][1] ^ fr.b[1][5][1] ^ fr.b[1][7][1];
                    dep ^= fr.a[1][0][3] ^ fr.a[1][1][3] ^ fr.a[1][2][3] ^ fr.a[1][3][3];
                    asm volatile("" :: "r"(dep));
                }
                __syncwarp();
                mbar_arrive_if_u32(alu_or(bar_ae_u, bar_off0), lane == 0);
                mbar_arrive_if_u32(alu_or(bar_be_u, bar_off0), lane == 0);
                {
                    const bool need = j + 1 < n_k;
                    const uint32_t b_ae2 = alu_or(bar_ae_u, bar_off2), b_be2 = alu_or(bar_be_u, bar_off2);
                    const uint32_t b_af1 = alu_or(bar_af_u, bar_off1), b_bf1 = alu_or(bar_bf_u, bar_off1);
                    uint32_t ok;
                    do {
                        ok = mbar_test_u32(b_ae2, par2) & mbar_test_u32(b_be2, par2);
                        if (need) ok &= mbar_test_u32(b_af1, par1) & mbar_test_u32(b_bf1, par1);
                    } while (!ok);
                }
                const uint32_t sB_off2 = alu_shl<10>(bar_off2);
                st_shared_u4(alu_add(sB_o0_u, sB_off2), q0[0], q0[1], q0[2], q0[3]);
                st_shared_u4(alu_add(sB_o1_u, sB_off2), q1[0], q1[1], q1[2], q1[3]);
                __syncwarp();
                mbar_arrive_if_u32(alu_or(bar_bf_u, bar_off2), lane == 0 && j + 2 < n_k);
                if (j + 2 < n_k) {
                    const uint32_t sA_dst = alu_add(a_dst_base, alu_shl<11>(bar_off2));
                    const int8_t* p = a_cur;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const bool in = 16 * i < a_rows_in;
                        cp_async_16_pred_u32(sA_dst + i * 16 * kTileK, in ? p : A, in);
                        p += a_stride16;
                    }
                    mbar_arrive_cp_async_u32(alu_or(bar_af_u, bar_off2));
                }
                a_cur += kTileK;
                cp_async_commit_g();
                if (j + 1 < n_k)
                    fr.load(0, alu_add(sA_u, alu_shl<11>(bar_off1)), alu_add(sB_u, alu_shl<10>(bar_off1)), off, 0);
                cp_async_wait_g<3>();
                __syncwarp();
                const uint32_t w_ring_next = alu_ring_inc(w_ring, 0x1000u, 0x3000u);
                {
                    const RowDecoder<8, CODEBOOK> r0(reinterpret_cast<const uint32_t*>(sW_tile_ptr + alu_xor(w_ring_next, 0x2000u)), dec_sub, LeadOr{});
                    #pragma unroll
                    for (int mi = 0; mi < kMIters; ++mi) {
                        fr.mma_row(acc, 1, mi);
                        if (mi == 0) q0[0] = r0.template quarter<0>(lut);
                        if (mi == 1) q0[1] = r0.template quarter<1>(lut);
                        if (mi == 2) {
                            q0[2] = r0.template quarter<2>(lut);
                            q0[3] = r0.template quarter<3>(lut);
                        }
                    }
                }
                w_ring = w_ring_next;
                const uint32_t tmp_b = bar_off0;
                bar_off0 = bar_off1;
                bar_off1 = bar_off2;
                bar_off2 = tmp_b;
                if (bar_off1 == 0u) par1 ^= 1u;
                if (bar_off2 == 0u) par2 ^= 1u;
            }
        } else {
        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            constexpr int kW0 = dp_w_issue_at<R_BITS>(0), kW1 = dp_w_issue_at<R_BITS>(1), kWC = kW0 > kW1 ? kW0 : kW1;
            auto issue_w_at = [&](int at) {
                if constexpr (kW0 == kW1) {
                    if (at == kW0) issue_w(j + kAW);
                } else {
                    if (at == kW0) issue_w_chunk(j + kAW, 0);
                    if (at == kW1) issue_w_chunk(j + kAW, 1);
                    if (at == kWC) cp_async_commit_g();
                }
            };
            issue_w_at(-1);
            load_frags(1, j, 1);
            uint32_t q1[4];
            {
                const RowDecoder<R_BITS, CODEBOOK> r1(w_tile(j + 2), dec_sub + 8);
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 0, mi);
                    issue_w_at(mi);
                    if (mi == 0) q1[0] = r1.template quarter<0>(lut);
                    if (mi == 1) q1[1] = r1.template quarter<1>(lut);
                    if (mi == 2) {
                        q1[2] = r1.template quarter<2>(lut);
                        q1[3] = r1.template quarter<3>(lut);
                    }
                }
            }
            {
                uint32_t dep = fr.b[1][1][1] ^ fr.b[1][3][1] ^ fr.b[1][5][1] ^ fr.b[1][7][1];
                dep ^= fr.a[1][0][3] ^ fr.a[1][1][3] ^ fr.a[1][2][3] ^ fr.a[1][3][3];
                asm volatile("" :: "r"(dep));
            }
            __syncwarp();
            mbar_arrive_if(&bar_a_empty[wm][j % kSA], lane == 0);
            mbar_arrive_if(&bar_b_empty[wn][j % kSB], lane == 0);
            {
                const int jw = j + 2, jr = j + 1;
                const bool need = jr < n_k;
                uint32_t ok;
                do {
                    ok = mbar_test(&bar_a_empty[wm][jw % kSA], ((jw / kSA) & 1) ^ 1) & mbar_test(&bar_b_empty[wn][jw % kSB], ((jw / kSB) & 1) ^ 1);
                    if (need) ok &= mbar_test(&bar_a_full[wm][jr % kSA], (jr / kSA) & 1) & mbar_test(&bar_b_full[wn][jr % kSB], (jr / kSB) & 1);
                } while (!ok);
            }
            store_row(j + 2, dec_o0, q0);
            store_row(j + 2, dec_o1, q1);
            __syncwarp();
            mbar_arrive_if(&bar_b_full[wn][(j + 2) % kSB], lane == 0 && j + 2 < n_k);
            issue_a(j + 2, false);
            cp_async_commit_g();
            if (j + 1 < n_k) load_frags(0, j + 1, 0);
            cp_async_wait_g<3>();
            __syncwarp();
            {
                const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j + 3), dec_sub, LeadOr{});
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 1, mi);
                    if (mi == 0) q0[0] = r0.template quarter<0>(lut);
                    if (mi == 1) q0[1] = r0.template quarter<1>(lut);
                    if (mi == 2) {
                        q0[2] = r0.template quarter<2>(lut);
                        q0[3] = r0.template quarter<3>(lut);
                    }
                }
            }
        }
        }
        cp_async_wait_g<0>();
        __syncthreads();
        const int next_tile = tile + static_cast<int>(gridDim.x);
        w_prefetched = (next_tile < dp_tiles);
        if (w_prefetched) {
            if (tid < 4 * kSA) {
                mbar_init(&bar_a_full[tid / kSA][tid % kSA], 64);
                mbar_init(&bar_a_empty[tid / kSA][tid % kSA], 2);
            } else if (tid >= 32 && tid < 32 + 2 * kSB) {
                mbar_init(&bar_b_full[(tid - 32) / kSB][(tid - 32) % kSB], 4);
                mbar_init(&bar_b_empty[(tid - 32) / kSB][(tid - 32) % kSB], 4);
            }
            __syncthreads();
            int next_row0, next_bn;
            tile_origin(next_tile, grid_m, grid_n, next_row0, next_bn);
            const int next_nt_base = next_bn >> 4;
            #pragma unroll
            for (int j = 0; j < kAW; ++j) {
                if (j < n_k) {
                    uint8_t* sW = sW_base + (j % kAW) * W_ST;
                    const int gn_t = next_nt_base + dec_ns;
                    const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + (j << 2) + dec_kq) * kTileBytes;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int ch = dec_sub + h * 8;
                        if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
                    }
                }
                cp_async_commit_g();
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = pair_tid + i * 64;
                const int r = wm * 64 + (idx >> 2), c = idx & 3, gr = next_row0 + r;
                cp_async_16_pred(sA_base + r * kTileK + swz(r, c), A + static_cast<int64_t>(gr < M ? gr : 0) * K + (c << 4), gr < M);
            }
            mbar_arrive_cp_async(&bar_a_full[wm][0]);
            cp_async_commit_g();
        }
        epilogue<DUAL_HAD, OutT, true>(acc, smem_raw + A_ST, sScale, C, M, N, row0, bn, warp, lane);
        if (w_prefetched) __syncthreads();
    }
    arbi_pdl_release();
}

// Stream-K kernel rings: two A stages (three in the block form, whose A fragments are read up to the end of
// a K step, and under kSkAThree), trellis bytes four K steps ahead, two decoded B buffers.
constexpr int kSkStagesA = 2;
constexpr int kSkRingW = 4;
template <int R_BITS, int ACT>
__host__ __device__ constexpr int sk_stages_a() { return ACT == kActRow && sk_a_schedule<R_BITS>() != kSkAThree ? kSkStagesA : 3; }

template <int R_BITS, int ACT = kActRow>
__host__ __device__ constexpr int sk_smem_bytes()
{
    constexpr int pipe = sk_stages_a<R_BITS, ACT>() * kTileM * kTileK + kSkRingW * 32 * 16 * R_BITS + 2 * kTileN * kTileK;
    return pipe > kEpiSmem ? pipe : kEpiSmem;
}

template <int R_BITS, bool DUAL_HAD, int CODEBOOK, int ACT = kActRow, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(kThreads, 1)
void gemm_sk_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // kActRow [M]; a group form [K / G, a_scale_stride]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    int* __restrict__ partials_i32,      // [CTAs, 256 * 128] self-zeroing
    int* __restrict__ tile_done,         // [CTAs] self-zeroing flags
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int tile_base,
    int a_scale_stride)
{
    constexpr int SA = sk_stages_a<R_BITS, ACT>();
    constexpr int AW = kSkRingW;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int A_ST = kTileM * kTileK;
    constexpr int B_ST = kTileN * kTileK;
    constexpr int W_ST = 32 * kTileBytes;
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + SA * A_ST);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + SA * A_ST + AW * W_ST);
    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) ScalesFor<ACT> sScale;

    const int tid = threadIdx.x;
    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    // Every warp's first decode reads table entries the other warps wrote.
    __syncthreads();
    arbi_pdl_wait();
    const int8_t* lut = kLut ? sLut : nullptr;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int nt_total = N >> 4, kt16_total = K >> 4, k_tiles = K >> 6;
    // Decode map: warp -> 16-column subtile, lane -> one of its 4 trellis tiles along K and rows dec_sub, dec_sub + 8.
    int dec_sub, dec_kq;
    decode_lanes(sk_split_lanes<R_BITS>(), lane, dec_sub, dec_kq);
    constexpr bool kQuarterPerRow = sk_quarter_per_row<R_BITS, CODEBOOK>();
    const int dec_ns = warp, dec_tile = dec_ns * 4 + dec_kq;
    const int dec_p0 = perm_row(dec_ns * 16 + dec_sub), dec_p1 = perm_row(dec_ns * 16 + dec_sub + 8);
    const int dec_o0 = dec_p0 * kTileK + swz(dec_p0, dec_kq);
    const int dec_o1 = dec_p1 * kTileK + swz(dec_p1, dec_kq);
    const uint32_t sA_u = smem_u32(sA_base);
    const uint32_t sB_u = smem_u32(sB_base);
    const SkFragOffsetsFor<ACT, R_BITS> off(wm, wn, lane);

    const int bid = static_cast<int>(blockIdx.x);
    // This CTA's K steps [w_cur, w_end) of the stream-K tiles' sk_work.
    const int64_t sk_work = static_cast<int64_t>(grid_m * grid_n - tile_base) * k_tiles;
    int64_t w_cur = sk_work * bid / gridDim.x;
    const int64_t w_end = sk_work * (bid + 1) / gridDim.x;
    if (w_cur >= w_end) return;
    #pragma unroll 1
    do {
        const int tile = tile_base + static_cast<int>(w_cur / k_tiles);
        const int kb = static_cast<int>(w_cur % k_tiles);
        const int n_k = static_cast<int>(min(static_cast<int64_t>(k_tiles - kb), w_end - w_cur));
        int row0, bn;
        tile_origin(tile, grid_m, grid_n, row0, bn);
        const int nt_base = bn >> 4;

        auto issue_a = [&](int j) {
            int8_t* sA = sA_base + (j % SA) * A_ST;
            const int k_off = (kb + j) << 6;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * kThreads;
                const int r = idx >> 2, c = idx & 3, gr = row0 + r;
                cp_async_16_pred(sA + r * kTileK + swz(r, c), A + static_cast<int64_t>(gr < M ? gr : 0) * K + k_off + (c << 4), gr < M);
            }
            // A 128-point block's scales ride with its first K step in the segment.
            if constexpr (ACT != kActRow)
                if (tid < kTileM / 4) issue_step_scales<ACT>(sScale, a_scale, a_scale_stride, kb + j, j == 0, j % SA, M, row0, tid * 4);
        };
        auto issue_w = [&](int j) {
            uint8_t* sW = sW_base + (j % AW) * W_ST;
            const int gn_t = nt_base + dec_ns;
            const uint8_t* src = w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + ((kb + j) << 2) + dec_kq) * kTileBytes;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ch = dec_sub + h * 8;
                if (ch < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + ch * 16, src + ch * 16, gn_t < nt_total);
            }
        };
        Frags fr;
        auto load_frags = [&](int buf, int j, int ks) { fr.load(buf, sA_u + (j % SA) * A_ST, sB_u + (j & 1) * B_ST, off, ks); };

        AccFor<ACT> acc[kMIters][kNIters][4];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi)
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

        // Group g holds W[g] and A[g - kAOff]: W[t] is issued AW iterations ahead, A[t] SA - 1 ahead.
        constexpr int kAOff = AW - SA + 1;
        auto issue_group = [&](int g) {
            if (g < n_k) issue_w(g);
            if (g - kAOff >= 0 && g - kAOff < n_k) issue_a(g - kAOff);
            cp_async_commit_g();
        };
        auto w_tile = [&](int t) { return reinterpret_cast<const uint32_t*>(sW_base + (t % AW) * W_ST + dec_tile * kTileBytes); };
        // kSkABarrier, kSkASpread: groups W[j + AW] at the top of step j and A[j + 2] after its barrier, from
        // j = -AW on (empty groups before the first tile), so every wait below counts the same groups.
        constexpr SkASchedule kSched = ACT == kActRow ? sk_a_schedule<R_BITS, CODEBOOK>() : kSkAMid;
        static_assert(ACT != kActRow || (kSched == kSkAThree) == (sk_a_schedule<R_BITS>() == kSkAThree),
                      "a codebook's A schedule keeps its width's A stages");
        constexpr bool kAEarly = kSched == kSkABarrier || kSched == kSkASpread;
        auto issue_wg = [&](int t) {
            if (t < n_k) issue_w(t);
            cp_async_commit_g();
        };
        auto issue_ag = [&](int t) {
            if (t >= 0 && t < n_k) issue_a(t);
            cp_async_commit_g();
        };
        if constexpr (kAEarly) {
            issue_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
            #pragma unroll
            for (int jj = -AW; jj < 0; ++jj) {
                issue_wg(jj + AW);
                issue_ag(jj + 2);
            }
            // A[0] is followed by W[AW - 1] and A[1].
            cp_async_wait_g<2>();
        } else {
            #pragma unroll
            for (int g = 0; g < AW; ++g) {
                if (g == 0) issue_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
                issue_group(g);
            }
            // Tile 0 whole and tile 1's first row before the loop; W[0], W[1] and A[0] (group kAOff) landed.
            cp_async_wait_g<AW - (kAOff > 1 ? kAOff : 1) - 1>();
        }
        __syncwarp();
        {
            const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(0), dec_sub), r1(w_tile(0), dec_sub + 8);
            *reinterpret_cast<uint4*>(sB_base + dec_o0) =
                make_uint4(r0.template quarter<0>(lut), r0.template quarter<1>(lut), r0.template quarter<2>(lut), r0.template quarter<3>(lut));
            *reinterpret_cast<uint4*>(sB_base + dec_o1) =
                make_uint4(r1.template quarter<0>(lut), r1.template quarter<1>(lut), r1.template quarter<2>(lut), r1.template quarter<3>(lut));
            if (1 < n_k) {
                const RowDecoder<R_BITS, CODEBOOK> s0(w_tile(1), dec_sub);
                *reinterpret_cast<uint4*>(sB_base + B_ST + dec_o0) =
                    make_uint4(s0.template quarter<0>(lut), s0.template quarter<1>(lut), s0.template quarter<2>(lut), s0.template quarter<3>(lut));
            }
        }
        __syncthreads();

        if constexpr (ACT == kActRow) {
        load_frags(0, 0, 0);
        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            if constexpr (kAEarly) issue_wg(j + AW);
            else issue_group(j + AW);
            load_frags(1, j, 1);
            // First k-step: row r1 of tile j + 1 (its W landed an iteration ago).
            {
                const bool dec = j + 1 < n_k;
                const RowDecoder<R_BITS, CODEBOOK> r1(w_tile(j + 1), dec_sub + 8);
                uint32_t q[4];
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 0, mi);
                    if (mi == 0) q[0] = r1.template quarter<0>(lut);
                    if (mi == 1) q[1] = r1.template quarter<1>(lut);
                    if (mi == 2) q[2] = r1.template quarter<2>(lut);
                    if (mi == (kQuarterPerRow ? 3 : 2)) q[3] = r1.template quarter<3>(lut);
                }
                if (dec) *reinterpret_cast<uint4*>(sB_base + ((j + 1) & 1) * B_ST + dec_o1) = make_uint4(q[0], q[1], q[2], q[3]);
            }
            if constexpr (kSched == kSkABarrier) {
                // A[j + 1] is followed by W[j + AW]; past the barrier every warp is done with A[j]'s stage.
                cp_async_wait_g<1>();
                __syncthreads();
                issue_ag(j + 2);
                if (j + 1 < n_k) load_frags(0, j + 1, 0);
                // W[j + 2] is followed by A[j], W[j + 3], A[j + 1], W[j + 4] and A[j + 2].
                cp_async_wait_g<5>();
            } else if constexpr (kSched == kSkASpread) {
                cp_async_wait_g<1>();
                __syncthreads();
                if (j + 1 < n_k) load_frags(0, j + 1, 0);
                // A[j + 2] is issued below, so W[j + 2] is followed by one group fewer.
                cp_async_wait_g<4>();
            } else {
                // A[j + 1] is group j + 1 + kAOff.
                cp_async_wait_g<SA - 2>();
                __syncthreads();
                if (j + 1 < n_k) load_frags(0, j + 1, 0);
                // W[j + 2] is group j + 2.
                cp_async_wait_g<AW - 2>();
            }
            __syncwarp();
            // Second k-step: row r0 of tile j + 2, into the buffer tile j's reads have left.
            {
                const bool dec = j + 2 < n_k;
                const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j + 2), dec_sub);
                uint32_t q[4];
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 1, mi);
                    if constexpr (kSched == kSkASpread) {
                        static_assert(kTileM * kTileK / 16 == kMIters * kThreads, "one A chunk per thread per MMA row");
                        // issue_a's chunk mi of A[j + 2].
                        const int ja = j + 2;
                        if (ja < n_k) {
                            const int idx = tid + mi * kThreads;
                            const int r = idx >> 2, c = idx & 3, gr = row0 + r;
                            cp_async_16_pred(sA_base + (ja % SA) * A_ST + r * kTileK + swz(r, c),
                                             A + static_cast<int64_t>(gr < M ? gr : 0) * K + ((kb + ja) << 6) + (c << 4), gr < M);
                        }
                    }
                    if (mi == 0) q[0] = r0.template quarter<0>(lut);
                    if (mi == 1) q[1] = r0.template quarter<1>(lut);
                    if (mi == 2) q[2] = r0.template quarter<2>(lut);
                    if (mi == (kQuarterPerRow ? 3 : 2)) q[3] = r0.template quarter<3>(lut);
                }
                if constexpr (kSched == kSkASpread) cp_async_commit_g();
                if (dec) *reinterpret_cast<uint4*>(sB_base + (j & 1) * B_ST + dec_o0) = make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
        } else {
        // Block form, as the data-parallel kernel's: rows 0-1 of a K step's MMA pairs before the barrier, rows 2-3
        // after it. A is read a row ahead up to the end of the K step, so a third A stage holds it, and A[j + 2]
        // with W[j + 4] are issued only once the barrier has every warp past K step j - 1.
        FragsB fb;
        #pragma unroll
        for (int nj = 0; nj < kNIters / 2; ++nj) fb.load_b(sB_u, off, nj);
        fb.load_a(0, sA_u, off, 0);
        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            const float* sp = step_scales<ACT>(sScale, kb + j, j % SA, wm, lane);
            const uint32_t a_cur = sA_u + (j % SA) * A_ST;
            {
                const bool dec = j + 1 < n_k;
                const RowDecoder<R_BITS, CODEBOOK> r1(w_tile(j + 1), dec_sub + 8);
                uint32_t q[4];
                fb.load_a(1, a_cur, off, 1);
                fb.template mma_row<ACT>(acc, 0, sp);
                q[0] = r1.template quarter<0>(lut);
                q[1] = r1.template quarter<1>(lut);
                fb.load_a(0, a_cur, off, 2);
                fb.template mma_row<ACT>(acc, 1, sp);
                fb.load_a(1, a_cur, off, 3);
                q[2] = r1.template quarter<2>(lut);
                q[3] = r1.template quarter<3>(lut);
                if (dec) *reinterpret_cast<uint4*>(sB_base + ((j + 1) & 1) * B_ST + dec_o1) = make_uint4(q[0], q[1], q[2], q[3]);
            }
            cp_async_wait_g<0>();
            __syncthreads();
            issue_group(j + AW);
            {
                const bool more = j + 1 < n_k, dec = j + 2 < n_k;
                const uint32_t a_nx = sA_u + ((j + 1) % SA) * A_ST, b_nx = sB_u + ((j + 1) & 1) * B_ST;
                const RowDecoder<R_BITS, CODEBOOK> r0(w_tile(j + 2), dec_sub);
                uint32_t q[4];
                fb.template mma_row<ACT>(acc, 2, sp);
                if (more) fb.load_a(0, a_nx, off, 0);
                q[0] = r0.template quarter<0>(lut);
                q[1] = r0.template quarter<1>(lut);
                const FragsB::RowScales s3 = FragsB::row_scales<ACT>(sp, 3);
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni) {
                    fb.template mma_pair<ACT>(acc, 1, 3, ni, s3);
                    if ((ni & 1) && more) fb.load_b(b_nx, off, ni >> 1);
                }
                q[2] = r0.template quarter<2>(lut);
                q[3] = r0.template quarter<3>(lut);
                if (dec) *reinterpret_cast<uint4*>(sB_base + (j & 1) * B_ST + dec_o0) = make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
        }
        cp_async_wait_g<0>();
        __syncthreads();

        bool store_c = true;
        if (kb != 0) {
            // The rest of a lower CTA's tile: its finisher reads this slot in the same thread order.
            int4* dst = reinterpret_cast<int4*>(partials_i32 + static_cast<int64_t>(bid) * (kTileM * kTileN)) + tid;
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi)
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni)
                    __stcg(dst + (mi * kNIters + ni) * kThreads, make_int4(bits(acc[mi][ni][0]), bits(acc[mi][ni][1]), bits(acc[mi][ni][2]), bits(acc[mi][ni][3])));
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(&tile_done[bid], 1);
            store_c = false;
        } else if (n_k < k_tiles) {
            // The tile's last K step lies in CTA c_end's range; CTAs bid + 1 .. c_end hold the rest.
            const int64_t P = gridDim.x;
            const int64_t w_last = static_cast<int64_t>(tile - tile_base + 1) * k_tiles - 1;
            const int c_end = static_cast<int>(((w_last + 1) * P - 1) / sk_work);
            // One thread a part waits on its flag, so the waits overlap rather than chain.
            if (tid < c_end - bid) {
                int* flag = tile_done + bid + 1 + tid;
                int f = 0;
                do {
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(f) : "l"(flag) : "memory");
                } while (f == 0);
                *flag = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int c = bid + 1; c <= c_end; ++c) {
                int4* src = reinterpret_cast<int4*>(partials_i32 + static_cast<int64_t>(c) * (kTileM * kTileN)) + tid;
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        const int4 v = __ldcg(src + (mi * kNIters + ni) * kThreads);
                        __stcg(src + (mi * kNIters + ni) * kThreads, make_int4(0, 0, 0, 0));
                        acc[mi][ni][0] += unbits<AccFor<ACT>>(v.x);
                        acc[mi][ni][1] += unbits<AccFor<ACT>>(v.y);
                        acc[mi][ni][2] += unbits<AccFor<ACT>>(v.z);
                        acc[mi][ni][3] += unbits<AccFor<ACT>>(v.w);
                    }
            }
        }
        if (store_c) epilogue<DUAL_HAD, OutT>(acc, smem_raw, sScale, C, M, N, row0, bn, warp, lane);
        // The next segment's loads overwrite the shared memory this one's epilogue read.
        __syncthreads();
        w_cur += n_k;
    } while (w_cur < w_end);
    arbi_pdl_release();
}

}  // namespace arbi::streamk::trellis_prefill
