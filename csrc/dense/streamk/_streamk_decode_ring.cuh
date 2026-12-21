// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The Stream-K decode ring: the token-generation GEMV (a few rows against a whole weight that is read once, so
// the launch is bound by the weights' DRAM stream and everything else must hide under it), for any weight
// format whose loader satisfies DecodeWeightLoader (_streamk_weight_concept.cuh).
//
// THE WORK IS ONE STREAM OF (128-column tile, 128-deep k step) UNITS, cut into equal contiguous shares,
// one a CTA, as many CTAs as the card holds at once: no wave tail at any shape or rate. A CTA's eight
// warps each take one 16-column strip of the tile and walk the same units.
//
// A WARP NEVER WAITS ON ANOTHER IN THE LOOP. Its weight bytes move with cp.async into a ring of its
// own, STAGES steps deep, so several steps of DRAM reads are in flight per warp without holding a
// register; the ring is the warp's, so a __syncwarp orders it. The activations a share needs are
// staged once (the loader's rotation, then int8 with a scale per 128-point block), by the whole CTA,
// before the loop, while the first steps' weights are already in flight: the one CTA barrier of the launch.
//
// THE LOADER OWNS ONLY THE FORMAT: where a strip's step bytes are, how they unpack to int8 words that
// line up with the staged activation words, how the activations are rotated, and the output's scales.
// Everything else (shares, rings, staging, arrival, scratch) is this file's, so every format gets it.
//
// THREE BODIES (RingBody). DP4A multiplies int8 activation words, one scale per 128-point block, with the
// loader's int8 unpack, row by row. I8_MMA takes the same int8 operands on the tensor cores: the strip's 16
// columns are the A operand of an m16n8k32 MMA and up to eight rows the n8 operand, four MMAs a step whatever
// the rows. F16_MMA, the exact one, keeps the activations in fp16 and the weights at the loader's 16-bit values,
// one m16n8k16 MMA a k16 tile with fp32 sums. The MMA bodies' sums for eight rows cost what one row's do.
//
// EVERY STRIP SEGMENT GOES THROUGH THE TILE'S ZERO-AT-REST SLOT: a warp adds its strip's sums (relaxed
// float atomics) when the segment ends. Once the share is done, a CTA barrier, then warp 0 alone: a lane per
// tile counts the CTA's k steps on the tile's arrival counter (TrellisRange's protocol), side by side, and the
// warp finishes each tile whose count it completed (K / 128 steps), then re-zeroes the slot and the counter.
// The other warps prefetch the next launch's share heads and exit. The count's release fence waits for every
// memory operation outstanding, in-flight weight steps included, so an arrival inside the loop would stall the
// stream; at the end of the share nothing is in flight. One arrival a CTA rather than one a warp keeps the
// share's last tail, a chain of L2 round trips that nothing hides at the small shapes, to a single counter
// update per tile, and one warp finishing the few tiles a share completes costs less than a second barrier
// to deal their rows over the warps.
#pragma once

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/pdl.cuh"
#include "_streamk_out_store.cuh"
#include "_streamk_weight_concept.cuh"

namespace arbi::streamk {

enum class RingBody { DP4A, I8_MMA, F16_MMA };

namespace ring {

constexpr int kWarps = 8;

// Where a launch's units lie: a unit (128-column tile ``tile``, 128-deep step ``kt``) is ``chunks`` runs of
// ``chunk_lines`` 128-byte lines, ``chunk_stride`` bytes apart, from w + tile * tile_stride + kt * kt_stride.
// The loader that reads those weights says so (its heads_layout).
struct HeadsLayout {
    const uint8_t* w = nullptr;
    int64_t tile_stride = 0;
    int64_t kt_stride = 0;
    int64_t chunk_stride = 0;
    int chunks = 0;
    int chunk_lines = 0;
};

// The next ring launch's share heads: the first ``units`` units of each of its ``grid`` shares. Once a share's
// own loads are done its idle warps pull them into L2, so that launch's first steps, which nothing ahead of them
// hides, read L2 instead of DRAM. ``at.w`` null: nothing to prefetch.
struct NextHeads {
    HeadsLayout at;
    int nk = 0;      // K / 128
    int total = 0;   // its units
    int grid = 0;    // its CTAs
    int units = 0;
};

// The heads' lines dealt evenly over this launch's CTAs, then over the ``nthreads`` threads from ``t``.
__device__ __forceinline__ void prefetch_heads(const NextHeads& nx, int cid, int G, int t, int nthreads)
{
    const int per_unit = nx.at.chunks * nx.at.chunk_lines;
    const int lines = nx.grid * nx.units * per_unit;
    const int lo = static_cast<int>(static_cast<int64_t>(cid) * lines / G);
    const int hi = static_cast<int>(static_cast<int64_t>(cid + 1) * lines / G);
    for (int idx = lo + t; idx < hi; idx += nthreads) {
        const int line = idx % nx.at.chunk_lines, rest = idx / nx.at.chunk_lines;
        const int chunk = rest % nx.at.chunks, head = rest / nx.at.chunks;
        const int p = head % nx.units, c = head / nx.units;
        const int u = static_cast<int>(static_cast<int64_t>(c) * nx.total / nx.grid) + p;
        if (u >= nx.total) continue;
        const int tile = u / nx.nk, kt = u - tile * nx.nk;
        const uint8_t* a = nx.at.w + tile * nx.at.tile_stride + kt * nx.at.kt_stride + chunk * nx.at.chunk_stride +
            line * 128;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
    }
}

// The ring's cp.async groups. No "memory" clobber: the __syncwarp after each wait orders the warp's reads of
// the stage it waited for.
__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// A CTA's k steps on a tile's arrival counter; returns the count before them. The barriers around it release
// the CTA's partial sums and acquire the earlier arrivals'.
__device__ __forceinline__ int arrive(int& counter, int count)
{
    cuda::atomic_ref<int, cuda::thread_scope_device> done(counter);
    return done.fetch_add(count, cuda::memory_order_acq_rel);
}

// Activation blocks a warp reads from L2 at once while the CTA stages them.
constexpr int kStageBatch = 4;

template <int STEP_BYTES, int STAGES>
__host__ __device__ constexpr int ring_bytes() { return kWarps * STAGES * STEP_BYTES; }

// Staged activations: each row's int8 128-point blocks (32 words) and their scales (or group affine metadata);
// or, EXACT, each row's fp16 blocks (64 words), rows f16_row_words apart.
__host__ __device__ constexpr int f16_row_words(int slots) { return slots * 64 + 16; }
__host__ __device__ constexpr int act_bytes(int rows, int slots, bool f16 = false, int meta_floats = 1)
{
    return f16 ? rows * f16_row_words(slots) * 4 : rows * slots * (128 + 4 * meta_floats);
}

template <typename Loader>
__host__ __device__ constexpr int loader_act_meta_floats()
{
    if constexpr (requires { Loader::kActMetaFloats; }) return Loader::kActMetaFloats;
    else return 1;
}

template <typename Loader>
__host__ __device__ constexpr bool loader_group_affine()
{
    if constexpr (requires { Loader::kGroupAffine; }) return Loader::kGroupAffine;
    else return false;
}

__device__ __forceinline__ uint64_t evict_first_policy()
{
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

// Read-once weight bytes: evict-first in L2, so they do not push out the activations and partials.
__device__ __forceinline__ void cp_async16_stream(void* dst, const void* src, uint64_t pol)
{
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "l"(pol));
}

// A warp's copy of ``BYTES`` contiguous bytes into its ring stage, 16 a lane at a time.
template <int BYTES>
__device__ __forceinline__ void copy_run(uint8_t* dst, const uint8_t* src, int lane, uint64_t pol)
{
    constexpr int kVec = BYTES / 16;
    static_assert(BYTES % 16 == 0, "a ring run is whole 16-byte vectors");
    #pragma unroll
    for (int j = 0; j < (kVec + 31) / 32; ++j) {
        const int v = lane + 32 * j;
        if (kVec % 32 == 0 || v < kVec)
            cp_async16_stream(reinterpret_cast<uint4*>(dst) + v, reinterpret_cast<const uint4*>(src) + v, pol);
    }
}

// One 128-point block of one row, a lane's four points (already rotated if the format rotates): int8 with
// the block's absmax scale. ``q`` is the lane's word, the bytes of its points in order.
__device__ __forceinline__ uint32_t quant_word(float v0, float v1, float v2, float v3, float& scale)
{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
    const uint32_t p01 = __byte_perm(static_cast<uint32_t>(__float2int_rn(v0 * inv)), static_cast<uint32_t>(__float2int_rn(v1 * inv)), 0x0040u);
    const uint32_t p23 = __byte_perm(static_cast<uint32_t>(__float2int_rn(v2 * inv)), static_cast<uint32_t>(__float2int_rn(v3 * inv)), 0x0040u);
    scale = amax * (1.0f / 127.0f);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ void bf16x4(uint64_t raw, float& v0, float& v1, float& v2, float& v3)
{
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    const float2 f1 = __bfloat1622float2(*(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1));
    v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
}

// One row's fp16 128-point block in the order its MMA operand reads it: k16 tile j's words for lane (g, t), the
// n8 operand's k slots 2t, 2t + 1 (h 0) and 2t + 8, 2t + 9 (h 1), sit at f16_word(j, t, h), so a lane takes tiles
// 2p and 2p + 1 as one 16-byte vector at p * 16 + t * 4. Which k of the tile a slot holds is the loader's (its
// unpack_strip_f16 puts the same k there): any order of k gives the same dot product. The row stride
// (f16_row_words) is 16 words off a multiple of 32, so rows g and g + 1, which one quarter warp reads together,
// fall on disjoint banks.
__host__ __device__ constexpr int f16_word(int j, int t, int h) { return (j >> 1) * 16 + t * 4 + (j & 1) * 2 + h; }

__device__ __forceinline__ uint32_t f16x2(float a, float b)
{
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Launch shape: as many CTAs as the card holds at once (up to MINB a SM), and the activation blocks the
// longest share needs. A share's smem grows with its length, so the plan backs off a CTA a SM at a time
// until the occupancy it assumed is the one it gets.
struct Plan {
    int grid;
    int slots;
    int smem;
};

// ``static_bytes``: the kernel's own static shared memory, which counts against the default 48 KB with the plan's.
// A plan depends on nothing but its arguments and the device, so each is worked out once (the device's opt-in limit
// and the kernel's occupancy are driver queries) and a launch reads it back. A kernel's dynamic shared memory limit
// only ever rises, so every plan made for it stays launchable.
template <typename KernelT>
inline Plan plan(KernelT kernel, int ring, int static_bytes, int rows, int N, int K, int sms, int max_per_sm,
                 bool exact = false, int meta_floats = 1)
{
    using Key = std::tuple<const void*, int, int, int, int, int, int, int, int, bool, int>;
    static std::mutex mu;
    static std::map<Key, Plan> plans;
    static std::map<std::pair<const void*, int>, int> smem_limit;
    int dev = 0;
    cudaGetDevice(&dev);
    const void* fn = reinterpret_cast<const void*>(kernel);
    const Key key{fn, dev, ring, static_bytes, rows, N, K, sms, max_per_sm, exact, meta_floats};
    std::lock_guard<std::mutex> lock(mu);
    if (const auto it = plans.find(key); it != plans.end()) return it->second;
    auto allow = [&](int smem) {
        int& limit = smem_limit[{fn, dev}];
        if (smem + static_bytes > 48 * 1024 && smem > limit) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            limit = smem;
        }
    };
    const int nk = K >> 7;
    const int total = ((N + 127) >> 7) * nk;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    Plan out{0, 0, 0};
    for (int per_sm = max_per_sm; per_sm >= 1; --per_sm) {
        const int grid = std::min(total, sms * per_sm);
        const int slots = std::min(nk, (total + grid - 1) / grid);
        const int smem = ring + act_bytes(rows, slots, exact, meta_floats);
        // Fewer CTAs stage longer shares: past the block's limit no lower occupancy launches either.
        if (smem + static_bytes > optin) break;
        int occ = 0;
        allow(smem);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 256, smem);
        out = Plan{grid, slots, smem};
        if (occ >= per_sm) break;
    }
    plans.emplace(key, out);
    return out;
}

// Fewer than 16 units a SM: every CTA's share is a few steps long, so a launch's fixed costs (the activations'
// staging, the arrival chain, another kernel's separate prep or tail) weigh most.
inline bool short_shares(int N, int K, int sms) { return ((N + 127) >> 7) * (K >> 7) < 16 * sms; }

// Units of each share head the previous ring launch prefetches for this one.
constexpr int kNextHeadUnits = 3;

// The share heads of a ring launch of N x K whose weights lie as ``at`` says, as its launcher plans them at
// full occupancy.
inline NextHeads next_heads(const HeadsLayout& at, int N, int K, int sms)
{
    const int nk = K >> 7, total = (N >> 7) * nk;
    const int per_sm = short_shares(N, K, sms) ? 3 : 4;
    return NextHeads{at, nk, total, std::min(total, sms * per_sm), kNextHeadUnits};
}

}  // namespace ring

// Activations prepared ahead (PREP), read straight from L1/L2 by every warp: they take no shared memory, so the
// CTAs a SM holds do not fall with the rows or the share's length. The int8 body reads the rows its loader's
// stage_act_i8 would stage, [rows][K] int8 with a scale per (row, 128-point block) at [K / 128][stride] (the
// trellis preps' form, _streamk_trellis_prep_block.cuh); the exact body each row's 128-point blocks rotated and in
// fp16 in the loader's slot order, [rows][K / 128][64] words (streamk_decode_ring_prep_kernel's).
template <typename Loader>
    requires DecodeWeightLoader<Loader>
__global__ __launch_bounds__(32) void streamk_decode_ring_prep_kernel(
    const __nv_bfloat16* __restrict__ X, const Loader loader, uint32_t* __restrict__ out, int K)
{
    const int kt = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y), lane = static_cast<int>(threadIdx.x);
    const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(X + static_cast<int64_t>(m) * K + (kt << 7) + (lane << 2)));
    loader.stage_act_f16(raw, kt, lane, out + (static_cast<int64_t>(m) * (K >> 7) + kt) * 64);
}

// The int8 bodies' rows prepared as their loader stages them: [rows][K / 4] words, scales [K / 128][stride].
template <typename Loader>
    requires DecodeWeightLoader<Loader>
__global__ __launch_bounds__(32) void streamk_decode_ring_prep_i8_kernel(
    const __nv_bfloat16* __restrict__ X, const Loader loader, uint32_t* __restrict__ out, float* __restrict__ scales,
    int K, int stride)
{
    const int kt = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y), lane = static_cast<int>(threadIdx.x);
    const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(X + static_cast<int64_t>(m) * K + (kt << 7) + (lane << 2)));
    loader.stage_act_i8(raw, kt, lane, out + (static_cast<int64_t>(m) * K >> 2) + kt * 32, scales + kt * stride + m);
}

template <typename Loader>
inline constexpr bool kLoaderDirectWarpFinish = [] {
    if constexpr (requires { Loader::kDirectWarpFinish; }) {
        return Loader::kDirectWarpFinish && Loader::kColStride == 1;
    } else {
        return false;
    }
}();

template <typename Loader, int MF, int STAGES, int MINB, RingBody BODY = RingBody::DP4A, bool PREP = false,
          typename OutT = __nv_bfloat16, typename InT = __nv_bfloat16>
    requires DecodeWeightLoader<Loader>
__global__ __launch_bounds__(256, MINB) void streamk_decode_ring_kernel(
    const InT* __restrict__ X,            // [MF, K] raw BF16/FP16 (PREP: prepared rows)
    const Loader loader,
    float* __restrict__ partials,         // [N/128, MF, 128] zero at rest
    int* __restrict__ tile_done,          // [N/128] zero at rest
    OutT* __restrict__ C,                 // [MF, N] bf16, or fp16 (_streamk_out_store.cuh)
    int N,
    int K,
    int total,                            // (N / 128) * (K / 128) units
    int slots_max,                        // activation blocks a share can need: min(K / 128, ceil(total / grid))
    ring::NextHeads next,
    const float* __restrict__ xs,         // PREP int8: the rows' scales, [K / 128, xs_stride]
    int xs_stride,
    int rows,                             // PREP: the rows present, up to MF; staged launches carry MF
    int pdl_mode = 1)                     // 0=off, 1=late release, 2=pre-epilogue release, 3=enter (early release)
{
    constexpr int kStep = Loader::kStripStepBytes;
    constexpr bool EXACT = BODY == RingBody::F16_MMA;
    extern __shared__ __align__(16) uint8_t smem_ring[];
    uint32_t* sX = reinterpret_cast<uint32_t*>(smem_ring + ring::ring_bytes<kStep, STAGES>());
    float* sS = reinterpret_cast<float*>(sX + MF * slots_max * 32);
    const int rstride = ring::f16_row_words(slots_max);
    // Prepared rows may be fewer than the build's MF: one build then serves every row count up to it, the rows
    // past `rows` reading zeros and publishing nothing. Staged rows are always MF, so that build folds the bound.
    const int mrows = PREP ? rows : MF;
    __shared__ typename Loader::Tables tables;
    constexpr bool kDirectWarp = kLoaderDirectWarpFinish<Loader> && BODY == RingBody::DP4A;
    constexpr bool kWholeTileFast = kDirectWarp || (MF == 1 && !PREP && BODY == RingBody::DP4A);
    constexpr int kDirectSmem = (!kDirectWarp && MF == 1 && !PREP && BODY == RingBody::DP4A) ? 128 : 1;
    __shared__ float sOut[kDirectSmem];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nk = K >> 7;
    const int G = static_cast<int>(gridDim.x);
    const int cid = static_cast<int>(blockIdx.x);
    const int u0 = static_cast<int>(static_cast<int64_t>(cid) * total / G);
    const int u1 = static_cast<int>(static_cast<int64_t>(cid + 1) * total / G);
    const int nunits = u1 - u0;
    if (nunits <= 0) return;
    const int tile0 = u0 / nk;
    const int kt_first = u0 - tile0 * nk;
    const int slots = min(nk, nunits);

    const uint64_t pol = ring::evict_first_policy();
    uint8_t* ring_w = smem_ring + warp * STAGES * kStep;
    typename Loader::StripCursor cur = loader.strip_cursor(tile0, warp, kt_first, K);
    auto issue_next = [&](int stage) {
        loader.load_strip_step(ring_w + stage * kStep, cur, lane, pol);
        cur.advance(nk);
    };
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nunits) issue_next(s);
        ring::cp_async_commit();
    }

    loader.init_tables(tables, tid);
    // Programmatic Dependent Launch (sm_90+): constant weight prefetches and codebook table load
    // above overlap with the previous kernel's tail; wait here before reading X.
    if (pdl_mode == 3) {
        arbi_pdl_enter();
    } else {
        arbi_pdl_wait();
    }
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(X);
    if constexpr (!PREP) {
        const int items = MF * slots;
        for (int base = warp; base < items; base += ring::kWarps * ring::kStageBatch) {
            uint64_t raw[ring::kStageBatch];
            #pragma unroll
            for (int j = 0; j < ring::kStageBatch; ++j) {
                const int item = min(base + j * ring::kWarps, items - 1);
                const int m = item / slots;
                const int sl = item - m * slots;
                const int kt = kt_first + sl - (kt_first + sl >= nk ? nk : 0);
                raw[j] = __ldg(reinterpret_cast<const uint64_t*>(X + static_cast<int64_t>(m) * K + (kt << 7) + (lane << 2)));
            }
            #pragma unroll
            for (int j = 0; j < ring::kStageBatch; ++j) {
                const int item = base + j * ring::kWarps;
                if (item < items) {
                    const int m = item / slots;
                    const int sl = item - m * slots;
                    const int kt = kt_first + sl - (kt_first + sl >= nk ? nk : 0);
                    if constexpr (EXACT) {
                        loader.stage_act_f16(raw[j], kt, lane, sX + m * rstride + sl * 64);
                    } else {
                        constexpr int kMeta = ring::loader_act_meta_floats<Loader>();
                        loader.stage_act_i8(raw[j], kt, lane, sX + (m * slots_max + sl) * 32,
                                            sS + (m * slots_max + sl) * kMeta);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int c0 = warp * 16 + Loader::strip_col(lane);
    float facc0[MF], facc1[MF];
    #pragma unroll
    for (int m = 0; m < MF; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }
    int tile = tile0;
    int kt = kt_first;
    int sl = 0;

    // One row of a tile whose count this CTA completed: every strip's sums are in the slot.
    auto finish_row = [&](int t, int m) {
        float4* p = reinterpret_cast<float4*>(partials + (static_cast<int64_t>(t) * MF + m) * 128) + lane;
        const int col = t * 128 + (lane << 2);
        const float4 v = __ldcg(p);
        __stcg(p, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        loader.finish4(v0, v1, v2, v3, col, lane);
        OutT* dst = C + static_cast<int64_t>(m) * N + col;
        if (col + 3 < N) {
            out_store2(dst, v0, v1);
            out_store2(dst + 2, v2, v3);
        } else if (col < N) {
            const float vals[4] = {v0, v1, v2, v3};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (col + e < N) dst[e] = out_cast<OutT>(vals[e]);
            }
        }
    };

    // The MMA bodies: rows 8 rg .. 8 rg + 7's sums, lane (g, t) holding columns g, g + 8 of rows 8 rg + 2t, 2t + 1.
    constexpr int kRowGroups = (MF + 7) / 8;
    float cacc[kRowGroups][4];
    #pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) cacc[rg][0] = cacc[rg][1] = cacc[rg][2] = cacc[rg][3] = 0.0f;
    const int gq = lane >> 2, tq = lane & 3;

    int iacc0[MF], iacc1[MF];
    #pragma unroll 1
    for (int i = 0; i < nunits; ++i) {
        ring::cp_async_wait<STAGES - 2>();
        __syncwarp();
        if (i + STAGES - 1 < nunits) issue_next((i + STAGES - 1) % STAGES);
        ring::cp_async_commit();

        const uint8_t* stage = ring_w + (i % STAGES) * kStep;
        if constexpr (BODY == RingBody::I8_MMA) {
            // Lane (g, t) reads row g's words i8mma_b_word(t, 0) .. +3 and i8mma_b_word(t, 1) .. +3 of the block:
            // MMA p's n8 operand is the pair 2p, 2p + 1 of those eight.
            uint32_t bw[kRowGroups][8];
            #pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg) {
                const int row = rg * 8 + gq;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (row < mrows) {
                        if constexpr (PREP) v = __ldg(reinterpret_cast<const uint4*>(xp + (static_cast<int64_t>(row) * K >> 2) + kt * 32 + Loader::i8mma_b_word(tq, h)));
                        else v = *reinterpret_cast<const uint4*>(sX + (row * slots_max + sl) * 32 + Loader::i8mma_b_word(tq, h));
                    }
                    bw[rg][4 * h] = v.x; bw[rg][4 * h + 1] = v.y; bw[rg][4 * h + 2] = v.z; bw[rg][4 * h + 3] = v.w;
                }
            }
            int iacc[kRowGroups][4];
            #pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg) iacc[rg][0] = iacc[rg][1] = iacc[rg][2] = iacc[rg][3] = 0;
            #pragma unroll
            for (int pm = 0; pm < 4; ++pm) {
                uint32_t a[4];
                loader.unpack_strip_i8mma(stage, tables, lane, pm, a);
                #pragma unroll
                for (int rg = 0; rg < kRowGroups; ++rg) ring::mma_s8(iacc[rg], a, bw[rg][2 * pm], bw[rg][2 * pm + 1]);
            }
            #pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg) {
                const int r0 = rg * 8 + 2 * tq;
                float s0 = 0.0f, s1 = 0.0f;
                if constexpr (PREP) {
                    if (r0 < mrows) s0 = __ldg(xs + kt * xs_stride + r0);
                    if (r0 + 1 < mrows) s1 = __ldg(xs + kt * xs_stride + r0 + 1);
                } else {
                    if (r0 < MF) s0 = sS[r0 * slots_max + sl];
                    if (r0 + 1 < MF) s1 = sS[(r0 + 1) * slots_max + sl];
                }
                cacc[rg][0] = fmaf(static_cast<float>(iacc[rg][0]), s0, cacc[rg][0]);
                cacc[rg][1] = fmaf(static_cast<float>(iacc[rg][1]), s1, cacc[rg][1]);
                cacc[rg][2] = fmaf(static_cast<float>(iacc[rg][2]), s0, cacc[rg][2]);
                cacc[rg][3] = fmaf(static_cast<float>(iacc[rg][3]), s1, cacc[rg][3]);
            }
        }
        if constexpr (EXACT) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint4 b[kRowGroups][2];
                #pragma unroll
                for (int rg = 0; rg < kRowGroups; ++rg) {
                    const int row = rg * 8 + gq;
                    if constexpr (PREP) {
                        const uint4* src = reinterpret_cast<const uint4*>(xp + (static_cast<int64_t>(row) * nk + kt) * 64 + half * 32 + tq * 4);
                        b[rg][0] = row < mrows ? __ldg(src) : make_uint4(0u, 0u, 0u, 0u);
                        b[rg][1] = row < mrows ? __ldg(src + 4) : make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        const uint4* src = reinterpret_cast<const uint4*>(sX + row * rstride + sl * 64 + half * 32 + tq * 4);
                        b[rg][0] = row < MF ? src[0] : make_uint4(0u, 0u, 0u, 0u);
                        b[rg][1] = row < MF ? src[4] : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t a[4];
                    loader.unpack_strip_f16(stage, tables, lane, half * 4 + jj, a);
                    #pragma unroll
                    for (int rg = 0; rg < kRowGroups; ++rg) {
                        const uint4& v = b[rg][jj >> 1];
                        ring::mma_f16(cacc[rg], a, (jj & 1) ? v.z : v.x, (jj & 1) ? v.w : v.y);
                    }
                }
            }
        }
        if constexpr (BODY != RingBody::DP4A) {
            if (kt == nk - 1 || i == nunits - 1) {
                float* part = partials + static_cast<int64_t>(tile) * MF * 128 + warp * 16 + gq;
                #pragma unroll
                for (int rg = 0; rg < kRowGroups; ++rg) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int row = rg * 8 + 2 * tq + (e & 1);
                        if (row < mrows) atomicAdd(part + row * 128 + (e >> 1) * 8, cacc[rg][e]);
                        cacc[rg][e] = 0.0f;
                    }
                }
            }
            if (++kt == nk) { kt = 0; ++tile; }
            if (++sl == nk) sl = 0;
            continue;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t q0[4], q1[4];
            loader.unpack_strip_i8(stage, tables, lane, half, q0, q1);
            const int aw = Loader::act_word(lane, half);
            #pragma unroll
            for (int m = 0; m < MF; ++m) {
                uint4 a = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (PREP) {
                    if (m < mrows) a = __ldg(reinterpret_cast<const uint4*>(xp + (static_cast<int64_t>(m) * K >> 2) + kt * 32 + aw));
                } else {
                    a = *reinterpret_cast<const uint4*>(sX + (m * slots_max + sl) * 32 + aw);
                }
                int i0 = 0, i1 = 0;
                i0 = __dp4a(static_cast<int>(a.x), static_cast<int>(q0[0]), i0);
                i0 = __dp4a(static_cast<int>(a.y), static_cast<int>(q0[1]), i0);
                i0 = __dp4a(static_cast<int>(a.z), static_cast<int>(q0[2]), i0);
                i0 = __dp4a(static_cast<int>(a.w), static_cast<int>(q0[3]), i0);
                i1 = __dp4a(static_cast<int>(a.x), static_cast<int>(q1[0]), i1);
                i1 = __dp4a(static_cast<int>(a.y), static_cast<int>(q1[1]), i1);
                i1 = __dp4a(static_cast<int>(a.z), static_cast<int>(q1[2]), i1);
                i1 = __dp4a(static_cast<int>(a.w), static_cast<int>(q1[3]), i1);
                iacc0[m] = half ? iacc0[m] + i0 : i0;
                iacc1[m] = half ? iacc1[m] + i1 : i1;
            }
        }
        if constexpr (ring::loader_group_affine<Loader>()) {
            loader.template accumulate_group_dp4a<MF>(stage, sS, slots_max, sl, lane, iacc0, iacc1, facc0, facc1);
        } else {
            #pragma unroll
            for (int m = 0; m < MF; ++m) {
                const float sc = PREP ? (m < mrows ? __ldg(xs + kt * xs_stride + m) : 0.0f) : sS[m * slots_max + sl];
                facc0[m] = fmaf(static_cast<float>(iacc0[m]), sc, facc0[m]);
                facc1[m] = fmaf(static_cast<float>(iacc1[m]), sc, facc1[m]);
            }
        }

        if (kt == nk - 1 || i == nunits - 1) {
            #pragma unroll
            for (int m = 0; m < MF; ++m) {
                facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], Loader::kSumXor0);
                facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], Loader::kSumXor1);
                facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], Loader::kSumXor0);
                facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], Loader::kSumXor1);
            }
            if constexpr (kWholeTileFast) {
                if (kt == nk - 1 && i >= nk - 1) {
                    if constexpr (kDirectWarp) {
                        // Zero-sync, zero-atomic warp-local whole-tile epilogue: each warp owns its
                        // 16 columns and writes directly to C with no __syncthreads() or sOut traffic.
                        if ((lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
                            const int col = tile * 128 + c0;
                            #pragma unroll
                            for (int m = 0; m < MF; ++m) {
                                if (m < mrows) {
                                    float v0 = facc0[m], v1 = facc1[m];
                                    loader.finish2(v0, v1, col);
                                    OutT* dst = C + static_cast<int64_t>(m) * N + col;
                                    if (col + 1 < N) {
                                        out_store2(dst, v0, v1);
                                    } else if (col < N) {
                                        dst[0] = out_cast<OutT>(v0);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int m = 0; m < MF; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }
                    } else {
                        // Whole-tile zero-atomic fast path with cross-warp finish4 (e.g. dual Hadamard):
                        // write directly to C via 512B sOut with zero global partial atomics and
                        // zero tile_done traffic.
                        if ((lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
                            sOut[c0] = facc0[0];
                            sOut[c0 + Loader::kColStride] = facc1[0];
                        }
                        __syncthreads();
                        if (warp == 0) {
                            const float4 v = reinterpret_cast<const float4*>(sOut)[lane];
                            const int col = tile * 128 + (lane << 2);
                            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
                            loader.finish4(v0, v1, v2, v3, col, lane);
                            OutT* dst = C + col;
                            if (col + 3 < N) {
                                out_store2(dst, v0, v1);
                                out_store2(dst + 2, v2, v3);
                            } else if (col < N) {
                                const float vals[4] = {v0, v1, v2, v3};
                                #pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    if (col + e < N) dst[e] = out_cast<OutT>(vals[e]);
                                }
                            }
                        }
                        facc0[0] = 0.0f;
                        facc1[0] = 0.0f;
                        if (i < nunits - 1) __syncthreads();
                    }
                    if (++kt == nk) { kt = 0; ++tile; }
                    if (++sl == nk) sl = 0;
                    continue;
                }
            }
            float* part = partials + static_cast<int64_t>(tile) * MF * 128;
            if ((lane & (Loader::kSumXor0 | Loader::kSumXor1)) == 0) {
                #pragma unroll
                for (int m = 0; m < MF; ++m) {
                    if (m < mrows) {
                        atomicAdd(part + m * 128 + c0, facc0[m]);
                        atomicAdd(part + m * 128 + c0 + Loader::kColStride, facc1[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MF; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }
        }
        if (++kt == nk) { kt = 0; ++tile; }
        if (++sl == nk) sl = 0;
    }
    ring::cp_async_wait<0>();
    if constexpr (kWholeTileFast) {
        if (kt_first == 0 && (u1 % nk) == 0) {
            // Every tile in this share was finished directly via the whole-tile path.
            if (pdl_mode == 1 || pdl_mode == 2) arbi_pdl_release();
            if (warp != 0 && next.at.w != nullptr) ring::prefetch_heads(next, cid, G, tid - 32, 256 - 32);
            return;
        }
    }
    if (pdl_mode == 2) arbi_pdl_release();
    // One lane per tile of the share arrives with the CTA's step count there; the arrivals run side by side.
    __syncthreads();
    if (warp != 0) {
        if (pdl_mode == 1) arbi_pdl_release();
        if (next.at.w != nullptr) ring::prefetch_heads(next, cid, G, tid - 32, 256 - 32);
        return;
    }
    const int tile_last = (u1 - 1) / nk;
    for (int tb = tile0; tb <= tile_last; tb += 32) {
        const int t = tb + lane;
        bool last = false;
        if (t <= tile_last) {
            const int cnt = min(u1, (t + 1) * nk) - max(u0, t * nk);
            if constexpr (kWholeTileFast) {
                if (cnt < nk) last = ring::arrive(tile_done[t], cnt) + cnt == nk;
            } else {
                last = ring::arrive(tile_done[t], cnt) + cnt == nk;
            }
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, last);
        while (mask) {
            const int tf = tb + __ffs(mask) - 1;
            mask &= mask - 1;
            #pragma unroll
            for (int m = 0; m < MF; ++m) {
                if (m < mrows) finish_row(tf, m);
            }
            if (lane == 0) tile_done[tf] = 0;
        }
    }
    if (pdl_mode == 1) arbi_pdl_release();
}

// ROWS rows of N x K: stream-K over the card, two ring stages a warp, four CTAs a SM, or three on short shares,
// where the fixed costs weigh more than a fourth CTA's extra loads in flight. From five rows the build is the
// three-CTA one: launch_trellis_decode takes the ring there only on short shares, and the register file over
// three CTAs keeps those rows' sums and decode state live, where four CTAs' budget serialises them.
template <typename Loader, int ROWS, RingBody BODY = RingBody::DP4A, bool PREP = false,
          typename OutT = __nv_bfloat16, typename InT = __nv_bfloat16>
    requires DecodeWeightLoader<Loader>
[[nodiscard]] inline bool launch_decode_ring(
    const Loader& loader, const InT* X, float* partials, int* tile_done, OutT* C, int N, int K,
    int sms, cudaStream_t stream, const ring::NextHeads& next = {}, const float* xs = nullptr, int xs_stride = 0,
    int rows = ROWS)
{
    constexpr int kStages = 2, kMinBlocks = ROWS >= 5 && BODY == RingBody::DP4A ? 3 : 4;
    auto kernel = streamk_decode_ring_kernel<Loader, ROWS, kStages, kMinBlocks, BODY, PREP, OutT, InT>;
    const int per_sm = ring::short_shares(N, K, sms) ? 3 : 4;
    constexpr int kDirectSmemBytes =
        (!kLoaderDirectWarpFinish<Loader> && ROWS == 1 && !PREP && BODY == RingBody::DP4A) ? 512 : 4;
    const ring::Plan pl = ring::plan(kernel, ring::ring_bytes<Loader::kStripStepBytes, kStages>(),
        static_cast<int>(sizeof(typename Loader::Tables) + kDirectSmemBytes),
        PREP ? 0 : ROWS, N, K, sms, per_sm, BODY == RingBody::F16_MMA, ring::loader_act_meta_floats<Loader>());
    if (pl.grid == 0) return false;
    const int num_tiles = (N + 127) >> 7;
    const int nk = K >> 7;
    const int total = num_tiles * nk;
    // Programmatic Dependent Launch (sm_90+): on short shares (< 16 units/SM), release dependents
    // immediately after waiting (arbi_pdl_enter) so the next kernel's CTAs pre-launch onto idle SMs
    // and prefetch constant weights; on long shares, release right before the epilogue so dependents
    // overlap the arrival/finish tail without sitting resident during the mainloop. When PDL is
    // active, skip ring::prefetch_heads (redundant with PDL weight prefetches and delays CTA exit).
    static const bool use_pdl = ::arbi_pdl::kernel_waits((const void*)kernel);
    const int pdl_mode = use_pdl ? (ring::short_shares(N, K, sms) ? 3 : 2) : 0;
    const ring::NextHeads eff_next = use_pdl ? ring::NextHeads{} : next;
    ::arbi_pdl::launch_as(use_pdl, kernel, dim3(pl.grid), dim3(256), pl.smem, stream,
                          X, loader, partials, tile_done, C, N, K, total, pl.slots, eff_next,
                          xs, xs_stride, PREP ? rows : ROWS, pdl_mode);
    return true;
}

// `rows` (up to the build's ROWS) prepared upstream, at a CTA budget the caller measured: `per_sm` CTAs a SM, the
// build's register budget MINB. A CTA reading prepared rows stages nothing, so fewer, longer shares pay there:
// fewer share ends are fewer partial-sum atomics and arrivals. int8 rows come with their scales (xs, [K / 128,
// xs_stride]); fp16 rows (F16_MMA) are streamk_decode_ring_prep_kernel's and carry none.
template <typename Loader, int ROWS, RingBody BODY, int MINB, int STAGES = 2, typename OutT = __nv_bfloat16>
    requires DecodeWeightLoader<Loader>
[[nodiscard]] inline bool launch_decode_ring_prepped(
    const Loader& loader, const void* prepared, const float* xs, int xs_stride, int rows, float* partials,
    int* tile_done, OutT* C, int N, int K, int sms, int per_sm, cudaStream_t stream,
    const ring::NextHeads& next = {})
{
    if (rows < 1 || rows > ROWS) return false;
    auto kernel = streamk_decode_ring_kernel<Loader, ROWS, STAGES, MINB, BODY, true, OutT>;
    const ring::Plan pl = ring::plan(kernel, ring::ring_bytes<Loader::kStripStepBytes, STAGES>(),
        static_cast<int>(sizeof(typename Loader::Tables)), 0, N, K, sms, per_sm, BODY == RingBody::F16_MMA);
    if (pl.grid == 0) return false;
    static const bool use_pdl = ::arbi_pdl::kernel_waits((const void*)kernel);
    const int pdl_mode = use_pdl ? (ring::short_shares(N, K, sms) ? 3 : 2) : 0;
    const ring::NextHeads eff_next = use_pdl ? ring::NextHeads{} : next;
    ::arbi_pdl::launch_as(use_pdl, kernel, dim3(pl.grid), dim3(256), pl.smem, stream,
                          reinterpret_cast<const __nv_bfloat16*>(prepared), loader, partials,
                          tile_done, C, N, K, (N >> 7) * (K >> 7), pl.slots, eff_next, xs, xs_stride,
                          rows, pdl_mode);
    return true;
}

}  // namespace arbi::streamk
