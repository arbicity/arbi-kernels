// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// exl3_moe_coop2 kernels (see exl3_moe_coop2.cuh for the scheme). Templated on a WEIGHT-FORMAT
// POLICY P (`arbi::wf::WeightFormat`, kernels/weight_format/weight_format.cuh;
// docs/design/weight-format-policy.md): the kernels stream P::kTileWords words per 16x16 tile
// through the per-warp rings and ask P only what the words mean (`dq_frags`), and run the
// 128-wide rotations around the GEMMs only when P::kRotates. Instantiated per rate code and
// codebook as `Exl3TrellisMmaPolicy<R2, CB>` by the extension's `_skinny_gemm_exl3_moe_{k,h}*.cu`
// units.
//
// THE EXL3 FORMAT COMES FROM THE CODEC CORE and nothing else (docs/design/exl3-native.md §4.2):
// the policy's `decode_b` takes the trellis states from `exl3_codec::lane_windows_x2`
// (`codec/trellis.cuh`) and the fp16 weights from `exl3_codec::decode2` (`codec/codebook.cuh`),
// and the 128-wide rotation is `exl3_had128::exl3_had_128_f32` (`exl3/csrc/exl3_had128.cuh`,
// the one butterfly every EXL3 kernel runs; D1). It used to read exllamav3's own `exl3_dq.cuh` /
// `codebook.cuh` / `hadamard_inner.cuh` (vendored at v1.6.6); the codec core restates them
// operation for operation, so the decoded fragments and the outputs were bit-identical; the
// kernels are now held to the fp32 mixture of the CPU-decoded experts
// (tests/test_exl3_half_rate_kernels_gpu.py). The format is turboderp's (exllamav3, MIT; see
// NOTICE and LICENSE.upstream beside this directory).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "common/had128.cuh"
#include "common/glu_clamped.cuh"
#include "common/pdl.cuh"
#include "moe/arbi_moe_decode_params.cuh"
#include "format/weight_format.cuh"
#include "common/cp_async.cuh"
#include "common/warp_reduce.cuh"

namespace exl3_moe_coop2_ns {

// The routed combine accumulates in fp32. A row-parallel shared expert can
// supply its fp16 output directly, including the last partial-width vector.
__device__ __forceinline__ void add_shared_half(const half* src, int cols,
                                                float& a, float& b, float& c, float& d)
{
    if (cols > 0) a += __half2float(src[0]);
    if (cols > 1) b += __half2float(src[1]);
    if (cols > 2) c += __half2float(src[2]);
    if (cols > 3) d += __half2float(src[3]);
}

__device__ __forceinline__ void add_bf16_4(const __nv_bfloat16* src, int cols,
                                           float& a, float& b, float& c, float& d)
{
    if (cols > 0) a += __bfloat162float(src[0]);
    if (cols > 1) b += __bfloat162float(src[1]);
    if (cols > 2) c += __bfloat162float(src[2]);
    if (cols > 3) d += __bfloat162float(src[3]);
}

// ---- the few PTX wrappers this kernel issues (sm_80+, D2) ------------------------------------
template <typename T, int n>
struct Vec
{
    T elems[n];
    __device__ T& operator[](int i) { return elems[i]; }
};

using FragB = Vec<half2, 2>;   // one m16n8k16 B (or half an A) operand: four fp16
using FragC = Vec<float, 4>;   // one m16n8k16 fp32 accumulator

__host__ __device__ constexpr int ceil_div(int x, int size) { return (x + size - 1) / size; }

//: 16 bytes global -> shared, L2-cached only.
__device__ __forceinline__ void cp_async(void* smem_ptr, const void* glob_ptr)
{
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("{\n   cp.async.cg.shared.global [%0], [%1], %2;\n}\n" ::"r"(smem), "l"(glob_ptr),
                 "n"(16));
}

//: The same copy with an evict-first L2 policy: a weight slice is read once.
__device__ __forceinline__ void cp_async_stream(void* smem_ptr, const void* glob_ptr)
{
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "   .reg .b64 p;\n"
        "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
        "}\n" ::"r"(smem), "l"(glob_ptr), "n"(16));
}

__device__ __forceinline__ void cp_async_fence() { asm volatile("cp.async.commit_group;\n" ::); }

template <int n>
__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

__device__ __forceinline__ float tanh_opt(float x)
{
    float r;
    asm("tanh.approx.f32 %0,%1; \n\t" : "=f"(r) : "f"(x));
    return r;
}

//: Optional policy traits (default to EXL3's exact behavior so EXL3 SASS is unchanged).
template <class P>
__host__ __device__ constexpr bool policy_has_suh()
{
    if constexpr (requires { P::kHasSuh; }) return P::kHasSuh;
    else return P::kRotates;
}

template <class P>
__host__ __device__ constexpr bool policy_always_out_had()
{
    if constexpr (requires { P::kAlwaysOutHad; }) return P::kAlwaysOutHad;
    else return P::kRotates;
}

template <class P>
__host__ __device__ constexpr bool policy_n_major()
{
    if constexpr (requires { P::kNMajor; }) return P::kNMajor;
    else return false;
}

//: One k16 slice of WNT column tiles: lane `lane`'s two B fragments of the 16x16 tile at `tile`
//: (P::kTileWords words, `tensor_core_perm` order), decoded by the format policy P
//: (`arbi::wf::WeightFormat`) and placed as the m16n8k16 B fragment of each n8 half
//: (`arbi::wf::b_frag_k16`): `f0` holds positions 8 lane .. 8 lane + 3, `f1` the next four. A
//: policy with a `decode_b` reads the tile in place through it; any other is fetched by the shared
//: lane rule (`arbi::wf::lane_words`) and decoded by `P::decode`.
template <class P>
__device__ __forceinline__ void dq_frags(const uint32_t* tile, int lane, const void* table,
                                         FragB& f0, FragB& f1)
{
    static_assert(arbi::wf::WeightFormat<P>, "coop2 takes a weight-format policy");
    static_assert(P::kOperand == arbi::wf::Operand::kFp16 && P::kGroupK == 0 && P::kTableBytes <= 512,
                  "the coop2 MMA is f16 x f16 into fp32, with no scale-group fold and at most a 512B table");
    uint32_t v[4];
    if constexpr (requires { P::decode_b(tile, lane, table, v); })
        P::decode_b(tile, lane, table, v);
    else if constexpr (requires { P::decode_b(tile, lane, v); })
        P::decode_b(tile, lane, v);
    else
    {
        uint32_t w[3];
        int off0;
        arbi::wf::lane_words<P>(lane, [&] (int j) { return tile[j]; }, w, off0);
        P::decode(w, off0, table, v);
    }
    uint32_t b0[2], b1[2];
    arbi::wf::b_frag_k16(v, 0, b0);
    arbi::wf::b_frag_k16(v, 1, b1);
    f0[0] = *reinterpret_cast<const half2*>(&b0[0]);
    f0[1] = *reinterpret_cast<const half2*>(&b0[1]);
    f1[0] = *reinterpret_cast<const half2*>(&b1[0]);
    f1[1] = *reinterpret_cast<const half2*>(&b1[1]);
}

constexpr int NW = 8;                           // warps per block
constexpr int THREADS = NW * 32;
constexpr int WNT = 2;                          // 16-column tiles per warp
constexpr int GCOLS = NW * WNT * 16;            // columns per group
constexpr int RMAX = 16;                        // slots per run (MMA rows)
constexpr int KC = 128;                         // k chunk: one Hadamard block
constexpr int SPC = KC / 16;                    // k slices per chunk
constexpr int AST = KC + 8;                     // staged operand row stride (halves), bank-padded
constexpr int SMAX = MOE_COOP2_MAX_SLOTS;
constexpr int EMAX = MOE_COOP2_MAX_EXPERTS;
constexpr int RING_BYTES = 2048;                // weight ring per warp: RING_SLICES slices at 8 bits
constexpr float R_SCALE = exl3_had128::HAD_R_SCALE;  // 1/sqrt(128)

static_assert(GCOLS == MOE_COOP2_GROUP_COLS, "group width mismatch");

//: Words one k16 slice of a warp's WNT column tiles takes in its ring.
template <class P> __host__ __device__ constexpr int slice_words() { return WNT * P::kTileWords; }
// Slices a warp keeps in flight: 4 at every width. More only lengthens the cp.async prologue each
// unit pays before its first decode (units are few per block at decode sizes), and four slices
// a warp already keep more bytes in flight per SM than DRAM needs
constexpr int RING_SLICES = 4;
template <class P> __host__ __device__ constexpr int ring_depth()
{
    return RING_BYTES / (slice_words<P>() * 4) < RING_SLICES ? RING_BYTES / (slice_words<P>() * 4) : RING_SLICES;
}
constexpr int RING_WORDS = RING_BYTES / 4;

// Dynamic shared memory: weight rings, two staged operand chunks. The run-table build borrows
// the rings before the first unit
constexpr int SMEM_RING = NW * RING_BYTES;
constexpr int SMEM_ABUF = 2 * RMAX * AST * 2;
constexpr int SMEM_BYTES = SMEM_RING + SMEM_ABUF;
static_assert(SMEM_RING >= SMAX * 4 + 3 * (EMAX + 1) * 2 + 64, "run-table scratch exceeds the rings");
static_assert(SMEM_RING >= NW * 128 * 4, "combine scratch exceeds the rings");

// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_f32(const FragB& a01, const FragB& a23, const FragB& b, FragC& c)
{
    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&a01);
    const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&a23);
    const uint32_t* bb = reinterpret_cast<const uint32_t*>(&b);
    float* cc = reinterpret_cast<float*>(&c);
    asm volatile
    (
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
        :  "r"(a0[0]), "r"(a0[1]), "r"(a1[0]), "r"(a1[1]),
           "r"(bb[0]), "r"(bb[1])
    );
}

__device__ __forceinline__ float act_silu(float x) { return x * __fdividef(1.0f, 1.0f + __expf(-x)); }

__device__ __forceinline__ float act_gelu(float x)
{
    const float c = 0.797884560803f;
    float t = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh_opt(t));
}

// The soft-capped SwiGLU (Inkling): the caps bound the LINEAR factors, the sigmoid sees the raw gate.
// Exact tanhf, not tanh_opt: the cap is the trained forward and this runs once per intermediate element.
__device__ __forceinline__ float act_softcap(float gate_cap, float up_cap, float g, float u)
{
    return (gate_cap * tanhf(g / gate_cap)) * __fdividef(1.0f, 1.0f + __expf(-g)) * (up_cap * tanhf(u / up_cap));
}

// The clamped SwiGLU (DeepSeek-V4 `swiglu_limit`; gpt-oss with alpha 1.702 and a unit up shift): the
// operand clamp and its NaN rule are arbi_glu_clamped.cuh's, the sigmoid is this kernel's fast one.
__device__ __forceinline__ float act_clamped(float limit, float alpha, float up_shift, float g, float u)
{
    return arbi_glu::glu_clamped(g, u, limit, alpha, up_shift,
                                 [](float x, float ax) { return x * __fdividef(1.0f, 1.0f + __expf(-ax)); });
}

// Gated: act(g) * u. Ungated (g = u): relu(u) * u = relu2(u)
__device__ __forceinline__ float act_gate(int act, float p0, float p1, bool gated, float g, float u)
{
    if (!gated) return fmaxf(0.0f, u) * u;
    if (act == MOE_COOP2_ACT_SILU) return act_silu(g) * u;
    if (act == MOE_COOP2_ACT_POST_SILU_CLIP) return arbi_glu::clamp_gate(act_silu(g), p0) * arbi_glu::clamp_up(u, p0);
    if (act == MOE_COOP2_ACT_SOFTCAP) return act_softcap(p0, p1, g, u);
    if (act == MOE_COOP2_ACT_CLAMPED) return act_clamped(p0, p1, 0.0f, g, u);
    if (act == MOE_COOP2_ACT_CLAMPED_SHIFTED) return act_clamped(p0, p1, 1.0f, g, u);
    if (act == MOE_COOP2_ACT_GELU) return act_gelu(g) * u;
    const float r = fmaxf(0.0f, g);
    return r * r * u;
}

__device__ __forceinline__ void had128(float& v0, float& v1, float& v2, float& v3, int lane)
{
    exl3_had128::exl3_had_128_f32(v0, v1, v2, v3, lane);
    v0 *= R_SCALE; v1 *= R_SCALE; v2 *= R_SCALE; v3 *= R_SCALE;
}

__device__ __forceinline__ void scale_h4(const half* p, float& v0, float& v1, float& v2, float& v3)
{
    const uint2 u = *((const uint2*) p);
    const half2 a = *reinterpret_cast<const half2*>(&u.x);
    const half2 b = *reinterpret_cast<const half2*>(&u.y);
    v0 *= __low2float(a); v1 *= __high2float(a); v2 *= __low2float(b); v3 *= __high2float(b);
}

__device__ __forceinline__ void store_h4(half* p, float v0, float v1, float v2, float v3)
{
    half2 a = __floats2half2_rn(v0, v1);
    half2 b = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *((uint2*) p) = u;
}

__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg((const float4*) p); }

__device__ __forceinline__ void count_ovf(const MoeCoop2Params& p, bool bad, int lane)
{
    if (!p.ovf) return;
    const unsigned m = __ballot_sync(0xffffffffu, bad);
    if (m && lane == 0) atomicAdd(p.ovf, 1);
}

__device__ __forceinline__ bool nonfinite4(float a, float b, float c, float d)
{
    const float m = 3.0e38f;
    return !(fabsf(a) <= m) || !(fabsf(b) <= m) || !(fabsf(c) <= m) || !(fabsf(d) <= m);
}

// Routing weight of a slot (fp16 or bf16 storage)
__device__ __forceinline__ float slot_rw(const MoeCoop2Params& p, int s)
{
    return p.rw_bf16 ? __bfloat162float(((const __nv_bfloat16*) p.rw)[s]) : __half2float(p.rw[s]);
}

// Local expert of a slot, -1 when inactive (zero weight, or another rank's expert)
__device__ __forceinline__ int slot_local(const MoeCoop2Params& p, int s)
{
    int64_t e = p.sel[s];
    if (slot_rw(p, s) == 0.0f) return -1;
    if (p.min_expert >= 0)
    {
        if (e < p.min_expert || e >= p.max_expert) return -1;
        e -= p.min_expert;
    }
    return (int) e;
}

__device__ __forceinline__ int token_active_slots(const MoeCoop2Params& p, int row)
{
    int n = 0;
    for (int k = 0; k < p.topk; ++k) n += slot_local(p, row * p.topk + k) >= 0 ? 1 : 0;
    return n;
}

// Power-of-two scale bringing the peak of a slot's activation over k chunks [c0, c1) (a down
// unit's slice) into (MOE_COOP2_ACT_AUTO_PEAK / 2, MOE_COOP2_ACT_AUTO_PEAK]: down for a large
// activation (fp16 range), UP for a small one, whose fp16 operand would otherwise sit in the low
// exponents and lose precision (a 1e-3 activation gave the down stage 1e-1 relative error). Exact
// either way: the unit stages the slice times 1 / scale and multiplies its fp32 partial back by
// the scale before storing it, so a unit reads only its own slice's peaks and the combine sees
// unscaled partials
__device__ __forceinline__ float slice_scale(const MoeCoop2Params& p, int s, int c0, int c1, int lane)
{
    if (!p.act_auto) return 1.0f;
    const int nc = p.I / KC;
    float m = 0.0f;
    for (int c = c0 + lane; c < c1; c += 32) m = fmaxf(m, __ldcg(p.peak + (size_t) s * nc + c));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!(m <= 3.0e38f) || m == 0.0f) return 1.0f;   // non-finite (counted by kernel A) or all zero
    return exp2f(fmaxf(ceilf(log2f(m / MOE_COOP2_ACT_AUTO_PEAK)), -96.0f));
}

// K segments per unit for a step of u1 (run, projection, group) tiles of `chunks` k chunks on a
// grid of G blocks: the split that minimises waves * (chunks per unit + a unit's fixed cost of
// half a chunk), ties to the smaller split. Bounded by the partial-sum capacity, and from below
// by max_chunks (0: none), the deepest unit: a down unit waits for its run's activation, and a
// deep one that starts late is the step's tail, which the wave count does not see. Every block
// computes the same value from the same run table: a pure function of the routing
__host__ __device__ __forceinline__ int pick_ks(int u1, int chunks, int G, int cap, int max_chunks = 0)
{
    const int hi = chunks < cap ? chunks : cap;
    int lo = max_chunks > 0 ? (chunks + max_chunks - 1) / max_chunks : 1;
    lo = lo < 1 ? 1 : (lo > hi ? hi : lo);
    int best = lo, best_cost = 0x7fffffff;
    for (int ks = lo; ks <= hi; ++ks)
    {
        const int per = (chunks + ks - 1) / ks;
        const int waves = (u1 * ks + G - 1) / G;
        const int cost = waves * (2 * per + 1);
        if (cost < best_cost) { best_cost = cost; best = ks; }
    }
    return best;
}

// ---------------------------------------------------------------------------------------------
// Run table: active slots sorted stably by (local expert, slot), cut into runs of at most RMAX
// slots of one expert. Every block builds the same table from the routing. Persistent arrays
// (static shared): order (slot of each sorted position), per run: expert, first sorted position,
// slot count. Scratch in the (still idle) weight rings

struct RunTable
{
    int16_t order[SMAX];
    int16_t r_exp[SMAX];
    int16_t r_first[SMAX];
    int8_t r_n[SMAX];
    int16_t slot_e[SMAX];       // local expert of each slot, -1 inactive
    int n_runs;
    int scan[NW];
};

__device__ __forceinline__ void build_runs(const MoeCoop2Params& p, RunTable& rt, uint32_t* scratch)
{
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int slots = p.slots;

    // bsz 1: top-k picks are distinct, a run per active slot in slot order
    if (p.bsz == 1)
    {
        if (warp == 0)
        {
            int n_act = 0;
            for (int b = 0; b < slots; b += 32)
            {
                const int s = b + lane;
                const int e = s < slots ? slot_local(p, s) : -1;
                if (s < slots) rt.slot_e[s] = (int16_t) e;
                const unsigned m = __ballot_sync(0xffffffffu, e >= 0);
                if (e >= 0)
                {
                    const int r = n_act + __popc(m & ((1u << lane) - 1));
                    rt.order[r] = (int16_t) s;
                    rt.r_exp[r] = (int16_t) e;
                    rt.r_first[r] = (int16_t) r;
                    rt.r_n[r] = 1;
                }
                n_act += __popc(m);
            }
            if (lane == 0) rt.n_runs = n_act;
        }
        __syncthreads();
        return;
    }

    int* loc = (int*) scratch;                      // [SMAX] local | rank << 16
    int16_t* cnt = (int16_t*) (loc + SMAX);         // [EMAX] slots per expert
    int16_t* sbase = cnt + EMAX;                    // [EMAX + 1] first sorted position
    int16_t* rbase = sbase + EMAX + 1;              // [EMAX] first run
    const int NL = p.n_local;

    for (int e = t; e < NL; e += THREADS) cnt[e] = 0;
    for (int s = t; s < slots; s += THREADS)
    {
        loc[s] = slot_local(p, s);
        rt.slot_e[s] = (int16_t) loc[s];
    }
    __syncthreads();

    // Stable rank within the expert, one warp over the slots in order
    if (warp == 0)
    {
        for (int b = 0; b < slots; b += 32)
        {
            const int s = b + lane;
            const int e = s < slots ? loc[s] : -1;
            const unsigned m = __match_any_sync(0xffffffffu, e);
            const int lt = __popc(m & ((1u << lane) - 1));
            const int base = e >= 0 ? cnt[e] : 0;
            __syncwarp();
            if (e >= 0)
            {
                loc[s] = e | ((base + lt) << 16);
                if (lt == 0) cnt[e] = (int16_t) (base + __popc(m));
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Exclusive scans over experts of slot counts and run counts (ceil(cnt / RMAX))
    const int per = (NL + THREADS - 1) / THREADS;
    const int e0 = t * per;
    int ls = 0, lr = 0;
    for (int i = 0; i < per; ++i)
        if (e0 + i < NL)
        {
            ls += cnt[e0 + i];
            lr += (cnt[e0 + i] + RMAX - 1) / RMAX;
        }
    // pack (slots, runs) into one int: both <= 512
    int v = ls | (lr << 16);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) rt.scan[warp] = v;
    __syncthreads();
    int wbase = 0, total = 0;
    for (int w = 0; w < NW; ++w)
    {
        if (w < warp) wbase += rt.scan[w];
        total += rt.scan[w];
    }
    int ex = wbase + v - (ls | (lr << 16));
    int cs = ex & 0xffff, cr = ex >> 16;
    for (int i = 0; i < per; ++i)
        if (e0 + i < NL)
        {
            const int c = cnt[e0 + i];
            sbase[e0 + i] = (int16_t) cs;
            rbase[e0 + i] = (int16_t) cr;
            cs += c;
            cr += (c + RMAX - 1) / RMAX;
        }
    if (t == 0) rt.n_runs = total >> 16;
    __syncthreads();

    for (int s = t; s < slots; s += THREADS)
    {
        const int l = loc[s];
        if (l >= 0) rt.order[sbase[l & 0xffff] + (l >> 16)] = (int16_t) s;
    }
    for (int e = t; e < NL; e += THREADS)
    {
        const int c = cnt[e];
        for (int j = 0; j * RMAX < c; ++j)
        {
            const int r = rbase[e] + j;
            rt.r_exp[r] = (int16_t) e;
            rt.r_first[r] = (int16_t) (sbase[e] + j * RMAX);
            rt.r_n[r] = (int8_t) min(RMAX, c - j * RMAX);
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Stage one k chunk of the unit's rows as fp16 MMA operand rows: A = the input (a rotating
// format's rotated: x * suh, Hadamard), B = activation * inverse slot scale

template <class P, bool IS_B>
__device__ __forceinline__ void stage_chunk
(
    const MoeCoop2Params& p, int c, half* dst, const int* rows, int nrows, const half* suh, const float* inv
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int col = c * KC + lane * 4;
    if (p.dbg & 2) return;
    for (int r = warp; r < nrows; r += NW)
    {
        const int s = rows[r];
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if constexpr (!IS_B)
        {
            const size_t xo = (size_t) (s / p.topk) * p.x_stride;
            if (p.x_bf16)
            {
                const __nv_bfloat16* xr = ((const __nv_bfloat16*) p.x) + xo;
                if (col + 3 < p.H)
                {
                    const uint2 u = *((const uint2*) (xr + col));
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
                }
                else
                {
                    if (col + 0 < p.H) v0 = __bfloat162float(xr[col + 0]);
                    if (col + 1 < p.H) v1 = __bfloat162float(xr[col + 1]);
                    if (col + 2 < p.H) v2 = __bfloat162float(xr[col + 2]);
                }
            }
            else
            {
                const half* xr = p.x + xo;
                if (col + 3 < p.H)
                {
                    const uint2 u = *((const uint2*) (xr + col));
                    const half2 a = *reinterpret_cast<const half2*>(&u.x);
                    const half2 b = *reinterpret_cast<const half2*>(&u.y);
                    v0 = __low2float(a); v1 = __high2float(a); v2 = __low2float(b); v3 = __high2float(b);
                }
                else
                {
                    if (col + 0 < p.H) v0 = __half2float(xr[col + 0]);
                    if (col + 1 < p.H) v1 = __half2float(xr[col + 1]);
                    if (col + 2 < p.H) v2 = __half2float(xr[col + 2]);
                }
            }
            if constexpr (P::kRotates)
            {
                if constexpr (policy_has_suh<P>()) scale_h4(suh + col, v0, v1, v2, v3);
                had128(v0, v1, v2, v3, lane);
            }
        }
        else
        {
            const float4 a = __ldcg((const float4*) (p.act32 + (size_t) s * p.I + col));
            const float sc = inv[r];
            v0 = a.x * sc; v1 = a.y * sc; v2 = a.z * sc; v3 = a.w * sc;
        }
        store_h4(dst + r * AST + lane * 4, v0, v1, v2, v3);
    }
}

// Profiling trace (EXL3_MOE_COOP2_TRACE): per block, TRACE_W int64 slots of globaltimer stamps
constexpr int TRACE_W = 64;
__device__ __forceinline__ uint64_t gtimer()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void trace_at(const MoeCoop2Params& p, int i, uint64_t v)
{
    if (p.trace && threadIdx.x == 0 && i < TRACE_W) p.trace[(size_t) blockIdx.x * TRACE_W + i] = (long long) v;
}

// One 16 B weight-ring copy. Streamed weights are issued with an L2 evict-first hint
// (cp_async_stream), except where the arch rejects the hinted LDGSTS (Blackwell, sm_120): the one
// switch every ring of this extension reads is AG_CP_ASYNC_L2_HINT (`../../_skinny_gemm_cp_async.cuh`,
// tests/test_exl3_moe_cp_async_stream_sm120.py, tests/test_cp_async_l2_hint_sm120.py)
__device__ __forceinline__ void ring_copy_stream(void* smem_ptr, const void* glob_ptr)
{
#if !AG_CP_ASYNC_L2_HINT
    cp_async(smem_ptr, glob_ptr);
#else
    cp_async_stream(smem_ptr, glob_ptr);
#endif
}

// L2 prefetch of one weight line, plain (evict_normal): an evict_last line outlives the step and
// crowds the next layers' working set out of L2. Off by default (EXL3_MOE_COOP2_PFD / _PFD_B): on
// the 4090 the cp.async rings alone stream faster across a whole step (arbi-serve#3814)
__device__ __forceinline__ void l2_prefetch(const MoeCoop2Params& p, const void* a)
{
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}

// ---------------------------------------------------------------------------------------------
// One unit's skinny GEMM: rows x (k chunks [c0, c1)) x (the block's 256-column group). Each warp streams
// its 32 columns' trellis words through a private cp.async ring (no block barrier per slice);
// one barrier per 128-k chunk for the shared operand buffer. Accumulates in fp32

struct NoWait { __device__ __forceinline__ void operator()() const {} };

template <class P, bool IS_B, bool Pair = false, typename Wait = NoWait>
__device__ __forceinline__ void unit_skinny_gemm
(
    const MoeCoop2Params& p,
    const uint32_t* __restrict__ B32,
    int ntiles,                 // 16-column tiles across the projection's width
    int group,
    int c0, int c1,
    const int* rows, int nrows,
    const half* suh,            // A: the expert's input scale
    const float* inv,           // B: per-row inverse activation scale
    uint32_t* ring, half* abuf,
    const void* table,          // optional shared-memory codebook LUT (nullptr when P::kTableBytes == 0)
    int pfd,                    // L2 prefetch distance in slices, 0 = none
    FragC (&acc)[WNT][2],
    const Wait& wait = Wait()   // block-wide: runs after the weight ring is in flight, before the operand is read
)
{
    constexpr int SW = slice_words<P>();
    constexpr int D = ring_depth<P>();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile0 = group * (GCOLS / 16) + warp * WNT;
    const bool wact = tile0 < ntiles;
    uint32_t* wring = ring + warp * RING_WORDS;
    const int ns = (c1 - c0) * SPC;
    const bool cpl = wact && lane < SW / 4;

    // K-major (EXL3): WNT adjacent N-tiles are contiguous per k16 slice, stride = ntiles * kTileWords.
    // N-major (ARBI): k16 slices are contiguous per N-tile, stride = kTileWords; each half of the
    // copying lanes streams one of the warp's WNT=2 N-tiles into its own half of the ring slot.
    size_t sstride;
    const uint32_t* bsrc;
    const uint32_t* pbase;
    if constexpr (policy_n_major<P>())
    {
        constexpr int LPT = P::kTileWords / 4;
        static_assert(P::kTileWords % 4 == 0, "N-major tile must be whole 16-byte copies");
        const int ktiles = (IS_B ? p.I : p.Hi) / 16;
        const int t_lane = lane >= LPT ? 1 : 0;
        const int w_lane = lane - t_lane * LPT;
        const size_t nstride = (size_t) ktiles * P::kTileWords;
        sstride = P::kTileWords;
        bsrc = B32 + (size_t) (tile0 + t_lane) * nstride + (size_t) c0 * SPC * P::kTileWords + w_lane * 4;
        pbase = bsrc;
    }
    else
    {
        sstride = (size_t) ntiles * P::kTileWords;
        bsrc = B32 + (size_t) tile0 * P::kTileWords + (size_t) c0 * SPC * sstride + lane * 4;
        pbase = B32 + (size_t) tile0 * P::kTileWords + (size_t) c0 * SPC * sstride;
    }

    // L2 prefetch runs pfd slices ahead of the ring: the smem ring bounds what a warp can hold,
    // not what it can have requested, so the whole unit's weights are in flight from the start
    constexpr int LPS = ceil_div(SW * 4, 128);       // 128-byte lines per slice
    auto prefetch = [&] (int i0, int i1)
    {
        if constexpr (policy_n_major<P>()) return;
        if (!wact) return;
        for (int j = lane; j < (i1 - i0) * LPS; j += 32)
        {
            const int i = i0 + j / LPS;
            const uint32_t* a = pbase + (size_t) i * sstride + (j % LPS) * 32;
            l2_prefetch(p, a);
        }
    };
    prefetch(0, min(ns, pfd));

    // With 3.5-bit weights a slice takes 14 lanes. Put two successive
    // K slices into a single async group of 28 lanes. The original ring
    // has room for eight slices and we keep the four-group pipeline.
    constexpr int slices = Pair ? 2 : 1;
    static_assert(D * slices * SW <= RING_WORDS && SW * slices <= 128);
    static_assert(SW % 4 == 0 && SW / 4 <= 32, "a slice is whole 16-byte copies, one per lane at most");
    static_assert(!Pair || (SW / 2 <= 32 && SPC % 2 == 0), "two slices per copy group fit the warp");
    auto issue = [&] (int i)
    {
        if constexpr (Pair)
        {
            const int slice = 2 * i + (lane >= SW / 4);
            const int col = lane >= SW / 4 ? lane - SW / 4 : lane;
            if (wact && lane < SW / 2 && slice < ns)
            {
                if constexpr (policy_n_major<P>())
                {
                    constexpr int LPT = P::kTileWords / 4;
                    const int ktiles = (IS_B ? p.I : p.Hi) / 16;
                    const size_t nstride = (size_t) ktiles * P::kTileWords;
                    const int t_col = col >= LPT ? 1 : 0;
                    const int w_col = col - t_col * LPT;
                    const uint32_t* src = B32 + (size_t) (tile0 + t_col) * nstride +
                                          (size_t) (c0 * SPC + slice) * P::kTileWords + w_col * 4;
                    ring_copy_stream(wring + (slice % (2 * D)) * SW + col * 4, src);
                }
                else
                {
                    ring_copy_stream(wring + (slice % (2 * D)) * SW + col * 4,
                                     pbase + (size_t) slice * sstride + col * 4);
                }
            }
        }
        else if (cpl && i < ns)
        {
            if (p.dbg & 8) cp_async(wring + (i % D) * SW + lane * 4, bsrc + (size_t) i * sstride);
            else ring_copy_stream(wring + (i % D) * SW + lane * 4, bsrc + (size_t) i * sstride);
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int i = 0; i < D - 1; ++i) issue(i);

    wait();

    #pragma unroll
    for (int t = 0; t < WNT; ++t)
        #pragma unroll
        for (int f = 0; f < 2; ++f)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[t][f][j] = 0.0f;

    stage_chunk<P, IS_B>(p, c0, abuf, rows, nrows, suh, inv);
    __syncthreads();

    const int g = lane >> 2;
    const int kq = 2 * (lane & 3);
    for (int c = c0; c < c1; ++c)
    {
        const half* ab = abuf + ((c - c0) & 1) * (RMAX * AST);
        if (c + 1 < c1) stage_chunk<P, IS_B>(p, c + 1, abuf + ((c - c0 + 1) & 1) * (RMAX * AST), rows, nrows, suh, inv);

        #pragma unroll
        for (int j = 0; j < SPC; ++j)
        {
            const int i = (c - c0) * SPC + j;
            if (j % slices == 0)
            {
                cp_async_wait<D - 2>();
                __syncwarp();
                issue(i / slices + D - 1);
            }
            if constexpr (!policy_n_major<P>())
            {
                if (pfd > 0 && i + pfd < ns && lane < LPS)
                {
                    const uint32_t* a = pbase + (size_t) (i + pfd) * sstride + lane * 32;
                    l2_prefetch(p, a);
                }
            }
            if (!wact || (p.dbg & 1)) continue;

            FragB a01, a23;
            a01[0] = *((const half2*) (ab + g * AST + j * 16 + kq));
            a01[1] = *((const half2*) (ab + (g + 8) * AST + j * 16 + kq));
            a23[0] = *((const half2*) (ab + g * AST + j * 16 + 8 + kq));
            a23[1] = *((const half2*) (ab + (g + 8) * AST + j * 16 + 8 + kq));

            const uint32_t* sl = wring + (i % (D * slices)) * SW;
            #pragma unroll
            for (int t = 0; t < WNT; ++t)
            {
                FragB f0, f1;
                dq_frags<P>(sl + t * P::kTileWords, lane, table, f0, f1);
                mma_f32(a01, a23, f0, acc[t][0]);
                mma_f32(a01, a23, f1, acc[t][1]);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
}

// Partial sums of a unit: lane holds rows g, g + 8 and two adjacent columns per (tile, frag)
__device__ __forceinline__ void store_partials
(
    float* part, int width, int ntiles, int group, const int* rows, int nrows, FragC (&acc)[WNT][2]
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile0 = group * (GCOLS / 16) + warp * WNT;
    if (tile0 >= ntiles) return;
    const int g = lane >> 2;
    const int r0 = g < nrows ? rows[g] : -1;
    const int r1 = g + 8 < nrows ? rows[g + 8] : -1;
    #pragma unroll
    for (int t = 0; t < WNT; ++t)
        #pragma unroll
        for (int f = 0; f < 2; ++f)
        {
            const int col = (tile0 + t) * 16 + f * 8 + 2 * (lane & 3);
            if (r0 >= 0) *((float2*) (part + (size_t) r0 * width + col)) = make_float2(acc[t][f][0], acc[t][f][1]);
            if (r1 >= 0) *((float2*) (part + (size_t) r1 * width + col)) = make_float2(acc[t][f][2], acc[t][f][3]);
        }
}

// A down unit's partial back in the activation's own scale: each row's fp32 sums times its
// slice scale (1 / inv, a power of two: exact). Lane holds rows g and g + 8
__device__ __forceinline__ void unscale_rows(FragC (&acc)[WNT][2], const float* inv, int nrows)
{
    const int g = (threadIdx.x % 32) >> 2;
    const float s0 = g < nrows ? 1.0f / inv[g] : 1.0f;
    const float s1 = g + 8 < nrows ? 1.0f / inv[g + 8] : 1.0f;
    #pragma unroll
    for (int t = 0; t < WNT; ++t)
        #pragma unroll
        for (int f = 0; f < 2; ++f)
        {
            acc[t][f][0] *= s0; acc[t][f][1] *= s0;
            acc[t][f][2] *= s1; acc[t][f][3] *= s1;
        }
}

// Fence the block's stores, then one arrival; true (block-uniform) for the last arrival
__device__ __forceinline__ bool arrive_last(int* counter, int expected, int* sh_flag)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        const bool l = atomicAdd(counter, 1) == expected - 1;
        if (l) *counter = 0;
        *sh_flag = l;
    }
    __syncthreads();
    const bool last = *sh_flag;
    if (last) __threadfence();
    return last;
}

// Unit rows: the run's slots, into shared rows[]
__device__ __forceinline__ void load_run(const RunTable& rt, int run, int* rows, int& nrows)
{
    nrows = rt.r_n[run];
    if (threadIdx.x < nrows) rows[threadIdx.x] = rt.order[rt.r_first[run] + threadIdx.x];
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Gate/up unit u of the step (u < run count * nproj * cg_a * ks_a); the last arrival per (run,
// group) runs the epilogue for the group's columns and, when run_ready is set, signals the run's
// down units (fused kernel)

struct UnitShared
{
    int rows[RMAX];
    float inv[RMAX];
    int flag;
    unsigned done;
    int next;
    uint64_t tw;
};

template <class P, bool Pair = false>
__device__ __forceinline__ void a_unit
(
    const MoeCoop2Params& p, const RunTable& rt, int u, int ks_a, int pfd,
    uint32_t* ring, half* abuf, const void* table, UnitShared& us, int* run_ready
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int nproj = p.gated ? 2 : 1;
    const int chunks = p.Hi / KC;
    const int ntiles = p.I / 16;

    const int ks = u % ks_a;
    int r = u / ks_a;
    const int group = r % p.cg_a;
    r /= p.cg_a;
    const int proj = r % nproj;
    const int run = r / nproj;
    const bool is_gate = p.gated && proj == 0;
    const int e = rt.r_exp[run];
    int nrows;
    load_run(rt, run, us.rows, nrows);

    const int c0 = chunks * ks / ks_a;
    const int c1 = chunks * (ks + 1) / ks_a;
    const uint32_t* B32 = (const uint32_t*) (is_gate ? p.g_words : p.u_words)[e];
    const half* suh = policy_has_suh<P>() ? (const half*) (is_gate ? p.g_suh : p.u_suh)[e] : nullptr;

    FragC acc[WNT][2];
    unit_skinny_gemm<P, false, Pair>(p, B32, ntiles, group, c0, c1, us.rows, nrows, suh, nullptr, ring, abuf, table, pfd, acc);
    float* part = p.part_a + (size_t) (proj * ks_a + ks) * p.slots * p.I;
    store_partials(part, p.I, ntiles, group, us.rows, nrows, acc);

    if (!arrive_last(p.ctr_a + run * p.cg_a + group, nproj * ks_a, &us.flag)) return;

    // Epilogue: (row, 128-chunk) pairs of the group, a warp each
    const int qn = min(GCOLS / KC, p.I / KC - group * (GCOLS / KC));
    const size_t pstride = (size_t) p.slots * p.I;
    for (int pr = warp; pr < ((p.dbg & 32) ? 0 : nrows * qn); pr += NW)
    {
        const int rr = pr / qn;
        const int q = group * (GCOLS / KC) + pr % qn;
        const int s = us.rows[rr];
        const int col = q * KC + lane * 4;
        const float* pu = p.part_a + (size_t) ((p.gated ? 1 : 0) * ks_a) * pstride + (size_t) s * p.I + col;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int k = 0; k < ks_a; ++k)
        {
            const float4 v = ldcg4(pu + k * pstride);
            u0 += v.x; u1 += v.y; u2 += v.z; u3 += v.w;
        }
        if constexpr (P::kRotates)
        {
            if constexpr (policy_always_out_had<P>()) had128(u0, u1, u2, u3, lane);
            else if (p.out_had) had128(u0, u1, u2, u3, lane);
            scale_h4(((const half*) p.u_svh[e]) + col, u0, u1, u2, u3);
        }
        float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
        if (p.gated)
        {
            const float* pg = p.part_a + (size_t) s * p.I + col;
            g0 = g1 = g2 = g3 = 0.0f;
            for (int k = 0; k < ks_a; ++k)
            {
                const float4 v = ldcg4(pg + k * pstride);
                g0 += v.x; g1 += v.y; g2 += v.z; g3 += v.w;
            }
            if constexpr (P::kRotates)
            {
                if constexpr (policy_always_out_had<P>()) had128(g0, g1, g2, g3, lane);
                else if (p.out_had) had128(g0, g1, g2, g3, lane);
                scale_h4(((const half*) p.g_svh[e]) + col, g0, g1, g2, g3);
            }
        }
        float a0 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g0, u0);
        float a1 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g1, u1);
        float a2 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g2, u2);
        float a3 = act_gate(p.act, p.act_p0, p.act_p1, p.gated, g3, u3);
        if constexpr (P::kRotates)
        {
            if constexpr (policy_has_suh<P>()) scale_h4(((const half*) p.d_suh[e]) + col, a0, a1, a2, a3);
            had128(a0, a1, a2, a3, lane);
        }
        *((float4*) (p.act32 + (size_t) s * p.I + col)) = make_float4(a0, a1, a2, a3);
        const bool bad = nonfinite4(a0, a1, a2, a3);
        count_ovf(p, bad, lane);
        float m = bad ? INFINITY : fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) p.peak[(size_t) s * (p.I / KC) + q] = m;
    }
    if (run_ready)
    {
        // Publish the group's activation columns to the run's down units: one bit per group,
        // so a down unit waits only for the groups its k slice reads
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicOr((unsigned*) run_ready + run, 1u << group);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Kernel A: gate/up units, epilogue by the last arrival per (run, group)

template <class P>
__global__ __launch_bounds__(THREADS, 2)
void exl3_moe_coop2_a_kernel(const MoeCoop2Params p)
{
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* ring = smem;
    half* abuf = (half*) (smem + NW * RING_WORDS);
    __shared__ RunTable rt;
    __shared__ UnitShared us;
    const void* table = nullptr;
    if constexpr (P::kTableBytes > 0)
    {
        __shared__ __align__(16) uint8_t lut_smem[P::kTableBytes > 0 ? P::kTableBytes : 4];
        P::load_table(lut_smem, threadIdx.x, THREADS);
        table = lut_smem;
    }

    // PROGRAMMATIC LAUNCH (sm_90+): x, the routing and every scratch this kernel touches are
    // earlier kernels' output, so the wait is its first instruction. The dependents are released
    // by this grid's exit: its blocks fill the card.
    arbi_pdl_wait();
    // Reset the down stage's counters (its previous use finished before the wait returned)
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < p.ctr_b_len; i += gridDim.x * THREADS) p.ctr_b[i] = 0;

    build_runs(p, rt, ring);

    const int nproj = p.gated ? 2 : 1;
    const int ks_a = p.ks_a > 0 ? p.ks_a : pick_ks(rt.n_runs * nproj * p.cg_a, p.Hi / KC, gridDim.x, p.cap_a / p.slots);
    const int n_units = rt.n_runs * nproj * p.cg_a * ks_a;
    // A single-wave step streams each unit's weights through L2 prefetches ahead of the ring
    // (several units per block: the prefetches only add traffic)
    const int pfd = (n_units <= (int) gridDim.x && !(p.dbg & 4)) ? p.pfd : 0;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x)
        a_unit<P>(p, rt, u, ks_a, pfd, ring, abuf, table, us, nullptr);
}


// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_output(const MoeCoop2Params& p, int row, int col,
                                              float o0, float o1, float o2, float o3)
{
    if (col >= p.H_out) return;
    const int cols = p.H_out - col;
    if (p.out_bf16) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.out_bf16) +
                             (size_t)row * p.out_bf16_stride + col;
        if (cols >= 4) {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(o2, o3);
            *reinterpret_cast<uint2*>(dst) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                           *reinterpret_cast<const uint32_t*>(&p1));
        } else {
            dst[0] = __float2bfloat16_rn(o0);
            if (cols > 1) dst[1] = __float2bfloat16_rn(o1);
            if (cols > 2) dst[2] = __float2bfloat16_rn(o2);
        }
        return;
    }
    const size_t pos = (size_t)row * p.out_stride + col;
    if (p.out_half) {
        half* dst = p.out_half + pos;
        dst[0] = __float2half_rn(o0);
        if (cols > 1) dst[1] = __float2half_rn(o1);
        if (cols > 2) dst[2] = __float2half_rn(o2);
        if (cols > 3) dst[3] = __float2half_rn(o3);
    } else {
        float* dst = p.out + pos;
        if (cols >= 4) *((float4*)dst) = make_float4(o0, o1, o2, o3);
        else {
            dst[0] = o0;
            if (cols > 1) dst[1] = o1;
            if (cols > 2) dst[2] = o2;
        }
    }
}

// Kernel B: down units; the last arrival per (token row, group) combines the row

template <class P>
__device__ __forceinline__ void combine_row(const MoeCoop2Params& p, int ks_b, int row, int group, float* sh_part)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int qn = min(GCOLS / KC, p.Ho / KC - group * (GCOLS / KC));
    const int qi = warp & 1;
    const int q = group * (GCOLS / KC) + qi;
    const int col = q * KC + lane * 4;
    const size_t pstride = (size_t) p.slots * p.Ho;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (qi < qn)
    {
        for (int k = warp >> 1; k < p.topk; k += NW / 2)
        {
            const int s = row * p.topk + k;
            const int e = slot_local(p, s);
            if (e < 0) continue;
            const float* pb = p.part_b + (size_t) s * p.Ho + col;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            for (int j = 0; j < ks_b; ++j)
            {
                const float4 v = ldcg4(pb + j * pstride);
                v0 += v.x; v1 += v.y; v2 += v.z; v3 += v.w;
            }
            if constexpr (P::kRotates)
            {
                if constexpr (policy_always_out_had<P>()) had128(v0, v1, v2, v3, lane);
                else if (p.out_had) had128(v0, v1, v2, v3, lane);
                scale_h4(((const half*) p.d_svh[e]) + col, v0, v1, v2, v3);
            }
            const float w = slot_rw(p, s);
            o0 += w * v0; o1 += w * v1; o2 += w * v2; o3 += w * v3;
        }
    }
    float* part = sh_part + warp * KC + lane * 4;
    part[0] = o0; part[1] = o1; part[2] = o2; part[3] = o3;
    __syncthreads();
    if (warp < 2 && qi < qn)
    {
        o0 = o1 = o2 = o3 = 0.0f;
        #pragma unroll
        for (int m = 0; m < NW / 2; ++m)
        {
            const float* src = sh_part + ((m << 1) | qi) * KC + lane * 4;
            o0 += src[0]; o1 += src[1]; o2 += src[2]; o3 += src[3];
        }
        if (p.sh_out_half && col < p.H) {
            if (p.sh_out_bf16)
                add_bf16_4(reinterpret_cast<const __nv_bfloat16*>(p.sh_out_half) + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
            else
                add_shared_half(p.sh_out_half + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
        } else if (p.sh_out) {
            const float* sh = p.sh_out + (size_t) row * p.H + col;
            if (col + 0 < p.H) o0 += sh[0];
            if (col + 1 < p.H) o1 += sh[1];
            if (col + 2 < p.H) o2 += sh[2];
            if (col + 3 < p.H) o3 += sh[3];
        }
        if (p.res_bf16 && col < p.H)
            add_bf16_4(reinterpret_cast<const __nv_bfloat16*>(p.res_bf16) + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
        count_ovf(p, nonfinite4(o0, o1, o2, o3), lane);
        store_output(p, row, col, o0, o1, o2, o3);
    }
    __syncthreads();
}

// Fast combine: a warp per (done row, 128-column chunk) sums the row's slots in slot order, every
// slot's loads issued before any is used. Slot activity from the run table; the partials are in
// the activation's own scale (unscale_rows), so a slot's weight is its routing weight
constexpr int CMB_K = 8;        // slots per token held in flight (larger top_k loops)

template <class P>
__device__ __forceinline__ void combine_rows
(
    const MoeCoop2Params& p, const RunTable& rt, int ks_b, const int* rows, int nrows, unsigned done, int group
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int qn = min(GCOLS / KC, p.Ho / KC - group * (GCOLS / KC));
    const size_t pstride = (size_t) p.slots * p.Ho;
    const int nd = __popc(done);
    for (int it = warp; it < nd * qn; it += NW)
    {
        const int row = rows[__fns(done, 0, it / qn + 1)] / p.topk;
        const int q = group * (GCOLS / KC) + it % qn;
        const int col = q * KC + lane * 4;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int k0 = 0; k0 < p.topk; k0 += CMB_K)
        {
            float4 v[CMB_K];
            uint2 sv[CMB_K];
            float w[CMB_K];
            #pragma unroll
            for (int j = 0; j < CMB_K; ++j)
            {
                const int k = k0 + j;
                const int s = row * p.topk + k;
                const int e = k < p.topk ? rt.slot_e[s] : -1;
                v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                w[j] = 0.0f;
                if (e >= 0)
                {
                    const float* pb = p.part_b + (size_t) s * p.Ho + col;
                    v[j] = ldcg4(pb);
                    for (int i = 1; i < ks_b; ++i)
                    {
                        const float4 t = ldcg4(pb + i * pstride);
                        v[j].x += t.x; v[j].y += t.y; v[j].z += t.z; v[j].w += t.w;
                    }
                    w[j] = slot_rw(p, s);
                    if constexpr (P::kRotates) sv[j] = *((const uint2*) (((const half*) p.d_svh[e]) + col));
                }
            }
            #pragma unroll
            for (int j = 0; j < CMB_K; ++j)
            {
                const int k = k0 + j;
                if (k >= p.topk || rt.slot_e[row * p.topk + k] < 0) continue;
                float v0 = v[j].x, v1 = v[j].y, v2 = v[j].z, v3 = v[j].w;
                if constexpr (P::kRotates)
                {
                    if constexpr (policy_always_out_had<P>()) had128(v0, v1, v2, v3, lane);
                    else if (p.out_had) had128(v0, v1, v2, v3, lane);
                    const half2 a = *reinterpret_cast<const half2*>(&sv[j].x);
                    const half2 b = *reinterpret_cast<const half2*>(&sv[j].y);
                    o0 += w[j] * (v0 * __low2float(a)); o1 += w[j] * (v1 * __high2float(a));
                    o2 += w[j] * (v2 * __low2float(b)); o3 += w[j] * (v3 * __high2float(b));
                }
                else
                {
                    o0 += w[j] * v0; o1 += w[j] * v1; o2 += w[j] * v2; o3 += w[j] * v3;
                }
            }
        }
        if (p.sh_out_half && col < p.H) {
            if (p.sh_out_bf16)
                add_bf16_4(reinterpret_cast<const __nv_bfloat16*>(p.sh_out_half) + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
            else
                add_shared_half(p.sh_out_half + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
        } else if (p.sh_out) {
            const float* sh = p.sh_out + (size_t) row * p.H + col;
            if (col + 3 < p.H)
            {
                const float4 t = *((const float4*) sh);
                o0 += t.x; o1 += t.y; o2 += t.z; o3 += t.w;
            }
            else
            {
                if (col + 0 < p.H) o0 += sh[0];
                if (col + 1 < p.H) o1 += sh[1];
                if (col + 2 < p.H) o2 += sh[2];
            }
        }
        if (p.res_bf16 && col < p.H)
            add_bf16_4(reinterpret_cast<const __nv_bfloat16*>(p.res_bf16) + (size_t)row * p.H + col, p.H - col, o0, o1, o2, o3);
        count_ovf(p, nonfinite4(o0, o1, o2, o3), lane);
        store_output(p, row, col, o0, o1, o2, o3);
    }
}

// Fused kernel's output (fp32: the down units add into it), before any down unit adds into it:
// the shared term (fp32 or fp16), or zeros, every row. Run by the block holding queue ticket 0 (running, and waiting for nothing first), then
// released through out_ready, which a down unit acquires with its run's ready bits
__device__ __forceinline__ void init_out(const MoeCoop2Params& p, int* out_ready)
{
    bool bad = false;
    for (int row = 0; row < p.bsz; ++row)
        for (int col = threadIdx.x; col < p.H_out; col += THREADS)
        {
            float v = 0.0f;
            if (col < p.H)
            {
                const size_t pos = (size_t) row * p.H + col;
                if (p.sh_out_half)
                    v = p.sh_out_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.sh_out_half)[pos])
                                      : __half2float(p.sh_out_half[pos]);
                else if (p.sh_out) v = p.sh_out[pos];
                if (p.res_bf16)
                    v += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.res_bf16)[pos]);
                bad |= !(fabsf(v) <= 3.0e38f);
            }
            p.out[(size_t) row * p.out_stride + col] = v;
        }
    count_ovf(p, bad, threadIdx.x % 32);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(out_ready), "r"(1) : "memory");
    }
}

// Fused kernel's split-K reduction, in the unit: its partial rows (the run's slots over its k
// segment, the group's columns) go through the block's idle rings to a warp per (row, 128-chunk),
// which rotates them out (Hadamard, * svh), weights them by the slot's routing weight and adds
// them into the slot's token row of `out`. Every step is linear, so the units' terms sum to what
// the last-arrival combine computed, with no partial scratch, arrival count or combine tail; the
// order the adds land in is not fixed (not bitwise across launches)
template <class P>
__device__ __forceinline__ void add_rows_out
(
    const MoeCoop2Params& p, int e, int group, const int* rows, int nrows, FragC (&acc)[WNT][2], float* buf
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int g = lane >> 2;
    __syncthreads();            // every warp is past its ring
    #pragma unroll
    for (int t = 0; t < WNT; ++t)
        #pragma unroll
        for (int f = 0; f < 2; ++f)
        {
            const int col = (warp * WNT + t) * 16 + f * 8 + 2 * (lane & 3);
            if (g < nrows) *((float2*) (buf + g * GCOLS + col)) = make_float2(acc[t][f][0], acc[t][f][1]);
            if (g + 8 < nrows) *((float2*) (buf + (g + 8) * GCOLS + col)) = make_float2(acc[t][f][2], acc[t][f][3]);
        }
    __syncthreads();
    const int qn = min(GCOLS / KC, p.Ho / KC - group * (GCOLS / KC));
    for (int pr = warp; pr < nrows * qn; pr += NW)
    {
        const int rr = pr / qn;
        const int qi = pr % qn;
        const int s = rows[rr];
        const int col = (group * (GCOLS / KC) + qi) * KC + lane * 4;
        const float4 a = *((const float4*) (buf + rr * GCOLS + qi * KC + lane * 4));
        float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
        if constexpr (P::kRotates)
        {
            if constexpr (policy_always_out_had<P>()) had128(v0, v1, v2, v3, lane);
            else if (p.out_had) had128(v0, v1, v2, v3, lane);
            scale_h4(((const half*) p.d_svh[e]) + col, v0, v1, v2, v3);
        }
        const float w = slot_rw(p, s);
        v0 *= w; v1 *= w; v2 *= w; v3 *= w;
        count_ovf(p, nonfinite4(v0, v1, v2, v3), lane);
        float* dst = p.out + (size_t) (s / p.topk) * p.out_stride + col;
        if (col + 3 < p.H_out) ag_red_add4(dst, make_float4(v0, v1, v2, v3));
        else
        {
            if (col + 0 < p.H_out) atomicAdd(dst + 0, v0);
            if (col + 1 < p.H_out) atomicAdd(dst + 1, v1);
            if (col + 2 < p.H_out) atomicAdd(dst + 2, v2);
        }
    }
    __syncthreads();            // the rings are the next unit's
}

// A token with no active slot on this rank: its row is the shared term alone, or zeros
__device__ __forceinline__ void write_empty_row(const MoeCoop2Params& p, int row)
{
    for (int col = threadIdx.x; col < p.H_out; col += THREADS) {
        const size_t pos = (size_t)row * p.H + col;
        float shared = 0.0f;
        if (col < p.H) {
            if (p.sh_out_half)
                shared = p.sh_out_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.sh_out_half)[pos])
                                       : __half2float(p.sh_out_half[pos]);
            else if (p.sh_out) shared = p.sh_out[pos];
            if (p.res_bf16)
                shared += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.res_bf16)[pos]);
        }
        if (p.out_bf16) {
            reinterpret_cast<__nv_bfloat16*>(p.out_bf16)[(size_t)row * p.out_bf16_stride + col] =
                __float2bfloat16_rn(shared);
        } else {
            const size_t dst = (size_t)row * p.out_stride + col;
            if (p.out_half) p.out_half[dst] = __float2half_rn(shared);
            else p.out[dst] = shared;
        }
    }
}
// Down unit u of the step (u < run count * cg_b * ks_b). Fused kernel: the activation its k
// segment reads is published through run_ready and the initial output through out_ready, both
// awaited once the unit's weights are in flight; the unit then adds its partial into `out`
// (add_rows_out). Two-launch kernel B: partials, and the last arrival per (row, group) combines
template <class P, bool FUSED, bool Pair = false>
__device__ __forceinline__ void b_unit
(
    const MoeCoop2Params& p, const RunTable& rt, int u, int ks_b, int pfd,
    uint32_t* ring, half* abuf, const void* table, UnitShared& us, const int* run_ready
)
{
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int chunks = p.I / KC;
    const int ntiles = p.Ho / 16;

    const int ks = u % ks_b;
    const int group = (u / ks_b) % p.cg_b;
    const int run = u / (ks_b * p.cg_b);
    const int e = rt.r_exp[run];
    int nrows;
    load_run(rt, run, us.rows, nrows);

    const int c0 = chunks * ks / ks_b;
    const int c1 = chunks * (ks + 1) / ks_b;

    // Per-row inverse activation scale of the unit's k slice; after the gate/up groups that
    // slice reads are published (fused kernel: one run_ready bit per group, cg_a <= 32)
    auto scales = [&] ()
    {
        if (FUSED)
        {
            if (threadIdx.x == 0)
            {
                const int g0 = c0 * KC / GCOLS;
                const int g1 = (c1 * KC - 1) / GCOLS;
                const unsigned want = (g1 >= 31 ? 0xffffffffu : (2u << g1) - 1u) & ~((1u << g0) - 1u);
                while (true)
                {
                    unsigned v, o;
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(run_ready + run) : "memory");
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(o) : "l"(p.fctr + 2) : "memory");
                    if ((v & want) == want && o) break;
                    __nanosleep(64);
                }
                if (p.trace) us.tw = gtimer();
            }
            __syncthreads();
        }
        for (int rr = warp; rr < nrows; rr += NW)
        {
            const float sc = slice_scale(p, us.rows[rr], c0, c1, lane);
            if (lane == 0) us.inv[rr] = 1.0f / sc;     // exact: a power of two
        }
        __syncthreads();
    };
    const uint32_t* B32 = (const uint32_t*) p.d_words[e];

    FragC acc[WNT][2];
    unit_skinny_gemm<P, true, Pair>(p, B32, ntiles, group, c0, c1, us.rows, nrows, nullptr, us.inv, ring, abuf, table, pfd, acc, scales);
    if (p.act_auto) unscale_rows(acc, us.inv, nrows);
    if constexpr (FUSED)
    {
        add_rows_out<P>(p, e, group, us.rows, nrows, acc, (float*) ring);
        return;
    }
    float* part = p.part_b + (size_t) ks * p.slots * p.Ho;
    store_partials(part, p.Ho, ntiles, group, us.rows, nrows, acc);

    // One arrival per (token row, group) for each of the run's slots (distinct rows)
    __threadfence();
    if (threadIdx.x == 0) us.done = 0;
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int row = us.rows[threadIdx.x] / p.topk;
        int na = 0;
        for (int k = 0; k < p.topk; ++k) na += rt.slot_e[row * p.topk + k] >= 0 ? 1 : 0;
        const int expected = na * ks_b;
        if (atomicAdd(p.ctr_b + row * p.cg_b + group, 1) == expected - 1)
        {
            p.ctr_b[row * p.cg_b + group] = 0;
            atomicOr(&us.done, 1u << threadIdx.x);
        }
    }
    __syncthreads();
    const unsigned done = (p.dbg & 16) ? 0u : us.done;
    if (done)
    {
        __threadfence();
        if (!(p.dbg & 64)) combine_rows<P>(p, rt, ks_b, us.rows, nrows, done, group);
        else
            for (int rr = 0; rr < nrows; ++rr)
                if (done & (1u << rr))
                    combine_row<P>(p, ks_b, us.rows[rr] / p.topk, group, (float*) ring);
    }
    __syncthreads();
}

template <class P>
__global__ __launch_bounds__(THREADS, 2)
void exl3_moe_coop2_b_kernel(const MoeCoop2Params p)
{
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* ring = smem;
    half* abuf = (half*) (smem + NW * RING_WORDS);
    __shared__ RunTable rt;
    __shared__ UnitShared us;
    const void* table = nullptr;
    if constexpr (P::kTableBytes > 0)
    {
        __shared__ __align__(16) uint8_t lut_smem[P::kTableBytes > 0 ? P::kTableBytes : 4];
        P::load_table(lut_smem, threadIdx.x, THREADS);
        table = lut_smem;
    }

    // The activation, its peaks and the arrival counters are kernel A's: wait for it first
    arbi_pdl_wait();
    // Reset the gate/up stage's counters for the next call
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * THREADS) p.ctr_a[i] = 0;

    for (int row = blockIdx.x; row < p.bsz; row += gridDim.x)
        if (token_active_slots(p, row) == 0) write_empty_row(p, row);

    build_runs(p, rt, ring);

    const int ks_b = p.ks_b > 0 ? p.ks_b : pick_ks(rt.n_runs * p.cg_b, p.I / KC, gridDim.x, p.cap_b / p.slots, p.maxc_b);
    const int n_units = rt.n_runs * p.cg_b * ks_b;
    for (int u = blockIdx.x; u < n_units; u += gridDim.x)
        b_unit<P, false>(p, rt, u, ks_b, 0, ring, abuf, table, us, nullptr);
}

// ---------------------------------------------------------------------------------------------
// Fused kernel (one launch, gate/up and down at one bit width): blocks draw units from a ticket
// queue, every gate/up unit before any down unit. A down unit puts its weights in flight (ring
// and L2), then waits for the activation its k segment reads (run_ready: a bit per finished
// (run, group) epilogue) and for the initial output (out_ready, set by the block holding ticket
// 0), and adds its own partial into `out`: the split-K reduction happens in the units, with no
// last-arrival combine on the step's tail. A block only ever waits holding down tickets, and
// every gate/up ticket and ticket 0 are held by running blocks that never wait first, so the queue
// cannot deadlock whatever the residency. The last block out zeroes the queue, out_ready and
// run_ready for the next call; the gate/up arrival counters reset themselves. The gate/up side is
// deterministic (the two-launch kernels' decomposition and orders); the output's adds land in no
// fixed order.

template <class P, bool Pair>
__device__ __forceinline__ void fused_mixture(const MoeCoop2Params& p)
{
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* ring = smem;
    half* abuf = (half*) (smem + NW * RING_WORDS);
    __shared__ RunTable rt;
    __shared__ UnitShared us;
    const void* table = nullptr;
    if constexpr (P::kTableBytes > 0)
    {
        __shared__ __align__(16) uint8_t lut_smem[P::kTableBytes > 0 ? P::kTableBytes : 4];
        P::load_table(lut_smem, threadIdx.x, THREADS);
        table = lut_smem;
    }
    int* ticket = p.fctr;
    int* exits = p.fctr + 1;
    int* out_ready = p.fctr + 2;
    int* run_ready = p.fctr + 3;

    // PROGRAMMATIC LAUNCH (sm_90+): this block may have started under the previous kernel's tail.
    // Nothing it reads is constant before the run table (the queue is the previous call's to
    // zero, the routing the previous kernel's), so the wait is its first instruction. The
    // dependents are released by this grid's exit: its blocks fill the card.
    arbi_pdl_wait();
    trace_at(p, 0, gtimer());
    if (threadIdx.x == 0) us.next = atomicAdd(ticket, 1);
    __syncthreads();
    if (us.next == 0) init_out(p, out_ready);

    build_runs(p, rt, ring);

    const int nproj = p.gated ? 2 : 1;
    const int ks_a = p.ks_a > 0 ? p.ks_a : pick_ks(rt.n_runs * nproj * p.cg_a, p.Hi / KC, gridDim.x, p.cap_a / p.slots);
    const int ks_b = p.ks_b > 0 ? p.ks_b : pick_ks(rt.n_runs * p.cg_b, p.I / KC, gridDim.x, p.cap_b / p.slots, p.maxc_b);
    const int n_a = rt.n_runs * nproj * p.cg_a * ks_a;
    const int n_b = rt.n_runs * p.cg_b * ks_b;
    const int pfd_a = (n_a <= (int) gridDim.x && !(p.dbg & 4)) ? p.pfd : 0;
    const int pfd_b = (p.dbg & 4) ? 0 : p.pfd_b;


    int u = us.next;            // published by build_runs' barriers
    trace_at(p, 1, gtimer());
    int nu = 0;
    while (u < n_a + n_b)
    {
        __syncthreads();
        if (threadIdx.x == 0) { us.next = atomicAdd(ticket, 1); us.tw = 0; }
        const uint64_t t0 = gtimer();
        // us.next is read after the unit's own barriers
        if (u < n_a) a_unit<P, Pair>(p, rt, u, ks_a, pfd_a, ring, abuf, table, us, run_ready);
        else b_unit<P, true, Pair>(p, rt, u - n_a, ks_b, pfd_b, ring, abuf, table, us, run_ready);
        if (p.trace && threadIdx.x == 0 && nu < 14)
        {
            trace_at(p, 4 + nu * 4 + 0, (uint64_t) u);
            trace_at(p, 4 + nu * 4 + 1, t0);
            trace_at(p, 4 + nu * 4 + 2, us.tw);
            trace_at(p, 4 + nu * 4 + 3, gtimer());
        }
        ++nu;
        u = us.next;
    }
    trace_at(p, 2, gtimer());
    if (threadIdx.x == 0 && p.trace) trace_at(p, 3, (uint64_t) (n_a | (n_b << 16) | ((uint64_t) nu << 32)));

    // Last block out: every unit of the call is done; zero the queue and the run flags
    arbi_pdl_release();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        us.flag = atomicAdd(exits, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (us.flag)
    {
        if (p.out_bf16)
        {
            __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(p.out_bf16);
            for (int row = 0; row < p.bsz; ++row)
            {
                const float* src = p.out + (size_t) row * p.out_stride;
                __nv_bfloat16* dst = dst_base + (size_t) row * p.out_bf16_stride;
                for (int col = threadIdx.x * 4; col < p.H_out; col += THREADS * 4)
                {
                    if (col + 3 < p.H_out)
                    {
                        const float4 v = *reinterpret_cast<const float4*>(src + col);
                        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(dst + col) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                       *reinterpret_cast<const uint32_t*>(&p1));
                    }
                    else
                    {
                        for (int c = col; c < p.H_out; ++c) dst[c] = __float2bfloat16_rn(src[c]);
                    }
                }
            }
        }
        for (int i = threadIdx.x; i < rt.n_runs; i += THREADS) run_ready[i] = 0;
        if (threadIdx.x == 0) { *ticket = 0; *exits = 0; *out_ready = 0; }
    }
}

template <class P>
__global__ __launch_bounds__(THREADS, 2)
void exl3_moe_coop2_f_kernel(const MoeCoop2Params p)
{
    constexpr int SW = slice_words<P>();
    constexpr bool kCanPair = (SW * 2 <= 128) && (ring_depth<P>() * 2 * SW <= RING_WORDS);
    fused_mixture<P, kCanPair>(p);
}

// These constants match the host guard. Keep the runtime K split and
// expert ordering so the only rounding variation is the atomic combine.
template <class P>
__global__ __launch_bounds__(THREADS, 2)
void exl3_moe_coop2_f_q4_kernel(const MoeCoop2Params input)
{
    MoeCoop2Params p = input;
    p.gated = p.act_auto = p.x_bf16 = p.rw_bf16 = true;
    p.min_expert = p.max_expert = -1;
    p.H = p.H_out = p.x_stride = p.out_stride = p.Hi = p.Ho = 2048;
    p.I = 512;
    p.n_local = 256;
    p.topk = 8;
    p.cg_a = 2;
    p.cg_b = 8;
    p.act = MOE_COOP2_ACT_SILU;
    p.pfd = p.pfd_b = p.dbg = 0;
    p.trace = nullptr;
    p.out_half = nullptr;
    fused_mixture<P, true>(p);
}

}  // namespace exl3_moe_coop2_ns
