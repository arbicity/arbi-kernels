// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// One-pass activation prep for the int8 EXL3 prefill GEMM (#1861):
//
//     suh pre-scale  ->  128-wide Hadamard  ->  SIGMA k-relabel  ->  per-token int8
//
// FUSED, because the permutation is only free if it rides a pass that has to
// happen anyway. Leg A already spends one pass turning x into an fp16 A_had
// scratch; this replaces that pass and writes ONE byte per element instead of
// two, so the activation traffic goes DOWN.
//
// The Hadamard half is exllamav3's had_hf_r_128_inner, kept arithmetically
// identical (same fp32 intermediates, same r_scale, same __floats2half2_rn
// rounding is NOT applied -- see below) so the rotation this kernel produces is
// the rotation the fp16 leg produces.
//
// ONE DELIBERATE DIFFERENCE: upstream rounds the rotated value to fp16 before
// storing, because its consumer is an fp16 GEMM. Here the consumer is an int8
// quantiser, so the fp32 result goes straight into the amax and the rounding.
// Rounding to fp16 first and then to int8 would round twice for no reason.
//
// THE PERMUTATION. Lane t of a 128-block owns output elements 4t..4t+3, which
// sit inside the 16-group t/4 at rows 4*(t%4)+j. SIGMA sends those to
// {0,1,4,5}, {8,9,12,13}, {2,3,6,7}, {10,11,14,15} for t%4 = 0,1,2,3 -- two
// disjoint pairs each, so a lane's four bytes are no longer contiguous. Rather
// than split the store, each lane GATHERS the four bytes that belong at its own
// contiguous offset, which needs exactly two shuffles inside its group of four
// lanes plus one byte permute. No shared memory, no second store.

#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>  // moe_dense_prep allocates its per-call buffers
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <string_view>
#include <type_traits>
#include <torch/library.h>

#include "common/had128.cuh"
#include "common/pdl.cuh"
// Global namespace on purpose: exl3_moe_prep.cuh (included inside the a_prep namespace below) uses it too.
#include "common/glu_clamped.cuh"
// The MoE down prep's scaled rotation uses arbi_kernels::had128_warp_scaled from common/had128.cuh.

#define WARP 32

namespace arbi_serve_exl3_a_prep {

// The 128-wide butterfly lives in exl3_had128.cuh and is used from there.
// It was duplicated here, byte for byte, while that header was under
// concurrent edit. Two identical implementations of the same butterfly, in two
// files, held in parity by inspection, is the setup where a later correctness
// fix reaches one and not the other -- and both are on the numerics path. A
// test asserting the two agree would have been worse than one copy: it locks
// the duplication in and passes right up until someone edits both.
using exl3_had128::exl3_had_128_f32;

// THE BASIS THIS KERNEL IS BUILT FOR, stated so a reader cannot mistake the
// width for a tunable. The lane layout below is the 128 basis and nothing
// else: one warp, four elements per lane, the local H_4 over index bits 0-1
// and the lane XORs over bits 2-6 (``exl3_had_128_f32``). Every ``<< 7`` in this file is
// that layout's block stride, not a normalisation constant. Widening the
// basis is a rewrite of the lane mapping, so the header's width is asserted
// here rather than propagated into the shifts, where substituting it would
// read as if the kernel already generalised.
static_assert(exl3_had128::HAD_BASIS_WIDTH == 128,
              "exl3_a_prep's lane layout is the 128-wide Hadamard basis");


// SIGMA, applied at the STORE: lane t writes the four bytes that belong at
// 16*(t/4) + 4*(t%4) .. +3, gathered from the two lanes of its quad that hold
// them. SIGMA_INV[4m+jj] for m = t%4 selects source lane 4*(t/4) + (m>>1) and
// that lane + 2, taking byte pair (0,1) when m is even and (2,3) when it is odd.
__device__ __forceinline__ uint32_t sigma_gather(uint32_t packed, int lane)
{
    const int quad = lane & ~3;
    const int m = lane & 3;
    const uint32_t a = __shfl_sync(0xffffffff, packed, quad + (m >> 1));
    const uint32_t b = __shfl_sync(0xffffffff, packed, quad + (m >> 1) + 2);
    return (m & 1) ? __byte_perm(a, b, 0x7632) : __byte_perm(a, b, 0x5410);
}

// Byte offset of a lane's four gathered bytes in the GEMM's A-fragment buffer.
//
//   A_frag[m/16][k'/32][frag_lane][16], the 16 bytes being a0..a3 of
//   ``mma.m16n8k32.s8``: a0 = row grp, cols 4*tid..+3; a1 = row grp+8, same
//   cols; a2/a3 the same two rows at cols +16..+19.
//
// A lane of this kernel owns logical columns ``4*lane .. 4*lane+3`` of its
// 128-block, which is ONE of those four-byte slots exactly -- so the fragment
// layout costs an address, not a shuffle and not a byte of extra traffic.
__device__ __forceinline__ size_t frag_offset(int row_id, int b, int lane, int size_k)
{
    const int grp = row_id & 7;
    const int reg = (row_id >> 3 & 1) | (((lane >> 2) & 1) << 1);
    const int k32 = 4 * b + (lane >> 3);
    return ((size_t) ((row_id >> 4) * (size_k >> 5) + k32) * 32 + (4 * grp + (lane & 3))) * 16
           + reg * 4;
}

//: Consumers of one activation that a single pass can serve. The served graph
//: needs 3 (q/k/v), 2 (in_proj_qkv/in_proj_z) and 2 (gate/up); 8 is headroom.

// ---------------------------------------------------------------------------
// SOURCE POLICIES (#1861 prologue fusion)
//
// Every EXL3 linear on the prefill path is preceded by elementwise glue and,
// at three of the five sites, by a row reduction. Today that glue is a separate
// kernel: it WRITES the activation and this prep READS it straight back. Both
// passes are pure traffic, and the activation is the widest tensor in the block.
//
// A policy computes that activation into the register cache this kernel already
// keeps, so the intermediate is never written and never read. Everything
// downstream -- suh, the Hadamard, the amax, SIGMA, the fragment store, and the
// loop over G consumers -- is shared and appears exactly ONCE. A fork would
// have been five copies of that.
//
// WHICH ARITHMETIC, and it is measured rather than read off the source. The
// decoder layer is compiled (``@support_torch_compile`` on Qwen3_5Model), so
// Inductor fuses each glue with ``EXL3LinearBase.forward``'s ``x.to(float16)``
// and carries the intermediate in fp32 -- ``emulate_precision_casts`` is off.
// Reproducing the EAGER rounding instead would be a plausible wrong answer:
// tools/prologue_fusion/probe_glue_semantics.py and probe_norm_semantics.py
// measure the gap at 89% of fp16 results for silu*mul, 87% for the norm
// epilogue, and 55% for the residual add on its own.
//
// EVERY policy ends at fp16 and lets the shared code apply suh in fp16, because
// the served path materialises an fp16 activation at the quant boundary. A
// policy that stayed in fp32 across that boundary would emit a different int8
// than the leg it replaces.
// ---------------------------------------------------------------------------

struct StageHalf { half2 a, b; };
struct StageQuad { float v[4]; };

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<half>(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v)
{ return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ half from_f32<half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v)
{ return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }

// The MULTIPLY spelling, not the divide. Both are exact reformulations in real
// arithmetic and they are not the same in fp32: measured against the served
// (Triton) kernel over 71 M elements, ``x * (1/(1+expf(-x)))`` differs on
// 0.00069% of fp16 results and ``x / (1+expf(-x))`` on 0.0033% -- 4.8x worse.
// The multiply form lands exactly on ``x * torch.sigmoid(x)``, i.e. on the
// irreducible 1-ulp band between two fp32 sigmoid implementations.
// tools/prologue_fusion/probe_sigmoid_spelling.py scores all four spellings.
//: Four consecutive 2-byte elements as fp32, in one 8-byte load.
template <typename T> __device__ __forceinline__ void load4(const T* p, float v[4])
{
    static_assert(sizeof(T) == 2, "load4 reads four 2-byte elements");
    const uint2 w = *(const uint2*) p;
    const T* e = (const T*) &w;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = to_f32<T>(e[i]);
}
//: Four fp32 values rounded to ``T`` and stored in one 8-byte store.
template <typename T> __device__ __forceinline__ void store4(T* p, const float v[4])
{
    static_assert(sizeof(T) == 2, "store4 writes four 2-byte elements");
    uint2 w;
    T* e = (T*) &w;
    #pragma unroll
    for (int i = 0; i < 4; ++i) e[i] = from_f32<T>(v[i]);
    *(uint2*) p = w;
}
//: An fp32 residual stream (``ARBI_RESIDUAL_STREAM_DTYPE``): one 16-byte access, no rounding.
template <> __device__ __forceinline__ void load4<float>(const float* p, float v[4])
{
    const float4 w = *(const float4*) p;
    v[0] = w.x; v[1] = w.y; v[2] = w.z; v[3] = w.w;
}
template <> __device__ __forceinline__ void store4<float>(float* p, const float v[4])
{
    *(float4*) p = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void prefetch_l1(const void* p)
{
    asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}

__device__ __forceinline__ float sigmoid_f32(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// The activation already exists in HBM: read it. The shipped behaviour, and the
// G=1..G run of every grouped call.
struct SrcHalf
{
    using Stage = StageHalf;
    static constexpr bool ROW_REDUCE = false;
    const half* __restrict__ x;

    __device__ __forceinline__ float stage(size_t row, int off, Stage& s) const
    {
        const half2* xp = (const half2*) (x + row + off);
        s.a = xp[0]; s.b = xp[1];
        return 0.0f;
    }
    __device__ __forceinline__ void load_f32(size_t row, int off, float v[4]) const
    {
        load4(x + row + off, v);
    }
    __device__ __forceinline__ void emit(const Stage& s, int, float, half2& c0, half2& c1) const
    {
        c0 = s.a; c1 = s.b;
    }
};

// The activation as the ENGINE holds it. A bf16 residual stream reaching an
// fp16 prep costs a whole elementwise kernel per linear -- a round trip through
// HBM to change nothing but the exponent field -- and at one row that kernel is
// pure launch: ~403 of them in a 27B decode step, measured at 0.845 ms of a
// 27.7 ms TPOT. Reading bf16 here converts in a register instead.
//
// The RESULT IS UNCHANGED, which is why this is additive rather than a second
// numeric path: bf16 -> fp32 -> fp16 round-to-nearest-even is exactly what
// ``Tensor.to(float16)`` performs, so only the conversion's LOCATION moves.
//
// Stated precisely, because the obvious shorter claim is wrong. A bf16
// significand is 8 bits against fp16's 11, so the MANTISSA never rounds. The
// EXPONENT range does not nest -- bf16 carries fp32's range and fp16 saturates
// at 65504 -- so a large magnitude becomes inf in the stage; the un-rotated
// arm re-reads that group in fp32 (``load_f32``, see REFILLS in the kernel),
// and the rotated arm keeps the inf the cast it replaced produced. Below
// fp16's smallest normal the fp16 grid rounds too.
struct SrcBf16
{
    using Stage = StageHalf;
    static constexpr bool ROW_REDUCE = false;
    const __nv_bfloat16* __restrict__ x;

    __device__ __forceinline__ float stage(size_t row, int off, Stage& s) const
    {
        const __nv_bfloat162* xp = (const __nv_bfloat162*) (x + row + off);
        const __nv_bfloat162 a = xp[0];
        const __nv_bfloat162 b = xp[1];
        s.a = __floats2half2_rn(__bfloat162float(a.x), __bfloat162float(a.y));
        s.b = __floats2half2_rn(__bfloat162float(b.x), __bfloat162float(b.y));
        return 0.0f;
    }
    __device__ __forceinline__ void load_f32(size_t row, int off, float v[4]) const
    {
        load4(x + row + off, v);
    }
    __device__ __forceinline__ void emit(const Stage& s, int, float, half2& c0, half2& c1) const
    {
        c0 = s.a; c1 = s.b;
    }
};

// ``silu(gate) * up`` -- the glue in front of down_proj (I=17408, x64 layers).
// ``limit > 0`` is a clamped SwiGLU (Ricursive ``ffn_clamp_threshold``,
// DeepSeek-V4 ``swiglu_limit``): ``gate <= limit`` and ``|up| <= limit`` before
// the product. A RUNTIME field, not a template parameter: the branch is uniform
// across the grid and costs two compares per element where it is taken, while
// a template parameter would double every instantiation of this source.
template <typename T>
struct SrcSiluMul
{
    using Stage = StageHalf;
    static constexpr bool ROW_REDUCE = false;
    static constexpr bool ROW_VIEWS = true;
    const T* __restrict__ gate;
    const T* __restrict__ up;
    float limit;
    //: The operands' row stride, shared: ``size_k`` when contiguous, wider for column
    //: views of one ``[gate | up]`` buffer (the image models' ``ff_in`` output).
    int size_k;
    int64_t ld;

    __device__ __forceinline__ void load_f32(size_t row, int off, float m[4]) const
    {
        const size_t r = ld == size_k ? row : row / size_k * ld;
        const T* gp = gate + r + off;
        const T* up_ = up + r + off;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float gf = to_f32<T>(gp[i]);
            float uf = to_f32<T>(up_[i]);
            // arbi_glu_clamped.cuh's clamp, with the SATURATING NaN rule this glue has always had
            // (mainline results were measured with it); the MoE kernels propagate NaN like torch.clamp.
            if (limit > 0.0f) arbi_glu::clamp_operands<false>(gf, uf, limit);
            m[i] = gf * sigmoid_f32(gf) * uf;
        }
    }
    __device__ __forceinline__ float stage(size_t row, int off, Stage& s) const
    {
        float m[4];
        load_f32(row, off, m);
        s.a = __floats2half2_rn(m[0], m[1]);
        s.b = __floats2half2_rn(m[2], m[3]);
        return 0.0f;
    }
    __device__ __forceinline__ void emit(const Stage& s, int, float, half2& c0, half2& c1) const
    {
        c0 = s.a; c1 = s.b;
    }
};

// ``attn_out * sigmoid(gate)`` -- the glue in front of o_proj (x16 layers).
template <typename T>
struct SrcGateMul
{
    using Stage = StageHalf;
    static constexpr bool ROW_REDUCE = false;
    const T* __restrict__ attn;
    const T* __restrict__ gate;

    __device__ __forceinline__ void load_f32(size_t row, int off, float m[4]) const
    {
        const T* ap = attn + row + off;
        const T* gp = gate + row + off;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            m[i] = to_f32<T>(ap[i]) * sigmoid_f32(to_f32<T>(gp[i]));
    }
    __device__ __forceinline__ float stage(size_t row, int off, Stage& s) const
    {
        float m[4];
        load_f32(row, off, m);
        s.a = __floats2half2_rn(m[0], m[1]);
        s.b = __floats2half2_rn(m[2], m[3]);
        return 0.0f;
    }
    __device__ __forceinline__ void emit(const Stage& s, int, float, half2& c0, half2& c1) const
    {
        c0 = s.a; c1 = s.b;
    }
};

// ``Qwen3_5RMSNorm``, optionally fusing the residual add -- the glue in front of
// q/k/v (x16), in_proj_qkv/z (x48) and gate/up (x64).
//
// TWO ROUNDING AXES, both measured, and the second one is the trap. With ADD,
// the eager source writes ``residual + x`` into the bf16 residual buffer and
// then reads that buffer back for the reduction. The compiled graph stores the
// ROUNDED sum to the buffer -- the next layer must see exactly that -- while
// feeding the UNROUNDED fp32 sum to the norm. One add, two different values,
// and taking the rounded one for the norm misses 55% of fp16 results.
//
// The scale is ``(x32 * rsqrt(var + eps)) * folded``, in that association and
// in fp32, with ``folded = 1 + weight`` precomputed by ``prepare_for_compile``.
// ``Qwen3_5RMSNorm`` multiplies BEFORE the cast and the base ``RMSNorm`` casts
// before multiplying; only the former is on this path, and the two must not be
// factored together (layers.py says so at both sites).
template <typename T, bool ADD, typename TX = T>
struct SrcAddRMSNorm
{
    using Stage = StageQuad;
    static constexpr bool ROW_REDUCE = true;
    static constexpr bool WRITES_SUM = ADD;
    //: An fp16 ``x`` beside a bf16 residual is rounded to bf16 before anything reads
    //: it: that is the ``x.to(residual.dtype)`` the graph would otherwise run as its
    //: own launch in front of this prep (an fp16 GEMM output entering a bf16 residual
    //: stream; ``norm_input_cast``), done in a register. Any other pair (a residual
    //: stream of its own dtype, ``ARBI_RESIDUAL_STREAM_DTYPE``) promotes ``x`` exactly,
    //: as the eager add does.
    static constexpr bool ROUNDS_X = std::is_same_v<T, __nv_bfloat16> && std::is_same_v<TX, half>;
    //: ``x`` in its producer's dtype; ``T`` is the residual's.
    const TX* __restrict__ x;
    T* __restrict__ residual;          // mutated in place when ADD; else unused
    const float* __restrict__ folded;  // 1 + weight, fp32[size_k]
    //: Where the rounded sum goes when ADD: null is ``residual`` itself (in place);
    //: else this buffer, and ``residual`` is only read.
    T* __restrict__ sum;
    //: OPTIONAL per-channel fp32 shift added after the multiplier (null: none).
    const float* __restrict__ shift;
    //: The base ``RMSNorm`` convention: the normed row is rounded to ``T`` BEFORE the
    //: multiplier and the product is rounded to ``T`` again, as its source spells it.
    //: Off: the multiplier applies in fp32 straight to the fp16 boundary
    //: (``Qwen3_5RMSNorm``, ``GemmaRMSNorm``). A runtime field: uniform across the grid.
    bool cast_first;

    //: ``WRITE``: store the rounded sum here. The row-split launch reads with
    //: it off and stores each block's sum itself (:func:`store_sum`).
    template <bool WRITE = true>
    __device__ __forceinline__ float stage(size_t row, int off, Stage& s) const
    {
        // One 8-byte load per operand: the host requires 8-byte aligned rows.
        float xv[4];
        load4(x + row + off, xv);
        float ss = 0.0f;
        if constexpr (ADD)
        {
            float rv[4];
            load4(residual + row + off, rv);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                float v = xv[i];
                if constexpr (ROUNDS_X) v = to_f32<T>(from_f32<T>(v));
                xv[i] = v + rv[i];
            }
            // The buffer keeps the ROUNDED sum: it is the next layer's
            // input and the compiled graph rounds it here too.
            if constexpr (WRITE)
                store4(sum != nullptr ? sum + row + off : residual + row + off, xv);
        }
        else if constexpr (!std::is_same_v<TX, T>)
        {
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = to_f32<T>(from_f32<T>(xv[i]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            s.v[i] = xv[i];
            ss += xv[i] * xv[i];
        }
        return ss;
    }
    //: The rounded sum :func:`stage` would have stored, from the fp32 sums it staged.
    __device__ __forceinline__ void store_sum(size_t row, int off, const Stage& s) const
    {
        if constexpr (ADD)
            store4(sum != nullptr ? sum + row + off : residual + row + off, s.v);
    }
    //: Whether the sum goes to a buffer no CTA of this launch reads: each CTA may
    //: then store its own blocks' sums, with no arrival order to wait for.
    __device__ __forceinline__ bool sum_out_of_place() const { return ADD && sum != nullptr; }
    //: Warm L1 with the per-channel multiplier ``emit`` reads after the row's
    //: reduction, so that read is not a second serial trip to L2.
    __device__ __forceinline__ void prefetch(int off) const { prefetch_l1(folded + off); }
    // ``rinv`` is rsqrt(var + eps), completed across the row by the kernel.
    __device__ __forceinline__ void emit(const Stage& s, int off, float rinv,
                                         half2& c0, half2& c1) const
    {
        const float4 f = *(const float4*) (folded + off);
        if (!cast_first && shift == nullptr)
        {
            c0 = __floats2half2_rn(s.v[0] * rinv * f.x, s.v[1] * rinv * f.y);
            c1 = __floats2half2_rn(s.v[2] * rinv * f.z, s.v[3] * rinv * f.w);
            return;
        }
        const float m[4] = {f.x, f.y, f.z, f.w};
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float v = s.v[i] * rinv;
            if (cast_first) v = to_f32<T>(from_f32<T>(v));
            v = __fmul_rn(v, m[i]);
            if (shift != nullptr) v = __fadd_rn(v, shift[off + i]);
            y[i] = cast_first ? to_f32<T>(from_f32<T>(v)) : v;
        }
        c0 = __floats2half2_rn(y[0], y[1]);
        c1 = __floats2half2_rn(y[2], y[3]);
    }
};

#define MAX_GROUPS 8

// One input, G outputs. ONLY the HBM read of x is shared -- the rotation and
// the quantiser genuinely differ per consumer, because ``suh`` differs per
// consumer and a diagonal does not commute with a Hadamard. So x is cached in
// registers and everything downstream of it is redone per group.
struct GroupPtrs
{
    const half* suh[MAX_GROUPS];
    int8_t* out[MAX_GROUPS];
    float* scale[MAX_GROUPS];
    //: OPTIONAL, and null on every caller that does not need it.
    //:
    //: The normed activation is produced ONCE, before the per-consumer
    //: rotation, and lives in registers only long enough to be rotated G
    //: times. A consumer that cannot take an int8 A-fragment -- GDN's dense
    //: ``[B|A]`` projection, whose out_features is num_v_heads and so stays
    //: dense on every pack -- otherwise forces the whole reduction to be run
    //: a SECOND time just to obtain the same rows in fp16. Writing them here
    //: costs one store of what is already in hand.
    //:
    //: It must be the same rows the group quantises, not a recomputation: a
    //: second norm kernel would read the ROUNDED residual where this path
    //: gives its consumers the unrounded fp32 sum, and the two spellings
    //: differ on ~55% of fp16 results -- so ``b|a`` and ``q/k/v`` would be
    //: normed differently inside one layer.
    half* normed;
    //: OPTIONAL: the per-(row, RSUM_W-of-k) sums of the int8 this group emits,
    //: ``[rows_pad][size_k/RSUM_W]`` fp16, which a GGUF K-quant's min
    //: correction contracts against its per-column mins.  The 32 values of one
    //: GEMM k-step are the four bytes of eight consecutive lanes here, so the
    //: sum is three shuffles on the quantised bytes already in hand; SIGMA
    //: permutes inside those 32 and leaves it unchanged.  Null when no
    //: consumer reads it.
    half* rsum[MAX_GROUPS];
    //: THE GROUP THE SUMS ARE TAKEN OVER, which is the WEIGHT group of the
    //: arm that will read them -- 32 for ``Q4_K``/``Q5_K`` and 16 for
    //: ``Q2_K``.  A RUNTIME field rather than a template parameter: the two
    //: widths differ by one shuffle and one store index, and every other axis
    //: of this kernel (ITERS, NWARPS, FRAG, GROUPED, SRC, ROTATE, GROUP_W) is
    //: already a template one -- a ninth would double the instantiation count
    //: of a kernel that is built on every boot for a branch the whole warp
    //: takes together.
    //:
    //: SIXTEEN IS EXACTLY AS EXACT AS THIRTY-TWO HERE, and that is a property
    //: of SIGMA rather than a tolerance.  The relabel gathers lane ``t``'s
    //: four bytes from within its own quad (``lane & ~3``), so it permutes
    //: inside an aligned SIXTEEN and leaves a 16-wide sum unchanged for the
    //: same reason it leaves the 32-wide one unchanged.
    bool rsum16;
    //: EACH MEMBER'S OWN PADDED ROW COUNT, and its grouped table's row stride
    //: (0 for a per-token table). They are per member because the padding is
    //: a property of the consumer's GEMM plan, not of the activation: a plan
    //: holding a short-call tile pads a call in its band to that tile, and
    //: the members of one group hold different short tiles. The grid covers
    //: the widest; a block past a member's own padding writes nothing of it.
    int rows_pad[MAX_GROUPS];
    int scale_ld[MAX_GROUPS];
    //: THE ROW SPLIT (``RED_WARPS > 0`` launches only, null otherwise). A row's
    //: blocks spread over ``gridDim.y`` CTAs; each one recomputes the row's
    //: variance in the unsplit launch's own tree -- ``RED_WARPS`` warps of
    //: ``RED_ITERS`` blocks, a butterfly per warp, then the warps in order --
    //: so ``rinv`` and everything after it is bit for bit the unsplit launch's.
    //: The rounded sum is stored by the row's LAST CTA to arrive at
    //: ``counters[row]`` (which it resets to zero): a residual updated in
    //: place must not change under a sibling still reading it.
    int* counters;
};

// PER-128-GROUP SCALES (#1861).  One scale per (token, Hadamard block) instead
// of one per token: the 128-wide rotation equalises magnitudes INSIDE a block
// and not across blocks, so a per-token amax is set by whichever block is
// heaviest and spends its 127 levels there.
//
// THIS SIDE GETS CHEAPER, and that is a property of the loop that is already
// here.  ``const int b = warp + it * NWARPS`` gives a warp WHOLE 128-blocks, so
// a per-block amax is a warp shuffle and the per-row form's two
// ``__syncthreads()`` and its cross-warp max over ``sh_amax[NWARPS]`` both
// delete.  What it pays instead is ITERS warp reductions rather than one -- a
// strict deletion at ITERS=1, which is every in_features at or below 4096.
//
// The scale table is ``[nblocks][ld]`` with ld = rows, i.e. K-MAJOR: the GEMM's
// mainloop drains one group at a time and a warp's 32 lanes cover 8 consecutive
// rows, so this makes that read contiguous where a [rows][nblocks] table would
// make it an eight-way gather.
// THE UN-ROTATED ARM QUANTISES ONCE, and what replaces the rotation is the
// scale's GROUP rather than a second pass over the same row. One scale per row
// over an un-rotated activation is the weakest form this kernel emits: a single
// outlier channel sets the row's scale and every other channel is left with a
// handful of codes. A narrower GROUP_W shrinks the constituency that one heavy
// channel can spoil, which is the only lever here, and `GROUPED` is what
// selects it.
//
// A TWO-PLANE (extended-precision) SPELLING USED TO LIVE HERE and was removed
// with the rest of that path: it ran the activation through int8 twice for one
// answer, which doubles the emitted rows and therefore the prefill m-grid, and
// no amount of tuning recovers a doubling. The fidelity it reached, and the
// bar a replacement must clear, are recorded in
// docs/gguf-int8-activation-plane-bar.md.
//: q = rint(v * iv) clamped, its row sums and the relabelled store, for one 128-block: the
//: overflow tail's copy of a_prep_kernel's inline quant loop. The kernel keeps its own
//: inline: calling this from it moved ptxas allocations and added spill to instantiations
//: that never take the tail.
template <bool FRAG>
__device__ __forceinline__ void quant_store(const float (&v)[4], float iv, int b, int lane,
                                            int out_row, size_t row, int size_k, int8_t* out,
                                            half* rsum, bool rsum16)
{
    int q0 = max(-127, min(127, __float2int_rn(v[0] * iv)));
    int q1 = max(-127, min(127, __float2int_rn(v[1] * iv)));
    int q2 = max(-127, min(127, __float2int_rn(v[2] * iv)));
    int q3 = max(-127, min(127, __float2int_rn(v[3] * iv)));
    uint32_t packed = ((uint32_t) (q0 & 0xff))
                    | ((uint32_t) (q1 & 0xff) << 8)
                    | ((uint32_t) (q2 & 0xff) << 16)
                    | ((uint32_t) (q3 & 0xff) << 24);
    if (rsum != nullptr)
    {
        // the row sums as the kernel's inline loop writes them (see the comment there)
        int s = q0 + q1 + q2 + q3;
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        if (rsum16)
        {
            if ((lane & 3) == 0)
                rsum[(size_t) out_row * (size_k >> 4) + 8 * b + (lane >> 2)] =
                    __int2half_rn(s);
        }
        else
        {
            s += __shfl_xor_sync(0xffffffff, s, 4);
            if ((lane & 7) == 0)
                rsum[(size_t) out_row * (size_k >> 5) + 4 * b + (lane >> 3)] =
                    __int2half_rn(s);
        }
    }
    uint32_t w = sigma_gather(packed, lane);
    if constexpr (FRAG)
        *((uint32_t*) (out + frag_offset(out_row, b, lane, size_k))) = w;
    else
        *((uint32_t*) (out + row + (b << 7) + (lane << 2))) = w;
}

// THE fp16-OVERFLOW TAIL of the un-rotated prep (see REFILLS in a_prep_kernel). Out of line,
// so the fast path pays one predicate for it: an amax that overflowed fp16 is redone here
// from the fp32 source -- the row (per token) or each overflowing group -- over what the fast
// path stored, by the same threads.
template <int ITERS, int NWARPS, bool FRAG, bool GROUPED, int GROUP_W, typename SRC>
__device__ __noinline__ void overflow_tail(const SRC src, int8_t* out, float* scale,
                                           int scale_ld, half* rsum, bool rsum16, int out_row,
                                           size_t row, int b_base, int nblocks, int size_k,
                                           float* sh_amax)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if constexpr (GROUPED)
    {
        constexpr int LANES_PER_GROUP = GROUP_W / 4;
        constexpr int GROUPS_PER_BLOCK = 128 / GROUP_W;
        #pragma unroll 1
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (b < nblocks) src.load_f32(row, (b << 7) + (lane << 2), v);
            float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            #pragma unroll
            for (int i = LANES_PER_GROUP >> 1; i; i >>= 1)
                a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
            // the fp16 path's amax was inf exactly when this rounds past 65504
            const bool redo = a >= 65520.0f;
            if (!__any_sync(0xffffffff, redo) || b >= nblocks) continue;  // warp-uniform
            // the row sums shuffle across the warp, so every lane re-stores; a group that
            // did not overflow re-stores its fp16 values, the bytes it already holds
            if (!redo)
            {
                const half2 c0 = __floats2half2_rn(v[0], v[1]);
                const half2 c1 = __floats2half2_rn(v[2], v[3]);
                v[0] = __low2float(c0); v[1] = __high2float(c0);
                v[2] = __low2float(c1); v[3] = __high2float(c1);
                a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            }
            #pragma unroll
            for (int i = LANES_PER_GROUP >> 1; i; i >>= 1)
                a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
            if (redo && (lane % LANES_PER_GROUP) == 0)
                scale[(size_t) (b * GROUPS_PER_BLOCK + lane / LANES_PER_GROUP) * scale_ld
                      + out_row] = a * (1.0f / 127.0f);
            quant_store<FRAG>(v, a > 0.0f ? 127.0f / a : 0.0f, b, lane, out_row, row, size_k,
                              out, rsum, rsum16);
        }
    }
    else
    {
        float a = 0.0f;
        #pragma unroll 1
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            if (b >= nblocks) continue;
            float v[4];
            src.load_f32(row, (b << 7) + (lane << 2), v);
            a = fmaxf(a, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
        #pragma unroll
        for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
        __syncthreads();
        if (lane == 0) sh_amax[warp] = a;
        __syncthreads();
        a = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) a = fmaxf(a, sh_amax[w]);
        if (threadIdx.x == 0) scale[out_row] = a * (1.0f / 127.0f);
        const float iv = a > 0.0f ? 127.0f / a : 0.0f;
        #pragma unroll 1
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            if (b >= nblocks) continue;
            float v[4];
            src.load_f32(row, (b << 7) + (lane << 2), v);
            quant_store<FRAG>(v, iv, b, lane, out_row, row, size_k, out, rsum, rsum16);
        }
    }
}
template <int ITERS, int NWARPS, bool FRAG, bool GROUPED, typename SRC,
          bool ROTATE = true, int GROUP_W = 128, int RED_ITERS = 0, int RED_WARPS = 0>
__global__ __launch_bounds__(WARP * NWARPS)
void a_prep_kernel
(
    const SRC src,
    GroupPtrs gp,
    int n_groups,
    int size_k,
    float r_scale,
    int size_m,
    float eps
)
{
    arbi_pdl_enter();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nblocks = size_k >> 7;
    //: The row split: this launch's ``(ITERS, NWARPS)`` place the row's blocks over
    //: CTAs, and ``(RED_ITERS, RED_WARPS)`` are the unsplit launch's, whose
    //: variance tree each CTA rebuilds. Each warp stands in for ``RED_VW`` of
    //: those warps and keeps their fp32 sums for the rounded store.
    constexpr bool SPLIT = RED_WARPS > 0;
    constexpr int RED_VW = SPLIT ? (RED_WARPS + NWARPS - 1) / NWARPS : 1;
    typename SRC::Stage kept[RED_VW][SPLIT ? RED_ITERS : 1];
    const int block_row = (int) blockIdx.x;
    const size_t row = (size_t) block_row * size_k;
    //: THE ROW'S BLOCKS SPLIT ACROSS `blockIdx.y` where nothing spans them:
    //: per-(row, block) scales and no row reduction in the source. Each warp's
    //: 128-block is then its own unit end to end, so a CTA may hold any run of
    //: them; one CTA per row put 16 CTAs on a 128-SM card at a 16-row slate.
    //: A ``SPLIT`` launch splits a row-reducing source the same way, once the
    //: reduction is rebuilt per CTA (below).
    const int b_base = (GROUPED && (SPLIT || !SRC::ROW_REDUCE))
                           ? (int) blockIdx.y * NWARPS * ITERS : 0;

    // A-fragment mode pads M up to the GEMM's TILE_M and the padding rows must
    // read as zero, or the tail tile contracts against whatever the scratch
    // buffer held. They are written here rather than memset separately so the
    // buffer is never touched twice.
    if constexpr (FRAG)
    {
        if (block_row >= size_m)
        {
            #pragma unroll
            for (int it = 0; it < ITERS; ++it)
            {
                const int b = b_base + warp + it * NWARPS;
                if (b >= nblocks) continue;
                const size_t off = frag_offset(block_row, b, lane, size_k);
                for (int g = 0; g < n_groups; ++g)
                {
                    if (block_row >= gp.rows_pad[g]) continue;
                    *((uint32_t*) (gp.out[g] + off)) = 0u;
                    //: the pad row's sums, at whichever width the consumer
                    //: reads -- a tail tile's unused rows ride the same MMA
                    //: over the same min plane, so a group left unwritten is
                    //: whatever the scratch held.
                    if (gp.rsum[g] != nullptr)
                    {
                        if (gp.rsum16)
                        {
                            if ((lane & 3) == 0)
                                gp.rsum[g][(size_t) block_row * (size_k >> 4) + 8 * b
                                           + (lane >> 2)] = __float2half_rn(0.0f);
                        }
                        else if ((lane & 7) == 0)
                        {
                            gp.rsum[g][(size_t) block_row * (size_k >> 5) + 4 * b
                                       + (lane >> 3)] = __float2half_rn(0.0f);
                        }
                    }
                    // A grouped table sized to the padded rows carries a
                    // scale for this row too, and the GEMM that stages the
                    // table by whole tile reads it: it must be a finite
                    // number, not whatever the buffer held, or 0 * NaN
                    // reaches a padded accumulator the epilogue then drops
                    // -- silently right until it is not.
                    if constexpr (GROUPED)
                    {
                        // One entry per GROUP, not per block: a narrower
                        // GROUP_W puts 128/GROUP_W of them inside b, and every
                        // one of them is read by the staging tile.
                        constexpr int LPG_PAD = GROUP_W / 4;
                        constexpr int GPB_PAD = 128 / GROUP_W;
                        const int ld = gp.scale_ld[g];
                        if ((lane % LPG_PAD) == 0 && (int) block_row < ld)
                        {
                            const int grp = b * GPB_PAD + lane / LPG_PAD;
                            gp.scale[g][(size_t) grp * ld + block_row] = 0.0f;
                        }
                    }
                }
                // A padded row's normed values are read by the dense consumer
                // exactly as its int8 siblings are, so it owes them the same
                // defined zero rather than whatever the buffer held.
                if (gp.normed != nullptr)
                {
                    half2* np = (half2*) (gp.normed + (size_t) block_row * size_k
                                          + (b << 7) + (lane << 2));
                    np[0] = __float2half2_rn(0.0f);
                    np[1] = __float2half2_rn(0.0f);
                }
            }
            return;
        }
    }

    // fp16 saturates at 65504 where the engine's bf16 does not: a DiT's SwiGLU
    // product reaches 7e4 and its residual 2e6. Un-rotated, a scale group (or,
    // per token, the row) whose fp16 amax is inf is re-read in fp32 from the
    // source and quantised from that; every finite group keeps the fp16 value,
    // so its int8 is unchanged. The rotated (EXL3) arm keeps fp16 throughout:
    // its suh product and Hadamard are fp16 parity with exllamav3, and the
    // norm sources' fp32 row is gone by the time the amax is known.
    constexpr bool REFILLS = !ROTATE && !SRC::ROW_REDUCE
                             && requires(float* v) { src.load_f32(size_t{0}, 0, v); };
    // The shared half: the activation is produced ONCE and kept in registers,
    // so G consumers cost one production rather than G -- whether that
    // production is a read from HBM (SrcHalf) or the glue this prep absorbed.
    __shared__ float sh_amax[NWARPS];
    half2 xc[ITERS][2];
    // What this thread reads only after the row's reduction -- the norm's
    // multiplier and the first consumers' ``suh`` -- is pulled into L1 now, so
    // those reads overlap the row's loads instead of following them.
    #pragma unroll
    for (int it = 0; it < ITERS; ++it)
    {
        const int b = b_base + warp + it * NWARPS;
        if (b >= nblocks) continue;
        const int off = (b << 7) + (lane << 2);
        if constexpr (requires { src.prefetch(0); }) src.prefetch(off);
        if constexpr (ROTATE)
        {
            #pragma unroll
            for (int g = 0; g < 2; ++g)
                if (g < n_groups) prefetch_l1(gp.suh[g] + off);
        }
    }
    {
        typename SRC::Stage stage[ITERS];
        float part = 0.0f;
        if constexpr (SPLIT)
        {
            // An out-of-place sum is read by no CTA of this launch, so each CTA
            // stores its own blocks' sums here; in place, the row's last CTA does.
            bool own_sum = false;
            if constexpr (requires { src.sum_out_of_place(); }) own_sum = src.sum_out_of_place();
            #pragma unroll
            for (int it = 0; it < ITERS; ++it)
            {
                const int b = b_base + warp + it * NWARPS;
                if (b >= nblocks) continue;
                if (own_sum)
                    src.template stage<true>(row, (b << 7) + (lane << 2), stage[it]);
                else
                    src.template stage<false>(row, (b << 7) + (lane << 2), stage[it]);
            }
        }
        else
        {
            #pragma unroll
            for (int it = 0; it < ITERS; ++it)
            {
                const int b = b_base + warp + it * NWARPS;
                if (b >= nblocks) continue;
                part += src.stage(row, (b << 7) + (lane << 2), stage[it]);
            }
        }

        // A policy carrying a row reduction (RMSNorm's variance) needs it
        // complete before ANY element can be scaled, so it is finished here,
        // once, rather than per consumer. sh_amax is reused: it is not live
        // until the first group's amax, and a separate array would cost smem
        // for every policy that has no reduction.
        float rinv = 0.0f;
        if constexpr (SPLIT)
        {
            // The unsplit launch's tree, rebuilt: warp ``w`` of that launch
            // summed its blocks ``w + it * RED_WARPS`` in ``it`` order, then the
            // butterfly, then the warps in order. Unrolled, so every load of the
            // row is in flight at once.
            __shared__ float sh_part[RED_WARPS];
            #pragma unroll
            for (int k = 0; k < RED_VW; ++k)
            {
                const int w = warp + k * NWARPS;
                float p = 0.0f;
                #pragma unroll
                for (int it = 0; it < RED_ITERS; ++it)
                {
                    const int b = w + it * RED_WARPS;
                    if (w >= RED_WARPS || b >= nblocks) continue;
                    p += src.template stage<false>(row, (b << 7) + (lane << 2), kept[k][it]);
                }
                #pragma unroll
                for (int i = 16; i; i >>= 1) p += __shfl_xor_sync(0xffffffff, p, i);
                if (lane == 0 && w < RED_WARPS) sh_part[w] = p;
            }
            __syncthreads();
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < RED_WARPS; ++w) tot += sh_part[w];
            rinv = rsqrtf(tot / (float) size_k + eps);
        }
        else if constexpr (SRC::ROW_REDUCE)
        {
            #pragma unroll
            for (int i = 16; i; i >>= 1) part += __shfl_xor_sync(0xffffffff, part, i);
            if (lane == 0) sh_amax[warp] = part;
            __syncthreads();
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += sh_amax[w];
            rinv = rsqrtf(tot / (float) size_k + eps);
            __syncthreads();  // sh_amax is about to be reused for the amax
        }

        #pragma unroll
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            xc[it][0] = __float2half2_rn(0.0f);
            xc[it][1] = __float2half2_rn(0.0f);
            if (b >= nblocks) continue;
            src.emit(stage[it], (b << 7) + (lane << 2), rinv, xc[it][0], xc[it][1]);
        }
        // The normed rows, for a consumer that cannot read an A-fragment.
        // Outside the group loop because the value is pre-rotation and shared;
        // inside it, G writers would race for one destination.
        if (gp.normed != nullptr)
        {
            #pragma unroll
            for (int it = 0; it < ITERS; ++it)
            {
                const int b = b_base + warp + it * NWARPS;
                if (b >= nblocks) continue;
                half2* np = (half2*) (gp.normed + row + (b << 7) + (lane << 2));
                np[0] = xc[it][0];
                np[1] = xc[it][1];
            }
        }
    }
    float h[ITERS][4];

    for (int g = 0; g < n_groups; ++g)
    {
        const half* __restrict__ suh = gp.suh[g];
        (void) suh;
        float amax = 0.0f;
        //: the per-BLOCK amax, one entry per 128-block this warp owns.
        float bmax[ITERS];

        #pragma unroll
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            h[it][0] = h[it][1] = h[it][2] = h[it][3] = 0.0f;
            bmax[it] = 0.0f;
            if (b >= nblocks) continue;

            if constexpr (ROTATE)
            {
                const half2* sp = (const half2*) (suh + (b << 7) + (lane << 2));
                half2 v0 = __hmul2(xc[it][0], sp[0]);
                half2 v1 = __hmul2(xc[it][1], sp[1]);

                float a0 = __low2float(v0), a1 = __high2float(v0);
                float a2 = __low2float(v1), a3 = __high2float(v1);
                float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
                exl3_had_128_f32(t0, t1, t2, t3, lane);

                h[it][0] = t0 * r_scale; h[it][1] = t1 * r_scale;
                h[it][2] = t2 * r_scale; h[it][3] = t3 * r_scale;
            }
            else
            {
                // NO ROTATION, AND NO suh. A GGUF weight is in no rotated
                // basis: the repack applies SIGMA and nothing else, and no
                // GGUF artifact produces or expects a `suh`/`svh`. Feeding
                // this arm a rotated fragment RUNS -- plausible magnitudes,
                // nothing out of range, no shape to disagree with -- and is
                // wrong by an orthogonal transform on one operand.
                //
                // The positions do not move. The 128-wide Hadamard is an
                // in-place transform whose output element index equals its
                // input's -- lane L holds elements (b<<7)+(lane<<2)+0..3 on
                // both sides of it -- so `sigma_gather` and `frag_offset`
                // name the same columns either way and only the VALUES change.
                // That is what makes this a substitution rather than a second
                // addressing scheme.
                //
                // `r_scale` goes with the butterfly it normalises, so it is
                // absent here too; the quantiser's own amax is what sets the
                // output range, and it is computed from these values.
                h[it][0] = __low2float(xc[it][0]);
                h[it][1] = __high2float(xc[it][0]);
                h[it][2] = __low2float(xc[it][1]);
                h[it][3] = __high2float(xc[it][1]);
            }
            bmax[it] = fmaxf(fmaxf(fabsf(h[it][0]), fabsf(h[it][1])),
                             fmaxf(fabsf(h[it][2]), fabsf(h[it][3])));
            amax = fmaxf(amax, bmax[it]);
        }

        //: the fragment row this block emits. One per input row: the
        //: un-rotated arm quantises once.
        const int out_row = (int) block_row;
        float inv = 0.0f;
        float invb[ITERS];
        //: an amax that overflowed fp16 (see REFILLS): re-quantised from fp32 below.
        bool over = false;
        (void) over;
        if constexpr (GROUPED)
        {
            // A warp OWNS the 128-wide block b, so the reduction never
            // leaves the warp: no barrier, no shared array, no cross-warp
            // pass. GROUP_W narrower than the block just stops the
            // butterfly early -- lane L holds elements 4L..4L+3 of the
            // block (see the store below and `frag_offset`), so a
            // GROUP_W-wide group is exactly GROUP_W/4 CONSECUTIVE lanes and
            // a partial `__shfl_xor` reduction over that many lanes is the
            // group's amax and nothing else. It is the same arithmetic the
            // row sums already do, and at the same two widths they stop at.
            constexpr int LANES_PER_GROUP = GROUP_W / 4;
            constexpr int GROUPS_PER_BLOCK = 128 / GROUP_W;
            static_assert(GROUP_W >= 4 && GROUP_W <= 128 && (GROUP_W & (GROUP_W - 1)) == 0,
                          "GROUP_W must be a power of two in [4, 128]: it is a whole "
                          "number of lanes inside one 128-wide block");
            #pragma unroll
            for (int it = 0; it < ITERS; ++it)
            {
                float a = bmax[it];
                #pragma unroll
                for (int i = LANES_PER_GROUP >> 1; i; i >>= 1)
                    a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
                invb[it] = a > 0.0f ? 127.0f / a : 0.0f;
                const int b = b_base + warp + it * NWARPS;
                if constexpr (REFILLS) over |= isinf(a);
                if ((lane % LANES_PER_GROUP) == 0 && b < nblocks)
                {
                    const int grp = b * GROUPS_PER_BLOCK + lane / LANES_PER_GROUP;
                    gp.scale[g][(size_t) grp * gp.scale_ld[g] + out_row] = a * (1.0f / 127.0f);
                }
            }
        }
        else
        {
            // Row amax: warp reduce, then across warps. The scale is a property
            // of the whole token, so every warp must see the same value or the
            // row is quantised against two different denominators.
            #pragma unroll
            for (int i = 16; i; i >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, i));
            __syncthreads();
            if (lane == 0) sh_amax[warp] = amax;
            __syncthreads();
            amax = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) amax = fmaxf(amax, sh_amax[w]);
            if constexpr (REFILLS) over = isinf(amax);  // block-uniform
            inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            if (threadIdx.x == 0) gp.scale[g][out_row] = amax * (1.0f / 127.0f);
            #pragma unroll
            for (int it = 0; it < ITERS; ++it) invb[it] = inv;
        }

        #pragma unroll
        for (int it = 0; it < ITERS; ++it)
        {
            const int b = b_base + warp + it * NWARPS;
            if (b >= nblocks) continue;
            const float iv = invb[it];
            int q0 = max(-127, min(127, __float2int_rn(h[it][0] * iv)));
            int q1 = max(-127, min(127, __float2int_rn(h[it][1] * iv)));
            int q2 = max(-127, min(127, __float2int_rn(h[it][2] * iv)));
            int q3 = max(-127, min(127, __float2int_rn(h[it][3] * iv)));
            uint32_t packed = ((uint32_t) (q0 & 0xff))
                            | ((uint32_t) (q1 & 0xff) << 8)
                            | ((uint32_t) (q2 & 0xff) << 16)
                            | ((uint32_t) (q3 & 0xff) << 24);
            if (gp.rsum[g] != nullptr)
            {
                // Lanes 8j..8j+7 hold GEMM k-step 4b+j (see frag_offset), so
                // the k-step's sum is a reduction over eight lanes of the four
                // bytes each already holds.  |sum| <= 32*127 = 4064 and fp16
                // is exact only to 2048: a sum past that rounds to even.
                // This is a quantized-integer sum, subsequently scaled by
                // GEMM; llama.cpp Q8_1 instead stores the original input sum.
                //
                // THE 16-WIDE SUM IS THE SAME REDUCTION STOPPED ONE SHUFFLE
                // EARLY. A QUAD of lanes (4 * 4 bytes) is sixteen consecutive
                // k, which is the group `Q2_K`, `Q3_K` and `Q6_K` carry -- and
                // it is the unit SIGMA gathers within, so the relabel leaves
                // this sum unchanged exactly as it leaves the 32-wide one.
                // |sum| <= 16*127 = 2032, which fp16 holds exactly.
                int s = q0 + q1 + q2 + q3;
                s += __shfl_xor_sync(0xffffffff, s, 1);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                if (gp.rsum16)
                {
                    if ((lane & 3) == 0)
                        gp.rsum[g][(size_t) out_row * (size_k >> 4) + 8 * b + (lane >> 2)] =
                            __int2half_rn(s);
                }
                else
                {
                    s += __shfl_xor_sync(0xffffffff, s, 4);
                    if ((lane & 7) == 0)
                        gp.rsum[g][(size_t) out_row * (size_k >> 5) + 4 * b + (lane >> 3)] =
                            __int2half_rn(s);
                }
            }
            uint32_t w = sigma_gather(packed, lane);
            if constexpr (FRAG)
                *((uint32_t*) (gp.out[g] + frag_offset(out_row, b, lane, size_k))) = w;
            else
                *((uint32_t*) (gp.out[g] + row + (b << 7) + (lane << 2))) = w;
        }
        if constexpr (REFILLS)
        {
            // GROUPED: any lane's group; per token: block-uniform
            if (GROUPED ? __any_sync(0xffffffff, over) : over)
                overflow_tail<ITERS, NWARPS, FRAG, GROUPED, GROUP_W>(
                    src, gp.out[g], gp.scale[g], gp.scale_ld[g], gp.rsum[g], gp.rsum16, out_row,
                    row, b_base, nblocks, size_k, sh_amax);
        }
    }

    if constexpr (SPLIT)
    {
        bool own_sum = false;
        if constexpr (requires { src.sum_out_of_place(); }) own_sum = src.sum_out_of_place();
        if constexpr (SRC::WRITES_SUM)
        {
            if (!own_sum)
            {
                // Every read of this row's residual above is complete; the last CTA to
                // arrive is the one that may overwrite it.
                __shared__ int sh_last;
                __syncthreads();
                if (threadIdx.x == 0)
                {
                    __threadfence();
                    const int arrived = atomicAdd(gp.counters + block_row, 1);
                    sh_last = arrived == (int) gridDim.y - 1;
                    if (sh_last) gp.counters[block_row] = 0;
                }
                __syncthreads();
                if (sh_last)
                {
                    __threadfence();
                    #pragma unroll
                    for (int k = 0; k < RED_VW; ++k)
                    {
                        #pragma unroll
                        for (int it = 0; it < RED_ITERS; ++it)
                        {
                            const int w = warp + k * NWARPS;
                            const int b = w + it * RED_WARPS;
                            if (w < RED_WARPS && b < nblocks)
                                src.store_sum(row, (b << 7) + (lane << 2), kept[k][it]);
                        }
                    }
                }
            }
        }
    }
}

//: The ``(ITERS, NWARPS)`` of a one-CTA-per-row launch over ``nblocks`` 128-blocks:
//: NWARPS capped by the block count, ITERS what is left over; (0, 0) past the
//: register budget. A table (``tools/kernel_census`` reads it).
static inline void row_ladder(int nblocks, int& iters, int& nwarps)
{
    if (nblocks <= 4)        { iters = 1; nwarps = 4; }
    else if (nblocks <= 8)   { iters = 1; nwarps = 8; }
    else if (nblocks <= 16)  { iters = 1; nwarps = 16; }
    else if (nblocks <= 32)  { iters = 1; nwarps = 32; }
    else if (nblocks <= 64)  { iters = 2; nwarps = 32; }
    else if (nblocks <= 96)  { iters = 3; nwarps = 32; }
    else if (nblocks <= 128) { iters = 4; nwarps = 32; }
    else if (nblocks <= 160) { iters = 5; nwarps = 32; }
    else if (nblocks <= 192) { iters = 6; nwarps = 32; }
    else                     { iters = 0; nwarps = 0; }
}

#define LAUNCH_W(iters, nwarps, frag, grp, rot, gw)                                      \
    ARBI_PDL_LAUNCH((a_prep_kernel<iters, nwarps, frag, grp, SRC, rot, gw>),            \
                    dim3(grid, grid_y), dim3(WARP * nwarps), 0, stream,                  \
                    src, gp, n_groups, size_k, r_scale, rows, eps)
#define LAUNCH_T(iters, nwarps, frag, grp, rot) LAUNCH_W(iters, nwarps, frag, grp, rot, 128)
//: A GROUPED launch, dispatched on the width the scale table's extent declared.
//: The width is a template parameter because the reduction's lane count is, so
//: the three served widths are three instantiations and a fourth is a refusal
//: rather than a silently wrong stride.
#define LAUNCH_G(iters, nwarps, frag, rot)                                                \
    do { if (group_w == 32)      { LAUNCH_W(iters, nwarps, frag, true, rot, 32); }         \
         else if (group_w == 64) { LAUNCH_W(iters, nwarps, frag, true, rot, 64); }         \
         else                    { LAUNCH_W(iters, nwarps, frag, true, rot, 128); }        \
    } while (0)
// The UN-ROTATED arm is FRAG-only and single-group: it exists for GGUF, which
// has one consumer per call and reads the A-fragment.
//
// IT QUANTISES ONCE, and the scale's GROUP is the only axis. A per-token table
// is the weakest of them and is what a type with no grouped ladder entry gets;
// a per-(row, k-group) table is what llama.cpp reaches its own fidelity with,
// and which of the served widths to take is a measurement
// (docs/receipts/gguf-activation-group-width-*.md). The two-plane spelling that
// used to sit beside them emitted 2*rows for one answer and was removed with
// the rest of that path; docs/gguf-int8-activation-plane-bar.md holds the
// fidelity bar it set.
#define LAUNCH(iters, nwarps)                                                            \
    do { if (!rotate) {                                                                   \
             TORCH_CHECK(frag,                                                            \
                         "the un-rotated prep is the A-fragment arm; no dense "           \
                         "row-major instantiation of it was built");                      \
             if (grouped) { LAUNCH_G(iters, nwarps, true, false); }                       \
             else { LAUNCH_T(iters, nwarps, true, false, false); } }                      \
         else if (frag && grouped) { LAUNCH_G(iters, nwarps, true, true); }                \
         else if (frag) { LAUNCH_T(iters, nwarps, true, false, true); }                    \
         else if (grouped) { LAUNCH_G(iters, nwarps, false, true); }                       \
         else { LAUNCH_T(iters, nwarps, false, false, true); } } while (0)

//: A source that reads row views through its own row stride (``ROW_VIEWS``); every other
//: source walks ``x`` as contiguous rows.
template <typename S, typename = void> struct row_views : std::false_type {};
template <typename S>
struct row_views<S, std::void_t<decltype(S::ROW_VIEWS)>> : std::bool_constant<S::ROW_VIEWS> {};

// ONE implementation behind every entry point. The single-output ops are the
// G=1 call, not a second code path, so they cannot drift from the grouped one.
//
// ``rows_pad`` carries ONE ENTRY PER GROUP in A-fragment mode and is empty in
// row-major mode. Each member's fragment, scale table and pad rows are sized
// to its own entry; there is no group-wide row count to agree on.
//: What every entry point's operands resolve to: the group table, the quantiser the
//: scale extents declare, and the rows the launch covers. One validation for the
//: one-row-per-CTA prep and the tiled shrinking prep, so the two accept the same
//: buffers and cannot drift on what a table's extent means.
struct PrepPlan
{
    GroupPtrs gp{};
    int rows = 0, size_k = 0, n_groups = 0, group_w = 0;
    bool grouped = false, rsum_seen = false;
    int64_t grid_rows = 0;
};

static inline PrepPlan plan_prep(bool row_views_ok, const at::Tensor& x, at::TensorList suh,
                          at::TensorList out, at::TensorList scale, at::IntArrayRef rows_pad,
                          bool frag, const c10::optional<at::Tensor>& normed,
                          at::TensorList rsum, bool rotate)
{
    TORCH_CHECK(x.dim() == 2 && (x.is_contiguous() || (row_views_ok && x.stride(1) == 1)),
                "x must be 2-D contiguous");
    const int rows = x.size(0);
    const int size_k = x.size(1);
    TORCH_CHECK(size_k % exl3_had128::HAD_BASIS_WIDTH == 0,
                "in_features must be a multiple of the Hadamard basis width ",
                exl3_had128::HAD_BASIS_WIDTH);

    //: The un-rotated arm takes NO `suh` at all, so the group count comes from
    //: the outputs there. Taking a `suh` it would ignore is how an op ends up
    //: selectable by the shape of an argument rather than by its name.
    const int n_groups = rotate ? (int) suh.size() : (int) out.size();
    //: An un-rotated launch that writes the normed rows may write no fragment.
    const int min_groups = (!rotate && normed.has_value() && normed->numel() > 0) ? 0 : 1;
    TORCH_CHECK(n_groups >= min_groups && n_groups <= MAX_GROUPS,
                "a_prep takes ", min_groups, "..", MAX_GROUPS, " groups, got ", n_groups);
    TORCH_CHECK((int) out.size() == n_groups && (int) scale.size() == n_groups,
                "suh, out and scale must all have one entry per group");
    TORCH_CHECK(rotate || suh.empty(),
                "the un-rotated prep takes no suh; one was passed, which would "
                "be silently ignored and read as though the caller had rotated");
    //: Fragment rows this launch EMITS, which is one per input row: the
    //: un-rotated arm quantises once. It was 2*rows while a second int8 plane
    //: carried what the first rounded away, and that plane is gone.
    const int64_t emit_rows = rows;
    TORCH_CHECK(!frag || (int) rows_pad.size() == n_groups,
                "A-fragment mode takes one rows_pad per group: ", n_groups,
                " groups, ", rows_pad.size(), " rows_pad");
    int64_t grid_rows = rows;
    if (frag)
    {
        for (int g = 0; g < n_groups; ++g)
        {
            TORCH_CHECK(rows_pad[g] >= rows && rows_pad[g] % 16 == 0,
                        "rows_pad[", g, "] = ", rows_pad[g], ": A-fragment mode needs "
                        "rows_pad >= rows (", rows, ") and a whole 16-row m-tile");
            grid_rows = std::max(grid_rows, (int64_t) rows_pad[g]);
        }
        TORCH_CHECK(size_k % 32 == 0, "A-fragment mode needs size_k % 32 == 0");
    }

    GroupPtrs gp{};
    if (normed.has_value() && normed->numel() > 0)
    {
        // Same rows, same width, same layout as the int8 the group emits --
        // the point of this output is that it IS those rows, so a shape that
        // merely fits would let a caller be served a different reduction.
        TORCH_CHECK(normed->scalar_type() == at::kHalf && normed->is_contiguous(),
                    "normed must be contiguous fp16");
        TORCH_CHECK(normed->dim() == 2 && normed->size(1) == size_k,
                    "normed must be [rows, size_k]; got ", normed->sizes());
        TORCH_CHECK(normed->size(0) >= grid_rows,
                    "normed has ", normed->size(0), " rows but the launch writes ",
                    grid_rows, " -- the pad rows are written too, up to the widest "
                    "member's padding, so a short buffer is an out-of-bounds store "
                    "rather than a narrow one");
        gp.normed = (half*) normed->data_ptr();
    }
    bool grouped = false;
    int group_w = 0;
    bool rsum_seen = false;
    for (int g = 0; g < n_groups; ++g)
    {
        const int64_t g_pad = frag ? rows_pad[g] : rows;
        TORCH_CHECK(!rotate || (suh[g].numel() == size_k && suh[g].scalar_type() == at::kHalf),
                    "suh[", g, "] must be fp16[size_k]");
        TORCH_CHECK(out[g].scalar_type() == at::kChar && out[g].is_contiguous(),
                    "out[", g, "] must be contiguous int8");
        // THE SCALE'S SHAPE SELECTS THE QUANTISER, and it is the only thing
        // that does.  `[rows]` is the shipped per-token amax; `[K/128][rows]`
        // is one scale per (token, Hadamard block).  Both are fp32 and
        // contiguous, so the layout has to be declared by an extent rather
        // than inferred -- and a caller that allocated the wrong one is
        // refused here instead of being served the other quantiser.
        TORCH_CHECK(scale[g].scalar_type() == at::kFloat && scale[g].is_contiguous(),
                    "scale[", g, "] must be contiguous fp32");
        // In A-fragment mode the grouped table may be sized to the PADDED rows
        // instead: the single-bank GEMM stages one whole tile of scales per
        // k-tile, so its stride has to reach the tile's edge.  The pad rows are
        // then written as zero by the same launch that zero-fills their
        // fragments.
        // THE WIDTH IS READ OFF THE EXTENT, not passed beside it, for the same
        // reason the quantiser is: one table, one declaration. `[K/W][rows]`
        // for W in {32, 64, 128} -- 128 is the rotation's own block, 32 is
        // llama.cpp's `QK8_1` and a K-quant sub-block, 64 is between them. A
        // caller that allocated some other extent is refused rather than served
        // a stride it did not ask for.
        int64_t g_rows = emit_rows;
        int64_t g_groups = 0;
        for (const int w : {128, 64, 32})
        {
            if (size_k % w) continue;
            const int64_t gk = size_k / w;
            if (frag && scale[g].numel() == gk * g_pad) { g_rows = g_pad; g_groups = gk; break; }
            if (scale[g].numel() == gk * emit_rows) { g_rows = emit_rows; g_groups = gk; break; }
        }
        const bool g_grouped = g_groups > 0 && scale[g].numel() != emit_rows;
        if (!g_grouped) g_rows = emit_rows;
        TORCH_CHECK(g_grouped || scale[g].numel() == emit_rows,
                    "scale[", g, "] has ", scale[g].numel(), " elements; expected ",
                    emit_rows, " (per token) or [K/W][rows] for W in {32, 64, 128}",
                    frag ? ", the latter optionally at the padded row count" : "");
        const int g_width = g_grouped ? (int) (size_k / g_groups) : 0;
        gp.rows_pad[g] = (int) g_pad;
        gp.scale_ld[g] = g_grouped ? (int) g_rows : 0;
        if (g == 0)
        {
            grouped = g_grouped;
            group_w = g_width;
        }
        else
        {
            TORCH_CHECK(g_grouped == grouped,
                        "scale[", g, "] asks for a different quantiser than scale[0]; "
                        "one launch produces ONE quantisation for all its consumers");
            TORCH_CHECK(g_width == group_w,
                        "scale[", g, "] asks for a ", g_width, "-wide group and scale[0] "
                        "for ", group_w, "; one launch produces ONE quantisation");
        }
        if (frag)
        {
            TORCH_CHECK(out[g].numel() == g_pad * (int64_t) size_k,
                        "out[", g, "] is not an A_frag buffer of rows_pad[", g, "]*size_k");
        }
        else
        {
            TORCH_CHECK(out[g].dim() == 2 && out[g].size(0) == rows
                        && out[g].size(1) == size_k, "out[", g, "] shape");
        }
        gp.suh[g] = rotate ? (const half*) suh[g].data_ptr() : nullptr;
        gp.out[g] = (int8_t*) out[g].data_ptr();
        gp.scale[g] = (float*) scale[g].data_ptr();
        if (rsum.size())
        {
            TORCH_CHECK((int) rsum.size() == n_groups, "rsum must have one entry per group");
            TORCH_CHECK(rsum[g].scalar_type() == at::kHalf && rsum[g].is_contiguous(),
                        "rsum[", g, "] must be contiguous fp16");
            //: THE WIDTH IS READ OFF THE TENSOR'S OWN EXTENT, the way the
            //: grouped scale table's is a few lines above. The caller sizes
            //: this plane from the ladder entry it froze
            //: (``WEIGHT_GROUP_WIDTH[shape_id]``), so the extent already IS
            //: that decision and a second argument would be a second opinion
            //: about it. Two widths and no others: an extent that is neither
            //: is refused by name rather than rounded into one of them.
            //: An empty entry: this member reads no sums.
            if (rsum[g].numel() == 0) continue;
            const int64_t rs_rows = g_pad;
            const bool rs16 = rsum[g].numel() == rs_rows * (int64_t) (size_k / 16);
            TORCH_CHECK(rs16 || rsum[g].numel() == rs_rows * (int64_t) (size_k / 32),
                        "rsum[", g, "] must be [", rs_rows, "][", size_k / 32, "] or [",
                        rs_rows, "][", size_k / 16, "] -- the per-32 groups Q4_K and "
                        "Q5_K carry or the per-16 ones Q2_K does; got ",
                        rsum[g].numel(), " elements");
            if (!rsum_seen)
                gp.rsum16 = rs16;
            else
                TORCH_CHECK(gp.rsum16 == rs16,
                            "rsum[", g, "] asks for a different group width than "
                            "an earlier rsum; one launch produces ONE set of row sums");
            rsum_seen = true;
            gp.rsum[g] = (half*) rsum[g].data_ptr();
        }
    }

    PrepPlan plan;
    plan.gp = gp;
    plan.rows = rows;
    plan.size_k = size_k;
    plan.n_groups = n_groups;
    plan.group_w = group_w;
    plan.grouped = grouped;
    plan.rsum_seen = rsum_seen;
    plan.grid_rows = grid_rows;
    return plan;
}

template <typename SRC>
void a_prep_impl(const SRC src, const at::Tensor& x, at::TensorList suh, at::TensorList out,
                 at::TensorList scale, at::IntArrayRef rows_pad, bool frag, float eps = 0.0f,
                 const c10::optional<at::Tensor>& normed = c10::nullopt,
                 at::TensorList rsum = {}, bool rotate = true,
                 const c10::optional<at::Tensor>& counters = c10::nullopt)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const PrepPlan plan =
        plan_prep(row_views<SRC>::value, x, suh, out, scale, rows_pad, frag, normed, rsum, rotate);
    GroupPtrs gp = plan.gp;
    const int rows = plan.rows, size_k = plan.size_k, n_groups = plan.n_groups;
    const bool grouped = plan.grouped, rsum_seen = plan.rsum_seen;
    const int group_w = plan.group_w;
    const int64_t grid_rows = plan.grid_rows;
    const int grid = (int) grid_rows;
    if (rows == 0) return;

    const float r_scale = exl3_had128::HAD_R_SCALE;
    const int nblocks = size_k >> 7;

    // PER-BLOCK SCALES AND NO ROW REDUCTION: every 128-block is independent,
    // so the launch is (rows x blocks/4) CTAs of four warps rather than one
    // wide CTA per row. The same per-block arithmetic, bit for bit; what moves
    // is how many SMs a narrow slate's prep occupies.
    int grid_y = 1;
    if constexpr (!SRC::ROW_REDUCE)
    {
        // An un-rotated grouped prep takes it past 192 blocks, where a one-CTA
        // row would outgrow the register ladder; it has no width ceiling.
        if (grouped && (rotate || nblocks > 192))
        {
            grid_y = (nblocks + 3) / 4;
            LAUNCH(1, 4);
            AT_CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    // NWARPS is capped by the block count so a narrow linear does not launch
    // idle warps, and ITERS is what is left over. The pair is a template because
    // the rotated row lives in REGISTERS between the two loops -- storing it
    // would put the whole row in shared memory and cap occupancy on down_proj.
    int iters = 0, nwarps = 0;
    row_ladder(nblocks, iters, nwarps);
    if constexpr (SRC::ROW_REDUCE)
    {
        // THE ROW SPLIT, where one CTA per row leaves SMs idle: the row's
        // 128-blocks go eight warps to a CTA over ``gridDim.y``, each CTA
        // rebuilding this launch's own variance tree (``iters`` x ``nwarps``),
        // so the output is this launch's bit for bit. Every CTA reads the whole
        // row for that tree, so the split is taken only while its grid fits in
        // two CTAs per SM. Opt-in by the counters the in-place sum is ordered by.
        constexpr int SPLIT_WARPS = 8;
        const int split = (nblocks + SPLIT_WARPS - 1) / SPLIT_WARPS;
        const int n_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        if (counters.has_value() && frag && grouped && rotate && group_w == 128 && nwarps >= 16
            && iters <= 2 && rows * split <= 2 * n_sms && !rsum_seen)
        {
            TORCH_CHECK(counters->scalar_type() == at::kInt && counters->is_contiguous()
                        && counters->device() == x.device() && counters->numel() >= rows,
                        "counters must be contiguous int32 on x's device with one slot per row");
            gp.counters = counters->data_ptr<int>();
            grid_y = split;
#define LAUNCH_SPLIT(ri, rw)                                                              \
            a_prep_kernel<1, SPLIT_WARPS, true, true, SRC, true, 128, ri, rw>             \
                <<<dim3(grid, grid_y), dim3(WARP * SPLIT_WARPS), 0, stream>>>(            \
                    src, gp, n_groups, size_k, r_scale, rows, eps)
            if (nwarps == 16) { LAUNCH_SPLIT(1, 16); }
            else if (iters == 1) { LAUNCH_SPLIT(1, 32); }
            else { LAUNCH_SPLIT(2, 32); }
#undef LAUNCH_SPLIT
            AT_CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (nwarps == 4)                     { LAUNCH(1, 4); }
    else if (nwarps == 8)                { LAUNCH(1, 8); }
    else if (nwarps == 16)               { LAUNCH(1, 16); }
    else if (iters == 1)                 { LAUNCH(1, 32); }
    else if (iters == 2)                 { LAUNCH(2, 32); }
    else if (iters == 3)                 { LAUNCH(3, 32); }
    else if (iters == 4)                 { LAUNCH(4, 32); }
    else if (iters == 5)                 { LAUNCH(5, 32); }
    else if (iters == 6)                 { LAUNCH(6, 32); }
    // Stops at ITERS=6 because that is where the register budget stops, not
    // because of a guessed limit: caching x for the shared read costs two
    // registers per iteration on top of the four the rotated row already
    // holds, and ITERS=8 lands on the 64-register cap that 1024 threads per
    // block imposes and spills 4-8 bytes. Raising it means dropping NWARPS or
    // dropping the shared read, both of which are measurements, not edits.
    //
    // THIS REFUSAL IS REACHABLE, and the boot is what must reach it: a linear
    // contracting a concatenated hidden state presents more than the base
    // model's widest (down_proj at 17408 and 18944, both ITERS=5).
    // arbi_serve.weight_quant.int8.a_prep.A_PREP_MAX_IN_FEATURES mirrors the
    // number so int8_shape_serves declines such a geometry at the boot seam
    // where every other int8 precondition is answered, instead of this check
    // firing inside a served step. The mirror is asserted against THIS line by
    // tests/test_exl3_int8_a_prep_width_gate.py.
    else TORCH_CHECK(false, "in_features ", size_k, " exceeds the register "
                     "budget of the shared-read A prep (max 24576)");
    AT_CUDA_CHECK(cudaGetLastError());
}

static inline SrcHalf src_half(const at::Tensor& x)
{
    TORCH_CHECK(x.scalar_type() == at::kHalf, "x must be fp16");
    return SrcHalf{(const half*) x.data_ptr()};
}

// The un-rotated GGUF preps take the activation in the ENGINE's dtype rather
// than demanding fp16, so the caller does not spend a kernel casting it, and so
// does the single rotated `a_prep_frag`; the other rotated exl3 entry points
// read fp16 alone, their callers holding fp16 already.
//
// A dtype this does not name is REFUSED rather than reinterpreted -- the tensor
// is a bag of bytes at this boundary and a wrong guess is a plausible wrong
// product, not a fault.
#define A_PREP_DISPATCH_SRC(x, CALL)                                           \
    do {                                                                       \
        if ((x).scalar_type() == at::kHalf) {                                  \
            CALL(SrcHalf{(const half*) (x).data_ptr()});                       \
        } else if ((x).scalar_type() == at::kBFloat16) {                       \
            CALL(SrcBf16{(const __nv_bfloat16*) (x).data_ptr()});              \
        } else {                                                               \
            TORCH_CHECK(false, "x must be fp16 or bf16, got ",                 \
                        (x).scalar_type());                                    \
        }                                                                      \
    } while (0)

// ---- prologue-fused entry points (#1861) ----------------------------------
//
// Each takes the tensors the PRODUCING ops already wrote and emits the int8 the
// consuming GEMM reads, so the activation between them is never materialised.
// All are multi-output for the same reason the base op is: grouping is a
// block-level fact, and the three norm-fed sites feed 2 or 3 consumers off one
// row reduction. G=1 is the same body, not a second path.
//
// Operands are the ENGINE dtype (bf16 by default). The fp16 cast that
// EXL3LinearBase.forward performs at the quant boundary happens inside the
// kernel, in the same place the served fused kernel performs it.

static inline void check_pair(const at::Tensor& a, const at::Tensor& b)
{
    TORCH_CHECK(a.dim() == 2 && a.is_contiguous(), "operand must be 2-D contiguous");
    TORCH_CHECK(b.sizes() == a.sizes() && b.is_contiguous(), "operands must match in shape");
    TORCH_CHECK(b.scalar_type() == a.scalar_type(), "operand dtype mismatch");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kHalf,
                "operands must be bf16 or fp16");
}

#define DISPATCH_T(TENSOR, POLICY, ...)                                              \
    do {                                                                             \
        if ((TENSOR).scalar_type() == at::kBFloat16) {                               \
            using T = __nv_bfloat16;                                                 \
            const POLICY src __VA_ARGS__;                                            \
            a_prep_impl(src, TENSOR, suh, out, scale, rows_pad, frag, eps);           \
        } else {                                                                     \
            using T = half;                                                          \
            const POLICY src __VA_ARGS__;                                            \
            a_prep_impl(src, TENSOR, suh, out, scale, rows_pad, frag, eps);           \
        }                                                                            \
    } while (0)

#define PTR(TENSOR) ((const T*) (TENSOR).data_ptr())

//: ``check_pair`` for two row views that share one row stride (unit column stride).
static inline void check_row_views(const at::Tensor& a, const at::Tensor& b)
{
    TORCH_CHECK(a.dim() == 2 && a.stride(1) == 1 && a.stride(0) >= a.size(1),
                "operand must be 2-D rows with unit column stride");
    TORCH_CHECK(b.sizes() == a.sizes() && b.strides() == a.strides(),
                "operands must match in shape and row stride");
    TORCH_CHECK(b.scalar_type() == a.scalar_type(), "operand dtype mismatch");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kHalf,
                "operands must be bf16 or fp16");
}

static inline void check_norm(const at::Tensor& x, const at::Tensor& folded)
{
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be 2-D contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "x must be bf16 or fp16");
    TORCH_CHECK(folded.scalar_type() == at::kFloat && folded.is_contiguous()
                && folded.numel() == x.size(1),
                "folded_weight must be contiguous fp32[in_features]: the norm's "
                "per-channel multiplier (Qwen3_5RMSNorm's 1 + weight, Gemma's weight)");
}

//: THE norm prep, every caller's: RMSNorm of ``x`` -- with ``residual``, of
//: ``residual + x``, the rounded sum stored to ``sum`` (null: back into ``residual``)
//: -- into G A-fragments (``frag``) or row-major outputs, rotated per consumer by its
//: ``suh`` and the 128-wide Hadamard when ``rotate`` (EXL3), else not (GGUF: no
//: ``suh``, each fragment its own optional ``rsum``, and G may be 0 when ``normed``
//: is given). ``folded`` is the fp32 per-channel multiplier.
//: The norm source over ``x`` (and ``residual``, ``sum``) handed to ``use``: every
//: operand check of the norm preps, once, for the one-row-per-CTA prep and the tiled
//: shrinking prep alike. Returns whether the rounded sum is written in place.
template <typename F>
bool with_norm_src(const at::Tensor& x, const c10::optional<at::Tensor>& residual,
                   const at::Tensor& folded, const c10::optional<at::Tensor>& sum,
                   bool cast_first, const c10::optional<at::Tensor>& shift, F&& use)
{
    check_norm(x, folded);
    const float* sh = nullptr;
    if (shift.has_value() && shift->defined())
    {
        TORCH_CHECK(shift->scalar_type() == at::kFloat && shift->is_contiguous()
                        && shift->numel() == x.size(1),
                    "shift must be contiguous fp32[in_features]");
        sh = (const float*) shift->data_ptr();
    }
    // The residual is the stream's own dtype (``ARBI_RESIDUAL_STREAM_DTYPE``): bf16,
    // fp16 or fp32, beside an fp16 or bf16 ``x``. An fp16 ``x`` beside a bf16
    // residual is rounded to bf16 first (``SrcAddRMSNorm::ROUNDS_X``).
    const at::ScalarType rt = residual.has_value() ? residual->scalar_type() : x.scalar_type();
    TORCH_CHECK(rt == at::kBFloat16 || rt == at::kHalf || rt == at::kFloat,
                "residual must be bf16, fp16 or fp32");
    if (residual.has_value())
        TORCH_CHECK(residual->sizes() == x.sizes() && residual->is_contiguous(),
                    "residual must match x in shape and layout -- it is mutated "
                    "in place to the ROUNDED sum, which the next layer reads");
    if (sum.has_value())
        TORCH_CHECK(residual.has_value() && sum->sizes() == x.sizes() && sum->is_contiguous()
                    && sum->scalar_type() == rt,
                    "sum takes a residual's rounded sum and must match it in shape, dtype "
                    "and layout");
    // The policy reads and writes four elements at a time: 8 bytes, 16 in fp32.
    for (const at::Tensor* t : {&x, residual.has_value() ? &*residual : nullptr,
                                sum.has_value() ? &*sum : nullptr})
        TORCH_CHECK(t == nullptr
                        || reinterpret_cast<uintptr_t>(t->data_ptr()) % (4 * t->element_size()) == 0,
                    "a norm prep operand must be aligned to four of its elements");
    // A sum buffer overlapping the residual it is computed from is the in-place form.
    const bool sum_apart =
        sum.has_value()
        && ((const char*) sum->data_ptr() + sum->nbytes() <= (const char*) residual->data_ptr()
            || (const char*) residual->data_ptr() + residual->nbytes()
                   <= (const char*) sum->data_ptr());
    const float* fw = (const float*) folded.data_ptr();
    auto launch = [&](auto rtag, auto xtag) {
        using T = decltype(rtag);
        using TX = decltype(xtag);
        if (residual.has_value()) {
            const SrcAddRMSNorm<T, true, TX> src{(const TX*) x.data_ptr(),
                                                 (T*) residual->data_ptr(), fw,
                                                 sum_apart ? (T*) sum->data_ptr() : nullptr,
                                                 sh, cast_first};
            use(src);
        } else if constexpr (std::is_same_v<T, TX>) {  // no residual: x's own dtype
            const SrcAddRMSNorm<T, false> src{(const T*) x.data_ptr(), nullptr, fw, nullptr, sh,
                                              cast_first};
            use(src);
        }
    };
    // The residual's dtype, then x's: every pair the stream can hold.
    auto with_x = [&](auto rtag) {
        if (x.scalar_type() == at::kBFloat16) launch(rtag, __nv_bfloat16{});
        else launch(rtag, half{});
    };
    if (rt == at::kFloat) with_x(float{});
    else if (rt == at::kBFloat16) with_x(__nv_bfloat16{});
    else with_x(half{});
    return residual.has_value() && !sum_apart;
}

}  // namespace arbi_serve_exl3_a_prep
