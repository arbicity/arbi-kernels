// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE OUTPUT TYPE AND THE RESIDENCY FLOOR. `OutC` is how one kernel writes
// fp16, bf16 or fp32 without a second instantiation; `EXL3_I8_LAUNCH_BOUNDS`
// is the `__launch_bounds__` every kernel below carries, and the difference
// between its two forms costs a block per SM.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "arbi_i8_tu.cuh"
#include "arbi_i8_mma.cuh"

//: WHICH DTYPE THE EPILOGUE ENDS IN. A RUNTIME TAG and not a template axis,
//: for the reason the skinny GEMM's own `AgOutDtype` is one: the store happens once
//: per output element against tens of megabytes of weights per linear, so a
//: branch uniform across the CTA costs nothing there, while a third template
//: parameter would multiply a bake matrix that is already JIT-built on every
//: boot.
//:
//: THE RULE THAT DECIDES WHICH ONE A CALLER ASKS FOR is the skinny GEMM's, spelled
//: out in `_skinny_gemm_container.cuh`: a store that ENDS a computation takes the
//: destination's dtype, and a store that FEEDS AN ADDITION takes the wider
//: mantissa. `OUTC_F32` is for the first case where the destination is itself
//: fp32 -- a vocabulary projection whose only consumer is an fp32 log-softmax
//: -- and narrowing there is a rounding nothing downstream can recover.
enum OutCDtype
{
    OUTC_F16 = 0,
    OUTC_BF16 = 1,
    OUTC_F32 = 2,
};

//: A PER-ROW LOW-RANK DELTA THE EPILOGUE ADDS BEFORE ITS ONE STORE (`OutLora`), the
//: runtime LoRA's expand: the descriptor and its device forms are the shared header,
//: which every GEMM route that serves an adapter includes.
//:
//: THE DESCRIPTOR RIDES IN `OutC`, which every launcher already hands every
//: kernel by value: no kernel signature changes, and a captured graph replays
//: it with the step's fixed pointers. `xa == nullptr` is the call every other
//: caller makes. The code that reads it is a TWIN of the entry (the mainloop
//: body's `LORA` flag), which the launcher picks when a descriptor is passed: a
//: branch in the shipped entry, even one never taken, moved the register
//: allocation of its 255-register arms. A weight-group twin adds the delta to the
//: scaled accumulators before its one store; a trellis twin (`arbi_i8_tr_lora_twin`)
//: accumulates it into a zeroed bank once the folded tile is stored and adds it to
//: that tile, data-parallel or after the split-K reduce. A stream-K partial is stored
//: before any scale is spent and must not carry it; the fixup adds it after the
//: reduction instead (`outlora_one`).
#include "common/lora_epilogue.cuh"

struct OutC
{
    void* __restrict__ p;
    int dt;
    //: zero (`xa == nullptr`) unless the launch adds a LoRA delta; see `OutLora`.
    OutLora lora{};

    // `ldc` and every index below are in ELEMENTS, and each branch casts `p` to
    // its own element type, so the row pitch means the same thing at all three
    // widths and no address arithmetic in the epilogue changes with `dt`.
    //
    // ONE ALIGNMENT CONDITION COVERS ALL THREE, which is why the binding still
    // checks only `ldc % 2`. A pair type is exactly two of its element, so an
    // EVEN element index is always a whole number of pairs from the base: 4-byte
    // for `half2` and `__nv_bfloat162`, 8-byte for `float2`. The binding is what
    // keeps the base itself even.
    static_assert(sizeof(half2) == 2 * sizeof(half)
                      && sizeof(__nv_bfloat162) == 2 * sizeof(__nv_bfloat16)
                      && sizeof(float2) == 2 * sizeof(float),
                  "the epilogue indexes C in ELEMENTS and stores two at a time; an "
                  "even element index is only a legal pair address while every pair "
                  "type is exactly two of its element");

    //: The paired store the unfused epilogue makes, `i` an EVEN element index.
    __device__ __forceinline__ void store2(size_t i, float f0, float f1) const
    {
        if (dt == OUTC_F32)
            *((float2*) ((float*) p + i)) = make_float2(f0, f1);
        else if (dt == OUTC_BF16)
            *((__nv_bfloat162*) ((__nv_bfloat16*) p + i)) = __floats2bfloat162_rn(f0, f1);
        else
            *((half2*) ((half*) p + i)) = __floats2half2_rn(f0, f1);
    }

    //: The scalar store the stream-K fixup makes, one output element at a time.
    __device__ __forceinline__ void store1(size_t i, float f) const
    {
        if (dt == OUTC_F32)
            *((float*) p + i) = f;
        else if (dt == OUTC_BF16)
            *((__nv_bfloat16*) p + i) = __float2bfloat16_rn(f);
        else
            *((half*) p + i) = __float2half_rn(f);
    }

    //: C AS fp16, for the folded epilogue alone. That path stages fp16 into
    //: shared and runs exl3's own `had_hf_r_128_inner` over it to stay
    //: BIT-IDENTICAL to the separate pass it replaces, so its output dtype is
    //: fp16 by construction rather than by choice. The binding refuses any C but
    //: fp16 together with `svh` rather than letting this reinterpret one.
    __device__ __forceinline__ half* as_half() const { return (half*) p; }

    //: THE FOLDED STORE, at fp16 or bf16. The fold rounds to fp16 (above), and a
    //: bf16 C takes that fp16 value rounded to bf16 -- the same two roundings,
    //: in the same order, as the fp16 store followed by a separate `.to(bf16)`,
    //: so the output is bit-identical to that pair and the second launch is
    //: gone. `i` is a multiple of 4 (8 for the 8-wide form), so both widths are
    //: naturally aligned.
    __device__ __forceinline__ static __nv_bfloat162 h2bf2(half2 h)
    {
        const float2 f = __half22float2(h);
        return __floats2bfloat162_rn(f.x, f.y);
    }
    template <class H4>
    __device__ __forceinline__ void store_fold4(size_t i, const H4& o) const
    {
        if (dt == OUTC_BF16)
        {
            __nv_bfloat162* q = (__nv_bfloat162*) ((__nv_bfloat16*) p + i);
            const __nv_bfloat162 a = h2bf2(o.x), b = h2bf2(o.y);
            uint2 w;
            w.x = *(const uint32_t*) &a;
            w.y = *(const uint32_t*) &b;
            *((uint2*) q) = w;
        }
        else
            *((H4*) (as_half() + i)) = o;
    }
    //: A LoRA delta added to a stored pair, `i` an EVEN element index: one more rounding
    //: of the stored value, as the separate expand it replaces makes.
    __device__ __forceinline__ void add2(size_t i, float d0, float d1) const
    {
        if (dt == OUTC_F32)
        {
            float2* q = (float2*) ((float*) p + i);
            const float2 v = *q;
            *q = make_float2(v.x + d0, v.y + d1);
        }
        else if (dt == OUTC_BF16)
        {
            __nv_bfloat162* q = (__nv_bfloat162*) ((__nv_bfloat16*) p + i);
            const float2 v = __bfloat1622float2(*q);
            *q = __floats2bfloat162_rn(v.x + d0, v.y + d1);
        }
        else
        {
            half2* q = (half2*) ((half*) p + i);
            const float2 v = __half22float2(*q);
            *q = __floats2half2_rn(v.x + d0, v.y + d1);
        }
    }
    //: THE RANGED FOLDED STORE (the mainloop's `RANGED`): the fold's fp16 value
    //: times a per-row power of two, in fp32, rounded once to C's dtype. The
    //: `0.0f +` is the separate combine's accumulator start (`moe_combine_kernel`
    //: sums a token's slots from zero), kept because it is what makes a negative
    //: zero come out positive there.
    template <class H4>
    __device__ __forceinline__ void store_ranged4(size_t i, const H4& o, float inv_r) const
    {
        const float f0 = 0.0f + __low2float(o.x) * inv_r, f1 = 0.0f + __high2float(o.x) * inv_r;
        const float f2 = 0.0f + __low2float(o.y) * inv_r, f3 = 0.0f + __high2float(o.y) * inv_r;
        if (dt == OUTC_F32)
            *((float4*) ((float*) p + i)) = make_float4(f0, f1, f2, f3);
        else if (dt == OUTC_BF16)
        {
            const __nv_bfloat162 a = __floats2bfloat162_rn(f0, f1), b = __floats2bfloat162_rn(f2, f3);
            uint2 w;
            w.x = *(const uint32_t*) &a;
            w.y = *(const uint32_t*) &b;
            *((uint2*) ((__nv_bfloat16*) p + i)) = w;
        }
        else
        {
            H4 h;
            h.x = __floats2half2_rn(f0, f1);
            h.y = __floats2half2_rn(f2, f3);
            *((H4*) (as_half() + i)) = h;
        }
    }
    __device__ __forceinline__ void store_fold8(size_t i, const uint4& h) const
    {
        if (dt == OUTC_BF16)
        {
            const half2* hh = (const half2*) &h;
            uint4 w;
            uint32_t* ww = (uint32_t*) &w;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const __nv_bfloat162 b = h2bf2(hh[k]);
                ww[k] = *(const uint32_t*) &b;
            }
            *((uint4*) ((__nv_bfloat16*) p + i)) = w;
        }
        else
            *((uint4*) (as_half() + i)) = h;
    }
};

// The GEMM translation unit uses --use_fast_math. Keep the served A-prep's
// precise FP32 sigmoid/division before rounding the SwiGLU product to FP16.
extern "C" __device__ float __nv_expf(float);

struct MlpDownOut : OutC
{
    static constexpr int rows = 2048;
    static constexpr int in_features = 5120;
    static constexpr int out_features = 17408;

    const half* gate;
    const half* down_suh;
    float* down_scales;

    __device__ __forceinline__ static float swiglu(float g, float u)
    {
        const float z = __fadd_rn(1.0f, __nv_expf(-g));
        return __fmul_rn(__fmul_rn(g, __fdiv_rn(1.0f, z)), u);
    }

    __device__ __forceinline__ static half2 swiglu2(half2 g, half2 u)
    {
        const float2 gf = __half22float2(g), uf = __half22float2(u);
        return __floats2half2_rn(swiglu(gf.x, uf.x), swiglu(gf.y, uf.y));
    }



    // One producer N tile is one downstream 128-group. The folded store
    // already leaves its 128 rounded FP16 values in warp registers.
    template <typename H4>
    __device__ __forceinline__ void store_down_fragment(int row, int col, int lane,
                                                        const H4& up) const
    {
        constexpr int width = out_features;
        const H4 g = *((const H4*) (gate + (size_t) row * width + col));
        const H4 s = *((const H4*) (down_suh + col));
        const half2 v0 = __hmul2(swiglu2(g.x, up.x), s.x);
        const half2 v1 = __hmul2(swiglu2(g.y, up.y), s.y);
        float h0 = __low2float(v0), h1 = __high2float(v0);
        float h2 = __low2float(v1), h3 = __high2float(v1);
        exl3_had128::exl3_had_128_f32(h0, h1, h2, h3, lane);
        h0 *= exl3_had128::HAD_R_SCALE;
        h1 *= exl3_had128::HAD_R_SCALE;
        h2 *= exl3_had128::HAD_R_SCALE;
        h3 *= exl3_had128::HAD_R_SCALE;
        float a = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        #pragma unroll
        for (int i = 16; i; i >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
        const float iv = a > 0.0f ? __fdiv_rn(127.0f, a) : 0.0f;
        const int b = col >> 7;
        if (lane == 0)
            down_scales[(size_t) b * rows + row] = a * (1.0f / 127.0f);
        const int q0 = max(-127, min(127, __float2int_rn(h0 * iv)));
        const int q1 = max(-127, min(127, __float2int_rn(h1 * iv)));
        const int q2 = max(-127, min(127, __float2int_rn(h2 * iv)));
        const int q3 = max(-127, min(127, __float2int_rn(h3 * iv)));
        const uint32_t packed = (q0 & 255u) | ((q1 & 255u) << 8)
                                | ((q2 & 255u) << 16) | ((q3 & 255u) << 24);
        const int quad = lane & ~3, m = lane & 3;
        const uint32_t lo = __shfl_sync(0xffffffff, packed, quad + (m >> 1));
        const uint32_t hi = __shfl_sync(0xffffffff, packed, quad + (m >> 1) + 2);
        const int grp = row & 7, reg = (row >> 3 & 1) | (((lane >> 2) & 1) << 1);
        const int k32 = 4 * b + (lane >> 3);
        const size_t word =
            ((size_t) ((row >> 4) * (width >> 5) + k32) * 32 + 4 * grp + m) * 4 + reg;
        ((uint32_t*) p)[word] = __byte_perm(lo, hi, (m & 1) ? 0x7632 : 0x5410);
    }
};

//: ``-DEXL3_I8_MIN_BLOCKS_PER_SM=N`` adds N as ``__launch_bounds__``'s second
//: argument, which caps registers at 65536/(N * threads) and lets ptxas report
//: what a deeper residency would cost in spills. Unset is the shipped form and
//: emits the identical launch bounds, so the default build is unchanged.
//: PER ARM as well as per build. The build-wide macro answers "what would a
//: deeper residency cost the whole ladder"; the template argument lets ONE
//: entry ask for it, which is what a small-M arm needs and a 256-row prefill
//: arm must not be given.
//:
//: ONE IS NOT "THE WEAKEST FORM OF THE ATTRIBUTE". It is the strongest possible
//: statement in the opposite direction, and believing otherwise cost this kernel
//: its occupancy across half the ladder.
//:
//:   __launch_bounds__(T)      -- ptxas picks an occupancy target and economises
//:                                registers to reach it.
//:   __launch_bounds__(T, 1)   -- the PROGRAMMER says one block per SM suffices,
//:                                so ptxas stops economising and spends up to 255
//:                                registers per thread.
//:
//: They are different directives, not a value and its default: the first emits no
//: `.minnctapersm` at all and the second emits `.minnctapersm 1`. Measured on
//: shape 85's served arm, that single directive is the WHOLE difference in the
//: generated PTX -- 3148 vs 3159 lines, and the only opcodes that differ are the
//: ten unread `.param` declarations and this one -- and it moved the arm from 128
//: registers and two resident blocks to 159 and one.
//:
//: So `MINBLK` is emitted ONLY when an entry asks for a floor. The default asks
//: for nothing and gets what the kernel got before this parameter existed.
//: `tests/test_int8_launch_bounds_default.py` is the gate that keeps it that way.
#ifdef EXL3_I8_MIN_BLOCKS_PER_SM
#define EXL3_I8_LAUNCH_BOUNDS(THREADS, MB) __launch_bounds__(THREADS, EXL3_I8_MIN_BLOCKS_PER_SM)
#else
#define EXL3_I8_LAUNCH_BOUNDS(THREADS, MB) __launch_bounds__(THREADS)
#endif

//: THE BODY, AND IT IS NOT THE ENTRY POINT. Two ``__global__`` wrappers below
//: carry it, and they differ in ONE thing: whether the launch bounds name a
//: residency floor. That is a shape a template parameter cannot take -- the
//: second argument is part of the attribute, so it cannot appear for one
//: instantiation and vanish for another, and there is no value that spells
//: "absent" (``1`` is the opposite instruction, and ``__maxnreg__(255)`` is the
//: same defect in another spelling: measured, it moved 506 of 753 ladder keys
//: and started four arms spilling). So the floor picks a SYMBOL instead, and the
//: default symbol's attribute is the one token-for-token that shipped before.
