// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// The packed weight CONTAINER, shared by every format and every row count.
//
// Nothing here knows how many rows are being reduced, so a kernel at a
// different M takes this header whole and writes its own mainloop. That
// separation is the point: the served regime is M = (K+1)*B -- 6 or 8
// single-stream, 48-64 at concurrency 8 -- and `tools/skinny_gemm/small_m.py` puts
// the memory/compute balance at 17-46 rows depending on format, so a SIMT
// mainloop is the right shape for the small slates and the tiled int8 GEMM
// owns the wide ones. The container serves both.
//
// ONE CONTAINER, EVERY FORMAT. `kmajor_layout` packs a 16k x 16n tile as a
// 256*BITS-bit stream of `int16`, and a position owns the 16-bit window ENDING
// at its field. exl3's trellis reads the whole window as a state; a GGUF
// repack writes its fields into the same stream and reads the low `BITS`. So
// the extract is format-independent and lives here, and a Loader says only
// what a window MEANS.
//
// THE EXTRACT IS BATCHED. A lane's eight reads sit `BITS` apart, so only the
// first needs a variable shift: normalising once puts all eight in a single
// 64-bit register at compile-time offsets and each extract becomes a shift by
// an immediate. Measured on Q6_K, the type whose control arm had isolated the
// window extract: 299.01 -> 284.67 us, decode 7.2% of runtime -> 2.2%,
// registers 56 -> 40.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/lora_epilogue.cuh"


//: A container tile covers this many rows (k) and columns (n).
//: The output element type, chosen by the CALLER rather than baked.
//
// The mainloop accumulates in fp32 and the epilogue finishes there, so the
// store is the ONLY rounding — and it must be the caller's rounding. A kernel
// that always wrote `__half` made a bf16 engine pay fp32 -> fp16 -> bf16: two
// roundings where one would do, on a value nothing adds to afterwards.
//
// A RUNTIME TAG, not a template axis. The store happens once per output
// element against tens of megabytes of weights per linear, so a branch uniform
// across the CTA is free there; a third template parameter would treble a bake
// matrix that is already 81 variants and is JIT-built on every boot. The rule
// this follows: a store that ENDS a computation takes the destination's dtype,
// and a store that FEEDS AN ADDITION takes the wider mantissa — which is why
// the k-split `partial` stays fp32 and only the final store narrows.
enum AgOutDtype { AG_OUT_F16 = 0, AG_OUT_BF16 = 1, AG_OUT_F32 = 2 };

__device__ __forceinline__ void ag_store(void* __restrict__ base, size_t i, float v, int dt)
{
    if (dt == AG_OUT_BF16) {
        ((__nv_bfloat16*)base)[i] = __float2bfloat16(v);
    } else if (dt == AG_OUT_F32) {
        ((float*)base)[i] = v;
    } else {
        ((__half*)base)[i] = __float2half(v);
    }
}

//: The ACTIVATION element type, chosen by the caller rather than demanded.
//
// The staging loop below widens to fp32 in a register, so the caller does not
// spend an elementwise kernel widening the activation for it. At one row that
// kernel is pure launch -- the activation is tens of kilobytes against tens of
// megabytes of weights per linear -- and a decode step is ~400 linears, so it
// is a whole graph node per linear bought for no traffic.
//
// IT IS NOT A NARROWING AND THE VALUES DO NOT MOVE: fp16 and bf16 both nest
// exactly in fp32, every finite value and every special, so widening here
// produces the bit-identical float the caller's cast produced. That is why
// this is a deletion rather than a second numeric path, and why the witness
// asserting it is `torch.equal` rather than a tolerance
// (`tests/test_gguf_decode_skinny_gemm_src_dtypes.py`).
//
// A RUNTIME TAG, for the reason `AgOutDtype` above is one: the bake matrix is
// already 81 variants and is JIT-built on every boot. Here the case is
// stronger still -- this branch is resolved once per staged element in a
// prologue, against a mainloop that reads the whole weight stream.
//
// A dtype this does not name is REFUSED by name (`ag_in_tag`) rather than
// reinterpreted: the tensor is a bag of bytes at this boundary, so a wrong
// guess is a plausible wrong product and not a fault.
enum AgInDtype { AG_IN_F32 = 0, AG_IN_F16 = 1, AG_IN_BF16 = 2 };

__device__ __forceinline__ float ag_load_a(const void* __restrict__ base, size_t i, int dt)
{
    if (dt == AG_IN_F16) return __half2float(((const __half*)base)[i]);
    if (dt == AG_IN_BF16) return __bfloat162float(((const __nv_bfloat16*)base)[i]);
    return ((const float*)base)[i];
}

//: Four CONSECUTIVE activation elements as one vector load, widened to fp32.
//
// The mirror of `ag_store4`, and here for the same reason: a lane that reads
// four adjacent elements with four scalar loads issues four narrow accesses
// where one 8- or 16-byte load would do. The fused input rotation is the only
// site where a lane holds four adjacent k, so it is the only site that can use
// this -- the mainloop's lane map deliberately spreads a lane over four
// SEPARATE k rows (`ag_lane_rows`) and cannot.
//
// `i` must be a multiple of four and `base` naturally aligned, which the
// caller's 128-aligned slice and `4 * lane` give.
__device__ __forceinline__ float4 ag_load_a4(const void* __restrict__ base, size_t i, int dt)
{
    if (dt == AG_IN_F32) return ((const float4*)base)[i >> 2];
    const uint2 w = ((const uint2*)base)[i >> 2];
    const uint32_t lo = w.x, hi = w.y;
    if (dt == AG_IN_BF16) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&lo);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&hi);
        return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
    }
    const __half2 a = *reinterpret_cast<const __half2*>(&lo);
    const __half2 b = *reinterpret_cast<const __half2*>(&hi);
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}


// ── the 128-point output rotation, for a format whose basis is rotated ─────
//
// `had_r_128` is a SEPARATE LAUNCH that reads the finished output back out of
// DRAM and writes it again. Everything below exists so that a Loader declaring
// `kRotatesOutput` can do it where the values already sit -- in registers at
// the end of a reduction -- and the launch disappears.
//
// It is `exllamav3_ext/quant/hadamard_inner.cuh`'s `had_ff_r_128_inner` /
// `had_fh_r_128_inner` restated, deliberately line for line, because the two
// have to agree in ORDER and not merely in value: a Hadamard read in a permuted
// index order is still orthogonal, still norm-preserving, and still the wrong
// answer, so no assertion about magnitudes can tell the two apart. What can is
// `gate.py`'s `_exl3_fusion_witness`, which builds `H_128` from its own
// definition in float64 and runs a permuted basis beside it as a control that
// must FAIL -- and that is the only thing standing between this file and a
// repeat of `dd1957198`.

//: Points one block of the transform mixes. It is 128 in the NAME of the
//: format's rotation, not a tunable: `had_r_128` mixes within 128-wide blocks
//: and a kernel that used any other width would be computing something else.
#define AG_HAD_R128_BLOCK 128

//: `1/sqrt(128)`, the normalisation `had_r_128` carries -- DERIVED from the
//: width above rather than spelled, because the width is the thing that would
//: change and a second spelling is how a basis change reaches one numerics
//: path and not the other. The value's one home is the `static_assert` in
//: `exl3/csrc/exl3_had128.cuh` that pins exl3's own derivation to the shipped
//: arithmetic, and `tests/test_exl3_had_basis.py` holds it to exactly one.
//: This recursion is that header's `had_r_scale`, which this tree cannot
//: include: it carries only CUDA headers and the exl3 csrc is a separate
//: extension. Both therefore fold the same halvings over the same width.
__host__ __device__ constexpr float ag_had_r_scale(int width)
{
    return width <= 1 ? 1.0f
         : width == 2 ? 0.70710678118654752440f
         : ag_had_r_scale(width / 4) * 0.5f;
}

#define AG_HAD_R128_RSCALE (ag_had_r_scale(AG_HAD_R128_BLOCK))

//: A 32-point Sylvester Hadamard across the lanes of one warp, on a float4.
//
// Five butterfly steps, one per bit of the lane index: at step `i` lane `t`
// takes `(-1)^[t_i] * v[t] + v[t^i]`, which composes over the five bits into
// `out[t] = sum_u (-1)^popcount(t&u) in[u]` -- the natural-order transform.
//
// `sfm` is the sign this lane contributes, XOR-ed into the sign bit rather than
// selected on, so the step is two full-rate ops and carries no divergence. The
// two 64-bit shuffles are upstream's packing and are kept for diffability; the
// hardware SHFL is 32 bits wide either way, so this is a spelling and not a
// saving.
__device__ __forceinline__ void ag_had32_f4(float4& v, int lane)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(v.x), i1 = __float_as_uint(v.y);
        uint32_t i2 = __float_as_uint(v.z), i3 = __float_as_uint(v.w);
        const uint64_t h01 = (uint64_t)i0 | ((uint64_t)i1 << 32);
        const uint64_t h23 = (uint64_t)i2 | ((uint64_t)i3 << 32);
        const uint64_t p01 = __shfl_xor_sync(0xFFFFFFFFu, h01, i);
        const uint64_t p23 = __shfl_xor_sync(0xFFFFFFFFu, h23, i);
        const uint32_t sfm = (lane & i) ? 0x80000000u : 0u;
        v.x = __uint_as_float(i0 ^ sfm) + __uint_as_float((uint32_t)(p01 & 0xFFFFFFFFull));
        v.y = __uint_as_float(i1 ^ sfm) + __uint_as_float((uint32_t)(p01 >> 32));
        v.z = __uint_as_float(i2 ^ sfm) + __uint_as_float((uint32_t)(p23 & 0xFFFFFFFFull));
        v.w = __uint_as_float(i3 ^ sfm) + __uint_as_float((uint32_t)(p23 >> 32));
    }
}

//: The 128-point transform, one warp, lane `t` holding columns `4t .. 4t+3`.
//
// ONE WARP HOLDS ALL 128 POINTS, which is what makes this a shuffle and not a
// second barrier. H_128 factorises as H_4 within the float4 composed with H_32
// across the lanes: writing `i = 4t + j` puts `t` in bits 2..6 and `j` in bits
// 0..1, so the Sylvester sign `popcount(i & k)` splits as
// `popcount(t & u) + popcount(j & l)` and the two halves separate exactly.
// H_4 first, because `j` is the inner index.
__device__ __forceinline__ void ag_had_r128_warp(float4& v, int lane)
{
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    ag_had32_f4(v, lane);
}

//: Rotate one warp's 128 columns, scale them by `svh`, and store them.
//
// `out_base` is the first of the 128 output elements and `svh_n0` the plane at
// that same column, so the two indices cannot drift apart.
//
// ROTATE, THEN SCALE. An exl3 weight is `D_suh . H . W_inner . H . D_svh`, so
// `svh` multiplies the ROTATED vector; applying it to the accumulator first is
// the scale in the wrong basis, which is the defect `dd1957198` removed and the
// contract's `kScalesOutput`/`kRotatesOutput` pair now refuses to compile.
//
// The scale rides in fp32 and the store rounds ONCE into the caller's dtype,
// which is this container's standing rule (see `AgOutDtype`) and is exactly
// what upstream's fp32-output path does. Its fp16-output path instead rounds
// before multiplying by `svh`, so against THAT arm this differs by up to one
// fp16 ulp -- in the direction of accuracy, and the witness reports both.
//: Four CONSECUTIVE outputs as one vector store, in the caller's dtype.
//
// The rotation is the one place in this kernel where a lane holds consecutive
// columns, so it is the one place the store can be vectorised -- and it has to
// be. As four scalar `ag_store`s a warp issues four 2-byte stores strided by
// eight where one 8-byte store would do, and that cost scales with `size_n`:
// measured, the fused epilogue LOST on the two widest served cells and won on
// the narrowest until this was one store. Upstream's `had_fh_r_128_inner` ends
// in a single `half4` store for the same reason.
//
// `i` must be a multiple of four and `base` naturally aligned, which the
// caller's `n0` (a whole number of 128-column bands) and `4 * lane` give.
__device__ __forceinline__ void ag_store4(void* __restrict__ base, size_t i, float4 v, int dt)
{
    uint2 w;
    if (dt == AG_OUT_F32) {
        ((float4*)base)[i >> 2] = v;
        return;
    }
    if (dt == AG_OUT_BF16) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        w.x = *reinterpret_cast<const uint32_t*>(&lo);
        w.y = *reinterpret_cast<const uint32_t*>(&hi);
    } else {
        const __half2 lo = __floats2half2_rn(v.x, v.y);
        const __half2 hi = __floats2half2_rn(v.z, v.w);
        w.x = *reinterpret_cast<const uint32_t*>(&lo);
        w.y = *reinterpret_cast<const uint32_t*>(&hi);
    }
    ((uint2*)base)[i >> 2] = w;
}

//: One warp's 128 ACTIVATION elements: pre-scale by `suh`, rotate, stage.
//
// The input-side mirror of `ag_rotate_store_128`, and the asymmetry between
// them is the whole reason they are two functions. The output rotation acts
// across **n**, where a CTA owns exactly one 128-wide aligned band for free.
// This one acts across **k**, where a CTA owns `kc` -- so `kc` must be a whole
// number of 128-blocks for a CTA to rotate its own slice, which is a
// constraint on `ag_plan` and not merely a coincidence of geometry.
//
// SCALE FIRST, THEN ROTATE -- the opposite order to the output side, and it is
// not a preference. An exl3 weight is `D_suh . H . W_inner . H . D_svh`, so the
// activation meets `D_suh` before `H`: `had_r_128(x, xh, suh, nullptr, 1)` is a
// PRE-scale where the output call passes `svh` as a POST-scale. Swapping them
// is the same class of error as applying `svh` unrotated.
//
// `a_k0` is the activation at this warp's 128-block and `suh_k0` the plane at
// that same k, so the two indices cannot drift apart. The read is dtype-tagged
// because the caller's activation is whatever its residual stream is in, and
// the widening happens here in a register exactly as `ag_load_a` does it.
//
// Upstream pre-scales in fp16 (`had_hf_r_128_inner` multiplies `half4` by
// `half4` before widening); this stays in fp32 to the single write into shared
// memory, which is this container's standing rule and differs by at most one
// fp16 ulp -- in the direction of accuracy, and the witness reports it.
//: A split's arrival at its band's counter: release of the CTA's partial rows and
//: acquire of the other splits', by ONE thread around two CTA barriers (CUTLASS's
//: semaphore pattern). A `__threadfence` by every thread waits for each thread's
//: own outstanding memory operations instead; the barrier makes thread 0's
//: release cover the whole CTA's stores, and its acquire covers the whole CTA's
//: later `ld.global.cg` reads of the partials. Returns the count before this arrival.
__device__ __forceinline__ int ag_split_arrive(int* p)
{
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ float4 ag_rotate_stage_128(
    const void* __restrict__ A, size_t a_base, const __half* __restrict__ suh_k0, int lane,
    int in_dtype)
{
    const int c = lane * 4;
    float4 v = ag_load_a4(A, a_base + c, in_dtype);
    const __half2 s0 = ((const __half2*)(suh_k0 + c))[0];
    const __half2 s1 = ((const __half2*)(suh_k0 + c))[1];
    v.x *= __low2float(s0);
    v.y *= __high2float(s0);
    v.z *= __low2float(s1);
    v.w *= __high2float(s1);
    ag_had_r128_warp(v, lane);
    v.x *= AG_HAD_R128_RSCALE;
    v.y *= AG_HAD_R128_RSCALE;
    v.z *= AG_HAD_R128_RSCALE;
    v.w *= AG_HAD_R128_RSCALE;
    return v;
}

//: The same staging for an activation that arrives one ROTATION early.
//
// The tkv codec hands attention its output in the V codec's basis: the
// natural-basis row is `H . D_vs` of it per head, where `H` is the normalized
// 128-point Sylvester Hadamard and `D_vs` the per-channel V scale, and the
// codec otherwise applies that as a separate matmul before `o_proj`. `o_proj`'s
// own input transform is `H . D_suh` over the same 128-blocks (head_dim is 128,
// so the blocks are the heads), so the two compose to
// `H . D_suh . D_vs . H` -- not a diagonal, so it cannot be folded into `suh`,
// but it is two butterflies and one scale in registers. `pre_k0` is `D_vs`
// tiled over the heads, in fp32. Both transforms stay in fp32 to the single
// write into shared memory, where the unfused chain rounds the rotated output
// to the activation dtype and again to fp16 before this kernel reads it.
__device__ __forceinline__ float4 ag_rotate_stage_128_pre(
    const void* __restrict__ A, size_t a_base, const float* __restrict__ pre_k0,
    const __half* __restrict__ suh_k0, int lane, int in_dtype)
{
    const int c = lane * 4;
    float4 v = ag_load_a4(A, a_base + c, in_dtype);
    ag_had_r128_warp(v, lane);
    const float4 p = ((const float4*)(pre_k0 + c))[0];
    const __half2 s0 = ((const __half2*)(suh_k0 + c))[0];
    const __half2 s1 = ((const __half2*)(suh_k0 + c))[1];
    v.x *= AG_HAD_R128_RSCALE * p.x * __low2float(s0);
    v.y *= AG_HAD_R128_RSCALE * p.y * __high2float(s0);
    v.z *= AG_HAD_R128_RSCALE * p.z * __low2float(s1);
    v.w *= AG_HAD_R128_RSCALE * p.w * __high2float(s1);
    ag_had_r128_warp(v, lane);
    v.x *= AG_HAD_R128_RSCALE;
    v.y *= AG_HAD_R128_RSCALE;
    v.z *= AG_HAD_R128_RSCALE;
    v.w *= AG_HAD_R128_RSCALE;
    return v;
}

//: This lane's four `svh` values as one eight-byte load, for a caller that
//: issues it ahead of the rotation (`ag_scale_store_128`).
__device__ __forceinline__ uint2 ag_load_svh4(const __half* __restrict__ svh_n0, int lane)
{
    return *(const uint2*)(svh_n0 + lane * 4);
}

//: `ag_rotate_store_128`'s scale and store for a lane ALREADY rotated, with
//: the `svh` words already loaded: the same products, rounded once at the store.
__device__ __forceinline__ void ag_scale_store_128(float4 v, void* __restrict__ C, size_t out_base,
                                                   uint2 sv, int lane, int out_dtype)
{
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v.x *= AG_HAD_R128_RSCALE * __low2float(s0);
    v.y *= AG_HAD_R128_RSCALE * __high2float(s0);
    v.z *= AG_HAD_R128_RSCALE * __low2float(s1);
    v.w *= AG_HAD_R128_RSCALE * __high2float(s1);
    ag_store4(C, out_base + lane * 4, v, out_dtype);
}

__device__ __forceinline__ void ag_rotate_store_128(
    float4 v, void* __restrict__ C, size_t out_base, const __half* __restrict__ svh_n0,
    int lane, int out_dtype)
{
    ag_had_r128_warp(v, lane);
    const int c = lane * 4;
    // The plane read is vectorised for the same reason the store is: four
    // consecutive `__half` are one eight-byte load.
    const __half2 s0 = ((const __half2*)(svh_n0 + c))[0];
    const __half2 s1 = ((const __half2*)(svh_n0 + c))[1];
    v.x *= AG_HAD_R128_RSCALE * __low2float(s0);
    v.y *= AG_HAD_R128_RSCALE * __high2float(s0);
    v.z *= AG_HAD_R128_RSCALE * __low2float(s1);
    v.w *= AG_HAD_R128_RSCALE * __high2float(s1);
    ag_store4(C, out_base + c, v, out_dtype);
}

// ── the runtime-LoRA delta on a rotated band (`arbi_lora_epilogue.cuh`) ─────
//
// A band's finished values are one warp per row, four columns a lane, after the
// rotation and the `svh` scale: no lane holds an MMA tile, so the delta cannot be
// added in registers. With a descriptor on, each store site instead stages those
// fp32 values (`ag_rotate_scale_128` / `ag_scale_128`: the products the store
// would round) as a `[rows][ld]` tile, and `ag_lora_store_rows` adds the delta in
// place and stores, rounding once. With it off the sites run their stores as
// before: the branch is uniform and the staged path is a separate block.

//: Whether a policy's loader tensors carry a LoRA descriptor (the trellis loader's).
template <class LT>
inline constexpr bool ag_has_lora = requires(const LT& lt) { lt.lora; };

template <class LT>
__device__ __forceinline__ bool ag_lora_on(const LT& lt)
{
    if constexpr (ag_has_lora<LT>) return lt.lora.xa != nullptr;
    else return false;
}

//: The descriptor a launch hands a kernel that takes it apart from `lt` (empty when none).
template <class LT>
__host__ __device__ __forceinline__ OutLora ag_lt_lora(const LT& lt)
{
    if constexpr (ag_has_lora<LT>) return lt.lora;
    else return OutLora{};
}

//: `ag_scale_store_128`'s products, unrounded.
__device__ __forceinline__ float4 ag_scale_128(float4 v, uint2 sv)
{
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v.x *= AG_HAD_R128_RSCALE * __low2float(s0);
    v.y *= AG_HAD_R128_RSCALE * __high2float(s0);
    v.z *= AG_HAD_R128_RSCALE * __low2float(s1);
    v.w *= AG_HAD_R128_RSCALE * __high2float(s1);
    return v;
}

//: `ag_rotate_store_128`'s products, unrounded.
__device__ __forceinline__ float4 ag_rotate_scale_128(float4 v, const __half* __restrict__ svh_n0,
                                                      int lane)
{
    ag_had_r128_warp(v, lane);
    const int c = lane * 4;
    const __half2 s0 = ((const __half2*)(svh_n0 + c))[0];
    const __half2 s1 = ((const __half2*)(svh_n0 + c))[1];
    v.x *= AG_HAD_R128_RSCALE * __low2float(s0);
    v.y *= AG_HAD_R128_RSCALE * __high2float(s0);
    v.z *= AG_HAD_R128_RSCALE * __low2float(s1);
    v.w *= AG_HAD_R128_RSCALE * __high2float(s1);
    return v;
}

//: The staged band's delta and store: rows `row0 .. row0 + rows` of launch columns
//: `n0 .. n0 + 128`, `sY[r * ld + c]`. Every thread of the CTA (`NWARPS` warps) must
//: arrive; each warp has written only its own rows, which the first barrier publishes.
template <int NWARPS, int MAXROWS = 32>
__device__ __forceinline__ void ag_lora_store_rows(const OutLora& L, float* sY, int ld,
                                                   void* __restrict__ C, int ldc, int row0,
                                                   int rows, int n0, int mrows, int out_dtype)
{
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5;
    outlora_rows_add<NWARPS, MAXROWS>(L, sY, ld, row0, rows, n0, AG_HAD_R128_BLOCK, mrows, t);
    for (int r = warp; r < rows; r += NWARPS)
        ag_store4(C, (size_t)(row0 + r) * ldc + n0 + 4 * lane, ((const float4*)(sY + r * ld))[lane],
                  out_dtype);
}

//: A one-split band's store with a LoRA delta (at most `MAXROWS` rows): `sY` holds the band's rows pre-rotation,
//: rotated and scaled in place by each row's warp, then `ag_lora_store_rows`. Out of
//: line: the mainloops it closes are register-bound, and an inlined block they never
//: take would move their allocation.
template <int NWARPS, int MAXROWS = 32>
__device__ __noinline__ void ag_rotate_store_rows_lora(const OutLora L, float* sY, int ld,
                                                       void* __restrict__ C, int ldc, int row0,
                                                       int rows, int n0, int mrows,
                                                       const __half* __restrict__ svh_n0,
                                                       int out_dtype)
{
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    for (int r = warp; r < rows; r += NWARPS) {
        float4* row = (float4*)(sY + r * ld);
        row[lane] = ag_rotate_scale_128(row[lane], svh_n0, lane);
    }
    ag_lora_store_rows<NWARPS, MAXROWS>(L, sY, ld, C, ldc, row0, rows, n0, mrows, out_dtype);
}

#define AG_TILE_K 16
#define AG_TILE_N 16
//: ...hence this many weights, encoded as one circular 256*BITS-bit stream.
#define AG_BLOCK_ELEMS (AG_TILE_K * AG_TILE_N)

// An unsigned field of at most 23 bits as a float, in two full-rate ops.
//
// `0x4B400000` is 2^23 * 1.5, so OR-ing a small integer into the low mantissa
// bits gives `12582912 + n` exactly and one subtraction recovers `n`. That is
// a LOP3 and an FADD where the obvious spelling is an `I2F`, which runs at
// quarter rate on this card. The bias folds into the subtracted constant, so a
// biased type costs the same as an unbiased one.
#define AG_I2F_MAGIC 0x4B400000u
#define AG_I2F_BASE 12582912.0f

__device__ __forceinline__ float ag_u2f(uint32_t n, float bias)
{
    return __uint_as_float(AG_I2F_MAGIC | n) - (AG_I2F_BASE + bias);
}

//: `uint32` words one container tile occupies.
__device__ __host__ static constexpr int ag_tile_words(int bits)
{
    return AG_BLOCK_ELEMS * bits / 32;
}

//: `uint32` words ONE LANE's eight positions touch.
//
// A lane owns positions `8t..8t+7`, whose windows start `7*BITS` bits apart and
// are 16 bits wide, so they span `7*BITS + 16` bits from an arbitrary bit
// offset — four words at every width in 1..8, three at four bits.
//
// This bound is the whole performance story of the bitstream path. Loading the
// tile's `8*BITS` words into a per-lane array instead makes every lane read
// the whole tile (32x the L1 traffic at four bits) AND indexes that array with
// a computed position, which ptxas answers by putting it in LOCAL memory. The
// measured cost was **6.1% of the size-matched bar** against the nibble path's
// 70%, and the NULL control arm read 4.2-4.6x the bar's time while decoding
// nothing — which is what said the fault was the load and not the decode.
__device__ __host__ static constexpr int ag_lane_words(int bits)
{
    return (7 * bits + 16 + 31) / 32 + 1;
}


// One position's 16-bit window, from a tile held as `uint32` stream words.
//
// The block is 256*BITS bits with no header and no padding, MSB first, and
// position `p`'s window is stream bits `[(p+1)*BITS - 16, (p+1)*BITS)`,
// CIRCULAR within the block. `kmajor_layout._window_index` is the same
// arithmetic on the host, and the witness compares against that rather than
// against a second copy of these lines.
//
// `__device__ __host__` so `tools/skinny_gemm/extract_witness.py` can run THESE lines
// on a CPU against that reference. The extract and the position map are pure
// integer functions, so host execution proves them completely, and they are
// the two places a silent wrong-weights bug lives: a kernel returning wrong
// elements at a low rate benches identically to a correct one.
template <int BITS>
__device__ __host__ __forceinline__ uint32_t ag_window(const uint32_t* __restrict__ w, int p)
{
    constexpr int kWords = ag_tile_words(BITS);
    constexpr int kStreamBits = AG_BLOCK_ELEMS * BITS;
    const int start = ((p + 1) * BITS - 16 + kStreamBits) % kStreamBits;
    const int idx = start >> 5;
    const int sh = 48 - (start & 31);
    const uint64_t v = ((uint64_t)w[idx] << 32) | (uint64_t)w[(idx + 1) % kWords];
    return (uint32_t)((v >> sh) & 0xFFFFu);
}


//: The first stream bit lane `t`'s eight windows need, and the word holding it.
template <int BITS>
__device__ __host__ __forceinline__ int ag_lane_bit0(int lane)
{
    constexpr int kStreamBits = AG_BLOCK_ELEMS * BITS;
    return ((8 * lane + 1) * BITS - 16 + kStreamBits) % kStreamBits;
}


// ── the batched extract ────────────────────────────────────────────────────
//
// A lane's eight reads sit at CONSTANT offsets from each other — `BITS` apart —
// so only the first needs a variable shift. Normalising once puts all eight in
// one 64-bit register at compile-time offsets, and each extract becomes a
// shift by an immediate.
//
// That is the same move that halved the LUT arm's decode, on the other plane.
// The per-element form recomputed an index, a word pair and a variable funnel
// shift EIGHT times for one tile; the control arm priced it at 31-34% of Q6_K's
// runtime, which is what says this is worth doing rather than an instruction
// count saying so.
//
// Two widths ride one helper. A GGUF field is `BITS` wide and a lane's eight
// span `8*BITS <= 64`; an exl3 window is 16 wide and its eight span
// `7*BITS + 16`, inside 64 up to six bits. At seven and eight bits the first
// seven reads still sit in the one normalised register (`6*8 + 16 = 64`) and
// the eighth is taken from a second one (`tail`). At eight bits, `bit0` is
// congruent to 24 mod 32 for every lane, so `24 + 7*8 + 16 = 96` bits still
// fits inside the same three loaded words.

//: `uint32` words one lane must load to cover its eight `W`-wide reads.
__device__ __host__ static constexpr int ag_span_words(int bits, int w)
{
    int max_off = 0;
    const int stream_bits = AG_BLOCK_ELEMS * bits;
    for (int lane = 0; lane < 32; ++lane) {
        const int b0 = (w == 16)
            ? (((8 * lane + 1) * bits - 16 + stream_bits) % stream_bits)
            : (8 * lane * bits);
        const int off = b0 & 31;
        if (off > max_off) max_off = off;
    }
    return (max_off + 7 * bits + w + 31) / 32;
}

//: Whether a lane's eighth read falls past the normalised register.
__device__ __host__ static constexpr bool ag_lane_split(int bits, int w)
{
    return 7 * bits + w > 64;
}

//: A lane's eight reads, normalised: `f` holds reads 0..6 (all eight when they
//: fit), `tail` read 7 at its own start when they do not.
template <int BITS, int W, bool kSplit = ag_lane_split(BITS, W)>
struct AgLaneStream {
    uint64_t f;
};
template <int BITS, int W>
struct AgLaneStream<BITS, W, true> {
    uint64_t f;
    uint64_t tail;
};

//: The 64 stream bits starting at `bit0`, from words already in registers.
//
// When the span fits inside two words no third is needed: the left shift moves
// the wanted bits to the top and only zeros follow them, and nothing below the
// span is ever read.
template <int BITS, int W>
__device__ __host__ __forceinline__ AgLaneStream<BITS, W> ag_lane_stream(uint32_t w0, uint32_t w1,
                                                                         uint32_t w2, int off0)
{
    static_assert(6 * BITS + W <= 64 && ag_span_words(BITS, W) <= 3,
                  "a lane's first seven reads must fit one 64-bit register and its eight "
                  "three loaded words; widen the helper before adding a Loader that spans more");
    AgLaneStream<BITS, W> s;
    const uint64_t a = ((uint64_t)w0 << 32) | (uint64_t)w1;
    s.f = a;
    if (off0 != 0) {
        s.f = a << off0;
        if constexpr (ag_span_words(BITS, W) > 2) s.f |= (uint64_t)w2 >> (32 - off0);
    }
    if constexpr (ag_lane_split(BITS, W)) {
        // Read 7 starts `7*BITS` past `off0`, at least one word in: from `w1`.
        static_assert(7 * BITS >= 32, "the eighth read starts inside the second word");
        s.tail = (((uint64_t)w1 << 32) | (uint64_t)w2) << (off0 + 7 * BITS - 32);
    }
    return s;
}

//: Read `e` out of a normalised stream, at an offset the compiler knows.
template <int BITS, int W>
__device__ __host__ __forceinline__ uint32_t ag_lane_take(const AgLaneStream<BITS, W>& s, int e)
{
    if constexpr (ag_lane_split(BITS, W)) {
        if (e == 7) return (uint32_t)(s.tail >> (64 - W)) & ((1u << W) - 1u);
    }
    return (uint32_t)(s.f >> (64 - e * BITS - W)) & ((1u << W) - 1u);
}

//: THE TRELLIS AT ANY RATE, parametrised by its rate code R2 = 2K (whole rates
//: even, the half rates K = 1.5, 2.5, 3.5 odd; `docs/design/exl3-half-rate.md`).
//
// A tile is a tail-biting ring of `128 * R2` bits (`4 * R2` words). Position
// `p` ENDS at `((p + 1) * R2) >> 1`: at a whole rate every position takes K
// bits, at a half rate even positions take KA and odd ones KA + 1, and the one
// formula is both. Its window is the 16 bits before that end, a codebook
// state. A lane's eight positions start on an even index, so window `j` starts
// `ag_trellis_window_off(R2, j)` bits after window 0 for every lane: each
// extract is a shift by an immediate out of one normalised register, and a
// rate whose eighth window ends past 64 bits (K = 7, 8) takes it from a
// second register (`tail`). These are `exl3_codec::lane_windows_x2<R2>`'s
// windows, read in the skinny GEMM's big-endian word view.
__device__ __host__ static constexpr int ag_trellis_tile_words(int r2)
{
    return 4 * r2;
}

__device__ __host__ static constexpr int ag_trellis_end(int r2, int p)
{
    return ((p + 1) * r2) >> 1;
}

__device__ __host__ static constexpr int ag_trellis_bit0(int r2, int lane)
{
    const int stream_bits = 128 * r2;
    return (ag_trellis_end(r2, 8 * lane) - 16 + stream_bits) % stream_bits;
}

//: Start of window `j` past window 0, the same for every lane.
__device__ __host__ static constexpr int ag_trellis_window_off(int r2, int j)
{
    return (((j + 1) * r2) >> 1) - (r2 >> 1);
}

__device__ __host__ static constexpr int ag_trellis_span_words(int r2)
{
    int max_off = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int off = ag_trellis_bit0(r2, lane) & 31;
        if (off > max_off) max_off = off;
    }
    return (max_off + ag_trellis_window_off(r2, 7) + 16 + 31) / 32;
}

//: Whether the eighth window ends past the normalised register.
__device__ __host__ static constexpr bool ag_trellis_split(int r2)
{
    return ag_trellis_window_off(r2, 7) + 16 > 64;
}

//: A lane's eight windows at rate code R2, normalised: `f` holds windows 0..6 (all eight
//: when they fit), `tail` window 7 at its own start when they do not (K = 7, 8). At a whole
//: rate this is `ag_lane_stream<K, 16>` / `ag_lane_take<K, 16>` instruction for instruction.
template <int R2>
struct AgTrellisStream {
    static constexpr int kSpanW = ag_trellis_span_words(R2);
    static constexpr bool kSplit = ag_trellis_split(R2);
    static_assert(ag_trellis_window_off(R2, 6) + 16 <= 64 && kSpanW <= 3,
                  "a lane's first seven windows must fit one register and its eight three words");
    static_assert(!kSplit || ag_trellis_window_off(R2, 7) >= 32,
                  "a split eighth window starts inside the second word");
    uint64_t f;
    uint64_t tail;

    __device__ __host__ __forceinline__ AgTrellisStream(uint32_t w0, uint32_t w1, uint32_t w2,
                                                        int off0)
    {
        const uint64_t lead = ((uint64_t)w0 << 32) | (uint64_t)w1;
        f = lead;
        if (off0 != 0) {
            f = lead << off0;
            if constexpr (kSpanW > 2) f |= (uint64_t)w2 >> (32 - off0);
        }
        tail = 0;
        if constexpr (kSplit)
            tail = (((uint64_t)w1 << 32) | (uint64_t)w2) << (off0 + ag_trellis_window_off(R2, 7) - 32);
    }

    //: Window `e`'s 16-bit state, at an offset the compiler knows.
    __device__ __host__ __forceinline__ uint32_t take(int e) const
    {
        if constexpr (kSplit) {
            if (e == 7) return (uint32_t)(tail >> 48) & 0xffffu;
        }
        return (uint32_t)(f >> (48 - ag_trellis_window_off(R2, e))) & 0xffffu;
    }
};

//: `uint32` words each lane loads when the WARP loads the tile exactly once.
__device__ __host__ static constexpr int ag_tile_lane_words(int tile_words)
{
    return (tile_words + 31) / 32;
}

__device__ __host__ static constexpr int ag_words_per_lane(int bits)
{
    return ag_tile_lane_words(ag_tile_words(bits));
}


// The warp reads the tile ONCE, coalesced, and redistributes by shuffle.
//
// Lane-private loading reads the same tile many times over. A lane needs
// `ag_span_words` words and there are 32 lanes, so at four bits the warp pulls
// 64 words for a 32-word tile and at TWO bits it pulls 64 for a 16-word tile —
// **4x**. That amplification is L1 traffic rather than DRAM, but it tracks the
// measured deficit exactly: Q2_K at 4x reached 0.64 of its bar, Q3_K at 2.7x
// reached 0.81, Q8_0 at 1.5x reached 0.96.
//
// Here lane `t` loads words `t, t+32, ...` — one fully coalesced warp-wide read
// per 32 words, no lane reading anything twice — and then any word is fetched
// from whichever lane holds it. Shuffles do not touch the cache at all, so the
// warp's L1 traffic becomes exactly the tile.
//
// This is the same lever the int8 prefill GEMM carries as `SHFL_NB`, for the
// same reason, on the same container.
template <int BITS>
__device__ __forceinline__ void ag_warp_load_tile(const uint16_t* __restrict__ tile16, int lane,
                                                  uint32_t (&own)[ag_words_per_lane(BITS)])
{
    constexpr int kW = ag_tile_words(BITS);
    constexpr int kPer = ag_words_per_lane(BITS);
    #pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int j = lane + i * 32;
        // The stored `uint16` pairs are swapped, so the `uint32` view IS the
        // big-endian stream word.
        own[i] = (j < kW) ? (((uint32_t)tile16[2 * j + 1] << 16) | (uint32_t)tile16[2 * j]) : 0u;
    }
}

//: Stream word `j` of a tile of `TW` words, from whichever lane loaded it.
template <int TW>
__device__ __forceinline__ uint32_t ag_warp_word_w(const uint32_t (&own)[ag_tile_lane_words(TW)],
                                                   int j)
{
    constexpr int kPer = ag_tile_lane_words(TW);
    if constexpr (kPer == 1) {
        return __shfl_sync(0xFFFFFFFFu, own[0], j & 31);
    } else {
        uint32_t v = 0u;
        #pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const uint32_t c = __shfl_sync(0xFFFFFFFFu, own[i], j & 31);
            if ((j >> 5) == i) v = c;
        }
        return v;
    }
}

template <int BITS>
__device__ __forceinline__ uint32_t ag_warp_word(const uint32_t (&own)[ag_words_per_lane(BITS)],
                                                 int j)
{
    return ag_warp_word_w<ag_tile_words(BITS)>(own, j);
}

//: The k rows lane `t` reads, which depend on the LANE and nothing else.
//
// `tensor_core_perm` gives element `e` the row `rows[e & 3]` and the column
// `t/4 + 8*(e >> 2)`, so the row set is shared by both of a lane's output
// columns and is constant across the whole k walk. Reading it once instead of
// once per element halves this kernel's shared-memory traffic.
__device__ __host__ __forceinline__ void ag_lane_rows(int lane, int (&r)[4])
{
    const int r0 = 2 * (lane & 3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = r0 + (i & 1) + 8 * (i >> 1);
}


// The same window, from the `ag_lane_words(BITS)` words THIS LANE loaded.
//
// `w` holds stream words `base .. base + ag_lane_words(BITS) - 1` circularly,
// where `base = ag_lane_bit0<BITS>(lane) >> 5`. Element `e`'s window starts
// exactly `e * BITS` bits after the lane's first, with no wrap to handle
// because the whole span is under one block, so the index into `w` is small
// and constant-bounded — which is what keeps it in registers instead of local
// memory.
template <int BITS>
__device__ __host__ __forceinline__ uint32_t ag_window_lane(const uint32_t* __restrict__ w,
                                                           int bit0, int e)
{
    const int off = (bit0 & 31) + e * BITS;
    const int idx = off >> 5;
    const int sh = 48 - (off & 31);
    const uint64_t v = ((uint64_t)w[idx] << 32) | (uint64_t)w[idx + 1];
    return (uint32_t)((v >> sh) & 0xFFFFu);
}


// Position -> (k row, n column) inside a tile, as `tensor_core_perm` states
// it: lane `t` owns positions `8t..8t+7`, the first four on n-column `t/4`
// and the last four on `t/4 + 8`, each over k rows `{2a, 2a+1, 2a+8, 2a+9}`
// with `a = t % 4`.
//
// Restated here rather than passed as a table because it is a handful of
// integer ops against a lookup that would put a memory operand in the
// innermost slot. `__device__ __host__` for the same reason `ag_window` is.
__device__ __host__ __forceinline__ void ag_position_rc(int p, int& r, int& c)
{
    const int t = p >> 3;
    const int e = p & 7;
    const int a = t & 3;
    const int rr = e & 3;
    r = 2 * a + (rr & 1) + ((rr >> 1) * 8);
    c = (t >> 2) + ((e >> 2) * 8);
}


