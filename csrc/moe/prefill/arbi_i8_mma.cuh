// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE INSTRUCTIONS, as thin inline asm and nothing more: the async copy, the
// commit, and the mma shapes the mainloop and the microbenchmarks both issue.
// Separate from either caller because an operand order here is a fact about
// the ISA, checkable against the PTX manual without reading a loop.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once
#include "arbi_i8_tu.cuh"

// ---------------------------------------------------------------------------
// Mainloop
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem)
{
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async16_or_zero(void* smem, const void* gmem, bool valid)
{
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem)
{
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}

#define CP_COMMIT() asm volatile("cp.async.commit_group;\n" ::)

// The same mma with the accumulator INPUT named separately from its output,
// so a fresh partial can start from a constant without a register-clearing
// pass over it: D = A*B + {c,c,c,c}.
__device__ __forceinline__ void mma_m16n8k32_c(uint32_t& d0, uint32_t& d1, uint32_t& d2,
                                               uint32_t& d3, uint32_t a0, uint32_t a1,
                                               uint32_t a2, uint32_t a3, uint32_t b0,
                                               uint32_t b1, uint32_t c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c));
}
#define CP_WAIT(N) asm volatile("cp.async.wait_group %0;\n" ::"n"(N))

// The min correction's contraction.  Its fp32 C fragment has EXACTLY the
// layout the int8 mma's accumulator has -- rows `grp` and `grp+8`, columns
// `2*tid` and `2*tid+1` -- so it accumulates straight into `facc` and costs no
// accumulator of its own.  That identity is the whole reason the correction can
// leave the mainloop without materialising an M x N intermediate.
// THE OTHER int8 SHAPE, and the reason it is here: a K-quant that scales every
// SIXTEEN weights (Q2_K, Q3_K, Q6_K) wants a fold period of 16, and the
// accumulator of an `m16n8k32` is written once over all 32 of its k. Whether a
// 16-wide period is reachable at full rate is therefore a question about this
// instruction's throughput against `m16n8k32`'s, which `bare_imma` measures
// rather than assumes.
__device__ __forceinline__ void mma_m16n8k16_s8_c(uint32_t& d0, uint32_t& d1,
                                                  uint32_t& d2, uint32_t& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t b0,
                                                  uint32_t c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c));
}

__device__ __forceinline__ void mma_m16n8k16_s8(uint32_t& d0, uint32_t& d1, uint32_t& d2,
                                                uint32_t& d3, uint32_t a0, uint32_t a1,
                                                uint32_t b0)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_m16n8k16_f16(float& d0, float& d1, float& d2,
                                                 float& d3, uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0,
                                                 uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//: The same fp16 shape with an fp16 ACCUMULATOR.  The min correction's other
//: form (MIN2_MODE 4) contracts on it; `bare_imma` times it against the int8
//: shapes so the correction's MMAs are priced on THIS card, not a datasheet.
__device__ __forceinline__ void mma_m16n8k16_f16acc(uint32_t& d0, uint32_t& d1, uint32_t a0,
                                                    uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//: The k=8 fp16 shape with an fp32 accumulator, for the same rate table.
__device__ __forceinline__ void mma_m16n8k8_f16(float& d0, float& d1, float& d2, float& d3,
                                                uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_m16n8k32(uint32_t& d0, uint32_t& d1, uint32_t& d2,
                                             uint32_t& d3, uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3, uint32_t b0,
                                             uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// THE OUTPUT, IN THE DTYPE THE ENGINE HOLDS
// ---------------------------------------------------------------------------
//
// The epilogue stored fp16 alone and the engine's residual stream is bf16, so
// every GGUF linear allocated an fp16 C and the caller spent one elementwise
// kernel per linear casting it back -- an HBM round trip of the output that at
// one row is pure launch. ~403 of them in a served 27B decode step, measured at
// 0.833 ms of a 27.703 ms TPOT.
//
// A HANDLE RATHER THAN A TEMPLATE ARGUMENT. The mainloop's instantiation matrix
// is (8 trellis widths) x (2 codebooks) x (the shape ladder), and a build is
// already tens of minutes of nvcc that a cold boot pays; an output-dtype
// template argument would double all of it to change the last store. The flag
// is uniform over the launch, so the branch never diverges within a warp.
//
// A HANDLE RATHER THAN A SECOND PARAMETER, because `C` is forwarded positionally
// through five launcher signatures and some forty call sites; carrying the flag
// WITH the pointer keeps every one of those lines unchanged, and keeps the
// pointer from travelling as a `half*` that is not one.
//
// THE RESULT IS NOT BIT-IDENTICAL to the cast it replaces, and that is the half
// of the claim the input-side change did not have to make. fp32 -> bf16 rounds
// ONCE where fp32 -> fp16 -> bf16 rounded TWICE, and a magnitude above fp16's
// 65504 is `inf` in the old path and finite here. Both differences move the
// answer TOWARDS the fp32 the accumulators carry, so this is the more accurate
// path -- by how much is measured in `tools/int8_gemm/gguf_out_dtype_gate.py`
// against an fp64 reference, not asserted here.
