// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Off-FMA-pipe integer ALU primitives for Ada (sm_89) and Blackwell (sm_120a) Tensor Core kernels.
//
// On sm_89 (Ada), IMMA (m16n8k32.s8) and IMAD share the FMA/Tensor pipe, while IADD3, SHF, LOP3,
// and PRMT execute on the independent ALU pipe and dual-issue with IMMA. When the ALU pipe is busy,
// ptxas routinely lowers plain integer shifts, adds, and moves to IMAD.SHL / IMAD.IADD / IMAD.MOV,
// stealing FMA/TC pipe cycles directly from IMMA.
//
// These non-volatile inline-PTX helpers emit SHF / LOP3 / PRMT / add.s32 instructions without
// introducing asm-volatile scheduling barriers, keeping integer indexing off the FMA/TC pipe.
#pragma once

#include <stdint.h>

namespace arbi::alu {

// Left-shift by a compile-time constant via funnel-shift (SHF.L.U32 on ALU pipe, never IMAD.SHL).
template <int SHIFT>
__device__ __forceinline__ uint32_t alu_shl(uint32_t x)
{
    static_assert(SHIFT >= 0 && SHIFT < 32, "alu_shl shift must be in [0, 31]");
    if constexpr (SHIFT == 0) {
        return x;
    } else {
        uint32_t d;
        asm("shf.l.clamp.b32 %0, 0, %1, %2;\n" : "=r"(d) : "r"(x), "n"(SHIFT));
        return d;
    }
}

// 3-input bitwise LUT (LOP3.LUT on ALU pipe).
template <int LUT>
__device__ __forceinline__ uint32_t alu_lop3(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return d;
}

// Disjoint-bit OR / XOR / AND via LOP3.LUT on ALU pipe (never lowered to IMAD.IADD).
__device__ __forceinline__ uint32_t alu_or(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xFC;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t alu_xor(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0x3C;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t alu_and(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xC0;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Register copy on ALU pipe via LOP3 identity (avoids ptxas lowering to IMAD.MOV.U32).
__device__ __forceinline__ uint32_t alu_mov(uint32_t x)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %1, %1, 0xF0;\n" : "=r"(d) : "r"(x));
    return d;
}

// Byte permute on ALU pipe (PRMT).
__device__ __forceinline__ uint32_t alu_prmt(uint32_t a, uint32_t b, uint32_t sel)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// 32-bit integer add (targets IADD3 on ALU pipe).
__device__ __forceinline__ uint32_t alu_add(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("add.s32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Power-of-2 ring-buffer offset increment: (cur + step) & mask on ALU pipe.
__device__ __forceinline__ uint32_t alu_ring_inc(uint32_t cur, uint32_t step, uint32_t mask)
{
    return alu_and(alu_add(cur, step), mask);
}

}  // namespace arbi::alu
