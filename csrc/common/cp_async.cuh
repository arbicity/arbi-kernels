// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Whether a `cp.async` may carry an L2 cache-policy hint on the arch being
// compiled -- ONE answer for every ring in this extension.
//
// On sm_120 ptxas lowers `createpolicy` + `cp.async ... .L2::cache_hint` to an
// `LDGSTS ... desc[UR]` whose cache-policy descriptor the card rejects ("an
// illegal instruction was encountered") in some instantiations: the exl3 MoE
// coop2 ring first (every Flint / Transcribe decode step on a Blackwell card),
// then the MMA skinny GEMM's pipelined walk past one row-of-eight on an RTX 5090. The
// plain `cp.async` on the same card does not fault, and the hint is only an
// optimisation (a streamed line need not outlive its use in L2): the copy
// moves the same bytes, so no output bit depends on it. Every other arch keeps
// the hint, where it is proven. `tests/test_cp_async_l2_hint_sm120.py` holds
// each ring to this switch.

#pragma once

// A measurement build may pin the switch with -DAG_CP_ASYNC_L2_HINT=<0|1> to price the hint on an
// arch whose default drops it; a served build never sets it.
#ifndef AG_CP_ASYNC_L2_HINT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define AG_CP_ASYNC_L2_HINT 0
#else
#define AG_CP_ASYNC_L2_HINT 1
#endif
#endif

#include <stdint.h>

//: A `BYTES`-wide async copy into shared memory with no L2 policy: 16 bytes
//: bypass L1 (`.cg`), 4 and 8 go through it (`.ca`, the only form PTX has for
//: them). For the small metadata runs a ring stages beside its tiles.
template <int BYTES>
__device__ __forceinline__ void ag_cp_async_n(void* dst, const void* src)
{
    static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16, "cp.async copies 4, 8 or 16 bytes");
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    if constexpr (BYTES == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(d), "l"(src), "n"(BYTES));
}

//: A 16-byte streaming copy: `.cg`, with an evict-first L2 policy where the arch takes one
//: (AG_CP_ASYNC_L2_HINT) and the plain copy elsewhere. For a weight line read once per step:
//: the same bytes land either way, only the line's L2 residency differs. `d` is the shared
//: address (`__cvta_generic_to_shared`).
__device__ __forceinline__ void ag_cp_async_16_stream(uint32_t d, const void* src)
{
#if AG_CP_ASYNC_L2_HINT
    asm volatile(
        "{\n"
        "   .reg .b64 p;\n"
        "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, p;\n"
        "}\n" ::"r"(d), "l"(src)
        : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src) : "memory");
#endif
}
