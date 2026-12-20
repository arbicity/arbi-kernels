// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Per-rate compilation unit declarations and definitions for arbi_moe_decode
// (`exl3_moe_coop2_{a,b,f}_kernel` instantiated on `ArbiTrellisFp16Policy<R, 3>`).
#pragma once

#define ARBI_MOE_DECODE_INST_DECL(R)               \
    void* arbi_moe_decode_kernel_a_r##R(int cb);   \
    void* arbi_moe_decode_kernel_b_r##R(int cb);   \
    void* arbi_moe_decode_kernel_f_r##R(int cb);   \
    void* arbi_moe_decode_kernel_fq4_r##R(int cb);

ARBI_MOE_DECODE_INST_DECL(6)
ARBI_MOE_DECODE_INST_DECL(7)
ARBI_MOE_DECODE_INST_DECL(8)
ARBI_MOE_DECODE_INST_DECL(9)
ARBI_MOE_DECODE_INST_DECL(10)

#undef ARBI_MOE_DECODE_INST_DECL

#define ARBI_MOE_DECODE_INST_DEF(R)                                                                 \
    void* arbi_moe_decode_kernel_a_r##R(int cb) {                                                   \
        using namespace arbi_moe_decode_ns;                                                         \
        return cb == 3 ? (void*)exl3_moe_coop2_a_kernel<ArbiTrellisFp16Policy<R, 3>> : nullptr;     \
    }                                                                                               \
    void* arbi_moe_decode_kernel_b_r##R(int cb) {                                                   \
        using namespace arbi_moe_decode_ns;                                                         \
        return cb == 3 ? (void*)exl3_moe_coop2_b_kernel<ArbiTrellisFp16Policy<R, 3>> : nullptr;     \
    }                                                                                               \
    void* arbi_moe_decode_kernel_f_r##R(int cb) {                                                   \
        using namespace arbi_moe_decode_ns;                                                         \
        return cb == 3 ? (void*)exl3_moe_coop2_f_kernel<ArbiTrellisFp16Policy<R, 3>> : nullptr;     \
    }                                                                                               \
    void* arbi_moe_decode_kernel_fq4_r##R(int cb) {                                                 \
        using namespace arbi_moe_decode_ns;                                                         \
        if constexpr (R <= 8)                                                                       \
            return cb == 3 ? (void*)exl3_moe_coop2_f_q4_kernel<ArbiTrellisFp16Policy<R, 3>> : nullptr; \
        else                                                                                        \
            return nullptr;                                                                         \
    }
