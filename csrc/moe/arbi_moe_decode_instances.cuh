// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Per-rate compilation unit declarations and definitions for arbi_moe_decode
// (`exl3_moe_coop2_{a,b,f}_kernel` instantiated on `ArbiTrellisFp16Policy<R, 3>`).
#pragma once

#define ARBI_MOE_DECODE_INST_DECL(R)                      \
    void* arbi_moe_decode_kernel_a_r##R(int cb);          \
    void* arbi_moe_decode_kernel_b_r##R(int cb);          \
    void* arbi_moe_decode_kernel_f_r##R(int cb);          \
    void* arbi_moe_decode_kernel_fq4_r##R(int cb);        \
    void* arbi_moe_decode_t1_gu_r##R(int cb, int r_sh);        \
    void* arbi_moe_decode_t1_down_r##R(int cb, int r_sh);      \
    void* arbi_moe_decode_t1_gu_grp_r##R(int cb, int r_sh);    \
    void* arbi_moe_decode_t1_down_grp_r##R(int cb, int r_sh);

ARBI_MOE_DECODE_INST_DECL(6)
ARBI_MOE_DECODE_INST_DECL(7)
ARBI_MOE_DECODE_INST_DECL(8)
ARBI_MOE_DECODE_INST_DECL(9)
ARBI_MOE_DECODE_INST_DECL(10)

#undef ARBI_MOE_DECODE_INST_DECL

#define EXL3_MOE_DECODE_INST_DECL(TAG)              \
    void* exl3_moe_decode_kernel_a_##TAG(int cb);   \
    void* exl3_moe_decode_kernel_b_##TAG(int cb);   \
    void* exl3_moe_decode_kernel_f_##TAG(int cb);

EXL3_MOE_DECODE_INST_DECL(k1)
EXL3_MOE_DECODE_INST_DECL(k2)
EXL3_MOE_DECODE_INST_DECL(k3)
EXL3_MOE_DECODE_INST_DECL(k4)
EXL3_MOE_DECODE_INST_DECL(k5)
EXL3_MOE_DECODE_INST_DECL(k6)
EXL3_MOE_DECODE_INST_DECL(k7)
EXL3_MOE_DECODE_INST_DECL(k8)
EXL3_MOE_DECODE_INST_DECL(h1)
EXL3_MOE_DECODE_INST_DECL(h2)
EXL3_MOE_DECODE_INST_DECL(h3)

#undef EXL3_MOE_DECODE_INST_DECL

#define EXL3_MOE_DECODE_INST_DEF_WHOLE(K)                                                        \
    void* exl3_moe_decode_kernel_a_k##K(int cb) {                                                \
        using namespace arbi_moe_decode_ns;                                                      \
        switch (cb) {                                                                            \
            case 0: return (void*)exl3_moe_coop2_a_kernel<Exl3TrellisMmaPolicy<2 * (K), 0>>;     \
            case 1: return (void*)exl3_moe_coop2_a_kernel<Exl3TrellisMmaPolicy<2 * (K), 1>>;     \
            case 2: return (void*)exl3_moe_coop2_a_kernel<Exl3TrellisMmaPolicy<2 * (K), 2>>;     \
            default: return nullptr;                                                             \
        }                                                                                        \
    }                                                                                            \
    void* exl3_moe_decode_kernel_b_k##K(int cb) {                                                \
        using namespace arbi_moe_decode_ns;                                                      \
        switch (cb) {                                                                            \
            case 0: return (void*)exl3_moe_coop2_b_kernel<Exl3TrellisMmaPolicy<2 * (K), 0>>;     \
            case 1: return (void*)exl3_moe_coop2_b_kernel<Exl3TrellisMmaPolicy<2 * (K), 1>>;     \
            case 2: return (void*)exl3_moe_coop2_b_kernel<Exl3TrellisMmaPolicy<2 * (K), 2>>;     \
            default: return nullptr;                                                             \
        }                                                                                        \
    }                                                                                            \
    void* exl3_moe_decode_kernel_f_k##K(int cb) {                                                \
        using namespace arbi_moe_decode_ns;                                                      \
        switch (cb) {                                                                            \
            case 0: return (void*)exl3_moe_coop2_f_kernel<Exl3TrellisMmaPolicy<2 * (K), 0>>;     \
            case 1: return (void*)exl3_moe_coop2_f_kernel<Exl3TrellisMmaPolicy<2 * (K), 1>>;     \
            case 2: return (void*)exl3_moe_coop2_f_kernel<Exl3TrellisMmaPolicy<2 * (K), 2>>;     \
            default: return nullptr;                                                             \
        }                                                                                        \
    }

#define EXL3_MOE_DECODE_INST_DEF_HALF(KA)                                                        \
    void* exl3_moe_decode_kernel_a_h##KA(int cb) {                                               \
        using namespace arbi_moe_decode_ns;                                                      \
        return cb == 2 ? (void*)exl3_moe_coop2_a_kernel<Exl3TrellisMmaPolicy<2 * (KA) + 1, 2>>   \
                       : nullptr;                                                                \
    }                                                                                            \
    void* exl3_moe_decode_kernel_b_h##KA(int cb) {                                               \
        using namespace arbi_moe_decode_ns;                                                      \
        return cb == 2 ? (void*)exl3_moe_coop2_b_kernel<Exl3TrellisMmaPolicy<2 * (KA) + 1, 2>>   \
                       : nullptr;                                                                \
    }                                                                                            \
    void* exl3_moe_decode_kernel_f_h##KA(int cb) {                                               \
        using namespace arbi_moe_decode_ns;                                                      \
        return cb == 2 ? (void*)exl3_moe_coop2_f_kernel<Exl3TrellisMmaPolicy<2 * (KA) + 1, 2>>   \
                       : nullptr;                                                                \
    }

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
    }                                                                                               \
    void* arbi_moe_decode_t1_gu_r##R(int cb, int r_sh) {                                            \
        if (cb != 3) return nullptr;                                                                \
        if (r_sh == 0 || r_sh == R) return (void*)arbi_moe_t1_gu_dp4a_kernel<R, R, 3>;              \
        if (r_sh == 10) return (void*)arbi_moe_t1_gu_dp4a_kernel<R, 10, 3>;                         \
        if (r_sh == 8) return (void*)arbi_moe_t1_gu_dp4a_kernel<R, 8, 3>;                           \
        return nullptr;                                                                             \
    }                                                                                               \
    void* arbi_moe_decode_t1_down_r##R(int cb, int r_sh) {                                          \
        if (cb != 3) return nullptr;                                                                \
        if (r_sh == 0 || r_sh == R) return (void*)arbi_moe_t1_down_dp4a_kernel<R, R, 3>;            \
        if (r_sh == 10) return (void*)arbi_moe_t1_down_dp4a_kernel<R, 10, 3>;                       \
        if (r_sh == 8) return (void*)arbi_moe_t1_down_dp4a_kernel<R, 8, 3>;                         \
        return nullptr;                                                                             \
    }                                                                                               \
    void* arbi_moe_decode_t1_gu_grp_r##R(int cb, int r_sh) {                                        \
        if (cb != 3) return nullptr;                                                                \
        if (r_sh == 0 || r_sh == R) return (void*)arbi_moe_t1_gu_grouped_dp4a_kernel<R, R, 3>;      \
        if (r_sh == 10) return (void*)arbi_moe_t1_gu_grouped_dp4a_kernel<R, 10, 3>;                 \
        if (r_sh == 8) return (void*)arbi_moe_t1_gu_grouped_dp4a_kernel<R, 8, 3>;                   \
        return nullptr;                                                                             \
    }                                                                                               \
    void* arbi_moe_decode_t1_down_grp_r##R(int cb, int r_sh) {                                      \
        if (cb != 3) return nullptr;                                                                \
        if (r_sh == 0 || r_sh == R) return (void*)arbi_moe_t1_down_grouped_dp4a_kernel<R, R, 3>;    \
        if (r_sh == 10) return (void*)arbi_moe_t1_down_grouped_dp4a_kernel<R, 10, 3>;               \
        if (r_sh == 8) return (void*)arbi_moe_t1_down_grouped_dp4a_kernel<R, 8, 3>;                 \
        return nullptr;                                                                             \
    }
