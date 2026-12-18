// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Sharded arbi_moe_decode kernels A, B, and F for ARBI trellis_2d_l16 at rate R = 10, codebook 3.
#include "moe/arbi_moe_decode.cuh"

namespace arbi_kernels::moe {
ARBI_MOE_DECODE_INST_DEF(10)
}  // namespace arbi_kernels::moe
