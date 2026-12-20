// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Sharded exl3_moe_decode kernels A, B, and F for EXL3 trellis at half rate K = 2.5 (R2 = 5).
#include "format/exl3_trellis_mma_policy.cuh"
#include "moe/arbi_moe_decode.cuh"

namespace arbi_kernels::moe {
EXL3_MOE_DECODE_INST_DEF_HALF(2)
}  // namespace arbi_kernels::moe
