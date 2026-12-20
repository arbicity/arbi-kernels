// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Sharded exl3_moe_decode kernels A, B, and F for EXL3 trellis at rate K = 2 (R2 = 4).
#include "format/exl3_trellis_mma_policy.cuh"
#include "moe/arbi_moe_decode.cuh"

namespace arbi_kernels::moe {
EXL3_MOE_DECODE_INST_DEF_WHOLE(2)
}  // namespace arbi_kernels::moe
