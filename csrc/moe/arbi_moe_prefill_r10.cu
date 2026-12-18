// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Grouped (routed-expert) INT8 prefill mainloop for ARBI trellis_2d_l16 at rate R = 10,
// codebook 3 (w20lloyd-tb), exporting `arbi_i8_moe_dispatch_arbi_r10`.
#define EXL3_I8_TU_ARBI_CELL 10
#include "moe/prefill/arbi_moe_prefill_cell.cuh"
