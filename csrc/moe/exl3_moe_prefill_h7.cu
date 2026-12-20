// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Grouped (routed-expert) INT8 prefill mainloop for EXL3 at half rate code 7
// (K = 7/2, mul1 codebook only), exporting `arbi_i8_moe_dispatch_h7`.
#define EXL3_I8_TU_HALF_CELL 7
#include "moe/prefill/arbi_moe_prefill_cell.cuh"
