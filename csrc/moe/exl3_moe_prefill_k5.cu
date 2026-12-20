// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Grouped (routed-expert) INT8 prefill mainloop for EXL3 at whole rate K = 5
// (codebooks mcg=1 and mul1=2), exporting `arbi_i8_moe_dispatch_k5`.
#define EXL3_I8_TU_CELL 5
#include "moe/prefill/arbi_moe_prefill_cell.cuh"
