// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Umbrella header for arbi_moe_decode sharded translation units and host dispatch.
#pragma once

#define exl3_moe_coop2_ns arbi_moe_decode_ns

#include "format/trellis_mma_policy.cuh"
#include "moe/arbi_moe_decode_kernel.cuh"
#include "moe/arbi_moe_decode_t1_dp4a.cuh"

namespace arbi_kernels::moe {
#include "moe/arbi_moe_decode_instances.cuh"
}  // namespace arbi_kernels::moe
