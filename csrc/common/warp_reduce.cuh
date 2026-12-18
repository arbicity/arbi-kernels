// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// The one in-kernel split-K reduction primitive of this extension: a unit adds its fp32 partial
// straight into the output, no partial scratch and no last-arrival combine. Shared by the grouped
// MoE fused-down form (`_skinny_gemm_moe.cuh`) and the coop2 fused kernel
// (`exl3_moe/quant/exl3_moe_coop2_kernel.cuh`). The order the units' adds land in is not fixed,
// so an output that takes it is not bitwise across launches.

#pragma once

//: Adds `v` to four consecutive floats at `p` (16-byte aligned): one vector reduction on sm_90+,
//: four scalar ones below.
__device__ __forceinline__ void ag_red_add4(float* p, float4 v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    atomicAdd((float4*)p, v);
#else
    atomicAdd(p, v.x);
    atomicAdd(p + 1, v.y);
    atomicAdd(p + 2, v.z);
    atomicAdd(p + 3, v.w);
#endif
}
