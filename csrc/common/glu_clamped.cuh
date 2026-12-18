// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// The clamped SwiGLU operand clamp, ONE copy for every kernel that fuses it.
//
//   g' = min(g, L)                      the gate is clamped ABOVE only
//   u' = clamp(u, -L, L) + up_shift     the lift on both sides, then the (gpt-oss) unit offset
//   out = (g' * sigmoid(alpha * g')) * u'
//
// This is `ClippedSwiGLU` (arbi_serve/models/_activations.py) and DeepSeek-V4's
// `Expert.forward` (`swiglu_limit`): V4 is alpha 1, up_shift 0; gpt-oss is alpha 1.702,
// up_shift 1. `L` is a RUNTIME float from the layer's config, never a constant here.
//
// Users: a_prep.cu (the dense silu*mul glue), exl3_moe_prep.cuh (the int8 grouped MoE's
// down prep), _skinny_gemm_moe.cuh (grouped SIMT decode), exl3_moe_coop2_kernel.cuh (coop2
// decode). `tests/test_moe_clamped_swiglu.py` pins that each includes this header and
// spells no clamp of its own.
//
// NaN: the clamp PROPAGATES a NaN operand, as `torch.clamp` and the official reference do
// (compare-and-select; `fminf` / `fmaxf` would return the limit and hide the NaN). The one
// exception is a_prep.cu's silu*mul, which has always saturated and which mainline results
// were measured with: it passes `kPropagateNan = false`, so its bits do not move. The two
// agree on every non-NaN input, infinities included.
//
// The sigmoid is the CALLER's, because each kernel spells it in its own accepted way (fast
// `__fdividef(1, 1 + __expf(-x))`, exact `expf`, a division): `act(g, alpha_g)` returns
// `g * sigmoid(alpha_g)`. With alpha 1 `alpha * g` is exact, so a V4 layer rounds exactly as
// the plain silu form it replaced.

#pragma once

namespace arbi_glu
{

template <bool kPropagateNan = true>
__device__ __forceinline__ float clamp_gate(float g, float limit)
{
    if constexpr (kPropagateNan) return g > limit ? limit : g;
    else return fminf(g, limit);
}

template <bool kPropagateNan = true>
__device__ __forceinline__ float clamp_up(float u, float limit)
{
    if constexpr (kPropagateNan) return u > limit ? limit : (u < -limit ? -limit : u);
    else return fminf(fmaxf(u, -limit), limit);
}

// The operand clamp in place (what a kernel that keeps its own product spelling calls).
template <bool kPropagateNan = true>
__device__ __forceinline__ void clamp_operands(float& g, float& u, float limit)
{
    g = clamp_gate<kPropagateNan>(g, limit);
    u = clamp_up<kPropagateNan>(u, limit);
}

// The whole activation: clamp, shift, then `act(g, alpha * g) * u`.
template <bool kPropagateNan = true, typename Act>
__device__ __forceinline__ float glu_clamped(float g, float u, float limit, float alpha,
                                             float up_shift, Act act)
{
    clamp_operands<kPropagateNan>(g, u, limit);
    return act(g, alpha * g) * (u + up_shift);
}

}  // namespace arbi_glu
