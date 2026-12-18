// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// THE INT8 OPERAND of the weight-format policy (docs/design/weight-format-policy.md): what every
// mainloop that feeds int8 weights to `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` shares.
// int8 weights are never widened to a float operand; the activation is quantised to int8 instead,
// and every product sums in int32 before one fp32 fold per scale group.
//
// THE K32 FRAGMENT FROM TWO TILES. A kInt8 policy's decode returns a lane's eight values of one
// 16x16 tile as two registers in position order (`weight_format.cuh`): v[0] = column t/4 and
// v[1] = column t/4 + 8, each at tile k rows {2a, 2a+1, 2a+8, 2a+9} (a = t % 4), low byte first.
// The PTX m16n8k32 s8 layout (groupID g = lane / 4, a = lane % 4):
//
//   A (row, 16 x 32):  a0 = (row g,     k 4a..4a+3)   a1 = (row g + 8, k 4a..4a+3)
//                      a2 = (row g,     k 16+4a..+3)  a3 = (row g + 8, k 16+4a..+3)
//   B (col, 32 x 8):   b0 = (col g, k 4a..4a+3)       b1 = (col g, k 16+4a..+3)
//   C/D (s32, 16x8):   c0, c1 = (row g, col 2a, 2a+1) c2, c3 = (row g + 8, col 2a, 2a+1)
//
// An MMA sums over its 32 k SLOTS, so any bijection of slots onto real k serves if A and B use the
// same one. Slot 4a + j of the half h holds tile h's k row {2a, 2a+1, 2a+8, 2a+9}[j]: the A
// fragment is then the two tiles' lane values unchanged (`a_frag_k32`), and the B fragment is
// their n8 half (`b_frag_k32`). Within a 16-k tile the slot map is `kmajor_layout.SIGMA`, the
// relabel the int8 GEMM's s8 fragment already uses; `k32_slot_k` states it. The activation side
// pays for it once, at its store (`i8_bfrag_word`), where it costs a different store address.
//
// THE ACTIVATION: ONE int8 plane per (row, group of 32 k), `block32` in the activation-mode
// vocabulary the int8 paths share (`trellis_act_mode`, `exl3_act_mode`: row, block128, block64,
// block32), the arbi trellis prep's own quantiser (`prep_group_int8`): q = rint(x * (127/amax))
// in [-127, 127], one scale s = amax * (1/127), x = s*q + e, |e| <= s/2. One plane and ONE MMA per
// k32 step: an integer path never stages a second activation plane.
//
// THE GROUP FOLD: with |w| <= 128, one k32 product sum has |sum w*q| <= 32*128*127 < 2^20, exact
// in int32. One conversion to fp32 then rounds once, and the fold is
// acc += float(t) * (s * w_scale), in fp32, in group order.
//
// Torch-free and host-compilable: the quantiser is `__host__ __device__` so a host test can run
// the same arithmetic (`arbi_serve/kernels/weight_format/int8_ref.py` mirrors it in numpy).

#pragma once

#include "weight_format.cuh"

namespace arbi::wf {

//: The real k (0..31) MMA slot `slot` of a k32 step holds.
__host__ __device__ constexpr int k32_slot_k(int slot)
{
    const int h = slot >> 4, a = (slot >> 2) & 3, j = slot & 3;
    return 16 * h + 2 * a + (j & 1) + 8 * (j >> 1);
}

//: The MMA slot real k (0..31) lands in: the inverse of `k32_slot_k`.
__host__ __device__ constexpr int k32_k_slot(int k)
{
    const int r = k & 15;
    return 16 * (k >> 4) + 4 * ((r & 7) >> 1) + ((r & 1) | ((r >> 3) << 1));
}

//: Two tiles' int8 lane values (`P::decode`, tile 0 = k 0..15, tile 1 = k 16..31) as the
//: m16n8k32 A fragment (weights on A: the output column on M).
__host__ __device__ __forceinline__ void a_frag_k32(const uint32_t (&v0)[2], const uint32_t (&v1)[2],
                                                    uint32_t (&a)[4])
{
    a[0] = v0[0];
    a[1] = v0[1];
    a[2] = v1[0];
    a[3] = v1[1];
}

//: The same values as the m16n8k32 B fragment (weights on B), the n8 half `h` of the 16 columns.
__host__ __device__ __forceinline__ void b_frag_k32(const uint32_t (&v0)[2], const uint32_t (&v1)[2],
                                                    int h, uint32_t (&b)[2])
{
    b[0] = h == 0 ? v0[0] : v0[1];
    b[1] = h == 0 ? v1[0] : v1[1];
}

//: d = a * b + c, s8 x s8 -> s32.
__device__ __forceinline__ void mma_k32_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                           uint32_t b1, const int32_t (&c)[4])
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]),
          "r"(c[2]), "r"(c[3]));
}

// ── the activation ────────────────────────────────────────────────────────

//: How a group of 32 activations becomes one int8 plane (the int8 activation modes' names).
enum class I8ActMode : int { kBlock32 = 1 };

//: Planes a mode stages: one.
__host__ __device__ constexpr int i8_planes(I8ActMode) { return 1; }

//: The largest |q| a mode emits.
__host__ __device__ constexpr int i8_qmax(I8ActMode) { return 127; }

//: The quantiser's multiplier for a group of largest magnitude `amax` (0 for an all-zero group).
__host__ __device__ __forceinline__ float i8_act_mult(float amax, I8ActMode m)
{
    return amax > 0.0f ? (float)i8_qmax(m) / amax : 0.0f;
}

//: The value one step of q stands for: the fold's activation scale.
__host__ __device__ __forceinline__ float i8_act_scale(float amax, I8ActMode m)
{
    return amax * (1.0f / (float)i8_qmax(m));
}

//: One value to q at `mult`: round to nearest even, held to the mode's range.
__host__ __device__ __forceinline__ int i8_act_q(float x, float mult, I8ActMode m)
{
    const int q = (int)rintf(x * mult);
    return q > i8_qmax(m) ? i8_qmax(m) : (q < -i8_qmax(m) ? -i8_qmax(m) : q);
}

//: Where a lane's k pair lands in the B fragment record of one k32 step.
//
// The record is, per n8 tile and plane, 32 lanes x two words: word `2 L + r` is lane L's b_r. A
// staging lane holding k 4j .. 4j+3 of a group (j = 0..7) owns two adjacent pairs, (4j, 4j+1) and
// (4j+2, 4j+3); pair `p` of activation row `row8` (its row within the n8 tile) is the 16-bit half
// `half` of word `word` -- adjacent k stay adjacent bytes under `k32_k_slot`.
__host__ __device__ __forceinline__ void i8_bfrag_word(int row8, int j, int p, int& word, int& half)
{
    const int lane = 4 * row8 + 2 * (j & 1) + p;
    word = 2 * lane + (j >> 2);
    half = (j >> 1) & 1;
}

//: The largest magnitude over a group of 32 held by eight consecutive, 8-aligned lanes.
__device__ __forceinline__ float i8_group_amax8(float4 x)
{
    float m = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    return m;
}

//: THE STAGING STEP any mainloop's activation prologue calls: this lane's four values (k 4j..4j+3
//: of a group of 32, amax already the group's) quantised and stored into one row's slots of the
//: k32 step's B fragment record. `q` points at the record's plane for the row's n8 tile
//: (64 words). Returns the group's scale.
template <I8ActMode M>
__device__ __forceinline__ float i8_stage_lane4(float4 x, float amax, int j, int row8,
                                                uint32_t* __restrict__ q)
{
    const float mult = i8_act_mult(amax, M);
    const float v[4] = {x.x, x.y, x.z, x.w};
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int q0 = i8_act_q(v[2 * p], mult, M);
        const int q1 = i8_act_q(v[2 * p + 1], mult, M);
        int word, half;
        i8_bfrag_word(row8, j, p, word, half);
        reinterpret_cast<uint16_t*>(q + word)[half] = (uint16_t)((q0 & 0xFF) | ((q1 & 0xFF) << 8));
    }
    return i8_act_scale(amax, M);
}

// ── the group fold ────────────────────────────────────────────────────────

//: One k32 step's integer sums for an n8 tile: t = sum w*q, exact in int32, ONE MMA.
template <I8ActMode M>
__device__ __forceinline__ void i8_mma_group(int32_t (&t)[4], const uint32_t (&a)[4], uint2 b)
{
    const int32_t z[4] = {0, 0, 0, 0};
    mma_k32_s8(t, a, b.x, b.y, z);
}

//: acc + t * (activation scale * weight scale), fp32: the one rounding per group past the integer sum.
__device__ __forceinline__ float i8_fold(float acc, int32_t t, float a_scale, float w_scale)
{
    return __fmaf_rn((float)t, __fmul_rn(a_scale, w_scale), acc);
}

}  // namespace arbi::wf
