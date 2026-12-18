// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// ONE WEIGHT-FORMAT POLICY FOR EVERY DECODE MAINLOOP (docs/design/weight-format-policy.md).
//
// A mainloop (Stream-K, transposed Stream-K, the skinny tensor-core walk, the routed-MoE coop
// kernel) fetches a format's words and issues MMAs; what the words MEAN is the format's, and that
// is all a policy states. Each mainloop keeps its own fetch and schedule and asks the policy for a
// lane's values, which the adapters below place in that mainloop's fragment.
//
// THE LANE MAP IS SHARED. A 16x16 tile is in tensor_core_perm order for every format: lane t holds
// positions 8t..8t+7, columns t/4 and t/4 + 8 over k rows {2a, 2a+1, 2a+8, 2a+9}, a = t % 4. A
// policy's decode returns those eight values IN POSITION ORDER, packed for the operand type:
//
//   16-bit operand (fp16 / bf16): v[i] = (value 2i, value 2i + 1), i = 0..3
//   int8 operand:                 v[i] = values 4i..4i + 3, low byte first, i = 0..1
//
// Torch-free and host-compilable, so a bake gate can instantiate it.

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#include <concepts>

namespace arbi::wf {

//: The operand a decode feeds (the MMA's A or B element type).
enum class Operand : int { kFp16 = 0, kBf16 = 1, kInt8 = 2 };

//: Registers a lane's eight values occupy at an operand.
__host__ __device__ constexpr int lane_regs(Operand op)
{
    return op == Operand::kInt8 ? 2 : 4;
}

//: A word source, the one shape every mainloop's tile access takes (shared memory, a ring slot, a
//: warp shuffle): `word(j)` is the tile's uint32 word j, 0 <= j < kTileWords.
struct WordProbe {
    __host__ __device__ uint32_t operator()(int) const;
};

//: THE BOUNDARY. What a read before word 0 or past the last word of a tile sees: the tile's other
//: end (kWrap, a tail-biting ring: EXL3) or zeros (kZeroFill, a chain from state 0: arbi). A
//: policy without `kBoundary` wraps.
enum class Boundary : int { kWrap = 0, kZeroFill = 1 };

template <class P>
__host__ __device__ constexpr Boundary boundary()
{
    if constexpr (requires { P::kBoundary; })
        return P::kBoundary;
    else
        return Boundary::kWrap;
}

//: Word `j` of a tile under P's boundary rule, `j` in [-kTileWords, 2 kTileWords).
template <class P, class WordAt>
__host__ __device__ __forceinline__ uint32_t tile_word(WordAt&& word, int j)
{
    if constexpr (boundary<P>() == Boundary::kZeroFill)
        return (j >= 0 && j < P::kTileWords) ? word(j) : 0u;
    else
        return word(j < 0 ? j + P::kTileWords : (j >= P::kTileWords ? j - P::kTileWords : j));
}

//: THE CONCEPT. What every format policy states.
//:
//:   kTileWords   uint32 words of one 16x16 tile.
//:   kOperand     the operand its decode emits (an int8 format is kInt8: integer MMA, int32 sums).
//:   kGroupK      k per scale group (0: none). The scale is folded per group by the mainloop
//:                (an fp32 temporary per group, the fold members in the design doc) unless the
//:                policy declares `kScaleInOperand = true`: then its decode applies the scale and the
//:                product is exact in the operand type (NVFP4's e2m1 x ue4m3 in fp16), and an
//:                adapter opens no group temporary (`scale_in_operand<P>()`).
//:   kRotates     whether a rotation brackets the GEMM (the split is `in_rotates` / `out_rotates`
//:                below).
//:   kTableBytes  shared-memory bytes of a codebook or LUT the decode reads (0: none), filled by
//:                `P::load_table(smem, planes, tid, nthreads)` when non-zero.
//:   Planes       one tensor's pointers; a MoE mainloop takes one per expert.
//:
//: THE DECODE, in one of two forms:
//:
//:   SPAN (`SpanFormat`): the lane's words are one run of kSpanW <= 3 words from word
//:   `lane_start(lane) >> 5` (bit position in the tile's word view), fetched by `lane_words`, and
//:   `P::decode(w, off0, table, v)` reads only them. The fast form: EXL3's trellis, a LUT index
//:   run.
//:   GATHER (`GatherFormat`): `P::decode_gather(lane, word, table, v)` reads what it needs through
//:   the word source itself, under the boundary rule (`tile_word`). For a format whose lane's
//:   values are not one short run: arbi's 2D trellis, whose lane reads four windows from two
//:   columns 64 chain steps apart.
//:
//: Either way `v` is the lane's eight values in position order.
template <class P>
concept WeightFormatCommon = requires {
    typename P::Planes;
    { P::kTileWords } -> std::convertible_to<int>;
    { P::kOperand } -> std::convertible_to<Operand>;
    { P::kGroupK } -> std::convertible_to<int>;
    { P::kRotates } -> std::convertible_to<bool>;
    { P::kTableBytes } -> std::convertible_to<int>;
};

template <class P>
concept SpanFormat = WeightFormatCommon<P>
    && requires(const uint32_t (&w)[3], int off0, const void* table,
                uint32_t (&v)[lane_regs(P::kOperand)]) {
    { P::kSpanW } -> std::convertible_to<int>;
    { P::lane_start(int{}) } -> std::convertible_to<int>;
    { P::decode(w, off0, table, v) } -> std::same_as<void>;
};

//: Whether `P`'s decode applies its own group scale (exactly), so a mainloop folds none.
template <class P>
__host__ __device__ constexpr bool scale_in_operand()
{
    if constexpr (requires { P::kScaleInOperand; })
        return P::kScaleInOperand;
    else
        return false;
}

template <class P>
concept GatherFormat = WeightFormatCommon<P>
    && requires(int lane, const WordProbe& word, const void* table,
                uint32_t (&v)[lane_regs(P::kOperand)]) {
    { P::decode_gather(lane, word, table, v) } -> std::same_as<void>;
};

template <class P>
concept WeightFormat = SpanFormat<P> || GatherFormat<P>;

//: A lane's eight values from any word source, whichever form P decodes in.
template <class P, class WordAt>
__host__ __device__ __forceinline__ void decode_lane(int lane, WordAt&& word, const void* table,
                                                    uint32_t (&v)[lane_regs(P::kOperand)])
{
    if constexpr (SpanFormat<P>) {
        const int b0 = P::lane_start(lane);
        const int base = b0 >> 5;
        uint32_t w[3] = {0u, 0u, 0u};
        #pragma unroll
        for (int i = 0; i < P::kSpanW; ++i) w[i] = tile_word<P>(word, base + i);
        P::decode(w, b0 & 31, table, v);
    } else {
        P::decode_gather(lane, word, table, v);
    }
}

// THE ROTATIONS AND SCALES around the walk, for every format:
//
//   y = out_scale * R_out( W_q . R_in( in_scale * x ) ) * group and column scales
//
// R_in / R_out the 128-point Hadamard over K / over N, each present or not (`in_rotates`,
// `out_rotates`; a checkpoint may decide, so they read the planes); in_scale / out_scale fp16
// vectors over K / over N applied before R_in and after R_out (nullptr: none). EXL3 is both
// rotations with suh and svh; arbi is R_in with no in_scale, R_out only for a dual-H checkpoint,
// and its per-column fp16 scale as out_scale. A policy states its own split
// (`in_rotates`, `out_rotates`, `in_scale`, `out_scale`); one stating only `kRotates` and
// suh / svh (the EXL3 policy) reads as both rotations with those vectors.
template <class P>
__host__ __device__ __forceinline__ bool in_rotates(const typename P::Planes& p)
{
    if constexpr (requires { P::in_rotates(p); })
        return P::in_rotates(p);
    else
        return P::kRotates;
}

template <class P>
__host__ __device__ __forceinline__ bool out_rotates(const typename P::Planes& p)
{
    if constexpr (requires { P::out_rotates(p); })
        return P::out_rotates(p);
    else
        return P::kRotates;
}

template <class P>
__host__ __device__ __forceinline__ const __half* in_scale(const typename P::Planes& p)
{
    if constexpr (requires { P::in_scale(p); })
        return P::in_scale(p);
    else if constexpr (requires { P::suh(p); })
        return P::suh(p);
    else
        return nullptr;
}

template <class P>
__host__ __device__ __forceinline__ const __half* out_scale(const typename P::Planes& p)
{
    if constexpr (requires { P::out_scale(p); })
        return P::out_scale(p);
    else if constexpr (requires { P::svh(p); })
        return P::svh(p);
    else
        return nullptr;
}

//: THE INT8 STEP. What one unit of an int8 format's decoded value stands for before its scales:
//: 1 for a format that stores int8 (arbi), a codebook's grid step for one projected to int8 (EXL3's
//: mul1 / mcg projection, `EXL3_MUL1_WSCALE`). A policy states `kInt8Step` when it is not 1.
template <class P>
__host__ __device__ constexpr float int8_step()
{
    if constexpr (requires { P::kInt8Step; })
        return P::kInt8Step;
    else
        return 1.0f;
}

//: THE TILE'S ADDRESS. `P::tile(planes, nt, kt)` is tile (n tile, k tile)'s first word when the
//: policy states it (arbi: N-major, `[N/16, K/16, kTileWords]`); a mainloop that addresses tiles
//: itself (the EXL3 walks, K-major) needs no such member.
template <class P>
concept AddressedFormat = requires(const typename P::Planes& p, int nt, int kt) {
    { P::tile(p, nt, kt) } -> std::convertible_to<const uint32_t*>;
};

//: Fill the format's shared-memory table, cooperatively; nothing when it has none.
template <class P>
__host__ __device__ __forceinline__ void load_table(void* smem, const typename P::Planes& p,
                                                    int tid, int nthreads)
{
    if constexpr (P::kTableBytes > 0) P::load_table(smem, p, tid, nthreads);
}

//: A lane's words and offset for a tile, from any word source `word(j)` (shared memory, a ring
//: slot, a warp shuffle): the one fetch rule every mainloop shares.
template <class P, class WordAt>
__device__ __forceinline__ void lane_words(int lane, WordAt&& word, uint32_t (&w)[3], int& off0)
{
    const int b0 = P::lane_start(lane);
    const int base = b0 >> 5;
    off0 = b0 & 31;
    w[0] = w[1] = w[2] = 0u;
    #pragma unroll
    for (int i = 0; i < P::kSpanW; ++i) w[i] = word((base + i) % P::kTileWords);
}

//: ADAPTERS. A 16-bit operand's position-ordered values as the m16n8k16 A fragment (weights on A:
//: the skinny walk, transposed Stream-K): rows {g, g + 8} x k {2a, 2a + 1, 2a + 8, 2a + 9}.
__device__ __forceinline__ void a_frag_k16(const uint32_t (&v)[4], uint32_t (&a)[4])
{
    a[0] = v[0];
    a[1] = v[2];
    a[2] = v[1];
    a[3] = v[3];
}

//: The same values as the m16n8k16 B fragment pair (weights on B: Stream-K, the coop MoE kernel):
//: the n8 half `h` of the 16 columns.
__device__ __forceinline__ void b_frag_k16(const uint32_t (&v)[4], int h, uint32_t (&b)[2])
{
    b[0] = h == 0 ? v[0] : v[2];
    b[1] = h == 0 ? v[1] : v[3];
}

}  // namespace arbi::wf
