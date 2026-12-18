// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Zero-SMEM Register-ALU (`ih4_16b_1imad_L16`) & 256B-SMEM Gaussian LUT (`gauss256`)
// 2D L=16 Bit-Shift Viterbi Trellis Production Kernels for 1-Wave Stream-K Prefill,
// INT8 m16n8k32 Decode, Cold-HBM M=1..8 GEMV, & MoE.
//
// Format:
//   - R in {6, 7, 8, 9, 10} bits per 2D pair -> exact {3.0, 3.5, 4.0, 4.5, 5.0} bpw
//   - Self-contained 16x16 tiles: 128 2D pairs = 16*R bytes (96, 112, 128, 144, 160 B;
//     always 16B uint4 / cp.async.16 aligned!), stored as [N/16, K/16, 16*R] uint8.
//   - Initial state 0 at step 0; step t in [0..127] shifts right by R and inserts R new
//     bits at the top: state_t = bits[(t+1)*R - 16 .. (t+1)*R - 1] (1 PTX __funnelshift_r).
//   - Codebooks (codebook_id):
//       0 = ih4_16b_1imad_L16 (0 B SMEM, 1-IMAD SWAR -> exact int8 [-120, 120])
//       1 = gauss256 (256 B SMEM Gaussian quantile LUT -> exact int8 [-110, 110], sigma=38.0)
//       2 = gauss256w (the same LUT, indexed by a 24-bit window instead of a 16-bit one:
//           state_t = bits[(t+1)*R - 24 .. (t+1)*R - 1]; same load and op count)
//   - Single per-row FP16 scale [N] applied once in the epilogue (after H_128_N when
//     DUAL_HAD=true so pre-rotation svh folding diag(arbi_scale) @ H_128 @ Q @ H_128 is exact).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "_streamk_arbi_loader.cuh"
#include <cuda/atomic>
#include "_streamk_mma_policy.cuh"
#include "_streamk_out_store.cuh"
#include "_streamk_trellis_codebook.cuh"
#include "_streamk_trellis_window.cuh"
#include "common/had128.cuh"

namespace arbi::streamk {

namespace trellis_detail {

constexpr uint32_t kIh4Mul0 = 0x9E3779B1u;
constexpr uint32_t kIh4Add0 = 0x85EBCA77u;
constexpr float kInvSqrt128 = exl3_had128::HAD_R_SCALE;

// The codebooks (_streamk_trellis_codebook.cuh), under this namespace's names.
using trellis_codebook::CbTable;
using trellis_codebook::codebook_built;
using trellis_codebook::codebook_lut;
using trellis_codebook::codebook_spec;
using trellis_codebook::kCbGauss256;
using trellis_codebook::kCbGauss256W;
using trellis_codebook::kCbIh4;
using trellis_codebook::kCbRing;
using trellis_codebook::kCbW20LloydTb;
using trellis_codebook::kCbWide;
using trellis_codebook::kGauss256Lut;
using trellis_codebook::kW20RateHi;
using trellis_codebook::kW20RateLo;

// The newest symbol sits in the window's top bits, so the low half of this multiplier is the
// lattice step between the pairs one state can choose from.
constexpr uint32_t kWideMul = 0x9E377701u;
constexpr uint32_t kWideAdd = 0x85EBCA77u;

template <int CODEBOOK>
__device__ __forceinline__ constexpr int state_bits() { return codebook_spec<CODEBOOK>().window; }

// A wide codebook's four weights of a step pair, from its two hashes: bytes 3 and 2 of each index the table, as
// decode_2states_i8x4's wide form reads them.
__device__ __forceinline__ uint32_t wide_lookup_i8x4(uint32_t h0, uint32_t h1, const int8_t* __restrict__ lut256)
{
    const uint32_t b0 = static_cast<uint8_t>(lut256[h0 >> 24]);
    const uint32_t b1 = static_cast<uint8_t>(lut256[__byte_perm(h0, 0u, 0x4442u)]);
    const uint32_t b2 = static_cast<uint8_t>(lut256[h1 >> 24]);
    const uint32_t b3 = static_cast<uint8_t>(lut256[__byte_perm(h1, 0u, 0x4442u)]);
    return __byte_perm(__byte_perm(b0, b1, 0x0040u), __byte_perm(b2, b3, 0x0040u), 0x5410u);
}

// A window narrower than 24 bits at R = 8: the pair's hashes straight from the 32 bits whose low 24 end with the
// first step's symbol (trellis_codebook::wide_hash_x24).
template <int CODEBOOK>
__device__ __forceinline__ uint32_t decode_x24_i8x4(uint32_t x, const int8_t* __restrict__ lut256)
{
    uint32_t h0, h1;
    trellis_codebook::wide_hash_x24<CODEBOOK>(x, h0, h1);
    return wide_lookup_i8x4(h0, h1, lut256);
}

template <int CODEBOOK>
__device__ __forceinline__ uint32_t decode_2states_i8x4(
    uint32_t s0,
    uint32_t s1,
    const int8_t* __restrict__ lut256 = nullptr)
{
    if constexpr (kCbWide<CODEBOOK>) {
        const uint32_t h0 = trellis_codebook::wide_hash<CODEBOOK>(s0);
        const uint32_t h1 = trellis_codebook::wide_hash<CODEBOOK>(s1);
        // One PRMT pulls byte 2 out zero-extended, where a shift and a mask take two ops.
        const uint32_t b0 = static_cast<uint8_t>(lut256[h0 >> 24]);
        const uint32_t b1 = static_cast<uint8_t>(lut256[__byte_perm(h0, 0u, 0x4442u)]);
        const uint32_t b2 = static_cast<uint8_t>(lut256[h1 >> 24]);
        const uint32_t b3 = static_cast<uint8_t>(lut256[__byte_perm(h1, 0u, 0x4442u)]);
        return __byte_perm(__byte_perm(b0, b1, 0x0040u), __byte_perm(b2, b3, 0x0040u), 0x5410u);
    } else {
        uint32_t h0 = s0 * kIh4Mul0 + kIh4Add0;
        uint32_t h1 = s1 * kIh4Mul0 + kIh4Add0;
        h0 ^= (h0 >> 13);
        h1 ^= (h1 >> 13);
        if constexpr (CODEBOOK == kCbGauss256) {
            const uint32_t b0 = static_cast<uint8_t>(lut256[h0 & 0xFFu]);
            const uint32_t b1 = static_cast<uint8_t>(lut256[(h0 >> 8) & 0xFFu]);
            const uint32_t b2 = static_cast<uint8_t>(lut256[h1 & 0xFFu]);
            const uint32_t b3 = static_cast<uint8_t>(lut256[(h1 >> 8) & 0xFFu]);
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        } else {
            // Pure-integer 1-IMAD SWAR ih4_16b_1imad_L16: 4x 4-bit nibbles/half -> exact int8 [-120, 120]
            const uint32_t a0 = (h0 & 0x0F0F0F0Fu) + ((h0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t a1 = (h1 & 0x0F0F0F0Fu) + ((h1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t ev = __byte_perm(a0, a1, 0x6420u);
            const uint32_t od = __byte_perm(a0, a1, 0x7531u);
            return (((ev + od) * 4u) + 0x08080808u) ^ 0x80808080u;
        }
    }
}

// R = 8: a symbol is a byte, so the windows ending in ``word``'s bytes 0, 1 (lo) and 2, 3 (hi)
// come straight out of ``word`` and the word before it (``prev``: zero or, tail-biting, the tile's
// last word before its first).
template <int CODEBOOK>
__device__ __forceinline__ uint32_t decode_r8_lo(
    uint32_t prev, uint32_t word, const int8_t* __restrict__ lut256)
{
    if constexpr (kCbWide<CODEBOOK> && state_bits<CODEBOOK>() < 24) {
        return decode_x24_i8x4<CODEBOOK>(__funnelshift_r(prev, word, 16), lut256);
    } else if constexpr (kCbWide<CODEBOOK>) {
        return decode_2states_i8x4<CODEBOOK>(
            __funnelshift_r(prev, word, 16) & 0xFFFFFFu, __funnelshift_r(prev, word, 24) & 0xFFFFFFu, lut256);
    } else {
        return decode_2states_i8x4<CODEBOOK>(
            __funnelshift_r(prev, word, 24) & 0xFFFFu, word & 0xFFFFu, lut256);
    }
}

template <int CODEBOOK>
__device__ __forceinline__ uint32_t decode_r8_hi(uint32_t word, const int8_t* __restrict__ lut256)
{
    if constexpr (kCbWide<CODEBOOK> && state_bits<CODEBOOK>() < 24) {
        return decode_x24_i8x4<CODEBOOK>(word, lut256);
    } else if constexpr (kCbWide<CODEBOOK>) {
        return decode_2states_i8x4<CODEBOOK>(word & 0xFFFFFFu, word >> 8, lut256);
    } else {
        return decode_2states_i8x4<CODEBOOK>(__byte_perm(word, 0u, 0x4421u), word >> 16, lut256);
    }
}

template <int R_BITS, int CODEBOOK = 0>
__device__ __forceinline__ uint32_t decode_2pairs_i8x4(
    const uint32_t* __restrict__ tile_u32,
    int step0,
    const int8_t* __restrict__ lut256 = nullptr)
{
    if constexpr (R_BITS == 8) {
        // decode_r8_lo's and decode_r8_hi's windows, as one clamped funnel shift of the word and the word before
        // it: lanes of a warp take both halves, and a branch between them would run both halves' lookups.
        const int w_idx = step0 >> 2;
        const uint32_t word = tile_u32[w_idx];
        const uint32_t prev =
            (w_idx > 0) ? tile_u32[w_idx - 1] : (kCbRing<CODEBOOK> ? tile_u32[4 * 8 - 1] : 0u);
        const uint32_t x = __funnelshift_rc(prev, word, 16 + ((step0 & 2) << 3));
        if constexpr (kCbWide<CODEBOOK> && state_bits<CODEBOOK>() < 24) {
            return decode_x24_i8x4<CODEBOOK>(x, lut256);
        } else if constexpr (kCbWide<CODEBOOK>) {
            return decode_2states_i8x4<CODEBOOK>(x & 0xFFFFFFu, x >> 8, lut256);
        } else {
            return decode_2states_i8x4<CODEBOOK>((x >> 8) & 0xFFFFu, x >> 16, lut256);
        }
    } else {
        uint32_t s0, s1;
        trellis_window::pair<R_BITS, state_bits<CODEBOOK>(), kCbRing<CODEBOOK>>(tile_u32, step0, s0, s1);
        return decode_2states_i8x4<CODEBOOK>(s0, s1, lut256);
    }
}

// One 16-weight row of a 16x16 trellis tile, decoded a quarter (4 weights, one int8x4 word) at a
// time, so a caller can spread the quarters between MMAs.
//
// LeadOr: a tail-biting codebook's row 0 loaded as any row, with zeros before the tile, and the lead (the tile's last
// bits) OR-ed in from its own word. The lead's word sits at a fixed address, so its load issues beside the row's;
// selecting the row's first address between the two put a select in front of that load, which on the
// MMA-interleaved path moved the whole loop's schedule at the register cap. Any other codebook's row loads as is.
struct LeadOr {};

template <int R_BITS, int CODEBOOK>
struct RowDecoder {
    using WindowRow = trellis_window::Row<R_BITS, state_bits<CODEBOOK>(), kCbRing<CODEBOOK>>;
    WindowRow row;
    __device__ __forceinline__ RowDecoder(const uint32_t* __restrict__ tile_u32, int r_in_16) : row(tile_u32, r_in_16) {}
    __device__ __forceinline__ RowDecoder(const uint32_t* __restrict__ tile_u32, int r_in_16, LeadOr)
        : row(tile_u32, r_in_16, typename WindowRow::LeadZero{})
    {
        // Row 0's first word starts kLead bits before the tile: its low bits are the lead word's high ones.
        constexpr int kLead = WindowRow::kLead;
        static_assert(kLead < 32, "a row's lead lies in the tile's last word");
        if constexpr (kCbRing<CODEBOOK> && kLead > 0)
            row.bits[0] |= (r_in_16 == 0 ? tile_u32[4 * R_BITS - 1] : 0u) >> (32 - kLead);
    }
    template <int J>
    __device__ __forceinline__ uint32_t quarter(const int8_t* __restrict__ lut256) const
    {
        return decode_2states_i8x4<CODEBOOK>(row.template window<2 * J>(), row.template window<2 * J + 1>(), lut256);
    }
};

template <int CODEBOOK>
struct RowDecoder<8, CODEBOOK> {
    uint32_t wp, w0, w1;
    __device__ __forceinline__ RowDecoder(const uint32_t* __restrict__ tile_u32, int r_in_16)
    {
        const int wb = r_in_16 * 2;
        wp = (wb > 0) ? tile_u32[wb - 1] : (kCbRing<CODEBOOK> ? tile_u32[4 * 8 - 1] : 0u);
        w0 = tile_u32[wb];
        w1 = tile_u32[wb + 1];
    }
    __device__ __forceinline__ RowDecoder(const uint32_t* __restrict__ tile_u32, int r_in_16, LeadOr)
    {
        const int wb = r_in_16 * 2;
        wp = (wb > 0) ? tile_u32[wb - 1] : 0u;
        if constexpr (kCbRing<CODEBOOK>) wp |= (wb == 0) ? tile_u32[4 * 8 - 1] : 0u;
        w0 = tile_u32[wb];
        w1 = tile_u32[wb + 1];
    }
    template <int J>
    __device__ __forceinline__ uint32_t quarter(const int8_t* __restrict__ lut256) const
    {
        if constexpr (J == 0) return decode_r8_lo<CODEBOOK>(wp, w0, lut256);
        else if constexpr (J == 1) return decode_r8_hi<CODEBOOK>(w0, lut256);
        else if constexpr (J == 2) return decode_r8_lo<CODEBOOK>(w0, w1, lut256);
        else return decode_r8_hi<CODEBOOK>(w1, lut256);
    }
};

template <int R_BITS, int CODEBOOK = 0>
__device__ __forceinline__ uint4 decode_row16_u4(
    const uint32_t* __restrict__ tile_u32,
    int r_in_16,
    const int8_t* __restrict__ lut256 = nullptr)
{
    const RowDecoder<R_BITS, CODEBOOK> row(tile_u32, r_in_16);
    return make_uint4(
        row.template quarter<0>(lut256), row.template quarter<1>(lut256),
        row.template quarter<2>(lut256), row.template quarter<3>(lut256));
}

__device__ __forceinline__ void apply_wscale4(
    float& v0, float& v1, float& v2, float& v3, const half* __restrict__ ws_ptr)
{
    const __half2 ws_lo = *reinterpret_cast<const __half2*>(ws_ptr);
    const __half2 ws_hi = *reinterpret_cast<const __half2*>(ws_ptr + 2);
    v0 *= __low2float(ws_lo);
    v1 *= __high2float(ws_lo);
    v2 *= __low2float(ws_hi);
    v3 *= __high2float(ws_hi);
}

__device__ __forceinline__ void had128_warp_4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, bit);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, bit);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, bit);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, bit);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void cp_async_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
    if (pred) {
        *reinterpret_cast<int4*>(smem_ptr) = *reinterpret_cast<const int4*>(gmem_ptr);
    } else {
        *reinterpret_cast<int4*>(smem_ptr) = make_int4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit_g() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_g() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

}  // namespace trellis_detail

// ── Kernel 0: Bit-Exact Dequant (max_abs_err == 0 verification) ─────────────

template <int R_BITS, int CODEBOOK = 0>
__global__ void trellis_2d_l16_dequant_kernel(
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    int8_t* __restrict__ out_i8,         // [N, K]
    int N,
    int K)
{
    constexpr int kTileBytes = 16 * R_BITS;
    const int nt = N >> 4;
    const int kt = K >> 4;
    const int tile_idx = static_cast<int>(blockIdx.x);
    if (tile_idx >= nt * kt) return;

    const int n_t = tile_idx / kt;
    const int k_t = tile_idx % kt;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
        w_main + static_cast<int64_t>(tile_idx) * kTileBytes);

    // 64 threads per CTA: each thread decodes 2 pairs (4 weights)
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];
    if constexpr (CODEBOOK != 0) {
        if (tid < 64) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sGaussLut[tid + i * 64] = trellis_detail::codebook_lut<CODEBOOK>()[tid + i * 64];
            }
        }
        __syncthreads();
    }
    if (tid >= 64) return;
    const int r = tid >> 2;        // 0..15
    const int q = tid & 3;         // 0..3 (4 weights per q)
    const int step0 = r * 8 + q * 2;
    const uint32_t w4 = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
        tile_u32, step0, CODEBOOK != 0 ? sGaussLut : nullptr);
    *reinterpret_cast<uint32_t*>(
        out_i8 + static_cast<int64_t>(n_t * 16 + r) * K + k_t * 16 + q * 4) = w4;
}

// ── Kernel 1: 479 TFLOPS 128x128 Prefill (WARPS_M=2x4, sB_i8 + ldmatrix.x2, 0 spills, 1-Wave Stream-K) ──
// - TILE_M=128, TILE_N=128, TILE_K=64, STAGES=2, 256 threads (WARPS_M=2 x WARPS_N=4, WM=64, WN=32)
//     * 4 MMAs per ldmatrix.x4(A) -> 578 TFLOPS SMEM ceiling on sm_89!
//     * Double-buffered cooperative sB_i8 (40.96 KB for R=8 -> 2 CTAs/SM = 16 warps/SM for ALL R=6..10!)
//     * decode(kt+1) -> sB_i8[ns] overlapped between ks=0 and ks=1 (ONLY 1 __syncthreads()/kt!)
//     * Outer Stream-K loop state kept in __shared__ + templated DUAL_HAD -> <=124 regs, 0 spills!

// Two outputs as the 32-bit word of an out_pack2 pair, for wider stores.
template <class OutT>
__device__ __forceinline__ uint32_t out_word2(float v0, float v1)
{
    const out_vec2_t<OutT> b = out_pack2<OutT>(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&b);
}

template <int R_BITS, bool DUAL_HAD, bool STREAMK, int CODEBOOK = 0, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 2)
void trellis_2d_l16_gemm_128x128_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const float* __restrict__ a_scale,   // [M]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    float* __restrict__ partials_f32,    // [num_ctas, 128, 128] self-zeroing (used when STREAMK)
    int* __restrict__ tile_done,         // [num_ctas] self-zeroing (used when STREAMK)
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int total_work)
{
    constexpr int TILE_M = 128;
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 64;
    constexpr int STAGES = 2;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileInt4 = R_BITS;
    constexpr int A_STAGE_BYTES = TILE_M * TILE_K;          // 8192 B
    constexpr int W_STAGE_BYTES = 8 * 4 * kTileBytes;       // 512*R B
    constexpr int B_STAGE_BYTES = TILE_N * TILE_K;          // 8192 B
    constexpr int M_ITERS = 4;
    constexpr int N_ITERS = 4;
    constexpr int GROUP_M = 8;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + STAGES * A_STAGE_BYTES);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + STAGES * (A_STAGE_BYTES + W_STAGE_BYTES));
    // Keep outer Stream-K metadata in __shared__ so inner K-loop stays <= 122 regs with 0 spills!
    __shared__ int s_sk[8];  // [0]=cur, [1]=iter_end, [2]=tile_id, [3]=k_start, [4]=k_end, [5]=row0, [6]=bn, [7]=is_last
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;       // 0..1
    const int wn = warp & 3;        // 0..3
    const int g = lane >> 2;        // 0..7
    const int t = lane & 3;         // 0..3
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int k_tiles = K >> 6;

    const int dec_tile = tid >> 3;  // 0..31
    const int dec_sub = tid & 7;    // 0..7
    const int dec_ns = dec_tile >> 2;
    const int dec_ks = dec_tile & 3;
    const int dec_r0 = dec_ns * 16 + dec_sub;
    const int dec_r1 = dec_r0 + 8;
    const int dec_c0 = (dec_ks * 16) ^ ((dec_r0 & 3) << 4);
    const int dec_c1 = (dec_ks * 16) ^ ((dec_r1 & 3) << 4);

    if constexpr (STREAMK) {
        if (tid == 0) {
            const int cid = static_cast<int>(blockIdx.x);
            const int nctas = static_cast<int>(gridDim.x);
            s_sk[0] = static_cast<int>((static_cast<int64_t>(cid) * total_work) / nctas);
            s_sk[1] = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / nctas);
        }
        __syncthreads();
        if (s_sk[0] >= s_sk[1]) return;
    }

    auto load_a_ldmatrix = [&](uint32_t (&dst)[4], const int8_t* sA_cur, int mi, int ks) {
        const int lm_row = wm * 64 + mi * 16 + (lane & 15);
        const int lm_col = (ks << 5) + ((lane >> 4) << 4);
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sA_cur + lm_row * TILE_K + (lm_col ^ ((lm_row & 3) << 4))));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
            : "r"(addr));
    };

    auto load_b_ldmatrix = [&](uint32_t (&dst)[2], const int8_t* sB_cur, int ni, int ks) {
        const int bm_row = wn * 32 + ni * 8 + (lane & 7);
        const int bm_col = (ks << 5) + (((lane >> 3) & 1) << 4);
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sB_cur + bm_row * TILE_K + (bm_col ^ ((bm_row & 3) << 4))));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(dst[0]), "=r"(dst[1])
            : "r"(addr));
    };

    while (true) {
        int row0, bn, k_start, k_end;
        if constexpr (STREAMK) {
            if (s_sk[0] >= s_sk[1]) break;
            if (tid == 0) {
                const int cur = s_sk[0];
                const int tile_id = cur / k_tiles;
                const int ks0 = cur - tile_id * k_tiles;
                const int kcnt = min(k_tiles - ks0, s_sk[1] - cur);
                const int num_in_group = GROUP_M * grid_n;
                const int group_id = tile_id / num_in_group;
                const int first_m = group_id * GROUP_M;
                const int gsm = min(grid_m - first_m, GROUP_M);
                const int rem = tile_id - group_id * num_in_group;
                s_sk[2] = tile_id;
                s_sk[3] = ks0;
                s_sk[4] = ks0 + kcnt;
                s_sk[5] = (first_m + (rem % gsm)) * TILE_M;
                s_sk[6] = (rem / gsm) * TILE_N;
            }
            __syncthreads();
            k_start = s_sk[3];
            k_end = s_sk[4];
            row0 = s_sk[5];
            bn = s_sk[6];
        } else {
            const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
            const int num_in_group = GROUP_M * grid_n;
            const int group_id = lin / num_in_group;
            const int first_m = group_id * GROUP_M;
            const int gsm = min(grid_m - first_m, GROUP_M);
            const int rem = lin - group_id * num_in_group;
            row0 = (first_m + (rem % gsm)) * TILE_M;
            bn = (rem / gsm) * TILE_N;
            k_start = 0;
            k_end = k_tiles;
        }
        const int nt_base = bn >> 4;

        auto issue_stage = [&](int kt, int st) {
            int8_t* sA = sA_base + st * A_STAGE_BYTES;
            uint8_t* sW = sW_base + st * W_STAGE_BYTES;
            const int k_off = kt << 6;
            const int kt16_base = kt << 2;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 256;
                const int r = idx >> 2;
                const int c16 = (idx & 3) << 4;
                const int gr = row0 + r;
                trellis_detail::cp_async_16_pred(
                    sA + r * TILE_K + (c16 ^ ((r & 3) << 4)),
                    A + static_cast<int64_t>(gr) * K + k_off + c16,
                    gr < M);
            }
            const int gn_t = nt_base + dec_ns;
            const int gk_t = kt16_base + dec_ks;
            const uint8_t* tile_src = w_main
                + (static_cast<int64_t>(gn_t) * kt16_total + gk_t) * kTileBytes;
            if (dec_sub < kTileInt4) {
                trellis_detail::cp_async_16_pred(
                    sW + dec_tile * kTileBytes + dec_sub * 16,
                    tile_src + dec_sub * 16,
                    gn_t < nt_total);
            }
            if constexpr (kTileInt4 > 8) {
                if (dec_sub + 8 < kTileInt4) {
                    trellis_detail::cp_async_16_pred(
                        sW + dec_tile * kTileBytes + (dec_sub + 8) * 16,
                        tile_src + (dec_sub + 8) * 16,
                        gn_t < nt_total);
                }
            }
            trellis_detail::cp_async_commit_g();
        };

        issue_stage(k_start, 0);
        trellis_detail::cp_async_wait_g<0>();
        __syncthreads();
        {
            const uint32_t* tu = reinterpret_cast<const uint32_t*>(sW_base + dec_tile * kTileBytes);
            *reinterpret_cast<uint4*>(sB_base + dec_r0 * TILE_K + dec_c0) =
                trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                    tu, dec_sub, CODEBOOK != 0 ? sGaussLut : nullptr);
            *reinterpret_cast<uint4*>(sB_base + dec_r1 * TILE_K + dec_c1) =
                trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                    tu, dec_sub + 8, CODEBOOK != 0 ? sGaussLut : nullptr);
        }
        __syncthreads();

        int i_acc[M_ITERS][N_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    i_acc[mi][ni][r] = 0;

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const int cs = (kt - k_start) & 1;
            const int ns = cs ^ 1;
            if (kt + 1 < k_end) issue_stage(kt + 1, ns);

            const int8_t* sA_cur = sA_base + cs * A_STAGE_BYTES;
            const int8_t* sB_cur = sB_base + cs * B_STAGE_BYTES;
            uint32_t a_frag[2][4];
            uint32_t b_frag[N_ITERS][2];

            // --- ks = 0 ---
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) load_b_ldmatrix(b_frag[ni], sB_cur, ni, 0);
            load_a_ldmatrix(a_frag[0], sA_cur, 0, 0);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                const int ca = mi & 1;
                if (mi + 1 < M_ITERS) load_a_ldmatrix(a_frag[ca ^ 1], sA_cur, mi + 1, 0);
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    trellis_detail::mma_m16n8k32_s8(
                        i_acc[mi][ni][0], i_acc[mi][ni][1], i_acc[mi][ni][2], i_acc[mi][ni][3],
                        a_frag[ca][0], a_frag[ca][1], a_frag[ca][2], a_frag[ca][3],
                        b_frag[ni][0], b_frag[ni][1],
                        i_acc[mi][ni][0], i_acc[mi][ni][1], i_acc[mi][ni][2], i_acc[mi][ni][3]);
                }
            }

            // Overlap decode(kt+1) -> sB_base[ns] while ks=0 MMAs drain!
            if (kt + 1 < k_end) {
                trellis_detail::cp_async_wait_g<0>();
                __syncwarp();
                const uint32_t* tu = reinterpret_cast<const uint32_t*>(
                    sW_base + ns * W_STAGE_BYTES + dec_tile * kTileBytes);
                int8_t* sB_nxt = sB_base + ns * B_STAGE_BYTES;
                *reinterpret_cast<uint4*>(sB_nxt + dec_r0 * TILE_K + dec_c0) =
                    trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                        tu, dec_sub, CODEBOOK != 0 ? sGaussLut : nullptr);
                *reinterpret_cast<uint4*>(sB_nxt + dec_r1 * TILE_K + dec_c1) =
                    trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                        tu, dec_sub + 8, CODEBOOK != 0 ? sGaussLut : nullptr);
            }

            // --- ks = 1 ---
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) load_b_ldmatrix(b_frag[ni], sB_cur, ni, 1);
            load_a_ldmatrix(a_frag[0], sA_cur, 0, 1);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                const int ca = mi & 1;
                if (mi + 1 < M_ITERS) load_a_ldmatrix(a_frag[ca ^ 1], sA_cur, mi + 1, 1);
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    trellis_detail::mma_m16n8k32_s8(
                        i_acc[mi][ni][0], i_acc[mi][ni][1], i_acc[mi][ni][2], i_acc[mi][ni][3],
                        a_frag[ca][0], a_frag[ca][1], a_frag[ca][2], a_frag[ca][3],
                        b_frag[ni][0], b_frag[ni][1],
                        i_acc[mi][ni][0], i_acc[mi][ni][1], i_acc[mi][ni][2], i_acc[mi][ni][3]);
                }
            }
            __syncthreads();
        }

        // Epilogue
        float ws0[N_ITERS], ws1[N_ITERS];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
            const int col0 = bn + wn * 32 + ni * 8 + (t << 1);
            ws0[ni] = (col0 < N) ? __half2float(w_scale[col0]) : 0.0f;
            ws1[ni] = (col0 + 1 < N) ? __half2float(w_scale[col0 + 1]) : 0.0f;
        }

        const bool is_full = (!STREAMK) || (k_start == 0 && k_end == k_tiles);
        if (is_full) {
            if constexpr (!DUAL_HAD) {
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    const int gr0 = row0 + wm * 64 + mi * 16 + g;
                    const int gr1 = gr0 + 8;
                    const float as0 = (gr0 < M) ? a_scale[gr0] : 0.0f;
                    const float as1 = (gr1 < M) ? a_scale[gr1] : 0.0f;
                    #pragma unroll
                    for (int ni = 0; ni < N_ITERS; ++ni) {
                        const int col0 = bn + wn * 32 + ni * 8 + (t << 1);
                        if (col0 + 1 < N) {
                            if (gr0 < M) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr0) * N + col0) =
                                    out_pack2<OutT>(static_cast<float>(i_acc[mi][ni][0]) * (as0 * ws0[ni]),
                                                    static_cast<float>(i_acc[mi][ni][1]) * (as0 * ws1[ni]));
                            }
                            if (gr1 < M) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr1) * N + col0) =
                                    out_pack2<OutT>(static_cast<float>(i_acc[mi][ni][2]) * (as1 * ws0[ni]),
                                                    static_cast<float>(i_acc[mi][ni][3]) * (as1 * ws1[ni]));
                            }
                        }
                    }
                }
            } else {
                // Stride 132 floats (16-byte aligned, +4 bank skew/row) eliminates 4-way LDS.128 bank conflicts!
                constexpr int OUT_STRIDE = 132;
                float* sOut = reinterpret_cast<float*>(smem_raw);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (wm == half) {
                        #pragma unroll
                        for (int mi = 0; mi < M_ITERS; ++mi) {
                            const int lr0 = mi * 16 + g;
                            const int lr1 = lr0 + 8;
                            const int gr0 = row0 + half * 64 + lr0;
                            const int gr1 = gr0 + 8;
                            const float as0 = (gr0 < M) ? a_scale[gr0] : 0.0f;
                            const float as1 = (gr1 < M) ? a_scale[gr1] : 0.0f;
                            #pragma unroll
                            for (int ni = 0; ni < N_ITERS; ++ni) {
                                const int lc = wn * 32 + ni * 8 + (t << 1);
                                sOut[lr0 * OUT_STRIDE + lc]     = static_cast<float>(i_acc[mi][ni][0]) * as0;
                                sOut[lr0 * OUT_STRIDE + lc + 1] = static_cast<float>(i_acc[mi][ni][1]) * as0;
                                sOut[lr1 * OUT_STRIDE + lc]     = static_cast<float>(i_acc[mi][ni][2]) * as1;
                                sOut[lr1 * OUT_STRIDE + lc + 1] = static_cast<float>(i_acc[mi][ni][3]) * as1;
                            }
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r_it = 0; r_it < 8; ++r_it) {
                        const int lr = r_it * 8 + warp;
                        const int gr = row0 + half * 64 + lr;
                        if (gr < M) {
                            const float4 fv = *reinterpret_cast<const float4*>(sOut + lr * OUT_STRIDE + (lane << 2));
                            float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                            const int col = bn + (lane << 2);
                            if (col + 3 < N) {
                                trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                                uint2 packed;
                                packed.x = out_word2<OutT>(v0, v1);
                                packed.y = out_word2<OutT>(v2, v3);
                                *reinterpret_cast<uint2*>(C + static_cast<int64_t>(gr) * N + col) = packed;
                            }
                        }
                    }
                    if (half == 0) __syncthreads();
                }
            }
        } else if constexpr (STREAMK) {
            const int64_t w_start = static_cast<int64_t>(s_sk[2]) * k_tiles;
            const int slot = static_cast<int>(((w_start + 1) * gridDim.x - 1) / total_work);
            // All K slices share scales. Sum exact INT8 dot products before scaling.
            int* p_slot = reinterpret_cast<int*>(partials_f32) + static_cast<int64_t>(slot) * (128 * 128);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                const int lr0 = wm * 64 + mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int gr0 = row0 + lr0;
                const int gr1 = row0 + lr1;
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int lc = wn * 32 + ni * 8 + (t << 1);
                    if (gr0 < M) {
                        atomicAdd(&p_slot[lr0 * 128 + lc],     i_acc[mi][ni][0]);
                        atomicAdd(&p_slot[lr0 * 128 + lc + 1], i_acc[mi][ni][1]);
                    }
                    if (gr1 < M) {
                        atomicAdd(&p_slot[lr1 * 128 + lc],     i_acc[mi][ni][2]);
                        atomicAdd(&p_slot[lr1 * 128 + lc + 1], i_acc[mi][ni][3]);
                    }
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int kcnt = k_end - k_start;
                const int prev = atomicAdd(&tile_done[slot], kcnt);
                s_sk[7] = (prev + kcnt == k_tiles) ? 1 : 0;
            }
            __syncthreads();
            if (s_sk[7]) {
                if constexpr (!DUAL_HAD) {
                    for (int idx = tid; idx < (128 * 128) / 2; idx += 256) {
                        const int elem = idx * 2;
                        const int lr = elem >> 7;
                        const int lc = elem & 127;
                        const int gr = row0 + lr;
                        const int gc = bn + lc;
                        const int v0 = p_slot[elem];
                        const int v1 = p_slot[elem + 1];
                        p_slot[elem] = 0;
                        p_slot[elem + 1] = 0;
                        if (gr < M && gc + 1 < N) {
                            *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr) * N + gc) =
                                out_pack2<OutT>(v0 * (a_scale[gr] * __half2float(w_scale[gc])),
                                                v1 * (a_scale[gr] * __half2float(w_scale[gc + 1])));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r_it = 0; r_it < 16; ++r_it) {
                        const int lr = r_it * 8 + warp;
                        const int gr = row0 + lr;
                        int* row_p = p_slot + lr * 128 + (lane << 2);
                        const int4 fv = *reinterpret_cast<const int4*>(row_p);
                        *reinterpret_cast<int4*>(row_p) = make_int4(0, 0, 0, 0);
                        if (gr < M) {
                            // __fmul_rn keeps the product from fusing into the Hadamard's first add, as
                            // the unsplit path's round trip through shared memory does.
                            const float scale = a_scale[gr];
                            float v0 = __fmul_rn(static_cast<float>(fv.x), scale), v1 = __fmul_rn(static_cast<float>(fv.y), scale);
                            float v2 = __fmul_rn(static_cast<float>(fv.z), scale), v3 = __fmul_rn(static_cast<float>(fv.w), scale);
                            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                            const int col = bn + (lane << 2);
                            if (col + 3 < N) {
                                trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                                out_vec2_t<OutT>* dst2 = reinterpret_cast<out_vec2_t<OutT>*>(
                                    C + static_cast<int64_t>(gr) * N + col);
                                dst2[0] = out_pack2<OutT>(v0, v1);
                                dst2[1] = out_pack2<OutT>(v2, v3);
                            }
                        }
                    }
                }
                if (tid == 0) tile_done[slot] = 0;
            }
        }

        if constexpr (!STREAMK) {
            break;
        } else {
            __syncthreads();
            if (tid == 0) s_sk[0] = k_end + s_sk[2] * k_tiles;
            __syncthreads();
        }
    }
}

// ── Kernel 2: Zero-SMEM FP32-Act GEMV Decode (M=1, 16x16 tiles, 500+ GB/s) ──
// Grid: N / 16 CTAs (320..1088 CTAs = full multi-wave saturation on 128 SMs!).
// Each CTA processes 16 output rows (1 N-tile of 16x16 tiles):
//   - 8 warps = 2 output rows per warp (half-warp = 16 lanes per output row).
//   - All 8 warps share K_STEP=256 rotated sA[256] AND the SAME 16 16x16 tiles (8x L1 reuse!).

template <int R_BITS, int CODEBOOK = 0>
__global__ __launch_bounds__(256)
void trellis_2d_l16_dense_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ X,  // [1, K] raw BF16
    const uint8_t* __restrict__ w_main,   // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,     // [N]
    __nv_bfloat16* __restrict__ C,        // [1, N]
    int N,
    int K)
{
    constexpr int kTileBytes = 16 * R_BITS;
    __shared__ float sA[1024];
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;       // 0..31
    const int nt_idx = static_cast<int>(blockIdx.x);
    const int nt_total = N >> 4;
    if (nt_idx >= nt_total) return;

    const int kt16_total = K >> 4;
    const int r_in_16 = warp * 2 + (lane >> 4);  // 0..15 (16 lanes per output row)
    const int k_lane = lane & 15;                // 0..15
    const int n_idx = nt_idx * 16 + r_in_16;
    const int64_t row_tile_base = static_cast<int64_t>(nt_idx) * kt16_total;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int k_rem = K - k0;
        // All 8 warps cooperatively rotate 8 K=128 tiles = 1024 elements into sA[1024] (4x fewer barriers!)
        const int kt128 = (k0 >> 7) + warp;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (warp * 128 < k_rem) {
            const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                X + (kt128 << 7) + (lane << 2)));
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __nv_bfloat162 b1 = *(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
        }
        *reinterpret_cast<float4*>(sA + warp * 128 + (lane << 2)) = make_float4(v0, v1, v2, v3);
        __syncthreads();

        const int kt16_base = k0 >> 4;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kt16 = kt16_base + sub * 16 + k_lane;
            if (kt16 < kt16_total) {
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                    w_main + (row_tile_base + kt16) * kTileBytes);
                const uint4 row = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(
                    tile_u32, r_in_16, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t row4[4] = {row.x, row.y, row.z, row.w};
                const float* a_ptr = sA + (sub * 16 + k_lane) * 16;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t w4 = row4[q];
                    const float4 av = *reinterpret_cast<const float4*>(a_ptr + q * 4);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)), av.x, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)), av.y, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)), av.z, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)), av.w, acc);
                }
            }
        }
        __syncthreads();
    }

    // Reduce across 16 lanes (k_lane 0..15) within each half-warp
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (k_lane == 0 && n_idx < N) {
        C[n_idx] = __float2bfloat16_rn(acc * __half2float(w_scale[n_idx]));
    }
}

// Stream-K partitions work at floor(cta * work / grid). Invert that
// mapping at both tile boundaries. Each (tile, cta) intersection has
// a unique tile + cta index since both coordinates are monotone.
struct TrellisRange {
    int first, last;

    // Default decode accumulates into one zeroed tile. Invariant mode
    // gives each contributing CTA its own slot for an ordered reduction.
    template <bool Ordered>
    static __device__ __forceinline__ void publish(float* ptr, float x, float y) {
        if constexpr (Ordered) {
            *reinterpret_cast<float2*>(ptr) = make_float2(x, y);
        } else {
            atomicAdd(ptr, x);
            atomicAdd(ptr + 1, y);
        }
    }

    // CTA barriers bracket this release of partials and acquisition of prior arrivals.
    static __device__ __forceinline__ int arrive(int& counter, int count) {
        cuda::atomic_ref<int, cuda::thread_scope_device> done(counter);
        return done.fetch_add(count, cuda::memory_order_acq_rel);
    }

    static __device__ __forceinline__ TrellisRange stream(int tile, int k, int work) {
        if (work == gridDim.x) return {tile * (k + 1), tile * (k + 1) + k - 1};
        const int64_t start = static_cast<int64_t>(tile) * k;
        return {tile + int(((start + 1) * gridDim.x - 1) / work),
                tile + int(((start + k) * gridDim.x - 1) / work)};
    }

    // The arrival counter elects a reducer only. Read scaled partials in
    // K order through L2, restoring the shared workspace for the next op.
    template <bool SplitK = false, typename OutT>
    __device__ __forceinline__ void finish(
        float* data, int rows, int cols, int col_base, const half* scales,
        OutT* out, bool dual_had) const {
        const int lane = threadIdx.x & 31;
        const int col = col_base + lane * 4;
        const int stride = rows * 32;
        for (int r = threadIdx.x >> 5; r < rows; r += 8) {
            float x = 0, y = 0, z = 0, w = 0;
            if (col < cols) {
                auto* base = reinterpret_cast<float4*>(data) + r * 32 + lane;
                // The small GEMV launcher caps split-K at six. Bound its loop
                // statically while keeping arbitrary Stream-K partitions.
                const int end = SplitK ? first + 6 : last + 1;
                #pragma unroll 8
                for (int i = first; i < end; ++i) {
                    if (SplitK && i > last) break;
                    float4* ptr = base + i * stride;
                    const float4 v = __ldcg(ptr);
                    __stcg(ptr, make_float4(0, 0, 0, 0));
                    x = __fadd_rn(x, v.x);
                    y = __fadd_rn(y, v.y);
                    z = __fadd_rn(z, v.z);
                    w = __fadd_rn(w, v.w);
                }
            }
            if (dual_had) trellis_detail::had128_warp_4(x, y, z, w, lane);
            if (col < cols) {
                trellis_detail::apply_wscale4(x, y, z, w, scales + col);
                OutT* dst = out + int64_t(r) * cols + col;
                arbi::streamk::out_store2(dst, x, y);
                arbi::streamk::out_store2(dst + 2, z, w);
            }
        }
    }
};

// ── Kernel 3: Single-Launch 1-Wave Stream-K INT8 m16n8k32 Decode (M=1..16) ──
// - FUSES X_bf16 -> H_128 -> per-K128-block INT8 directly inside the kernel!
//   (Eliminates ALL 336 prep_int8_per_row launches/step AND improves quant accuracy!)
// - 3-stage cp.async for sW (ONLY 1 __syncthreads() per K-tile!)
// - ldmatrix.x4 for sA + 3-op DP4A ih4 decode
// - Fused Dual-H_128 epilogue on BOTH fast path and s_is_last path (1 launch total!)

// Its shared memory. The launch puts three CTAs on an SM, and an SM has 100 KB to share: above 4 bits a weight three
// stages of both operands no longer fit three times. The activations are made on the card, so they need one stage of
// lead; the weights are loaded, and keep two.
template <int R_BITS>
struct TrellisDecodeI8Smem {
    static constexpr int STAGES = 3;
    static constexpr int A_STAGES = (R_BITS <= 8) ? 3 : 2;
    static constexpr int A_STAGE_BYTES = 16 * 128;
    static constexpr int W_STAGE_BYTES = 8 * 8 * 16 * R_BITS;
    static constexpr int kBytes = A_STAGES * A_STAGE_BYTES + STAGES * W_STAGE_BYTES;
};

template <bool ORDERED, int R_BITS, int CODEBOOK = 0, typename OutT = __nv_bfloat16>
__global__ __launch_bounds__(256)
void trellis_2d_l16_dense_decode_i8_tc_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, K] raw BF16 (M <= 16)
    const uint8_t* __restrict__ w_main,   // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,     // [N]
    float* __restrict__ partials_f32,     // [slots, rows, 128] self-zeroing
    int* __restrict__ tile_done,          // [num_n_tiles] self-zeroing
    OutT* __restrict__ C,                 // [M, N] bf16, or fp16 (_streamk_out_store.cuh)
    int M,
    int N,
    int K,
    int num_n_tiles,
    int total_work,
    bool dual_had)
{
    using Smem = TrellisDecodeI8Smem<R_BITS>;
    constexpr int STAGES = Smem::STAGES;
    constexpr int A_STAGES = Smem::A_STAGES;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileInt4 = R_BITS;
    constexpr int W_STAGE_BYTES = Smem::W_STAGE_BYTES;
    constexpr int W_STAGE_INT4 = 64 * kTileInt4;
    constexpr int A_STAGE_BYTES = Smem::A_STAGE_BYTES;

    extern __shared__ __align__(16) char smem_dec[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_dec);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_dec + A_STAGES * A_STAGE_BYTES);
    __shared__ float sAScale[A_STAGES][16];
    __shared__ int s_is_last;
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }

    const int cid = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int iter_start = static_cast<int>((static_cast<int64_t>(cid) * total_work) / num_ctas);
    const int iter_end = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / num_ctas);
    if (iter_start >= iter_end) return;

    const int warp = tid >> 5;  // 0..7 -> 16 cols/warp -> TILE_N=128
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_k128 = K >> 7;
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;

    const int step_a = g * 8 + t * 2;
    const int step_b = (g + 8) * 8 + t * 2;

    int cur = iter_start;
    while (cur < iter_end) {
        const int n_tile = cur / n_k128;
        const int k_start = cur - n_tile * n_k128;
        const int k_cnt = min(n_k128 - k_start, iter_end - cur);
        const int k_end = k_start + k_cnt;
        const int nt_base = n_tile * 8;

        float facc0a = 0.0f, facc1a = 0.0f, facc2a = 0.0f, facc3a = 0.0f;
        float facc0b = 0.0f, facc1b = 0.0f, facc2b = 0.0f, facc3b = 0.0f;

        auto issue_w = [&](int kt, int buf) {
            uint8_t* sW = sW_base + buf * W_STAGE_BYTES;
            const int kt16_base = kt << 3;
            for (int idx = tid; idx < W_STAGE_INT4; idx += 256) {
                const int tile_local = idx / kTileInt4;
                const int vec_in_tile = idx - tile_local * kTileInt4;
                const int n_sub = tile_local >> 3;
                const int k_sub = tile_local & 7;
                const int gn_t = nt_base + n_sub;
                const uint8_t* src = w_main
                    + (static_cast<int64_t>(gn_t) * kt16_total + kt16_base + k_sub) * kTileBytes
                    + vec_in_tile * 16;
                trellis_detail::cp_async_16_pred(
                    sW + tile_local * kTileBytes + vec_in_tile * 16,
                    src,
                    gn_t < nt_total);
            }
            trellis_detail::cp_async_commit_g();
        };
        auto issue_a = [&](int kt, int buf) {
            // Fused X_bf16 -> H_128 -> per-K128-block INT8 (100% overlapped with sW cp.async!)
            int8_t* sA = sA_base + buf * A_STAGE_BYTES;
            const int k_off = kt << 7;
            for (int r = warp; r < M; r += 8) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                    X + static_cast<int64_t>(r) * K + k_off + (lane << 2)));
                const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
                const __nv_bfloat162 b1 = *(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1);
                const float2 f0 = __bfloat1622float2(b0);
                const float2 f1 = __bfloat1622float2(b1);
                float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
                trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
                const int q0 = __float2int_rn(v0 * inv);
                const int q1 = __float2int_rn(v1 * inv);
                const int q2 = __float2int_rn(v2 * inv);
                const int q3 = __float2int_rn(v3 * inv);
                const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
                const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
                const uint32_t q4 = __byte_perm(p01, p23, 0x5410u);
                const int col4 = lane << 2;
                const int col4_swiz = col4 ^ ((r & 7) << 4);
                *reinterpret_cast<uint32_t*>(sA + r * 128 + col4_swiz) = q4;
                if (lane == 0) {
                    sAScale[buf][r] = amax * (1.0f / 127.0f);
                }
            }
        };

        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (k_start + s < k_end) {
                issue_w(k_start + s, s);
                if (s < A_STAGES - 1) issue_a(k_start + s, s);
            }
        }

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const int step = kt - k_start;
            const int buf = step % STAGES;
            const int prefetch_kt = kt + STAGES - 1;
            if (prefetch_kt <= k_end) {
                trellis_detail::cp_async_wait_g<STAGES - 2>();
            } else {
                trellis_detail::cp_async_wait_g<0>();
            }
            __syncthreads();
            if (prefetch_kt < k_end) {
                issue_w(prefetch_kt, (step + STAGES - 1) % STAGES);
                if constexpr (A_STAGES == STAGES) issue_a(prefetch_kt, (step + STAGES - 1) % STAGES);
            }
            if constexpr (A_STAGES != STAGES) {
                if (kt + A_STAGES - 1 < k_end) issue_a(kt + A_STAGES - 1, (step + A_STAGES - 1) % A_STAGES);
            }

            const int a_buf = (A_STAGES == STAGES) ? buf : step % A_STAGES;
            const int8_t* sA_cur = sA_base + a_buf * A_STAGE_BYTES;
            const uint8_t* sW_cur = sW_base + buf * W_STAGE_BYTES;

            int acc0a = 0, acc1a = 0, acc2a = 0, acc3a = 0;
            int acc0b = 0, acc1b = 0, acc2b = 0, acc3b = 0;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                const int lm_row = lane & 15;
                const int lm_col = (ks << 5) + ((lane >> 4) << 4);
                const int lm_col_swiz = lm_col ^ ((lm_row & 7) << 4);
                const uint32_t a_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(sA_cur + lm_row * 128 + lm_col_swiz));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(a_addr));

                const uint32_t* t0_u32 = reinterpret_cast<const uint32_t*>(
                    sW_cur + (warp * 8 + ks * 2 + 0) * kTileBytes);
                const uint32_t* t1_u32 = reinterpret_cast<const uint32_t*>(
                    sW_cur + (warp * 8 + ks * 2 + 1) * kTileBytes);

                const uint32_t b0a = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t0_u32, step_a, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t b1a = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t1_u32, step_a, CODEBOOK != 0 ? sGaussLut : nullptr);
                trellis_detail::mma_m16n8k32_s8(acc0a, acc1a, acc2a, acc3a, a0, a1, a2, a3, b0a, b1a, acc0a, acc1a, acc2a, acc3a);

                const uint32_t b0b = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t0_u32, step_b, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t b1b = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t1_u32, step_b, CODEBOOK != 0 ? sGaussLut : nullptr);
                trellis_detail::mma_m16n8k32_s8(acc0b, acc1b, acc2b, acc3b, a0, a1, a2, a3, b0b, b1b, acc0b, acc1b, acc2b, acc3b);
            }

            const float as0 = (g < M) ? sAScale[a_buf][g] : 0.0f;
            const float as1 = (g + 8 < M) ? sAScale[a_buf][g + 8] : 0.0f;
            facc0a = fmaf(static_cast<float>(acc0a), as0, facc0a);
            facc1a = fmaf(static_cast<float>(acc1a), as0, facc1a);
            facc2a = fmaf(static_cast<float>(acc2a), as1, facc2a);
            facc3a = fmaf(static_cast<float>(acc3a), as1, facc3a);
            facc0b = fmaf(static_cast<float>(acc0b), as0, facc0b);
            facc1b = fmaf(static_cast<float>(acc1b), as0, facc1b);
            facc2b = fmaf(static_cast<float>(acc2b), as1, facc2b);
            facc3b = fmaf(static_cast<float>(acc3b), as1, facc3b);
        }
        trellis_detail::cp_async_wait_g<0>();

        const int col_base = n_tile * 128;
        const int lc0a = warp * 16 + (t << 1);
        const int lc0b = lc0a + 8;
        const int col0a = col_base + lc0a;
        const int col0b = col_base + lc0b;
        const int r0 = g;
        const int r1 = g + 8;

        if (k_start == 0 && k_end == n_k128) {
            const float ws0a = (col0a < N) ? __half2float(w_scale[col0a]) : 0.0f;
            const float ws1a = (col0a + 1 < N) ? __half2float(w_scale[col0a + 1]) : 0.0f;
            const float ws0b = (col0b < N) ? __half2float(w_scale[col0b]) : 0.0f;
            const float ws1b = (col0b + 1 < N) ? __half2float(w_scale[col0b + 1]) : 0.0f;
            if (!dual_had) {
                if (r0 < M) {
                    if (col0a + 1 < N) {
                        *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(r0) * N + col0a) =
                            out_pack2<OutT>(facc0a * ws0a, facc1a * ws1a);
                    }
                    if (col0b + 1 < N) {
                        *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(r0) * N + col0b) =
                            out_pack2<OutT>(facc0b * ws0b, facc1b * ws1b);
                    }
                }
                if (r1 < M) {
                    if (col0a + 1 < N) {
                        *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(r1) * N + col0a) =
                            out_pack2<OutT>(facc2a * ws0a, facc3a * ws1a);
                    }
                    if (col0b + 1 < N) {
                        *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(r1) * N + col0b) =
                            out_pack2<OutT>(facc2b * ws0b, facc3b * ws1b);
                    }
                }
            } else {
                __syncthreads();
                float* sOut = reinterpret_cast<float*>(smem_dec);
                if (r0 < M) {
                    sOut[r0 * 128 + lc0a]     = facc0a;
                    sOut[r0 * 128 + lc0a + 1] = facc1a;
                    sOut[r0 * 128 + lc0b]     = facc0b;
                    sOut[r0 * 128 + lc0b + 1] = facc1b;
                }
                if (r1 < M) {
                    sOut[r1 * 128 + lc0a]     = facc2a;
                    sOut[r1 * 128 + lc0a + 1] = facc3a;
                    sOut[r1 * 128 + lc0b]     = facc2b;
                    sOut[r1 * 128 + lc0b + 1] = facc3b;
                }
                __syncthreads();
                for (int r = warp; r < M; r += 8) {
                    const float4 fv = *reinterpret_cast<const float4*>(sOut + r * 128 + (lane << 2));
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                    const int gc = col_base + (lane << 2);
                    if (gc + 3 < N) {
                        trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + gc);
                        OutT* dst2 = C + static_cast<int64_t>(r) * N + gc;
                        arbi::streamk::out_store2(dst2, v0, v1);
                        arbi::streamk::out_store2(dst2 + 2, v2, v3);
                    }
                }
            }
            __syncthreads();
        } else {
            float* part = partials_f32 + static_cast<int64_t>(ORDERED ? n_tile + cid : n_tile) * M * 128;
            if (r0 < M) {
                if (col0a < N) TrellisRange::publish<ORDERED>(part + r0 * 128 + lc0a, facc0a, facc1a);
                if (col0b < N) TrellisRange::publish<ORDERED>(part + r0 * 128 + lc0b, facc0b, facc1b);
            }
            if (r1 < M) {
                if (col0a < N) TrellisRange::publish<ORDERED>(part + r1 * 128 + lc0a, facc2a, facc3a);
                if (col0b < N) TrellisRange::publish<ORDERED>(part + r1 * 128 + lc0b, facc2b, facc3b);
            }
            __syncthreads();
            if (tid == 0) {
                const int prev = TrellisRange::arrive(tile_done[n_tile], k_cnt);
                s_is_last = (prev + k_cnt == n_k128) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                const TrellisRange range = ORDERED ? TrellisRange::stream(n_tile, n_k128, total_work)
                                                   : TrellisRange{n_tile, n_tile};
                range.finish(partials_f32, M, N, col_base, w_scale, C, dual_had);
                if (tid == 0) tile_done[n_tile] = 0;
            }
            __syncthreads();
        }
        cur += k_cnt;
    }
}

// ── Kernel 3d: verify-sized prefill (up to 64 rows) ──
// The M<=16 kernel's loop (weights decoded straight into MMA fragments, K streamed over the CTAs in 128-deep steps),
// fed the 128x128 kernel's per-row int8 activations. Each decoded weight fragment serves every 16-row activation
// fragment in use (up to MT), where a 128-row tile spends most of its MMAs on padding rows. A tile cut across CTAs
// adds exact int32 partials into the slot of the CTA holding its first K step; the last arrival scales and stores
// them with the 128x128 kernel's arithmetic, so the bytes equal that kernel's for every split.
// One CTA an SM (launch_trellis_skinny), so the stages and the dual-Hadamard staging rows need not fit beside another.
// BLOCK_SCALE: the activations carry a scale per (row, 128-point block) instead of per row, as the decode kernels
// quantize them, so their prep is parallel over the blocks rather than a reduction over each row. A k step's int32
// sums are then scaled into fp32 sums, and a cut tile's partials are fp32 adds, whose order may vary.
template <int R_BITS, int MT, int STAGES_>
struct TrellisSkinnySmem {
    static constexpr int STAGES = STAGES_;
    static constexpr int A_STAGE_BYTES = MT * 16 * 128;
    static constexpr int W_STAGE_BYTES = 8 * 8 * 16 * R_BITS;
    static constexpr int OUT_STRIDE = 132;  // dual-Hadamard staging row, skewed off the banks of the row above
    static constexpr int kBytes = STAGES * (A_STAGE_BYTES + W_STAGE_BYTES) > MT * 16 * OUT_STRIDE * 4
        ? STAGES * (A_STAGE_BYTES + W_STAGE_BYTES) : MT * 16 * OUT_STRIDE * 4;
    static constexpr int kSlotInts = MT * 16 * 128;
};

template <int R_BITS, int CODEBOOK, int MT, int STAGES_, bool BLOCK_SCALE = false, typename OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 1)
void trellis_2d_l16_skinny_i8_kernel(
    const int8_t* __restrict__ A,         // [M, K] int8 (the prep_*_int8_per_row ops)
    const float* __restrict__ a_scale,    // [M], or BLOCK_SCALE: [K / 128, 16 * MT]
    const uint8_t* __restrict__ w_main,   // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,     // [N]
    int* __restrict__ partials_i32,       // [CTAs, MT*16, 128] self-zeroing
    int* __restrict__ tile_done,          // [CTAs] self-zeroing
    OutT* __restrict__ C,                 // [M, N] bf16, or fp16 (_streamk_out_store.cuh)
    int M,
    int N,
    int K,
    int total_work,
    bool dual_had)
{
    using Smem = TrellisSkinnySmem<R_BITS, MT, STAGES_>;
    constexpr int STAGES = Smem::STAGES;
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileInt4 = R_BITS;
    constexpr int W_STAGE_INT4 = 64 * kTileInt4;
    constexpr int A_STAGE_BYTES = Smem::A_STAGE_BYTES;
    constexpr int W_STAGE_BYTES = Smem::W_STAGE_BYTES;
    constexpr int OUT_STRIDE = Smem::OUT_STRIDE;

    extern __shared__ __align__(16) char smem_sk[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_sk);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_sk + STAGES * A_STAGE_BYTES);
    __shared__ int s_is_last;
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }

    const int cid = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int iter_start = static_cast<int>((static_cast<int64_t>(cid) * total_work) / num_ctas);
    const int iter_end = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / num_ctas);
    if (iter_start >= iter_end) return;

    const int warp = tid >> 5;  // 16 output columns a warp
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_k128 = K >> 7;
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int step_a = g * 8 + t * 2;
    const int step_b = (g + 8) * 8 + t * 2;
    const int mt = (M + 15) >> 4;  // activation fragments in use

    int cur = iter_start;
    while (cur < iter_end) {
        const int n_tile = cur / n_k128;
        const int k_start = cur - n_tile * n_k128;
        const int k_cnt = min(n_k128 - k_start, iter_end - cur);
        const int k_end = k_start + k_cnt;
        const int nt_base = n_tile * 8;

        int acc[MT][8];
        float accf[MT][8];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[mi][j] = 0;
                accf[mi][j] = 0.0f;
            }

        auto issue = [&](int kt, int buf) {
            uint8_t* sW = sW_base + buf * W_STAGE_BYTES;
            const int kt16_base = kt << 3;
            for (int idx = tid; idx < W_STAGE_INT4; idx += 256) {
                const int tile_local = idx / kTileInt4;
                const int vec_in_tile = idx - tile_local * kTileInt4;
                const int gn_t = nt_base + (tile_local >> 3);
                const uint8_t* src = w_main
                    + (static_cast<int64_t>(gn_t) * kt16_total + kt16_base + (tile_local & 7)) * kTileBytes
                    + vec_in_tile * 16;
                trellis_detail::cp_async_16_pred(sW + tile_local * kTileBytes + vec_in_tile * 16, src, gn_t < nt_total);
            }
            int8_t* sA = sA_base + buf * A_STAGE_BYTES;
            for (int idx = tid; idx < mt * 128; idx += 256) {
                const int r = idx >> 3;
                const int c = idx & 7;
                // Rows past M are zero-filled; their source address stays in row 0.
                trellis_detail::cp_async_16_pred(
                    sA + r * 128 + ((c << 4) ^ ((r & 7) << 4)),
                    A + static_cast<int64_t>(r < M ? r : 0) * K + (kt << 7) + (c << 4),
                    r < M);
            }
            trellis_detail::cp_async_commit_g();
        };

        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (k_start + s < k_end) issue(k_start + s, s);
        }

        #pragma unroll 1
        for (int kt = k_start; kt < k_end; ++kt) {
            const int step = kt - k_start;
            const int buf = step % STAGES;
            const int prefetch_kt = kt + STAGES - 1;
            if (prefetch_kt <= k_end) {
                trellis_detail::cp_async_wait_g<STAGES - 2>();
            } else {
                trellis_detail::cp_async_wait_g<0>();
            }
            __syncthreads();
            if (prefetch_kt < k_end) issue(prefetch_kt, (step + STAGES - 1) % STAGES);

            const int8_t* sA_cur = sA_base + buf * A_STAGE_BYTES;
            const uint8_t* sW_cur = sW_base + buf * W_STAGE_BYTES;
            // Loaded before the step's MMAs, used after them.
            float s_lo[MT], s_hi[MT];
            if constexpr (BLOCK_SCALE) {
                const float* s_step = a_scale + kt * (16 * MT);
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int r = mi * 16 + g;
                    s_lo[mi] = r < M ? __ldg(s_step + r) : 0.0f;
                    s_hi[mi] = r + 8 < M ? __ldg(s_step + r + 8) : 0.0f;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t* t0_u32 = reinterpret_cast<const uint32_t*>(sW_cur + (warp * 8 + ks * 2 + 0) * kTileBytes);
                const uint32_t* t1_u32 = reinterpret_cast<const uint32_t*>(sW_cur + (warp * 8 + ks * 2 + 1) * kTileBytes);
                // Every row fragment's ldmatrix is issued before the decode: volatile asm keeps its order, and a
                // load placed after the decode would expose its latency before each fragment's MMAs.
                const int lm_col = (ks << 5) + ((lane >> 4) << 4);
                uint32_t af[MT][4];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    if (mi < mt) {
                        const int lm_row = mi * 16 + (lane & 15);
                        const uint32_t a_addr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(sA_cur + lm_row * 128 + (lm_col ^ ((lm_row & 7) << 4))));
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3])
                            : "r"(a_addr));
                    }
                }
                const uint32_t b0a = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t0_u32, step_a, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t b1a = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t1_u32, step_a, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t b0b = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t0_u32, step_b, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t b1b = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    t1_u32, step_b, CODEBOOK != 0 ? sGaussLut : nullptr);
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    if (mi < mt) {
                        trellis_detail::mma_m16n8k32_s8(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                            af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0a, b1a, acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3]);
                        trellis_detail::mma_m16n8k32_s8(acc[mi][4], acc[mi][5], acc[mi][6], acc[mi][7],
                            af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0b, b1b, acc[mi][4], acc[mi][5], acc[mi][6], acc[mi][7]);
                    }
                }
            }
            if constexpr (BLOCK_SCALE) {
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        accf[mi][h * 4 + 0] = fmaf(static_cast<float>(acc[mi][h * 4 + 0]), s_lo[mi], accf[mi][h * 4 + 0]);
                        accf[mi][h * 4 + 1] = fmaf(static_cast<float>(acc[mi][h * 4 + 1]), s_lo[mi], accf[mi][h * 4 + 1]);
                        accf[mi][h * 4 + 2] = fmaf(static_cast<float>(acc[mi][h * 4 + 2]), s_hi[mi], accf[mi][h * 4 + 2]);
                        accf[mi][h * 4 + 3] = fmaf(static_cast<float>(acc[mi][h * 4 + 3]), s_hi[mi], accf[mi][h * 4 + 3]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[mi][j] = 0;
                }
            }
        }
        trellis_detail::cp_async_wait_g<0>();
        // The per-row form's whole-tile and partial sums, scaled by the row's scale (1 once BLOCK_SCALE applied them).
        auto row_sum = [&](int mi, int j, float as) -> float {
            if constexpr (BLOCK_SCALE) return accf[mi][j];
            else return static_cast<float>(acc[mi][j]) * as;
        };

        const int col_base = n_tile * 128;
        const int lc0 = warp * 16 + (t << 1);
        if (k_start == 0 && k_end == n_k128) {
            __syncthreads();
            if (!dual_had) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = col_base + lc0 + h * 8;
                    if (col + 1 >= N) continue;
                    const float ws0 = __half2float(w_scale[col]);
                    const float ws1 = __half2float(w_scale[col + 1]);
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        const int gr0 = mi * 16 + g;
                        const int gr1 = gr0 + 8;
                        if (gr0 < M) {
                            if constexpr (BLOCK_SCALE) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr0) * N + col) =
                                    out_pack2<OutT>(accf[mi][h * 4 + 0] * ws0, accf[mi][h * 4 + 1] * ws1);
                            } else {
                                const float as0 = a_scale[gr0];
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr0) * N + col) =
                                    out_pack2<OutT>(static_cast<float>(acc[mi][h * 4 + 0]) * (as0 * ws0),
                                                    static_cast<float>(acc[mi][h * 4 + 1]) * (as0 * ws1));
                            }
                        }
                        if (gr1 < M) {
                            if constexpr (BLOCK_SCALE) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr1) * N + col) =
                                    out_pack2<OutT>(accf[mi][h * 4 + 2] * ws0, accf[mi][h * 4 + 3] * ws1);
                            } else {
                                const float as1 = a_scale[gr1];
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(gr1) * N + col) =
                                    out_pack2<OutT>(static_cast<float>(acc[mi][h * 4 + 2]) * (as1 * ws0),
                                                    static_cast<float>(acc[mi][h * 4 + 3]) * (as1 * ws1));
                            }
                        }
                    }
                }
            } else {
                float* sOut = reinterpret_cast<float*>(smem_sk);
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int lr0 = mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    const float as0 = (!BLOCK_SCALE && lr0 < M) ? a_scale[lr0] : 0.0f;
                    const float as1 = (!BLOCK_SCALE && lr1 < M) ? a_scale[lr1] : 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int lc = lc0 + h * 8;
                        sOut[lr0 * OUT_STRIDE + lc]     = row_sum(mi, h * 4 + 0, as0);
                        sOut[lr0 * OUT_STRIDE + lc + 1] = row_sum(mi, h * 4 + 1, as0);
                        sOut[lr1 * OUT_STRIDE + lc]     = row_sum(mi, h * 4 + 2, as1);
                        sOut[lr1 * OUT_STRIDE + lc + 1] = row_sum(mi, h * 4 + 3, as1);
                    }
                }
                __syncthreads();
                for (int r = warp; r < M; r += 8) {
                    const float4 fv = *reinterpret_cast<const float4*>(sOut + r * OUT_STRIDE + (lane << 2));
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                    const int col = col_base + (lane << 2);
                    if (col + 3 < N) {
                        trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                        arbi::streamk::out_store4(C + static_cast<int64_t>(r) * N + col, v0, v1, v2, v3);
                    }
                }
            }
        } else {
            const int slot = static_cast<int>(((static_cast<int64_t>(n_tile) * n_k128 + 1) * num_ctas - 1) / total_work);
            int* p_slot = partials_i32 + static_cast<int64_t>(slot) * Smem::kSlotInts;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lc = lc0 + h * 8;
                    if constexpr (BLOCK_SCALE) {
                        float* f_slot = reinterpret_cast<float*>(p_slot);
                        if (lr0 < M) {
                            atomicAdd(&f_slot[lr0 * 128 + lc],     accf[mi][h * 4 + 0]);
                            atomicAdd(&f_slot[lr0 * 128 + lc + 1], accf[mi][h * 4 + 1]);
                        }
                        if (lr1 < M) {
                            atomicAdd(&f_slot[lr1 * 128 + lc],     accf[mi][h * 4 + 2]);
                            atomicAdd(&f_slot[lr1 * 128 + lc + 1], accf[mi][h * 4 + 3]);
                        }
                    } else {
                        if (lr0 < M) {
                            atomicAdd(&p_slot[lr0 * 128 + lc],     acc[mi][h * 4 + 0]);
                            atomicAdd(&p_slot[lr0 * 128 + lc + 1], acc[mi][h * 4 + 1]);
                        }
                        if (lr1 < M) {
                            atomicAdd(&p_slot[lr1 * 128 + lc],     acc[mi][h * 4 + 2]);
                            atomicAdd(&p_slot[lr1 * 128 + lc + 1], acc[mi][h * 4 + 3]);
                        }
                    }
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int prev = atomicAdd(&tile_done[slot], k_cnt);
                s_is_last = (prev + k_cnt == n_k128) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                __threadfence();
                if (!dual_had) {
                    for (int idx = tid; idx < M * 64; idx += 256) {
                        const int elem = idx * 2;
                        const int lr = elem >> 7;
                        const int gc = col_base + (elem & 127);
                        const int2 v = __ldcg(reinterpret_cast<const int2*>(p_slot + elem));
                        __stcg(reinterpret_cast<int2*>(p_slot + elem), make_int2(0, 0));
                        if (gc + 1 < N) {
                            if constexpr (BLOCK_SCALE) {
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(lr) * N + gc) =
                                    out_pack2<OutT>(__int_as_float(v.x) * __half2float(w_scale[gc]),
                                                    __int_as_float(v.y) * __half2float(w_scale[gc + 1]));
                            } else {
                                const float as = a_scale[lr];
                                *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(lr) * N + gc) =
                                    out_pack2<OutT>(static_cast<float>(v.x) * (as * __half2float(w_scale[gc])),
                                                    static_cast<float>(v.y) * (as * __half2float(w_scale[gc + 1])));
                            }
                        }
                    }
                } else {
                    for (int r = warp; r < M; r += 8) {
                        int4* row_p = reinterpret_cast<int4*>(p_slot + r * 128) + lane;
                        const int4 v = __ldcg(row_p);
                        __stcg(row_p, make_int4(0, 0, 0, 0));
                        // __fmul_rn keeps the product from fusing into the Hadamard's first add, as the whole
                        // tile's round trip through shared memory does.
                        float v0, v1, v2, v3;
                        if constexpr (BLOCK_SCALE) {
                            v0 = __int_as_float(v.x); v1 = __int_as_float(v.y);
                            v2 = __int_as_float(v.z); v3 = __int_as_float(v.w);
                        } else {
                            const float as = a_scale[r];
                            v0 = __fmul_rn(static_cast<float>(v.x), as); v1 = __fmul_rn(static_cast<float>(v.y), as);
                            v2 = __fmul_rn(static_cast<float>(v.z), as); v3 = __fmul_rn(static_cast<float>(v.w), as);
                        }
                        trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                        const int col = col_base + (lane << 2);
                        if (col + 3 < N) {
                            trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                            arbi::streamk::out_store4(C + static_cast<int64_t>(r) * N + col, v0, v1, v2, v3);
                        }
                    }
                }
                if (tid == 0) tile_done[slot] = 0;
            }
        }
        // The next segment's first loads land in the stages (or staging rows) just read.
        __syncthreads();
        cur += k_cnt;
    }
}

// ── Kernel 3b: Cold-HBM 915 GB/s LDG.CS.128 + __dp4a Warp-GEMV (M=1..4, R=6..10) ──
// Grid: (N / 128, split_k), Block: 256 threads (8 warps, 16 N-rows/warp -> 128 N-cols/CTA)
// R=8 uses 0 B weight SMEM (~0.8-2.8 KB total SMEM/CTA -> 5-6 CTAs/SM = 915 GB/s on RTX 4090);
// R in {6,7,9,10} stages 8 tiles/warp in 6-10 KB SMEM via coalesced LDG.CS.128 (4-5 CTAs/SM).
template <bool ORDERED, int M_FIXED, bool DUAL_HAD, int CODEBOOK = 0, int R_BITS = 8, typename OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, (R_BITS == 8) ? ((M_FIXED == 1) ? 6 : ((M_FIXED <= 4) ? 5 : 4)) : 4)
void trellis_r8_cold_gemv_dp4a_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M_act, K] raw BF16
    const uint8_t* __restrict__ w_main,    // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,      // [N]
    float* __restrict__ partials_f32,      // [slots, rows, 128] self-zeroing
    int* __restrict__ tile_done,           // [N/128] self-zeroing
    OutT* __restrict__ C,                  // [M_act, N] bf16, or fp16 (_streamk_out_store.cuh)
    int N,
    int K,
    int split_k,
    int m_act = M_FIXED)
{
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileU32 = 4 * R_BITS;
    constexpr int kWarpVecs = 8 * R_BITS;
    alignas(16) __shared__ uint32_t sA[2][M_FIXED][32];
    alignas(16) __shared__ float sOut[M_FIXED][128];
    alignas(16) __shared__ uint4 sW_gen[8][(R_BITS == 8) ? 1 : kWarpVecs];
    __shared__ float sAScale[2][M_FIXED];
    __shared__ int s_is_last;
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int n_tile = static_cast<int>(blockIdx.x);
    const int sk_id = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t_sub = lane >> 3;   // 0..3 -> 4 K=16 tiles in parallel
    const int p_row = lane & 7;    // 0..7 -> 2 N-rows (2*p_row, 2*p_row+1)

    const int n_k128 = K >> 7;
    const int kt_start = (sk_id * n_k128) / split_k;
    const int kt_end = ((sk_id + 1) * n_k128) / split_k;
    if (kt_start >= kt_end) return;

    const int kt16_total = K >> 4;
    const int n_t = n_tile * 8 + warp;
    const int64_t row_tile_base = static_cast<int64_t>(n_t) * kt16_total;

    float facc0[M_FIXED], facc1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        facc0[m] = 0.0f;
        facc1[m] = 0.0f;
    }

    int buf = 0;
    #pragma unroll 1
    for (int kt = kt_start; kt < kt_end; ++kt) {
        // Issue BOTH 512-byte streaming LDG.CS.128 weight loads BEFORE H_128 + syncthreads
        // so HBM latency overlaps with X -> H_128 -> int8 quantization and weights don't evict
        // activations / partials / KV-cache from L2.
        const int kt16 = kt << 3;
        const uint4* w_ptr0 = reinterpret_cast<const uint4*>(
            w_main + (row_tile_base + kt16) * kTileBytes);
        uint4 raw_w0, raw_w1, raw_w2;
        if constexpr (R_BITS == 8) {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(raw_w0.x), "=r"(raw_w0.y), "=r"(raw_w0.z), "=r"(raw_w0.w)
                         : "l"(w_ptr0 + lane));
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(raw_w1.x), "=r"(raw_w1.y), "=r"(raw_w1.z), "=r"(raw_w1.w)
                         : "l"(w_ptr0 + lane + 32));
        } else {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(raw_w0.x), "=r"(raw_w0.y), "=r"(raw_w0.z), "=r"(raw_w0.w)
                         : "l"(w_ptr0 + lane));
            if (lane + 32 < kWarpVecs) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(raw_w1.x), "=r"(raw_w1.y), "=r"(raw_w1.z), "=r"(raw_w1.w)
                             : "l"(w_ptr0 + lane + 32));
            }
            if constexpr (kWarpVecs > 64) {
                if (lane + 64 < kWarpVecs) {
                    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(raw_w2.x), "=r"(raw_w2.y), "=r"(raw_w2.z), "=r"(raw_w2.w)
                                 : "l"(w_ptr0 + lane + 64));
                }
            }
        }

        if (warp < m_act) {
            const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                X + static_cast<int64_t>(warp) * K + (kt << 7) + (lane << 2)));
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __nv_bfloat162 b1 = *(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
            const uint32_t p01 = __byte_perm(
                static_cast<uint32_t>(__float2int_rn(v0 * inv)),
                static_cast<uint32_t>(__float2int_rn(v1 * inv)), 0x0040u);
            const uint32_t p23 = __byte_perm(
                static_cast<uint32_t>(__float2int_rn(v2 * inv)),
                static_cast<uint32_t>(__float2int_rn(v3 * inv)), 0x0040u);
            sA[buf][warp][lane] = __byte_perm(p01, p23, 0x5410u);
            if (lane == 0) {
                sAScale[buf][warp] = amax * (1.0f / 127.0f);
            }
        }
        if constexpr (R_BITS != 8) {
            sW_gen[warp][lane] = raw_w0;
            if (lane + 32 < kWarpVecs) sW_gen[warp][lane + 32] = raw_w1;
            if constexpr (kWarpVecs > 64) {
                if (lane + 64 < kWarpVecs) sW_gen[warp][lane + 64] = raw_w2;
            }
        }
        __syncthreads();

        int iacc0[M_FIXED], iacc1[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            iacc0[m] = 0;
            iacc1[m] = 0;
        }

        if constexpr (R_BITS == 8) {
            // Half 0 (K = 0..63)
            {
                const int8_t* lut_p = CODEBOOK != 0 ? sGaussLut : nullptr;
                const uint32_t prev_raw = __shfl_up_sync(0xFFFFFFFFu, raw_w0.w, 1);
                // Row pair 0's predecessor is the word before the tile: zero, or with a tail-biting codebook the tile's
                // last word, which lane p_row 7 of the same tile holds.
                uint32_t wp;
                if constexpr (trellis_detail::kCbRing<CODEBOOK>) {
                    const uint32_t last_raw = __shfl_sync(0xFFFFFFFFu, raw_w0.w, lane | 7);
                    wp = (p_row > 0) ? prev_raw : last_raw;
                } else {
                    wp = (p_row > 0) ? prev_raw : 0u;
                }
                const uint32_t q00 = trellis_detail::decode_r8_lo<CODEBOOK>(wp, raw_w0.x, lut_p);
                const uint32_t q01 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w0.x, lut_p);
                const uint32_t q02 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w0.x, raw_w0.y, lut_p);
                const uint32_t q03 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w0.y, lut_p);
                const uint32_t q10 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w0.y, raw_w0.z, lut_p);
                const uint32_t q11 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w0.z, lut_p);
                const uint32_t q12 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w0.z, raw_w0.w, lut_p);
                const uint32_t q13 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w0.w, lut_p);
                const int a_off = t_sub * 4;
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint32_t a0 = sA[buf][m][a_off + 0];
                    const uint32_t a1 = sA[buf][m][a_off + 1];
                    const uint32_t a2 = sA[buf][m][a_off + 2];
                    const uint32_t a3 = sA[buf][m][a_off + 3];
                    iacc0[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q00), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q01), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q02), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q03), iacc0[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q10), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q11), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q12), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q13), iacc1[m]);
                }
            }
            // Half 1 (K = 64..127)
            {
                const int8_t* lut_p = CODEBOOK != 0 ? sGaussLut : nullptr;
                const uint32_t prev_raw = __shfl_up_sync(0xFFFFFFFFu, raw_w1.w, 1);
                // Row pair 0's predecessor is the word before the tile: zero, or with a tail-biting codebook the tile's
                // last word, which lane p_row 7 of the same tile holds.
                uint32_t wp;
                if constexpr (trellis_detail::kCbRing<CODEBOOK>) {
                    const uint32_t last_raw = __shfl_sync(0xFFFFFFFFu, raw_w1.w, lane | 7);
                    wp = (p_row > 0) ? prev_raw : last_raw;
                } else {
                    wp = (p_row > 0) ? prev_raw : 0u;
                }
                const uint32_t q00 = trellis_detail::decode_r8_lo<CODEBOOK>(wp, raw_w1.x, lut_p);
                const uint32_t q01 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w1.x, lut_p);
                const uint32_t q02 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w1.x, raw_w1.y, lut_p);
                const uint32_t q03 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w1.y, lut_p);
                const uint32_t q10 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w1.y, raw_w1.z, lut_p);
                const uint32_t q11 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w1.z, lut_p);
                const uint32_t q12 = trellis_detail::decode_r8_lo<CODEBOOK>(raw_w1.z, raw_w1.w, lut_p);
                const uint32_t q13 = trellis_detail::decode_r8_hi<CODEBOOK>(raw_w1.w, lut_p);
                const int a_off = 16 + t_sub * 4;
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint32_t a0 = sA[buf][m][a_off + 0];
                    const uint32_t a1 = sA[buf][m][a_off + 1];
                    const uint32_t a2 = sA[buf][m][a_off + 2];
                    const uint32_t a3 = sA[buf][m][a_off + 3];
                    iacc0[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q00), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q01), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q02), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q03), iacc0[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q10), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q11), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q12), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q13), iacc1[m]);
                }
            }
        } else {
            const int8_t* lut_p = CODEBOOK != 0 ? sGaussLut : nullptr;
            const uint32_t* w_base_u32 = reinterpret_cast<const uint32_t*>(sW_gen[warp]);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t* tile_u32 = w_base_u32 + (half * 4 + t_sub) * kTileU32;
                const uint4 w0 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row + 0, lut_p);
                const uint4 w1 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row + 1, lut_p);
                const uint32_t q00 = w0.x, q01 = w0.y, q02 = w0.z, q03 = w0.w;
                const uint32_t q10 = w1.x, q11 = w1.y, q12 = w1.z, q13 = w1.w;
                const int a_off = half * 16 + t_sub * 4;
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint32_t a0 = sA[buf][m][a_off + 0];
                    const uint32_t a1 = sA[buf][m][a_off + 1];
                    const uint32_t a2 = sA[buf][m][a_off + 2];
                    const uint32_t a3 = sA[buf][m][a_off + 3];
                    iacc0[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q00), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q01), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q02), iacc0[m]);
                    iacc0[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q03), iacc0[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a0), static_cast<int>(q10), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a1), static_cast<int>(q11), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a2), static_cast<int>(q12), iacc1[m]);
                    iacc1[m] = __dp4a(static_cast<int>(a3), static_cast<int>(q13), iacc1[m]);
                }
            }
            __syncwarp();
        }
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const float sc = sAScale[buf][m];
            facc0[m] = fmaf(static_cast<float>(iacc0[m]), sc, facc0[m]);
            facc1[m] = fmaf(static_cast<float>(iacc1[m]), sc, facc1[m]);
        }
        buf ^= 1;
    }

    // 2-step warp reduction across 4 t_sub groups (stride 16, 8)
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 16);
        facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 8);
        facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 16);
        facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 8);
    }

    const int col_base = n_tile * 128;
    const int lc0 = warp * 16 + p_row * 2;
    const int gc0 = col_base + lc0;

    if (split_k == 1) {
        if constexpr (!DUAL_HAD) {
            if (t_sub == 0) {
                const float ws0 = __half2float(w_scale[gc0]);
                const float ws1 = __half2float(w_scale[gc0 + 1]);
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m < m_act) {
                        *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(m) * N + gc0) =
                            out_pack2<OutT>(facc0[m] * ws0, facc1[m] * ws1);
                    }
                }
            }
        } else {
            if (t_sub == 0) {
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m < m_act) {
                        sOut[m][lc0] = facc0[m];
                        sOut[m][lc0 + 1] = facc1[m];
                    }
                }
            }
            __syncthreads();
            if (warp < m_act) {
                const float4 fv = *reinterpret_cast<const float4*>(&sOut[warp][lane << 2]);
                float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                const int col = col_base + (lane << 2);
                trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                OutT* dst2 = C + static_cast<int64_t>(warp) * N + col;
                arbi::streamk::out_store2(dst2, v0, v1);
                arbi::streamk::out_store2(dst2 + 2, v2, v3);
            }
        }
    } else {
        if (t_sub == 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m < m_act) {
                    float* part = partials_f32 + static_cast<int64_t>(ORDERED ? n_tile * split_k + sk_id : n_tile) * m_act * 128;
                    TrellisRange::publish<ORDERED>(part + m * 128 + lc0, facc0[m], facc1[m]);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int prev = TrellisRange::arrive(tile_done[n_tile], 1);
            s_is_last = (prev + 1 == split_k) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const TrellisRange range = ORDERED
                ? TrellisRange{n_tile * split_k, (n_tile + 1) * split_k - 1}
                : TrellisRange{n_tile, n_tile};
            range.finish<true>(partials_f32, m_act, N, col_base, w_scale, C, DUAL_HAD);
            if (tid == 0) tile_done[n_tile] = 0;
        }
    }
}

// ── Kernel 3c: 1-Wave Stream-K GEMV (M=5..8) ─────
// One wave of CTAs (the launcher picks how many a SM) walks equal contiguous shares of the
// (tile, k step) units, so no shape has a wave tail; each step the 8 warps quantize X[0..m_act-1]
// side by side.
template <bool ORDERED, bool DUAL_HAD, int CODEBOOK = 0, int R_BITS = 8, typename OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, (R_BITS == 8) ? 4 : 3)
void trellis_r8_cold_gemv_streamk_m8_kernel(
    const __nv_bfloat16* __restrict__ X,   // [m_act, K] raw BF16
    const uint8_t* __restrict__ w_main,    // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,      // [N]
    float* __restrict__ partials_f32,      // [slots, rows, 128] self-zeroing
    int* __restrict__ tile_done,           // [N/128] self-zeroing
    OutT* __restrict__ C,                  // [m_act, N] bf16, or fp16 (_streamk_out_store.cuh)
    int N,
    int K,
    int total_work,
    int m_act)
{
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kTileU32 = 4 * R_BITS;
    constexpr int kWarpVecs = 8 * R_BITS;
    alignas(16) __shared__ uint32_t sA[2][8][32];
    alignas(16) __shared__ float sOut[8][128];
    alignas(16) __shared__ uint4 sW_gen[8][(R_BITS == 8) ? 1 : kWarpVecs];
    __shared__ float sAScale[2][8];
    __shared__ int s_is_last;
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int cid = static_cast<int>(blockIdx.x);
    const int nctas = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t_sub = lane >> 3;
    const int p_row = lane & 7;
    const int n_k128 = K >> 7;
    const int kt16_total = K >> 4;

    int cur = static_cast<int>((static_cast<int64_t>(cid) * total_work) / nctas);
    const int iter_end = static_cast<int>((static_cast<int64_t>(cid + 1) * total_work) / nctas);

    int buf = 0;
    while (cur < iter_end) {
        const int n_tile = cur / n_k128;
        const int kt_start = cur - n_tile * n_k128;
        const int k_cnt = min(n_k128 - kt_start, iter_end - cur);
        const int kt_end = kt_start + k_cnt;

        const int64_t row_tile_base = static_cast<int64_t>(n_tile * 8 + warp) * kt16_total;
        float facc0[8] = {}, facc1[8] = {};

        #pragma unroll 1
        for (int kt = kt_start; kt < kt_end; ++kt) {
            const uint4* w_ptr0 = reinterpret_cast<const uint4*>(
                w_main + (row_tile_base + (kt << 3)) * kTileBytes);
            uint4 raw_w0, raw_w1, raw_w2;
            if constexpr (R_BITS == 8) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(raw_w0.x), "=r"(raw_w0.y), "=r"(raw_w0.z), "=r"(raw_w0.w)
                             : "l"(w_ptr0 + lane));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(raw_w1.x), "=r"(raw_w1.y), "=r"(raw_w1.z), "=r"(raw_w1.w)
                             : "l"(w_ptr0 + lane + 32));
            } else {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(raw_w0.x), "=r"(raw_w0.y), "=r"(raw_w0.z), "=r"(raw_w0.w)
                             : "l"(w_ptr0 + lane));
                if (lane + 32 < kWarpVecs) {
                    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(raw_w1.x), "=r"(raw_w1.y), "=r"(raw_w1.z), "=r"(raw_w1.w)
                                 : "l"(w_ptr0 + lane + 32));
                }
                if constexpr (kWarpVecs > 64) {
                    if (lane + 64 < kWarpVecs) {
                        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(raw_w2.x), "=r"(raw_w2.y), "=r"(raw_w2.z), "=r"(raw_w2.w)
                                     : "l"(w_ptr0 + lane + 64));
                    }
                }
            }

            if (warp < m_act) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                    X + static_cast<int64_t>(warp) * K + (kt << 7) + (lane << 2)));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                const float2 f1 = __bfloat1622float2(*(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1));
                float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
                trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
                const uint32_t p01 = __byte_perm(
                    static_cast<uint32_t>(__float2int_rn(v0 * inv)),
                    static_cast<uint32_t>(__float2int_rn(v1 * inv)), 0x0040u);
                const uint32_t p23 = __byte_perm(
                    static_cast<uint32_t>(__float2int_rn(v2 * inv)),
                    static_cast<uint32_t>(__float2int_rn(v3 * inv)), 0x0040u);
                sA[buf][warp][lane] = __byte_perm(p01, p23, 0x5410u);
                if (lane == 0) sAScale[buf][warp] = amax * (1.0f / 127.0f);
            }
            if constexpr (R_BITS != 8) {
                sW_gen[warp][lane] = raw_w0;
                if (lane + 32 < kWarpVecs) sW_gen[warp][lane + 32] = raw_w1;
                if constexpr (kWarpVecs > 64) {
                    if (lane + 64 < kWarpVecs) sW_gen[warp][lane + 64] = raw_w2;
                }
            }
            __syncthreads();

            if constexpr (R_BITS == 8) {
                auto run_half = [&](const uint4& rw, int a_base) {
                    const int8_t* lut_p = CODEBOOK != 0 ? sGaussLut : nullptr;
                    const uint32_t prev_raw = __shfl_up_sync(0xFFFFFFFFu, rw.w, 1);
                    // Row pair 0's predecessor is the word before the tile: zero, or with a tail-biting codebook the tile's
                    // last word, which lane p_row 7 of the same tile holds.
                    uint32_t wp;
                    if constexpr (trellis_detail::kCbRing<CODEBOOK>) {
                        const uint32_t last_raw = __shfl_sync(0xFFFFFFFFu, rw.w, lane | 7);
                        wp = (p_row > 0) ? prev_raw : last_raw;
                    } else {
                        wp = (p_row > 0) ? prev_raw : 0u;
                    }
                    const int q00 = static_cast<int>(trellis_detail::decode_r8_lo<CODEBOOK>(wp, rw.x, lut_p));
                    const int q01 = static_cast<int>(trellis_detail::decode_r8_hi<CODEBOOK>(rw.x, lut_p));
                    const int q02 = static_cast<int>(trellis_detail::decode_r8_lo<CODEBOOK>(rw.x, rw.y, lut_p));
                    const int q03 = static_cast<int>(trellis_detail::decode_r8_hi<CODEBOOK>(rw.y, lut_p));
                    const int q10 = static_cast<int>(trellis_detail::decode_r8_lo<CODEBOOK>(rw.y, rw.z, lut_p));
                    const int q11 = static_cast<int>(trellis_detail::decode_r8_hi<CODEBOOK>(rw.z, lut_p));
                    const int q12 = static_cast<int>(trellis_detail::decode_r8_lo<CODEBOOK>(rw.z, rw.w, lut_p));
                    const int q13 = static_cast<int>(trellis_detail::decode_r8_hi<CODEBOOK>(rw.w, lut_p));
                    const int a_off = a_base + t_sub * 4;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint4 av = *reinterpret_cast<const uint4*>(&sA[buf][m][a_off]);
                        int i0 = __dp4a(static_cast<int>(av.x), q00, 0);
                        i0 = __dp4a(static_cast<int>(av.y), q01, i0);
                        i0 = __dp4a(static_cast<int>(av.z), q02, i0);
                        i0 = __dp4a(static_cast<int>(av.w), q03, i0);
                        int i1 = __dp4a(static_cast<int>(av.x), q10, 0);
                        i1 = __dp4a(static_cast<int>(av.y), q11, i1);
                        i1 = __dp4a(static_cast<int>(av.z), q12, i1);
                        i1 = __dp4a(static_cast<int>(av.w), q13, i1);
                        const float sc = sAScale[buf][m];
                        facc0[m] = fmaf(static_cast<float>(i0), sc, facc0[m]);
                        facc1[m] = fmaf(static_cast<float>(i1), sc, facc1[m]);
                    }
                };
                run_half(raw_w0, 0);
                run_half(raw_w1, 16);
            } else {
                const int8_t* lut_p = CODEBOOK != 0 ? sGaussLut : nullptr;
                const uint32_t* w_base_u32 = reinterpret_cast<const uint32_t*>(sW_gen[warp]);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t* tile_u32 = w_base_u32 + (half * 4 + t_sub) * kTileU32;
                    const uint4 w0 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row + 0, lut_p);
                    const uint4 w1 = trellis_detail::decode_row16_u4<R_BITS, CODEBOOK>(tile_u32, 2 * p_row + 1, lut_p);
                    const int q00 = static_cast<int>(w0.x), q01 = static_cast<int>(w0.y), q02 = static_cast<int>(w0.z), q03 = static_cast<int>(w0.w);
                    const int q10 = static_cast<int>(w1.x), q11 = static_cast<int>(w1.y), q12 = static_cast<int>(w1.z), q13 = static_cast<int>(w1.w);
                    const int a_off = half * 16 + t_sub * 4;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint4 av = *reinterpret_cast<const uint4*>(&sA[buf][m][a_off]);
                        int i0 = __dp4a(static_cast<int>(av.x), q00, 0);
                        i0 = __dp4a(static_cast<int>(av.y), q01, i0);
                        i0 = __dp4a(static_cast<int>(av.z), q02, i0);
                        i0 = __dp4a(static_cast<int>(av.w), q03, i0);
                        int i1 = __dp4a(static_cast<int>(av.x), q10, 0);
                        i1 = __dp4a(static_cast<int>(av.y), q11, i1);
                        i1 = __dp4a(static_cast<int>(av.z), q12, i1);
                        i1 = __dp4a(static_cast<int>(av.w), q13, i1);
                        const float sc = sAScale[buf][m];
                        facc0[m] = fmaf(static_cast<float>(i0), sc, facc0[m]);
                        facc1[m] = fmaf(static_cast<float>(i1), sc, facc1[m]);
                    }
                }
                __syncwarp();
            }
            buf ^= 1;
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 16);
            facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 8);
            facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 16);
            facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 8);
        }

        const int col_base = n_tile * 128;
        const int lc0 = warp * 16 + p_row * 2;
        const int gc0 = col_base + lc0;
        if (kt_start == 0 && kt_end == n_k128) {
            if constexpr (!DUAL_HAD) {
                if (t_sub == 0) {
                    const float ws0 = __half2float(w_scale[gc0]);
                    const float ws1 = __half2float(w_scale[gc0 + 1]);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_act) {
                            *reinterpret_cast<out_vec2_t<OutT>*>(C + static_cast<int64_t>(m) * N + gc0) =
                                out_pack2<OutT>(facc0[m] * ws0, facc1[m] * ws1);
                        }
                    }
                }
            } else {
                if (t_sub == 0) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_act) {
                            sOut[m][lc0] = facc0[m];
                            sOut[m][lc0 + 1] = facc1[m];
                        }
                    }
                }
                __syncthreads();
                if (warp < m_act) {
                    const float4 fv = *reinterpret_cast<const float4*>(&sOut[warp][lane << 2]);
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
                    const int col = col_base + (lane << 2);
                    trellis_detail::apply_wscale4(v0, v1, v2, v3, w_scale + col);
                    OutT* dst2 = C + static_cast<int64_t>(warp) * N + col;
                    arbi::streamk::out_store2(dst2, v0, v1);
                    arbi::streamk::out_store2(dst2 + 2, v2, v3);
                }
            }
        } else {
            if (t_sub == 0) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_act) {
                        float* part = partials_f32 + static_cast<int64_t>(ORDERED ? n_tile + cid : n_tile) * m_act * 128;
                        TrellisRange::publish<ORDERED>(part + m * 128 + lc0, facc0[m], facc1[m]);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                const int prev = TrellisRange::arrive(tile_done[n_tile], k_cnt);
                s_is_last = (prev + k_cnt == n_k128) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                const TrellisRange range = ORDERED ? TrellisRange::stream(n_tile, n_k128, total_work)
                                                   : TrellisRange{n_tile, n_tile};
                range.finish(partials_f32, m_act, N, col_base, w_scale, C, DUAL_HAD);
                if (tid == 0) tile_done[n_tile] = 0;
            }
        }
        __syncthreads();
        cur += k_cnt;
    }
}

// ── Kernel 4: Grouped-MoE Zero-SMEM Trellis Decode/Prefill (16x16 tiles) ────
// Grid: (N / 128, M_slots) — each CTA computes 128 output cols for 1 routed slot.
// Supports arbitrary expert routing via expert_ids[slot] and optional source_idx[slot].

template <int R_BITS, int CODEBOOK = 0>
__global__ __launch_bounds__(256)
void trellis_2d_l16_moe_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M_in, K] raw BF16
    const int32_t* __restrict__ src_idx,       // [M_slots] or nullptr (identity)
    const int32_t* __restrict__ expert_ids,    // [M_slots]
    const uint8_t* __restrict__ w_main,        // [E, N/16, K/16, 16*R]
    const half* __restrict__ w_scale,          // [E, N]
    __nv_bfloat16* __restrict__ C,             // [M_slots, N]
    int M_slots,
    int N,
    int K)
{
    constexpr int kTileBytes = 16 * R_BITS;
    __shared__ float sA[1024];
    __shared__ int8_t sGaussLut[CODEBOOK != 0 ? 256 : 1];

    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= M_slots) return;
    const int e_id = expert_ids[slot];
    const int x_row = (src_idx != nullptr) ? src_idx[slot] : slot;

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (CODEBOOK != 0) {
        sGaussLut[tid] = trellis_detail::codebook_lut<CODEBOOK>()[tid];
        __syncthreads();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nt_idx = static_cast<int>(blockIdx.x) * 8 + warp;
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int64_t exp_tile_stride = static_cast<int64_t>(nt_total) * kt16_total;

    const int r_in_16 = lane >> 1;
    const int half_k = lane & 1;
    const int n_idx = nt_idx * 16 + r_in_16;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int k_rem = K - k0;
        const int kt128 = (k0 >> 7) + warp;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (warp * 128 < k_rem) {
            const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                X + static_cast<int64_t>(x_row) * K + (kt128 << 7) + (lane << 2)));
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __nv_bfloat162 b1 = *(reinterpret_cast<const __nv_bfloat162*>(&raw) + 1);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            trellis_detail::had128_warp_4(v0, v1, v2, v3, lane);
        }
        *reinterpret_cast<float4*>(sA + warp * 128 + (lane << 2)) = make_float4(v0, v1, v2, v3);
        __syncthreads();

        if (nt_idx < nt_total) {
            const int kt16_base = k0 >> 4;
            const int kt16_lim = min(64, k_rem >> 4);
            const int64_t tile_row_base = static_cast<int64_t>(e_id) * exp_tile_stride
                                        + static_cast<int64_t>(nt_idx) * kt16_total;
            for (int ks = 0; ks < kt16_lim; ++ks) {
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                    w_main + (tile_row_base + kt16_base + ks) * kTileBytes);
                const int step0 = r_in_16 * 8 + half_k * 4;
                const uint32_t w4a = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    tile_u32, step0, CODEBOOK != 0 ? sGaussLut : nullptr);
                const uint32_t w4b = trellis_detail::decode_2pairs_i8x4<R_BITS, CODEBOOK>(
                    tile_u32, step0 + 2, CODEBOOK != 0 ? sGaussLut : nullptr);
                const float4 a0 = *reinterpret_cast<const float4*>(sA + ks * 16 + half_k * 8);
                const float4 a1 = *reinterpret_cast<const float4*>(sA + ks * 16 + half_k * 8 + 4);
                acc = fmaf(static_cast<float>(static_cast<int8_t>(w4a & 0xFFu)), a0.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4a >> 8) & 0xFFu)), a0.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4a >> 16) & 0xFFu)), a0.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4a >> 24) & 0xFFu)), a0.w, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>(w4b & 0xFFu)), a1.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4b >> 8) & 0xFFu)), a1.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4b >> 16) & 0xFFu)), a1.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((w4b >> 24) & 0xFFu)), a1.w, acc);
            }
        }
        __syncthreads();
    }

    if (nt_idx < nt_total) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half_k == 0 && n_idx < N) {
            const float ws = __half2float(w_scale[static_cast<int64_t>(e_id) * N + n_idx]);
            C[static_cast<int64_t>(slot) * N + n_idx] = __float2bfloat16_rn(acc * ws);
        }
    }
}

}  // namespace arbi::streamk
