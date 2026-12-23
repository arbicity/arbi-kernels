// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Host+device constexpr layout, 128B SMEM swizzle, WGMMA m64n128k32 descriptor math,
// and Hopper sm_90a dispatch eligibility helpers for Dense Trellis R=6..10 prefill.
// Header-only and CUDA-free when compiled with a standard C++20 host compiler so CPU
// unit tests can directly verify the production math.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ARBI_SM90_HD __host__ __device__
#else
#define ARBI_SM90_HD
#endif

namespace arbi::streamk::trellis_sm90 {

// Hopper sm_90a WGMMA tile geometry:
//   2 warpgroups (256 threads = 8 warps), each warpgroup computes two 64x128 WGMMA tiles
//   (128x128 per warpgroup -> 256x128 per CTA), stepping K by 128 (four k=32 WGMMA steps).
constexpr int kTileM = 256;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kWgmmaM = 64;
constexpr int kWgmmaN = 128;
constexpr int kWgmmaK = 32;
constexpr int kThreads = 256;
constexpr int kWarpgroups = 2;
constexpr int kMItersWg = kTileM / (kWarpgroups * kWgmmaM);  // 2
constexpr int kKStepsPerTile = kTileK / kWgmmaK;             // 4
constexpr int kStages = 3;
constexpr int kSwizzleAtomBytes = 1024;  // 8 rows x 128B
constexpr int kMaxSmemOptinH100 = 227 * 1024;
constexpr int kMinSmemOptinSm90 = 192 * 1024;

// 128B SMEM swizzle for K-major [Rows, 128] int8 tiles (matches CU_TENSOR_MAP_SWIZZLE_128B
// and WGMMA swizzle_mode = 1).
// Within a 128-byte row, 16-byte chunk `chunk` in [0..7] is XOR-ed with (row & 7).
ARBI_SM90_HD constexpr int swz128(int row, int chunk)
{
    return (chunk ^ (row & 7)) << 4;
}

// Full byte offset of (row, col_byte) in a 128B-swizzled [Rows, 128] K-major SMEM matrix.
ARBI_SM90_HD constexpr int swz128_offset(int row, int col_byte)
{
    return row * kTileK + swz128(row, col_byte >> 4) + (col_byte & 15);
}

// WGMMA m64n128k32 column permutation:
// In wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8, thread (warp_in_wg, g=lane>>2, t=lane&3)
// holds accumulators d[4*ni + 2*h + e] for B-matrix row p = 8*ni + 2*t + e (ni in 0..15, e in 0..1).
// Writing output column c = 32*t + 2*ni + e into B-matrix row p = perm_row_wgmma(c) gives each
// thread 32 contiguous output columns [32*t .. 32*t + 31], allowing the entire H_128 epilogue
// (stages 0..4 in registers, stages 5..6 via __shfl_xor_sync across t) to run with 0B SMEM.
ARBI_SM90_HD constexpr int perm_row_wgmma(int c)
{
    return (((c >> 1) & 15) << 3) | (((c >> 5) & 3) << 1) | (c & 1);
}

ARBI_SM90_HD constexpr int inv_perm_row_wgmma(int p)
{
    return (((p >> 1) & 3) << 5) | (((p >> 3) & 15) << 1) | (p & 1);
}

// 64-bit Hopper WGMMA SMEM matrix descriptor for a 1024-byte-aligned 128B-swizzled K-major tile:
//   Bits [0..13]:  start_addr = (smem_addr & 0x3FFFF) >> 4
//   Bits [16..29]: LBO = 1 (16 >> 4; single 128B swizzle atom along K)
//   Bits [32..45]: SBO = 64 (1024 >> 4 = 8 rows * 128B / 16)
//   Bits [49..51]: base_offset = 0 (guaranteed by 1024B alignment: (smem_addr >> 7) & 7 == 0)
//   Bits [62..63]: swizzle_mode = 1 (128B swizzle)
ARBI_SM90_HD constexpr uint64_t encode_wgmma_desc_128b(uint32_t smem_addr)
{
    return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4)
         | (static_cast<uint64_t>(1u) << 16)
         | (static_cast<uint64_t>(64u) << 32)
         | (static_cast<uint64_t>(1u) << 62);
}

// Advance a 128B-swizzled WGMMA descriptor along K by k_step * 32 bytes (k_step in 0..3).
// Because base smem_addr is 1024B-aligned, bits [0..5] of start_addr are 0, so adding k_step * 2
// advances within the 128B swizzle atom without carry.
ARBI_SM90_HD constexpr uint64_t wgmma_desc_advance_k32(uint64_t desc, int k_step)
{
    return desc + static_cast<uint64_t>(k_step * 2);
}

// Dynamic SMEM bytes for the 3-stage sm_90a WGMMA pipeline (plus 1024B alignment slack):
//   sA: 3 * (256 * 128) =  98,304 B
//   sB: 3 * (128 * 128) =  49,152 B
//   sW: 3 * (64 * 16 * R_BITS) = 3,072 * R_BITS B (18,432..30,720 B for R=6..10)
//   align slack: 1,024 B
// Total dynamic SMEM: 166,912 B (R=6) .. 179,200 B (R=10), plus ~1.6 KiB static SMEM <= 181 KiB << 227 KiB.
template <int R_BITS>
ARBI_SM90_HD constexpr int sm90_dynamic_smem_bytes()
{
    return kSwizzleAtomBytes
         + kStages * (kTileM * kTileK + kTileN * kTileK + 64 * 16 * R_BITS);
}

template <int R_BITS>
ARBI_SM90_HD constexpr int sm90_total_smem_bytes()
{
    // Static SMEM: sLut (256 B) + sScale (256*4 + 128*2 = 1280 B) + mbarriers (64 B) + align (64 B)
    return sm90_dynamic_smem_bytes<R_BITS>() + 1664;
}

template <int R_BITS>
ARBI_SM90_HD constexpr bool sm90_smem_fits(int max_smem_optin = kMaxSmemOptinH100)
{
    return sm90_total_smem_bytes<R_BITS>() <= max_smem_optin;
}

// Host dispatch eligibility for the sm_90a WGMMA s8->s32 zero-drain path.
// act_mode == 0 corresponds to trellis_prefill::kActRow (exact s32 accumulation, zero drain).
ARBI_SM90_HD constexpr bool sm90_wgmma_eligible(
    int cc, int r_bits, int act_mode, int K, int max_smem_optin)
{
    return (cc == 90)
        && (r_bits >= 6 && r_bits <= 10)
        && (act_mode == 0)
        && ((K & 127) == 0)
        && (K > 0)
        && (max_smem_optin >= kMinSmemOptinSm90);
}

}  // namespace arbi::streamk::trellis_sm90

#undef ARBI_SM90_HD
