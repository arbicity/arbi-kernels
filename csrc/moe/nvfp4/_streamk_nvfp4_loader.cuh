// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Blackwell (sm_120 / sm_121) native NVFP4 block-scaled Tensor Core policy and
// WeightLoader adapter for the composable 1-Wave Stream-K engine:
// - MmaPolicyNvFp4: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
//                   .m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 (FP32 acc, per-16 UE4M3 scales)
// - NvFp4WeightLoader<TileN, TileK>: conforms to WeightLoader concept with
//   Blackwell TMA cp.async.bulk + mbarrier staging and cp.async fallback
// - streamk_run_nvfp4_k_slice: DBUF register-pipelined K-slice runner for both
//   dense (streamk_dense_drive) and grouped MoE (streamk_moe_drive)
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "moe/nvfp4/_streamk_drive.cuh"
#include "dense/streamk/_streamk_mma_policy.cuh"
#include "dense/streamk/_streamk_weight_concept.cuh"

namespace arbi::streamk {

// ---------------------------------------------------------------------------
// Architecture feature macro for Blackwell block-scaled NVFP4 MMA
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define ARBI_STREAMK_HAS_NVFP4_MMA 1
#else
#define ARBI_STREAMK_HAS_NVFP4_MMA 0
#endif

// ---------------------------------------------------------------------------
// Async copy helpers for 8B / 16B scale & code transfers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, bool pred = true)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    } else {
        *reinterpret_cast<uint64_t*>(smem_dst) = 0ull;
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, bool pred = true)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

// ---------------------------------------------------------------------------
// MmaPolicyNvFp4: Blackwell sm_120+ hardware block-scaled FP4 MMA (FP32 acc)
// ---------------------------------------------------------------------------
// Contracts 16x64 E2M1 A (row-major, packed 2 nibbles/byte, low nibble = even K)
// with 64x8 E2M1 B (col-major = 8x64 row-major weight, packed 2 nibbles/byte),
// scaling every 16 K-elements by a UE4M3 scale byte (4 bytes packed into uint32_t).
//
// Scale register lane assignment (scale_vec::4X, selectors {0, 0}):
//   - sfa: lane (lane & 3) == 0 holds 4 UE4M3 bytes for row g = lane >> 2;
//          lane (lane & 3) == 1 holds 4 UE4M3 bytes for row g + 8.
//   - sfb: lane (lane & 3) == 0 holds 4 UE4M3 bytes for col g = lane >> 2.
struct MmaPolicyNvFp4 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 64;
    static constexpr int kBlockScaleK = 16;
    static constexpr int kCodeBytesPerStep = kK / 2;       // 32 bytes per row/col
    static constexpr int kScaleBytesPerStep = kK / kBlockScaleK;  // 4 UE4M3 bytes
    static constexpr int kScaleBytesPerStage128 = 128 / kBlockScaleK;  // 8 bytes per TileK=128
    static constexpr int kScaleShift = 4;                  // K >> 4
    static constexpr int kCodeShift = 1;                   // K >> 1 (2 nibbles/byte)
    static constexpr int kCodeShiftA = 1;                  // A: 2 nibbles/byte
    static constexpr int kCodeShiftB = 1;                  // B: 2 nibbles/byte
    static constexpr int kStageK = 128;                    // 64B code per stage = 128 K elems
    static constexpr int kStageKShift = 7;                 // K >> 7
    static constexpr int kWsStagesPerTma = 2;              // 16B TMA scale box / 8B per stage
    static constexpr bool kIsMxFp4 = false;
    static constexpr bool kIsW4A8 = false;

    __device__ __forceinline__ static uint32_t load_scale_step(const uint8_t* base, int s)
    {
        return *reinterpret_cast<const uint32_t*>(base + s * 4);
    }

    __device__ __forceinline__ static uint32_t extract_scale_u64(uint64_t run, int s)
    {
        return static_cast<uint32_t>(run >> (32 * s));
    }

    using AType = uint8_t;
    using BType = uint8_t;
    using ScaleType = uint8_t;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
        uint32_t sfa;
    };
    struct BFrag {
        uint32_t r[2];
        uint32_t sfb;
    };
    struct AccFrag {
        float r[4];
    };

    __device__ __forceinline__ static void clear_acc(AccFrag& c)
    {
        c.r[0] = 0.0f;
        c.r[1] = 0.0f;
        c.r[2] = 0.0f;
        c.r[3] = 0.0f;
    }

    __device__ __forceinline__ static void mma_inplace(
        float (&c)[4],
        const uint32_t (&a)[4],
        uint32_t b0,
        uint32_t b1,
        uint32_t sfa,
        uint32_t sfb)
    {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
            ".f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        (void)c;
        (void)a;
        (void)b0;
        (void)b1;
        (void)sfa;
        (void)sfb;
#endif
    }

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
        float acc[4] = {c.r[0], c.r[1], c.r[2], c.r[3]};
        mma_inplace(acc, a.r, b.r[0], b.r[1], a.sfa, b.sfb);
        d.r[0] = acc[0];
        d.r[1] = acc[1];
        d.r[2] = acc[2];
        d.r[3] = acc[3];
    }

    // Load AFrag (16x64 E2M1 codes + 4 UE4M3 scales) from SMEM using ldmatrix.x4.
    __device__ __forceinline__ static void load_a_from_smem(
        AFrag& a,
        const uint8_t* smem_a_code,
        int code_stride_bytes,
        const uint8_t* smem_a_scale,
        int scale_stride_bytes,
        int m_sub,
        int k_sub,
        int lane_id)
    {
        const int mi = lane_id >> 3;
        const int ri = lane_id & 7;
        const int row = m_sub * kM + ri + ((mi & 1) << 3);
        const int col_byte = k_sub * kCodeBytesPerStep + ((mi >> 1) << 4);
        ldmatrix_x4(a.r[0], a.r[1], a.r[2], a.r[3],
                    smem_a_code + row * code_stride_bytes + col_byte);

        const int g = lane_id >> 2;
        const int s_row = m_sub * kM + g + ((lane_id & 1) << 3);
        a.sfa = *reinterpret_cast<const uint32_t*>(
            smem_a_scale + s_row * scale_stride_bytes + k_sub * kScaleBytesPerStep);
    }
};

// ---------------------------------------------------------------------------
// MmaPolicyMxFp4: Blackwell sm_120+ hardware block-scaled MXFP4 MMA (FP32 acc)
// ---------------------------------------------------------------------------
// Contracts 16x64 E2M1 A (row-major, packed 2 nibbles/byte) with 64x8 E2M1 B,
// scaling every 32 K-elements by a UE8M0 power-of-two scale byte
// (scale_vec::2X, 2 UE8M0 bytes packed in the low 16 bits of uint32_t).
struct MmaPolicyMxFp4 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 64;
    static constexpr int kBlockScaleK = 32;
    static constexpr int kCodeBytesPerStep = kK / 2;               // 32 bytes per row/col
    static constexpr int kScaleBytesPerStep = kK / kBlockScaleK;   // 2 UE8M0 bytes
    static constexpr int kScaleBytesPerStage128 = 128 / kBlockScaleK;  // 4 bytes per TileK=128
    static constexpr int kScaleShift = 5;                          // K >> 5
    static constexpr int kCodeShift = 1;                           // K >> 1 (2 nibbles/byte)
    static constexpr int kCodeShiftA = 1;                          // A: 2 nibbles/byte
    static constexpr int kCodeShiftB = 1;                          // B: 2 nibbles/byte
    static constexpr int kStageK = 128;                            // 64B code per stage = 128 K elems
    static constexpr int kStageKShift = 7;                         // K >> 7
    static constexpr int kWsStagesPerTma = 4;                      // 16B TMA scale box / 4B per stage
    static constexpr bool kIsMxFp4 = true;
    static constexpr bool kIsW4A8 = false;

    using AType = uint8_t;
    using BType = uint8_t;
    using ScaleType = uint8_t;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
        uint32_t sfa;
    };
    struct BFrag {
        uint32_t r[2];
        uint32_t sfb;
    };
    struct AccFrag {
        float r[4];
    };

    __device__ __forceinline__ static uint32_t load_scale_step(const uint8_t* base, int s)
    {
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(base + s * 2));
    }

    __device__ __forceinline__ static uint32_t extract_scale_u64(uint64_t run, int s)
    {
        return static_cast<uint32_t>(run >> (16 * s));
    }

    __device__ __forceinline__ static void clear_acc(AccFrag& c)
    {
        c.r[0] = 0.0f;
        c.r[1] = 0.0f;
        c.r[2] = 0.0f;
        c.r[3] = 0.0f;
    }

    __device__ __forceinline__ static void mma_inplace(
        float (&c)[4],
        const uint32_t (&a)[4],
        uint32_t b0,
        uint32_t b1,
        uint32_t sfa,
        uint32_t sfb)
    {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col"
            ".f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        (void)c;
        (void)a;
        (void)b0;
        (void)b1;
        (void)sfa;
        (void)sfb;
#endif
    }

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
        float acc[4] = {c.r[0], c.r[1], c.r[2], c.r[3]};
        mma_inplace(acc, a.r, b.r[0], b.r[1], a.sfa, b.sfb);
        d.r[0] = acc[0];
        d.r[1] = acc[1];
        d.r[2] = acc[2];
        d.r[3] = acc[3];
    }
};

// ---------------------------------------------------------------------------
// MmaPolicyMxFp8: Blackwell sm_120a / sm_121a hardware block-scaled MXFP8 MMA
// ---------------------------------------------------------------------------
// Contracts 16x32 E4M3 A (row-major, 1 byte/elem) with 32x8 E4M3 B, scaling
// every 32 K-elements by a UE8M0 power-of-two scale byte (scale_vec::1X,
// 1 UE8M0 byte in bits [7:0] of uint32_t, full FP32 accumulator).
// Each 64B code stage covers kStageK=64 K-elements (2 MMA steps of 32 bytes),
// sharing the exact 64B TMA swizzle box & ldmatrix.x4 layout with NVFP4/MXFP4.
struct MmaPolicyMxFp8 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 32;
    static constexpr int kBlockScaleK = 32;
    static constexpr int kCodeBytesPerStep = 32;               // 32 bytes per row/col
    static constexpr int kScaleBytesPerStep = 1;               // 1 UE8M0 byte per 32 K
    static constexpr int kScaleBytesPerStage128 = 2;           // 2 bytes per 64B (kStageK=64) stage
    static constexpr int kScaleShift = 5;                      // K >> 5
    static constexpr int kCodeShift = 0;                       // K >> 0 (1 byte/elem)
    static constexpr int kCodeShiftA = 0;                      // A: 1 byte/elem
    static constexpr int kCodeShiftB = 0;                      // B: 1 byte/elem
    static constexpr int kStageK = 64;                         // 64B code per stage = 64 K elems
    static constexpr int kStageKShift = 6;                     // K >> 6
    static constexpr int kWsStagesPerTma = 8;                  // 16B TMA scale box / 2B per stage
    static constexpr bool kIsMxFp4 = true;
    static constexpr bool kIsW4A8 = false;

    using AType = uint8_t;
    using BType = uint8_t;
    using ScaleType = uint8_t;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
        uint32_t sfa;
    };
    struct BFrag {
        uint32_t r[2];
        uint32_t sfb;
    };
    struct AccFrag {
        float r[4];
    };

    __device__ __forceinline__ static uint32_t load_scale_step(const uint8_t* base, int s)
    {
        return static_cast<uint32_t>(base[s]);
    }

    __device__ __forceinline__ static uint32_t extract_scale_u64(uint64_t run, int s)
    {
        return static_cast<uint32_t>(run >> (8 * s)) & 0xFFu;
    }

    __device__ __forceinline__ static void clear_acc(AccFrag& c)
    {
        c.r[0] = 0.0f;
        c.r[1] = 0.0f;
        c.r[2] = 0.0f;
        c.r[3] = 0.0f;
    }

    __device__ __forceinline__ static void mma_inplace(
        float (&c)[4],
        const uint32_t (&a)[4],
        uint32_t b0,
        uint32_t b1,
        uint32_t sfa,
        uint32_t sfb)
    {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        (void)c;
        (void)a;
        (void)b0;
        (void)b1;
        (void)sfa;
        (void)sfb;
#endif
    }

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
        float acc[4] = {c.r[0], c.r[1], c.r[2], c.r[3]};
        mma_inplace(acc, a.r, b.r[0], b.r[1], a.sfa, b.sfb);
        d.r[0] = acc[0];
        d.r[1] = acc[1];
        d.r[2] = acc[2];
        d.r[3] = acc[3];
    }
};

// ---------------------------------------------------------------------------
// MmaPolicyMxFp4W4A8: Blackwell sm_120a / sm_121a mixed-precision hardware
// block-scaled MMA (E4M3 activations x E2M1 MXFP4 weights, UE8M0 per-32)
// ---------------------------------------------------------------------------
// Contracts 16x32 E4M3 A (1 byte/elem) with 32x8 E2M1 B (unmodified packed
// MXFP4 [N, K/2] in GMEM/SMEM), scaling every 32 K-elements by a UE8M0 byte
// (scale_vec::1X, full FP32 accumulator).
//
// Per NVIDIA CUTLASS v4.6.2 (include/cute/atom/mma_traits_sm120.hpp:211-256),
// mixed kind::mxf8f6f4 E2M1 operands occupy bits [5:2] (0b00ABCD00 = nibble << 2)
// of each byte in {b0, b1}. Unpacking 16 packed bytes (32 E2M1 elements across
// quad lanes t4=0..3 from ldmatrix.x4) into {b0, b1} takes 2 quad shuffles +
// 2 byte_perm + shift/mask, amortized across all M-tiles in the warp.
struct MmaPolicyMxFp4W4A8 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 32;
    static constexpr int kBlockScaleK = 32;
    static constexpr int kCodeBytesPerStep = 32;       // A: 32B/step; B: 16B/step
    static constexpr int kScaleBytesPerStep = 1;       // 1 UE8M0 byte per 32 K
    static constexpr int kScaleBytesPerStage128 = 2;   // 2 bytes per 64-K stage
    static constexpr int kScaleShift = 5;              // K >> 5
    static constexpr int kCodeShift = 0;               // A ld_code = K
    static constexpr int kCodeShiftA = 0;              // A: E4M3 (1 byte/elem)
    static constexpr int kCodeShiftB = 1;              // B: E2M1 packed (0.5 byte/elem)
    static constexpr int kStageK = 64;                 // 64B of A per stage = 64 K elems
    static constexpr int kStageKShift = 6;             // K >> 6
    static constexpr int kWsStagesPerTma = 8;          // 16B TMA scale box / 2B per stage
    static constexpr bool kIsMxFp4 = true;
    static constexpr bool kIsW4A8 = true;

    using AType = uint8_t;
    using BType = uint8_t;
    using ScaleType = uint8_t;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
        uint32_t sfa;
    };
    struct BFrag {
        uint32_t r[2];
        uint32_t sfb;
    };
    struct AccFrag {
        float r[4];
    };

    __device__ __forceinline__ static uint32_t load_scale_step(const uint8_t* base, int s)
    {
        return static_cast<uint32_t>(base[s]);
    }

    __device__ __forceinline__ static uint32_t extract_scale_u64(uint64_t run, int s)
    {
        return static_cast<uint32_t>(run >> (8 * s)) & 0xFFu;
    }

    __device__ __forceinline__ static void clear_acc(AccFrag& c)
    {
        c.r[0] = 0.0f;
        c.r[1] = 0.0f;
        c.r[2] = 0.0f;
        c.r[3] = 0.0f;
    }

    // Unpack 16 packed E2M1 bytes distributed across quad lanes t4=0..3 (from
    // ldmatrix.x4 on CU_TENSOR_MAP_SWIZZLE_64B SMEM) into {b0, b1} with each
    // nibble placed in bits [5:2] (0b00ABCD00) for kind::mxf8f6f4.e4m3.e2m1.
    __device__ __forceinline__ static void unpack_b_quad(uint32_t v, uint32_t& b0, uint32_t& b1)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int base = lane & ~3;
        const int t4 = lane & 3;
        const uint32_t src_lo = __shfl_sync(0xFFFFFFFFu, v, base | (t4 >> 1));
        const uint32_t src_hi = __shfl_sync(0xFFFFFFFFu, v, base | (2 + (t4 >> 1)));
        const uint32_t p0 = (t4 & 1) ? (src_lo >> 16) : src_lo;
        const uint32_t p1 = (t4 & 1) ? (src_hi >> 16) : src_hi;
        const uint32_t d0 = __byte_perm(p0, 0u, 0x1100u);
        const uint32_t d1 = __byte_perm(p1, 0u, 0x1100u);
        b0 = ((d0 << 2) & 0x003C003Cu) | ((d0 >> 2) & 0x3C003C00u);
        b1 = ((d1 << 2) & 0x003C003Cu) | ((d1 >> 2) & 0x3C003C00u);
    }

    __device__ __forceinline__ static void mma_inplace(
        float (&c)[4],
        const uint32_t (&a)[4],
        uint32_t b0,
        uint32_t b1,
        uint32_t sfa,
        uint32_t sfb)
    {
#if ARBI_STREAMK_HAS_NVFP4_MMA
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
            ".f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        (void)c;
        (void)a;
        (void)b0;
        (void)b1;
        (void)sfa;
        (void)sfb;
#endif
    }

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
        float acc[4] = {c.r[0], c.r[1], c.r[2], c.r[3]};
        mma_inplace(acc, a.r, b.r[0], b.r[1], a.sfa, b.sfb);
        d.r[0] = acc[0];
        d.r[1] = acc[1];
        d.r[2] = acc[2];
        d.r[3] = acc[3];
    }
};

// ---------------------------------------------------------------------------
// NvFp4WeightLoader<TileN, TileK>
// Conforms to _streamk_weight_concept.cuh's WeightLoader concept.
//
// Weight layout (matches ModelOpt NVFP4 & arbi_serve/weight_quant/block_scaled_gemm):
//   - w_code:  [E, N, K/2]  or [N, K/2]  uint8_t (low nibble = even K, high = odd K)
//   - w_scale: [E, N, K/16] or [N, K/16] uint8_t (UE4M3 scale per 16 K elements)
//   - w_gs:    [E, w_groups] or [w_groups] float  (optional global weight scale, 1.0f if null)
//   - a_gs:    [M_total] float                    (optional global activation scale, 1.0f if null)
//
// SMEM layout per B stage (bank-conflict-free for ldmatrix.x4 & 16B-aligned for TMA):
//   - Code rows: TileN rows, stride kCodeSmemStride = TileK/2 + 16 bytes
//     (80B for TileK=128, 144B for TileK=256 => 0 bank conflicts on ldmatrix.m8n8.x4)
//   - Scale rows: TileN rows, stride kScaleSmemStride = TileK/16 bytes
//     (8B for TileK=128, 16B for TileK=256)
// ---------------------------------------------------------------------------
template <int TileN, int TileK>
struct NvFp4WeightLoader {
    using MmaPolicy = MmaPolicyNvFp4;
    static constexpr int kTileN = TileN;
    static constexpr int kTileK = TileK;
    static_assert(TileN % MmaPolicy::kN == 0, "TileN must be a multiple of 8");
    static_assert(TileK % MmaPolicy::kK == 0, "TileK must be a multiple of 64");
    static_assert(TileK == 128 || TileK == 256, "NvFp4WeightLoader supports TileK = 128 or 256");

    static constexpr int kCodeBytesPerRow = TileK / 2;
    static constexpr int kCodeSmemStride = kCodeBytesPerRow + 16;  // 80B (K=128) or 144B (K=256)
    static constexpr int kScaleBytesPerRow = TileK / 16;           // 8B  (K=128) or 16B  (K=256)
    static constexpr int kScaleSmemStride = kScaleBytesPerRow;
    static constexpr int kCodeSmemBytes = (TileN * kCodeSmemStride + 15) & ~15;
    static constexpr int kScaleSmemBytes = (TileN * kScaleSmemStride + 15) & ~15;
    static constexpr int kSmemBytes = kCodeSmemBytes + kScaleSmemBytes;

    const uint8_t* w_code = nullptr;       // [E, N, K/2] or [N, K/2]
    const uint8_t* w_scale = nullptr;      // [E, N, K/16] or [N, K/16]
    const float* w_gs = nullptr;           // [E, w_groups] or [w_groups], optional
    const float* a_gs = nullptr;           // [M_total], optional
    int64_t code_expert_stride = 0;        // N * (K/2) (0 for dense)
    int64_t scale_expert_stride = 0;       // N * (K/16) (0 for dense)
    int w_groups = 1;                      // global weight scale groups along N
    int ld_k_code = 0;                     // K / 2
    int ld_k_scale = 0;                    // K / 16
    int N_dim = 0;                         // N
    int M_total = 0;                       // total rows for bounds-safe a_gs

    __device__ __forceinline__ float get_w_gs(int expert_id, int n_col) const
    {
        if (w_gs == nullptr || n_col >= N_dim) {
            return 1.0f;
        }
        if (w_groups <= 1) {
            return w_gs[static_cast<int64_t>(expert_id)];
        }
        const int per_group = N_dim / w_groups;
        return w_gs[static_cast<int64_t>(expert_id) * w_groups + (n_col / per_group)];
    }

    __device__ __forceinline__ float get_a_gs(int m_row) const
    {
        if (a_gs == nullptr || m_row < 0 || m_row >= M_total) {
            return 1.0f;
        }
        return a_gs[m_row];
    }

    // WeightLoader concept: async cp.async staging of [TileN, TileK] codes + scales.
    __device__ __forceinline__ void load_tile_async(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        constexpr int kChunksPerRow = kCodeBytesPerRow / 16;  // 4 (K=128) or 8 (K=256)
        constexpr int kTotalChunks = TileN * kChunksPerRow;
        uint8_t* code_dst = reinterpret_cast<uint8_t*>(smem_stage);
        uint8_t* scale_dst = code_dst + kCodeSmemBytes;

        const uint8_t* e_code = w_code + static_cast<int64_t>(expert_id) * code_expert_stride;
        const uint8_t* e_scale = w_scale + static_cast<int64_t>(expert_id) * scale_expert_stride;
        const int k_code_off = k_start >> 1;
        const int k_scale_off = k_start >> 4;
        const int k_code_max = K >> 1;
        const int k_scale_max = K >> 4;

        #pragma unroll
        for (int c = tid; c < kTotalChunks; c += num_threads) {
            const int r = c / kChunksPerRow;
            const int ch = c % kChunksPerRow;
            const int gn = n_start + r;
            const int gk_b = k_code_off + ch * 16;
            void* dst = code_dst + r * kCodeSmemStride + ch * 16;
            const bool valid = (gn < N) && (gk_b + 16 <= k_code_max);
            if (valid) {
                cp_async_16(dst, e_code + static_cast<int64_t>(gn) * ld_k_code + gk_b, true);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int r = tid; r < TileN; r += num_threads) {
            const int gn = n_start + r;
            void* dst = scale_dst + r * kScaleSmemStride;
            const bool valid = (gn < N) && (k_scale_off + kScaleBytesPerRow <= k_scale_max);
            if constexpr (kScaleBytesPerRow == 16) {
                if (valid) {
                    cp_async_ca_16(
                        dst, e_scale + static_cast<int64_t>(gn) * ld_k_scale + k_scale_off, true);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                if (valid) {
                    cp_async_ca_8(
                        dst, e_scale + static_cast<int64_t>(gn) * ld_k_scale + k_scale_off, true);
                } else {
                    *reinterpret_cast<uint64_t*>(dst) = 0ull;
                }
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Blackwell sm_120+ TMA cp.async.bulk + mbarrier staging for [TileN, TileK] weight codes
    // (and scales when kScaleBytesPerRow == 16 and 16B-aligned).
    // Returns the number of TMA transaction bytes issued by tid == 0.
    __device__ __forceinline__ uint32_t count_tma_bytes(int n_start, int k_start, int N, int K) const
    {
        const int valid_n = (n_start < N) ? ((N - n_start < TileN) ? (N - n_start) : TileN) : 0;
        const bool k_full = ((k_start >> 1) + kCodeBytesPerRow) <= (K >> 1);
        if (!k_full || valid_n <= 0) {
            return 0u;
        }
        uint32_t bytes = static_cast<uint32_t>(valid_n * kCodeBytesPerRow);
        if constexpr (kScaleBytesPerRow == 16) {
            if ((ld_k_scale & 15) == 0 && ((k_start >> 4) & 15) == 0) {
                bytes += static_cast<uint32_t>(valid_n * kScaleBytesPerRow);
            }
        }
        return bytes;
    }

    __device__ __forceinline__ void issue_tma_code(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, uint64_t* mbar) const
    {
        const int valid_n = (n_start < N) ? ((N - n_start < TileN) ? (N - n_start) : TileN) : 0;
        const int k_code_off = k_start >> 1;
        const int k_scale_off = k_start >> 4;
        if (valid_n <= 0 || (k_code_off + kCodeBytesPerRow) > (K >> 1)) {
            return;
        }
        uint8_t* code_dst = reinterpret_cast<uint8_t*>(smem_stage);
        const uint8_t* e_code = w_code + static_cast<int64_t>(expert_id) * code_expert_stride;

        #pragma unroll 4
        for (int r = 0; r < valid_n; ++r) {
            const int gn = n_start + r;
            tma_cp_async_bulk_1d(
                code_dst + r * kCodeSmemStride,
                e_code + static_cast<int64_t>(gn) * ld_k_code + k_code_off,
                static_cast<uint32_t>(kCodeBytesPerRow),
                mbar);
        }

        if constexpr (kScaleBytesPerRow == 16) {
            if ((ld_k_scale & 15) == 0 && (k_scale_off & 15) == 0) {
                uint8_t* scale_dst = code_dst + kCodeSmemBytes;
                const uint8_t* e_scale =
                    w_scale + static_cast<int64_t>(expert_id) * scale_expert_stride;
                #pragma unroll 4
                for (int r = 0; r < valid_n; ++r) {
                    const int gn = n_start + r;
                    tma_cp_async_bulk_1d(
                        scale_dst + r * kScaleSmemStride,
                        e_scale + static_cast<int64_t>(gn) * ld_k_scale + k_scale_off,
                        static_cast<uint32_t>(kScaleBytesPerRow),
                        mbar);
                }
            }
        }
    }

    // Cooperative load of weight scales when not transferred via TMA (e.g. TileK == 128 where
    // scale row is 8B, or unaligned K/16 stride), plus zero-fill of out-of-bounds N rows.
    __device__ __forceinline__ void load_scales_for_tma_stage(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, int tid, int num_threads) const
    {
        uint8_t* code_dst = reinterpret_cast<uint8_t*>(smem_stage);
        uint8_t* scale_dst = code_dst + kCodeSmemBytes;
        const int k_scale_off = k_start >> 4;
        const int k_scale_max = K >> 4;
        const bool scale_via_tma =
            (kScaleBytesPerRow == 16) && ((ld_k_scale & 15) == 0) && ((k_scale_off & 15) == 0);

        if (!scale_via_tma) {
            const uint8_t* e_scale =
                w_scale + static_cast<int64_t>(expert_id) * scale_expert_stride;
            for (int r = tid; r < TileN; r += num_threads) {
                const int gn = n_start + r;
                void* dst = scale_dst + r * kScaleSmemStride;
                const bool valid = (gn < N) && (k_scale_off + kScaleBytesPerRow <= k_scale_max);
                if constexpr (kScaleBytesPerRow == 16) {
                    *reinterpret_cast<uint4*>(dst) =
                        valid ? *reinterpret_cast<const uint4*>(
                                    e_scale + static_cast<int64_t>(gn) * ld_k_scale + k_scale_off)
                              : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    *reinterpret_cast<uint64_t*>(dst) =
                        valid ? *reinterpret_cast<const uint64_t*>(
                                    e_scale + static_cast<int64_t>(gn) * ld_k_scale + k_scale_off)
                              : 0ull;
                }
            }
        } else if (n_start + TileN > N) {
            for (int r = tid; r < TileN; r += num_threads) {
                if (n_start + r >= N) {
                    *reinterpret_cast<uint4*>(scale_dst + r * kScaleSmemStride) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    // Full single-stage TMA bulk + mbarrier load helper for sm_120+ callers.
    __device__ __forceinline__ void load_tile_tma(
        void* smem_stage, int expert_id, int n_start, int k_start,
        int N, int K, uint64_t* mbar, uint32_t phase, int tid, int num_threads) const
    {
        if (tid == 0) {
            if (phase == 0u) {
                mbarrier_init(mbar, 1u);
            }
            const uint32_t tx_bytes = count_tma_bytes(n_start, k_start, N, K);
            mbarrier_arrive_expect_tx(mbar, tx_bytes);
            issue_tma_code(smem_stage, expert_id, n_start, k_start, N, K, mbar);
        }
        load_scales_for_tma_stage(smem_stage, expert_id, n_start, k_start, N, K, tid, num_threads);
        if (tid == 0) {
            mbarrier_wait_parity(mbar, phase & 1u);
        }
        __syncthreads();
    }
#endif  // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)

    // WeightLoader concept: unpack one 8x64 B fragment + its 4 UE4M3 scales from SMEM.
    __device__ __forceinline__ void unpack_to_mma_b(
        MmaPolicy::BFrag& b_frag, const void* smem_stage,
        int n_sub, int k_sub, int lane_id) const
    {
        const uint8_t* code_base = reinterpret_cast<const uint8_t*>(smem_stage);
        const uint8_t* scale_base = code_base + kCodeSmemBytes;
        const int g = lane_id >> 2;
        const int t = lane_id & 3;
        const int row = n_sub * MmaPolicy::kN + g;
        const int col_byte = k_sub * MmaPolicy::kCodeBytesPerStep + t * 4;
        b_frag.r[0] = *reinterpret_cast<const uint32_t*>(code_base + row * kCodeSmemStride + col_byte);
        b_frag.r[1] = *reinterpret_cast<const uint32_t*>(
            code_base + row * kCodeSmemStride + col_byte + 16);
        b_frag.sfb = *reinterpret_cast<const uint32_t*>(
            scale_base + row * kScaleSmemStride + k_sub * MmaPolicy::kScaleBytesPerStep);
    }

    // Fast ldmatrix.x4 pair load for two adjacent n-blocks (2*p and 2*p + 1, 16 weight rows).
    __device__ __forceinline__ static void load_b_pair_ldmatrix(
        uint32_t (&bf)[4],
        uint32_t& sfb0,
        uint32_t& sfb1,
        const void* smem_stage,
        int n_pair,
        int k_sub,
        int lane_id)
    {
        const uint8_t* code_base = reinterpret_cast<const uint8_t*>(smem_stage);
        const uint8_t* scale_base = code_base + kCodeSmemBytes;
        const int mi = lane_id >> 3;
        const int ri = lane_id & 7;
        const int row = n_pair * 16 + ((mi >> 1) << 3) + ri;
        const int col_byte = k_sub * MmaPolicy::kCodeBytesPerStep + ((mi & 1) << 4);
        ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], code_base + row * kCodeSmemStride + col_byte);

        const int g = lane_id >> 2;
        const int s_off = k_sub * MmaPolicy::kScaleBytesPerStep;
        sfb0 = *reinterpret_cast<const uint32_t*>(
            scale_base + (n_pair * 16 + g) * kScaleSmemStride + s_off);
        sfb1 = *reinterpret_cast<const uint32_t*>(
            scale_base + (n_pair * 16 + 8 + g) * kScaleSmemStride + s_off);
    }

    // WeightLoader concept: accumulate FP32 MMA fragment with global activation/weight scales.
    // Note: block-level UE4M3 scales are already applied in hardware by m16n8k64.block_scale.
    __device__ __forceinline__ void apply_k_scale(
        float (&acc_f32)[4], const MmaPolicy::AccFrag& frag,
        int expert_id, int m_row0, int m_row1,
        int n_col0, int /*k_tile_idx*/) const
    {
        const float as0 = get_a_gs(m_row0);
        const float as1 = get_a_gs(m_row1);
        const float ws0 = get_w_gs(expert_id, n_col0);
        const float ws1 = get_w_gs(expert_id, n_col0 + 1);
        acc_f32[0] += frag.r[0] * (as0 * ws0);
        acc_f32[1] += frag.r[1] * (as0 * ws1);
        acc_f32[2] += frag.r[2] * (as1 * ws0);
        acc_f32[3] += frag.r[3] * (as1 * ws1);
    }
};

// Compile-time verification that NvFp4WeightLoader satisfies WeightLoader for all target tiles.
static_assert(WeightLoader<NvFp4WeightLoader<64, 128>>,
              "NvFp4WeightLoader<64, 128> must satisfy WeightLoader");
static_assert(WeightLoader<NvFp4WeightLoader<128, 128>>,
              "NvFp4WeightLoader<128, 128> must satisfy WeightLoader");
static_assert(WeightLoader<NvFp4WeightLoader<128, 256>>,
              "NvFp4WeightLoader<128, 256> must satisfy WeightLoader");

// ---------------------------------------------------------------------------
// SMEM sizing helper for streamk_run_nvfp4_k_slice (stage_smem overlaps acc_smem)
// ---------------------------------------------------------------------------
template <int TileM, int TileN, int TileK, int Stages>
__host__ __device__ constexpr int nvfp4_stage_bytes()
{
    using Loader = NvFp4WeightLoader<TileN, TileK>;
    constexpr int kACodeBytes = (TileM * Loader::kCodeSmemStride + 15) & ~15;
    constexpr int kAScaleBytes = (TileM * Loader::kScaleSmemStride + 15) & ~15;
    constexpr int kABytes = kACodeBytes + kAScaleBytes;
    return kABytes + Loader::kSmemBytes;
}

template <int TileM, int TileN, int TileK, int Stages>
__host__ __device__ constexpr int nvfp4_smem_bytes()
{
    constexpr int kPipeBytes = Stages * nvfp4_stage_bytes<TileM, TileN, TileK, Stages>();
    constexpr int kAccBytes = TileM * TileN * static_cast<int>(sizeof(float));
    return (kPipeBytes > kAccBytes) ? kPipeBytes : kAccBytes;
}

// ---------------------------------------------------------------------------
// High-throughput Blackwell NVFP4 K-slice runner for 1-Wave Stream-K
// ---------------------------------------------------------------------------
// Supports:
// - Skinny verify (TileM=16, TileN=64, TileK=128, WarpsM=1, WarpsN=4, Stages=3)
// - Wide verify   (TileM=64, TileN=128, TileK=128, WarpsM=4, WarpsN=2, Stages=2)
// - Prefill       (TileM=128, TileN=128, TileK=128/256, WarpsM=4, WarpsN=2, Stages=2/3)
//
// Features:
// - Blackwell sm_120 TMA cp.async.bulk + mbarrier multi-stage pipeline (with automatic
//   cp.async fallback for unaligned K or non-TMA targets).
// - DBUF register double-buffering for A and B fragments across K-sub-steps and N-pairs.
// - Stage SMEM overlaps acc_smem so large 128x128 tiles stay well inside sm_120 SMEM.
// - Global activation/weight scales applied once per unit when flushing warp registers
//   to acc_smem (zero extra instructions in the inner K-loop).
template <
    int TileM,
    int TileN,
    int TileK,
    int Stages,
    int WarpsM,
    int WarpsN,
    bool UseTma = true>
__device__ __forceinline__ void streamk_run_nvfp4_k_slice(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    int ld_a_code,
    int ld_a_scale,
    int row_base,
    int m_valid,
    int expert_id,
    int n_start,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    const NvFp4WeightLoader<TileN, TileK>& loader,
    uint8_t* __restrict__ shared_buf,
    float* __restrict__ acc_smem)
{
    using Policy = MmaPolicyNvFp4;
    using Loader = NvFp4WeightLoader<TileN, TileK>;

    static_assert(TileM % (WarpsM * Policy::kM) == 0, "TileM must divide WarpsM * 16");
    static_assert(TileN % (WarpsN * 16) == 0, "TileN must divide WarpsN * 16 (paired n-blocks)");
    static_assert(Stages >= 2 && Stages <= 4, "Stages must be in [2, 4]");

    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kMPerWarp = TileM / (WarpsM * Policy::kM);       // 1 or 2
    constexpr int kNPairsPerWarp = TileN / (WarpsN * 16);          // 1, 2, or 4
    constexpr int kNBlksPerWarp = kNPairsPerWarp * 2;              // 2, 4, or 8
    constexpr int kKSub = TileK / Policy::kK;                      // 2 (K=128) or 4 (K=256)

    constexpr int kACodeBytes = (TileM * Loader::kCodeSmemStride + 15) & ~15;
    constexpr int kAScaleBytes = (TileM * Loader::kScaleSmemStride + 15) & ~15;
    constexpr int kABytes = kACodeBytes + kAScaleBytes;
    constexpr int kStageBytes = nvfp4_stage_bytes<TileM, TileN, TileK, Stages>();

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp % WarpsM;
    const int warp_n = warp / WarpsM;

    if (k_tile_start >= k_tile_end) {
        for (int e = tid; e < TileM * TileN; e += kNumThreads) {
            acc_smem[e] = 0.0f;
        }
        __syncthreads();
        return;
    }

    // Per-warp FP32 accumulator registers: [kMPerWarp][kNBlksPerWarp][4].
    float acc[kMPerWarp][kNBlksPerWarp][4];
    #pragma unroll
    for (int m = 0; m < kMPerWarp; ++m) {
        #pragma unroll
        for (int n = 0; n < kNBlksPerWarp; ++n) {
            acc[m][n][0] = 0.0f;
            acc[m][n][1] = 0.0f;
            acc[m][n][2] = 0.0f;
            acc[m][n][3] = 0.0f;
        }
    }

    // Helper: load A stage via parallel cp.async across all threads.
    auto load_a_cp_async = [&](uint8_t* stage_ptr, int k_start) {
        constexpr int kChunksPerRow = Loader::kCodeBytesPerRow / 16;
        constexpr int kTotalChunks = TileM * kChunksPerRow;
        uint8_t* a_code_dst = stage_ptr;
        uint8_t* a_scale_dst = stage_ptr + kACodeBytes;
        const int k_code_off = k_start >> 1;
        const int k_scale_off = k_start >> 4;
        const int k_code_max = K >> 1;
        const int k_scale_max = K >> 4;

        #pragma unroll
        for (int c = tid; c < kTotalChunks; c += kNumThreads) {
            const int r = c / kChunksPerRow;
            const int ch = c % kChunksPerRow;
            const int gk_b = k_code_off + ch * 16;
            void* dst = a_code_dst + r * Loader::kCodeSmemStride + ch * 16;
            const bool valid = (r < m_valid) && (gk_b + 16 <= k_code_max);
            if (valid) {
                cp_async_16(
                    dst, a_code + static_cast<int64_t>(row_base + r) * ld_a_code + gk_b, true);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int r = tid; r < TileM; r += kNumThreads) {
            void* dst = a_scale_dst + r * Loader::kScaleSmemStride;
            const bool valid =
                (r < m_valid) && (k_scale_off + Loader::kScaleBytesPerRow <= k_scale_max);
            if constexpr (Loader::kScaleBytesPerRow == 16) {
                if (valid) {
                    cp_async_ca_16(
                        dst,
                        a_scale + static_cast<int64_t>(row_base + r) * ld_a_scale + k_scale_off,
                        true);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                if (valid) {
                    cp_async_ca_8(
                        dst,
                        a_scale + static_cast<int64_t>(row_base + r) * ld_a_scale + k_scale_off,
                        true);
                } else {
                    *reinterpret_cast<uint64_t*>(dst) = 0ull;
                }
            }
        }
    };

    // Precompute lane-invariant SMEM byte offsets for ldmatrix.x4 and scale loads.
    const int mi = lane >> 3;
    const int ri = lane & 7;
    const int g = lane >> 2;
    const int m_sub_base = warp_m * kMPerWarp;
    const int n_pair_base = warp_n * kNPairsPerWarp;

    const int a_code_lane_off = (ri + ((mi & 1) << 3)) * Loader::kCodeSmemStride + ((mi >> 1) << 4);
    const int a_scale_lane_row = g + ((lane & 1) << 3);
    const int b_code_lane_off = (((mi >> 1) << 3) + ri) * Loader::kCodeSmemStride + ((mi & 1) << 4);

    // Compute one staged K-tile using ldmatrix.x4 + DBUF register double-buffering.
    auto compute_stage = [&](const uint8_t* stage_ptr) {
        const uint8_t* smem_a_code = stage_ptr;
        const uint8_t* smem_a_scale = stage_ptr + kACodeBytes;
        const uint8_t* smem_b_code = stage_ptr + kABytes;
        const uint8_t* smem_b_scale = smem_b_code + Loader::kCodeSmemBytes;

        #pragma unroll 1
        for (int ks = 0; ks < kKSub; ++ks) {
            const int k_code_byte = ks * Policy::kCodeBytesPerStep;
            const int k_scale_byte = ks * Policy::kScaleBytesPerStep;

            uint32_t af[kMPerWarp][4];
            uint32_t sfa[kMPerWarp];
            #pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                const int m_row_base = (m_sub_base + m) * Policy::kM;
                ldmatrix_x4(
                    af[m][0], af[m][1], af[m][2], af[m][3],
                    smem_a_code + m_row_base * Loader::kCodeSmemStride + a_code_lane_off +
                        k_code_byte);
                sfa[m] = *reinterpret_cast<const uint32_t*>(
                    smem_a_scale + (m_row_base + a_scale_lane_row) * Loader::kScaleSmemStride +
                    k_scale_byte);
            }

            // DBUF register double-buffering for B pairs along N.
            uint32_t bf_buf[2][4];
            uint32_t sfb_buf[2][2];
            {
                const int n_row0 = n_pair_base * 16;
                ldmatrix_x4(
                    bf_buf[0][0], bf_buf[0][1], bf_buf[0][2], bf_buf[0][3],
                    smem_b_code + n_row0 * Loader::kCodeSmemStride + b_code_lane_off + k_code_byte);
                sfb_buf[0][0] = *reinterpret_cast<const uint32_t*>(
                    smem_b_scale + (n_row0 + g) * Loader::kScaleSmemStride + k_scale_byte);
                sfb_buf[0][1] = *reinterpret_cast<const uint32_t*>(
                    smem_b_scale + (n_row0 + 8 + g) * Loader::kScaleSmemStride + k_scale_byte);
            }

            #pragma unroll
            for (int p = 0; p < kNPairsPerWarp; ++p) {
                const int cur_p = p & 1;
                const int nxt_p = cur_p ^ 1;
                if (p + 1 < kNPairsPerWarp) {
                    const int n_row_next = (n_pair_base + p + 1) * 16;
                    ldmatrix_x4(
                        bf_buf[nxt_p][0], bf_buf[nxt_p][1], bf_buf[nxt_p][2], bf_buf[nxt_p][3],
                        smem_b_code + n_row_next * Loader::kCodeSmemStride + b_code_lane_off +
                            k_code_byte);
                    sfb_buf[nxt_p][0] = *reinterpret_cast<const uint32_t*>(
                        smem_b_scale + (n_row_next + g) * Loader::kScaleSmemStride + k_scale_byte);
                    sfb_buf[nxt_p][1] = *reinterpret_cast<const uint32_t*>(
                        smem_b_scale + (n_row_next + 8 + g) * Loader::kScaleSmemStride +
                        k_scale_byte);
                }

                #pragma unroll
                for (int m = 0; m < kMPerWarp; ++m) {
                    Policy::mma_inplace(
                        acc[m][2 * p], af[m],
                        bf_buf[cur_p][0], bf_buf[cur_p][1],
                        sfa[m], sfb_buf[cur_p][0]);
                    Policy::mma_inplace(
                        acc[m][2 * p + 1], af[m],
                        bf_buf[cur_p][2], bf_buf[cur_p][3],
                        sfa[m], sfb_buf[cur_p][1]);
                }
            }
        }
    };

    const int num_k_tiles = k_tile_end - k_tile_start;

    // Multi-stage parallel cp.async pipeline (1 __syncthreads() per K-tile, full overlap of
    // async HBM->SMEM transfers with Tensor Core MMA).
    #pragma unroll
    for (int p = 0; p < Stages - 1; ++p) {
        if (p < num_k_tiles) {
            uint8_t* st = shared_buf + p * kStageBytes;
            const int k_start = (k_tile_start + p) * TileK;
            load_a_cp_async(st, k_start);
            loader.load_tile_async(
                st + kABytes, expert_id, n_start, k_start, N, K, tid, kNumThreads);
        }
        cp_async_commit_group();
    }

    int slot = 0;
    for (int step = 0; step < num_k_tiles; ++step) {
        cp_async_wait_group<Stages - 2>();
        __syncthreads();

        const int next_step = step + (Stages - 1);
        if (next_step < num_k_tiles) {
            const int next_slot = (slot + (Stages - 1)) % Stages;
            uint8_t* st = shared_buf + next_slot * kStageBytes;
            const int k_start = (k_tile_start + next_step) * TileK;
            load_a_cp_async(st, k_start);
            loader.load_tile_async(
                st + kABytes, expert_id, n_start, k_start, N, K, tid, kNumThreads);
        }
        cp_async_commit_group();

        compute_stage(shared_buf + slot * kStageBytes);
        slot = (slot + 1 == Stages) ? 0 : (slot + 1);
    }
    cp_async_wait_group<0>();
    __syncthreads();

    // Flush warp FP32 accumulators to acc_smem (which may alias shared_buf; all warps
    // have already synchronized at the end of the K-loop) with global a_gs * w_gs applied once.
    const Mma16x8Coords coords = mma_16x8_coords(lane);
    const int n_blk_base = warp_n * kNBlksPerWarp;

    #pragma unroll
    for (int m = 0; m < kMPerWarp; ++m) {
        const int r0 = (m_sub_base + m) * Policy::kM + coords.row0;
        const int r1 = (m_sub_base + m) * Policy::kM + coords.row1;
        const float as0 = (r0 < m_valid) ? loader.get_a_gs(row_base + r0) : 0.0f;
        const float as1 = (r1 < m_valid) ? loader.get_a_gs(row_base + r1) : 0.0f;

        #pragma unroll
        for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
            const int c0 = (n_blk_base + nb) * Policy::kN + coords.col0;
            const int c1 = c0 + 1;
            const float ws0 = loader.get_w_gs(expert_id, n_start + c0);
            const float ws1 = loader.get_w_gs(expert_id, n_start + c1);

            acc_smem[r0 * TileN + c0] = acc[m][nb][0] * (as0 * ws0);
            acc_smem[r0 * TileN + c1] = acc[m][nb][1] * (as0 * ws1);
            acc_smem[r1 * TileN + c0] = acc[m][nb][2] * (as1 * ws0);
            acc_smem[r1 * TileN + c1] = acc[m][nb][3] * (as1 * ws1);
        }
    }
    __syncthreads();
}

// ===========================================================================
// Zero-acc_smem Swizzled Register-Epilogue Engine (Blackwell sm_120 Roofline)
// ===========================================================================
// Ported from production arbi_bs_kernels.cuh::gemm_kernel_256 and fused into
// 1-Wave Stream-K:
// - 64B swizzled code rows (zero padding waste, zero bank conflicts on ldmatrix)
// - Interleaved 8B weight scale slots (1x ld.shared.v2.u64 loads 2 n-blocks x 2 k-steps)
// - Hoisted sfa/sfb loads, precomputed pointers, cp.async.cg (L2-only) for codes
// - Zero acc_smem: unsplit units (c_u == 1) write vectorized bf162 directly from
//   warp registers with zero epilogue __syncthreads(); split units (c_u > 1)
//   spill/merge warp registers directly via __stcg/__ldcg in ws.partial_acc.
// - Supports 128x256 (3-stage, 81 KiB), 64x256 (2-stage, 45 KiB, 2 CTAs/SM),
//   64x128 (3-stage, 40.5 KiB), 32x128 (3-stage, 33.75 KiB), 16x64 (3-stage).

static_assert(WeightLoader<NvFp4WeightLoader<256, 128>>,
              "NvFp4WeightLoader<256, 128> must satisfy WeightLoader");

constexpr int kNvFp4CodeBytesStage = 64;   // 128 FP4 values = 2 m16n8k64 steps
constexpr int kNvFp4ScaleSlotBytes = 8;    // 8 UE4M3 scale bytes per row per stage

__device__ __forceinline__ int nvfp4_swz(int row, int chunk)
{
    return (row << 2) + (chunk ^ ((row >> 1) & 3));
}

__device__ __forceinline__ int nvfp4_w_slot(int c)
{
    return ((c & ~15) + ((c & 7) << 1) + ((c >> 3) & 1)) * kNvFp4ScaleSlotBytes;
}

__device__ __forceinline__ void cp_async_cg_16_fast(void* smem_dst, const void* gmem_src)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_dst, const void* gmem_src, bool pred)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_8_fast(void* smem_dst, const void* gmem_src)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_ca_4_fast(void* smem_dst, const void* gmem_src)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
#endif
}

__device__ __forceinline__ uint64_t nvfp4_lds_u64(const uint8_t* p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t v;
    asm volatile("ld.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32addr(p)));
    return v;
#else
    return *reinterpret_cast<const uint64_t*>(p);
#endif
}

__device__ __forceinline__ void nvfp4_lds_2u64(uint64_t (&v)[2], const uint8_t* p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];\n"
                 : "=l"(v[0]), "=l"(v[1])
                 : "r"(smem_u32addr(p)));
#else
    v[0] = *reinterpret_cast<const uint64_t*>(p);
    v[1] = *reinterpret_cast<const uint64_t*>(p + 8);
#endif
}

__device__ __forceinline__ void nvfp4_ldmatrix_x4_u32(uint32_t (&r)[4], uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
#else
    (void)addr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

template <int TileM, int TileN>
__host__ __device__ constexpr int nvfp4_reg_stage_bytes()
{
    return (TileM + TileN) * (kNvFp4CodeBytesStage + kNvFp4ScaleSlotBytes);
}

template <int TileM, int TileN, int Stages>
__host__ __device__ constexpr int nvfp4_reg_smem_bytes()
{
    return Stages * nvfp4_reg_stage_bytes<TileM, TileN>();
}

// ---------------------------------------------------------------------------
// Zero-acc_smem swizzled K-slice runner (TileK = 128)
// Accumulates raw FP32 MMA results directly into warp registers:
//   acc[kMPerWarp][kNBlksPerWarp][4]
// Global a_gs / w_gs are applied once in the register epilogue.
// ---------------------------------------------------------------------------
template <int ScaleBytes>
__device__ __forceinline__ void copy_scale_stage(void* smem_dst, const void* gmem_src)
{
    if constexpr (ScaleBytes == 8) {
        cp_async_ca_8_fast(smem_dst, gmem_src);
    } else if constexpr (ScaleBytes == 4) {
        cp_async_ca_4_fast(smem_dst, gmem_src);
    } else {
        *reinterpret_cast<uint16_t*>(smem_dst) = *reinterpret_cast<const uint16_t*>(gmem_src);
    }
}

template <
    int TileM,
    int TileN,
    int Stages,
    int WarpsM,
    int WarpsN,
    bool FusedGateUp = false,
    typename Policy = MmaPolicyNvFp4,
    bool ZeroAcc = true>
__device__ __forceinline__ void streamk_nvfp4_reg_k_slice(
    const uint8_t* __restrict__ a_code,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w_code_e,
    const uint8_t* __restrict__ w_scale_e,
    int ld_code,
    int ld_scale,
    int row_base,
    int m_valid,
    int n_tile,
    int N,
    int K,
    int k_tile_start,
    int k_tile_end,
    uint8_t* __restrict__ smem,
    float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4])
{
    constexpr bool kIsMx = Policy::kIsMxFp4;
    constexpr int kScaleBytesStage = Policy::kScaleBytesPerStage128;
    static_assert(TileM % (WarpsM * 16) == 0, "TileM must divide WarpsM * 16");
    static_assert(TileN % (WarpsN * 16) == 0, "TileN must divide WarpsN * 16");
    static_assert(Stages >= 2 && Stages <= 3, "Stages must be 2 or 3");

    constexpr int kNumWarps = WarpsM * WarpsN;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kMPerWarp = TileM / (WarpsM * 16);
    constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
    constexpr int kNPairsPerWarp = kNBlksPerWarp / 2;
    constexpr int kCH = TileN / 2;

    constexpr int kSB = nvfp4_reg_stage_bytes<TileM, TileN>();
    constexpr int kOffAS = TileM * kNvFp4CodeBytesStage;
    constexpr int kOffB = kOffAS + TileM * kNvFp4ScaleSlotBytes;
    constexpr int kOffBS = kOffB + TileN * kNvFp4CodeBytesStage;

    constexpr int kRowsPerIter = kNumThreads / 4;  // 64 (8 warps) or 32 (4 warps)
    constexpr int kAIters = (TileM + kRowsPerIter - 1) / kRowsPerIter;
    constexpr int kBIters = TileN / kRowsPerIter;
    static_assert(TileN % kRowsPerIter == 0, "TileN must divide kNumThreads / 4");

    // Zero warp accumulators.
    if constexpr (ZeroAcc) {
        #pragma unroll
        for (int m = 0; m < kMPerWarp; ++m) {
            #pragma unroll
            for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
                acc[m][nb][0] = 0.0f;
                acc[m][nb][1] = 0.0f;
                acc[m][nb][2] = 0.0f;
                acc[m][nb][3] = 0.0f;
            }
        }
    }

    const int num_k_tiles = k_tile_end - k_tile_start;
    if (num_k_tiles <= 0 || m_valid <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp / WarpsN;
    const int warp_n = warp % WarpsN;

    const int pair = FusedGateUp ? (N >> 1) : kCH;
    const int n0 = FusedGateUp ? (n_tile * kCH) : (n_tile * TileN);
    const int n_w = N;

    // Map logical SMEM weight column c in [0, TileN) to weight row in [0, N).
    auto col_to_wrow = [&](int c) -> int {
        if constexpr (!FusedGateUp) {
            return n0 + c;
        } else if constexpr (kNPairsPerWarp == 1) {
            // TileN == 64, WarpsN == 4: interleave 8 gate + 8 up per warp so 1 ldmatrix_x4
            // loads both the gate n-block (bf[0..1]) and up n-block (bf[2..3]).
            const int w_blk = c >> 4;
            const int in_blk = c & 15;
            const bool is_up = (in_blk >= 8);
            const int local_n = (w_blk << 3) + (in_blk & 7);
            return n0 + local_n + (is_up ? pair : 0);
        } else {
            return n0 + ((c < kCH) ? c : ((c - kCH) + pair));
        }
    };

    // Precompute compact load indices (avoid storing pointer arrays in registers!).
    const int ld_row0 = tid >> 2;
    const int ld_chunk = tid & 3;
    const int ld_chunk_bytes = ld_chunk << 4;
    const bool sc_a_ok = (tid < TileM) && (tid < m_valid);
    const uint8_t* as_ptr =
        sc_a_ok ? (a_scale + static_cast<int64_t>(row_base + tid) * ld_scale) : nullptr;

    const int k_code_max = K >> Policy::kCodeShiftA;
    const int k_b_code_max = K >> Policy::kCodeShiftB;
    const int ld_b_code = K >> Policy::kCodeShiftB;
    const int k_scale_max = K >> Policy::kScaleShift;
    const bool k_is_aligned = ((K & (Policy::kStageK - 1)) == 0);

    auto load_stage_fast = [&](int slot, int k_tile_idx) {
        uint8_t* st = smem + slot * kSB;
        const int k_code_off = k_tile_idx * kNvFp4CodeBytesStage;
        const int k_b_code_off = Policy::kIsW4A8 ? (k_tile_idx * 32) : k_code_off;
        const int k_scale_off = k_tile_idx * kScaleBytesStage;

        #pragma unroll
        for (int i = 0; i < kAIters; ++i) {
            const int r = ld_row0 + i * kRowsPerIter;
            if (r < TileM && r < m_valid) {
                cp_async_cg_16_fast(
                    st + (nvfp4_swz(r, ld_chunk) << 4),
                    a_code + static_cast<int64_t>(row_base + r) * ld_code + ld_chunk_bytes +
                        k_code_off);
            }
        }
        #pragma unroll
        for (int j = 0; j < kBIters; ++j) {
            const int c = ld_row0 + j * kRowsPerIter;
            const int gn = col_to_wrow(c);
            if (gn < n_w) {
                if constexpr (Policy::kIsW4A8) {
                    if (ld_chunk < 2) {
                        cp_async_cg_16_fast(
                            st + kOffB + (nvfp4_swz(c, ld_chunk) << 4),
                            w_code_e + static_cast<int64_t>(gn) * ld_b_code + ld_chunk_bytes +
                                k_b_code_off);
                    }
                } else {
                    cp_async_cg_16_fast(
                        st + kOffB + (nvfp4_swz(c, ld_chunk) << 4),
                        w_code_e + static_cast<int64_t>(gn) * ld_b_code + ld_chunk_bytes +
                            k_b_code_off);
                }
            }
        }
        if (sc_a_ok) {
            copy_scale_stage<kScaleBytesStage>(
                st + kOffAS + tid * kNvFp4ScaleSlotBytes, as_ptr + k_scale_off);
        }
        constexpr int kBScIters = (TileN + kNumThreads - 1) / kNumThreads;
        #pragma unroll
        for (int j = 0; j < kBScIters; ++j) {
            const int c = tid + j * kNumThreads;
            if (c < TileN) {
                const int gn = col_to_wrow(c);
                if (gn < n_w) {
                    copy_scale_stage<kScaleBytesStage>(
                        st + kOffBS + nvfp4_w_slot(c),
                        w_scale_e + static_cast<int64_t>(gn) * ld_scale + k_scale_off);
                }
            }
        }
    };

    auto load_stage_tail = [&](int slot, int k_tile_idx) {
        uint8_t* st = smem + slot * kSB;
        const int k_code_off = k_tile_idx * kNvFp4CodeBytesStage;
        const int k_b_code_off = Policy::kIsW4A8 ? (k_tile_idx * 32) : k_code_off;
        const int k_scale_off = k_tile_idx * kScaleBytesStage;
        const bool chunk_in_k = (k_code_off + ld_chunk_bytes + 16 <= k_code_max);
        const bool b_chunk_in_k = (k_b_code_off + ld_chunk_bytes + 16 <= k_b_code_max);
        #pragma unroll 1
        for (int i = 0; i < kAIters; ++i) {
            const int r = ld_row0 + i * kRowsPerIter;
            if (r < TileM && r < m_valid) {
                cp_async_cg_16_pred(
                    st + (nvfp4_swz(r, ld_chunk) << 4),
                    a_code + static_cast<int64_t>(row_base + r) * ld_code + ld_chunk_bytes +
                        k_code_off,
                    chunk_in_k);
            }
        }
        #pragma unroll 1
        for (int j = 0; j < kBIters; ++j) {
            const int c = ld_row0 + j * kRowsPerIter;
            const int gn = col_to_wrow(c);
            if (gn < n_w) {
                if constexpr (Policy::kIsW4A8) {
                    if (ld_chunk < 2) {
                        cp_async_cg_16_pred(
                            st + kOffB + (nvfp4_swz(c, ld_chunk) << 4),
                            w_code_e + static_cast<int64_t>(gn) * ld_b_code + ld_chunk_bytes +
                                k_b_code_off,
                            b_chunk_in_k);
                    }
                } else {
                    cp_async_cg_16_pred(
                        st + kOffB + (nvfp4_swz(c, ld_chunk) << 4),
                        w_code_e + static_cast<int64_t>(gn) * ld_b_code + ld_chunk_bytes +
                            k_b_code_off,
                        b_chunk_in_k);
                }
            }
        }
        const bool sc_lo_ok = (k_scale_off + Policy::kScaleBytesPerStep <= k_scale_max);
        if (sc_a_ok) {
            uint32_t lo = 0u;
            if (sc_lo_ok) {
                if constexpr (kScaleBytesStage == 2) {
                    lo = static_cast<uint32_t>(as_ptr[k_scale_off]);
                } else if constexpr (kIsMx) {
                    lo = static_cast<uint32_t>(
                        *reinterpret_cast<const uint16_t*>(as_ptr + k_scale_off));
                } else {
                    lo = *reinterpret_cast<const uint32_t*>(as_ptr + k_scale_off);
                }
            }
            *reinterpret_cast<uint64_t*>(st + kOffAS + tid * kNvFp4ScaleSlotBytes) =
                static_cast<uint64_t>(lo);
        }
        constexpr int kBScIters = (TileN + kNumThreads - 1) / kNumThreads;
        #pragma unroll 1
        for (int j = 0; j < kBScIters; ++j) {
            const int c = tid + j * kNumThreads;
            if (c < TileN) {
                const int gn = col_to_wrow(c);
                if (gn < n_w) {
                    uint32_t lo = 0u;
                    if (sc_lo_ok) {
                        const uint8_t* src =
                            w_scale_e + static_cast<int64_t>(gn) * ld_scale + k_scale_off;
                        if constexpr (kScaleBytesStage == 2) {
                            lo = static_cast<uint32_t>(*src);
                        } else if constexpr (kIsMx) {
                            lo = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(src));
                        } else {
                            lo = *reinterpret_cast<const uint32_t*>(src);
                        }
                    }
                    *reinterpret_cast<uint64_t*>(st + kOffBS + nvfp4_w_slot(c)) =
                        static_cast<uint64_t>(lo);
                }
            }
        }
    };

    auto load_stage = [&](int slot, int k_tile_idx) {
        if (k_is_aligned || ((k_tile_idx + 1) * kNvFp4CodeBytesStage <= k_code_max)) {
            load_stage_fast(slot, k_tile_idx);
        } else {
            load_stage_tail(slot, k_tile_idx);
        }
    };

    // Warp MMA lane geometry & SMEM address precomputation.
    const int m0 = warp_m * (kMPerWarp * 16);
    const int g = lane >> 2;
    uint32_t live_mt = 0u;
    #pragma unroll
    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
        if (m0 + m_i * 16 < m_valid) {
            live_mt |= (1u << m_i);
        }
    }
    if constexpr (!FusedGateUp) {
        if (n0 + warp_n * (kNBlksPerWarp * 8) >= n_w) {
            live_mt = 0u;
        }
    } else {
        const int warp_out_col = n0 + warp_n * ((kNBlksPerWarp / 2) * 8);
        if (warp_out_col >= pair) {
            live_mt = 0u;
        }
    }

    auto b_base_fn = [&](int p) -> int {
        if constexpr (FusedGateUp && kNPairsPerWarp >= 2) {
            constexpr int kHalfPairs = kNPairsPerWarp / 2;
            return ((p < kHalfPairs) ? 0 : kCH) + warp_n * (kHalfPairs * 16) +
                   (p % kHalfPairs) * 16;
        } else {
            return warp_n * (kNPairsPerWarp * 16) + p * 16;
        }
    };

    const int mi = lane >> 3;
    const int ri = lane & 7;
    const int la_row = m0 + ri + ((mi & 1) << 3);
    const int la_chunk = mi >> 1;
    const int lb_off = ((mi >> 1) << 3) + ri;
    const uint32_t smem_base = smem_u32addr(smem);

    uint32_t a_at[2], b_at[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        a_at[s] = smem_base + (nvfp4_swz(la_row, 2 * s + la_chunk) << 4);
        b_at[s] = smem_base + kOffB + (nvfp4_swz(lb_off, 2 * s + (mi & 1)) << 4);
    }
    const uint8_t* sfa_at = smem + kOffAS + (m0 + g + ((lane & 1) << 3)) * kNvFp4ScaleSlotBytes;
    const uint8_t* sfb_at = smem + kOffBS + (g << 1) * kNvFp4ScaleSlotBytes;

    // Multi-stage cp.async prologue.
    #pragma unroll
    for (int p = 0; p < Stages - 1; ++p) {
        if (p < num_k_tiles) {
            load_stage(p, k_tile_start + p);
        }
        cp_async_commit_group();
    }

    int slot = 0;
    const bool all_m_live = (live_mt == ((1u << kMPerWarp) - 1u));
    for (int step = 0; step < num_k_tiles; ++step) {
        cp_async_wait_group<Stages - 2>();
        __syncthreads();

        const int next_step = step + (Stages - 1);
        if (next_step < num_k_tiles) {
            const int next_slot = (slot == 0) ? (Stages - 1) : (slot - 1);
            load_stage(next_slot, k_tile_start + next_step);
        }
        cp_async_commit_group();

        if (live_mt) {
            const int st = slot * kSB;
            if constexpr (kMPerWarp >= 4) {
                // 128x256 (1 CTA/SM, 255-reg budget): hoist bf[4][4] & sfb[4][2] across 4 m_i!
                uint64_t sfb[kNPairsPerWarp][2];
                #pragma unroll
                for (int p = 0; p < kNPairsPerWarp; ++p) {
                    nvfp4_lds_2u64(sfb[p], sfb_at + st + b_base_fn(p) * kNvFp4ScaleSlotBytes);
                }
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t bf[kNPairsPerWarp][4];
                    #pragma unroll
                    for (int p = 0; p < kNPairsPerWarp; ++p) {
                        if constexpr (Policy::kIsW4A8) {
                            uint32_t bf_raw_p[4];
                            nvfp4_ldmatrix_x4_u32(
                                bf_raw_p, b_at[0] + st + b_base_fn(p) * kNvFp4CodeBytesStage);
                            Policy::unpack_b_quad(bf_raw_p[s], bf[p][0], bf[p][1]);
                            Policy::unpack_b_quad(bf_raw_p[2 + s], bf[p][2], bf[p][3]);
                        } else {
                            nvfp4_ldmatrix_x4_u32(
                                bf[p], b_at[s] + st + b_base_fn(p) * kNvFp4CodeBytesStage);
                        }
                    }
                    const uint32_t a_s_base = a_at[s] + st;
                    const uint8_t* sfa_s_base = sfa_at + st;
                    #pragma unroll
                    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                        if (!all_m_live && !(live_mt & (1u << m_i))) {
                            continue;
                        }
                        uint32_t af[4];
                        nvfp4_ldmatrix_x4_u32(af, a_s_base + m_i * 16 * kNvFp4CodeBytesStage);
                        const uint64_t sfa_run =
                            nvfp4_lds_u64(sfa_s_base + m_i * 16 * kNvFp4ScaleSlotBytes);
                        const uint32_t sfa_s = Policy::extract_scale_u64(sfa_run, s);
                        #pragma unroll
                        for (int p = 0; p < kNPairsPerWarp; ++p) {
                            Policy::mma_inplace(
                                acc[m_i][2 * p], af, bf[p][0], bf[p][1], sfa_s,
                                Policy::extract_scale_u64(sfb[p][0], s));
                            Policy::mma_inplace(
                                acc[m_i][2 * p + 1], af, bf[p][2], bf[p][3], sfa_s,
                                Policy::extract_scale_u64(sfb[p][1], s));
                        }
                    }
                }
            } else {
                // 64x256 / 32x128 / 16x64 (2 CTAs/SM, 128-reg budget):
                // Hoist af[kMPerWarp][4] & sfa[kMPerWarp] outside p-loop so A is loaded ONCE
                // per s (not 4x!), while streaming bf[4] + sfb[2] per p -> 0 spills at 2 CTAs/SM!
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t af[kMPerWarp][4];
                    uint32_t sfa_s[kMPerWarp];
                    #pragma unroll
                    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                        if (all_m_live || (live_mt & (1u << m_i))) {
                            nvfp4_ldmatrix_x4_u32(
                                af[m_i], a_at[s] + st + m_i * 16 * kNvFp4CodeBytesStage);
                            sfa_s[m_i] = Policy::load_scale_step(
                                sfa_at + st + m_i * 16 * kNvFp4ScaleSlotBytes, s);
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < kNPairsPerWarp; ++p) {
                        uint32_t bf[4];
                        const int bb = b_base_fn(p);
                        if constexpr (Policy::kIsW4A8) {
                            uint32_t bf_raw[4];
                            nvfp4_ldmatrix_x4_u32(bf_raw, b_at[0] + st + bb * kNvFp4CodeBytesStage);
                            Policy::unpack_b_quad(bf_raw[s], bf[0], bf[1]);
                            Policy::unpack_b_quad(bf_raw[2 + s], bf[2], bf[3]);
                        } else {
                            nvfp4_ldmatrix_x4_u32(bf, b_at[s] + st + bb * kNvFp4CodeBytesStage);
                        }
                        const uint8_t* sfb_p = sfb_at + st + bb * kNvFp4ScaleSlotBytes;
                        const uint32_t sfb0 = Policy::load_scale_step(sfb_p, s);
                        const uint32_t sfb1 = Policy::load_scale_step(sfb_p + 8, s);
                        #pragma unroll
                        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                            if (!all_m_live && !(live_mt & (1u << m_i))) {
                                continue;
                            }
                            Policy::mma_inplace(
                                acc[m_i][2 * p], af[m_i], bf[0], bf[1], sfa_s[m_i], sfb0);
                            Policy::mma_inplace(
                                acc[m_i][2 * p + 1], af[m_i], bf[2], bf[3], sfa_s[m_i], sfb1);
                        }
                    }
                }
            }
        }
        slot = (slot == Stages - 1) ? 0 : (slot + 1);
    }
    cp_async_wait_group<0>();
}

// ---------------------------------------------------------------------------
// Zero-acc_smem Stream-K finish_unit_reg + Drivers (Dense & MoE)
// ---------------------------------------------------------------------------
namespace detail {

template <int TileM, int TileN, int WarpsM, int WarpsN>
__device__ __forceinline__ void store_reg_partial_cg(
    float* __restrict__ dst_global,
    const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4])
{
    constexpr int kMPerWarp = TileM / (WarpsM * 16);
    constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float4* dst4 = reinterpret_cast<float4*>(dst_global);
    int off4 = warp * (kMPerWarp * kNBlksPerWarp * 32) + lane;

    #pragma unroll
    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
        #pragma unroll
        for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
            __stcg(
                dst4 + off4,
                make_float4(acc[m_i][nb][0], acc[m_i][nb][1], acc[m_i][nb][2], acc[m_i][nb][3]));
            off4 += 32;
        }
    }
}

template <int TileM, int TileN, int WarpsM, int WarpsN, int FanIn>
__device__ __forceinline__ void load_merge_reg_partial_cg(
    const float* __restrict__ partial_acc,
    int slot_elems,
    const int* __restrict__ s_x,
    int cnt,
    float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4])
{
    constexpr int kMPerWarp = TileM / (WarpsM * 16);
    constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot_vec4 = slot_elems >> 2;
    const float4* base4 = reinterpret_cast<const float4*>(partial_acc);
    int off4 = warp * (kMPerWarp * kNBlksPerWarp * 32) + lane;

    #pragma unroll
    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
        #pragma unroll
        for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 1
            for (int k = 0; k < cnt; ++k) {
                const float4 v =
                    __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + off4);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            acc[m_i][nb][0] = sum.x;
            acc[m_i][nb][1] = sum.y;
            acc[m_i][nb][2] = sum.z;
            acc[m_i][nb][3] = sum.w;
            off4 += 32;
        }
    }
}

template <
    int TileM,
    int TileN,
    int WarpsM,
    int WarpsN,
    int FanIn,
    typename UnitT,
    typename WriteFinalReg>
__device__ __forceinline__ void finish_unit_reg(
    const UnitT& unit,
    int cta,
    int i0,
    int i1,
    int64_t p_u,
    int64_t W,
    int P,
    const StreamkWorkspace& ws,
    float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
    int* __restrict__ s_x,
    int& s_flag,
    int tid,
    int num_threads,
    WriteFinalReg&& write_final_reg)
{
    constexpr int kTileElems = TileM * TileN;
    const int c_u = i1 - i0 + 1;

    if (c_u == 1) {
        // Fast path: unit lives completely inside this CTA -> direct register epilogue!
        write_final_reg(unit, acc);
        return;
    }

    // Cut unit: spill warp registers directly to our global partial slot via __stcg.
    const int my_slot = partial_slot_of(cta, i0, p_u, W, P);
    float* my_dst = ws.partial_acc + static_cast<int64_t>(my_slot) * ws.slot_elems;
    store_reg_partial_cg<TileM, TileN, WarpsM, WarpsN>(my_dst, acc);
    if (tid == 0 && ws.tree_slots != nullptr) {
        ws.tree_slots[my_slot] = my_slot;
    }

    int n = cta - i0;
    int n_nodes = c_u;
    int span = 1;
    #pragma unroll 1
    for (int lvl = 1; n_nodes > 1; ++lvl) {
        const int grpn = n / FanIn;
        const int m0 = grpn * FanIn;
        const int cnt = (n_nodes - m0 < FanIn) ? (n_nodes - m0) : FanIn;
        const int first_cta = i0 + m0 * span;
        const int dst_slot = partial_slot_of(first_cta, i0, p_u, W, P);
        int* counter = ws.tree_counters + static_cast<int64_t>(dst_slot) * kTreeMaxLevels + lvl;

        if (!detail::tree_arrive(counter, cnt, &s_flag, tid)) {
            break;
        }

        const int n_next = (n_nodes + FanIn - 1) / FanIn;
        if (tid < FanIn) {
            s_x[tid] = (tid < cnt) ? partial_slot_of(i0 + (m0 + tid) * span, i0, p_u, W, P) : 0;
        }
        __syncthreads();

        if (n_next == 1) {
            load_merge_reg_partial_cg<TileM, TileN, WarpsM, WarpsN, FanIn>(
                ws.partial_acc, ws.slot_elems, s_x, cnt, acc);
            write_final_reg(unit, acc);
            break;
        }

        if (cnt > 1) {
            float* dst_global = ws.partial_acc + static_cast<int64_t>(dst_slot) * ws.slot_elems;
            constexpr int kVec4 = kTileElems / 4;
            const int slot_vec4 = ws.slot_elems / 4;
            const float4* base4 = reinterpret_cast<const float4*>(ws.partial_acc);
            float4* dst4 = reinterpret_cast<float4*>(dst_global);
            #pragma unroll 1
            for (int e = tid; e < kVec4; e += num_threads) {
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll 1
                for (int k = 0; k < cnt; ++k) {
                    const float4 v = __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + e);
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
                __stcg(dst4 + e, sum);
            }
        }
        n = grpn;
        n_nodes = n_next;
        span *= FanIn;
    }
}

}  // namespace detail

// Zero-acc_smem Hybrid DP + 1-Wave Stream-K Dense Driver (Register Epilogue).
// Full waves (and near-full waves >= 75% of P) run 100% Data-Parallel with zero
// partial_acc traffic; only small tail waves / low-unit regimes run Stream-K.
template <
    int TileM,
    int TileN,
    int TileK,
    int WarpsM,
    int WarpsN,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSliceReg,
    typename WriteFinalReg>
__device__ __forceinline__ void streamk_dense_drive_reg(
    int M,
    int N,
    int K,
    const StreamkWorkspace& ws,
    RunKSliceReg&& run_k_slice_reg,
    WriteFinalReg&& write_final_reg)
{
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    const int m_tiles = (M + TileM - 1) / TileM;
    const int n_tiles = (N + TileN - 1) / TileN;
    const int k_tiles = (K + TileK - 1) / TileK;
    const int total_units = m_tiles * n_tiles;
    if (total_units <= 0 || k_tiles <= 0) {
        return;
    }

    const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                          ? static_cast<int>(gridDim.x)
                          : ws.max_ctas;
    const int cta = static_cast<int>(blockIdx.x);
    if (max_p <= 0 || cta >= max_p) {
        return;
    }

    const int full_waves = total_units / max_p;
    const int rem_units = total_units - full_waves * max_p;
    int dp_units = 0;
    if (rem_units * 4 >= max_p * 3) {
        // Tail wave is >= 75% full: pure DP avoids partial_acc traffic completely.
        dp_units = total_units;
    } else if (full_waves >= 1) {
        dp_units = full_waves * max_p;
    }

    bool did_work = false;
    // Phase 1: Data-Parallel whole units (c_u == 1, zero partial_acc, zero atomics).
    for (int u = cta; u < dp_units; u += max_p) {
        if (did_work) {
            __syncthreads();
        }
        did_work = true;
        const int m_tile = u / n_tiles;
        const int n_tile = u % n_tiles;
        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const DenseUnit unit{
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < M) ? (m_start + TileM) : M,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };
        float acc[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4];
        run_k_slice_reg(unit, 0, k_tiles, acc);
        write_final_reg(unit, acc);
    }

    // Phase 2: 1-Wave Stream-K for remaining tail / low-unit work [dp_units, total_units).
    const int sk_units = total_units - dp_units;
    if (sk_units <= 0) {
        return;
    }
    const int W = sk_units * k_tiles;
    constexpr int kMinK = (TileM * TileN >= 16384) ? 6 : MinTilesPerCta;
    const int work_p = (W + kMinK - 1) / kMinK;
    const int clamped_p = (work_p < W) ? work_p : W;
    // Cap split factor to <= 4 for large tiles (64x256 / 128x256) so partial_acc stays tiny.
    const int split_cap_p = (TileM * TileN >= 16384) ? (sk_units * 4) : max_p;
    int P = (max_p < clamped_p) ? max_p : clamped_p;
    if (P > split_cap_p) {
        P = split_cap_p;
    }
    if (P <= 0 || cta >= P) {
        return;
    }

    const int a0 = static_cast<int>(cta_start(cta, W, P));
    const int a1 = static_cast<int>(cta_start(cta + 1, W, P));
    if (a1 <= a0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int num_threads = static_cast<int>(blockDim.x);
    __shared__ int s_x[FanIn];
    __shared__ int s_flag;

    int pos = a0;
    while (pos < a1) {
        if (did_work) {
            __syncthreads();
        }
        did_work = true;
        const int sk_u = pos / k_tiles;
        const int p_u = sk_u * k_tiles;
        const int s0 = pos - p_u;
        const int rem = a1 - p_u;
        const int s1 = (rem < k_tiles) ? rem : k_tiles;

        const int unit_idx = dp_units + sk_u;
        const int m_tile = unit_idx / n_tiles;
        const int n_tile = unit_idx % n_tiles;
        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const DenseUnit unit{
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < M) ? (m_start + TileM) : M,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };

        float acc[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4];
        run_k_slice_reg(unit, s0, s1, acc);

        const int i0 = cta_of(p_u, W, P);
        const int i1 = cta_of(p_u + k_tiles - 1, W, P);
        detail::finish_unit_reg<TileM, TileN, WarpsM, WarpsN, FanIn>(
            unit, cta, i0, i1, p_u, W, P, ws, acc, s_x, s_flag, tid, num_threads, write_final_reg);

        pos = p_u + s1;
    }
}

// Zero-acc_smem Grouped-MoE 1-Wave Stream-K Driver (Register Epilogue).
template <
    int TileM,
    int TileN,
    int TileK,
    int WarpsM,
    int WarpsN,
    int FanIn = kDefaultFanIn,
    int MinTilesPerCta = 1,
    typename RunKSliceReg,
    typename WriteFinalReg>
__device__ __forceinline__ void streamk_moe_drive_reg(
    const int32_t* __restrict__ expert_offsets,
    int num_experts,
    int N,
    int K,
    const StreamkWorkspace& ws,
    RunKSliceReg&& run_k_slice_reg,
    WriteFinalReg&& write_final_reg)
{
    if (num_experts <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const int n_tiles = (N + TileN - 1) / TileN;
    const int k_tiles = (K + TileK - 1) / TileK;
    const int64_t nk_tiles = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(k_tiles);
    if (nk_tiles <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int num_threads = static_cast<int>(blockDim.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (num_threads + 31) >> 5;

    __shared__ long long s_wsum[32];
    __shared__ long long s_start[2];
    __shared__ int s_x[FanIn];
    __shared__ int s_flag;

    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += num_threads) {
        const int tok_cnt = expert_offsets[e + 1] - expert_offsets[e];
        if (tok_cnt > 0) {
            my_m_tiles += (tok_cnt + TileM - 1) / TileM;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_m_tiles += __shfl_xor_sync(0xffffffffu, my_m_tiles, o);
    }
    if (lane == 0) {
        s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    long long total_m_tiles = 0;
    for (int w_i = 0; w_i < num_warps; ++w_i) {
        total_m_tiles += s_wsum[w_i];
    }
    const int64_t W = static_cast<int64_t>(total_m_tiles) * nk_tiles;
    if (W <= 0) {
        return;
    }

    const int max_p = (gridDim.x < static_cast<unsigned int>(ws.max_ctas))
                          ? static_cast<int>(gridDim.x)
                          : ws.max_ctas;
    const int total_units_i = static_cast<int>(total_m_tiles) * n_tiles;
    const bool whole_unit_dp = (total_units_i >= max_p);
    constexpr int kMinK = (TileM * TileN >= 16384) ? 6 : MinTilesPerCta;
    const int64_t work_p = (W + kMinK - 1) / kMinK;
    const int64_t clamped_p = (work_p < W) ? work_p : W;
    int P = whole_unit_dp
                ? max_p
                : static_cast<int>((static_cast<int64_t>(max_p) < clamped_p) ? max_p : clamped_p);
    const int cta = static_cast<int>(blockIdx.x);
    if (P <= 0 || cta >= P) {
        return;
    }

    const int64_t a0 = whole_unit_dp
                           ? (static_cast<int64_t>((static_cast<int64_t>(cta) * total_units_i) / P) *
                              k_tiles)
                           : cta_start(cta, W, P);
    const int64_t a1 =
        whole_unit_dp
            ? (static_cast<int64_t>((static_cast<int64_t>(cta + 1) * total_units_i) / P) * k_tiles)
            : cta_start(cta + 1, W, P);
    if (a1 <= a0) {
        return;
    }

    if (warp == 0) {
        int64_t run = 0;
        int64_t base = 0;
        int found = -1;
        for (int e0 = 0; e0 < num_experts && found < 0; e0 += 32) {
            const int ee = e0 + lane;
            int64_t ew = 0;
            if (ee < num_experts) {
                const int tok_cnt = expert_offsets[ee + 1] - expert_offsets[ee];
                if (tok_cnt > 0) {
                    ew = static_cast<int64_t>((tok_cnt + TileM - 1) / TileM) * nk_tiles;
                }
            }
            int64_t inc = ew;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int64_t y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) {
                    inc += y;
                }
            }
            const unsigned int hit = __ballot_sync(0xffffffffu, ew > 0 && (run + inc) > a0);
            if (hit) {
                const int l = __ffs(static_cast<int>(hit)) - 1;
                found = e0 + l;
                base = run + __shfl_sync(0xffffffffu, inc - ew, l);
            }
            run += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) {
            s_start[0] = found;
            s_start[1] = base;
        }
    }
    __syncthreads();

    __shared__ int s_meta[6];  // [0]=W_i, [1]=P, [2]=a0_i, [3]=a1_i, [4]=nk_i, [5]=k_tiles
    if (tid == 0) {
        s_meta[0] = static_cast<int>(W);
        s_meta[1] = P;
        s_meta[2] = static_cast<int>(a0);
        s_meta[3] = static_cast<int>(a1);
        s_meta[4] = static_cast<int>(nk_tiles);
        s_meta[5] = k_tiles;
    }
    __syncthreads();

    int e = static_cast<int>(s_start[0]);
    int e_base = static_cast<int>(s_start[1]);
    int tok_off = expert_offsets[e];
    int tok_cnt = expert_offsets[e + 1] - tok_off;
    int e_m_tiles = (tok_cnt + TileM - 1) / TileM;

    const int start_unit_in_e = (s_meta[2] - e_base) / s_meta[5];
    int m_tile = start_unit_in_e / n_tiles;
    int n_tile = start_unit_in_e % n_tiles;
    int pos = s_meta[2];

    while (pos < s_meta[3]) {
        if (pos > s_meta[2]) {
            __syncthreads();
        }
        const int kt = s_meta[5];
        const int unit_in_e = m_tile * n_tiles + n_tile;
        const int p_u = e_base + unit_in_e * kt;
        const int s0 = pos - p_u;
        const int rem = s_meta[3] - p_u;
        const int s1 = (rem < kt) ? rem : kt;

        const int m_start = m_tile * TileM;
        const int n_start = n_tile * TileN;
        const MoeUnit unit{
            e,
            tok_off,
            tok_cnt,
            m_tile,
            n_tile,
            m_start,
            (m_start + TileM < tok_cnt) ? (m_start + TileM) : tok_cnt,
            n_start,
            (n_start + TileN < N) ? (n_start + TileN) : N,
        };

        float acc[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4];
        run_k_slice_reg(unit, s0, s1, acc);

        if (s0 == 0 && s1 == kt) {
            write_final_reg(unit, acc);
        } else {
            const int W_i = s_meta[0];
            const int P_i = s_meta[1];
            const int i0 = cta_of(p_u, W_i, P_i);
            const int i1 = cta_of(p_u + kt - 1, W_i, P_i);
            detail::finish_unit_reg<TileM, TileN, WarpsM, WarpsN, FanIn>(
                unit, cta, i0, i1, p_u, W_i, P_i, ws, acc, s_x, s_flag, tid, num_threads,
                write_final_reg);
        }

        pos = p_u + s1;
        if (pos >= s_meta[3]) {
            break;
        }

        if (++n_tile >= n_tiles) {
            n_tile = 0;
            if (++m_tile >= e_m_tiles) {
                m_tile = 0;
                e_base += e_m_tiles * s_meta[4];
                do {
                    ++e;
                    tok_off = expert_offsets[e];
                    tok_cnt = expert_offsets[e + 1] - tok_off;
                } while (tok_cnt <= 0);
                e_m_tiles = (tok_cnt + TileM - 1) / TileM;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Direct-from-Register Vectorized BF16 Epilogues (Zero acc_smem)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void store_bf16_pair(
    __nv_bfloat16* dst, int64_t off, int n, int N_lim, float v0, float v1)
{
    if (n + 1 < N_lim && ((reinterpret_cast<uintptr_t>(dst + off) & 3u) == 0u)) {
        *reinterpret_cast<__nv_bfloat162*>(dst + off) = __floats2bfloat162_rn(v0, v1);
    } else {
        if (n < N_lim) {
            dst[off] = __float2bfloat16_rn(v0);
        }
        if (n + 1 < N_lim) {
            dst[off + 1] = __float2bfloat16_rn(v1);
        }
    }
}

__device__ __forceinline__ void red_add_bf162(__nv_bfloat16* dst, float v0, float v1)
{
    const __nv_bfloat162 val = __floats2bfloat162_rn(v0, v1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"
                 :: "l"(dst), "r"(bits)
                 : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst), val);
#else
    (void)dst;
    (void)val;
#endif
}

__device__ __forceinline__ void red_add_bf162_u32(__nv_bfloat16* dst, uint32_t bits)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"
                 :: "l"(dst), "r"(bits)
                 : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 val = *reinterpret_cast<const __nv_bfloat162*>(&bits);
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst), val);
#else
    (void)dst;
    (void)bits;
#endif
}

template <int TileM, int TileN, int WarpsM, int WarpsN>
struct RegStoreBf16Epilogue {
    __nv_bfloat16* out = nullptr;
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    const __nv_bfloat16* bias = nullptr;
    int N = 0;
    int M_total = 0;
    int w_groups = 1;
    int bias_stride = 0;
    float alpha = 1.0f;
    const int32_t* a_gs_idx = nullptr;

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        int row_base = unit.m_start;
        int expert = 0;
        if constexpr (requires { unit.tok_offset; }) {
            row_base += unit.tok_offset;
            expert = unit.expert_id;
        }
        const int n_base = unit.n_start + warp_n * (kNBlksPerWarp * 8) + 2 * t4;
        if (n_base >= N) {
            return;
        }
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;

        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            if (m_i >= m_per_warp_lim) {
                break;
            }
            const int r0 = m0 + m_i * 16 + g;
            const int r1 = r0 + 8;
            const bool v0_ok = (r0 < m_valid);
            const bool v1_ok = (r1 < m_valid);
            if (!__any_sync(0xffffffffu, v0_ok || v1_ok)) {
                continue;
            }
            if (!v0_ok && !v1_ok) {
                continue;
            }
            const int gr0 = row_base + r0;
            const int gr1 = row_base + r1;
            const int gs_r0 = (v0_ok && a_gs_idx != nullptr) ? a_gs_idx[gr0] : gr0;
            const int gs_r1 = (v1_ok && a_gs_idx != nullptr) ? a_gs_idx[gr1] : gr1;
            const float as0 = (v0_ok && a_gs != nullptr && gs_r0 >= 0) ? (a_gs[gs_r0] * alpha) : alpha;
            const float as1 = (v1_ok && a_gs != nullptr && gs_r1 >= 0) ? (a_gs[gs_r1] * alpha) : alpha;

            #pragma unroll
            for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
                const int n = n_base + (nb << 3);
                if (n >= N) {
                    break;
                }
                const float wg =
                    (w_gs != nullptr && w_groups > 1)
                        ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                        : wg_single;
                const float s0 = as0 * wg;
                const float s1 = as1 * wg;
                float b0 = 0.0f, b1 = 0.0f;
                if (bias != nullptr) {
                    const int64_t bo = static_cast<int64_t>(expert) * bias_stride + n;
                    b0 = __bfloat162float(bias[bo]);
                    b1 = (n + 1 < N) ? __bfloat162float(bias[bo + 1]) : 0.0f;
                }
                if (v0_ok) {
                    store_bf16_pair(
                        out, static_cast<int64_t>(gr0) * N + n, n, N,
                        acc[m_i][nb][0] * s0 + b0, acc[m_i][nb][1] * s0 + b1);
                }
                if (v1_ok) {
                    store_bf16_pair(
                        out, static_cast<int64_t>(gr1) * N + n, n, N,
                        acc[m_i][nb][2] * s1 + b0, acc[m_i][nb][3] * s1 + b1);
                }
            }
        }
    }
};

// Non-gated Clamped ReLU^2 epilogue for NemoChonk / Mistral 5 MoE w1:
//   relu((clamp_scale * tanh(x / clamp_scale)).to(bf16))^2
template <int TileM, int TileN, int WarpsM, int WarpsN>
struct RegClampedRelu2Bf16Epilogue {
    __nv_bfloat16* out = nullptr;
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    int N = 0;
    int M_total = 0;
    int w_groups = 1;
    float clamp_scale = 16.0f;

    __device__ __forceinline__ static float apply_clamped_relu2(float x, float cs, float inv_cs)
    {
        const float clamped = __bfloat162float(__float2bfloat16_rn(cs * tanhf(x * inv_cs)));
        const float r = (clamped > 0.0f) ? clamped : 0.0f;
        return r * r;
    }

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        int row_base = unit.m_start;
        int expert = 0;
        if constexpr (requires { unit.tok_offset; }) {
            row_base += unit.tok_offset;
            expert = unit.expert_id;
        }
        const int n_base = unit.n_start + warp_n * (kNBlksPerWarp * 8) + 2 * t4;
        if (n_base >= N) {
            return;
        }
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;
        const float cs = (clamp_scale > 0.0f) ? clamp_scale : 16.0f;
        const float inv_cs = 1.0f / cs;

        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            if (m_i >= m_per_warp_lim) {
                break;
            }
            const int r0 = m0 + m_i * 16 + g;
            const int r1 = r0 + 8;
            const bool v0_ok = (r0 < m_valid);
            const bool v1_ok = (r1 < m_valid);
            if (!__any_sync(0xffffffffu, v0_ok || v1_ok)) {
                continue;
            }
            if (!v0_ok && !v1_ok) {
                continue;
            }
            const int gr0 = row_base + r0;
            const int gr1 = row_base + r1;
            const float as0 = (v0_ok && a_gs != nullptr) ? a_gs[gr0] : 1.0f;
            const float as1 = (v1_ok && a_gs != nullptr) ? a_gs[gr1] : 1.0f;

            #pragma unroll
            for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
                const int n = n_base + (nb << 3);
                if (n >= N) {
                    break;
                }
                const float wg =
                    (w_gs != nullptr && w_groups > 1)
                        ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                        : wg_single;
                const float s0 = as0 * wg;
                const float s1 = as1 * wg;
                if (v0_ok) {
                    store_bf16_pair(
                        out, static_cast<int64_t>(gr0) * N + n, n, N,
                        apply_clamped_relu2(acc[m_i][nb][0] * s0, cs, inv_cs),
                        apply_clamped_relu2(acc[m_i][nb][1] * s0, cs, inv_cs));
                }
                if (v1_ok) {
                    store_bf16_pair(
                        out, static_cast<int64_t>(gr1) * N + n, n, N,
                        apply_clamped_relu2(acc[m_i][nb][2] * s1, cs, inv_cs),
                        apply_clamped_relu2(acc[m_i][nb][3] * s1, cs, inv_cs));
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Direct-from-Register Fused Clamped ReLU^2 + Per-32 MXFP8 (E4M3FN + UE8M0)
// Epilogue for Blackwell sm_120a MXFP4-W4A8 MoE w1.
// Eliminates intermediate BF16 write, separate streamk_mxfp8_quant_rows launch,
// and BF16 read between w1 and w2!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ep_ue8m0_inv(int b)
{
    if (b >= 254) {
        return __uint_as_float(0x00400000u);  // 2^-127
    }
    return __uint_as_float(static_cast<uint32_t>(254 - b) << 23);
}

__device__ __forceinline__ int ep_ue8m0_ceil(float t)
{
    if (!(t > 0.0f)) {
        return 0;
    }
    const uint32_t u = __float_as_uint(t);
    const uint32_t exp_bits = (u >> 23) & 0xffu;
    if (exp_bits == 0u) {
        return u > 0x00400000u ? 1 : 0;
    }
    const int E = static_cast<int>(exp_bits) - 127 + ((u & 0x7fffffu) != 0u ? 1 : 0);
    return E < -127 ? 0 : (E > 127 ? 254 : E + 127);
}

__device__ __forceinline__ uint16_t ep_cvt_f32x2_to_e4m3x2(float a, float b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    (void)a;
    (void)b;
    return 0u;
#endif
}

template <int TileM, int TileN, int WarpsM, int WarpsN>
struct RegClampedRelu2MxFp8Epilogue {
    uint8_t* out_code = nullptr;
    uint8_t* out_scale = nullptr;
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    int N = 0;
    int M_total = 0;
    int w_groups = 1;
    float clamp_scale = 16.0f;

    __device__ __forceinline__ static float apply_clamped_relu2_f32(float x, float cs, float inv_cs)
    {
        if (x <= 0.0f) {
            return 0.0f;
        }
        float t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_cs));
#else
        t = tanhf(x * inv_cs);
#endif
        const float c = cs * t;
        return c * c;
    }

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        static_assert(
            kNBlksPerWarp == 2 || (kNBlksPerWarp >= 4 && (kNBlksPerWarp % 4) == 0),
            "RegClampedRelu2MxFp8Epilogue requires kNBlksPerWarp == 2 or a multiple of 4");

        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        int row_base = unit.m_start;
        int expert = 0;
        if constexpr (requires { unit.tok_offset; }) {
            row_base += unit.tok_offset;
            expert = unit.expert_id;
        }
        const int n_warp_base = unit.n_start + warp_n * (kNBlksPerWarp * 8);
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;
        const float cs = (clamp_scale > 0.0f) ? clamp_scale : 16.0f;
        const float inv_cs = 1.0f / cs;
        const int scale_stride = N >> 5;

        if constexpr (kNBlksPerWarp >= 4) {
            // Pure register + quad-shuffle path (zero SMEM, zero __syncthreads):
            // Each warp owns kGroups32 = kNBlksPerWarp / 4 complete 32-column MXFP8 blocks.
            if (n_warp_base >= N) {
                return;
            }
            constexpr int kGroups32 = kNBlksPerWarp / 4;
            #pragma unroll
            for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                if (m_i >= m_per_warp_lim) {
                    break;
                }
                // Warp-uniform check: skip entire 16-row tile if out of bounds.
                if (m0 + m_i * 16 >= m_valid) {
                    break;
                }
                const int r0 = m0 + m_i * 16 + g;
                const int r1 = r0 + 8;
                const bool v0_ok = (r0 < m_valid);
                const bool v1_ok = (r1 < m_valid);
                const bool any_v1 = (m0 + m_i * 16 + 8 < m_valid);
                const int gr0 = row_base + r0;
                const int gr1 = row_base + r1;
                const float as0 = (v0_ok && a_gs != nullptr) ? a_gs[gr0] : 1.0f;
                const float as1 = (v1_ok && a_gs != nullptr) ? a_gs[gr1] : 1.0f;

                #pragma unroll
                for (int bg = 0; bg < kGroups32; ++bg) {
                    const int n_grp = n_warp_base + (bg << 5);
                    if (n_grp >= N) {
                        break;
                    }
                    // Row r0 (all 32 lanes participate in quad shuffles).
                    float y0[8];
                    float amax0 = 0.0f;
                    if (v0_ok) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int nb = (bg << 2) + j;
                            const int n = n_grp + (j << 3) + (t4 << 1);
                            const float wg =
                                (w_gs != nullptr && w_groups > 1)
                                    ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                                    : wg_single;
                            const float s0 = as0 * wg;
                            const float a0 = apply_clamped_relu2_f32(acc[m_i][nb][0] * s0, cs, inv_cs);
                            const float a1 = apply_clamped_relu2_f32(acc[m_i][nb][1] * s0, cs, inv_cs);
                            y0[2 * j] = a0;
                            y0[2 * j + 1] = a1;
                            amax0 = fmaxf(amax0, fmaxf(a0, a1));
                        }
                    }
                    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
                    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
                    if (v0_ok) {
                        const int sb = ep_ue8m0_ceil(amax0 * (1.0f / 448.0f));
                        const float inv = (amax0 > 0.0f) ? ep_ue8m0_inv(sb) : 0.0f;
                        const uint8_t sbyte = static_cast<uint8_t>(amax0 > 0.0f ? sb : 127);
                        uint8_t* dst_row = out_code + static_cast<int64_t>(gr0) * N + n_grp + (t4 << 1);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            *reinterpret_cast<uint16_t*>(dst_row + (j << 3)) =
                                ep_cvt_f32x2_to_e4m3x2(y0[2 * j] * inv, y0[2 * j + 1] * inv);
                        }
                        if (t4 == 0) {
                            out_scale[static_cast<int64_t>(gr0) * scale_stride + (n_grp >> 5)] = sbyte;
                        }
                    }

                    // Row r1 (warp-uniform guard: skipped completely when m_valid <= 8).
                    if (any_v1) {
                        float y1[8];
                        float amax1 = 0.0f;
                        if (v1_ok) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int nb = (bg << 2) + j;
                                const int n = n_grp + (j << 3) + (t4 << 1);
                                const float wg =
                                    (w_gs != nullptr && w_groups > 1)
                                        ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                                        : wg_single;
                                const float s1 = as1 * wg;
                                const float a0 = apply_clamped_relu2_f32(acc[m_i][nb][2] * s1, cs, inv_cs);
                                const float a1 = apply_clamped_relu2_f32(acc[m_i][nb][3] * s1, cs, inv_cs);
                                y1[2 * j] = a0;
                                y1[2 * j + 1] = a1;
                                amax1 = fmaxf(amax1, fmaxf(a0, a1));
                            }
                        }
                        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
                        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
                        if (v1_ok) {
                            const int sb = ep_ue8m0_ceil(amax1 * (1.0f / 448.0f));
                            const float inv = (amax1 > 0.0f) ? ep_ue8m0_inv(sb) : 0.0f;
                            const uint8_t sbyte = static_cast<uint8_t>(amax1 > 0.0f ? sb : 127);
                            uint8_t* dst_row = out_code + static_cast<int64_t>(gr1) * N + n_grp + (t4 << 1);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                *reinterpret_cast<uint16_t*>(dst_row + (j << 3)) =
                                    ep_cvt_f32x2_to_e4m3x2(y1[2 * j] * inv, y1[2 * j + 1] * inv);
                            }
                            if (t4 == 0) {
                                out_scale[static_cast<int64_t>(gr1) * scale_stride + (n_grp >> 5)] = sbyte;
                            }
                        }
                    }
                }
            }
        } else {
            // kNBlksPerWarp == 2 (16x64, WarpsM=1, WarpsN=4): each warp owns 16 cols;
            // adjacent warp pairs (warp_n, warp_n ^ 1) exchange 16-col amax via 256B SMEM.
            __shared__ float sh_amax[TileM][WarpsN];
            const bool warp_in_n = (n_warp_base < N);
            #pragma unroll
            for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                if (m_i >= m_per_warp_lim) {
                    break;
                }
                const int r0 = m0 + m_i * 16 + g;
                const int r1 = r0 + 8;
                const bool v0_ok = warp_in_n && (r0 < m_valid);
                const bool v1_ok = warp_in_n && (r1 < m_valid);
                const int gr0 = row_base + r0;
                const int gr1 = row_base + r1;
                const float as0 = (v0_ok && a_gs != nullptr) ? a_gs[gr0] : 1.0f;
                const float as1 = (v1_ok && a_gs != nullptr) ? a_gs[gr1] : 1.0f;

                float y0[4], y1[4];
                float amax0 = 0.0f, amax1 = 0.0f;
                if (v0_ok) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int n = n_warp_base + (j << 3) + (t4 << 1);
                        const float wg =
                            (w_gs != nullptr && w_groups > 1)
                                ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                                : wg_single;
                        const float s0 = as0 * wg;
                        const float a0 = apply_clamped_relu2_f32(acc[m_i][j][0] * s0, cs, inv_cs);
                        const float a1 = apply_clamped_relu2_f32(acc[m_i][j][1] * s0, cs, inv_cs);
                        y0[2 * j] = a0;
                        y0[2 * j + 1] = a1;
                        amax0 = fmaxf(amax0, fmaxf(a0, a1));
                    }
                }
                if (v1_ok) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int n = n_warp_base + (j << 3) + (t4 << 1);
                        const float wg =
                            (w_gs != nullptr && w_groups > 1)
                                ? w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)]
                                : wg_single;
                        const float s1 = as1 * wg;
                        const float a0 = apply_clamped_relu2_f32(acc[m_i][j][2] * s1, cs, inv_cs);
                        const float a1 = apply_clamped_relu2_f32(acc[m_i][j][3] * s1, cs, inv_cs);
                        y1[2 * j] = a0;
                        y1[2 * j + 1] = a1;
                        amax1 = fmaxf(amax1, fmaxf(a0, a1));
                    }
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
                if (t4 == 0) {
                    sh_amax[r0][warp_n] = amax0;
                    sh_amax[r1][warp_n] = amax1;
                }
                __syncthreads();
                amax0 = fmaxf(amax0, sh_amax[r0][warp_n ^ 1]);
                amax1 = fmaxf(amax1, sh_amax[r1][warp_n ^ 1]);

                if (v0_ok) {
                    const int sb = ep_ue8m0_ceil(amax0 * (1.0f / 448.0f));
                    const float inv = (amax0 > 0.0f) ? ep_ue8m0_inv(sb) : 0.0f;
                    const uint8_t sbyte = static_cast<uint8_t>(amax0 > 0.0f ? sb : 127);
                    uint8_t* dst_row = out_code + static_cast<int64_t>(gr0) * N + n_warp_base + (t4 << 1);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        *reinterpret_cast<uint16_t*>(dst_row + (j << 3)) =
                            ep_cvt_f32x2_to_e4m3x2(y0[2 * j] * inv, y0[2 * j + 1] * inv);
                    }
                    if ((warp_n & 1) == 0 && t4 == 0) {
                        out_scale[static_cast<int64_t>(gr0) * scale_stride + (n_warp_base >> 5)] = sbyte;
                    }
                }
                if (v1_ok) {
                    const int sb = ep_ue8m0_ceil(amax1 * (1.0f / 448.0f));
                    const float inv = (amax1 > 0.0f) ? ep_ue8m0_inv(sb) : 0.0f;
                    const uint8_t sbyte = static_cast<uint8_t>(amax1 > 0.0f ? sb : 127);
                    uint8_t* dst_row = out_code + static_cast<int64_t>(gr1) * N + n_warp_base + (t4 << 1);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        *reinterpret_cast<uint16_t*>(dst_row + (j << 3)) =
                            ep_cvt_f32x2_to_e4m3x2(y1[2 * j] * inv, y1[2 * j + 1] * inv);
                    }
                    if ((warp_n & 1) == 0 && t4 == 0) {
                        out_scale[static_cast<int64_t>(gr1) * scale_stride + (n_warp_base >> 5)] = sbyte;
                    }
                }
            }
        }
    }
};

template <int TileM, int TileN, int WarpsM, int WarpsN, bool Softcap = false, typename OutT = __nv_bfloat16>
struct RegFusedSiluMulBf16Epilogue {
    OutT* out = nullptr;
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    int pair = 0;  // N / 2 (intermediate_size)
    int w_groups = 1;
    float gate_cap = 0.0f;
    float up_cap = 0.0f;
    const int32_t* a_gs_idx = nullptr;

    __device__ __forceinline__ void store_pair(int64_t off, int n, float y0, float y1) const
    {
        if constexpr (std::is_same_v<OutT, float>) {
            if (n + 1 < pair) {
                *reinterpret_cast<float2*>(out + off) = make_float2(y0, y1);
            } else {
                out[off] = y0;
            }
        } else {
            store_bf16_pair(out, off, n, pair, y0, y1);
        }
    }

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        constexpr int kHalfNB = kNBlksPerWarp / 2;
        constexpr int kCH = TileN / 2;

        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        int row_base = unit.m_start;
        int expert = 0;
        if constexpr (requires { unit.tok_offset; }) {
            row_base += unit.tok_offset;
            expert = unit.expert_id;
        }
        const int n_base = unit.n_tile * kCH + warp_n * (kHalfNB * 8) + 2 * t4;
        if (n_base >= pair) {
            return;
        }
        const float wg_g =
            (w_gs != nullptr) ? w_gs[static_cast<int64_t>(expert) * w_groups] : 1.0f;
        const float wg_u =
            (w_gs != nullptr)
                ? w_gs[static_cast<int64_t>(expert) * w_groups + (w_groups > 1 ? 1 : 0)]
                : 1.0f;

        const float inv_gc = Softcap ? (1.0f / gate_cap) : 0.0f;
        const float inv_uc = Softcap ? (1.0f / up_cap) : 0.0f;
        auto apply_act = [&](float g_val, float u_val) -> float {
            const float sig = 1.0f / (1.0f + __expf(-g_val));
            if constexpr (Softcap) {
                const float sg = gate_cap * tanhf(g_val * inv_gc);
                const float su = up_cap * tanhf(u_val * inv_uc);
                return __fmul_rn(__fmul_rn(sg, sig), su);
            } else {
                return (g_val * sig) * u_val;
            }
        };

        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            if (m_i >= m_per_warp_lim) {
                break;
            }
            const int r0 = m0 + m_i * 16 + g;
            const int r1 = r0 + 8;
            const bool v0_ok = (r0 < m_valid);
            const bool v1_ok = (r1 < m_valid);
            if (!__any_sync(0xffffffffu, v0_ok || v1_ok)) {
                continue;
            }
            if (!v0_ok && !v1_ok) {
                continue;
            }
            const int gr0 = row_base + r0;
            const int gr1 = row_base + r1;
            const int gs_r0 = (v0_ok && a_gs_idx != nullptr) ? a_gs_idx[gr0] : gr0;
            const int gs_r1 = (v1_ok && a_gs_idx != nullptr) ? a_gs_idx[gr1] : gr1;
            const float as0 = (v0_ok && a_gs != nullptr && gs_r0 >= 0) ? a_gs[gs_r0] : 1.0f;
            const float as1 = (v1_ok && a_gs != nullptr && gs_r1 >= 0) ? a_gs[gs_r1] : 1.0f;
            const float sg0 = as0 * wg_g, su0 = as0 * wg_u;
            const float sg1 = as1 * wg_g, su1 = as1 * wg_u;

            #pragma unroll
            for (int nb = 0; nb < kHalfNB; ++nb) {
                const int n = n_base + (nb << 3);
                if (n >= pair) {
                    break;
                }
                if (v0_ok) {
                    const float y0 = apply_act(acc[m_i][nb][0] * sg0, acc[m_i][nb + kHalfNB][0] * su0);
                    const float y1 = apply_act(acc[m_i][nb][1] * sg0, acc[m_i][nb + kHalfNB][1] * su0);
                    store_pair(static_cast<int64_t>(gr0) * pair + n, n, y0, y1);
                }
                if (v1_ok) {
                    const float y0 = apply_act(acc[m_i][nb][2] * sg1, acc[m_i][nb + kHalfNB][2] * su1);
                    const float y1 = apply_act(acc[m_i][nb][3] * sg1, acc[m_i][nb + kHalfNB][3] * su1);
                    store_pair(static_cast<int64_t>(gr1) * pair + n, n, y0, y1);
                }
            }
        }
    }
};

// Self-contained NVFP4 quantization helpers for epilogue-fused SwiGLU -> NVFP4.
__device__ __forceinline__ float ep_ue4m3_value(int b)
{
    const int ex = b >> 3;
    const int m = b & 7;
    if (ex == 0) {
        return static_cast<float>(m) * (1.0f / 512.0f);
    }
    return __uint_as_float(
        (static_cast<uint32_t>(ex + 120) << 23) | (static_cast<uint32_t>(m) << 20));
}

__device__ __forceinline__ int ep_ue4m3_ceil(float t)
{
    if (!(t > 0.0f)) {
        return 0;
    }
    if (t >= 448.0f) {
        return 0x7e;
    }
    const uint32_t u = __float_as_uint(t);
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
    if (exp < -6) {
        const int m = static_cast<int>(ceilf(t * 512.0f));
        return m >= 8 ? 0x08 : (m < 1 ? 1 : m);
    }
    int E = exp;
    int m = static_cast<int>(((u & 0x7fffffu) + 0x0fffffu) >> 20);
    if (m == 8) {
        m = 0;
        ++E;
    }
    return E > 8 ? 0x7e : (((E + 7) << 3) | m);
}

__device__ __forceinline__ uint8_t ep_cvt_f32x2_to_e2m1x2(float a, float b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "mov.b16 %0, {byte0, 0};\n\t"
        "}\n"
        : "=h"(out)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(out);
#else
    auto q1 = [](float x) -> uint8_t {
        const uint8_t s = (x < 0.0f) ? 8u : 0u;
        const float ax = fabsf(x);
        uint8_t c;
        if (ax < 0.25f) c = 0u;
        else if (ax < 0.75f) c = 1u;
        else if (ax < 1.25f) c = 2u;
        else if (ax < 1.75f) c = 3u;
        else if (ax < 2.5f) c = 4u;
        else if (ax < 3.5f) c = 5u;
        else if (ax < 5.0f) c = 6u;
        else c = 7u;
        return s | c;
    };
    return static_cast<uint8_t>(q1(a) | (q1(b) << 4));
#endif
}

__device__ __forceinline__ float2 ep_cvt_e2m1x2_to_f32x2(uint8_t packed)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    uint16_t in = packed;
    asm("{\n\t"
        ".reg .b8 byte0, byte1;\n\t"
        "mov.b16 {byte0, byte1}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, byte0;\n\t"
        "}\n"
        : "=r"(h2)
        : "h"(in));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return make_float2(kLut[packed & 0xfu], kLut[(packed >> 4) & 0xfu]);
#endif
}

// Epilogue-fused SwiGLU -> NVFP4 (Terms=1 or Terms=2) quantizer (EpilogueMode=7).
// Eliminates mid BF16 HBM round-trip and separate quant_rows kernel.
// Each 4-lane quad (t4 = 0..3) holds all 16 elements of one NVFP4 block across
// (nb = 2*blk, nb = 2*blk + 1), reducing block amax in registers with 2 shuffles.
template <int TileM, int TileN, int WarpsM, int WarpsN, int Terms = 1>
struct RegFusedSiluMulNvFp4Epilogue {
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    uint8_t* out_code = nullptr;   // [Terms, M_total, pair/2]
    uint8_t* out_scale = nullptr;  // [Terms, M_total, pair/16]
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    int M_total = 0;
    int pair = 0;      // N / 2 (intermediate_size, multiple of 16)
    int w_groups = 1;
    float out_gs = 0.25f;
    const int32_t* a_gs_idx = nullptr;

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        constexpr int kHalfNB = kNBlksPerWarp / 2;
        constexpr int kBlocksPerWarp = kHalfNB / 2;  // 2 blocks of 16 cols per warp
        constexpr int kCH = TileN / 2;

        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        int row_base = unit.m_start;
        int expert = 0;
        if constexpr (requires { unit.tok_offset; }) {
            row_base += unit.tok_offset;
            expert = unit.expert_id;
        }
        const int col_warp0 = unit.n_tile * kCH + warp_n * (kHalfNB * 8);
        if (col_warp0 >= pair) {
            return;
        }
        const float wg_g =
            (w_gs != nullptr) ? w_gs[static_cast<int64_t>(expert) * w_groups] : 1.0f;
        const float wg_u =
            (w_gs != nullptr)
                ? w_gs[static_cast<int64_t>(expert) * w_groups + (w_groups > 1 ? 1 : 0)]
                : 1.0f;

        const float gs = (out_gs > 0.0f) ? out_gs : 0.25f;
        const float inv_gs_6 = 1.0f / (6.0f * gs);
        const int64_t code_stride = static_cast<int64_t>(pair >> 1);
        const int64_t scale_stride = static_cast<int64_t>(pair >> 4);
        const int64_t code_plane_stride = static_cast<int64_t>(M_total) * code_stride;
        const int64_t scale_plane_stride = static_cast<int64_t>(M_total) * scale_stride;

        auto quant_emit_block = [&](bool valid_row, int gr, int blk_idx, float y0, float y1,
                                    float y2, float y3) {
            const unsigned quad_mask = 0xfu << (g << 2);
            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(quad_mask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(quad_mask, amax, 2));

            int sb = ep_ue4m3_ceil(amax * inv_gs_6);
            float step = ep_ue4m3_value(sb) * gs;
            const float inv = (amax > 0.0f && step > 0.0f) ? (1.0f / step) : 0.0f;
            uint8_t b0 = ep_cvt_f32x2_to_e2m1x2(y0 * inv, y1 * inv);
            uint8_t b1 = ep_cvt_f32x2_to_e2m1x2(y2 * inv, y3 * inv);
            if constexpr (Terms == 1) {
                if (amax > 0.0f && sb > 1) {
                    const float2 q0 = ep_cvt_e2m1x2_to_f32x2(b0);
                    const float2 q1 = ep_cvt_e2m1x2_to_f32x2(b1);
                    float d0 = y0 - q0.x * step, d1 = y1 - q0.y * step;
                    float d2 = y2 - q1.x * step, d3 = y3 - q1.y * step;
                    float e_hi = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    e_hi += __shfl_xor_sync(quad_mask, e_hi, 1);
                    e_hi += __shfl_xor_sync(quad_mask, e_hi, 2);
                    const float lo_step = ep_ue4m3_value(sb - 1) * gs;
                    if (lo_step > 0.0f) {
                        const float lo_inv = 1.0f / lo_step;
                        const uint8_t lb0 = ep_cvt_f32x2_to_e2m1x2(y0 * lo_inv, y1 * lo_inv);
                        const uint8_t lb1 = ep_cvt_f32x2_to_e2m1x2(y2 * lo_inv, y3 * lo_inv);
                        const float2 lq0 = ep_cvt_e2m1x2_to_f32x2(lb0);
                        const float2 lq1 = ep_cvt_e2m1x2_to_f32x2(lb1);
                        float ld0 = y0 - lq0.x * lo_step, ld1 = y1 - lq0.y * lo_step;
                        float ld2 = y2 - lq1.x * lo_step, ld3 = y3 - lq1.y * lo_step;
                        float e_lo = ld0 * ld0 + ld1 * ld1 + ld2 * ld2 + ld3 * ld3;
                        e_lo += __shfl_xor_sync(quad_mask, e_lo, 1);
                        e_lo += __shfl_xor_sync(quad_mask, e_lo, 2);
                        if (e_lo < e_hi) {
                            --sb;
                            step = lo_step;
                            b0 = lb0;
                            b1 = lb1;
                        }
                    }
                }
            }
            const uint8_t sb_u8 = static_cast<uint8_t>(inv != 0.0f ? sb : 0);

            // Pack 4 quad bytes of b0 and b1 into two 32-bit stores (lane t4=0 writes b0, t4=1 writes b1).
            const int qbase = g << 2;
            const uint32_t w0 = (static_cast<uint32_t>(__shfl_sync(quad_mask, b0, qbase + 0))) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b0, qbase + 1)) << 8) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b0, qbase + 2)) << 16) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b0, qbase + 3)) << 24);
            const uint32_t w1 = (static_cast<uint32_t>(__shfl_sync(quad_mask, b1, qbase + 0))) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b1, qbase + 1)) << 8) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b1, qbase + 2)) << 16) |
                                (static_cast<uint32_t>(__shfl_sync(quad_mask, b1, qbase + 3)) << 24);

            const int64_t c_off =
                static_cast<int64_t>(gr) * code_stride + (static_cast<int64_t>(blk_idx) << 3);
            const int64_t s_off = static_cast<int64_t>(gr) * scale_stride + blk_idx;
            if (valid_row) {
                if (t4 == 0) {
                    *reinterpret_cast<uint32_t*>(out_code + c_off) = w0;
                    out_scale[s_off] = sb_u8;
                } else if (t4 == 1) {
                    *reinterpret_cast<uint32_t*>(out_code + c_off + 4) = w1;
                }
            }

            if constexpr (Terms == 2) {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                if (inv != 0.0f) {
                    const float2 q0 = ep_cvt_e2m1x2_to_f32x2(b0);
                    const float2 q1 = ep_cvt_e2m1x2_to_f32x2(b1);
                    r0 = y0 - q0.x * step;
                    r1 = y1 - q0.y * step;
                    r2 = y2 - q1.x * step;
                    r3 = y3 - q1.y * step;
                }
                float ramax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                ramax = fmaxf(ramax, __shfl_xor_sync(quad_mask, ramax, 1));
                ramax = fmaxf(ramax, __shfl_xor_sync(quad_mask, ramax, 2));

                int sb1 = ep_ue4m3_ceil(ramax * inv_gs_6);
                float step1 = ep_ue4m3_value(sb1) * gs;
                const float inv1 = (ramax > 0.0f && step1 > 0.0f) ? (1.0f / step1) : 0.0f;
                uint8_t b0_1 = ep_cvt_f32x2_to_e2m1x2(r0 * inv1, r1 * inv1);
                uint8_t b1_1 = ep_cvt_f32x2_to_e2m1x2(r2 * inv1, r3 * inv1);
                if (ramax > 0.0f && sb1 > 1) {
                    const float2 q0 = ep_cvt_e2m1x2_to_f32x2(b0_1);
                    const float2 q1 = ep_cvt_e2m1x2_to_f32x2(b1_1);
                    float d0 = r0 - q0.x * step1, d1 = r1 - q0.y * step1;
                    float d2 = r2 - q1.x * step1, d3 = r3 - q1.y * step1;
                    float e_hi = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    e_hi += __shfl_xor_sync(quad_mask, e_hi, 1);
                    e_hi += __shfl_xor_sync(quad_mask, e_hi, 2);
                    const float lo_step = ep_ue4m3_value(sb1 - 1) * gs;
                    if (lo_step > 0.0f) {
                        const float lo_inv = 1.0f / lo_step;
                        const uint8_t lb0 = ep_cvt_f32x2_to_e2m1x2(r0 * lo_inv, r1 * lo_inv);
                        const uint8_t lb1 = ep_cvt_f32x2_to_e2m1x2(r2 * lo_inv, r3 * lo_inv);
                        const float2 lq0 = ep_cvt_e2m1x2_to_f32x2(lb0);
                        const float2 lq1 = ep_cvt_e2m1x2_to_f32x2(lb1);
                        float ld0 = r0 - lq0.x * lo_step, ld1 = r1 - lq0.y * lo_step;
                        float ld2 = r2 - lq1.x * lo_step, ld3 = r3 - lq1.y * lo_step;
                        float e_lo = ld0 * ld0 + ld1 * ld1 + ld2 * ld2 + ld3 * ld3;
                        e_lo += __shfl_xor_sync(quad_mask, e_lo, 1);
                        e_lo += __shfl_xor_sync(quad_mask, e_lo, 2);
                        if (e_lo < e_hi) {
                            --sb1;
                            b0_1 = lb0;
                            b1_1 = lb1;
                        }
                    }
                }
                const uint8_t sb_u8_1 = static_cast<uint8_t>(inv1 != 0.0f ? sb1 : 0);

                const uint32_t w0_1 =
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b0_1, qbase + 0))) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b0_1, qbase + 1)) << 8) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b0_1, qbase + 2)) << 16) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b0_1, qbase + 3)) << 24);
                const uint32_t w1_1 =
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b1_1, qbase + 0))) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b1_1, qbase + 1)) << 8) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b1_1, qbase + 2)) << 16) |
                    (static_cast<uint32_t>(__shfl_sync(quad_mask, b1_1, qbase + 3)) << 24);

                if (valid_row) {
                    if (t4 == 0) {
                        *reinterpret_cast<uint32_t*>(out_code + code_plane_stride + c_off) = w0_1;
                        out_scale[scale_plane_stride + s_off] = sb_u8_1;
                    } else if (t4 == 1) {
                        *reinterpret_cast<uint32_t*>(out_code + code_plane_stride + c_off + 4) =
                            w1_1;
                    }
                }
            }
        };

        auto silu_mul = [](float gv, float uv) -> float {
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        #pragma unroll
        for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
            if (m_i >= m_per_warp_lim) {
                break;
            }
            const int r0 = m0 + m_i * 16 + g;
            const int r1 = r0 + 8;
            const bool v0_ok = (r0 < m_valid);
            const bool v1_ok = (r1 < m_valid);
            if (!__any_sync(0xffffffffu, v0_ok || v1_ok)) {
                continue;
            }
            const int gr0 = row_base + r0;
            const int gr1 = row_base + r1;
            const int gs_r0 = (v0_ok && a_gs_idx != nullptr) ? a_gs_idx[gr0] : gr0;
            const int gs_r1 = (v1_ok && a_gs_idx != nullptr) ? a_gs_idx[gr1] : gr1;
            const float as0 = (v0_ok && a_gs != nullptr && gs_r0 >= 0) ? a_gs[gs_r0] : 1.0f;
            const float as1 = (v1_ok && a_gs != nullptr && gs_r1 >= 0) ? a_gs[gs_r1] : 1.0f;
            const float sg0 = as0 * wg_g, su0 = as0 * wg_u;
            const float sg1 = as1 * wg_g, su1 = as1 * wg_u;

            #pragma unroll
            for (int blk = 0; blk < kBlocksPerWarp; ++blk) {
                const int col0 = col_warp0 + (blk << 4);
                if (col0 >= pair) {
                    break;
                }
                const int nb0 = 2 * blk;
                const int nb1 = nb0 + 1;
                const int blk_idx = col0 >> 4;
                {
                    const float y0 =
                        silu_mul(acc[m_i][nb0][0] * sg0, acc[m_i][nb0 + kHalfNB][0] * su0);
                    const float y1 =
                        silu_mul(acc[m_i][nb0][1] * sg0, acc[m_i][nb0 + kHalfNB][1] * su0);
                    const float y2 =
                        silu_mul(acc[m_i][nb1][0] * sg0, acc[m_i][nb1 + kHalfNB][0] * su0);
                    const float y3 =
                        silu_mul(acc[m_i][nb1][1] * sg0, acc[m_i][nb1 + kHalfNB][1] * su0);
                    quant_emit_block(v0_ok, gr0, blk_idx, y0, y1, y2, y3);
                }
                {
                    const float y0 =
                        silu_mul(acc[m_i][nb0][2] * sg1, acc[m_i][nb0 + kHalfNB][2] * su1);
                    const float y1 =
                        silu_mul(acc[m_i][nb0][3] * sg1, acc[m_i][nb0 + kHalfNB][3] * su1);
                    const float y2 =
                        silu_mul(acc[m_i][nb1][2] * sg1, acc[m_i][nb1 + kHalfNB][2] * su1);
                    const float y3 =
                        silu_mul(acc[m_i][nb1][3] * sg1, acc[m_i][nb1 + kHalfNB][3] * su1);
                    quant_emit_block(v1_ok, gr1, blk_idx, y0, y1, y2, y3);
                }
            }
        }
    }
};

template <int TileM, int TileN, int WarpsM, int WarpsN>
struct RegWeightedScatterAddBf16Epilogue {
    __nv_bfloat16* out = nullptr;
    const float* a_gs = nullptr;
    const float* w_gs = nullptr;
    const int32_t* token_ids = nullptr;
    const float* routing_weights = nullptr;
    int N = 0;
    int w_groups = 1;

    template <typename UnitT>
    __device__ __forceinline__ void operator()(
        const UnitT& unit,
        const float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
        int tid_override = -1,
        int m0_override = -1,
        int m_per_warp_lim = TileM / (WarpsM * 16)) const
    {
        constexpr int kMPerWarp = TileM / (WarpsM * 16);
        constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
        const int tid = (tid_override >= 0) ? tid_override : static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warp_m = warp / WarpsN;
        const int warp_n = warp % WarpsN;
        const int m0 = (m0_override >= 0) ? m0_override : (warp_m * (kMPerWarp * 16));
        const int g = lane >> 2;
        const int t4 = lane & 3;

        const int m_valid = unit.m_end - unit.m_start;
        const int row_base = unit.tok_offset + unit.m_start;
        const int expert = unit.expert_id;
        const int n_warp_base = unit.n_start + warp_n * (kNBlksPerWarp * 8);
        const int n_base = n_warp_base + 2 * t4;
        if (n_base >= N) {
            return;
        }
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;
        const bool out_vec2_ok =
            ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u) && ((N & 1) == 0);

        // Warp-coalesced 128B cache-line scatter-add fast path:
        // Transposes 8 rows x 64 cols (32 bf162s) in registers via 3-stage shfl_xor
        // so all 32 lanes issue 1 coalesced 128B red.add.bf16x2 per destination token row
        // (8x fewer L2 atomic cache-line transactions, 100% sector utilization, 0 SMEM).
        if constexpr (kNBlksPerWarp == 8) {
            if (out_vec2_ok && w_groups <= 1 && (n_warp_base + 64 <= N)) {
                const int col_lane = n_warp_base + (lane << 1);
                const bool b0 = (g & 1) != 0;
                const bool b1 = (g & 2) != 0;
                const bool b2 = (g & 4) != 0;

                auto emit_coalesced_8rows = [&](int dst, float sc, int m_i, int hi) {
                    if (!__any_sync(0xffffffffu, dst >= 0)) {
                        return;
                    }
                    uint32_t v[8];
                    #pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        const __nv_bfloat162 pair = __float22bfloat162_rn(
                            make_float2(acc[m_i][nb][hi] * sc, acc[m_i][nb][hi + 1] * sc));
                        v[nb] = *reinterpret_cast<const uint32_t*>(&pair);
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; k += 2) {
                        const uint32_t send = b0 ? v[k] : v[k + 1];
                        const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 4);
                        if (b0) v[k] = recv;
                        else v[k + 1] = recv;
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; k += 4) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint32_t send = b1 ? v[k + j] : v[k + j + 2];
                            const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 8);
                            if (b1) v[k + j] = recv;
                            else v[k + j + 2] = recv;
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t send = b2 ? v[k] : v[k + 4];
                        const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 16);
                        if (b2) v[k] = recv;
                        else v[k + 4] = recv;
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int dst_r = __shfl_sync(0xffffffffu, dst, r << 2);
                        if (dst_r >= 0) {
                            red_add_bf162_u32(
                                out + static_cast<int64_t>(dst_r) * N + col_lane, v[r]);
                        }
                    }
                };

                #pragma unroll
                for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                    if (m_i >= m_per_warp_lim) {
                        break;
                    }
                    const int r0 = m0 + m_i * 16 + g;
                    const int r1 = r0 + 8;
                    const int gr0 = row_base + r0;
                    const int gr1 = row_base + r1;
                    const int dst0 = (r0 < m_valid) ? token_ids[gr0] : -1;
                    const int dst1 = (r1 < m_valid) ? token_ids[gr1] : -1;
                    const float s0 =
                        (dst0 >= 0)
                            ? ((a_gs != nullptr ? a_gs[gr0] : 1.0f) *
                               (routing_weights != nullptr ? routing_weights[gr0] : 1.0f) *
                               wg_single)
                            : 0.0f;
                    const float s1 =
                        (dst1 >= 0)
                            ? ((a_gs != nullptr ? a_gs[gr1] : 1.0f) *
                               (routing_weights != nullptr ? routing_weights[gr1] : 1.0f) *
                               wg_single)
                            : 0.0f;
                    emit_coalesced_8rows(dst0, s0, m_i, 0);
                    emit_coalesced_8rows(dst1, s1, m_i, 2);
                }
                return;
            }
        }

        auto emit_rows = [&](auto vec2_fast_tag) {
            constexpr bool kVec2Fast = decltype(vec2_fast_tag)::value;
            #pragma unroll
            for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                if (m_i >= m_per_warp_lim) {
                    break;
                }
                const int r0 = m0 + m_i * 16 + g;
                const int r1 = r0 + 8;
                const int gr0 = row_base + r0;
                const int gr1 = row_base + r1;
                const int dst0 = (r0 < m_valid) ? token_ids[gr0] : -1;
                const int dst1 = (r1 < m_valid) ? token_ids[gr1] : -1;
                if (dst0 < 0 && dst1 < 0) {
                    continue;
                }
                const float rw0 =
                    (dst0 >= 0)
                        ? ((a_gs != nullptr ? a_gs[gr0] : 1.0f) *
                           (routing_weights != nullptr ? routing_weights[gr0] : 1.0f))
                        : 0.0f;
                const float rw1 =
                    (dst1 >= 0)
                        ? ((a_gs != nullptr ? a_gs[gr1] : 1.0f) *
                           (routing_weights != nullptr ? routing_weights[gr1] : 1.0f))
                        : 0.0f;
                __nv_bfloat16* p0 =
                    (dst0 >= 0) ? (out + static_cast<int64_t>(dst0) * N + n_base) : nullptr;
                __nv_bfloat16* p1 =
                    (dst1 >= 0) ? (out + static_cast<int64_t>(dst1) * N + n_base) : nullptr;
                const float s0_single = rw0 * wg_single;
                const float s1_single = rw1 * wg_single;

                #pragma unroll
                for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
                    const int col_off = nb << 3;
                    const int n = n_base + col_off;
                    if (n >= N) {
                        break;
                    }
                    const float s0 =
                        (w_gs != nullptr && w_groups > 1)
                            ? (rw0 * w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)])
                            : s0_single;
                    const float s1 =
                        (w_gs != nullptr && w_groups > 1)
                            ? (rw1 * w_gs[static_cast<int64_t>(expert) * w_groups + (n / per_group)])
                            : s1_single;
                    if (p0 != nullptr) {
                        __nv_bfloat16* q0 = p0 + col_off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        if constexpr (kVec2Fast) {
                            red_add_bf162(q0, acc[m_i][nb][0] * s0, acc[m_i][nb][1] * s0);
                        } else if (n + 1 < N && ((reinterpret_cast<uintptr_t>(q0) & 3u) == 0u)) {
                            red_add_bf162(q0, acc[m_i][nb][0] * s0, acc[m_i][nb][1] * s0);
                        } else {
                            atomicAdd(q0, __float2bfloat16_rn(acc[m_i][nb][0] * s0));
                            if (n + 1 < N) {
                                atomicAdd(q0 + 1, __float2bfloat16_rn(acc[m_i][nb][1] * s0));
                            }
                        }
#endif
                    }
                    if (p1 != nullptr) {
                        __nv_bfloat16* q1 = p1 + col_off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        if constexpr (kVec2Fast) {
                            red_add_bf162(q1, acc[m_i][nb][2] * s1, acc[m_i][nb][3] * s1);
                        } else if (n + 1 < N && ((reinterpret_cast<uintptr_t>(q1) & 3u) == 0u)) {
                            red_add_bf162(q1, acc[m_i][nb][2] * s1, acc[m_i][nb][3] * s1);
                        } else {
                            atomicAdd(q1, __float2bfloat16_rn(acc[m_i][nb][2] * s1));
                            if (n + 1 < N) {
                                atomicAdd(q1 + 1, __float2bfloat16_rn(acc[m_i][nb][3] * s1));
                            }
                        }
#endif
                    }
                }
            }
        };
        if (out_vec2_ok) {
            emit_rows(std::true_type{});
        } else {
            emit_rows(std::false_type{});
        }
    }
};

// ===========================================================================
// Blackwell sm_120a 3D-TMA + Warp-Specialized (4 Producer + 8 Consumer) Core
// ===========================================================================
struct alignas(64) NvFp4TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(NvFp4TmaDesc) == sizeof(CUtensorMap), "NvFp4TmaDesc must match CUtensorMap");

__device__ __forceinline__ void tma_mbar_init(uint64_t* b, uint32_t n)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32addr(b)), "r"(n)
                 : "memory");
#else
    (void)b;
    (void)n;
#endif
}

__device__ __forceinline__ void tma_mbar_wait(uint64_t* b, uint32_t phase)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile(
        "{\n.reg .pred done;\nwait_loop_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
        :: "r"(smem_u32addr(b)), "r"(phase), "r"(0x989680u)
        : "memory");
#else
    (void)b;
    (void)phase;
#endif
}

__device__ __forceinline__ void tma_mbar_arrive(uint64_t* b)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32addr(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void tma_mbar_expect_tx(uint64_t* b, uint32_t bytes)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32addr(b)), "r"(bytes)
                 : "memory");
#else
    (void)b;
    (void)bytes;
#endif
}

__device__ __forceinline__ void tma_cp_mbar_arrive(uint64_t* b)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                 :: "r"(smem_u32addr(b))
                 : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void tma_fence_async_reads()
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar)
{
#if ARBI_STREAMK_HAS_NVFP4_MMA
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(smem_u32addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32addr(bar))
        : "memory");
#else
    (void)dst;
    (void)map;
    (void)c0;
    (void)c1;
    (void)c2;
    (void)bar;
#endif
}

__device__ __forceinline__ void bar_sync_256()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("bar.sync 1, 256;" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void bar_sync_128()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("bar.sync 2, 128;" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int N, class F>
__device__ __forceinline__ void tma_with_live(int live, F&& f)
{
    if (live >= N) {
        f(std::integral_constant<int, N>{});
    } else if constexpr (N > 1) {
        tma_with_live<N - 1>(live, f);
    }
}

template <int TileM, int NS, int TileN = 256>
struct alignas(128) NvFp4TmaShared {
    static_assert(
        TileM == 32 || TileM == 64 || TileM == 128,
        "NvFp4TmaShared supports TileM = 32, 64, or 128");
    static_assert(
        TileN == 64 || TileN == 128 || TileN == 256,
        "NvFp4TmaShared supports TileN = 64, 128, or 256");
    static_assert(NS == 3 || NS == 4, "NvFp4TmaShared supports NS = 3 or 4");
    static constexpr int kStages = NS;
    static constexpr int kTileM = TileM;
    static constexpr int kTileN = TileN;

    alignas(128) uint8_t a_codes[NS][TileM * kNvFp4CodeBytesStage];
    alignas(128) uint8_t b_codes[NS][TileN * kNvFp4CodeBytesStage];
    alignas(16) uint8_t a_scales[NS][TileM * kNvFp4ScaleSlotBytes];
    union {
        alignas(128) uint8_t tma[4][TileN * 16];             // 4 slots x 16B/row
        alignas(16) uint8_t cp[NS][TileN * kNvFp4ScaleSlotBytes];
    } b_scales;
    alignas(8) uint64_t full[NS];
    alignas(8) uint64_t empty[NS];
    alignas(16) int s_x[kDefaultFanIn];
    int s_flag;
    int s_meta[6];
    int s_prod_u;
    int s_stage_u[NS];
    long long s_wsum[16];
    long long s_start[2];
};

static_assert(sizeof(NvFp4TmaShared<128, 3, 256>) <= 99 * 1024, "NvFp4TmaShared<128,3,256> <= 99 KiB");
static_assert(sizeof(NvFp4TmaShared<128, 3, 128>) <= 99 * 1024, "NvFp4TmaShared<128,3,128> <= 99 KiB");
static_assert(sizeof(NvFp4TmaShared<128, 3, 64>) <= 99 * 1024, "NvFp4TmaShared<128,3,64> <= 99 KiB");
static_assert(sizeof(NvFp4TmaShared<64, 3, 256>) <= 99 * 1024, "NvFp4TmaShared<64,3,256> <= 99 KiB");
static_assert(sizeof(NvFp4TmaShared<64, 3, 64>) <= 99 * 1024, "NvFp4TmaShared<64,3,64> <= 99 KiB");
static_assert(sizeof(NvFp4TmaShared<32, 3, 256>) <= 99 * 1024, "NvFp4TmaShared<32,3,256> <= 99 KiB");

constexpr int kMoeSmemMaxExperts = 512;

// All-TMA (a_code + b_code + a_scale + b_scale) shared memory layout for
// streamk_nvfp4_tma_moe_dp_fast_kernel:
//   - Terms=1: NS=3 stages, a_scales[3][TileM * 16], b_scales[3][256 * 16]
//   - Terms=2: TileM=32/64 uses NS=3, TileM=128 uses NS=2; both terms in same stage
//     so B codes & scales are loaded ONCE per K-step and reused across both terms.
template <int TileM, int NS, int Terms>
struct alignas(128) NvFp4TmaMoeDpShared {
    static_assert(TileM == 32 || TileM == 64 || TileM == 128);
    static_assert(NS == 2 || NS == 3);
    static_assert(Terms == 1 || Terms == 2);
    static constexpr int kStages = NS;
    static constexpr int kTileM = TileM;
    static constexpr int kTileN = 256;
    static constexpr int kTerms = Terms;

    alignas(128) uint8_t a_codes[NS][Terms * TileM * kNvFp4CodeBytesStage];
    alignas(128) uint8_t b_codes[NS][kTileN * kNvFp4CodeBytesStage];
    alignas(128) uint8_t a_scales[NS][Terms * TileM * 16];
    alignas(128) uint8_t b_scales[NS][kTileN * 16];
    alignas(8) uint64_t full[NS];
    alignas(8) uint64_t empty[NS];
    long long s_wsum[16];
    int s_eoff[kMoeSmemMaxExperts];
    uint16_t s_eorder[Terms == 2 ? kMoeSmemMaxExperts : 1];
};

static_assert(sizeof(NvFp4TmaMoeDpShared<128, 3, 1>) <= 99 * 1024, "DpShared<128,3,1> <= 99 KiB");
static_assert(sizeof(NvFp4TmaMoeDpShared<64, 3, 1>) <= 99 * 1024, "DpShared<64,3,1> <= 99 KiB");
static_assert(sizeof(NvFp4TmaMoeDpShared<32, 3, 1>) <= 99 * 1024, "DpShared<32,3,1> <= 99 KiB");
static_assert(sizeof(NvFp4TmaMoeDpShared<128, 2, 2>) <= 99 * 1024, "DpShared<128,2,2> <= 99 KiB");
static_assert(sizeof(NvFp4TmaMoeDpShared<64, 3, 2>) <= 99 * 1024, "DpShared<64,3,2> <= 99 KiB");
static_assert(sizeof(NvFp4TmaMoeDpShared<32, 3, 2>) <= 99 * 1024, "DpShared<32,3,2> <= 99 KiB");

namespace detail {

// Consumer-only (256 threads) Stream-K finish_unit using bar.sync 1, 256 (never __syncthreads!).
template <
    int TileM,
    int TileN,
    int WarpsM,
    int WarpsN,
    int FanIn,
    typename UnitT,
    typename WriteFinalReg>
__device__ __forceinline__ void finish_unit_reg_256(
    const UnitT& unit,
    int cta,
    int i0,
    int i1,
    int64_t p_u,
    int64_t W,
    int P,
    const StreamkWorkspace& ws,
    float (&acc)[TileM / (WarpsM * 16)][TileN / (WarpsN * 8)][4],
    int* __restrict__ s_x,
    int& s_flag,
    int ct,
    WriteFinalReg&& write_final_reg)
{
    constexpr int kTileElems = TileM * TileN;
    constexpr int kMPerWarp = TileM / (WarpsM * 16);
    constexpr int kNBlksPerWarp = TileN / (WarpsN * 8);
    constexpr int kNumConsumers = 256;
    const int c_u = i1 - i0 + 1;

    if (c_u == 1) {
        write_final_reg(unit, acc, ct);
        return;
    }

    const int lane = ct & 31;
    const int warp = ct >> 5;
    const int my_slot = partial_slot_of(cta, i0, p_u, W, P);
    float4* dst4 = reinterpret_cast<float4*>(
        ws.partial_acc + static_cast<int64_t>(my_slot) * ws.slot_elems);
    int off4 = warp * (kMPerWarp * kNBlksPerWarp * 32) + lane;
    #pragma unroll
    for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
        #pragma unroll
        for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
            __stcg(
                dst4 + off4,
                make_float4(acc[m_i][nb][0], acc[m_i][nb][1], acc[m_i][nb][2], acc[m_i][nb][3]));
            off4 += 32;
        }
    }
    if (ct == 0 && ws.tree_slots != nullptr) {
        ws.tree_slots[my_slot] = my_slot;
    }

    int n = cta - i0;
    int n_nodes = c_u;
    int span = 1;
    #pragma unroll 1
    for (int lvl = 1; n_nodes > 1; ++lvl) {
        const int grpn = n / FanIn;
        const int m0 = grpn * FanIn;
        const int cnt = (n_nodes - m0 < FanIn) ? (n_nodes - m0) : FanIn;
        const int first_cta = i0 + m0 * span;
        const int dst_slot = partial_slot_of(first_cta, i0, p_u, W, P);
        int* counter = ws.tree_counters + static_cast<int64_t>(dst_slot) * kTreeMaxLevels + lvl;

        __threadfence();
        bar_sync_256();
        if (ct == 0) {
            const int prev = atomicAdd(counter, 1);
            const int is_last = (prev == cnt - 1) ? 1 : 0;
            if (is_last) {
                atomicExch(counter, 0);
            }
            s_flag = is_last;
        }
        bar_sync_256();
        if (!s_flag) {
            break;
        }
        __threadfence();

        const int n_next = (n_nodes + FanIn - 1) / FanIn;
        if (ct < FanIn) {
            s_x[ct] = (ct < cnt) ? partial_slot_of(i0 + (m0 + ct) * span, i0, p_u, W, P) : 0;
        }
        bar_sync_256();

        if (n_next == 1) {
            const int slot_vec4 = ws.slot_elems >> 2;
            const float4* base4 = reinterpret_cast<const float4*>(ws.partial_acc);
            int m_off4 = warp * (kMPerWarp * kNBlksPerWarp * 32) + lane;
            #pragma unroll
            for (int m_i = 0; m_i < kMPerWarp; ++m_i) {
                #pragma unroll
                for (int nb = 0; nb < kNBlksPerWarp; ++nb) {
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll 1
                    for (int k = 0; k < cnt; ++k) {
                        const float4 v =
                            __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + m_off4);
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                    acc[m_i][nb][0] = sum.x;
                    acc[m_i][nb][1] = sum.y;
                    acc[m_i][nb][2] = sum.z;
                    acc[m_i][nb][3] = sum.w;
                    m_off4 += 32;
                }
            }
            write_final_reg(unit, acc, ct);
            break;
        }

        if (cnt > 1) {
            float4* dst_g4 = reinterpret_cast<float4*>(
                ws.partial_acc + static_cast<int64_t>(dst_slot) * ws.slot_elems);
            constexpr int kVec4 = kTileElems / 4;
            const int slot_vec4 = ws.slot_elems >> 2;
            const float4* base4 = reinterpret_cast<const float4*>(ws.partial_acc);
            #pragma unroll 1
            for (int e = ct; e < kVec4; e += kNumConsumers) {
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll 1
                for (int k = 0; k < cnt; ++k) {
                    const float4 v = __ldcg(base4 + static_cast<int64_t>(s_x[k]) * slot_vec4 + e);
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
                __stcg(dst_g4 + e, sum);
            }
        }
        n = grpn;
        n_nodes = n_next;
        span *= FanIn;
    }
}

}  // namespace detail

}  // namespace arbi::streamk
