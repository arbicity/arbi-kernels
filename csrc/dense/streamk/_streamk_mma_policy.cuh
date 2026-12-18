// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Tensor Core MMA policies and async copy primitives for 1-Wave Stream-K:
// - MmaPolicyFp16: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (skinny verify M <= 16)
// - MmaPolicyBf16: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (skinny verify M <= 16)
// - MmaPolicyInt8: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (wide verify M > 16 & prefill)
// - Async copy helpers: cp.async (sm_80+) and Blackwell TMA cp.async.bulk + mbarrier (sm_120+)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace arbi::streamk {

// ---------------------------------------------------------------------------
// Shared-memory address conversion helper
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

// ---------------------------------------------------------------------------
// Async copy helpers: cp.async (sm_80+)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src, bool pred = true)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32addr(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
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

__device__ __forceinline__ void cp_async_commit_group()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Blackwell TMA cp.async.bulk & mbarrier helpers (sm_120+)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count)
{
    const uint32_t addr = smem_u32addr(mbar);
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(addr), "r"(arrive_count)
        : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes)
{
    const uint32_t addr = smem_u32addr(mbar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(addr), "r"(tx_bytes)
        : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase)
{
    const uint32_t addr = smem_u32addr(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra.uni LAB_WAIT;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory");
}

__device__ __forceinline__ void tma_cp_async_bulk_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar)
{
    const uint32_t dst = smem_u32addr(smem_dst);
    const uint32_t mbar_addr = smem_u32addr(mbar);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tma_cp_async_bulk_2d(
    void* smem_dst, const void* tensor_map, int32_t coord0, int32_t coord1, uint64_t* mbar)
{
    const uint32_t dst = smem_u32addr(smem_dst);
    const uint32_t mbar_addr = smem_u32addr(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar_addr)
        : "memory");
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// ---------------------------------------------------------------------------
// ldmatrix helpers (sm_80+)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

// ---------------------------------------------------------------------------
// Common m16n8 accumulator coordinates for a warp lane (0..31)
// ---------------------------------------------------------------------------
// PTX m16n8 C/D register layout:
//   r[0] -> (row0, col0), r[1] -> (row0, col0 + 1)
//   r[2] -> (row1, col0), r[3] -> (row1, col0 + 1)
// where row0 = lane >> 2, row1 = row0 + 8, col0 = (lane & 3) * 2.
struct Mma16x8Coords {
    int row0;
    int row1;
    int col0;
    int col1;
};

__device__ __forceinline__ Mma16x8Coords mma_16x8_coords(int lane_id)
{
    const int g = lane_id >> 2;
    const int c = (lane_id & 3) << 1;
    return Mma16x8Coords{g, g + 8, c, c + 1};
}

// ---------------------------------------------------------------------------
// MmaPolicyFp16: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// Target: skinny verify (M <= 16) with FP16 activations/weights.
// ---------------------------------------------------------------------------
struct MmaPolicyFp16 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 16;
    static constexpr int kElemBytes = 2;

    using AType = __half;
    using BType = __half;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
    };
    struct BFrag {
        uint32_t r[2];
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

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d.r[0]), "=f"(d.r[1]), "=f"(d.r[2]), "=f"(d.r[3])
            : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
              "r"(b.r[0]), "r"(b.r[1]),
              "f"(c.r[0]), "f"(c.r[1]), "f"(c.r[2]), "f"(c.r[3]));
#else
        (void)a;
        (void)b;
        d = c;
#endif
    }

    // Load AFrag from row-major [M_tile, K_tile] SMEM buffer at offset (m_sub*16, k_sub*16).
    __device__ __forceinline__ static void load_a_from_smem(
        AFrag& a, const __half* smem_a, int ld_a, int m_sub, int k_sub, int lane_id)
    {
        const int g = lane_id >> 2;
        const int t = lane_id & 3;
        const int row0 = m_sub * kM + g;
        const int row1 = row0 + 8;
        const int col0 = k_sub * kK + t * 2;
        const int col1 = col0 + 8;
        a.r[0] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col0);
        a.r[1] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col0);
        a.r[2] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col1);
        a.r[3] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col1);
    }
};

// ---------------------------------------------------------------------------
// MmaPolicyBf16: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// Target: skinny verify (M <= 16) with BF16 activations/weights.
// ---------------------------------------------------------------------------
struct MmaPolicyBf16 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 16;
    static constexpr int kElemBytes = 2;

    using AType = __nv_bfloat16;
    using BType = __nv_bfloat16;
    using AccType = float;

    struct AFrag {
        uint32_t r[4];
    };
    struct BFrag {
        uint32_t r[2];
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

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d.r[0]), "=f"(d.r[1]), "=f"(d.r[2]), "=f"(d.r[3])
            : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
              "r"(b.r[0]), "r"(b.r[1]),
              "f"(c.r[0]), "f"(c.r[1]), "f"(c.r[2]), "f"(c.r[3]));
#else
        (void)a;
        (void)b;
        d = c;
#endif
    }

    // Load AFrag from row-major [M_tile, K_tile] SMEM buffer at offset (m_sub*16, k_sub*16).
    __device__ __forceinline__ static void load_a_from_smem(
        AFrag& a, const __nv_bfloat16* smem_a, int ld_a, int m_sub, int k_sub, int lane_id)
    {
        const int g = lane_id >> 2;
        const int t = lane_id & 3;
        const int row0 = m_sub * kM + g;
        const int row1 = row0 + 8;
        const int col0 = k_sub * kK + t * 2;
        const int col1 = col0 + 8;
        a.r[0] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col0);
        a.r[1] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col0);
        a.r[2] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col1);
        a.r[3] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col1);
    }
};

// ---------------------------------------------------------------------------
// MmaPolicyInt8: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// Target: wide verify (M > 16) & prefill with INT8 activations/weights.
// ---------------------------------------------------------------------------
struct MmaPolicyInt8 {
    static constexpr int kM = 16;
    static constexpr int kN = 8;
    static constexpr int kK = 32;
    static constexpr int kElemBytes = 1;

    using AType = int8_t;
    using BType = int8_t;
    using AccType = int32_t;

    struct AFrag {
        uint32_t r[4];
    };
    struct BFrag {
        uint32_t r[2];
    };
    struct AccFrag {
        int32_t r[4];
    };

    __device__ __forceinline__ static void clear_acc(AccFrag& c)
    {
        c.r[0] = 0;
        c.r[1] = 0;
        c.r[2] = 0;
        c.r[3] = 0;
    }

    __device__ __forceinline__ static void mma(
        AccFrag& d, const AFrag& a, const BFrag& b, const AccFrag& c)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=r"(d.r[0]), "=r"(d.r[1]), "=r"(d.r[2]), "=r"(d.r[3])
            : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
              "r"(b.r[0]), "r"(b.r[1]),
              "r"(c.r[0]), "r"(c.r[1]), "r"(c.r[2]), "r"(c.r[3]));
#else
        (void)a;
        (void)b;
        d = c;
#endif
    }

    // MMA initialized from a uniform int32 constant (e.g. 0x4B400000 for biased
    // int32->fp32 drain, eliminating both accumulator zeroing and quarter-rate I2F).
    __device__ __forceinline__ static void mma_c(
        AccFrag& d, const AFrag& a, const BFrag& b, int32_t c_const)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
            : "=r"(d.r[0]), "=r"(d.r[1]), "=r"(d.r[2]), "=r"(d.r[3])
            : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
              "r"(b.r[0]), "r"(b.r[1]),
              "r"(c_const));
#else
        (void)a;
        (void)b;
        d.r[0] = d.r[1] = d.r[2] = d.r[3] = c_const;
#endif
    }

    // Load AFrag from row-major [M_tile, K_tile] SMEM buffer at offset (m_sub*16, k_sub*32).
    __device__ __forceinline__ static void load_a_from_smem(
        AFrag& a, const int8_t* smem_a, int ld_a, int m_sub, int k_sub, int lane_id)
    {
        const int g = lane_id >> 2;
        const int t = lane_id & 3;
        const int row0 = m_sub * kM + g;
        const int row1 = row0 + 8;
        const int col0 = k_sub * kK + t * 4;
        const int col1 = col0 + 16;
        a.r[0] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col0);
        a.r[1] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col0);
        a.r[2] = *reinterpret_cast<const uint32_t*>(smem_a + row0 * ld_a + col1);
        a.r[3] = *reinterpret_cast<const uint32_t*>(smem_a + row1 * ld_a + col1);
    }
};

}  // namespace arbi::streamk
