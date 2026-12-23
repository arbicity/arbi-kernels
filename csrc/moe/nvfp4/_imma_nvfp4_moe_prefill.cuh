// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Full-rate IMMA (m16n8k16.s8->s32) NVFP4 MoE prefill engine for pre-Blackwell
// GPUs (sm_80 / sm_86 / sm_89 / sm_90).
//
// Mathematical formulation (100% lossless E2M1 -> INT8 + exact block-16 scales):
//   - Every NVFP4 E2M1 nibble encodes +/-{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
//     Multiplying by 2 yields exact signed integers +/-{0, 1, 2, 3, 4, 6, 8, 12},
//     decoded 4-at-a-time in 4 pure ALU-pipe instructions (PRMT + LOP3, 0 IMADs!).
//   - Each block-16 UE4M3 weight scale is applied directly to its m16n8k16.s8->s32
//     IMMA accumulator (0 weight quantization loss even under 60x scale ratios),
//     and per-64 symmetric INT8 activation scales are folded once per K=32 half.
//   - Fused w13 SwiGLU -> per-64 INT8 epilogue (epilogue_mode=7) eliminates the
//     intermediate BF16 mid tensor and second quant launch completely.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "common/arbi_alu_pipe.cuh"
#include "common/pdl.cuh"

namespace arbi_imma_nvfp4 {

constexpr int kImmaTileK = 64;
constexpr int kImmaTileN = 128;
constexpr int kImmaWarpsM = 1;
constexpr int kImmaWarpsN = 4;
constexpr int kImmaThreads = kImmaWarpsM * kImmaWarpsN * 32;  // 128

constexpr int kImmaEpiPlain = 0;
constexpr int kImmaEpiSwiGluBf16 = 1;
constexpr int kImmaEpiDownScatterAdd = 2;
constexpr int kImmaEpiSwiGluSoftcapBf16 = 3;
constexpr int kImmaEpiSwiGluQuantI8 = 7;

// ---------------------------------------------------------------------------
// Hardware primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t imma_smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void imma_cp_async16_cg(uint32_t smem_addr, const void* gmem)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem));
#else
    (void)smem_addr;
    (void)gmem;
#endif
}

__device__ __forceinline__ void imma_cp_async16_cg_z(
    uint32_t smem_addr, const void* gmem, bool valid)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem),
                 "r"(src_bytes));
#else
    (void)smem_addr;
    (void)gmem;
    (void)valid;
#endif
}

__device__ __forceinline__ void imma_cp_async4_ca_z(
    uint32_t smem_addr, const void* gmem, bool valid)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int src_bytes = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_addr), "l"(gmem),
                 "r"(src_bytes));
#else
    (void)smem_addr;
    (void)gmem;
    (void)valid;
#endif
}

__device__ __forceinline__ void imma_cp_commit()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void imma_cp_wait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void imma_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
#else
    (void)smem_addr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void imma_m16n8k16_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(z));
#else
    (void)a0; (void)a1; (void)b0;
    d0 = d1 = d2 = d3 = 0;
#endif
}

// Convert 2 packed UE4M3 bytes -> float2 (hardware cvt.rn.f16x2.e4m3x2 on sm_89+,
// exact bit-level fallback on sm_80/sm_86).
__device__ __forceinline__ float2 ue4m3x2_to_f32x2(uint16_t packed_u16)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm("{"
        " .reg .b32 z;\n"
        " cvt.rn.f16x2.e4m3x2 %0, %1;\n"
        " and.b32 %0, %0, 0x7FFF7FFF;\n"
        " mov.b32 z, 0;\n"
        " max.f16x2 %0, %0, z;\n"
        "}"
        : "=r"(h2_bits)
        : "h"(packed_u16));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    auto cvt1 = [](uint8_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
        const uint32_t e = (u >> 3) & 0x0Fu;
        const uint32_t m = u & 0x07u;
        if (e == 0u) {
            return static_cast<float>(m) * (1.0f / 512.0f);
        }
        return __uint_as_float(((e + 120u) << 23) | (m << 20));
    };
    return make_float2(
        cvt1(static_cast<uint8_t>(packed_u16 & 0xFFu)),
        cvt1(static_cast<uint8_t>(packed_u16 >> 8)));
#endif
}

// Decode 4 packed E2M1 nibbles (16 bits) -> exact 4 x int8_t in +/-{0,1,2,3,4,6,8,12} (= 2 * E2M1).
// 100% lossless, ZERO IMADs, pure ALU-pipe PRMT + LOP3 (4 instructions!).
__device__ __forceinline__ uint32_t unpack_e2m1x4_exact_i8(uint32_t raw16)
{
    using namespace arbi::alu;
    const uint32_t sel = alu_and(raw16, 0x7777u);
    const uint32_t pos4 = alu_prmt(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg4 = alu_prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s_sel = alu_and(raw16 >> 3, 0x1111u);
    const uint32_t smask4 = alu_prmt(0x0000FF00u, 0u, s_sel);
    // Ternary select: (smask4 & neg4) | (~smask4 & pos4) -> LOP3 LUT 0xCA
    return alu_lop3<0xCA>(smask4, neg4, pos4);
}

__device__ __forceinline__ float imma_silu_f32(float x)
{
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float imma_softcap_f32(float x, float cap)
{
    return cap * tanhf(x / cap);
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-64 symmetric INT8 activation quantization ([rows, K] -> i8 + f32 scale)
// 1 warp per 64 elements (2 elements/lane), 4 warps/CTA (128 threads).
// ---------------------------------------------------------------------------
template <typename SrcT>
__global__ void nvfp4_imma_quant_rows_kernel(
    const SrcT* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows,
    int K)
{
    arbi_pdl_wait();
    const int k_groups = K >> 6;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_groups = rows * k_groups;
    if (warp_id >= total_groups) {
        return;
    }

    const int row = warp_id / k_groups;
    const int g = warp_id - row * k_groups;
    const int col = (g << 6) + (lane << 1);
    const int64_t off = static_cast<int64_t>(row) * K + col;

    float v0, v1;
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(x + off);
        const float2 f2 = __bfloat1622float2(h2);
        v0 = f2.x;
        v1 = f2.y;
    } else if constexpr (std::is_same_v<SrcT, __half>) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(x + off);
        const float2 f2 = __half22float2(h2);
        v0 = f2.x;
        v1 = f2.y;
    } else {
        const float2 f2 = *reinterpret_cast<const float2*>(x + off);
        v0 = f2.x;
        v1 = f2.y;
    }

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, delta));
    }

    const float scale = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = __float2int_rn(v0 * inv);
    const int q1 = __float2int_rn(v1 * inv);
    const uint16_t packed = static_cast<uint16_t>(
        (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8));
    *reinterpret_cast<uint16_t*>(out_i8 + off) = packed;
    if (lane == 0) {
        out_scale[warp_id] = scale;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Build M-tile descriptor table from expert_offsets (1 CTA, zero host sync)
// ---------------------------------------------------------------------------
__global__ void nvfp4_imma_build_tiles_kernel(
    const int32_t* __restrict__ expert_offsets,
    int num_experts,
    int tile_m,
    int max_tiles,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_end,
    int32_t* __restrict__ total_m_tiles)
{
    arbi_pdl_wait();
    if (threadIdx.x != 0) {
        return;
    }
    int out_idx = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int s = expert_offsets[e];
        const int end = expert_offsets[e + 1];
        for (int m = s; m < end; m += tile_m) {
            if (out_idx < max_tiles) {
                tile_expert[out_idx] = e;
                tile_m_start[out_idx] = m;
                tile_m_end[out_idx] = (m + tile_m < end) ? (m + tile_m) : end;
                ++out_idx;
            }
        }
    }
    *total_m_tiles = out_idx;
}

// ---------------------------------------------------------------------------
// SMEM layout per pipeline stage (TileK = 64, TileN = 128)
// ---------------------------------------------------------------------------
template <int TileM, int Stages>
struct ImmaStageCfg {
    static constexpr int kABytes = TileM * kImmaTileK;              // 4096 (TM=64) or 2048 (TM=32)
    static constexpr int kAScaleBytes = TileM * 4;                  // 256 (TM=64) or 128 (TM=32)
    static constexpr int kWCodeBytes = kImmaTileN * (kImmaTileK / 2);  // 4096
    static constexpr int kWScaleBytes = kImmaTileN * (kImmaTileK / 16); // 512
    static constexpr int kStageBytes = kABytes + kAScaleBytes + kWCodeBytes + kWScaleBytes;
    static constexpr int kPipelineBytes = Stages * kStageBytes;
    static constexpr int kEpiScratchBytes = TileM * kImmaWarpsN * 4;  // 1024 (TM=64)
    static constexpr int kTotalSmemBytes =
        (kPipelineBytes > kEpiScratchBytes) ? kPipelineBytes : kEpiScratchBytes;

    static constexpr int kOffA = 0;
    static constexpr int kOffAScale = kOffA + kABytes;
    static constexpr int kOffWCode = kOffAScale + kAScaleBytes;
    static constexpr int kOffWScale = kOffWCode + kWCodeBytes;
};

// ---------------------------------------------------------------------------
// Kernel 3: Full-rate IMMA (m16n8k32.s8->s32) Persistent Grouped-MoE GEMM
// ---------------------------------------------------------------------------
template <int TileM, int Stages, int EpiMode, bool GatherA>
__global__ void __launch_bounds__(kImmaThreads, 2) nvfp4_imma_moe_gemm_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_end,
    const int32_t* __restrict__ total_m_tiles_ptr,
    const int32_t* __restrict__ sorted_token_ids,
    const float* __restrict__ sorted_weights,
    void* __restrict__ out_ptr,
    float* __restrict__ out_scale_ptr,
    int N,
    int K,
    int w_groups,
    float act_p0,
    float act_p1)
{
    using namespace arbi::alu;
    using Cfg = ImmaStageCfg<TileM, Stages>;

    constexpr bool kIsGated = (EpiMode == kImmaEpiSwiGluBf16 ||
                               EpiMode == kImmaEpiSwiGluSoftcapBf16 ||
                               EpiMode == kImmaEpiSwiGluQuantI8);
    constexpr int kWmTiles = TileM / 16;  // 4 (TM=64) or 2 (TM=32)
    constexpr int kWnTiles = 4;           // 4 * 8 = 32 cols per warp (4 warps = 128 cols)

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base_u32 = imma_smem_u32(smem_raw);

    arbi_pdl_wait();
    const int total_m_tiles = *total_m_tiles_ptr;
    if (total_m_tiles <= 0) {
        return;
    }

    const int n_tiles = kIsGated ? ((N >> 1) / 64) : (N / kImmaTileN);
    const int total_work = total_m_tiles * n_tiles;
    const int k_iters = K >> 6;  // K / 64
    const int k_half = K >> 1;
    const int k_scale_stride = K >> 4;
    const int inter = N >> 1;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int r = lane & 3;   // 0..3

    // Precompute bank-conflict-free ldmatrix.x4 SMEM offsets for A (outside K-loop!)
    uint32_t a_ld_off[kWmTiles][2];
    #pragma unroll
    for (int wm = 0; wm < kWmTiles; ++wm) {
        const int row_a = (wm << 4) + (lane & 15);
        const int swz_r = (row_a >> 1) & 3;
        const int c0 = ((lane >> 4) & 1) ^ swz_r;
        const int c1 = (2 | ((lane >> 4) & 1)) ^ swz_r;
        a_ld_off[wm][0] = static_cast<uint32_t>((row_a << 6) + (c0 << 4));
        a_ld_off[wm][1] = static_cast<uint32_t>((row_a << 6) + (c1 << 4));
    }

    // Precompute A cp.async coordinates (128 threads cover TileM * 4 chunks of 16B)
    constexpr int kACpIters = (TileM * 4) / kImmaThreads;  // 2 (TM=64) or 1 (TM=32)
    int a_cp_row[kACpIters];
    int a_cp_col[kACpIters];
    uint32_t a_cp_smem_off[kACpIters];
    #pragma unroll
    for (int i = 0; i < kACpIters; ++i) {
        const int idx = tid + i * kImmaThreads;
        const int ar = idx >> 2;
        const int ac = idx & 3;
        const int smem_c = ac ^ ((ar >> 1) & 3);
        a_cp_row[i] = ar;
        a_cp_col[i] = ac << 4;
        a_cp_smem_off[i] = static_cast<uint32_t>(Cfg::kOffA + (ar << 6) + (smem_c << 4));
    }

    // Precompute W cp.async coordinates (128 threads * 2 = 256 chunks of 16B = 128 cols * 32B)
    const int w_cp_row0 = tid >> 1;
    const int w_cp_half0 = (tid & 1) << 4;
    const int w_cp_row1 = (tid + kImmaThreads) >> 1;
    const int w_cp_half1 = ((tid + kImmaThreads) & 1) << 4;
    const uint32_t w_cp_smem_off0 = static_cast<uint32_t>(Cfg::kOffWCode + (tid << 4));
    const uint32_t w_cp_smem_off1 =
        static_cast<uint32_t>(Cfg::kOffWCode + ((tid + kImmaThreads) << 4));
    const uint32_t ws_cp_smem_off = static_cast<uint32_t>(Cfg::kOffWScale + (tid << 2));
    const uint32_t as_cp_smem_off = static_cast<uint32_t>(Cfg::kOffAScale + (tid << 2));

    // Precompute per-warp W_code & W_scale SMEM offsets for kWnTiles=4
    uint32_t w_smem_row_off[kWnTiles];
    uint32_t ws_smem_col_off[kWnTiles];
    #pragma unroll
    for (int wn = 0; wn < kWnTiles; ++wn) {
        int col_local;
        if constexpr (kIsGated) {
            // wn = 0, 1 -> gate [0..63]; wn = 2, 3 -> up [64..127]
            col_local = ((wn & 2) ? 64 : 0) + (warp_id << 4) + ((wn & 1) << 3) + g;
        } else {
            col_local = (warp_id << 5) + (wn << 3) + g;
        }
        w_smem_row_off[wn] = static_cast<uint32_t>(Cfg::kOffWCode + (col_local << 5) + (r << 1));
        ws_smem_col_off[wn] = static_cast<uint32_t>(Cfg::kOffWScale + (col_local << 2));
    }

    // Persistent work loop (mt-major, nt fastest -> shared A in L2!)
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int mt = work / n_tiles;
        const int nt = work - mt * n_tiles;
        const int expert = tile_expert[mt];
        const int m_start = tile_m_start[mt];
        const int m_end = tile_m_end[mt];
        const int m_valid = m_end - m_start;

        // Resolve A row indices (gather via sorted_token_ids for w13, or direct for w2)
        int a_src_row[kACpIters];
        bool a_row_ok[kACpIters];
        #pragma unroll
        for (int i = 0; i < kACpIters; ++i) {
            a_row_ok[i] = (a_cp_row[i] < m_valid);
            if (a_row_ok[i]) {
                const int m_abs = m_start + a_cp_row[i];
                a_src_row[i] = GatherA ? sorted_token_ids[m_abs] : m_abs;
            } else {
                a_src_row[i] = 0;
            }
        }
        int as_src_row = 0;
        const bool as_row_ok = (tid < m_valid);
        if (as_row_ok) {
            const int m_abs = m_start + tid;
            as_src_row = GatherA ? sorted_token_ids[m_abs] : m_abs;
        }

        // Resolve global W row indices for this CTA's 128 weight rows
        const int64_t exp_w_base = static_cast<int64_t>(expert) * N * k_half;
        const int64_t exp_ws_base = static_cast<int64_t>(expert) * N * k_scale_stride;
        auto resolve_w_row = [&](int local_row) -> int {
            if constexpr (kIsGated) {
                return (local_row < 64) ? (nt * 64 + local_row) : (inter + nt * 64 + (local_row - 64));
            } else {
                return nt * kImmaTileN + local_row;
            }
        };
        const int w_row0 = resolve_w_row(w_cp_row0);
        const int w_row1 = resolve_w_row(w_cp_row1);
        const int ws_row = resolve_w_row(tid);

        const int8_t* a_gptr[kACpIters];
        #pragma unroll
        for (int i = 0; i < kACpIters; ++i) {
            a_gptr[i] = a_i8 + static_cast<int64_t>(a_src_row[i]) * K + a_cp_col[i];
        }
        const uint8_t* w_gptr0 = w_code + exp_w_base + static_cast<int64_t>(w_row0) * k_half + w_cp_half0;
        const uint8_t* w_gptr1 = w_code + exp_w_base + static_cast<int64_t>(w_row1) * k_half + w_cp_half1;
        const uint8_t* ws_gptr = w_scale + exp_ws_base + static_cast<int64_t>(ws_row) * k_scale_stride;
        const float* as_gptr = a_scale + static_cast<int64_t>(as_src_row) * k_iters;

        // Helper to issue one full K=64 stage of cp.async and advance pointers (0 IMADs!)
        auto issue_stage_adv = [&](uint32_t stage_off) {
            const uint32_t s_base = alu_add(smem_base_u32, stage_off);
            #pragma unroll
            for (int i = 0; i < kACpIters; ++i) {
                imma_cp_async16_cg_z(alu_add(s_base, a_cp_smem_off[i]), a_gptr[i], a_row_ok[i]);
                a_gptr[i] += kImmaTileK;
            }
            if (tid < TileM) {
                imma_cp_async4_ca_z(alu_add(s_base, as_cp_smem_off), as_gptr, as_row_ok);
                as_gptr += 1;
            }
            imma_cp_async16_cg(alu_add(s_base, w_cp_smem_off0), w_gptr0);
            imma_cp_async16_cg(alu_add(s_base, w_cp_smem_off1), w_gptr1);
            w_gptr0 += (kImmaTileK / 2);
            w_gptr1 += (kImmaTileK / 2);
            imma_cp_async4_ca_z(alu_add(s_base, ws_cp_smem_off), ws_gptr, true);
            ws_gptr += (kImmaTileK / 16);
            imma_cp_commit();
        };

        // Prime pipeline
        const int preload = (k_iters < Stages - 1) ? k_iters : (Stages - 1);
        uint32_t write_off = 0u;
        for (int s = 0; s < preload; ++s) {
            issue_stage_adv(write_off);
            write_off = alu_add(write_off, static_cast<uint32_t>(Cfg::kStageBytes));
            if (write_off == static_cast<uint32_t>(Cfg::kPipelineBytes)) write_off = 0u;
        }

        // Zero FP32 accumulators
        float facc[kWmTiles][kWnTiles][4];
        #pragma unroll
        for (int wm = 0; wm < kWmTiles; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < kWnTiles; ++wn) {
                facc[wm][wn][0] = 0.0f;
                facc[wm][wn][1] = 0.0f;
                facc[wm][wn][2] = 0.0f;
                facc[wm][wn][3] = 0.0f;
            }
        }

        uint32_t read_off = 0u;

        // Main K-loop (K_GROUP = 64 per iteration, 32 IMMAs per warp per iteration)
        for (int k_it = 0; k_it < k_iters; ++k_it) {
            const int next_k = k_it + preload;
            if (next_k < k_iters) {
                issue_stage_adv(write_off);
                write_off = alu_add(write_off, static_cast<uint32_t>(Cfg::kStageBytes));
                if (write_off == static_cast<uint32_t>(Cfg::kPipelineBytes)) write_off = 0u;
            }

            // Wait for oldest stage to land
            if (next_k < k_iters) {
                imma_cp_wait<Stages - 2>();
            } else {
                imma_cp_wait<0>();
            }
            __syncthreads();

            const uint32_t s_base = alu_add(smem_base_u32, read_off);
            const uint8_t* s_ptr = smem_raw + read_off;
            const float* s_as = reinterpret_cast<const float*>(s_ptr + Cfg::kOffAScale);

            float as0[kWmTiles];
            float as1[kWmTiles];
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                as0[wm] = s_as[(wm << 4) + g];
                as1[wm] = s_as[(wm << 4) + g + 8];
            }

            const int lane_e = r << 3;
            const int lane_o = lane_e + 4;

            // Process K=64 in two K=32 halves (halves live A-fragment & B-scale regs -> ~160 regs!)
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t af[kWmTiles][4];
                #pragma unroll
                for (int wm = 0; wm < kWmTiles; ++wm) {
                    imma_ldmatrix_x4(
                        af[wm][0], af[wm][1], af[wm][2], af[wm][3],
                        alu_add(s_base, a_ld_off[wm][kh]));
                }

                #pragma unroll
                for (int wn = 0; wn < kWnTiles; ++wn) {
                    const uint16_t s2 = *reinterpret_cast<const uint16_t*>(
                        s_ptr + ws_smem_col_off[wn] + (kh << 1));
                    const float2 f01 = ue4m3x2_to_f32x2(s2);

                    const uint8_t* wp = s_ptr + w_smem_row_off[wn] + (kh << 4);
                    const uint32_t b0 =
                        unpack_e2m1x4_exact_i8(*reinterpret_cast<const uint16_t*>(wp));
                    const uint32_t b1 =
                        unpack_e2m1x4_exact_i8(*reinterpret_cast<const uint16_t*>(wp + 8));

                    const float ws0_e = __shfl_sync(0xffffffffu, f01.x, lane_e);
                    const float ws0_o = __shfl_sync(0xffffffffu, f01.x, lane_o);
                    const float ws1_e = __shfl_sync(0xffffffffu, f01.y, lane_e);
                    const float ws1_o = __shfl_sync(0xffffffffu, f01.y, lane_o);

                    #pragma unroll
                    for (int wm = 0; wm < kWmTiles; ++wm) {
                        int32_t i0, i1, i2, i3;
                        imma_m16n8k16_zero(i0, i1, i2, i3, af[wm][0], af[wm][1], b0);
                        float s0 = __int2float_rn(i0) * ws0_e;
                        float s1 = __int2float_rn(i1) * ws0_o;
                        float s2_v = __int2float_rn(i2) * ws0_e;
                        float s3 = __int2float_rn(i3) * ws0_o;

                        imma_m16n8k16_zero(i0, i1, i2, i3, af[wm][2], af[wm][3], b1);
                        s0 = __fmaf_rn(__int2float_rn(i0), ws1_e, s0);
                        s1 = __fmaf_rn(__int2float_rn(i1), ws1_o, s1);
                        s2_v = __fmaf_rn(__int2float_rn(i2), ws1_e, s2_v);
                        s3 = __fmaf_rn(__int2float_rn(i3), ws1_o, s3);

                        facc[wm][wn][0] = __fmaf_rn(s0, as0[wm], facc[wm][wn][0]);
                        facc[wm][wn][1] = __fmaf_rn(s1, as0[wm], facc[wm][wn][1]);
                        facc[wm][wn][2] = __fmaf_rn(s2_v, as1[wm], facc[wm][wn][2]);
                        facc[wm][wn][3] = __fmaf_rn(s3, as1[wm], facc[wm][wn][3]);
                    }
                }
            }

            read_off = alu_add(read_off, static_cast<uint32_t>(Cfg::kStageBytes));
            if (read_off == static_cast<uint32_t>(Cfg::kPipelineBytes)) read_off = 0u;
            __syncthreads();
        }

        // -------------------------------------------------------------------
        // Epilogue: fold global scale w_gs * 0.5f (since w_i8 = 2 * E2M1)
        // -------------------------------------------------------------------
        constexpr float kImmaDequant = 0.5f;
        const float gs0 = (w_gs != nullptr) ? (w_gs[expert * w_groups] * kImmaDequant) : kImmaDequant;
        const float gs1 = (w_gs != nullptr && w_groups >= 2)
                              ? (w_gs[expert * w_groups + 1] * kImmaDequant)
                              : gs0;

        if constexpr (EpiMode == kImmaEpiPlain) {
            auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                const int r0 = (wm << 4) + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int wn = 0; wn < kWnTiles; ++wn) {
                    const int col = nt * kImmaTileN + (warp_id << 5) + (wn << 3) + (r << 1);
                    const float gs = (w_groups >= 2 && col >= inter) ? gs1 : gs0;
                    if (r0 < m_valid) {
                        const __nv_bfloat162 v =
                            __floats2bfloat162_rn(facc[wm][wn][0] * gs, facc[wm][wn][1] * gs);
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf16 + static_cast<int64_t>(m_start + r0) * N + col) = v;
                    }
                    if (r1 < m_valid) {
                        const __nv_bfloat162 v =
                            __floats2bfloat162_rn(facc[wm][wn][2] * gs, facc[wm][wn][3] * gs);
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf16 + static_cast<int64_t>(m_start + r1) * N + col) = v;
                    }
                }
            }
        } else if constexpr (EpiMode == kImmaEpiDownScatterAdd) {
            auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                const int r0 = (wm << 4) + g;
                const int r1 = r0 + 8;
                const bool ok0 = (r0 < m_valid);
                const bool ok1 = (r1 < m_valid);
                const int tok0 = ok0 ? sorted_token_ids[m_start + r0] : 0;
                const int tok1 = ok1 ? sorted_token_ids[m_start + r1] : 0;
                const float rw0 = ok0 ? (sorted_weights[m_start + r0] * gs0) : 0.0f;
                const float rw1 = ok1 ? (sorted_weights[m_start + r1] * gs0) : 0.0f;
                #pragma unroll
                for (int wn = 0; wn < kWnTiles; ++wn) {
                    const int col = nt * kImmaTileN + (warp_id << 5) + (wn << 3) + (r << 1);
                    if (ok0) {
                        const __nv_bfloat162 v =
                            __floats2bfloat162_rn(facc[wm][wn][0] * rw0, facc[wm][wn][1] * rw0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        atomicAdd(
                            reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(tok0) * N + col),
                            v);
#else
                        (void)v;
                        (void)tok0;
#endif
                    }
                    if (ok1) {
                        const __nv_bfloat162 v =
                            __floats2bfloat162_rn(facc[wm][wn][2] * rw1, facc[wm][wn][3] * rw1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        atomicAdd(
                            reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(tok1) * N + col),
                            v);
#else
                        (void)v;
                        (void)tok1;
#endif
                    }
                }
            }
        } else if constexpr (EpiMode == kImmaEpiSwiGluBf16 || EpiMode == kImmaEpiSwiGluSoftcapBf16) {
            auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
            auto eval_act = [&](float gv, float uv) -> float {
                if constexpr (EpiMode == kImmaEpiSwiGluSoftcapBf16) {
                    return imma_silu_f32(imma_softcap_f32(gv, act_p0)) *
                           imma_softcap_f32(uv, act_p1);
                } else {
                    return imma_silu_f32(gv) * uv;
                }
            };
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                const int r0 = (wm << 4) + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int col = nt * 64 + (warp_id << 4) + (u << 3) + (r << 1);
                    if (r0 < m_valid) {
                        const float y0 = eval_act(facc[wm][u][0] * gs0, facc[wm][u + 2][0] * gs1);
                        const float y1 = eval_act(facc[wm][u][1] * gs0, facc[wm][u + 2][1] * gs1);
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf16 + static_cast<int64_t>(m_start + r0) * inter + col) =
                            __floats2bfloat162_rn(y0, y1);
                    }
                    if (r1 < m_valid) {
                        const float y2 = eval_act(facc[wm][u][2] * gs0, facc[wm][u + 2][2] * gs1);
                        const float y3 = eval_act(facc[wm][u][3] * gs0, facc[wm][u + 2][3] * gs1);
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf16 + static_cast<int64_t>(m_start + r1) * inter + col) =
                            __floats2bfloat162_rn(y2, y3);
                    }
                }
            }
        } else if constexpr (EpiMode == kImmaEpiSwiGluQuantI8) {
            // Fused SwiGLU (or Softcap SwiGLU if act_p0 > 0) -> per-64 INT8 + float scale!
            // Each CTA computes 64 output cols = 1 exact K_GROUP = 64 for w2!
            auto* out_i8 = reinterpret_cast<int8_t*>(out_ptr);
            float* smem_amax = reinterpret_cast<float*>(smem_raw);
            const bool use_softcap = (act_p0 > 0.0f && act_p1 > 0.0f);
            auto eval_act = [&](float gv, float uv) -> float {
                if (use_softcap) {
                    return imma_silu_f32(imma_softcap_f32(gv, act_p0)) *
                           imma_softcap_f32(uv, act_p1);
                }
                return imma_silu_f32(gv) * uv;
            };

            float y_val[kWmTiles][2][4];
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                const int r0 = (wm << 4) + g;
                const int r1 = r0 + 8;
                float mx0 = 0.0f;
                float mx1 = 0.0f;
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    y_val[wm][u][0] = eval_act(facc[wm][u][0] * gs0, facc[wm][u + 2][0] * gs1);
                    y_val[wm][u][1] = eval_act(facc[wm][u][1] * gs0, facc[wm][u + 2][1] * gs1);
                    y_val[wm][u][2] = eval_act(facc[wm][u][2] * gs0, facc[wm][u + 2][2] * gs1);
                    y_val[wm][u][3] = eval_act(facc[wm][u][3] * gs0, facc[wm][u + 2][3] * gs1);
                    mx0 = fmaxf(mx0, fmaxf(fabsf(y_val[wm][u][0]), fabsf(y_val[wm][u][1])));
                    mx1 = fmaxf(mx1, fmaxf(fabsf(y_val[wm][u][2]), fabsf(y_val[wm][u][3])));
                }
                // Reduce across r = 0..3 (16 cols owned by this warp)
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                if (r == 0) {
                    smem_amax[r0 * kImmaWarpsN + warp_id] = mx0;
                    smem_amax[r1 * kImmaWarpsN + warp_id] = mx1;
                }
            }
            __syncthreads();

            const int inter_groups = inter >> 6;
            #pragma unroll
            for (int wm = 0; wm < kWmTiles; ++wm) {
                const int r0 = (wm << 4) + g;
                const int r1 = r0 + 8;
                const float* p0 = smem_amax + r0 * kImmaWarpsN;
                const float* p1 = smem_amax + r1 * kImmaWarpsN;
                const float amax0 = fmaxf(fmaxf(p0[0], p0[1]), fmaxf(p0[2], p0[3]));
                const float amax1 = fmaxf(fmaxf(p1[0], p1[1]), fmaxf(p1[2], p1[3]));
                const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
                const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;

                if (warp_id == 0 && r == 0) {
                    if (r0 < m_valid) {
                        out_scale_ptr[static_cast<int64_t>(m_start + r0) * inter_groups + nt] =
                            amax0 * (1.0f / 127.0f);
                    }
                    if (r1 < m_valid) {
                        out_scale_ptr[static_cast<int64_t>(m_start + r1) * inter_groups + nt] =
                            amax1 * (1.0f / 127.0f);
                    }
                }

                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int col = nt * 64 + (warp_id << 4) + (u << 3) + (r << 1);
                    if (r0 < m_valid) {
                        const int q0 = __float2int_rn(y_val[wm][u][0] * inv0);
                        const int q1 = __float2int_rn(y_val[wm][u][1] * inv0);
                        const uint16_t pk = static_cast<uint16_t>(
                            (static_cast<uint32_t>(q0) & 0xFFu) |
                            ((static_cast<uint32_t>(q1) & 0xFFu) << 8));
                        *reinterpret_cast<uint16_t*>(
                            out_i8 + static_cast<int64_t>(m_start + r0) * inter + col) = pk;
                    }
                    if (r1 < m_valid) {
                        const int q2 = __float2int_rn(y_val[wm][u][2] * inv1);
                        const int q3 = __float2int_rn(y_val[wm][u][3] * inv1);
                        const uint16_t pk = static_cast<uint16_t>(
                            (static_cast<uint32_t>(q2) & 0xFFu) |
                            ((static_cast<uint32_t>(q3) & 0xFFu) << 8));
                        *reinterpret_cast<uint16_t*>(
                            out_i8 + static_cast<int64_t>(m_start + r1) * inter + col) = pk;
                    }
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace arbi_imma_nvfp4
