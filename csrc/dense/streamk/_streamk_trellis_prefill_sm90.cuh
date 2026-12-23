// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Hopper sm_90a (H100/H200) Dense Trellis R=6..10 s8->s32 Zero-Drain WGMMA Prefill Kernels:
//   - Inner loop: wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 (exact s32 accum, zero drain)
//   - A-tile loads: 2D TMA cp.async.bulk.tensor.2d with CU_TENSOR_MAP_SWIZZLE_128B (227 KiB SMEM)
//   - W-tile loads: 1D TMA cp.async.bulk for contiguous [8 x 16*R] trellis tiles -> w20lloyd-tb RowDecoder
//   - B-tile layout: 128B-swizzled SMEM with perm_row_wgmma(c) for bank-conflict-free STS.128 & 0B-SMEM H_128 epilogue
//   - Outer shells: whole-tile DP (gemm_dp_sm90_kernel) + self-zeroing Stream-K (gemm_sk_sm90_kernel) + PDL
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cstring>
#include <mutex>

#include "common/pdl.cuh"
#include "_streamk_out_store.cuh"
#include "_streamk_trellis_sm90_math.h"
#include "_streamk_trellis_zerodrain.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define ARBI_TRELLIS_HAS_SM90A_WGMMA 1
#else
#define ARBI_TRELLIS_HAS_SM90A_WGMMA 0
#endif

namespace arbi::streamk::trellis_sm90 {

using namespace trellis_detail;

struct alignas(64) TrellisTmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TrellisTmaDesc) == sizeof(CUtensorMap), "TrellisTmaDesc must match CUtensorMap");

// ---------------------------------------------------------------------------
// Host 2D TMA Descriptor Cache for A[M, K] int8 with 128B Swizzle
// (driver entry point lookup — zero extra -lcuda link flags)
// ---------------------------------------------------------------------------
using TrellisTmaEncodeFn = CUresult(CUDAAPI*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TrellisTmaEncodeFn get_trellis_tma_encode_fn()
{
    static const TrellisTmaEncodeFn fn = []() -> TrellisTmaEncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion(
                "cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) != cudaSuccess ||
            !fp) {
            return nullptr;
        }
        return reinterpret_cast<TrellisTmaEncodeFn>(fp);
    }();
    return fn;
}

inline bool get_trellis_a_tma_desc_2d(TrellisTmaDesc* out, const int8_t* A, int M, int K)
{
    const TrellisTmaEncodeFn f = get_trellis_tma_encode_fn();
    if (!f || M <= 0 || K <= 0 || (K & 127) != 0) return false;
    struct Entry {
        const void* base = nullptr;
        int M = 0;
        int K = 0;
        TrellisTmaDesc desc{};
    };
    static constexpr int kCap = 128;
    static Entry cache[kCap];
    static int next_evict = 0;
    static std::mutex mu;

    std::lock_guard<std::mutex> lock(mu);
    for (int i = 0; i < kCap; ++i) {
        if (cache[i].base == A && cache[i].M == M && cache[i].K == K) {
            *out = cache[i].desc;
            return true;
        }
    }

    CUtensorMap m{};
    const cuuint64_t dim[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(M)};
    const cuuint64_t str[1] = {static_cast<cuuint64_t>(K)};
    // Each 2D TMA box loads 128 rows x 128 bytes (one warpgroup's A band) with 128B swizzle.
    const cuuint32_t box[2] = {static_cast<cuuint32_t>(kTileK), 128u};
    const cuuint32_t es[2] = {1u, 1u};
    const CUresult rc = f(
        &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t*>(A), dim, str, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return false;

    Entry& slot = cache[next_evict];
    next_evict = (next_evict + 1) % kCap;
    slot.base = A;
    slot.M = M;
    slot.K = K;
    std::memcpy(&slot.desc, &m, sizeof(m));
    *out = slot.desc;
    return true;
}

// Check whether the compiled binary for this kernel actually contains sm_90a WGMMA SASS
// (distinguishes -arch=sm_90a from plain -arch=sm_90 where the stub has 0 static SMEM / minimal regs).
template <typename KernelT>
inline bool sm90a_kernel_is_built(KernelT kernel, int dev)
{
    static const void* keys[16][64] = {{nullptr}};
    static bool vals[16][64] = {{false}};
    static int counts[16] = {0};
    const void* key = reinterpret_cast<const void*>(kernel);
    if (dev >= 0 && dev < 16) {
        const int n = counts[dev];
        for (int i = 0; i < n; ++i) {
            if (keys[dev][i] == key) return vals[dev][i];
        }
    }
    cudaFuncAttributes fa{};
    bool ok = false;
    if (cudaFuncGetAttributes(&fa, kernel) == cudaSuccess) {
        ok = (fa.binaryVersion == 90) && (fa.sharedSizeBytes >= 1024) && (fa.numRegs >= 64);
    }
    if (dev >= 0 && dev < 16 && counts[dev] < 64) {
        const int idx = counts[dev]++;
        keys[dev][idx] = key;
        vals[dev][idx] = ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Device Helpers: TMA, mbarrier, WGMMA m64n128k32 s8->s32, Tile Rasterization
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sm90_smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void sm90_tile_origin(int tile, int grid_m, int grid_n, int& row0, int& bn)
{
    constexpr int kGroupM = 8;
    const int num_in_group = kGroupM * grid_n;
    const int group_id = tile / num_in_group;
    const int first_m = group_id * kGroupM;
    const int gsm = min(grid_m - first_m, kGroupM);
    const int rem = tile - group_id * num_in_group;
    row0 = (first_m + (rem % gsm)) * kTileM;
    bn = (rem / gsm) * kTileN;
}

struct Sm90Scales {
    float as[kTileM];
    half ws[kTileN];
};

__device__ __forceinline__ void sm90_load_scales(
    Sm90Scales& s, const float* __restrict__ a_scale, const half* __restrict__ w_scale,
    int M, int N, int row0, int bn, int tid)
{
    const int r = row0 + tid;
    s.as[tid] = (r < M) ? a_scale[r] : 0.0f;
    if (tid < kTileN) {
        const int c = bn + tid;
        s.ws[tid] = (c < N) ? w_scale[c] : __float2half(0.0f);
    }
}

#if ARBI_TRELLIS_HAS_SM90A_WGMMA

__device__ __forceinline__ void sm90_mbar_init(uint64_t* b, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(sm90_smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void sm90_mbar_expect_tx(uint64_t* b, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(sm90_smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void sm90_mbar_wait(uint64_t* b, uint32_t parity)
{
    asm volatile(
        "{\n.reg .pred done;\n"
        "SM90_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra SM90_DONE_%=;\n"
        "bra SM90_WAIT_%=;\n"
        "SM90_DONE_%=:\n}\n"
        :: "r"(sm90_smem_u32(b)), "r"(parity), "r"(0x989680u) : "memory");
}

__device__ __forceinline__ void sm90_tma_load_2d(
    void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(sm90_smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(sm90_smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ void sm90_tma_load_1d(
    void* dst, const void* src, uint32_t bytes, uint64_t* bar)
{
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];\n"
        :: "r"(sm90_smem_u32(dst)), "l"(src), "r"(bytes), "r"(sm90_smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ void sm90_fence_proxy_async()
{
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence()
{
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group()
{
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group()
{
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n128k32_s8(
    int (&d)[64], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]),
          "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]),
          "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]),
          "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
          "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(ScaleD)
        : "memory");
}

// Decode one K=128 stage of trellis weights sW -> 128B-swizzled sB.
// Each warp owns 1 N-subtile (16 output columns); lane -> kq = lane & 7 (0..7 along K),
// sub = lane >> 3 (0..3, decoding rows sub, sub+4, sub+8, sub+12).
// For each row, the 8 lanes kq=0..7 write 16B to swz128(p, kq) covering all 32 SMEM banks
// with zero bank conflicts.
template <int R_BITS, int CODEBOOK>
__device__ __forceinline__ void sm90_decode_stage(
    int8_t* __restrict__ sB_stage,
    const uint8_t* __restrict__ sW_stage,
    const int8_t* __restrict__ lut,
    int dec_ns, int dec_sub, int dec_kq,
    const int (&dec_off)[4])
{
    constexpr int kTileBytes = 16 * R_BITS;
    const uint32_t* tile_u32 =
        reinterpret_cast<const uint32_t*>(sW_stage + (dec_ns * 8 + dec_kq) * kTileBytes);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row_in_16 = dec_sub + r * 4;
        const RowDecoder<R_BITS, CODEBOOK> dec(tile_u32, row_in_16);
        const uint4 v = make_uint4(
            dec.template quarter<0>(lut),
            dec.template quarter<1>(lut),
            dec.template quarter<2>(lut),
            dec.template quarter<3>(lut));
        *reinterpret_cast<uint4*>(sB_stage + dec_off[r]) = v;
    }
}

// Zero-SMEM WGMMA epilogue: each thread holds 32 contiguous output columns [32*t .. 32*t + 31]
// for 4 rows (2 WGMMA M-tiles x 2 row halves). For DUAL_HAD, stages 0..4 of H_128 run in registers
// and stages 5..6 run via __shfl_xor_sync across t (masks 1 and 2) with 0B SMEM and 0 barriers.
// Writes use cache-streaming __stcs stores (matching COMPACT_SMEM).
template <bool DUAL_HAD, class OutT>
__device__ __forceinline__ void epilogue_wgmma(
    const int (&acc)[kMItersWg][64],
    const Sm90Scales& sc,
    OutT* __restrict__ C,
    int M, int N, int row0, int bn, int wg, int warp_in_wg, int lane)
{
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col_base = bn + 32 * t;
    const bool cols_ok = DUAL_HAD ? (bn < N) : (col_base < N);

    // Load this thread's 32 column scales once from SMEM.
    float ws[32];
    {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 wv = *reinterpret_cast<const uint4*>(&sc.ws[32 * t + 8 * q]);
            const half* hp = reinterpret_cast<const half*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ws[8 * q + i] = __half2float(hp[i]);
        }
    }

    #pragma unroll
    for (int mi = 0; mi < kMItersWg; ++mi) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int local_row = wg * 128 + mi * 64 + warp_in_wg * 16 + g + 8 * h;
            const int gr = row0 + local_row;
            const float as = sc.as[local_row];

            if constexpr (!DUAL_HAD) {
                if (gr >= M || !cols_ok) continue;
                uint32_t o[16];
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    const float v0 = static_cast<float>(acc[mi][4 * ni + 2 * h]) * (as * ws[2 * ni]);
                    const float v1 = static_cast<float>(acc[mi][4 * ni + 2 * h + 1]) * (as * ws[2 * ni + 1]);
                    o[ni] = out_word2<OutT>(v0, v1);
                }
                uint4* dst = reinterpret_cast<uint4*>(C + static_cast<int64_t>(gr) * N + col_base);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (col_base + 8 * q < N) {
                        __stcs(&dst[q], make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]));
                    }
                }
            } else {
                // Rounded product before H_128 stage 0 (matches per-column rounding order).
                float x[32];
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    x[2 * ni]     = __fmul_rn(static_cast<float>(acc[mi][4 * ni + 2 * h]), as);
                    x[2 * ni + 1] = __fmul_rn(static_cast<float>(acc[mi][4 * ni + 2 * h + 1]), as);
                }
                // Stages 0..4 (width 2, 4, 8, 16, 32) in registers.
                #pragma unroll
                for (int b = 1; b < 32; b <<= 1) {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        if (!(j & b)) {
                            const float a = x[j], c = x[j | b];
                            x[j] = a + c;
                            x[j | b] = a - c;
                        }
                    }
                }
                // Stage 5 (width 64) across t and t ^ 1.
                const bool lo5 = (t & 1) == 0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float p = __shfl_xor_sync(0xFFFFFFFFu, x[j], 1);
                    x[j] = lo5 ? (x[j] + p) : (p - x[j]);
                }
                // Stage 6 (width 128) across t and t ^ 2.
                const bool lo6 = (t & 2) == 0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float p = __shfl_xor_sync(0xFFFFFFFFu, x[j], 2);
                    x[j] = lo6 ? (x[j] + p) : (p - x[j]);
                }
                if (gr < M && cols_ok) {
                    uint32_t o[16];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        o[k] = out_word2<OutT>(
                            (x[2 * k] * kInvSqrt128) * ws[2 * k],
                            (x[2 * k + 1] * kInvSqrt128) * ws[2 * k + 1]);
                    }
                    uint4* dst = reinterpret_cast<uint4*>(C + static_cast<int64_t>(gr) * N + col_base);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        __stcs(&dst[q], make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]));
                    }
                }
            }
        }
    }
}

#endif  // ARBI_TRELLIS_HAS_SM90A_WGMMA

// ---------------------------------------------------------------------------
// Whole-Tile DP Kernel: sm_90a WGMMA m64n128k32 s8->s32 Zero-Drain
// ---------------------------------------------------------------------------
template <int R_BITS, bool DUAL_HAD, int CODEBOOK, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(kThreads, 1)
void gemm_dp_sm90_kernel(
    const __grid_constant__ TrellisTmaDesc a_tma_desc,
    const float* __restrict__ a_scale,   // [M]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n)
{
#if ARBI_TRELLIS_HAS_SM90A_WGMMA
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kWSubBytes = 8 * kTileBytes;  // 128 * R_BITS bytes per N-subtile per K=128 step
    constexpr int A_ST = kTileM * kTileK;       // 32,768 B (1024B aligned)
    constexpr int B_ST = kTileN * kTileK;       // 16,384 B (1024B aligned)
    constexpr int W_ST = 8 * kWSubBytes;        // 1,024 * R_BITS B (1024B aligned)
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    const uint32_t raw_u = sm90_smem_u32(smem_raw);
    const uint32_t align_pad = (kSwizzleAtomBytes - (raw_u & (kSwizzleAtomBytes - 1u))) & (kSwizzleAtomBytes - 1u);
    char* smem = smem_raw + align_pad;

    int8_t* sA_base = reinterpret_cast<int8_t*>(smem);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem + kStages * A_ST);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem + kStages * A_ST + kStages * B_ST);

    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) Sm90Scales sScale;
    __shared__ __align__(8) uint64_t mbar_aw[kStages];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int warp_in_wg = warp & 3;

    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    if (tid < kStages) sm90_mbar_init(&mbar_aw[tid], 1u);

    int row0, bn;
    sm90_tile_origin(static_cast<int>(blockIdx.x), grid_m, grid_n, row0, bn);
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int nt_base = bn >> 4;
    const int n_k = K >> 7;  // K / 128

    arbi_pdl_wait();
    sm90_load_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
    __syncthreads();

    const int8_t* lut = kLut ? sLut : nullptr;
    const int dec_ns = warp;
    const int dec_kq = lane & 7;
    const int dec_sub = lane >> 3;
    int dec_off[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int p = perm_row_wgmma(dec_ns * 16 + dec_sub + r * 4);
        dec_off[r] = p * kTileK + swz128(p, dec_kq);
    }

    const CUtensorMap* a_map = reinterpret_cast<const CUtensorMap*>(&a_tma_desc);
    const int valid_ns = min(8, max(0, nt_total - nt_base));
    const uint32_t stage_tx_bytes = static_cast<uint32_t>(A_ST + valid_ns * kWSubBytes);

    auto issue_tma_stage = [&](int k_idx, int stage) {
        if (tid == 0 && k_idx < n_k) {
            uint64_t* bar = &mbar_aw[stage];
            sm90_mbar_expect_tx(bar, stage_tx_bytes);
            int8_t* sA = sA_base + stage * A_ST;
            const int k_col = k_idx * kTileK;
            sm90_tma_load_2d(sA, a_map, k_col, row0, bar);
            sm90_tma_load_2d(sA + 128 * kTileK, a_map, k_col, row0 + 128, bar);
            uint8_t* sW = sW_base + stage * W_ST;
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const int gn_t = nt_base + ns;
                if (gn_t < nt_total) {
                    const uint8_t* src = w_main
                        + (static_cast<int64_t>(gn_t) * kt16_total + k_idx * 8) * kTileBytes;
                    sm90_tma_load_1d(sW + ns * kWSubBytes, src, static_cast<uint32_t>(kWSubBytes), bar);
                }
            }
        }
    };

    // Prologue: prefetch stages 0 and 1 via TMA, decode stage 0 -> sB[0].
    issue_tma_stage(0, 0);
    issue_tma_stage(1, 1);

    int acc[kMItersWg][64];
    #pragma unroll
    for (int mi = 0; mi < kMItersWg; ++mi)
        #pragma unroll
        for (int r = 0; r < 64; ++r) acc[mi][r] = 0;

    if (n_k > 0) {
        sm90_mbar_wait(&mbar_aw[0], 0u);
        sm90_decode_stage<R_BITS, CODEBOOK>(sB_base, sW_base, lut, dec_ns, dec_sub, dec_kq, dec_off);
        sm90_fence_proxy_async();
    }
    __syncthreads();

    const uint32_t sA_u = sm90_smem_u32(sA_base);
    const uint32_t sB_u = sm90_smem_u32(sB_base);

    #pragma unroll 1
    for (int j = 0; j < n_k; ++j) {
        const int cur = j % kStages;
        const int nxt = (j + 1) % kStages;
        const int prf = (j + 2) % kStages;

        // Prefetch stage j + 2 via TMA (slot prf is free after previous iteration's sync).
        issue_tma_stage(j + 2, prf);

        // Issue 4 K-steps x 2 M-tiles of wgmma.m64n128k32.s32.s8.s8 asynchronously.
        const uint64_t desc_a0 = encode_wgmma_desc_128b(sA_u + cur * A_ST + (wg * 128) * kTileK);
        const uint64_t desc_a1 = encode_wgmma_desc_128b(sA_u + cur * A_ST + (wg * 128 + 64) * kTileK);
        const uint64_t desc_b  = encode_wgmma_desc_128b(sB_u + cur * B_ST);

        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < kKStepsPerTile; ++ks) {
            wgmma_m64n128k32_s8<1>(acc[0], wgmma_desc_advance_k32(desc_a0, ks), wgmma_desc_advance_k32(desc_b, ks));
            wgmma_m64n128k32_s8<1>(acc[1], wgmma_desc_advance_k32(desc_a1, ks), wgmma_desc_advance_k32(desc_b, ks));
        }
        wgmma_commit_group();

        // Overlapped with WGMMA execution: decode stage j + 1's trellis weights into sB[nxt].
        if (j + 1 < n_k) {
            const uint32_t parity = static_cast<uint32_t>(((j + 1) / kStages) & 1);
            sm90_mbar_wait(&mbar_aw[nxt], parity);
            sm90_decode_stage<R_BITS, CODEBOOK>(
                sB_base + nxt * B_ST, sW_base + nxt * W_ST, lut, dec_ns, dec_sub, dec_kq, dec_off);
            sm90_fence_proxy_async();
        }

        wgmma_wait_group<0>();
        __syncthreads();
    }

    epilogue_wgmma<DUAL_HAD, OutT>(acc, sScale, C, M, N, row0, bn, wg, warp_in_wg, lane);
    arbi_pdl_release();
#else
    (void)a_tma_desc; (void)a_scale; (void)w_main; (void)w_scale; (void)C;
    (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n;
#endif
}

// ---------------------------------------------------------------------------
// Stream-K Kernel: sm_90a WGMMA m64n128k32 s8->s32 Zero-Drain
// Reuses the exact self-zeroing int32 partials_i32 [CTAs, 256*128] & tile_done [CTAs] protocol.
// ---------------------------------------------------------------------------
template <int R_BITS, bool DUAL_HAD, int CODEBOOK, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(kThreads, 1)
void gemm_sk_sm90_kernel(
    const __grid_constant__ TrellisTmaDesc a_tma_desc,
    const float* __restrict__ a_scale,   // [M]
    const uint8_t* __restrict__ w_main,  // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,    // [N]
    int* __restrict__ partials_i32,      // [CTAs, 256 * 128] self-zeroing
    int* __restrict__ tile_done,         // [CTAs] self-zeroing flags
    OutT* __restrict__ C,                // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    int tile_base)
{
#if ARBI_TRELLIS_HAS_SM90A_WGMMA
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int kWSubBytes = 8 * kTileBytes;
    constexpr int A_ST = kTileM * kTileK;
    constexpr int B_ST = kTileN * kTileK;
    constexpr int W_ST = 8 * kWSubBytes;
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    const uint32_t raw_u = sm90_smem_u32(smem_raw);
    const uint32_t align_pad = (kSwizzleAtomBytes - (raw_u & (kSwizzleAtomBytes - 1u))) & (kSwizzleAtomBytes - 1u);
    char* smem = smem_raw + align_pad;

    int8_t* sA_base = reinterpret_cast<int8_t*>(smem);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem + kStages * A_ST);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem + kStages * A_ST + kStages * B_ST);

    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) Sm90Scales sScale;
    __shared__ __align__(8) uint64_t mbar_aw[kStages];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int warp_in_wg = warp & 3;

    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    __syncthreads();
    arbi_pdl_wait();

    const int8_t* lut = kLut ? sLut : nullptr;
    const int nt_total = N >> 4;
    const int kt16_total = K >> 4;
    const int k_tiles = K >> 7;  // K / 128

    const int dec_ns = warp;
    const int dec_kq = lane & 7;
    const int dec_sub = lane >> 3;
    int dec_off[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int p = perm_row_wgmma(dec_ns * 16 + dec_sub + r * 4);
        dec_off[r] = p * kTileK + swz128(p, dec_kq);
    }

    const uint32_t sA_u = sm90_smem_u32(sA_base);
    const uint32_t sB_u = sm90_smem_u32(sB_base);
    const CUtensorMap* a_map = reinterpret_cast<const CUtensorMap*>(&a_tma_desc);

    const int bid = static_cast<int>(blockIdx.x);
    const int64_t sk_work = static_cast<int64_t>(grid_m * grid_n - tile_base) * k_tiles;
    int64_t w_cur = sk_work * bid / gridDim.x;
    const int64_t w_end = sk_work * (bid + 1) / gridDim.x;
    if (w_cur >= w_end) {
        arbi_pdl_release();
        return;
    }

    #pragma unroll 1
    do {
        const int tile = tile_base + static_cast<int>(w_cur / k_tiles);
        const int kb = static_cast<int>(w_cur % k_tiles);
        const int n_k = static_cast<int>(min(static_cast<int64_t>(k_tiles - kb), w_end - w_cur));

        int row0, bn;
        sm90_tile_origin(tile, grid_m, grid_n, row0, bn);
        const int nt_base = bn >> 4;
        const int valid_ns = min(8, max(0, nt_total - nt_base));
        const uint32_t stage_tx_bytes = static_cast<uint32_t>(A_ST + valid_ns * kWSubBytes);

        if (tid < kStages) sm90_mbar_init(&mbar_aw[tid], 1u);
        sm90_load_scales(sScale, a_scale, w_scale, M, N, row0, bn, tid);
        __syncthreads();

        auto issue_tma_stage = [&](int j_local, int stage) {
            if (tid == 0 && j_local < n_k) {
                uint64_t* bar = &mbar_aw[stage];
                sm90_mbar_expect_tx(bar, stage_tx_bytes);
                int8_t* sA = sA_base + stage * A_ST;
                const int k_abs = kb + j_local;
                const int k_col = k_abs * kTileK;
                sm90_tma_load_2d(sA, a_map, k_col, row0, bar);
                sm90_tma_load_2d(sA + 128 * kTileK, a_map, k_col, row0 + 128, bar);
                uint8_t* sW = sW_base + stage * W_ST;
                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    const int gn_t = nt_base + ns;
                    if (gn_t < nt_total) {
                        const uint8_t* src = w_main
                            + (static_cast<int64_t>(gn_t) * kt16_total + k_abs * 8) * kTileBytes;
                        sm90_tma_load_1d(sW + ns * kWSubBytes, src, static_cast<uint32_t>(kWSubBytes), bar);
                    }
                }
            }
        };

        issue_tma_stage(0, 0);
        issue_tma_stage(1, 1);

        int acc[kMItersWg][64];
        #pragma unroll
        for (int mi = 0; mi < kMItersWg; ++mi)
            #pragma unroll
            for (int r = 0; r < 64; ++r) acc[mi][r] = 0;

        sm90_mbar_wait(&mbar_aw[0], 0u);
        sm90_decode_stage<R_BITS, CODEBOOK>(sB_base, sW_base, lut, dec_ns, dec_sub, dec_kq, dec_off);
        sm90_fence_proxy_async();
        __syncthreads();

        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            const int cur = j % kStages;
            const int nxt = (j + 1) % kStages;
            const int prf = (j + 2) % kStages;

            issue_tma_stage(j + 2, prf);

            const uint64_t desc_a0 = encode_wgmma_desc_128b(sA_u + cur * A_ST + (wg * 128) * kTileK);
            const uint64_t desc_a1 = encode_wgmma_desc_128b(sA_u + cur * A_ST + (wg * 128 + 64) * kTileK);
            const uint64_t desc_b  = encode_wgmma_desc_128b(sB_u + cur * B_ST);

            wgmma_fence();
            #pragma unroll
            for (int ks = 0; ks < kKStepsPerTile; ++ks) {
                wgmma_m64n128k32_s8<1>(acc[0], wgmma_desc_advance_k32(desc_a0, ks), wgmma_desc_advance_k32(desc_b, ks));
                wgmma_m64n128k32_s8<1>(acc[1], wgmma_desc_advance_k32(desc_a1, ks), wgmma_desc_advance_k32(desc_b, ks));
            }
            wgmma_commit_group();

            if (j + 1 < n_k) {
                const uint32_t parity = static_cast<uint32_t>(((j + 1) / kStages) & 1);
                sm90_mbar_wait(&mbar_aw[nxt], parity);
                sm90_decode_stage<R_BITS, CODEBOOK>(
                    sB_base + nxt * B_ST, sW_base + nxt * W_ST, lut, dec_ns, dec_sub, dec_kq, dec_off);
                sm90_fence_proxy_async();
            }

            wgmma_wait_group<0>();
            __syncthreads();
        }

        bool store_c = true;
        if (kb != 0) {
            // Exact int32 partial handoff in thread order (32 int4s per thread = 256*128 ints/slot).
            int4* dst = reinterpret_cast<int4*>(partials_i32 + static_cast<int64_t>(bid) * (kTileM * kTileN)) + tid;
            #pragma unroll
            for (int mi = 0; mi < kMItersWg; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni)
                    __stcg(dst + (mi * 16 + ni) * kThreads,
                           make_int4(acc[mi][4 * ni], acc[mi][4 * ni + 1], acc[mi][4 * ni + 2], acc[mi][4 * ni + 3]));
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(&tile_done[bid], 1);
            store_c = false;
        } else if (n_k < k_tiles) {
            const int64_t P = gridDim.x;
            const int64_t w_last = static_cast<int64_t>(tile - tile_base + 1) * k_tiles - 1;
            const int c_end = static_cast<int>(((w_last + 1) * P - 1) / sk_work);
            if (tid < c_end - bid) {
                int* flag = tile_done + bid + 1 + tid;
                int f = 0;
                do {
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(f) : "l"(flag) : "memory");
                } while (f == 0);
                *flag = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int c = bid + 1; c <= c_end; ++c) {
                int4* src = reinterpret_cast<int4*>(partials_i32 + static_cast<int64_t>(c) * (kTileM * kTileN)) + tid;
                #pragma unroll
                for (int mi = 0; mi < kMItersWg; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 16; ++ni) {
                        const int4 v = __ldcg(src + (mi * 16 + ni) * kThreads);
                        __stcg(src + (mi * 16 + ni) * kThreads, make_int4(0, 0, 0, 0));
                        acc[mi][4 * ni + 0] += v.x;
                        acc[mi][4 * ni + 1] += v.y;
                        acc[mi][4 * ni + 2] += v.z;
                        acc[mi][4 * ni + 3] += v.w;
                    }
            }
        }
        if (store_c) epilogue_wgmma<DUAL_HAD, OutT>(acc, sScale, C, M, N, row0, bn, wg, warp_in_wg, lane);
        w_cur += n_k;
        if (w_cur < w_end) __syncthreads();
    } while (w_cur < w_end);

    arbi_pdl_release();
#else
    (void)a_tma_desc; (void)a_scale; (void)w_main; (void)w_scale; (void)partials_i32;
    (void)tile_done; (void)C; (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n; (void)tile_base;
#endif
}

}  // namespace arbi::streamk::trellis_sm90
