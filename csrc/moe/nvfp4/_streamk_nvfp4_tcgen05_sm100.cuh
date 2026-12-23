// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Blackwell DC (sm_100a, B200 / GB200) tcgen05 NVFP4 block-scaled Grouped-MoE
// prefill mainloop (Track A1 of arbicity/arbi-kernels#55).
//
// Architecture:
//   - Reuses 100% of our silicon-proven outer shell: route_sort, quant_scatter,
//     quant_rows, 3D-TMA descriptors, Terms=2 B-reuse, PDL overlap, and all
//     epilogue modes (ep0 BF16, ep1 SwiGLU, ep2 w2 scatter-add, ep3 softcap
//     SwiGLU, ep4 FP32 SwiGLU, ep7 fused SwiGLU+NVFP4 quant).
//   - Swaps ONLY the inner MMA tile mainloop to native sm_100a tcgen05:
//       * Warpgroup 0 (128 threads, warps 0..3):
//           - Warp 0 (tid==0): 3D-TMA producer (UTMA / UTMALDG.3D) for A/B codes
//             and 16B scale tiles (B loaded ONCE and reused across Terms=2).
//           - Warp 1 (tid 32..63): coalesced SMEM scale-factor packer into
//             canonical 32x16B utccp layout.
//           - Warp 2 (tid==64): tcgen05.cp.32x128b.warpx4 (UTCCP) +
//             tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X
//             (UTCOMMA.4X, 128x256x64) + tcgen05.commit.
//       * Warpgroup 1 (128 threads, warps 4..7):
//           - Drains FP32 accumulators from TMEM via tcgen05.ld.32x32b.x16.b32
//             (LDTM.x16) and executes ep0/ep1/ep2/ep3/ep4/ep7 directly.
//   - Resource bounds (verified by static_assert + ptxas -v):
//       * TMEM <= 512 columns (256 acc + 32 SFA + 32 SFB = 320 used, 512 alloc)
//       * SMEM <= 227 KiB (4-stage pipeline: 135 KiB Terms=1, 179 KiB Terms=2)
//       * 0 bytes local spills.
//   - Strictly guarded by ARBI_STREAMK_HAS_SM100_TCGEN05 (__CUDA_ARCH__ == 1000)
//     so sm_80/86/89/90/120a builds have zero regression.
#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

// Host-testable pure C++20 descriptors, scale-factor layout, and resource budgets.
// Kept free of CUDA-only headers so CPU unit tests can #include this header directly
// with g++/clang++ when ARBI_SM100_TCGEN05_HOST_ONLY is defined.
namespace arbi::streamk::sm100_tcgen05 {

#if defined(__CUDACC__)
#define ARBI_SM100_HD __host__ __device__ constexpr
#else
#define ARBI_SM100_HD constexpr
#endif

// Hardware limits for Blackwell DC sm_100a (B200 / GB200)
constexpr int kMaxSmemBytes = 227 * 1024;
constexpr int kMaxTmemCols = 512;

// Fixed UMMA tile geometry: M=128, N=256, K=64 per UMMA (2 UMMAs per TileK=128)
constexpr int kMmaM = 128;
constexpr int kMmaN = 256;
constexpr int kMmaK = 64;
constexpr int kStageK = 128;
constexpr int kCodeBytesPerRow = 64;  // 128 E2M1 nibbles = 64 bytes
constexpr int kScaleBytesPerStage = 8;  // 128 / 16 = 8 UE4M3 bytes
constexpr int kUtccpTileBytes = 512;  // 32 rows x 16 bytes (128 rows x 4 scale bytes)

// TMEM column layout (total 320 cols used, 512 allocated <= kMaxTmemCols)
constexpr int kTmemAccCols = 256;       // cols [0, 256): 128x256 FP32 accumulator
constexpr int kTmemSfaBase = 256;       // cols [256, 288): 2 slots x 2 terms x 2 k-steps x 4 cols
constexpr int kTmemSfbBase = 288;       // cols [288, 320): 2 slots x 2 k-steps x 8 cols
constexpr int kTmemUsedCols = 320;
constexpr int kTmemAllocCols = 512;     // tcgen05.alloc requires power-of-2 in [32, 512]

static_assert(kTmemUsedCols <= kTmemAllocCols, "TMEM used cols must fit in allocated cols");
static_assert(kTmemAllocCols <= kMaxTmemCols, "TMEM alloc must be <= 512 cols");

// SMEM descriptor swizzle mode encodings (PTX ISA 8.6+ tcgen05 SmemDescriptor)
constexpr uint32_t kSwizzleNone = 0u;
constexpr uint32_t kSwizzle128B = 2u;
constexpr uint32_t kSwizzle64B = 4u;
constexpr uint32_t kSwizzle32B = 6u;

// Encode a 64-bit tcgen05 SMEM matrix descriptor.
//   bits [13:0]  : start_addr >> 4 (16B aligned)
//   bits [29:16] : leading_dim_offset >> 4 (LBO)
//   bits [45:32] : stride_dim_offset >> 4 (SBO)
//   bits [48:46] : version = 1 (required for tcgen05)
//   bits [51:49] : base_offset = 0 (for 128B-aligned SMEM buffers)
//   bit  [52]    : lbo_mode = 0
//   bits [63:61] : swizzle_mode (0=NONE, 2=128B, 4=64B, 6=32B)
ARBI_SM100_HD uint64_t make_smem_desc(
    uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t swizzle_mode)
{
    const uint64_t start = static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu);
    const uint64_t lbo = static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
    const uint64_t sbo = static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
    const uint64_t ver = 1ULL << 46;
    const uint64_t swz = static_cast<uint64_t>(swizzle_mode & 0x7u) << 61;
    return start | lbo | sbo | ver | swz;
}

// Encode a 32-bit tcgen05.mma instruction descriptor (idesc) for
// kind::mxf4nvf4.block_scale.scale_vec::4X (NVFP4: E2M1 x E2M1 -> F32, UE4M3 scales).
//   bits [5:4]   : sfb_id (0..3)
//   bits [9:7]   : a_format = 1 (E2M1)
//   bits [12:10] : b_format = 1 (E2M1)
//   bit  [15]    : a_major = 0 (K-major)
//   bit  [16]    : b_major = 0 (K-major)
//   bits [22:17] : n_dim >> 3
//   bit  [23]    : scale_format = 1 (UE4M3 for NVFP4; 0 = UE8M0 for MXFP4)
//   bits [28:24] : m_dim >> 4
//   bits [30:29] : sfa_id (0..3)
ARBI_SM100_HD uint32_t make_idesc_nvfp4(int m_dim, int n_dim, uint32_t sfa_id, uint32_t sfb_id)
{
    const uint32_t sfb = (sfb_id & 0x3u) << 4;
    const uint32_t a_fmt = 1u << 7;
    const uint32_t b_fmt = 1u << 10;
    const uint32_t n_enc = (static_cast<uint32_t>(n_dim >> 3) & 0x3Fu) << 17;
    const uint32_t sf_fmt = 1u << 23;  // UE4M3
    const uint32_t m_enc = (static_cast<uint32_t>(m_dim >> 4) & 0x1Fu) << 24;
    const uint32_t sfa = (sfa_id & 0x3u) << 29;
    return sfb | a_fmt | b_fmt | n_enc | sf_fmt | m_enc | sfa;
}

// Canonical utccp (tcgen05.cp.cta_group::1.32x128b.warpx4) byte offset within a
// 512-byte (32 rows x 16B) block-scale tile covering 128 rows x 4 scale bytes (K=64).
//   row in [0, 128), sk in [0, 4) -> byte offset in [0, 512).
ARBI_SM100_HD int pack_sf_tile_offset(int row, int sk)
{
    const int dp = row & 31;
    const int g4 = (row >> 5) & 3;
    return dp * 16 + g4 * 4 + sk;
}

// TMEM column offset helpers for double-buffered SFA / SFB scale tiles.
ARBI_SM100_HD uint32_t tmem_sfa_col(int slot, int term, int k_sub)
{
    return static_cast<uint32_t>(kTmemSfaBase + (((slot & 1) * 2 + (term & 1)) * 2 + (k_sub & 1)) * 4);
}

ARBI_SM100_HD uint32_t tmem_sfb_col(int slot, int k_sub, int n_half)
{
    return static_cast<uint32_t>(kTmemSfbBase + (((slot & 1) * 2 + (k_sub & 1)) * 2 + (n_half & 1)) * 4);
}

// Architecture dispatch routing helper (host-testable):
// Returns true iff the device is Blackwell DC sm_100a (CC 10.0) and a native
// sm_100 binary image is present in the fatbin.
ARBI_SM100_HD bool should_dispatch_sm100_tcgen05(
    int cc_major, int cc_minor, int kernel_binary_version, int tile_m, int tile_n, int tile_k, int k)
{
    if (cc_major != 10 || cc_minor != 0) {
        return false;
    }
    if (kernel_binary_version != 100) {
        return false;
    }
    if (tile_n != 256 || tile_k != 128) {
        return false;
    }
    if (tile_m != 32 && tile_m != 64 && tile_m != 128) {
        return false;
    }
    if (k <= 0 || (k & 255) != 0) {
        return false;
    }
    return true;
}

// Shared memory layout for 4-stage sm_100a tcgen05 persistent DP MoE kernel.
// All sizes are statically verified <= 227 KiB.
template <int TileM, int NS, int Terms>
struct alignas(128) NvFp4Tcgen05Shared {
    static_assert(TileM == 32 || TileM == 64 || TileM == 128);
    static_assert(NS == 3 || NS == 4);
    static_assert(Terms == 1 || Terms == 2);
    static constexpr int kStages = NS;
    static constexpr int kTileM = TileM;
    static constexpr int kTileN = kMmaN;
    static constexpr int kTerms = Terms;
    static constexpr int kMaxExperts = 512;

    // A codes padded to 128 rows in SMEM so M=128 tcgen05.mma reads uniformly for all TileM.
    alignas(128) uint8_t a_codes[NS][Terms * kMmaM * kCodeBytesPerRow];
    alignas(128) uint8_t b_codes[NS][kMmaN * kCodeBytesPerRow];
    alignas(128) uint8_t a_scales[NS][Terms * TileM * 16];
    alignas(128) uint8_t b_scales[NS][kMmaN * 16];
    // Packed canonical 32x16B utccp buffers for tcgen05.cp.32x128b.warpx4
    alignas(128) uint8_t sfa_utccp[NS][Terms][2][kUtccpTileBytes];
    alignas(128) uint8_t sfb_utccp[NS][2][2][kUtccpTileBytes];
    alignas(8) uint64_t tma_full[NS];
    alignas(8) uint64_t sf_ready[NS];
    alignas(8) uint64_t tma_empty[NS];
    alignas(8) uint64_t tmem_full;
    alignas(8) uint64_t tmem_empty;
    alignas(16) uint32_t tmem_addr;
    long long s_wsum[16];
    int s_eoff[kMaxExperts];
};

static_assert(sizeof(NvFp4Tcgen05Shared<128, 4, 1>) <= kMaxSmemBytes, "sm100<128,4,1> <= 227 KiB");
static_assert(sizeof(NvFp4Tcgen05Shared<64, 4, 1>) <= kMaxSmemBytes, "sm100<64,4,1> <= 227 KiB");
static_assert(sizeof(NvFp4Tcgen05Shared<32, 4, 1>) <= kMaxSmemBytes, "sm100<32,4,1> <= 227 KiB");
static_assert(sizeof(NvFp4Tcgen05Shared<128, 4, 2>) <= kMaxSmemBytes, "sm100<128,4,2> <= 227 KiB");
static_assert(sizeof(NvFp4Tcgen05Shared<64, 4, 2>) <= kMaxSmemBytes, "sm100<64,4,2> <= 227 KiB");
static_assert(sizeof(NvFp4Tcgen05Shared<32, 4, 2>) <= kMaxSmemBytes, "sm100<32,4,2> <= 227 KiB");

#undef ARBI_SM100_HD

}  // namespace arbi::streamk::sm100_tcgen05

// ===========================================================================
// Device-side tcgen05 PTX primitives & persistent MoE kernel (CUDA builds)
// ===========================================================================
#if !defined(ARBI_SM100_TCGEN05_HOST_ONLY) && defined(__CUDACC__)

#include "moe/nvfp4/_streamk_nvfp4_loader.cuh"
#include "common/pdl.cuh"

namespace arbi::streamk::sm100_tcgen05 {

__device__ __forceinline__ void tcgen05_alloc(uint32_t* smem_tmem_addr, uint32_t ncols)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
        :: "r"(smem_u32addr(smem_tmem_addr)), "r"(ncols)
        : "memory");
#else
    (void)smem_tmem_addr;
    (void)ncols;
#endif
}

__device__ __forceinline__ void tcgen05_dealloc(uint32_t tmem_base, uint32_t ncols)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
        :: "r"(tmem_base), "r"(ncols)
        : "memory");
#else
    (void)tmem_base;
    (void)ncols;
#endif
}

__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4(uint32_t tmem_dst, uint64_t smem_desc)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
        :: "r"(tmem_dst), "l"(smem_desc)
        : "memory");
#else
    (void)tmem_dst;
    (void)smem_desc;
#endif
}

__device__ __forceinline__ void tcgen05_mma_nvfp4(
    uint32_t tmem_d,
    uint64_t a_desc,
    uint64_t b_desc,
    uint32_t idesc,
    uint32_t sfa_tmem,
    uint32_t sfb_tmem,
    uint32_t enable_d)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
        "[%0], %1, %2, %3, [%4], [%5], p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc),
           "r"(sfa_tmem), "r"(sfb_tmem), "r"(enable_d)
        : "memory");
#else
    (void)tmem_d;
    (void)a_desc;
    (void)b_desc;
    (void)idesc;
    (void)sfa_tmem;
    (void)sfb_tmem;
    (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_commit(uint64_t* mbar)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
        :: "r"(smem_u32addr(mbar))
        : "memory");
#else
    (void)mbar;
#endif
}

__device__ __forceinline__ void tcgen05_ld_x16(float (&r)[16], uint32_t tmem_addr)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
          "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
        : "r"(tmem_addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#else
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        r[i] = 0.0f;
    }
    (void)tmem_addr;
#endif
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync()
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// TMEM Epilogue Runners (128 epilogue threads: ewarp 0..3 x elane 0..31)
// Each thread owns one full row r = ewarp * 32 + elane across N=256 columns,
// draining 16 FP32 accumulators at a time via tcgen05.ld.32x32b.x16.b32.
// ---------------------------------------------------------------------------
template <int TileM, int EpilogueMode, int Terms>
__device__ __forceinline__ void run_tcgen05_epilogue(
    uint32_t tmem_base,
    int ewarp,
    int elane,
    int expert,
    int row_base,
    int m_valid,
    int n0,
    int M_total,
    int N,
    int w_groups,
    const float* __restrict__ a_gs,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    float act_p0,
    float act_p1,
    uint8_t* __restrict__ out_scale)
{
    const int r = ewarp * 32 + elane;
    const bool r_valid = (r < TileM) && (r < m_valid);
    const int gr = row_base + r;
    const uint32_t tmem_row_base = tmem_base + (static_cast<uint32_t>(ewarp * 32) << 16);

    if constexpr (EpilogueMode == 0) {
        // StoreBf16
        const float as = (r_valid && a_gs != nullptr) ? a_gs[gr] : 1.0f;
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;
        #pragma unroll 1
        for (int c = 0; c < kMmaN; c += 16) {
            float v[16];
            tcgen05_ld_x16(v, tmem_row_base + static_cast<uint32_t>(c));
            if (r_valid && (n0 + c) < N) {
                const int64_t dst_row = static_cast<int64_t>(gr) * N;
                #pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const int col = n0 + c + i;
                    if (col >= N) {
                        break;
                    }
                    const float wg =
                        (w_gs != nullptr && w_groups > 1)
                            ? w_gs[static_cast<int64_t>(expert) * w_groups + (col / per_group)]
                            : wg_single;
                    const float s = as * wg;
                    store_bf16_pair(out, dst_row + col, col, N, v[i] * s, v[i + 1] * s);
                }
            }
        }
    } else if constexpr (EpilogueMode == 2) {
        // WeightedScatterAddBf16 (w2 ep2 fused scatter-add)
        const int dst_tok = r_valid ? token_ids[gr] : -1;
        const float rw =
            (dst_tok >= 0)
                ? ((a_gs != nullptr ? a_gs[gr] : 1.0f) *
                   (routing_weights != nullptr ? routing_weights[gr] : 1.0f))
                : 0.0f;
        const int per_group = (w_groups > 1) ? (N / w_groups) : N;
        const float wg_single =
            (w_gs != nullptr && w_groups <= 1) ? w_gs[static_cast<int64_t>(expert)] : 1.0f;
        const bool vec2_ok = ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u) && ((N & 1) == 0);
        __nv_bfloat16* dst_p =
            (dst_tok >= 0) ? (out + static_cast<int64_t>(dst_tok) * N) : nullptr;
        #pragma unroll 1
        for (int c = 0; c < kMmaN; c += 16) {
            float v[16];
            tcgen05_ld_x16(v, tmem_row_base + static_cast<uint32_t>(c));
            if (dst_p != nullptr && (n0 + c) < N) {
                #pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const int col = n0 + c + i;
                    if (col >= N) {
                        break;
                    }
                    const float wg =
                        (w_gs != nullptr && w_groups > 1)
                            ? w_gs[static_cast<int64_t>(expert) * w_groups + (col / per_group)]
                            : wg_single;
                    const float s = rw * wg;
                    __nv_bfloat16* q = dst_p + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    if (vec2_ok) {
                        red_add_bf162(q, v[i] * s, v[i + 1] * s);
                    } else {
                        atomicAdd(q, __float2bfloat16_rn(v[i] * s));
                        if (col + 1 < N) {
                            atomicAdd(q + 1, __float2bfloat16_rn(v[i + 1] * s));
                        }
                    }
#endif
                }
            }
        }
    } else if constexpr (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4) {
        // FusedSiluMulBf16 / SoftcapSwiGLU / FusedSiluMulFp32
        // Gate sits in TMEM cols [0, 128), Up sits in TMEM cols [128, 256).
        const int pair = N >> 1;
        const float as = (r_valid && a_gs != nullptr) ? a_gs[gr] : 1.0f;
        const float wg_g =
            (w_gs != nullptr) ? w_gs[static_cast<int64_t>(expert) * w_groups] : 1.0f;
        const float wg_u =
            (w_gs != nullptr)
                ? w_gs[static_cast<int64_t>(expert) * w_groups + (w_groups > 1 ? 1 : 0)]
                : 1.0f;
        const float sg = as * wg_g;
        const float su = as * wg_u;
        const float inv_gc = (EpilogueMode == 3) ? (1.0f / act_p0) : 0.0f;
        const float inv_uc = (EpilogueMode == 3) ? (1.0f / act_p1) : 0.0f;

        auto apply_act = [&](float gv, float uv) -> float {
            const float sig = 1.0f / (1.0f + __expf(-gv));
            if constexpr (EpilogueMode == 3) {
                const float gcap = act_p0 * tanhf(gv * inv_gc);
                const float ucap = act_p1 * tanhf(uv * inv_uc);
                return __fmul_rn(__fmul_rn(gcap, sig), ucap);
            } else {
                return (gv * sig) * uv;
            }
        };

        #pragma unroll 1
        for (int c = 0; c < 128; c += 16) {
            float gv[16], uv[16];
            tcgen05_ld_x16(gv, tmem_row_base + static_cast<uint32_t>(c));
            tcgen05_ld_x16(uv, tmem_row_base + static_cast<uint32_t>(128 + c));
            if (r_valid && (n0 + c) < pair) {
                const int64_t dst_row = static_cast<int64_t>(gr) * pair;
                #pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const int col = n0 + c + i;
                    if (col >= pair) {
                        break;
                    }
                    const float y0 = apply_act(gv[i] * sg, uv[i] * su);
                    const float y1 = apply_act(gv[i + 1] * sg, uv[i + 1] * su);
                    if constexpr (EpilogueMode == 4) {
                        float* out_f = reinterpret_cast<float*>(out);
                        if (col + 1 < pair) {
                            *reinterpret_cast<float2*>(out_f + dst_row + col) = make_float2(y0, y1);
                        } else {
                            out_f[dst_row + col] = y0;
                        }
                    } else {
                        store_bf16_pair(out, dst_row + col, col, pair, y0, y1);
                    }
                }
            }
        }
    } else if constexpr (EpilogueMode == 7) {
        // Epilogue-fused SwiGLU -> NVFP4 (Terms=1 or Terms=2)
        // Each thread holds a full 16-element NVFP4 block in registers (zero warp shuffles!).
        const int pair = N >> 1;
        const float as = (r_valid && a_gs != nullptr) ? a_gs[gr] : 1.0f;
        const float wg_g =
            (w_gs != nullptr) ? w_gs[static_cast<int64_t>(expert) * w_groups] : 1.0f;
        const float wg_u =
            (w_gs != nullptr)
                ? w_gs[static_cast<int64_t>(expert) * w_groups + (w_groups > 1 ? 1 : 0)]
                : 1.0f;
        const float sg = as * wg_g;
        const float su = as * wg_u;
        const float gs = (act_p0 > 0.0f) ? act_p0 : 0.25f;
        const float inv_gs_6 = 1.0f / (6.0f * gs);
        const int64_t code_stride = static_cast<int64_t>(pair >> 1);
        const int64_t scale_stride = static_cast<int64_t>(pair >> 4);
        const int64_t code_plane_stride = static_cast<int64_t>(M_total) * code_stride;
        const int64_t scale_plane_stride = static_cast<int64_t>(M_total) * scale_stride;
        uint8_t* out_code = reinterpret_cast<uint8_t*>(out);

        #pragma unroll 1
        for (int c = 0; c < 128; c += 16) {
            float gv[16], uv[16];
            tcgen05_ld_x16(gv, tmem_row_base + static_cast<uint32_t>(c));
            tcgen05_ld_x16(uv, tmem_row_base + static_cast<uint32_t>(128 + c));
            const int col0 = n0 + c;
            if (!r_valid || col0 >= pair) {
                continue;
            }
            float y[16];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float gval = gv[i] * sg;
                const float uval = uv[i] * su;
                y[i] = (gval / (1.0f + __expf(-gval))) * uval;
                amax = fmaxf(amax, fabsf(y[i]));
            }
            const int sb = ep_ue4m3_ceil(amax * inv_gs_6);
            const float step = ep_ue4m3_value(sb) * gs;
            const float inv = (amax > 0.0f && step > 0.0f) ? (1.0f / step) : 0.0f;
            uint8_t bytes0[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bytes0[i] = ep_cvt_f32x2_to_e2m1x2(y[2 * i] * inv, y[2 * i + 1] * inv);
            }
            const int blk_idx = col0 >> 4;
            const int64_t c_off =
                static_cast<int64_t>(gr) * code_stride + (static_cast<int64_t>(blk_idx) << 3);
            const int64_t s_off = static_cast<int64_t>(gr) * scale_stride + blk_idx;
            *reinterpret_cast<uint2*>(out_code + c_off) = *reinterpret_cast<const uint2*>(bytes0);
            out_scale[s_off] = static_cast<uint8_t>(inv != 0.0f ? sb : 0);

            if constexpr (Terms == 2) {
                float res[16];
                float ramax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 q =
                        (inv != 0.0f) ? ep_cvt_e2m1x2_to_f32x2(bytes0[i]) : make_float2(0.0f, 0.0f);
                    res[2 * i] = y[2 * i] - q.x * step;
                    res[2 * i + 1] = y[2 * i + 1] - q.y * step;
                    ramax = fmaxf(ramax, fmaxf(fabsf(res[2 * i]), fabsf(res[2 * i + 1])));
                }
                const int sb1 = ep_ue4m3_ceil(ramax * inv_gs_6);
                const float step1 = ep_ue4m3_value(sb1) * gs;
                const float inv1 = (ramax > 0.0f && step1 > 0.0f) ? (1.0f / step1) : 0.0f;
                uint8_t bytes1[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bytes1[i] = ep_cvt_f32x2_to_e2m1x2(res[2 * i] * inv1, res[2 * i + 1] * inv1);
                }
                *reinterpret_cast<uint2*>(out_code + code_plane_stride + c_off) =
                    *reinterpret_cast<const uint2*>(bytes1);
                out_scale[scale_plane_stride + s_off] = static_cast<uint8_t>(inv1 != 0.0f ? sb1 : 0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Blackwell DC sm_100a Persistent 3D-TMA + tcgen05.mma NVFP4 Grouped-MoE Kernel
// ---------------------------------------------------------------------------
template <int TileM, int EpilogueMode, int Terms = 1>
__global__ void __launch_bounds__(256, 1) streamk_nvfp4_tcgen05_moe_dp_kernel(
    const __grid_constant__ NvFp4TmaDesc a_code_desc,
    const __grid_constant__ NvFp4TmaDesc a_scale_desc,
    const __grid_constant__ NvFp4TmaDesc w_code_desc,
    const __grid_constant__ NvFp4TmaDesc w_scale_desc,
    const float* __restrict__ a_gs,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ out,
    int num_experts,
    int M_total,
    int N,
    int K,
    int w_groups,
    float act_p0 = 0.0f,
    float act_p1 = 0.0f,
    uint8_t* __restrict__ out_scale = nullptr)
{
#if ARBI_STREAMK_HAS_SM100_TCGEN05
    static_assert(Terms == 1 || Terms == 2, "Terms must be 1 or 2");
    constexpr int kNS = 4;
    constexpr int kCH = 128;
    constexpr bool kFused =
        (EpilogueMode == 1 || EpilogueMode == 3 || EpilogueMode == 4 || EpilogueMode == 7);

    const int n_tiles = (N + kMmaN - 1) / kMmaN;
    const int k_tiles = K >> 7;  // TileK = 128
    const int P_dp = static_cast<int>(gridDim.x);
    const int cta = static_cast<int>(blockIdx.x);
    if (num_experts <= 0 || n_tiles <= 0 || k_tiles <= 0 || cta >= P_dp) {
        arbi_pdl_wait();
        arbi_pdl_release();
        return;
    }

    extern __shared__ __align__(128) uint8_t shared_bytes[];
    auto& sh = *reinterpret_cast<NvFp4Tcgen05Shared<TileM, kNS, Terms>*>(shared_bytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNumWarps = 8;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kNS; ++s) {
            tma_mbar_init(&sh.tma_full[s], 1);
            tma_mbar_init(&sh.sf_ready[s], 32);
            tma_mbar_init(&sh.tma_empty[s], 1);
        }
        tma_mbar_init(&sh.tmem_full, 1);
        tma_mbar_init(&sh.tmem_empty, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0) {
        tcgen05_alloc(&sh.tmem_addr, static_cast<uint32_t>(kTmemAllocCols));
    }
    arbi_pdl_wait();

    const bool use_smem_eoff = (num_experts < NvFp4Tcgen05Shared<TileM, kNS, Terms>::kMaxExperts);
    if (use_smem_eoff) {
        for (int e = tid; e <= num_experts; e += 256) {
            sh.s_eoff[e] = expert_offsets[e];
        }
    }
    long long my_m_tiles = 0;
    for (int e = tid; e < num_experts; e += 256) {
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
        sh.s_wsum[warp] = my_m_tiles;
    }
    __syncthreads();

    int total_m_tiles = 0;
    #pragma unroll
    for (int w_i = 0; w_i < kNumWarps; ++w_i) {
        total_m_tiles += static_cast<int>(sh.s_wsum[w_i]);
    }
    const int total_units_i = total_m_tiles * n_tiles;
    const uint32_t tmem_base = sh.tmem_addr;
    if (total_units_i <= 0) {
        if (warp == 0) {
            tcgen05_dealloc(tmem_base, static_cast<uint32_t>(kTmemAllocCols));
        }
        arbi_pdl_release();
        return;
    }

    const int32_t* eoff_ptr = use_smem_eoff ? sh.s_eoff : expert_offsets;
    const int half2 = kFused ? (N >> 1) : kCH;

    auto advance_expert = [&](int& e_cur, int& e_u0, int& e_u1, int& t_off, int& t_cnt,
                              int target_u) {
        while (target_u >= e_u1) {
            e_u0 = e_u1;
            ++e_cur;
            t_off = eoff_ptr[e_cur];
            t_cnt = eoff_ptr[e_cur + 1] - t_off;
            if (t_cnt > 0) {
                e_u1 += ((t_cnt + TileM - 1) / TileM) * n_tiles;
            }
        }
    };

    if (warp == 0) {
        // ---- Warp 0: 3D-TMA Producer (single-thread issue, B reused across Terms=2) ----
        if (tid == 0) {
            const CUtensorMap* ac_map = reinterpret_cast<const CUtensorMap*>(&a_code_desc);
            const CUtensorMap* as_map = reinterpret_cast<const CUtensorMap*>(&a_scale_desc);
            const CUtensorMap* wc_map = reinterpret_cast<const CUtensorMap*>(&w_code_desc);
            const CUtensorMap* ws_map = reinterpret_cast<const CUtensorMap*>(&w_scale_desc);
            constexpr uint32_t kTxACode = static_cast<uint32_t>(TileM * kCodeBytesPerRow);
            constexpr uint32_t kTxAScale = static_cast<uint32_t>(TileM * 16);
            constexpr uint32_t kTxBCode = 2u * 128u * 64u;
            constexpr uint32_t kTxBScale = 2u * 128u * 16u;

            int g_ks = 0;
            int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;
            for (int u = cta; u < total_units_i; u += P_dp) {
                advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
                const int local_u = u - e_u0;
                const int m_tile = local_u / n_tiles;
                const int n_tile = local_u % n_tiles;
                const int row_base = t_off + m_tile * TileM;
                const int n0 = kFused ? (n_tile * kCH) : (n_tile * kMmaN);

                #pragma unroll 1
                for (int ks = 0; ks < k_tiles; ++ks) {
                    const int stage = g_ks & (kNS - 1);
                    const uint32_t phase = 1u ^ ((g_ks / kNS) & 1u);
                    tma_mbar_wait(&sh.tma_empty[stage], phase);

                    const bool load_sc = ((ks & 1) == 0);
                    const int sc_slot = (g_ks >> 1) & (kNS - 1);
                    tma_mbar_expect_tx(
                        &sh.tma_full[stage],
                        static_cast<uint32_t>(Terms) * kTxACode + kTxBCode +
                            (load_sc ? (static_cast<uint32_t>(Terms) * kTxAScale + kTxBScale) : 0u));

                    #pragma unroll
                    for (int t = 0; t < Terms; ++t) {
                        tma_load_3d(
                            sh.a_codes[stage] + t * (kMmaM * kCodeBytesPerRow), ac_map,
                            ks * kCodeBytesPerRow, row_base, t, &sh.tma_full[stage]);
                    }
                    tma_load_3d(
                        sh.b_codes[stage], wc_map, ks * kCodeBytesPerRow, n0, e_cur,
                        &sh.tma_full[stage]);
                    tma_load_3d(
                        sh.b_codes[stage] + 128 * kCodeBytesPerRow, wc_map, ks * kCodeBytesPerRow,
                        n0 + half2, e_cur, &sh.tma_full[stage]);

                    if (load_sc) {
                        const int c0_sc = ks * kScaleBytesPerStage;
                        #pragma unroll
                        for (int t = 0; t < Terms; ++t) {
                            tma_load_3d(
                                sh.a_scales[sc_slot] + t * (TileM * 16), as_map, c0_sc, row_base,
                                t, &sh.tma_full[stage]);
                        }
                        tma_load_3d(
                            sh.b_scales[sc_slot], ws_map, c0_sc, n0, e_cur, &sh.tma_full[stage]);
                        tma_load_3d(
                            sh.b_scales[sc_slot] + 128 * 16, ws_map, c0_sc, n0 + half2, e_cur,
                            &sh.tma_full[stage]);
                    }
                    ++g_ks;
                }
            }
        }
    } else if (warp == 1) {
        // ---- Warp 1: Coalesced SMEM Scale-Factor Packer (linear -> 32x16B utccp) ----
        int g_ks = 0;
        for (int u = cta; u < total_units_i; u += P_dp) {
            #pragma unroll 1
            for (int ks = 0; ks < k_tiles; ++ks) {
                const int stage = g_ks & (kNS - 1);
                const uint32_t phase = (g_ks / kNS) & 1u;
                const int sc_slot = (g_ks >> 1) & (kNS - 1);
                const int sc_half = (ks & 1) * kScaleBytesPerStage;
                tma_mbar_wait(&sh.tma_full[stage], phase);

                // Pack SFA: 128 rows x 4 scale bytes per K=64 step into 32x16B utccp layout
                #pragma unroll
                for (int t = 0; t < Terms; ++t) {
                    const uint8_t* as_base = sh.a_scales[sc_slot] + t * (TileM * 16) + sc_half;
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        uint32_t w0 = *reinterpret_cast<const uint32_t*>(as_base + lane * 16 + s * 4);
                        uint32_t w1 = (TileM > 32)
                                          ? *reinterpret_cast<const uint32_t*>(
                                                as_base + (lane + 32) * 16 + s * 4)
                                          : 0u;
                        uint32_t w2 = (TileM > 64)
                                          ? *reinterpret_cast<const uint32_t*>(
                                                as_base + (lane + 64) * 16 + s * 4)
                                          : 0u;
                        uint32_t w3 = (TileM > 64)
                                          ? *reinterpret_cast<const uint32_t*>(
                                                as_base + (lane + 96) * 16 + s * 4)
                                          : 0u;
                        *reinterpret_cast<uint4*>(sh.sfa_utccp[stage][t][s] + lane * 16) =
                            make_uint4(w0, w1, w2, w3);
                    }
                }
                // Pack SFB: 256 cols (2 halves x 128 cols) x 4 scale bytes per K=64 step
                const uint8_t* bs_base = sh.b_scales[sc_slot] + sc_half;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t* bh = bs_base + h * (128 * 16);
                        uint32_t w0 = *reinterpret_cast<const uint32_t*>(bh + lane * 16 + s * 4);
                        uint32_t w1 =
                            *reinterpret_cast<const uint32_t*>(bh + (lane + 32) * 16 + s * 4);
                        uint32_t w2 =
                            *reinterpret_cast<const uint32_t*>(bh + (lane + 64) * 16 + s * 4);
                        uint32_t w3 =
                            *reinterpret_cast<const uint32_t*>(bh + (lane + 96) * 16 + s * 4);
                        *reinterpret_cast<uint4*>(sh.sfb_utccp[stage][s][h] + lane * 16) =
                            make_uint4(w0, w1, w2, w3);
                    }
                }
                tma_fence_async_reads();
                tma_mbar_arrive(&sh.sf_ready[stage]);
                ++g_ks;
            }
        }
    } else if (warp == 2) {
        // ---- Warp 2 (tid == 64): Single-Thread UTCCP + UTCOMMA.4X Issuer ----
        if (lane == 0) {
            constexpr uint32_t kIdesc = make_idesc_nvfp4(kMmaM, kMmaN, 0u, 0u);
            int g_ks = 0;
            uint32_t tmem_empty_phase = 1u;
            for (int u = cta; u < total_units_i; u += P_dp) {
                tma_mbar_wait(&sh.tmem_empty, tmem_empty_phase);
                tmem_empty_phase ^= 1u;

                #pragma unroll 1
                for (int ks = 0; ks < k_tiles; ++ks) {
                    const int stage = g_ks & (kNS - 1);
                    const uint32_t phase = (g_ks / kNS) & 1u;
                    const int sf_slot = g_ks & 1;
                    tma_mbar_wait(&sh.sf_ready[stage], phase);

                    const uint32_t a_stage_addr = smem_u32addr(sh.a_codes[stage]);
                    const uint32_t b_stage_addr = smem_u32addr(sh.b_codes[stage]);

                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        // Copy SFB (2 x 512B = 8 TMEM cols) ONCE per K=64 step (reused across Terms=2!)
                        const uint32_t sfb_tmem_0 = tmem_base + tmem_sfb_col(sf_slot, s, 0);
                        const uint32_t sfb_tmem_1 = tmem_base + tmem_sfb_col(sf_slot, s, 1);
                        const uint64_t sfb_desc_0 = make_smem_desc(
                            smem_u32addr(sh.sfb_utccp[stage][s][0]), 16u, 128u, kSwizzleNone);
                        const uint64_t sfb_desc_1 = make_smem_desc(
                            smem_u32addr(sh.sfb_utccp[stage][s][1]), 16u, 128u, kSwizzleNone);
                        tcgen05_cp_32x128b_warpx4(sfb_tmem_0, sfb_desc_0);
                        tcgen05_cp_32x128b_warpx4(sfb_tmem_1, sfb_desc_1);

                        const uint64_t b_desc = make_smem_desc(
                            b_stage_addr + static_cast<uint32_t>(s * 32), 16u, 512u, kSwizzle64B);

                        #pragma unroll
                        for (int t = 0; t < Terms; ++t) {
                            const uint32_t sfa_tmem = tmem_base + tmem_sfa_col(sf_slot, t, s);
                            const uint64_t sfa_desc = make_smem_desc(
                                smem_u32addr(sh.sfa_utccp[stage][t][s]), 16u, 128u, kSwizzleNone);
                            tcgen05_cp_32x128b_warpx4(sfa_tmem, sfa_desc);

                            const uint64_t a_desc = make_smem_desc(
                                a_stage_addr +
                                    static_cast<uint32_t>(t * (kMmaM * kCodeBytesPerRow) + s * 32),
                                16u, 512u, kSwizzle64B);

                            const uint32_t enable_d = (ks == 0 && s == 0 && t == 0) ? 0u : 1u;
                            tcgen05_mma_nvfp4(
                                tmem_base, a_desc, b_desc, kIdesc, sfa_tmem, sfb_tmem_0, enable_d);
                        }
                    }
                    // Release SMEM stage back to TMA producer once UMMA has consumed it
                    tcgen05_commit(&sh.tma_empty[stage]);
                    ++g_ks;
                }
                // Signal epilogue warpgroup that TMEM accumulators for this tile are ready
                tcgen05_commit(&sh.tmem_full);
            }
        }
    } else if (warp >= 4) {
        // ---- Warpgroup 1 (warps 4..7, 128 threads): TMEM Epilogue Consumer ----
        const int ewarp = warp - 4;
        uint32_t tmem_full_phase = 0u;
        int e_cur = -1, e_u0 = 0, e_u1 = 0, t_off = 0, t_cnt = 0;

        for (int u = cta; u < total_units_i; u += P_dp) {
            advance_expert(e_cur, e_u0, e_u1, t_off, t_cnt, u);
            const int local_u = u - e_u0;
            const int m_tile = local_u / n_tiles;
            const int n_tile = local_u % n_tiles;
            const int m_start = m_tile * TileM;
            const int m_valid = (m_start + TileM < t_cnt) ? TileM : (t_cnt - m_start);
            const int row_base = t_off + m_start;
            const int n0 = kFused ? (n_tile * kCH) : (n_tile * kMmaN);

            tma_mbar_wait(&sh.tmem_full, tmem_full_phase);
            tmem_full_phase ^= 1u;
            tcgen05_fence_after_thread_sync();

            if (u + P_dp >= total_units_i) {
                arbi_pdl_release();
            }

            run_tcgen05_epilogue<TileM, EpilogueMode, Terms>(
                tmem_base, ewarp, lane, e_cur, row_base, m_valid, n0, M_total, N, w_groups, a_gs,
                w_gs, token_ids, routing_weights, out, act_p0, act_p1, out_scale);

            __syncwarp();
            if (lane == 0) {
                tma_mbar_arrive(&sh.tmem_empty);
            }
        }
        if (cta >= total_units_i) {
            arbi_pdl_release();
        }
    }

    __syncthreads();
    if (warp == 0) {
        tcgen05_dealloc(tmem_base, static_cast<uint32_t>(kTmemAllocCols));
    }
#else
    (void)a_code_desc;
    (void)a_scale_desc;
    (void)w_code_desc;
    (void)w_scale_desc;
    (void)a_gs;
    (void)w_gs;
    (void)expert_offsets;
    (void)token_ids;
    (void)routing_weights;
    (void)out;
    (void)num_experts;
    (void)M_total;
    (void)N;
    (void)K;
    (void)w_groups;
    (void)act_p0;
    (void)act_p1;
    (void)out_scale;
#endif
}

}  // namespace arbi::streamk::sm100_tcgen05

#endif  // !ARBI_SM100_TCGEN05_HOST_ONLY && __CUDACC__
