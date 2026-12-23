// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Blackwell (sm_120+) TMA cp.async.bulk + mbarrier MoE prefill kernel for
// ARBI 2D L=16 w20lloyd-tb trellis shape 111 (TILE_M=128, TILE_N=128, TILE_K=128).
//
// Why a dedicated sm_120+ kernel:
//   - Replaces 1,536 cp.async.cg instructions/k-tile (6 per thread x 256 threads)
//     and per-thread a_off/b_off address tables with 16 1D TMA cp.async.bulk
//     instructions issued by lane 0 of warp 0 (8x 2048 B for A + 8x 128*R B for
//     N-major B), eliminating register pressure and LSU issue contention.
//   - Holds per-row activation scales in 1 lazy register/lane broadcast via
//     1-cycle __shfl_sync (REG_SCALE), saving 1,024 B of SMEM so R<=8 fits in
//     <= 49,424 B (<= 49 KB -> 2 CTAs/SM = 16 warps/SM) while keeping the 256 B
//     Lloyd LUT in SMEM (`sGrid`) and achieving 0 register spills at 128 regs/thread.
//   - Guarded by `__CUDA_ARCH__ >= 1200` (device) and `major >= 12` (host) so it
//     covers sm_120 (RTX 5090) and sm_121 (DGX Spark) with zero impact on sm_89.
#pragma once

#include "common/pdl.cuh"
#include "format/trellis_codec.cuh"
#include "arbi_i8_mma.cuh"
#include "arbi_i8_outc.cuh"

namespace arbi_i8_tma {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint32_t smem_u32(const void* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t arrive_count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(arrive_count)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t phase)
{
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_TMA_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra.uni LAB_TMA_WAIT;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory");
}

__device__ __forceinline__ void cp_async_bulk_1d(void* smem_dst, const void* gmem_src,
                                                 uint32_t bytes, uint64_t* mbar)
{
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(smem_u32(mbar))
        : "memory");
}
#endif

template <int R, int STAGES>
__host__ __device__ constexpr int tma_sm120_smem_bytes()
{
    // sA: STAGES * 128 * 128 B
    // sB: STAGES * 8 * 8 * (16 * R) B (N-major [NT16=8][KT16=8][4*R words])
    // sGrid: 256 B (64 uint32 words)
    // full_mbar: STAGES * 8 B (aligned to 16 B)
    constexpr int A_STAGE = 128 * 128;
    constexpr int B_STAGE = 8 * 8 * 16 * R;
    constexpr int MAINLOOP = STAGES * (A_STAGE + B_STAGE) + 256 + ((STAGES * 8 + 15) & ~15);
    // Epilogue sC32 uses CM=4 -> 4 * 16 * 136 * 4 = 34,816 B < STAGES * (A_STAGE + B_STAGE)
    return MAINLOOP;
}

template <int R, int STAGES, int MINBLK, int WALK>
__global__ __launch_bounds__(256, MINBLK) void arbi_i8_moe_tma_sm120_kernel(
    const I8MoeSeg seg, int M, int K, int N, int ldc, float w_scale, int a_ld)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int TILE_M = 128;
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 128;
    constexpr int WMT = 8;
    constexpr int KT32 = 4;
    constexpr int KT16 = 8;
    constexpr int NT16 = 8;
    constexpr int TILE_WORDS = 4 * R;
    constexpr int A_STAGE_BYTES = TILE_M * TILE_K;          // 16,384 B
    constexpr int B_STAGE_WORDS = NT16 * KT16 * TILE_WORDS; // 2,048 words at R=8
    constexpr int B_STAGE_BYTES = B_STAGE_WORDS * 4;        // 8,192 B at R=8
    constexpr int B_NT_BYTES = KT16 * TILE_WORDS * 4;       // 1,024 B at R=8
    constexpr uint32_t STAGE_TX_BYTES = static_cast<uint32_t>(A_STAGE_BYTES + B_STAGE_BYTES);
    constexpr uint32_t I2F_BIAS_BITS = 0x4B400000u;
    constexpr float I2F_BIAS = 12582912.0f;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint32_t* sB_base = reinterpret_cast<uint32_t*>(smem_raw + (size_t) STAGES * A_STAGE_BYTES);
    uint32_t* sGrid =
        reinterpret_cast<uint32_t*>(smem_raw + (size_t) STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(
        smem_raw + (size_t) STAGES * (A_STAGE_BYTES + B_STAGE_BYTES) + 256);

    auto sA = [&](int st) -> int8_t* { return sA_base + (size_t) st * A_STAGE_BYTES; };
    auto sB = [&](int st) -> uint32_t* { return sB_base + (size_t) st * B_STAGE_WORDS; };

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int grp = lane >> 2;
    const int tid = lane & 3;

    // One-time CTA setup: load 256 B Lloyd LUT into sGrid and init mbarriers.
    if (t < 64)
    {
        const uint32_t* g_table = reinterpret_cast<const uint32_t*>(arbi::wf::kArbiLloydW20LutDev);
        sGrid[t] = g_table[t];
    }
    if (t == 0)
    {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) mbar_init(&full_mbar[st], 1u);
    }
    __syncthreads();

    uint32_t mbar_phases = 0u;

    arbi_pdl_wait();

    const int n_tiles = N / TILE_N;
    const int k_iters = K / TILE_K;
    const int k32_total = K >> 5;
    const int k16_total = K >> 4;

    auto issue_stage = [&](int st, int it, int z, int e, int block_m, int block_n) {
        if (t == 0)
        {
            const int8_t* A = seg.A[z];
            const uint32_t* B = reinterpret_cast<const uint32_t*>(seg.B_ptrs[z][e]);
            uint64_t* mbar = &full_mbar[st];
            mbar_arrive_expect_tx(mbar, STAGE_TX_BYTES);
            const int8_t* a_ptr = A + ((size_t) (block_m >> 4) * k32_total + it * KT32) * 512;
            int8_t* sa_dst = sA(st);
            const size_t a_mt_stride = (size_t) k32_total * 512;
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt)
                cp_async_bulk_1d(sa_dst + mt * 2048, a_ptr + mt * a_mt_stride, 2048u, mbar);

            const uint32_t* b_ptr =
                B + ((size_t) (block_n >> 4) * k16_total + it * KT16) * TILE_WORDS;
            uint32_t* sb_dst = sB(st);
            const size_t b_nt_stride = (size_t) k16_total * TILE_WORDS;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                cp_async_bulk_1d(sb_dst + nt * (KT16 * TILE_WORDS), b_ptr + nt * b_nt_stride,
                                 static_cast<uint32_t>(B_NT_BYTES), mbar);
        }
    };

    auto run_tile = [&](int z, int mt_idx, int nt_idx) {
        const int e = seg.tile_expert[mt_idx];
        const int block_m = seg.tile_row0[mt_idx];
        const int block_n = nt_idx * TILE_N;
        const float* a_scale = seg.a_scale[z];
        const OutC C = seg.C[z];
        const half* svh = reinterpret_cast<const half*>(seg.svh_ptrs[z][e]);

        float facc[WMT][2][4];
        #pragma unroll
        for (int mm = 0; mm < WMT; ++mm)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int r = 0; r < 4; ++r) facc[mm][h][r] = 0.0f;

        // Prologue: issue up to STAGES - 1 stages ahead (at least it=0).
        const int pre_stages = (STAGES - 1) < k_iters ? (STAGES - 1) : k_iters;
        for (int s = 0; s < pre_stages; ++s) issue_stage(s, s, z, e, block_m, block_n);

        #pragma unroll 1
        for (int it = 0; it < k_iters; ++it)
        {
            const int cur = it % STAGES;
            const int nxt_it = it + (STAGES - 1);
            if (nxt_it < k_iters) issue_stage(nxt_it % STAGES, nxt_it, z, e, block_m, block_n);

            mbar_wait_parity(&full_mbar[cur], (mbar_phases >> cur) & 1u);
            mbar_phases ^= (1u << cur);

            // Decode this warp's N-slice (nt = warp, N-major in sB) for all 4 k32 steps.
            const uint32_t* sb_warp = sB(cur) + (size_t) warp * (KT16 * TILE_WORDS);
            uint32_t bfk[KT32][2][2];
            #pragma unroll
            for (int kk = 0; kk < KT32; ++kk)
            {
                uint32_t v0[2], v1[2];
                arbi::wf::arbi_trellis_w20_decode_gather<R>(
                    lane, [&](int j) { return sb_warp[(2 * kk) * TILE_WORDS + j]; }, sGrid, v0);
                arbi::wf::arbi_trellis_w20_decode_gather<R>(
                    lane, [&](int j) { return sb_warp[(2 * kk + 1) * TILE_WORDS + j]; }, sGrid, v1);
                bfk[kk][0][0] = v0[0];
                bfk[kk][0][1] = v1[0];
                bfk[kk][1][0] = v0[1];
                bfk[kk][1][1] = v1[1];
            }

            // Walk all 8 m-tiles with lazy 1-reg a_scale + warp shuffle.
            const int8_t* sa_cur = sA(cur);
            const float* asc_it = a_scale + (size_t) it * a_ld + block_m + lane;
            float reg_s_cur = 0.0f;
            #pragma unroll
            for (int mm = 0; mm < WMT; ++mm)
            {
                if ((mm & 1) == 0) reg_s_cur = __ldg(asc_it + (mm >> 1) * 32);
                uint32_t tacc[2][4];
                #pragma unroll
                for (int kk = 0; kk < KT32; ++kk)
                {
                    const int4 v = *reinterpret_cast<const int4*>(
                        sa_cur + ((size_t) (mm * KT32 + kk) * 32 + lane) * 16);
                    const uint32_t a0 = static_cast<uint32_t>(v.x);
                    const uint32_t a1 = static_cast<uint32_t>(v.y);
                    const uint32_t a2 = static_cast<uint32_t>(v.z);
                    const uint32_t a3 = static_cast<uint32_t>(v.w);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        if (kk == 0)
                            mma_m16n8k32_c(tacc[h][0], tacc[h][1], tacc[h][2], tacc[h][3],
                                           a0, a1, a2, a3, bfk[kk][h][0], bfk[kk][h][1],
                                           I2F_BIAS_BITS);
                        else
                            mma_m16n8k32(tacc[h][0], tacc[h][1], tacc[h][2], tacc[h][3],
                                         a0, a1, a2, a3, bfk[kk][h][0], bfk[kk][h][1]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const float s =
                        __shfl_sync(0xffffffffu, reg_s_cur, (mm & 1) * 16 + r * 8 + grp);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        facc[mm][h][2 * r] +=
                            (__uint_as_float(tacc[h][2 * r]) - I2F_BIAS) * s;
                        facc[mm][h][2 * r + 1] +=
                            (__uint_as_float(tacc[h][2 * r + 1]) - I2F_BIAS) * s;
                    }
                }
            }

            if (it + 1 < k_iters) __syncthreads();
        }

        // Epilogue: FP32-staged Hadamard-128 + svh fold (CM=4 -> 34,816 B < 49,152 B).
        constexpr int SROW = TILE_N + 8; // 136 floats -> 32-bank conflict-free
        constexpr int CM = 4;            // 64 rows per chunk, 2 chunks for 128 rows
        constexpr int NCH = WMT / CM;    // 2
        constexpr int NWARPS = 8;
        constexpr int TASKS = CM * 16;   // 64
        float* sC32 = reinterpret_cast<float*>(smem_raw);

        const exl3_had128::half4 sv_hoist =
            *reinterpret_cast<const exl3_had128::half4*>(svh + block_n + 4 * lane);
        const float svf0 = __low2float(sv_hoist.x);
        const float svf1 = __high2float(sv_hoist.x);
        const float svf2 = __low2float(sv_hoist.y);
        const float svf3 = __high2float(sv_hoist.y);

        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
        {
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < CM; ++q)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int soffr = (q * 16 + grp + 8 * r) * SROW;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        const int col = warp * 16 + h * 8 + 2 * tid;
                        *reinterpret_cast<float2*>(sC32 + soffr + col) =
                            make_float2(facc[ch * CM + q][h][2 * r] * w_scale,
                                        facc[ch * CM + q][h][2 * r + 1] * w_scale);
                    }
                }
            __syncthreads();

            const int gcol = block_n + 4 * lane;
            #pragma unroll
            for (int task = warp; task < TASKS; task += 2 * NWARPS)
            {
                const int sr0 = task;
                const int sr1 = task + NWARPS;
                const int row0 = block_m + ch * CM * 16 + sr0;
                const int row1 = block_m + ch * CM * 16 + sr1;
                if (row0 >= M && row1 >= M) continue;
                const float4 v0 = *reinterpret_cast<const float4*>(sC32 + (size_t) sr0 * SROW + 4 * lane);
                const float4 v1 = *reinterpret_cast<const float4*>(sC32 + (size_t) sr1 * SROW + 4 * lane);
                float x0[4] = {v0.x, v0.y, v0.z, v0.w};
                float x1[4] = {v1.x, v1.y, v1.z, v1.w};
                {
                    const float a0 = __fadd_rn(x0[0], x0[1]), a1 = __fsub_rn(x0[0], x0[1]);
                    const float a2 = __fadd_rn(x0[2], x0[3]), a3 = __fsub_rn(x0[2], x0[3]);
                    const float b0 = __fadd_rn(x1[0], x1[1]), b1 = __fsub_rn(x1[0], x1[1]);
                    const float b2 = __fadd_rn(x1[2], x1[3]), b3 = __fsub_rn(x1[2], x1[3]);
                    x0[0] = __fadd_rn(a0, a2); x0[1] = __fadd_rn(a1, a3);
                    x0[2] = __fsub_rn(a0, a2); x0[3] = __fsub_rn(a1, a3);
                    x1[0] = __fadd_rn(b0, b2); x1[1] = __fadd_rn(b1, b3);
                    x1[2] = __fsub_rn(b0, b2); x1[3] = __fsub_rn(b1, b3);
                }
                #pragma unroll
                for (int partner = 1; partner < 32; partner <<= 1)
                {
                    const unsigned int flip =
                        static_cast<unsigned int>(-static_cast<int>(lane & partner) >> 31) &
                        0x80000000u;
                    const float p00 = __shfl_xor_sync(0xFFFFFFFFu, x0[0], partner);
                    const float p01 = __shfl_xor_sync(0xFFFFFFFFu, x0[1], partner);
                    const float p02 = __shfl_xor_sync(0xFFFFFFFFu, x0[2], partner);
                    const float p03 = __shfl_xor_sync(0xFFFFFFFFu, x0[3], partner);
                    const float p10 = __shfl_xor_sync(0xFFFFFFFFu, x1[0], partner);
                    const float p11 = __shfl_xor_sync(0xFFFFFFFFu, x1[1], partner);
                    const float p12 = __shfl_xor_sync(0xFFFFFFFFu, x1[2], partner);
                    const float p13 = __shfl_xor_sync(0xFFFFFFFFu, x1[3], partner);
                    x0[0] = __fadd_rn(__uint_as_float(__float_as_uint(x0[0]) ^ flip), p00);
                    x0[1] = __fadd_rn(__uint_as_float(__float_as_uint(x0[1]) ^ flip), p01);
                    x0[2] = __fadd_rn(__uint_as_float(__float_as_uint(x0[2]) ^ flip), p02);
                    x0[3] = __fadd_rn(__uint_as_float(__float_as_uint(x0[3]) ^ flip), p03);
                    x1[0] = __fadd_rn(__uint_as_float(__float_as_uint(x1[0]) ^ flip), p10);
                    x1[1] = __fadd_rn(__uint_as_float(__float_as_uint(x1[1]) ^ flip), p11);
                    x1[2] = __fadd_rn(__uint_as_float(__float_as_uint(x1[2]) ^ flip), p12);
                    x1[3] = __fadd_rn(__uint_as_float(__float_as_uint(x1[3]) ^ flip), p13);
                }
                if (row0 < M)
                {
                    exl3_had128::half4 o0;
                    o0.x = __floats2half2_rn(x0[0] * exl3_had128::HAD_R_SCALE * svf0,
                                             x0[1] * exl3_had128::HAD_R_SCALE * svf1);
                    o0.y = __floats2half2_rn(x0[2] * exl3_had128::HAD_R_SCALE * svf2,
                                             x0[3] * exl3_had128::HAD_R_SCALE * svf3);
                    C.store_fold4((size_t) row0 * ldc + gcol, o0);
                }
                if (row1 < M)
                {
                    exl3_had128::half4 o1;
                    o1.x = __floats2half2_rn(x1[0] * exl3_had128::HAD_R_SCALE * svf0,
                                             x1[1] * exl3_had128::HAD_R_SCALE * svf1);
                    o1.y = __floats2half2_rn(x1[2] * exl3_had128::HAD_R_SCALE * svf2,
                                             x1[3] * exl3_had128::HAD_R_SCALE * svf3);
                    C.store_fold4((size_t) row1 * ldc + gcol, o1);
                }
            }
        }
        __syncthreads();
    };

    if constexpr (WALK == 1)
    {
        for (int j = 0;; ++j)
        {
            const int w = (int) blockIdx.x + j * (int) gridDim.x;
            if (w >= seg.items) break;
            int mt, rem;
            arbi_i8_walk_divmod(w, seg.per_band, seg.inv_per_band, mt, rem);
            const int e = seg.tile_expert[mt];
            if (e < 0 || e >= seg.n_experts) break;
            int z = 0, nt = rem;
            if (seg.splits > 1) arbi_i8_walk_divmod(rem, n_tiles, seg.inv_ntiles, z, nt);
            run_tile(z, mt, nt);
        }
    }
    else
    {
        const int nt = (int) blockIdx.x % n_tiles;
        const int stride = (int) gridDim.x / n_tiles;
        const int z = (int) blockIdx.z;
        for (int mt = (int) blockIdx.x / n_tiles; mt < seg.mt_max; mt += stride)
        {
            const int e = seg.tile_expert[mt];
            if (e < 0 || e >= seg.n_experts) break;
            run_tile(z, mt, nt);
        }
    }
    arbi_pdl_release();
#else
    (void) seg;
    (void) M;
    (void) K;
    (void) N;
    (void) ldc;
    (void) w_scale;
    (void) a_ld;
#endif
}

}  // namespace arbi_i8_tma
