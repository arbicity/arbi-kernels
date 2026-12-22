// Exact activations past 32 rows (and the finer int8 forms' prep): bf16 activations (H_128-rotated) times the decoded int8 weights converted to
// bf16, which holds them exactly (|w| <= 128), accumulated in fp32, so an activation is rounded no further than
// bf16. The 256x128 tile, the warps' 64x64 fragments, the epilogue and the stream-K partition are the int8
// kernels': a bf16 m16n8k16 fragment holds the same bytes of a row as an int8 m16n8k32 one, so a K step of 32
// values is a 64-byte row of A and of B in the same swizzled layout, read through the same ldmatrix offsets.
// Every tile streams (one CTA a SM; a CTA's range may start or end inside a tile, whose fp32 parts its first
// CTA adds in CTA order). A lane decodes one 16-weight row of one of a column subtile's two trellis tiles along
// a K step, a K step before its MMAs read it.
#pragma once

#include "_streamk_trellis_prefill.cuh"
#include "_streamk_trellis_prep_block.cuh"

namespace arbi::streamk::trellis_prefill {

// The exact form's activations: a source value rounded to bf16 as the unquantized model rounds it, rotated by
// H_128 in fp32 and rounded once more. A warp a (row, 128-point block), as the per-block int8 prep.
template <class Src>
__global__ __launch_bounds__(256) void prep_exact_bf16_kernel(Src src, __nv_bfloat16* __restrict__ out, int M, int K)
{
    const int n_blk = K >> 7;
    const int pair = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (pair >= M * n_blk) {
        arbi_pdl_release();
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = pair / n_blk;
    const int off = ((pair - row * n_blk) << 7) + (lane << 2);
    float v[4];
    src.load(row, K, off, lane, v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(__float2bfloat16_rn(v[j]));
    had128_warp_4(v[0], v[1], v[2], v[3], lane);
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]), o1 = __floats2bfloat162_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * K + off) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    arbi_pdl_release();
}

// The finer int8 forms' activations: prep_exact_bf16's rotated rows, unrounded, quantized with a scale per (row, G
// of K) into the [K / G, S] table the 256-row GEMM reads (rint, the group's amax to 127). A lane holds 4
// consecutive values, so a group's amax is a shuffle over G / 4 lanes.
template <int G, class Src>
__global__ __launch_bounds__(256) void prep_group_int8_kernel(Src src, int8_t* __restrict__ a_out, float* __restrict__ s_out,
                                                              int S, int M, int K)
{
    static_assert(G == 32 || G == 64 || G == 128, "a group is 32, 64 or 128 values");
    const int n_blk = K >> 7;
    const int pair = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (pair >= M * n_blk) {
        arbi_pdl_release();
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = pair / n_blk;
    const int off = ((pair - row * n_blk) << 7) + (lane << 2);
    float v[4];
    src.load(row, K, off, lane, v);
    if constexpr (!std::is_same_v<Src, trellis_pb::SrcPlain>) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(__float2bfloat16_rn(v[j]));
    }
    had128_warp_4(v[0], v[1], v[2], v[3], lane);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int b = 1; b < G / 4; b <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, b));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t q = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = min(127, max(-127, __float2int_rn(v[j] * inv)));
        q |= (static_cast<uint32_t>(t) & 0xFFu) << (8 * j);
    }
    *reinterpret_cast<uint32_t*>(a_out + static_cast<int64_t>(row) * K + off) = q;
    if ((lane & (G / 4 - 1)) == 0) s_out[static_cast<int64_t>(off / G) * S + row] = amax * (1.0f / 127.0f);
    arbi_pdl_release();
}

// The column scales only: the activations carry no scale.
struct ScalesW {
    half ws[kTileN];
};

// Four int8 weights (an int8x4 word) as two bf16x2 words, exactly: a byte biased into the low mantissa of 2^23,
// less 2^23 + 128, is the integer as an fp32 whose low half is zero, so its high half is the bf16.
__device__ __forceinline__ uint2 i8x4_to_bf16x4(uint32_t q)
{
    const uint32_t u = q ^ 0x80808080u;
    float f[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u + i)) - 8388736.0f;
    return make_uint2(__byte_perm(__float_as_uint(f[0]), __float_as_uint(f[1]), 0x7632u),
                      __byte_perm(__float_as_uint(f[2]), __float_as_uint(f[3]), 0x7632u));
}

struct FragsBf16 : Frags {
    __device__ __forceinline__ void mma_row(float (&acc)[kMIters][kNIters][4], int buf, int mi) const
    {
        #pragma unroll
        for (int ni = 0; ni < kNIters; ++ni)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                : "r"(a[buf][mi][0]), "r"(a[buf][mi][1]), "r"(a[buf][mi][2]), "r"(a[buf][mi][3]), "r"(b[buf][ni][0]),
                  "r"(b[buf][ni][1]));
    }
};

template <int R_BITS>
__host__ __device__ constexpr int exact_smem_bytes()
{
    constexpr int pipe = kSkStagesA * kTileM * kTileK + kSkRingW * 16 * 16 * R_BITS + 2 * kTileN * kTileK;
    return pipe > kEpiSmem ? pipe : kEpiSmem;
}

template <int R_BITS, bool DUAL_HAD, int CODEBOOK>
__global__ __launch_bounds__(kThreads, 1)
void gemm_exact_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M, K], H_128-rotated
    const uint8_t* __restrict__ w_main,   // [N/16, K/16, 16*R]
    const half* __restrict__ w_scale,     // [N]
    int* __restrict__ partials,           // [CTAs, 256 * 128] fp32 bits, self-zeroing
    int* __restrict__ tile_done,          // [CTAs] self-zeroing flags
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n)
{
    constexpr int SA = kSkStagesA;
    constexpr int AW = kSkRingW;
    // The barrier's full wait lands A[j + 1] and every W issued, so the K step's one barrier publishes both.
    static_assert(SA == 2, "one barrier a K step publishes A only with two stages");
    constexpr int kTileBytes = 16 * R_BITS;
    constexpr int A_ST = kTileM * kTileK;
    constexpr int B_ST = kTileN * kTileK;
    constexpr int W_ST = 16 * kTileBytes;
    constexpr bool kLut = codebook_spec<CODEBOOK>().table != CbTable::NONE;

    extern __shared__ __align__(16) char smem_raw[];
    int8_t* sA_base = reinterpret_cast<int8_t*>(smem_raw);
    uint8_t* sW_base = reinterpret_cast<uint8_t*>(smem_raw + SA * A_ST);
    int8_t* sB_base = reinterpret_cast<int8_t*>(smem_raw + SA * A_ST + AW * W_ST);
    __shared__ __align__(16) int8_t sLut[256];
    __shared__ __align__(16) ScalesW sScale;

    const int tid = threadIdx.x;
    if constexpr (kLut) sLut[tid] = codebook_lut<CODEBOOK>()[tid];
    __syncthreads();
    const int8_t* lut = kLut ? sLut : nullptr;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int nt_total = N >> 4, kt16_total = K >> 4, k_tiles = K >> 5;
    const int8_t* A8 = reinterpret_cast<const int8_t*>(A);
    const int64_t a_ld = 2 * static_cast<int64_t>(K);
    // Decode map: warp -> 16-column subtile, lane -> one of its 2 trellis tiles along K and one of their 16 rows.
    const int dec_ns = warp, dec_kq = lane >> 4, dec_row = lane & 15, dec_tile = dec_ns * 2 + dec_kq;
    const int dec_p = perm_row(dec_ns * 16 + dec_row);
    const int dec_o0 = dec_p * kTileK + swz(dec_p, 2 * dec_kq), dec_o1 = dec_p * kTileK + swz(dec_p, 2 * dec_kq + 1);
    const uint32_t sA_u = smem_u32(sA_base);
    const uint32_t sB_u = smem_u32(sB_base);
    const FragOffsets off(wm, wn, lane);

    const int bid = static_cast<int>(blockIdx.x);
    const int64_t work = static_cast<int64_t>(grid_m * grid_n) * k_tiles;
    int64_t w_cur = work * bid / gridDim.x;
    const int64_t w_end = work * (bid + 1) / gridDim.x;
    if (w_cur >= w_end) return;
    #pragma unroll 1
    do {
        const int tile = static_cast<int>(w_cur / k_tiles);
        const int kb = static_cast<int>(w_cur % k_tiles);
        const int n_k = static_cast<int>(min(static_cast<int64_t>(k_tiles - kb), w_end - w_cur));
        int row0, bn;
        tile_origin(tile, grid_m, grid_n, row0, bn);
        const int nt_base = bn >> 4;

        auto issue_a = [&](int j) {
            int8_t* sA = sA_base + (j % SA) * A_ST;
            const int k_off = (kb + j) << 6;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * kThreads;
                const int r = idx >> 2, c = idx & 3, gr = row0 + r;
                cp_async_16_pred(sA + r * kTileK + swz(r, c), A8 + (gr < M ? gr : 0) * a_ld + k_off + (c << 4), gr < M);
            }
        };
        auto issue_w = [&](int j) {
            uint8_t* sW = sW_base + (j % AW) * W_ST;
            const int gn_t = nt_base + dec_ns;
            const uint8_t* src =
                w_main + (static_cast<int64_t>(gn_t < nt_total ? gn_t : 0) * kt16_total + ((kb + j) << 1) + dec_kq) * kTileBytes;
            if (dec_row < R_BITS) cp_async_16_pred(sW + dec_tile * kTileBytes + dec_row * 16, src + dec_row * 16, gn_t < nt_total);
        };
        auto w_tile = [&](int t) { return reinterpret_cast<const uint32_t*>(sW_base + (t % AW) * W_ST + dec_tile * kTileBytes); };
        auto store_row = [&](int buf, const uint32_t (&q)[4]) {
            const uint2 w0 = i8x4_to_bf16x4(q[0]), w1 = i8x4_to_bf16x4(q[1]), w2 = i8x4_to_bf16x4(q[2]), w3 = i8x4_to_bf16x4(q[3]);
            *reinterpret_cast<uint4*>(sB_base + buf * B_ST + dec_o0) = make_uint4(w0.x, w0.y, w1.x, w1.y);
            *reinterpret_cast<uint4*>(sB_base + buf * B_ST + dec_o1) = make_uint4(w2.x, w2.y, w3.x, w3.y);
        };
        FragsBf16 fr;
        auto load_frags = [&](int buf, int j, int ks) { fr.load(buf, sA_u + (j % SA) * A_ST, sB_u + (j & 1) * B_ST, off, ks); };

        float acc[kMIters][kNIters][4];
        #pragma unroll
        for (int mi = 0; mi < kMIters; ++mi)
            #pragma unroll
            for (int ni = 0; ni < kNIters; ++ni)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

        // Group g holds W[g] and A[g - kAOff]: W[t] is issued AW iterations ahead, A[t] SA - 1 ahead.
        constexpr int kAOff = AW - SA + 1;
        auto issue_group = [&](int g) {
            if (g < n_k) issue_w(g);
            if (g - kAOff >= 0 && g - kAOff < n_k) issue_a(g - kAOff);
            cp_async_commit_g();
        };
        #pragma unroll
        for (int g = 0; g < AW; ++g) {
            if (g == 0) issue_scales(sScale, nullptr, w_scale, M, N, row0, bn, tid);
            issue_group(g);
        }
        cp_async_wait_g<0>();
        __syncwarp();
        {
            const RowDecoder<R_BITS, CODEBOOK> r(w_tile(0), dec_row);
            const uint32_t q[4] = {r.template quarter<0>(lut), r.template quarter<1>(lut), r.template quarter<2>(lut), r.template quarter<3>(lut)};
            store_row(0, q);
        }
        __syncthreads();
        load_frags(0, 0, 0);
        #pragma unroll 1
        for (int j = 0; j < n_k; ++j) {
            issue_group(j + AW);
            load_frags(1, j, 1);
            // First k-step: tile j + 1's row (its W landed an iteration ago), into the buffer K step j - 1 left.
            {
                const RowDecoder<R_BITS, CODEBOOK> r(w_tile(j + 1), dec_row);
                uint32_t q[4];
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi) {
                    fr.mma_row(acc, 0, mi);
                    if (mi == 0) q[0] = r.template quarter<0>(lut);
                    if (mi == 1) q[1] = r.template quarter<1>(lut);
                    if (mi == 2) q[2] = r.template quarter<2>(lut);
                    if (mi == 3) q[3] = r.template quarter<3>(lut);
                }
                if (j + 1 < n_k) store_row((j + 1) & 1, q);
            }
            // A[j + 1] is group j + 1 + kAOff, the newest.
            cp_async_wait_g<0>();
            __syncthreads();
            if (j + 1 < n_k) load_frags(0, j + 1, 0);
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi) fr.mma_row(acc, 1, mi);
        }
        cp_async_wait_g<0>();
        __syncthreads();

        bool store_c = true;
        if (kb != 0) {
            // The rest of a lower CTA's tile: its finisher reads this slot in the same thread order.
            int4* dst = reinterpret_cast<int4*>(partials + static_cast<int64_t>(bid) * (kTileM * kTileN)) + tid;
            #pragma unroll
            for (int mi = 0; mi < kMIters; ++mi)
                #pragma unroll
                for (int ni = 0; ni < kNIters; ++ni)
                    __stcg(dst + (mi * kNIters + ni) * kThreads, make_int4(bits(acc[mi][ni][0]), bits(acc[mi][ni][1]), bits(acc[mi][ni][2]), bits(acc[mi][ni][3])));
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(&tile_done[bid], 1);
            store_c = false;
        } else if (n_k < k_tiles) {
            // The tile's last K step lies in CTA c_end's range; CTAs bid + 1 .. c_end hold the rest.
            const int64_t P = gridDim.x;
            const int64_t w_last = static_cast<int64_t>(tile + 1) * k_tiles - 1;
            const int c_end = static_cast<int>(((w_last + 1) * P - 1) / work);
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
                int4* src = reinterpret_cast<int4*>(partials + static_cast<int64_t>(c) * (kTileM * kTileN)) + tid;
                #pragma unroll
                for (int mi = 0; mi < kMIters; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < kNIters; ++ni) {
                        const int4 v = __ldcg(src + (mi * kNIters + ni) * kThreads);
                        __stcg(src + (mi * kNIters + ni) * kThreads, make_int4(0, 0, 0, 0));
                        acc[mi][ni][0] += __int_as_float(v.x);
                        acc[mi][ni][1] += __int_as_float(v.y);
                        acc[mi][ni][2] += __int_as_float(v.z);
                        acc[mi][ni][3] += __int_as_float(v.w);
                    }
            }
        }
        if (store_c) epilogue<DUAL_HAD>(acc, smem_raw, sScale, C, M, N, row0, bn, warp, lane);
        // The next segment's loads overwrite the shared memory this one's epilogue read.
        __syncthreads();
        w_cur += n_k;
    } while (w_cur < w_end);
}

}  // namespace arbi::streamk::trellis_prefill
