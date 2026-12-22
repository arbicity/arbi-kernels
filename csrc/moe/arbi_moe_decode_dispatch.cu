// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Host dispatch and PyTorch op registration for `arbi_moe_decode`
// (WeightFormat-parameterized cooperative routed-MoE decode engine).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

#include "common/pdl.cuh"
#include "moe/arbi_moe_decode.cuh"

namespace arbi_kernels::moe {

__global__ __launch_bounds__(256) void arbi_moe_t1_group_prep_kernel(const ArbiMoeT1Params p) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);

    if (bid == 0) {
        // CTA 0: parallel O(1)-sync deduplication of slots (up to 256) into groups of <= 4.
        __shared__ int s_loc[256];
        __shared__ int s_warp_cnt[8];
        __shared__ int s_head_gid[256];
        __shared__ int s_grp_cnt[256];
        __shared__ int s_total_ng;

        const int slots = p.bsz * p.topk;
        int e = -2;
        if (tid < slots) {
            e = t1_detail::slot_local(p, tid);
            s_loc[tid] = e;
        }
        __syncthreads();

        int rank = 0;
        int head_s = tid;
        bool is_head = false;
        if (tid < slots) {
            for (int k = 0; k < tid; ++k) {
                if (s_loc[k] == e) {
                    if ((rank & 3) == 0) head_s = k;
                    ++rank;
                }
            }
            if ((rank & 3) == 0) {
                head_s = tid;
                is_head = true;
            }
        }

        const unsigned m = __ballot_sync(0xFFFFFFFFu, is_head);
        const int w_off = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[warp] = __popc(m);
        __syncthreads();

        int base_gid = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) base_gid += s_warp_cnt[w];
        }
        const int my_gid = base_gid + w_off;
        if (is_head) {
            s_head_gid[tid] = my_gid;
            p.grp_expert[my_gid] = e;
            s_grp_cnt[my_gid] = 0;
        }
        if (tid == 0) {
            int total_ng = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total_ng += s_warp_cnt[w];
            s_total_ng = total_ng;
            *p.num_groups = total_ng;
        }
        __syncthreads();

        if (tid < slots) {
            const int gid = s_head_gid[head_s];
            const int pos = rank & 3;
            p.grp_slots[gid * 4 + pos] = tid;
            atomicAdd(&s_grp_cnt[gid], 1);
        }
        __syncthreads();

        const int ng = s_total_ng;
        if (tid < ng) p.grp_count[tid] = s_grp_cnt[tid];
        return;
    }

    // CTAs 1..bsz: pre-quantize x[row] once into x_i8 + x_scale (and optional sh_gate_val[row]).
    const int row = bid - 1;
    const int nk_a = p.Hi >> 7;
    const int x_row_words = p.Hi >> 2;
    for (int kt = warp; kt < nk_a; kt += 8) {
        float v0, v1, v2, v3;
        t1_detail::load_x4(p, row, (kt << 7) + (lane << 2), v0, v1, v2, v3);
        arbi::streamk::trellis_detail::quant_block_f(
            v0, v1, v2, v3, lane,
            p.x_i8 + static_cast<int64_t>(row) * x_row_words + kt * 32,
            p.x_scale + static_cast<int64_t>(row) * nk_a + kt);
    }

    if (p.has_shared && p.sh_gate_w != nullptr && warp == 0) {
        float sum = 0.0f;
        for (int col = lane * 4; col < p.H; col += 128) {
            float x0, x1, x2, x3;
            t1_detail::load_x4(p, row, col, x0, x1, x2, x3);
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            if (col + 3 < p.H) {
                const uint64_t raw = __ldg(reinterpret_cast<const uint64_t*>(
                    reinterpret_cast<const uint16_t*>(p.sh_gate_w) + col));
                if (p.sh_gate_bf16) {
                    arbi::streamk::ring::bf16x4(raw, w0, w1, w2, w3);
                } else {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw));
                    const float2 f1 = __half22float2(*(reinterpret_cast<const __half2*>(&raw) + 1));
                    w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
                }
            }
            sum += x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        if (lane == 0) p.sh_gate_val[row] = __fdividef(1.0f, 1.0f + __expf(-sum));
    }
}

namespace {

#define AK_CEIL_DIV(x, size) (((x) + (size) - 1) / (size))
#define AK_CHECK_DTYPE(t, dt) \
    TORCH_CHECK((t).dtype() == at::dt, #t " must have dtype " #dt)

inline void gpu_assert(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        cudaGetLastError();
        TORCH_CHECK(false, "CUDA error: ", cudaGetErrorString(code), " (", file, ":", line, ")");
    }
}
#define AK_CUDA_CHECK(ans) gpu_assert((ans), __FILE__, __LINE__)

constexpr int kMaxCachedDevices = 32;
constexpr int kMaxOccSlots = 384;

int cached_num_sms(int device) {
    static std::atomic<int> cache[kMaxCachedDevices]{};
    if (device >= 0 && device < kMaxCachedDevices) {
        int n = cache[device].load(std::memory_order_relaxed);
        if (n > 0) return n;
        AK_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device));
        cache[device].store(n, std::memory_order_relaxed);
        return n;
    }
    int n = 0;
    AK_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device));
    return n;
}

int cached_cc_major(int device) {
    static std::atomic<int> cache[kMaxCachedDevices]{};
    if (device >= 0 && device < kMaxCachedDevices) {
        int major = cache[device].load(std::memory_order_relaxed);
        if (major > 0) return major;
        AK_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        cache[device].store(major, std::memory_order_relaxed);
        return major;
    }
    int major = 0;
    AK_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major;
}

void* kernel_a(int R, int cb) {
    switch (R) {
        case 6: return arbi_moe_decode_kernel_a_r6(cb);
        case 7: return arbi_moe_decode_kernel_a_r7(cb);
        case 8: return arbi_moe_decode_kernel_a_r8(cb);
        case 9: return arbi_moe_decode_kernel_a_r9(cb);
        case 10: return arbi_moe_decode_kernel_a_r10(cb);
        default: return nullptr;
    }
}

void* kernel_b(int R, int cb) {
    switch (R) {
        case 6: return arbi_moe_decode_kernel_b_r6(cb);
        case 7: return arbi_moe_decode_kernel_b_r7(cb);
        case 8: return arbi_moe_decode_kernel_b_r8(cb);
        case 9: return arbi_moe_decode_kernel_b_r9(cb);
        case 10: return arbi_moe_decode_kernel_b_r10(cb);
        default: return nullptr;
    }
}

void* kernel_f(int R, int cb) {
    switch (R) {
        case 6: return arbi_moe_decode_kernel_f_r6(cb);
        case 7: return arbi_moe_decode_kernel_f_r7(cb);
        case 8: return arbi_moe_decode_kernel_f_r8(cb);
        case 9: return arbi_moe_decode_kernel_f_r9(cb);
        case 10: return arbi_moe_decode_kernel_f_r10(cb);
        default: return nullptr;
    }
}

void* kernel_fq4(int R, int cb) {
    switch (R) {
        case 6: return arbi_moe_decode_kernel_fq4_r6(cb);
        case 7: return arbi_moe_decode_kernel_fq4_r7(cb);
        case 8: return arbi_moe_decode_kernel_fq4_r8(cb);
        case 9: return arbi_moe_decode_kernel_fq4_r9(cb);
        case 10: return arbi_moe_decode_kernel_fq4_r10(cb);
        default: return nullptr;
    }
}

void* kernel_t1_gu(int R, int cb, int r_sh) {
    switch (R) {
        case 6: return arbi_moe_decode_t1_gu_r6(cb, r_sh);
        case 7: return arbi_moe_decode_t1_gu_r7(cb, r_sh);
        case 8: return arbi_moe_decode_t1_gu_r8(cb, r_sh);
        case 9: return arbi_moe_decode_t1_gu_r9(cb, r_sh);
        case 10: return arbi_moe_decode_t1_gu_r10(cb, r_sh);
        default: return nullptr;
    }
}

void* kernel_t1_down(int R, int cb, int r_sh) {
    switch (R) {
        case 6: return arbi_moe_decode_t1_down_r6(cb, r_sh);
        case 7: return arbi_moe_decode_t1_down_r7(cb, r_sh);
        case 8: return arbi_moe_decode_t1_down_r8(cb, r_sh);
        case 9: return arbi_moe_decode_t1_down_r9(cb, r_sh);
        case 10: return arbi_moe_decode_t1_down_r10(cb, r_sh);
        default: return nullptr;
    }
}

void* kernel_t1_gu_grp(int R, int cb, int r_sh) {
    switch (R) {
        case 6: return arbi_moe_decode_t1_gu_grp_r6(cb, r_sh);
        case 7: return arbi_moe_decode_t1_gu_grp_r7(cb, r_sh);
        case 8: return arbi_moe_decode_t1_gu_grp_r8(cb, r_sh);
        case 9: return arbi_moe_decode_t1_gu_grp_r9(cb, r_sh);
        case 10: return arbi_moe_decode_t1_gu_grp_r10(cb, r_sh);
        default: return nullptr;
    }
}

void* kernel_t1_down_grp(int R, int cb, int r_sh) {
    switch (R) {
        case 6: return arbi_moe_decode_t1_down_grp_r6(cb, r_sh);
        case 7: return arbi_moe_decode_t1_down_grp_r7(cb, r_sh);
        case 8: return arbi_moe_decode_t1_down_grp_r8(cb, r_sh);
        case 9: return arbi_moe_decode_t1_down_grp_r9(cb, r_sh);
        case 10: return arbi_moe_decode_t1_down_grp_r10(cb, r_sh);
        default: return nullptr;
    }
}

struct T1Workspace {
    at::Tensor part_a;
    at::Tensor ctr_a;
    at::Tensor act_i8;
    at::Tensor act_scale;
    at::Tensor part_b;
    at::Tensor ctr_b;
    at::Tensor out_f32;
    at::Tensor ctr_out;
    at::Tensor sh_part_a;
    at::Tensor sh_ctr_a;
    at::Tensor sh_act_i8;
    at::Tensor sh_act_scale;
    at::Tensor sh_part_b;
    at::Tensor sh_ctr_b;
    at::Tensor sh_gate_val;
    // Grouped-expert workspace (bsz in 2..8)
    at::Tensor x_i8;
    at::Tensor x_scale;
    at::Tensor grp_expert;
    at::Tensor grp_count;
    at::Tensor grp_slots;
    at::Tensor num_groups;
};

T1Workspace& get_t1_workspace(int device, int bsz, int topk, int nproj, int Hi, int I, int Ho, int I_sh) {
    static std::mutex mtx;
    static std::map<int, T1Workspace> cache;
    std::lock_guard<std::mutex> lock(mtx);
    T1Workspace& ws = cache[device];
    const auto opts_f = at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat);
    const auto opts_i = at::TensorOptions().device(at::kCUDA, device).dtype(at::kInt);
    const int64_t slots = static_cast<int64_t>(bsz) * topk;
    const int64_t need_pa = slots * nproj * I;
    const int64_t need_ca = slots * (I >> 7);
    const int64_t need_ai = slots * (I >> 2);
    const int64_t need_as = slots * (I >> 7);
    const int64_t need_pb = slots * Ho;
    const int64_t need_cb = slots * (Ho >> 7);
    const int64_t need_of = static_cast<int64_t>(bsz) * Ho;
    const int64_t need_co = static_cast<int64_t>(bsz) * (Ho >> 7);
    if (!ws.part_a.defined() || ws.part_a.numel() < need_pa)
        ws.part_a = at::zeros({std::max<int64_t>(need_pa, 64 * 2 * 2048)}, opts_f);
    if (!ws.ctr_a.defined() || ws.ctr_a.numel() < need_ca)
        ws.ctr_a = at::zeros({std::max<int64_t>(need_ca, 64 * 32)}, opts_i);
    if (!ws.act_i8.defined() || ws.act_i8.numel() < need_ai)
        ws.act_i8 = at::empty({std::max<int64_t>(need_ai, 64 * 512)}, opts_i);
    if (!ws.act_scale.defined() || ws.act_scale.numel() < need_as)
        ws.act_scale = at::empty({std::max<int64_t>(need_as, 64 * 32)}, opts_f);
    if (!ws.part_b.defined() || ws.part_b.numel() < need_pb)
        ws.part_b = at::zeros({std::max<int64_t>(need_pb, 64 * 4096)}, opts_f);
    if (!ws.ctr_b.defined() || ws.ctr_b.numel() < need_cb)
        ws.ctr_b = at::zeros({std::max<int64_t>(need_cb, 64 * 32)}, opts_i);
    if (!ws.out_f32.defined() || ws.out_f32.numel() < need_of)
        ws.out_f32 = at::zeros({std::max<int64_t>(need_of, 8 * 8192)}, opts_f);
    if (!ws.ctr_out.defined() || ws.ctr_out.numel() < need_co)
        ws.ctr_out = at::zeros({std::max<int64_t>(need_co, 8 * 64)}, opts_i);
    if (bsz >= 2) {
        const int64_t need_xi = static_cast<int64_t>(bsz) * (Hi >> 2);
        const int64_t need_xs = static_cast<int64_t>(bsz) * (Hi >> 7);
        if (!ws.x_i8.defined() || ws.x_i8.numel() < need_xi)
            ws.x_i8 = at::empty({std::max<int64_t>(need_xi, 8 * 2048)}, opts_i);
        if (!ws.x_scale.defined() || ws.x_scale.numel() < need_xs)
            ws.x_scale = at::empty({std::max<int64_t>(need_xs, 8 * 64)}, opts_f);
        if (!ws.grp_expert.defined() || ws.grp_expert.numel() < slots)
            ws.grp_expert = at::empty({std::max<int64_t>(slots, 256)}, opts_i);
        if (!ws.grp_count.defined() || ws.grp_count.numel() < slots)
            ws.grp_count = at::empty({std::max<int64_t>(slots, 256)}, opts_i);
        if (!ws.grp_slots.defined() || ws.grp_slots.numel() < slots * 8)
            ws.grp_slots = at::empty({std::max<int64_t>(slots * 8, 256 * 8)}, opts_i);
        if (!ws.num_groups.defined())
            ws.num_groups = at::empty({1}, opts_i);
    }
    if (I_sh > 0) {
        const int64_t need_spa = static_cast<int64_t>(bsz) * nproj * I_sh;
        const int64_t need_sca = static_cast<int64_t>(bsz) * (I_sh >> 7);
        const int64_t need_sai = static_cast<int64_t>(bsz) * (I_sh >> 2);
        const int64_t need_sas = static_cast<int64_t>(bsz) * (I_sh >> 7);
        const int64_t need_spb = static_cast<int64_t>(bsz) * Ho;
        const int64_t need_scb = static_cast<int64_t>(bsz) * (Ho >> 7);
        if (!ws.sh_part_a.defined() || ws.sh_part_a.numel() < need_spa)
            ws.sh_part_a = at::zeros({std::max<int64_t>(need_spa, 8 * 2 * 2048)}, opts_f);
        if (!ws.sh_ctr_a.defined() || ws.sh_ctr_a.numel() < need_sca)
            ws.sh_ctr_a = at::zeros({std::max<int64_t>(need_sca, 8 * 32)}, opts_i);
        if (!ws.sh_act_i8.defined() || ws.sh_act_i8.numel() < need_sai)
            ws.sh_act_i8 = at::empty({std::max<int64_t>(need_sai, 8 * 512)}, opts_i);
        if (!ws.sh_act_scale.defined() || ws.sh_act_scale.numel() < need_sas)
            ws.sh_act_scale = at::empty({std::max<int64_t>(need_sas, 8 * 32)}, opts_f);
        if (!ws.sh_part_b.defined() || ws.sh_part_b.numel() < need_spb)
            ws.sh_part_b = at::zeros({std::max<int64_t>(need_spb, 8 * 4096)}, opts_f);
        if (!ws.sh_ctr_b.defined() || ws.sh_ctr_b.numel() < need_scb)
            ws.sh_ctr_b = at::zeros({std::max<int64_t>(need_scb, 8 * 32)}, opts_i);
        if (!ws.sh_gate_val.defined() || ws.sh_gate_val.numel() < bsz)
            ws.sh_gate_val = at::empty({std::max<int64_t>(bsz, 16)}, opts_f);
    }
    return ws;
}

void* exl3_kernel_a(int r2, int cb) {
    switch (r2) {
        case 2: return exl3_moe_decode_kernel_a_k1(cb);
        case 4: return exl3_moe_decode_kernel_a_k2(cb);
        case 6: return exl3_moe_decode_kernel_a_k3(cb);
        case 8: return exl3_moe_decode_kernel_a_k4(cb);
        case 10: return exl3_moe_decode_kernel_a_k5(cb);
        case 12: return exl3_moe_decode_kernel_a_k6(cb);
        case 14: return exl3_moe_decode_kernel_a_k7(cb);
        case 16: return exl3_moe_decode_kernel_a_k8(cb);
        case 3: return exl3_moe_decode_kernel_a_h1(cb);
        case 5: return exl3_moe_decode_kernel_a_h2(cb);
        case 7: return exl3_moe_decode_kernel_a_h3(cb);
        default: return nullptr;
    }
}

void* exl3_kernel_b(int r2, int cb) {
    switch (r2) {
        case 2: return exl3_moe_decode_kernel_b_k1(cb);
        case 4: return exl3_moe_decode_kernel_b_k2(cb);
        case 6: return exl3_moe_decode_kernel_b_k3(cb);
        case 8: return exl3_moe_decode_kernel_b_k4(cb);
        case 10: return exl3_moe_decode_kernel_b_k5(cb);
        case 12: return exl3_moe_decode_kernel_b_k6(cb);
        case 14: return exl3_moe_decode_kernel_b_k7(cb);
        case 16: return exl3_moe_decode_kernel_b_k8(cb);
        case 3: return exl3_moe_decode_kernel_b_h1(cb);
        case 5: return exl3_moe_decode_kernel_b_h2(cb);
        case 7: return exl3_moe_decode_kernel_b_h3(cb);
        default: return nullptr;
    }
}

void* exl3_kernel_f(int r2, int cb) {
    switch (r2) {
        case 2: return exl3_moe_decode_kernel_f_k1(cb);
        case 4: return exl3_moe_decode_kernel_f_k2(cb);
        case 6: return exl3_moe_decode_kernel_f_k3(cb);
        case 8: return exl3_moe_decode_kernel_f_k4(cb);
        case 10: return exl3_moe_decode_kernel_f_k5(cb);
        case 12: return exl3_moe_decode_kernel_f_k6(cb);
        case 14: return exl3_moe_decode_kernel_f_k7(cb);
        case 16: return exl3_moe_decode_kernel_f_k8(cb);
        case 3: return exl3_moe_decode_kernel_f_h1(cb);
        case 5: return exl3_moe_decode_kernel_f_h2(cb);
        case 7: return exl3_moe_decode_kernel_f_h3(cb);
        default: return nullptr;
    }
}

inline int arbi_occ_slot(int kind, int R, int cb) {
    if (kind < 0 || kind >= 4 || R < 6 || R > 10 || cb < 0 || cb >= 8) return -1;
    return (kind * 5 + (R - 6)) * 8 + cb;
}

inline int exl3_occ_slot(int kind, int r2, int cb) {
    if (kind < 0 || kind >= 3 || r2 < 0 || r2 > 16 || cb < 0 || cb >= 4) return -1;
    return 160 + (kind * 17 + r2) * 4 + cb;
}

int occupancy(void* kernel, int device, int slot = -1) {
    static std::atomic<int> cache[kMaxCachedDevices][kMaxOccSlots]{};
    if (device >= 0 && device < kMaxCachedDevices && slot >= 0 && slot < kMaxOccSlots) {
        int n = cache[device][slot].load(std::memory_order_relaxed);
        if (n > 0) return n;
        AK_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &n, kernel, arbi_moe_decode_ns::THREADS, arbi_moe_decode_ns::SMEM_BYTES));
        n = std::max(n, 1);
        cache[device][slot].store(n, std::memory_order_relaxed);
        return n;
    }
    int n = 0;
    AK_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &n, kernel, arbi_moe_decode_ns::THREADS, arbi_moe_decode_ns::SMEM_BYTES));
    return std::max(n, 1);
}

int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : dflt;
}

struct Plan {
    int ks_a, ks_b, grid_a, grid_b;
};

int maxc_b() {
    static const int v = env_int("ARBI_MOE_DECODE_MAXC_B", MOE_COOP2_MAX_DOWN_CHUNKS);
    return v;
}

int decode_fill_env() {
    static const int v = env_int("ARBI_MOE_DECODE_FILL", -1);
    return v;
}

int decode_fused_env() {
    static const int v = env_int("ARBI_MOE_DECODE_FUSED", -1);
    return v;
}

Plan build_plan(int bsz, int topk, int Hi, int I, int Ho, bool gated, int cap_a, int cap_b,
                int device, void* ka, void* kb, int ks_a_req, int ks_b_req,
                int slot_a = -1, int slot_b = -1) {
    using namespace arbi_moe_decode_ns;
    const int slots = bsz * topk;
    const int nproj = gated ? 2 : 1;
    const int cg_a = AK_CEIL_DIV(I, GCOLS);
    const int cg_b = AK_CEIL_DIV(Ho, GCOLS);
    const int sms = cached_num_sms(device);
    const int fill_env = decode_fill_env();
    const int fill_pct = fill_env >= 0 ? fill_env : 100;
    const int fill_a = std::max(1, sms * occupancy(ka, device, slot_a) * fill_pct / 100);
    const int fill_b = std::max(1, sms * occupancy(kb, device, slot_b) * fill_pct / 100);
    const int ca = Hi / KC;
    const int cbk = I / KC;
    const int kcap_a = std::max(1, std::min(ca, cap_a / slots));
    const int kcap_b = std::max(1, std::min(cbk, cap_b / slots));
    Plan pl;
    pl.grid_a = std::min(fill_a, slots * nproj * cg_a * kcap_a);
    pl.grid_b = std::min(fill_b, slots * cg_b * kcap_b);
    static const int ksa_env = env_int("ARBI_MOE_DECODE_KSA", 0);
    static const int ksb_env = env_int("ARBI_MOE_DECODE_KSB", 0);
    const int fa = ks_a_req > 0 ? ks_a_req : ksa_env;
    const int fb = ks_b_req > 0 ? ks_b_req : ksb_env;
    pl.ks_a = fa > 0 ? std::min(fa, kcap_a) : 0;
    pl.ks_b = fb > 0 ? std::min(fb, kcap_b) : 0;
    return pl;
}

bool kernel_waits_cached(void* kernel) {
    constexpr size_t kTableSize = 256;
    static std::atomic<uintptr_t> keys[kTableSize]{};
    static std::atomic<int8_t> vals[kTableSize]{};
    const uintptr_t k = reinterpret_cast<uintptr_t>(kernel);
    if (k == 0) return false;
    size_t idx = (k >> 4) & (kTableSize - 1);
    for (size_t probe = 0; probe < kTableSize; ++probe) {
        const size_t slot = (idx + probe) & (kTableSize - 1);
        const uintptr_t existing = keys[slot].load(std::memory_order_acquire);
        if (existing == k) {
            const int8_t v = vals[slot].load(std::memory_order_acquire);
            if (v != 0) return v == 2;
            break;
        }
        if (existing == 0) {
            const bool waits = ::arbi_pdl::kernel_waits(kernel);
            uintptr_t expected = 0;
            if (keys[slot].compare_exchange_strong(expected, k, std::memory_order_acq_rel)) {
                vals[slot].store(waits ? 2 : 1, std::memory_order_release);
            }
            return waits;
        }
    }
    return ::arbi_pdl::kernel_waits(kernel);
}

void launch_coop(bool pdl, void* kernel, int grid, cudaStream_t stream, const MoeCoop2Params& p) {
    using namespace arbi_moe_decode_ns;
    ::arbi_pdl::launch_as(pdl && kernel_waits_cached(kernel),
                          reinterpret_cast<void (*)(const MoeCoop2Params)>(kernel), dim3(grid),
                          dim3(THREADS), SMEM_BYTES, stream, p);
}

void arbi_moe_decode(const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw,
                     int64_t min_expert, int64_t max_expert, int64_t Hi,
                     const at::Tensor& g_trellis, const at::Tensor& g_scale,
                     const at::Tensor& u_trellis, const at::Tensor& u_scale,
                     const at::Tensor& d_trellis, const at::Tensor& d_scale, int64_t Rg,
                     int64_t Ru, int64_t Rd, int64_t codebook_id, bool dual_had, int64_t act,
                     bool gated, at::Tensor part_a, at::Tensor act32, at::Tensor peak,
                     at::Tensor part_b, at::Tensor ctr, at::Tensor out,
                     const c10::optional<at::Tensor>& sh_out,
                     const c10::optional<at::Tensor>& ovf, bool act_auto, int64_t ks_a,
                     int64_t ks_b, double act_p0, double act_p1, int64_t fill_pct_req,
                     int64_t two_launch_req, const c10::optional<at::Tensor>& residual,
                     const c10::optional<at::Tensor>& sh_g_trellis,
                     const c10::optional<at::Tensor>& sh_g_scale,
                     const c10::optional<at::Tensor>& sh_u_trellis,
                     const c10::optional<at::Tensor>& sh_u_scale,
                     const c10::optional<at::Tensor>& sh_d_trellis,
                     const c10::optional<at::Tensor>& sh_d_scale,
                     const c10::optional<at::Tensor>& sh_gate_weight,
                     int64_t sh_r_bits, bool sh_dual_had) {
    using namespace arbi_moe_decode_ns;
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int device = x.device().index();

    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "arbi_moe_decode: x must be fp16 or bf16");
    AK_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK(rw.scalar_type() == at::kHalf || rw.scalar_type() == at::kBFloat16,
                "arbi_moe_decode: rw must be fp16 or bf16");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0,
                "arbi_moe_decode: x must be (bsz, H), unit column stride, row stride % 4 == 0");
    TORCH_CHECK(sel.is_contiguous() && rw.is_contiguous() && sel.sizes() == rw.sizes() &&
                    sel.dim() == 2 && sel.size(0) == x.size(0),
                "arbi_moe_decode: sel / rw must be contiguous (bsz, top_k)");
    for (const at::Tensor* t : {&g_trellis, &g_scale, &u_trellis, &u_scale, &d_trellis, &d_scale}) {
        TORCH_CHECK(t->scalar_type() == at::kLong && t->is_contiguous(),
                    "arbi_moe_decode: pointer tables must be contiguous int64");
    }
    const int rg = static_cast<int>(Rg);
    const int ru = static_cast<int>(Ru);
    const int rd = static_cast<int>(Rd);
    const int cb = static_cast<int>(codebook_id);
    TORCH_CHECK(kernel_a(rg, cb) && kernel_a(ru, cb) && kernel_b(rd, cb),
                "arbi_moe_decode: no kernel for R = ", rg, " / ", ru, " / ", rd, " cb=", cb);
    TORCH_CHECK(!gated || rg == ru, "arbi_moe_decode: gate and up must share a bit width");
    for (const at::Tensor* t : {&part_a, &act32, &peak, &part_b}) {
        TORCH_CHECK(t->scalar_type() == at::kFloat, "arbi_moe_decode: scratch must be fp32");
    }
    TORCH_CHECK(out.scalar_type() == at::kFloat || out.scalar_type() == at::kHalf ||
                    out.scalar_type() == at::kBFloat16,
                "arbi_moe_decode: output must be fp32, fp16, or bf16");
    AK_CHECK_DTYPE(ctr, kInt);
    TORCH_CHECK(part_a.is_contiguous() && act32.is_contiguous() && peak.is_contiguous() &&
                    part_b.is_contiguous() && ctr.is_contiguous(),
                "arbi_moe_decode: scratch must be contiguous");

    MoeCoop2Params p = {};
    p.x = reinterpret_cast<const half*>(x.data_ptr());
    p.x_stride = static_cast<int>(x.stride(0));
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.sel = reinterpret_cast<const int64_t*>(sel.data_ptr());
    p.rw = reinterpret_cast<const half*>(rw.data_ptr());
    p.rw_bf16 = rw.scalar_type() == at::kBFloat16;
    p.bsz = static_cast<int>(x.size(0));
    p.topk = static_cast<int>(sel.size(1));
    p.slots = p.bsz * p.topk;
    p.H = static_cast<int>(x.size(1));
    p.Hi = static_cast<int>(Hi);
    p.I = static_cast<int>(act32.size(-1));
    p.Ho = static_cast<int>(part_b.size(-1));
    p.H_out = static_cast<int>(out.size(-1));
    p.min_expert = static_cast<int>(min_expert);
    p.max_expert = static_cast<int>(max_expert);
    p.n_local = static_cast<int>(u_trellis.size(0));
    TORCH_CHECK(p.Hi % KC == 0 && p.I % KC == 0 && p.Ho % KC == 0,
                "arbi_moe_decode: Hi / I / Ho must be multiples of 128");
    TORCH_CHECK(p.H % 4 == 0 && p.H <= p.Hi && p.H_out <= p.Ho,
                "arbi_moe_decode: invalid H / H_out");
    TORCH_CHECK(p.n_local <= MOE_COOP2_MAX_EXPERTS, "arbi_moe_decode: too many local experts");

    const int slots_cap = static_cast<int>(act32.size(0));
    TORCH_CHECK(slots_cap <= MOE_COOP2_MAX_SLOTS && p.slots >= 1 && p.slots <= slots_cap,
                "arbi_moe_decode: step slots exceed scratch");
    TORCH_CHECK(peak.numel() >= static_cast<int64_t>(slots_cap) * (p.I / KC),
                "arbi_moe_decode: peak scratch too small");
    TORCH_CHECK(ctr.numel() >= exl3_moe_coop2_ctr_len_2l(slots_cap, p.I, p.Ho),
                "arbi_moe_decode: counter scratch too small");

    p.g_words = reinterpret_cast<const int64_t*>(g_trellis.data_ptr());
    p.g_suh = nullptr;
    p.g_svh = reinterpret_cast<const int64_t*>(g_scale.data_ptr());
    p.u_words = reinterpret_cast<const int64_t*>(u_trellis.data_ptr());
    p.u_suh = nullptr;
    p.u_svh = reinterpret_cast<const int64_t*>(u_scale.data_ptr());
    p.d_words = reinterpret_cast<const int64_t*>(d_trellis.data_ptr());
    p.d_suh = nullptr;
    p.d_svh = reinterpret_cast<const int64_t*>(d_scale.data_ptr());
    p.gated = gated;
    p.act = static_cast<int>(act);
    p.act_p0 = static_cast<float>(act_p0);
    p.act_p1 = static_cast<float>(act_p1);
    p.act_auto = act_auto;
    p.out_had = dual_had;
    p.maxc_b = maxc_b();

    const int r_gu = gated ? rg : ru;
    void* ka = kernel_a(r_gu, cb);
    void* kb = kernel_b(rd, cb);
    const int nproj = gated ? 2 : 1;
    p.cap_a = static_cast<int>(
        std::min<int64_t>(part_a.numel() / (static_cast<int64_t>(nproj) * p.I), 1 << 20));
    p.cap_b = static_cast<int>(std::min<int64_t>(part_b.numel() / p.Ho, 1 << 20));
    TORCH_CHECK(p.cap_a >= p.slots && p.cap_b >= p.slots,
                "arbi_moe_decode: partial-sum scratch smaller than step slots");

    const Plan pl = build_plan(p.bsz, p.topk, p.Hi, p.I, p.Ho, gated, p.cap_a, p.cap_b, device,
                               ka, kb, static_cast<int>(ks_a), static_cast<int>(ks_b),
                               arbi_occ_slot(0, r_gu, cb), arbi_occ_slot(1, rd, cb));
    p.ks_a = pl.ks_a;
    p.ks_b = pl.ks_b;
    p.cg_a = AK_CEIL_DIV(p.I, GCOLS);
    p.cg_b = AK_CEIL_DIV(p.Ho, GCOLS);
    p.part_a = part_a.data_ptr<float>();
    p.act32 = act32.data_ptr<float>();
    p.peak = peak.data_ptr<float>();
    p.part_b = part_b.data_ptr<float>();
    p.ctr_a = ctr.data_ptr<int>();
    p.ctr_a_len = slots_cap * p.cg_a;
    p.ctr_b = p.ctr_a + p.ctr_a_len;
    p.ctr_b_len = slots_cap * p.cg_b;
    if (out.scalar_type() == at::kHalf) {
        p.out_half = reinterpret_cast<half*>(out.data_ptr());
        p.out_stride = static_cast<int>(out.stride(0));
    } else if (out.scalar_type() == at::kBFloat16) {
        p.out_bf16 = out.data_ptr();
        p.out_bf16_stride = static_cast<int>(out.stride(0));
        // Fused mode accumulates fp32 atomically into part_b (unused in fused mode), then
        // converts to out_bf16 in the last-exiting CTA.
        p.out = part_b.data_ptr<float>();
        p.out_stride = p.H_out;
    } else {
        p.out = out.data_ptr<float>();
        p.out_stride = static_cast<int>(out.stride(0));
    }

    if (sh_out.has_value()) {
        TORCH_CHECK((sh_out->scalar_type() == at::kFloat || sh_out->scalar_type() == at::kHalf ||
                     sh_out->scalar_type() == at::kBFloat16) &&
                        sh_out->is_contiguous() && sh_out->size(-1) == p.H &&
                        sh_out->numel() >= static_cast<int64_t>(p.bsz) * p.H,
                    "arbi_moe_decode: shared expert output must be contiguous fp32/fp16/bf16 (bsz, H)");
        if (sh_out->scalar_type() == at::kBFloat16) {
            p.sh_out_half = reinterpret_cast<const half*>(sh_out->data_ptr());
            p.sh_out_bf16 = true;
        } else if (sh_out->scalar_type() == at::kHalf) {
            p.sh_out_half = reinterpret_cast<const half*>(sh_out->data_ptr());
        } else {
            p.sh_out = sh_out->data_ptr<float>();
        }
    }
    if (residual.has_value()) {
        TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->is_contiguous() &&
                        residual->size(-1) == p.H &&
                        residual->numel() >= static_cast<int64_t>(p.bsz) * p.H,
                    "arbi_moe_decode: residual must be contiguous bf16 (bsz, H)");
        p.res_bf16 = residual->data_ptr();
    }
    if (ovf.has_value()) {
        TORCH_CHECK(ovf->scalar_type() == at::kInt && ovf->numel() >= 1 &&
                        ovf->device() == x.device(),
                    "arbi_moe_decode: ovf must be an int32 device counter");
        p.ovf = ovf->data_ptr<int>();
    }

    // Fast generalized small-batch (bsz <= 8) two-kernel PDL INT8 __dp4a MoE decode with
    // optional fused shared expert (sh_gu + act + sh_down + optional sigmoid(sh_gate)).
    const bool has_shared = sh_r_bits > 0 && sh_u_trellis.has_value() && sh_d_trellis.has_value();
    const int r_sh = has_shared ? static_cast<int>(sh_r_bits) : 0;
    static const bool enable_dp4a = env_int("ARBI_MOE_T1_DP4A", 1) != 0;
    static const int max_dp4a_bsz = env_int("ARBI_MOE_DP4A_MAX_BSZ", 8);
    void* k_t1_gu = kernel_t1_gu(r_gu, cb, r_sh);
    void* k_t1_dn = kernel_t1_down(rd, cb, r_sh);
    if (p.bsz >= 1 && p.bsz <= max_dp4a_bsz && k_t1_gu != nullptr && k_t1_dn != nullptr &&
        enable_dp4a) {
        int I_sh = 0;
        if (has_shared) {
            TORCH_CHECK(sh_u_scale.has_value() && sh_d_scale.has_value() &&
                            (!p.gated || (sh_g_trellis.has_value() && sh_g_scale.has_value())),
                        "arbi_moe_decode: missing fused shared expert tensors");
            I_sh = static_cast<int>(sh_u_scale->numel());
            TORCH_CHECK(I_sh > 0 && (I_sh % 128) == 0,
                        "arbi_moe_decode: fused shared expert I_sh must be a multiple of 128");
        }
        T1Workspace& ws = get_t1_workspace(device, p.bsz, p.topk, nproj, p.Hi, p.I, p.Ho, I_sh);
        ArbiMoeT1Params tp = {};
        tp.x = x.data_ptr();
        tp.x_stride = p.x_stride;
        tp.x_bf16 = p.x_bf16;
        tp.sel = p.sel;
        tp.rw = p.rw;
        tp.rw_bf16 = p.rw_bf16;
        tp.g_words = p.g_words;
        tp.g_svh = p.g_svh;
        tp.u_words = p.u_words;
        tp.u_svh = p.u_svh;
        tp.d_words = p.d_words;
        tp.d_svh = p.d_svh;
        tp.bsz = p.bsz;
        tp.topk = p.topk;
        tp.n_local = p.n_local;
        tp.min_expert = p.min_expert;
        tp.max_expert = p.max_expert;
        tp.H = p.H;
        tp.Hi = p.Hi;
        tp.I = p.I;
        tp.Ho = p.Ho;
        tp.H_out = p.H_out;
        tp.out_stride = static_cast<int>(out.stride(0));
        tp.act = p.act;
        tp.act_p0 = p.act_p0;
        tp.act_p1 = p.act_p1;
        tp.gated = p.gated;
        tp.out_had = p.out_had;
        tp.has_shared = has_shared;
        tp.sh_dual_had = sh_dual_had;
        tp.I_sh = I_sh;
        if (has_shared) {
            tp.sh_u_words = sh_u_trellis->data_ptr<uint8_t>();
            tp.sh_u_svh = reinterpret_cast<const half*>(sh_u_scale->data_ptr<at::Half>());
            if (p.gated) {
                tp.sh_g_words = sh_g_trellis->data_ptr<uint8_t>();
                tp.sh_g_svh = reinterpret_cast<const half*>(sh_g_scale->data_ptr<at::Half>());
            }
            tp.sh_d_words = sh_d_trellis->data_ptr<uint8_t>();
            tp.sh_d_svh = reinterpret_cast<const half*>(sh_d_scale->data_ptr<at::Half>());
            if (sh_gate_weight.has_value()) {
                TORCH_CHECK(sh_gate_weight->is_contiguous() && sh_gate_weight->numel() == p.H &&
                                (sh_gate_weight->scalar_type() == at::kBFloat16 ||
                                 sh_gate_weight->scalar_type() == at::kHalf),
                            "arbi_moe_decode: sh_gate_weight must be contiguous bf16/fp16 [H]");
                tp.sh_gate_w = sh_gate_weight->data_ptr();
                tp.sh_gate_bf16 = sh_gate_weight->scalar_type() == at::kBFloat16;
            }
            tp.sh_part_a = ws.sh_part_a.data_ptr<float>();
            tp.sh_ctr_a = ws.sh_ctr_a.data_ptr<int>();
            tp.sh_act_i8 = reinterpret_cast<uint32_t*>(ws.sh_act_i8.data_ptr<int>());
            tp.sh_act_scale = ws.sh_act_scale.data_ptr<float>();
            tp.sh_part_b = ws.sh_part_b.data_ptr<float>();
            tp.sh_ctr_b = ws.sh_ctr_b.data_ptr<int>();
            tp.sh_gate_val = ws.sh_gate_val.data_ptr<float>();
        }
        tp.part_a = ws.part_a.data_ptr<float>();
        tp.ctr_a = ws.ctr_a.data_ptr<int>();
        tp.act_i8 = reinterpret_cast<uint32_t*>(ws.act_i8.data_ptr<int>());
        tp.act_scale = ws.act_scale.data_ptr<float>();
        tp.part_b = ws.part_b.data_ptr<float>();
        tp.ctr_b = ws.ctr_b.data_ptr<int>();
        tp.out_f32 = ws.out_f32.data_ptr<float>();
        tp.ctr_out = ws.ctr_out.data_ptr<int>();
        if (out.scalar_type() == at::kBFloat16) {
            tp.out_bf16 = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        } else if (out.scalar_type() == at::kHalf) {
            tp.out_fp16 = reinterpret_cast<half*>(out.data_ptr());
        } else {
            tp.out_fp32 = out.data_ptr<float>();
        }
        if (sh_out.has_value()) {
            if (sh_out->scalar_type() == at::kBFloat16) {
                tp.sh_bf16 = reinterpret_cast<const __nv_bfloat16*>(sh_out->data_ptr());
            } else if (sh_out->scalar_type() == at::kHalf) {
                tp.sh_fp16 = reinterpret_cast<const half*>(sh_out->data_ptr());
            } else {
                tp.sh_fp32 = sh_out->data_ptr<float>();
            }
        }
        if (residual.has_value()) {
            tp.res_bf16 = reinterpret_cast<const __nv_bfloat16*>(residual->data_ptr());
        }
        tp.ovf = p.ovf;

        const int sms = cached_num_sms(device);
        const int max_grid = sms * 4;
        auto pick_divisor = [](int nk, int base_tiles, int max_g) {
            int best = 1;
            for (int ks = nk; ks >= 1; --ks) {
                if (nk % ks == 0 && base_tiles * ks <= max_g) {
                    best = ks;
                    break;
                }
            }
            return best;
        };

        // Grouped-expert path for bsz in 3..8: deduplicate experts across tokens so each
        // unique hit expert (and the fused shared expert) reads its trellis weights ONCE.
        // Enabled by default on sm_80..sm_90 (RTX 4090: -7 to -12 us/layer = -284 to -492 us
        // across 40 layers); opt-in via ARBI_MOE_T1_GROUPED=1 on sm_100+ (RTX 5090's 96 MB L2
        // + 170 SMs already caches repeated experts in ungrouped GU without prep overhead).
        static const int grouped_env = env_int("ARBI_MOE_T1_GROUPED", -1);
        const bool enable_grouped =
            (grouped_env >= 0) ? (grouped_env != 0) : (cached_cc_major(device) < 10);
        static const int min_grouped_bsz = env_int("ARBI_MOE_T1_GROUPED_MIN_BSZ", 3);
        void* k_t1_gu_grp = kernel_t1_gu_grp(r_gu, cb, r_sh);
        void* k_t1_dn_grp = kernel_t1_down_grp(rd, cb, r_sh);
        if (p.bsz >= min_grouped_bsz && p.slots <= 256 && enable_grouped &&
            k_t1_gu_grp != nullptr && k_t1_dn_grp != nullptr) {
            tp.x_i8 = reinterpret_cast<uint32_t*>(ws.x_i8.data_ptr<int>());
            tp.x_scale = ws.x_scale.data_ptr<float>();
            tp.grp_expert = ws.grp_expert.data_ptr<int>();
            tp.grp_count = ws.grp_count.data_ptr<int>();
            tp.grp_slots = ws.grp_slots.data_ptr<int>();
            tp.num_groups = ws.num_groups.data_ptr<int>();

            const int prep_grid = 1 + p.bsz;
            arbi_moe_t1_group_prep_kernel<<<dim3(prep_grid), dim3(256), 0, stream>>>(tp);
            AK_CUDA_CHECK(cudaGetLastError());

            const int nk_a = p.Hi >> 7;
            const int base_a_raw = p.slots * nproj * (p.I >> 7);
            static const int ksa_override = env_int("ARBI_MOE_T1_GRP_KSA", 0);
            const int t1_ksa = (ksa_override > 0 && (nk_a % ksa_override) == 0)
                                   ? ksa_override
                                   : pick_divisor(nk_a, base_a_raw, max_grid);
            const int k_per_a = nk_a / t1_ksa;
            const int routed_grid_a = base_a_raw * t1_ksa;
            const int sh_groups = (p.bsz + 3) / 4;
            int shared_grid_a = 0, ks_a_sh = 1, k_per_a_sh = nk_a;
            if (has_shared) {
                ks_a_sh = t1_ksa;
                k_per_a_sh = nk_a / ks_a_sh;
                shared_grid_a = sh_groups * nproj * (I_sh >> 7) * ks_a_sh;
            }
            const size_t smem_a = static_cast<size_t>(8 * 2 * 128 * std::max(r_gu, r_sh));
            // Launch GU normally after prep (no gdc_wait stall on sm_120);
            // GU calls arbi_pdl_release() so Down overlaps its d_words prefetch via PDL.
            ::arbi_pdl::launch_as(
                false,
                reinterpret_cast<void (*)(const ArbiMoeT1Params, int, int, int, int, int)>(k_t1_gu_grp),
                dim3(shared_grid_a + routed_grid_a), dim3(256), smem_a, stream, tp, t1_ksa, k_per_a,
                shared_grid_a, ks_a_sh, k_per_a_sh);

            const int nk_b = p.I >> 7;
            const int base_b_raw = p.slots * (p.Ho >> 7);
            const int t1_ksb = (base_b_raw * 4 >= sms * 3) ? 1 : pick_divisor(nk_b, base_b_raw, max_grid);
            const int k_per_b = nk_b / t1_ksb;
            const int routed_grid_b = base_b_raw * t1_ksb;
            int shared_grid_b = 0, ks_b_sh = 1, k_per_b_sh = 1;
            if (has_shared) {
                const int nk_b_sh = I_sh >> 7;
                ks_b_sh = (base_b_raw * 4 >= sms * 3) ? 1 : pick_divisor(nk_b_sh, sh_groups * (p.Ho >> 7), max_grid);
                k_per_b_sh = nk_b_sh / ks_b_sh;
                shared_grid_b = sh_groups * (p.Ho >> 7) * ks_b_sh;
            }
            const size_t smem_b = static_cast<size_t>(8 * 2 * 128 * std::max(rd, r_sh));
            const bool use_pdl_b = kernel_waits_cached(k_t1_dn_grp);
            ::arbi_pdl::launch_as(
                use_pdl_b,
                reinterpret_cast<void (*)(const ArbiMoeT1Params, int, int, int, int, int)>(k_t1_dn_grp),
                dim3(shared_grid_b + routed_grid_b), dim3(256), smem_b, stream, tp, t1_ksb, k_per_b,
                shared_grid_b, ks_b_sh, k_per_b_sh);
            return;
        }

        const int nk_a = p.Hi >> 7;
        const int base_a = p.slots * nproj * (p.I >> 7);
        const int t1_ksa = pick_divisor(nk_a, base_a, max_grid);
        const int k_per_a = nk_a / t1_ksa;
        const int routed_grid_a = base_a * t1_ksa;
        int shared_grid_a = 0, ks_a_sh = 1, k_per_a_sh = nk_a;
        if (has_shared) {
            const int base_a_sh = p.bsz * nproj * (I_sh >> 7);
            ks_a_sh = t1_ksa;
            k_per_a_sh = nk_a / ks_a_sh;
            shared_grid_a = base_a_sh * ks_a_sh;
        }
        const size_t smem_a_r = static_cast<size_t>(8 * 2 * 128 * r_gu) +
                                static_cast<size_t>(k_per_a) * (128 + 4);
        const size_t smem_a_s = has_shared
                                    ? static_cast<size_t>(8 * 2 * 128 * r_sh) +
                                          static_cast<size_t>(k_per_a_sh) * (128 + 4)
                                    : 0;
        const size_t smem_a = std::max(smem_a_r, smem_a_s);
        const bool use_pdl_a = kernel_waits_cached(k_t1_gu);
        ::arbi_pdl::launch_as(
            use_pdl_a,
            reinterpret_cast<void (*)(const ArbiMoeT1Params, int, int, int, int, int)>(k_t1_gu),
            dim3(routed_grid_a + shared_grid_a), dim3(256), smem_a, stream, tp, t1_ksa, k_per_a,
            routed_grid_a, ks_a_sh, k_per_a_sh);

        const int nk_b = p.I >> 7;
        const int base_b = p.slots * (p.Ho >> 7);
        const int t1_ksb = (base_b * 4 >= sms * 3) ? 1 : pick_divisor(nk_b, base_b, max_grid);
        const int k_per_b = nk_b / t1_ksb;
        const int routed_grid_b = base_b * t1_ksb;
        int shared_grid_b = 0, ks_b_sh = 1, k_per_b_sh = 1;
        if (has_shared) {
            const int nk_b_sh = I_sh >> 7;
            ks_b_sh = (base_b * 4 >= sms * 3) ? 1 : pick_divisor(nk_b_sh, p.bsz * (p.Ho >> 7), max_grid);
            k_per_b_sh = nk_b_sh / ks_b_sh;
            shared_grid_b = p.bsz * (p.Ho >> 7) * ks_b_sh;
        }
        const size_t smem_b = static_cast<size_t>(8 * 2 * 128 * std::max(rd, r_sh));
        const bool use_pdl_b = kernel_waits_cached(k_t1_dn);
        ::arbi_pdl::launch_as(
            use_pdl_b,
            reinterpret_cast<void (*)(const ArbiMoeT1Params, int, int, int, int, int)>(k_t1_dn),
            dim3(routed_grid_b + shared_grid_b), dim3(256), smem_b, stream, tp, t1_ksb, k_per_b,
            routed_grid_b, ks_b_sh, k_per_b_sh);
        return;
    }

    const bool full_ctr = ctr.numel() >= exl3_moe_coop2_ctr_len(slots_cap, p.I, p.Ho);
    const int fused_env = decode_fused_env();
    const bool fused_cfg = fused_env >= 0 ? (fused_env != 0) : !two_launch_req;
    const bool fused = r_gu == rd && fused_cfg && full_ctr && p.cg_a <= 32 && p.out_half == nullptr;
    if (fused) {
        const bool is_q4 =
            p.gated && p.act_auto && p.x_bf16 && p.rw_bf16 && p.min_expert == -1 &&
            p.max_expert == -1 && p.H == 2048 && p.H_out == 2048 && p.x_stride == 2048 &&
            p.out_stride == 2048 && p.Hi == 2048 && p.Ho == 2048 && p.I == 512 &&
            p.n_local == 256 && p.topk == 8 && p.act == MOE_COOP2_ACT_SILU;
        const bool use_fq4 = is_q4 && kernel_fq4(r_gu, cb) != nullptr;
        void* kf = use_fq4 ? kernel_fq4(r_gu, cb) : kernel_f(r_gu, cb);
        const int slot_f = arbi_occ_slot(use_fq4 ? 3 : 2, r_gu, cb);
        p.fctr = p.ctr_b + p.ctr_b_len;
        const int default_fill = p.slots >= 32 ? 100 : 80;
        const int fill_env = decode_fill_env();
        const int fill_pct =
            fill_env >= 0 ? fill_env : (fill_pct_req > 0 ? static_cast<int>(fill_pct_req) : default_fill);
        const int fill =
            std::max(1, cached_num_sms(device) * occupancy(kf, device, slot_f) * fill_pct / 100);
        const int ca = p.Hi / KC;
        const int cbk = p.I / KC;
        const int max_units =
            p.slots * nproj * p.cg_a * std::max(1, std::min(ca, p.cap_a / p.slots)) +
            p.slots * p.cg_b * std::max(1, std::min(cbk, p.cap_b / p.slots));
        const int grid = std::min(fill, max_units);
        launch_coop(true, kf, grid, stream, p);
        return;
    }
    launch_coop(true, ka, pl.grid_a, stream, p);
    launch_coop(true, kb, pl.grid_b, stream, p);
}

void exl3_moe_decode(
    const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw, int64_t min_expert,
    int64_t max_expert, int64_t Hi,
    const at::Tensor& g_trellis, const at::Tensor& g_suh, const at::Tensor& g_svh,
    const at::Tensor& u_trellis, const at::Tensor& u_suh, const at::Tensor& u_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    int64_t R2g, int64_t R2u, int64_t R2d, int64_t codebook_id, int64_t act, bool gated,
    at::Tensor part_a, at::Tensor act32, at::Tensor peak, at::Tensor part_b, at::Tensor ctr,
    at::Tensor out, const c10::optional<at::Tensor>& sh_out,
    const c10::optional<at::Tensor>& ovf, bool act_auto, int64_t ks_a, int64_t ks_b,
    double act_p0, double act_p1, int64_t fill_pct_req, int64_t two_launch_req) {
    using namespace arbi_moe_decode_ns;
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int device = x.get_device();

    const int r2_gu = static_cast<int>(gated ? R2g : R2u);
    const int r2_dn = static_cast<int>(R2d);
    const int cb = static_cast<int>(codebook_id);
    TORCH_CHECK(!gated || R2g == R2u, "exl3_moe_decode: gate and up must share rate code");
    void* ka = exl3_kernel_a(r2_gu, cb);
    void* kb = exl3_kernel_b(r2_dn, cb);
    TORCH_CHECK(ka != nullptr && kb != nullptr,
                "exl3_moe_decode: unsupported rate_2k=(", r2_gu, ",", r2_dn, ") codebook=", cb);

    TORCH_CHECK(x.dim() == 2 && (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16),
                "exl3_moe_decode: x must be 2D fp16/bf16");
    TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 4) == 0,
                "exl3_moe_decode: x rows must be contiguous with stride % 4 == 0");
    AK_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK(rw.scalar_type() == at::kHalf || rw.scalar_type() == at::kBFloat16,
                "exl3_moe_decode: rw must be fp16 or bf16");
    TORCH_CHECK(sel.is_contiguous() && rw.is_contiguous() && sel.dim() == 2 && rw.dim() == 2,
                "exl3_moe_decode: sel and rw must be contiguous 2D");
    AK_CHECK_DTYPE(part_a, kFloat);
    AK_CHECK_DTYPE(act32, kFloat);
    AK_CHECK_DTYPE(peak, kFloat);
    AK_CHECK_DTYPE(part_b, kFloat);
    AK_CHECK_DTYPE(ctr, kInt);
    TORCH_CHECK(out.scalar_type() == at::kFloat || out.scalar_type() == at::kHalf,
                "exl3_moe_decode: out must be fp32 or fp16");

    MoeCoop2Params p{};
    p.x = reinterpret_cast<const half*>(x.data_ptr());
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.x_stride = static_cast<int>(x.stride(0));
    p.sel = sel.data_ptr<int64_t>();
    p.rw = reinterpret_cast<const half*>(rw.data_ptr());
    p.rw_bf16 = rw.scalar_type() == at::kBFloat16;
    p.bsz = static_cast<int>(x.size(0));
    p.topk = static_cast<int>(sel.size(1));
    p.slots = p.bsz * p.topk;
    p.H = static_cast<int>(x.size(1));
    p.Hi = static_cast<int>(Hi);
    p.I = static_cast<int>(act32.size(-1));
    p.Ho = static_cast<int>(part_b.size(-1));
    p.H_out = static_cast<int>(out.size(-1));
    p.out_had = true;
    p.min_expert = static_cast<int>(min_expert);
    p.max_expert = static_cast<int>(max_expert);
    p.n_local = static_cast<int>(u_trellis.size(0));
    p.act = static_cast<int>(act);
    p.gated = gated;
    p.act_auto = act_auto;
    p.act_p0 = static_cast<float>(act_p0);
    p.act_p1 = static_cast<float>(act_p1);
    p.maxc_b = maxc_b();
    p.g_words = reinterpret_cast<const int64_t*>(g_trellis.data_ptr());
    p.g_suh = reinterpret_cast<const int64_t*>(g_suh.data_ptr());
    p.g_svh = reinterpret_cast<const int64_t*>(g_svh.data_ptr());
    p.u_words = reinterpret_cast<const int64_t*>(u_trellis.data_ptr());
    p.u_suh = reinterpret_cast<const int64_t*>(u_suh.data_ptr());
    p.u_svh = reinterpret_cast<const int64_t*>(u_svh.data_ptr());
    p.d_words = reinterpret_cast<const int64_t*>(d_trellis.data_ptr());
    p.d_suh = reinterpret_cast<const int64_t*>(d_suh.data_ptr());
    p.d_svh = reinterpret_cast<const int64_t*>(d_svh.data_ptr());

    TORCH_CHECK(p.slots >= 1 && p.slots <= MOE_COOP2_MAX_SLOTS,
                "exl3_moe_decode: slots must be in 1..", MOE_COOP2_MAX_SLOTS);
    TORCH_CHECK(p.n_local >= 1 && p.n_local <= MOE_COOP2_MAX_EXPERTS,
                "exl3_moe_decode: experts must be in 1..", MOE_COOP2_MAX_EXPERTS);
    TORCH_CHECK(p.Hi % KC == 0 && p.I % KC == 0 && p.Ho % KC == 0 && p.H <= p.Hi && p.H_out <= p.Ho,
                "exl3_moe_decode: Hi, I, Ho must be multiples of 128");

    const int nproj = gated ? 2 : 1;
    const int slots_cap = static_cast<int>(act32.size(0));
    p.cap_a = static_cast<int>(
        std::min<int64_t>(part_a.numel() / (static_cast<int64_t>(nproj) * p.I), 1 << 20));
    p.cap_b = static_cast<int>(std::min<int64_t>(part_b.numel() / p.Ho, 1 << 20));
    TORCH_CHECK(p.cap_a >= p.slots && p.cap_b >= p.slots,
                "exl3_moe_decode: partial-sum scratch smaller than step slots");

    const Plan pl = build_plan(p.bsz, p.topk, p.Hi, p.I, p.Ho, gated, p.cap_a, p.cap_b, device,
                               ka, kb, static_cast<int>(ks_a), static_cast<int>(ks_b),
                               exl3_occ_slot(0, r2_gu, cb), exl3_occ_slot(1, r2_dn, cb));
    p.ks_a = pl.ks_a;
    p.ks_b = pl.ks_b;
    p.cg_a = AK_CEIL_DIV(p.I, GCOLS);
    p.cg_b = AK_CEIL_DIV(p.Ho, GCOLS);
    p.part_a = part_a.data_ptr<float>();
    p.act32 = act32.data_ptr<float>();
    p.peak = peak.data_ptr<float>();
    p.part_b = part_b.data_ptr<float>();
    p.ctr_a = ctr.data_ptr<int>();
    p.ctr_a_len = slots_cap * p.cg_a;
    p.ctr_b = p.ctr_a + p.ctr_a_len;
    p.ctr_b_len = slots_cap * p.cg_b;
    if (out.scalar_type() == at::kHalf) {
        p.out_half = reinterpret_cast<half*>(out.data_ptr());
    } else {
        p.out = out.data_ptr<float>();
    }
    p.out_stride = static_cast<int>(out.stride(0));

    if (sh_out.has_value()) {
        if (sh_out->scalar_type() == at::kHalf) {
            p.sh_out_half = reinterpret_cast<const half*>(sh_out->data_ptr());
        } else {
            p.sh_out = sh_out->data_ptr<float>();
        }
    }
    if (ovf.has_value()) {
        p.ovf = ovf->data_ptr<int>();
    }

    const bool full_ctr = ctr.numel() >= exl3_moe_coop2_ctr_len(slots_cap, p.I, p.Ho);
    const int fused_env = decode_fused_env();
    const bool fused_cfg = fused_env >= 0 ? (fused_env != 0) : !two_launch_req;
    const bool fused =
        r2_gu == r2_dn && fused_cfg && full_ctr && p.cg_a <= 32 && p.out_half == nullptr;
    if (fused) {
        void* kf = exl3_kernel_f(r2_gu, cb);
        const int slot_f = exl3_occ_slot(2, r2_gu, cb);
        p.fctr = p.ctr_b + p.ctr_b_len;
        const int fill_env = decode_fill_env();
        const int fill_pct =
            fill_env >= 0 ? fill_env : (fill_pct_req > 0 ? static_cast<int>(fill_pct_req) : 80);
        const int fill =
            std::max(1, cached_num_sms(device) * occupancy(kf, device, slot_f) * fill_pct / 100);
        const int ca = p.Hi / KC;
        const int cbk = p.I / KC;
        const int max_units =
            p.slots * nproj * p.cg_a * std::max(1, std::min(ca, p.cap_a / p.slots)) +
            p.slots * p.cg_b * std::max(1, std::min(cbk, p.cap_b / p.slots));
        const int grid = std::min(fill, max_units);
        launch_coop(false, kf, grid, stream, p);
        return;
    }
    launch_coop(false, ka, pl.grid_a, stream, p);
    launch_coop(false, kb, pl.grid_b, stream, p);
}

void arbi_moe_decode_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, int64_t, int64_t, int64_t, int64_t, bool, int64_t, bool, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, bool, int64_t, int64_t, double, double, int64_t, int64_t,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, int64_t, bool) {}

void exl3_moe_decode_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t,
    int64_t, int64_t, int64_t, bool, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, bool, int64_t,
    int64_t, double, double, int64_t, int64_t) {}

}  // namespace
}  // namespace arbi_kernels::moe

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "arbi_moe_decode(Tensor x, Tensor sel, Tensor rw, int min_expert, int max_expert, int Hi, "
        "Tensor g_trellis, Tensor g_scale, Tensor u_trellis, Tensor u_scale, "
        "Tensor d_trellis, Tensor d_scale, int Rg, int Ru, int Rd, int codebook_id, "
        "bool dual_had, int act, bool gated, Tensor(a!) part_a, Tensor(b!) act32, "
        "Tensor(c!) peak, Tensor(d!) part_b, Tensor(e!) ctr, Tensor(f!) out, "
        "Tensor? sh_out=None, Tensor? ovf=None, bool act_auto=True, int ks_a=0, int ks_b=0, "
        "float act_p0=0.0, float act_p1=0.0, int fill_pct=0, int two_launch=0, "
        "Tensor? residual=None, Tensor? sh_g_trellis=None, Tensor? sh_g_scale=None, "
        "Tensor? sh_u_trellis=None, Tensor? sh_u_scale=None, Tensor? sh_d_trellis=None, "
        "Tensor? sh_d_scale=None, Tensor? sh_gate_weight=None, int sh_r_bits=0, "
        "bool sh_dual_had=True) -> ()");
    m.def(
        "exl3_moe_decode(Tensor x, Tensor sel, Tensor rw, int min_expert, int max_expert, int Hi, "
        "Tensor g_trellis, Tensor g_suh, Tensor g_svh, Tensor u_trellis, Tensor u_suh, "
        "Tensor u_svh, Tensor d_trellis, Tensor d_suh, Tensor d_svh, int R2g, int R2u, int R2d, "
        "int codebook_id, int act, bool gated, Tensor(a!) part_a, Tensor(b!) act32, "
        "Tensor(c!) peak, Tensor(d!) part_b, Tensor(e!) ctr, Tensor(f!) out, "
        "Tensor? sh_out=None, Tensor? ovf=None, bool act_auto=True, int ks_a=0, int ks_b=0, "
        "float act_p0=0.0, float act_p1=0.0, int fill_pct=0, int two_launch=0) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("arbi_moe_decode", &arbi_kernels::moe::arbi_moe_decode);
    m.impl("exl3_moe_decode", &arbi_kernels::moe::exl3_moe_decode);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("arbi_moe_decode", &arbi_kernels::moe::arbi_moe_decode_meta);
    m.impl("exl3_moe_decode", &arbi_kernels::moe::exl3_moe_decode_meta);
}
