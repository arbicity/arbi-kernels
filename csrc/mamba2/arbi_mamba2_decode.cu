// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// First-party vectorized CUDA Mamba-2 SSD decode & multi-step verify scan kernels:
//   - torch.ops.arbi_kernels.mamba2_ssd_decode
//   - torch.ops.arbi_kernels.mamba2_ssd_verify_scan
//
// Designed for RTX 4090 (sm_89) and Ampere/Hopper/Blackwell GPUs with 128-bit
// coalesced state loads/stores, pure warp-shuffle reductions, fused softplus,
// D skip, SiLU(z) gate, and zero-copy stride support.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

namespace arbi_kernels::mamba2 {
namespace {

// ── Scalar conversion helpers ─────────────────────────────────────────────────

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

// ── Vectorized load / store helpers (VEC = 4 or 8) ────────────────────────────

template <typename T, int VEC>
struct VecIO;

template <>
struct VecIO<float, 4> {
    static __device__ __forceinline__ void load(const float* p, float out[4]) {
        float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
    static __device__ __forceinline__ void store(float* p, const float in[4]) {
        float4 v = make_float4(in[0], in[1], in[2], in[3]);
        *reinterpret_cast<float4*>(p) = v;
    }
};

template <>
struct VecIO<__nv_bfloat16, 4> {
    static __device__ __forceinline__ void load(const __nv_bfloat16* p, float out[4]) {
        uint2 raw = *reinterpret_cast<const uint2*>(p);
        __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 f0 = __bfloat1622float2(v0);
        float2 f1 = __bfloat1622float2(v1);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
    static __device__ __forceinline__ void store(__nv_bfloat16* p, const float in[4]) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(in[0], in[1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(in[2], in[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const unsigned int*>(&v0);
        raw.y = *reinterpret_cast<const unsigned int*>(&v1);
        *reinterpret_cast<uint2*>(p) = raw;
    }
};

template <>
struct VecIO<__nv_bfloat16, 8> {
    static __device__ __forceinline__ void load(const __nv_bfloat16* p, float out[8]) {
        uint4 raw = *reinterpret_cast<const uint4*>(p);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    }
    static __device__ __forceinline__ void store(__nv_bfloat16* p, const float in[8]) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(in[0], in[1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(in[2], in[3]);
        __nv_bfloat162 v2 = __floats2bfloat162_rn(in[4], in[5]);
        __nv_bfloat162 v3 = __floats2bfloat162_rn(in[6], in[7]);
        uint4 raw;
        raw.x = *reinterpret_cast<const unsigned int*>(&v0);
        raw.y = *reinterpret_cast<const unsigned int*>(&v1);
        raw.z = *reinterpret_cast<const unsigned int*>(&v2);
        raw.w = *reinterpret_cast<const unsigned int*>(&v3);
        *reinterpret_cast<uint4*>(p) = raw;
    }
};

template <>
struct VecIO<__half, 4> {
    static __device__ __forceinline__ void load(const __half* p, float out[4]) {
        uint2 raw = *reinterpret_cast<const uint2*>(p);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
    static __device__ __forceinline__ void store(__half* p, const float in[4]) {
        __half2 v0 = __floats2half2_rn(in[0], in[1]);
        __half2 v1 = __floats2half2_rn(in[2], in[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const unsigned int*>(&v0);
        raw.y = *reinterpret_cast<const unsigned int*>(&v1);
        *reinterpret_cast<uint2*>(p) = raw;
    }
};

template <>
struct VecIO<__half, 8> {
    static __device__ __forceinline__ void load(const __half* p, float out[8]) {
        uint4 raw = *reinterpret_cast<const uint4*>(p);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    }
    static __device__ __forceinline__ void store(__half* p, const float in[8]) {
        __half2 v0 = __floats2half2_rn(in[0], in[1]);
        __half2 v1 = __floats2half2_rn(in[2], in[3]);
        __half2 v2 = __floats2half2_rn(in[4], in[5]);
        __half2 v3 = __floats2half2_rn(in[6], in[7]);
        uint4 raw;
        raw.x = *reinterpret_cast<const unsigned int*>(&v0);
        raw.y = *reinterpret_cast<const unsigned int*>(&v1);
        raw.z = *reinterpret_cast<const unsigned int*>(&v2);
        raw.w = *reinterpret_cast<const unsigned int*>(&v3);
        *reinterpret_cast<uint4*>(p) = raw;
    }
};

__device__ __forceinline__ float fast_softplus(float x) {
    return (x <= 20.0f) ? log1pf(__expf(x)) : x;
}

__device__ __forceinline__ float fast_silu(float z) {
    return z / (1.0f + __expf(-z));
}

template <int GROUP_THREADS>
__device__ __forceinline__ float group_reduce_sum(float val) {
    if constexpr (GROUP_THREADS >= 32) val += __shfl_xor_sync(0xffffffff, val, 16);
    if constexpr (GROUP_THREADS >= 16) val += __shfl_xor_sync(0xffffffff, val, 8);
    if constexpr (GROUP_THREADS >= 8) val += __shfl_xor_sync(0xffffffff, val, 4);
    if constexpr (GROUP_THREADS >= 4) val += __shfl_xor_sync(0xffffffff, val, 2);
    if constexpr (GROUP_THREADS >= 2) val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

// ── Scalar-pointer reader for arbitrary float/fp16/bf16 param tensors ─────────

enum ScalarTag : int {
    TAG_F32 = 0,
    TAG_F16 = 1,
    TAG_BF16 = 2,
};

inline int scalar_tag(at::ScalarType t) {
    if (t == at::kFloat) return TAG_F32;
    if (t == at::kHalf) return TAG_F16;
    if (t == at::kBFloat16) return TAG_BF16;
    TORCH_CHECK(false, "mamba2_ssd_decode supports float32, float16, bfloat16; got ", t);
}

__device__ __forceinline__ float load_tagged(const void* ptr, int64_t idx, int tag) {
    if (tag == TAG_F32) return reinterpret_cast<const float*>(ptr)[idx];
    if (tag == TAG_BF16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
}

__device__ __forceinline__ int64_t load_batch_idx(const void* ptr, int b, bool is_i64) {
    if (ptr == nullptr) return static_cast<int64_t>(b);
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[b]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[b]);
}

// ── Fast vectorized kernel (TIE_HDIM, dstate == GROUP_THREADS * VEC) ──────────
//
// Each thread-group of `GROUP_THREADS` (16 or 32) owns `ROWS_PER_GROUP` rows
// of `headdim`. Each lane holds `VEC` consecutive elements of `dstate`, using
// 128-bit coalesced loads/stores for `state`, `B`, and `C`.
// Supports T = 1 (single-step decode) and T > 1 (fused multi-step verify scan).

template <typename StateT, typename InT, int GROUP_THREADS, int VEC, int GROUPS_PER_BLOCK,
          int ROWS_PER_GROUP>
__global__ void mamba2_ssd_decode_vec_kernel(
    StateT* __restrict__ state_ptr,
    const InT* __restrict__ x_ptr,
    const void* __restrict__ dt_ptr,
    const void* __restrict__ A_ptr,
    const InT* __restrict__ B_ptr,
    const InT* __restrict__ C_ptr,
    const void* __restrict__ D_ptr,
    const InT* __restrict__ z_ptr,
    const void* __restrict__ dt_bias_ptr,
    const void* __restrict__ state_batch_indices_ptr,
    InT* __restrict__ out_ptr,
    int batch,
    int steps,
    int nheads,
    int dim,
    int nheads_ngroups_ratio,
    int64_t stride_state_b,
    int64_t stride_state_h,
    int64_t stride_state_m,
    int64_t stride_x_tok,
    int64_t stride_x_h,
    int64_t stride_x_m,
    int64_t stride_dt_tok,
    int64_t stride_dt_h,
    int64_t stride_A_h,
    int64_t stride_B_tok,
    int64_t stride_B_g,
    int64_t stride_C_tok,
    int64_t stride_C_g,
    int64_t stride_D_h,
    int64_t stride_D_m,
    int64_t stride_z_tok,
    int64_t stride_z_h,
    int64_t stride_z_m,
    int64_t stride_dt_bias_h,
    int64_t stride_out_tok,
    int64_t stride_out_h,
    int64_t stride_out_m,
    int dt_tag,
    int A_tag,
    int D_tag,
    int dt_bias_tag,
    bool idx_is_i64,
    bool dt_softplus,
    bool round_state_between_steps) {
    const int tid = threadIdx.x;
    const int group_in_blk = tid / GROUP_THREADS;
    const int lane = tid % GROUP_THREADS;

    const int pid_m = blockIdx.x;
    const int pid_b = blockIdx.y;
    const int pid_h = blockIdx.z;

    const int m_base = (pid_m * GROUPS_PER_BLOCK + group_in_blk) * ROWS_PER_GROUP;
    if (m_base >= dim) return;

    const int64_t state_b = load_batch_idx(state_batch_indices_ptr, pid_b, idx_is_i64);
    const int tok0 = pid_b * steps;

    // Padding row: write zeros to out, leave state untouched.
    if (state_b < 0) {
        if (lane == 0) {
            for (int t = 0; t < steps; ++t) {
                const int tok = tok0 + t;
                InT* o_base = out_ptr + tok * stride_out_tok + pid_h * stride_out_h;
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    const int m = m_base + r;
                    if (m < dim) o_base[m * stride_out_m] = from_f32<InT>(0.0f);
                }
            }
        }
        return;
    }

    const int g = pid_h / nheads_ngroups_ratio;
    const int n_off = lane * VEC;

    const float A_val = load_tagged(A_ptr, pid_h * stride_A_h, A_tag);
    const float dt_bias_val =
        (dt_bias_ptr != nullptr) ? load_tagged(dt_bias_ptr, pid_h * stride_dt_bias_h, dt_bias_tag)
                                 : 0.0f;

    float D_vals[ROWS_PER_GROUP];
    if (D_ptr != nullptr) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
            const int m = m_base + r;
            D_vals[r] = (m < dim) ? load_tagged(D_ptr, pid_h * stride_D_h + m * stride_D_m, D_tag)
                                  : 0.0f;
        }
    }

    StateT* s_head = state_ptr + state_b * stride_state_b + pid_h * stride_state_h;

    if (steps == 1) {
        // Fast single-step decode path: zero register spill, minimal latency.
        float dt_val = load_tagged(dt_ptr, tok0 * stride_dt_tok + pid_h * stride_dt_h, dt_tag);
        if (dt_bias_ptr != nullptr) dt_val += dt_bias_val;
        if (dt_softplus) dt_val = fast_softplus(dt_val);
        const float dA = __expf(A_val * dt_val);

        float b_f[VEC];
        float c_f[VEC];
        VecIO<InT, VEC>::load(B_ptr + tok0 * stride_B_tok + g * stride_B_g + n_off, b_f);
        VecIO<InT, VEC>::load(C_ptr + tok0 * stride_C_tok + g * stride_C_g + n_off, c_f);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            b_f[i] *= dt_val;
        }

        const InT* x_base = x_ptr + tok0 * stride_x_tok + pid_h * stride_x_h;
        const InT* z_base =
            (z_ptr != nullptr) ? (z_ptr + tok0 * stride_z_tok + pid_h * stride_z_h) : nullptr;
        InT* o_base = out_ptr + tok0 * stride_out_tok + pid_h * stride_out_h;

#pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
            const int m = m_base + r;
            if (m >= dim) break;
            StateT* s_row = s_head + m * stride_state_m + n_off;
            float s_f[VEC];
            VecIO<StateT, VEC>::load(s_row, s_f);
            const float x_val = to_f32(x_base[m * stride_x_m]);
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                s_f[i] = fmaf(s_f[i], dA, b_f[i] * x_val);
                acc = fmaf(s_f[i], c_f[i], acc);
            }
            VecIO<StateT, VEC>::store(s_row, s_f);
            acc = group_reduce_sum<GROUP_THREADS>(acc);
            if (lane == 0) {
                if (D_ptr != nullptr) acc = fmaf(x_val, D_vals[r], acc);
                if (z_base != nullptr) acc *= fast_silu(to_f32(z_base[m * stride_z_m]));
                o_base[m * stride_out_m] = from_f32<InT>(acc);
            }
        }
        return;
    }

    // Multi-step verify scan path (T >= 2): hold state in registers across all T steps.
    float s_reg[ROWS_PER_GROUP][VEC];
#pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
        const int m = m_base + r;
        if (m < dim) {
            VecIO<StateT, VEC>::load(s_head + m * stride_state_m + n_off, s_reg[r]);
        }
    }

    for (int t = 0; t < steps; ++t) {
        const int tok = tok0 + t;
        float dt_val = load_tagged(dt_ptr, tok * stride_dt_tok + pid_h * stride_dt_h, dt_tag);
        if (dt_bias_ptr != nullptr) dt_val += dt_bias_val;
        if (dt_softplus) dt_val = fast_softplus(dt_val);
        const float dA = __expf(A_val * dt_val);

        float b_f[VEC];
        float c_f[VEC];
        VecIO<InT, VEC>::load(B_ptr + tok * stride_B_tok + g * stride_B_g + n_off, b_f);
        VecIO<InT, VEC>::load(C_ptr + tok * stride_C_tok + g * stride_C_g + n_off, c_f);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            b_f[i] *= dt_val;
        }

        const InT* x_base = x_ptr + tok * stride_x_tok + pid_h * stride_x_h;
        const InT* z_base =
            (z_ptr != nullptr) ? (z_ptr + tok * stride_z_tok + pid_h * stride_z_h) : nullptr;
        InT* o_base = out_ptr + tok * stride_out_tok + pid_h * stride_out_h;

#pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
            const int m = m_base + r;
            if (m >= dim) break;
            const float x_val = to_f32(x_base[m * stride_x_m]);
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                s_reg[r][i] = fmaf(s_reg[r][i], dA, b_f[i] * x_val);
                acc = fmaf(s_reg[r][i], c_f[i], acc);
                if (round_state_between_steps) {
                    s_reg[r][i] = to_f32(from_f32<StateT>(s_reg[r][i]));
                }
            }
            acc = group_reduce_sum<GROUP_THREADS>(acc);
            if (lane == 0) {
                if (D_ptr != nullptr) acc = fmaf(x_val, D_vals[r], acc);
                if (z_base != nullptr) acc *= fast_silu(to_f32(z_base[m * stride_z_m]));
                o_base[m * stride_out_m] = from_f32<InT>(acc);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
        const int m = m_base + r;
        if (m < dim) {
            VecIO<StateT, VEC>::store(s_head + m * stride_state_m + n_off, s_reg[r]);
        }
    }
}

// ── General fallback kernel (any dstate, any strides, TIE_HDIM or non-TIE_HDIM) ──

template <typename StateT, typename InT>
__global__ void mamba2_ssd_decode_generic_kernel(
    StateT* __restrict__ state_ptr,
    const InT* __restrict__ x_ptr,
    const void* __restrict__ dt_ptr,
    const void* __restrict__ A_ptr,
    const InT* __restrict__ B_ptr,
    const InT* __restrict__ C_ptr,
    const void* __restrict__ D_ptr,
    const InT* __restrict__ z_ptr,
    const void* __restrict__ dt_bias_ptr,
    const void* __restrict__ state_batch_indices_ptr,
    InT* __restrict__ out_ptr,
    int batch,
    int steps,
    int nheads,
    int dim,
    int dstate,
    int nheads_ngroups_ratio,
    int64_t stride_state_b,
    int64_t stride_state_h,
    int64_t stride_state_m,
    int64_t stride_state_n,
    int64_t stride_x_tok,
    int64_t stride_x_h,
    int64_t stride_x_m,
    int64_t stride_dt_tok,
    int64_t stride_dt_h,
    int64_t stride_dt_m,
    int64_t stride_A_h,
    int64_t stride_A_m,
    int64_t stride_A_n,
    int64_t stride_B_tok,
    int64_t stride_B_g,
    int64_t stride_B_n,
    int64_t stride_C_tok,
    int64_t stride_C_g,
    int64_t stride_C_n,
    int64_t stride_D_h,
    int64_t stride_D_m,
    int64_t stride_z_tok,
    int64_t stride_z_h,
    int64_t stride_z_m,
    int64_t stride_dt_bias_h,
    int64_t stride_dt_bias_m,
    int64_t stride_out_tok,
    int64_t stride_out_h,
    int64_t stride_out_m,
    int dt_tag,
    int A_tag,
    int D_tag,
    int dt_bias_tag,
    bool idx_is_i64,
    bool dt_softplus) {
    // 1 warp per (b, h, m) row; loops over dstate in strides of 32.
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * (blockDim.x / 32) + warp_id;
    const int pid_b = blockIdx.y;
    const int pid_h = blockIdx.z;
    if (m >= dim) return;

    const int64_t state_b = load_batch_idx(state_batch_indices_ptr, pid_b, idx_is_i64);
    const int tok0 = pid_b * steps;

    if (state_b < 0) {
        if (lane == 0) {
            for (int t = 0; t < steps; ++t) {
                const int tok = tok0 + t;
                out_ptr[tok * stride_out_tok + pid_h * stride_out_h + m * stride_out_m] =
                    from_f32<InT>(0.0f);
            }
        }
        return;
    }

    const int g = pid_h / nheads_ngroups_ratio;
    StateT* s_row =
        state_ptr + state_b * stride_state_b + pid_h * stride_state_h + m * stride_state_m;
    const float D_val = (D_ptr != nullptr)
                            ? load_tagged(D_ptr, pid_h * stride_D_h + m * stride_D_m, D_tag)
                            : 0.0f;
    const float dt_bias_val =
        (dt_bias_ptr != nullptr)
            ? load_tagged(dt_bias_ptr, pid_h * stride_dt_bias_h + m * stride_dt_bias_m, dt_bias_tag)
            : 0.0f;

    for (int t = 0; t < steps; ++t) {
        const int tok = tok0 + t;
        const float x_val = to_f32(x_ptr[tok * stride_x_tok + pid_h * stride_x_h + m * stride_x_m]);
        float dt_val =
            load_tagged(dt_ptr, tok * stride_dt_tok + pid_h * stride_dt_h + m * stride_dt_m, dt_tag);
        if (dt_bias_ptr != nullptr) dt_val += dt_bias_val;
        if (dt_softplus) dt_val = fast_softplus(dt_val);

        float acc = 0.0f;
        for (int n = lane; n < dstate; n += 32) {
            const float A_val = load_tagged(
                A_ptr, pid_h * stride_A_h + m * stride_A_m + n * stride_A_n, A_tag);
            const float dA = __expf(A_val * dt_val);
            const float b_val =
                to_f32(B_ptr[tok * stride_B_tok + g * stride_B_g + n * stride_B_n]);
            const float c_val =
                to_f32(C_ptr[tok * stride_C_tok + g * stride_C_g + n * stride_C_n]);
            float s = to_f32(s_row[n * stride_state_n]);
            s = fmaf(s, dA, (b_val * dt_val) * x_val);
            s_row[n * stride_state_n] = from_f32<StateT>(s);
            acc = fmaf(s, c_val, acc);
        }
        acc = group_reduce_sum<32>(acc);
        if (lane == 0) {
            if (D_ptr != nullptr) acc = fmaf(x_val, D_val, acc);
            if (z_ptr != nullptr) {
                const float z_val =
                    to_f32(z_ptr[tok * stride_z_tok + pid_h * stride_z_h + m * stride_z_m]);
                acc *= fast_silu(z_val);
            }
            out_ptr[tok * stride_out_tok + pid_h * stride_out_h + m * stride_out_m] =
                from_f32<InT>(acc);
        }
    }
}

// ── Typed dispatcher ──────────────────────────────────────────────────────────

inline bool is_aligned(const void* ptr, size_t align_bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align_bytes - 1)) == 0;
}

template <typename StateT, typename InT>
void dispatch_typed(
    const at::Tensor& state,
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const c10::optional<at::Tensor>& D,
    const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& dt_bias,
    const c10::optional<at::Tensor>& state_batch_indices,
    at::Tensor& out,
    int batch,
    int steps,
    bool dt_softplus,
    bool round_state_between_steps,
    cudaStream_t stream) {
    const int nheads = static_cast<int>(state.size(1));
    const int dim = static_cast<int>(state.size(2));
    const int dstate = static_cast<int>(state.size(3));
    const int ngroups = static_cast<int>(B.size(1));
    const int ratio = nheads / ngroups;

    const int dt_tag = scalar_tag(dt.scalar_type());
    const int A_tag = scalar_tag(A.scalar_type());
    const int D_tag = D.has_value() ? scalar_tag(D->scalar_type()) : TAG_F32;
    const int dt_bias_tag = dt_bias.has_value() ? scalar_tag(dt_bias->scalar_type()) : TAG_F32;
    const bool idx_is_i64 =
        state_batch_indices.has_value() && state_batch_indices->scalar_type() == at::kLong;

    auto* s_ptr = reinterpret_cast<StateT*>(state.data_ptr());
    const auto* x_ptr = reinterpret_cast<const InT*>(x.data_ptr());
    const void* dt_ptr = dt.data_ptr();
    const void* A_ptr = A.data_ptr();
    const auto* B_ptr = reinterpret_cast<const InT*>(B.data_ptr());
    const auto* C_ptr = reinterpret_cast<const InT*>(C.data_ptr());
    const void* D_ptr = D.has_value() ? D->data_ptr() : nullptr;
    const auto* z_ptr = z.has_value() ? reinterpret_cast<const InT*>(z->data_ptr()) : nullptr;
    const void* dt_bias_ptr = dt_bias.has_value() ? dt_bias->data_ptr() : nullptr;
    const void* idx_ptr =
        state_batch_indices.has_value() ? state_batch_indices->data_ptr() : nullptr;
    auto* o_ptr = reinterpret_cast<InT*>(out.data_ptr());

    const int64_t ss_b = state.stride(0), ss_h = state.stride(1), ss_m = state.stride(2),
                  ss_n = state.stride(3);
    const int64_t sx_t = x.stride(0), sx_h = x.stride(1), sx_m = x.stride(2);
    const int64_t sdt_t = dt.stride(0), sdt_h = dt.stride(1), sdt_m = dt.stride(2);
    const int64_t sA_h = A.stride(0), sA_m = A.stride(1), sA_n = A.stride(2);
    const int64_t sB_t = B.stride(0), sB_g = B.stride(1), sB_n = B.stride(2);
    const int64_t sC_t = C.stride(0), sC_g = C.stride(1), sC_n = C.stride(2);
    const int64_t sD_h = D.has_value() ? D->stride(0) : 0;
    const int64_t sD_m = D.has_value() ? D->stride(1) : 0;
    const int64_t sz_t = z.has_value() ? z->stride(0) : 0;
    const int64_t sz_h = z.has_value() ? z->stride(1) : 0;
    const int64_t sz_m = z.has_value() ? z->stride(2) : 0;
    const int64_t sdb_h = dt_bias.has_value() ? dt_bias->stride(0) : 0;
    const int64_t sdb_m = dt_bias.has_value() ? dt_bias->stride(1) : 0;
    const int64_t so_t = out.stride(0), so_h = out.stride(1), so_m = out.stride(2);

    const bool tie_hdim =
        (sA_m == 0 && sA_n == 0 && sdt_m == 0 && (!dt_bias.has_value() || sdb_m == 0));

    auto launch_vec = [&]<int GRP, int VEC, int GPB, int RPG>() {
        constexpr int ROWS_PER_BLK = GPB * RPG;
        constexpr int THREADS = GRP * GPB;
        const dim3 grid((dim + ROWS_PER_BLK - 1) / ROWS_PER_BLK, batch, nheads);
        mamba2_ssd_decode_vec_kernel<StateT, InT, GRP, VEC, GPB, RPG>
            <<<grid, THREADS, 0, stream>>>(
                s_ptr, x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, dt_bias_ptr, idx_ptr,
                o_ptr, batch, steps, nheads, dim, ratio, ss_b, ss_h, ss_m, sx_t, sx_h, sx_m,
                sdt_t, sdt_h, sA_h, sB_t, sB_g, sC_t, sC_g, sD_h, sD_m, sz_t, sz_h, sz_m, sdb_h,
                so_t, so_h, so_m, dt_tag, A_tag, D_tag, dt_bias_tag, idx_is_i64, dt_softplus,
                round_state_between_steps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    auto can_vec = [&](int vec_elems) -> bool {
        if (!tie_hdim || ss_n != 1 || sB_n != 1 || sC_n != 1) return false;
        const size_t s_align = static_cast<size_t>(vec_elems) * sizeof(StateT);
        const size_t in_align = static_cast<size_t>(vec_elems) * sizeof(InT);
        return is_aligned(s_ptr, s_align) && is_aligned(B_ptr, in_align) &&
               is_aligned(C_ptr, in_align) && ((ss_b * sizeof(StateT)) % s_align == 0) &&
               ((ss_h * sizeof(StateT)) % s_align == 0) &&
               ((ss_m * sizeof(StateT)) % s_align == 0) && ((sB_t * sizeof(InT)) % in_align == 0) &&
               ((sB_g * sizeof(InT)) % in_align == 0) && ((sC_t * sizeof(InT)) % in_align == 0) &&
               ((sC_g * sizeof(InT)) % in_align == 0);
    };

    if constexpr (!std::is_same_v<StateT, float> && !std::is_same_v<InT, float>) {
        // 16-bit state + 16-bit activations (bf16/fp16): primary Nemotron-3 / Mamba-2 path.
        if (dstate == 128 && can_vec(8)) {
            if (batch <= 2 && steps == 1) {
                // 8 rows/blk (128 threads = 8 half-warps) -> 8*128 = 1024 blocks at M=1!
                launch_vec.template operator()<16, 8, 8, 1>();
            } else {
                // 16 rows/blk (128 threads, 2 rows/half-warp) -> reuses B, C in registers!
                launch_vec.template operator()<16, 8, 8, 2>();
            }
            return;
        }
        if (dstate == 64 && can_vec(4)) {
            launch_vec.template operator()<16, 4, 8, 2>();
            return;
        }
        if (dstate == 256 && can_vec(8)) {
            launch_vec.template operator()<32, 8, 4, 2>();
            return;
        }
    } else if constexpr (std::is_same_v<StateT, float> && std::is_same_v<InT, float>) {
        if (dstate == 128 && can_vec(4)) {
            if (batch <= 2 && steps == 1) {
                launch_vec.template operator()<32, 4, 4, 1>();
            } else {
                launch_vec.template operator()<32, 4, 4, 2>();
            }
            return;
        }
        if (dstate == 64 && can_vec(4)) {
            launch_vec.template operator()<16, 4, 8, 2>();
            return;
        }
    } else if constexpr (std::is_same_v<StateT, float> && !std::is_same_v<InT, float>) {
        // fp32 state + bf16/fp16 activations: very common when state slab is fp32!
        if (dstate == 128 && can_vec(4)) {
            if (batch <= 2 && steps == 1) {
                launch_vec.template operator()<32, 4, 4, 1>();
            } else {
                launch_vec.template operator()<32, 4, 4, 2>();
            }
            return;
        }
        if (dstate == 64 && can_vec(4)) {
            launch_vec.template operator()<16, 4, 8, 2>();
            return;
        }
    }

    // Generic fallback for any other dstate / alignment / non-TIE_HDIM.
    constexpr int WARPS_PER_BLK = 4;
    const dim3 grid((dim + WARPS_PER_BLK - 1) / WARPS_PER_BLK, batch, nheads);
    mamba2_ssd_decode_generic_kernel<StateT, InT><<<grid, WARPS_PER_BLK * 32, 0, stream>>>(
        s_ptr, x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, dt_bias_ptr, idx_ptr, o_ptr,
        batch, steps, nheads, dim, dstate, ratio, ss_b, ss_h, ss_m, ss_n, sx_t, sx_h, sx_m, sdt_t,
        sdt_h, sdt_m, sA_h, sA_m, sA_n, sB_t, sB_g, sB_n, sC_t, sC_g, sC_n, sD_h, sD_m, sz_t, sz_h,
        sz_m, sdb_h, sdb_m, so_t, so_h, so_m, dt_tag, A_tag, D_tag, dt_bias_tag, idx_is_i64,
        dt_softplus);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_mamba2_ssd_update(
    at::Tensor state,
    at::Tensor x,
    at::Tensor dt,
    at::Tensor A,
    at::Tensor B,
    at::Tensor C,
    c10::optional<at::Tensor> D,
    c10::optional<at::Tensor> z,
    c10::optional<at::Tensor> dt_bias,
    c10::optional<at::Tensor> state_batch_indices,
    bool dt_softplus,
    int64_t steps,
    bool round_state_between_steps,
    at::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    TORCH_CHECK(state.is_cuda() && x.is_cuda() && out.is_cuda(),
                "mamba2_ssd_decode requires CUDA tensors");
    TORCH_CHECK(state.dim() == 4, "state must be 4D (slab, nheads, headdim, dstate)");
    TORCH_CHECK(x.dim() == 3 && out.dim() == 3, "x and out must be 3D (B*T, nheads, headdim)");
    TORCH_CHECK(dt.dim() == 3, "dt must be 3D (B*T, nheads, headdim)");
    TORCH_CHECK(A.dim() == 3, "A must be 3D (nheads, headdim, dstate)");
    TORCH_CHECK(B.dim() == 3 && C.dim() == 3, "B and C must be 3D (B*T, ngroups, dstate)");
    TORCH_CHECK(steps >= 1, "steps must be >= 1");
    const int64_t total_tok = x.size(0);
    TORCH_CHECK(total_tok % steps == 0, "x.size(0) must be divisible by steps");
    const int batch = static_cast<int>(total_tok / steps);
    if (batch == 0) return;

    TORCH_CHECK(x.scalar_type() == B.scalar_type() && x.scalar_type() == C.scalar_type() &&
                    x.scalar_type() == out.scalar_type(),
                "x, B, C, and out must share the same dtype");
    if (z.has_value()) {
        TORCH_CHECK(z->scalar_type() == x.scalar_type(), "z must match x dtype");
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    const at::ScalarType st = state.scalar_type();
    const at::ScalarType xt = x.scalar_type();

    if (st == at::kBFloat16 && xt == at::kBFloat16) {
        dispatch_typed<__nv_bfloat16, __nv_bfloat16>(
            state, x, dt, A, B, C, D, z, dt_bias, state_batch_indices, out, batch,
            static_cast<int>(steps), dt_softplus, round_state_between_steps, stream);
    } else if (st == at::kHalf && xt == at::kHalf) {
        dispatch_typed<__half, __half>(
            state, x, dt, A, B, C, D, z, dt_bias, state_batch_indices, out, batch,
            static_cast<int>(steps), dt_softplus, round_state_between_steps, stream);
    } else if (st == at::kFloat && xt == at::kBFloat16) {
        dispatch_typed<float, __nv_bfloat16>(
            state, x, dt, A, B, C, D, z, dt_bias, state_batch_indices, out, batch,
            static_cast<int>(steps), dt_softplus, round_state_between_steps, stream);
    } else if (st == at::kFloat && xt == at::kHalf) {
        dispatch_typed<float, __half>(
            state, x, dt, A, B, C, D, z, dt_bias, state_batch_indices, out, batch,
            static_cast<int>(steps), dt_softplus, round_state_between_steps, stream);
    } else if (st == at::kFloat && xt == at::kFloat) {
        dispatch_typed<float, float>(
            state, x, dt, A, B, C, D, z, dt_bias, state_batch_indices, out, batch,
            static_cast<int>(steps), dt_softplus, round_state_between_steps, stream);
    } else {
        TORCH_CHECK(false, "mamba2_ssd_decode unsupported (state, x) dtype pair: (", st, ", ", xt,
                    ")");
    }
}

void mamba2_ssd_decode(
    at::Tensor state,
    at::Tensor x,
    at::Tensor dt,
    at::Tensor A,
    at::Tensor B,
    at::Tensor C,
    c10::optional<at::Tensor> D,
    c10::optional<at::Tensor> z,
    c10::optional<at::Tensor> dt_bias,
    c10::optional<at::Tensor> state_batch_indices,
    bool dt_softplus,
    at::Tensor out) {
    run_mamba2_ssd_update(
        std::move(state), std::move(x), std::move(dt), std::move(A), std::move(B), std::move(C),
        std::move(D), std::move(z), std::move(dt_bias), std::move(state_batch_indices),
        dt_softplus, /*steps=*/1, /*round_state_between_steps=*/false, std::move(out));
}

void mamba2_ssd_verify_scan(
    at::Tensor state,
    at::Tensor x,
    at::Tensor dt,
    at::Tensor A,
    at::Tensor B,
    at::Tensor C,
    c10::optional<at::Tensor> D,
    c10::optional<at::Tensor> z,
    c10::optional<at::Tensor> dt_bias,
    c10::optional<at::Tensor> state_batch_indices,
    bool dt_softplus,
    int64_t steps,
    bool round_state_between_steps,
    at::Tensor out) {
    run_mamba2_ssd_update(
        std::move(state), std::move(x), std::move(dt), std::move(A), std::move(B), std::move(C),
        std::move(D), std::move(z), std::move(dt_bias), std::move(state_batch_indices),
        dt_softplus, steps, round_state_between_steps, std::move(out));
}

}  // namespace
}  // namespace arbi_kernels::mamba2

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "mamba2_ssd_decode("
        "Tensor(a!) state, Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, "
        "Tensor? D, Tensor? z, Tensor? dt_bias, Tensor? state_batch_indices, "
        "bool dt_softplus, Tensor(b!) out) -> ()");

    m.def(
        "mamba2_ssd_verify_scan("
        "Tensor(a!) state, Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, "
        "Tensor? D, Tensor? z, Tensor? dt_bias, Tensor? state_batch_indices, "
        "bool dt_softplus, int steps, bool round_state_between_steps, Tensor(b!) out) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("mamba2_ssd_decode", &arbi_kernels::mamba2::mamba2_ssd_decode);
    m.impl("mamba2_ssd_verify_scan", &arbi_kernels::mamba2::mamba2_ssd_verify_scan);
}
