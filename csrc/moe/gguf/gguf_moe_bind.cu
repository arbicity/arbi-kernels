// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// Grouped-MoE 1-wave Stream-K GEMM for the repacked GGUF formats: one launch runs every
// local expert's rows, laid out expert by expert (`expert_offsets`, on device), so the
// routed dispatch has a fixed shape and no host sync and can be captured into a graph.
//
// Each expert keeps its own planes where its linear bound them: the launch reads them
// through a [5, E] int64 pointer table (qweight, d, sub_scale, dmin, sub_min; 0 where
// the type has no such plane), the way the EXL3 grouped legs read their trellis.
// The K-slice runner is the dense skinny one (`streamk_gguf_run_transposed_k_slice_reg`):
// fp16 m16n8k16, whole units stored straight to C, cut units to a partial slot.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "moe/nvfp4/_streamk_drive.cuh"
#include "moe/gguf/_streamk_gguf_loader.cuh"
#include "moe/gguf/_streamk_moe_drive_reg.cuh"

namespace arbi::streamk {
namespace {

template <typename T>
__device__ __forceinline__ const T* expert_plane(const int64_t* __restrict__ ptrs, int plane, int num_experts, int e)
{
    return reinterpret_cast<const T*>(ptrs[static_cast<int64_t>(plane) * num_experts + e]);
}

template <int GGUF_TYPE, int TileM, int TileN, int NumWarps, int MinBlocks>
__global__ __launch_bounds__(NumWarps * 32, MinBlocks)
void streamk_gguf_moe_transposed_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ expert_offsets,
    const int64_t* __restrict__ ptrs,
    int num_experts,
    __nv_bfloat16* __restrict__ C,
    StreamkWorkspace ws,
    int N,
    int K)
{
    constexpr int TileK = 128;
    constexpr int kSmemStride = 136;
    constexpr int kNumThreads = NumWarps * 32;
    constexpr bool kHasOffset = gguf_detail::GgufTraits<GGUF_TYPE>::kHasOffset;
    constexpr int kRowsumGroupK = gguf_detail::GgufTraits<GGUF_TYPE>::kGroupK;
    constexpr int kRowsumStage = kHasOffset ? (128 / kRowsumGroupK) * TileM : 0;

    __shared__ __align__(16) __half sB[2 * TileM * kSmemStride];
    __shared__ __align__(16) float sRowsum[kHasOffset ? (2 * kRowsumStage) : 4];
    // The drive's startup reduction (34 int64) and, after it, the merge tree's slots + flag.
    __shared__ __align__(16) long long s_scratch_ll[34];
    int* const s_scratch = reinterpret_cast<int*>(s_scratch_ll);

    const int tid = static_cast<int>(threadIdx.x);

    streamk_moe_drive_reg<TileM, TileN, TileK>(
        expert_offsets, num_experts, N, K, ws, s_scratch,
        [&](const MoeUnit& unit, int k0, int k1, float* partial_dst) {
            const int mv = unit.m_end - unit.m_start;
            if (mv < TileM) {
                // A short unit after a full one: its unused rows must read as zero.
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    gguf_detail::zero_unused_b_rows_gguf<TileM, kHasOffset, kRowsumGroupK>(
                        sB + s * TileM * kSmemStride,
                        sRowsum + s * kRowsumStage,
                        mv,
                        tid,
                        kNumThreads);
                }
            }
            const int e = unit.expert_id;
            streamk_gguf_run_transposed_k_slice_reg<TileM, TileN, NumWarps, GGUF_TYPE, __nv_bfloat16>(
                X + static_cast<int64_t>(unit.tok_offset) * K, K, unit.m_start, mv,
                unit.n_start, unit.tok_count, N, K, k0, k1,
                expert_plane<uint32_t>(ptrs, 0, num_experts, e),
                expert_plane<__half>(ptrs, 1, num_experts, e),
                expert_plane<uint8_t>(ptrs, 2, num_experts, e),
                expert_plane<__half>(ptrs, 3, num_experts, e),
                expert_plane<uint8_t>(ptrs, 4, num_experts, e),
                sB, sRowsum,
                C + static_cast<int64_t>(unit.tok_offset) * N,
                partial_dst);
        },
        [&](const MoeUnit& unit, const int* s_x, int cnt) {
            gguf_detail::merge_partial_slots_to_bf16<TileM, TileN, kDefaultFanIn>(
                ws.partial_acc, ws.slot_elems, s_x, cnt,
                C + static_cast<int64_t>(unit.tok_offset) * N, unit.tok_count, N,
                unit.m_start, unit.n_start, tid, kNumThreads);
        });
}

template <int GGUF_TYPE>
void launch_moe_transposed_typed(
    const __nv_bfloat16* X,
    const int32_t* expert_offsets,
    const int64_t* ptrs,
    int num_experts,
    __nv_bfloat16* C,
    const StreamkWorkspace& ws,
    int N,
    int K,
    int tile_m,
    int tile_n,
    int grid_ctas,
    cudaStream_t stream)
{
    if (tile_m <= 8) {
        if (tile_n <= 32) {
            streamk_gguf_moe_transposed_kernel<GGUF_TYPE, 8, 32, 2, 4><<<grid_ctas, 64, 0, stream>>>(
                X, expert_offsets, ptrs, num_experts, C, ws, N, K);
        } else {
            streamk_gguf_moe_transposed_kernel<GGUF_TYPE, 8, 64, 4, 4><<<grid_ctas, 128, 0, stream>>>(
                X, expert_offsets, ptrs, num_experts, C, ws, N, K);
        }
    } else {
        if (tile_n <= 32) {
            streamk_gguf_moe_transposed_kernel<GGUF_TYPE, 16, 32, 2, 4><<<grid_ctas, 64, 0, stream>>>(
                X, expert_offsets, ptrs, num_experts, C, ws, N, K);
        } else {
            streamk_gguf_moe_transposed_kernel<GGUF_TYPE, 16, 64, 4, 3><<<grid_ctas, 128, 0, stream>>>(
                X, expert_offsets, ptrs, num_experts, C, ws, N, K);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void streamk_gguf_moe_transposed(
    at::Tensor X,
    at::Tensor expert_offsets,
    at::Tensor ptrs,
    at::Tensor C,
    at::Tensor partial_acc,
    at::Tensor tree_counters,
    at::Tensor tree_slots,
    int64_t ggml_type,
    int64_t tile_m,
    int64_t tile_n,
    int64_t grid_ctas)
{
    TORCH_CHECK(X.is_cuda() && C.is_cuda() && ptrs.is_cuda() && expert_offsets.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(X.scalar_type() == at::kBFloat16 && C.scalar_type() == at::kBFloat16, "X and C must be bfloat16");
    TORCH_CHECK(X.dim() == 2 && X.is_contiguous() && C.dim() == 2 && C.is_contiguous(), "X and C: contiguous 2D");
    TORCH_CHECK(X.size(0) == C.size(0), "X and C must have the same rows");
    TORCH_CHECK(ptrs.scalar_type() == at::kLong && ptrs.dim() == 2 && ptrs.size(0) == 5 && ptrs.is_contiguous(),
        "ptrs must be a contiguous [5, E] int64 pointer table");
    TORCH_CHECK(expert_offsets.scalar_type() == at::kInt && expert_offsets.numel() == ptrs.size(1) + 1,
        "expert_offsets must be [E + 1] int32");
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(C.size(1));
    const int E = static_cast<int>(ptrs.size(1));
    TORCH_CHECK(K % 128 == 0 && N % 16 == 0, "K must be multiple of 128 and N multiple of 16");
    if (X.size(0) == 0 || N == 0 || K == 0 || E == 0) return;

    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    StreamkWorkspace ws;
    ws.partial_acc = partial_acc.data_ptr<float>();
    ws.tree_counters = tree_counters.data_ptr<int32_t>();
    ws.tree_slots = tree_slots.numel() > 0 ? tree_slots.data_ptr<int32_t>() : nullptr;
    ws.max_ctas = static_cast<int>(partial_acc.size(0) / 2);
    ws.slot_elems = static_cast<int>(partial_acc.size(1));

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
    auto* c_ptr = reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>());
    const bool known = dispatch_gguf_type(static_cast<int>(ggml_type), [&](auto type_c) {
        launch_moe_transposed_typed<decltype(type_c)::value>(
            x_ptr, expert_offsets.data_ptr<int32_t>(), ptrs.data_ptr<int64_t>(), E, c_ptr, ws,
            N, K, static_cast<int>(tile_m), static_cast<int>(tile_n), static_cast<int>(grid_ctas), stream);
    });
    TORCH_CHECK(known, "Unsupported GGUF type id for moe_transposed: ", ggml_type);
}

}  // namespace
}  // namespace arbi::streamk

void gguf_moe_transposed_meta(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    int64_t, int64_t, int64_t, int64_t) {}

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m)
{
    m.def(
        "gguf_moe_transposed(Tensor X, Tensor expert_offsets, Tensor ptrs, Tensor(a!) C, "
        "Tensor(b!) partial_acc, Tensor(c!) tree_counters, Tensor(d!) tree_slots, "
        "int ggml_type, int tile_m, int tile_n, int grid_ctas) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m)
{
    m.impl("gguf_moe_transposed", &arbi::streamk::streamk_gguf_moe_transposed);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m)
{
    m.impl("gguf_moe_transposed", &gguf_moe_transposed_meta);
}
