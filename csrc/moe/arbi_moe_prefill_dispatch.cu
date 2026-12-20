// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Host hub and PyTorch op registration for `arbi_moe_prefill`
// (WeightFormat-parameterized grouped INT8 routed-MoE prefill engine).

#define EXL3_I8_TU_HUB 1
#define EXL3_I8_SERVED_ONLY 1
#define EXL3_I8_SV_ARBI_R6 1
#define EXL3_I8_SV_ARBI_R7 1
#define EXL3_I8_SV_ARBI_R8 1
#define EXL3_I8_SV_ARBI_R9 1
#define EXL3_I8_SV_ARBI_R10 1
#define EXL3_I8_SV_W1 1
#define EXL3_I8_SV_W2 1
#define EXL3_I8_SV_W3 1
#define EXL3_I8_SV_W4 1
#define EXL3_I8_SV_W5 1
#define EXL3_I8_SV_W6 1
#define EXL3_I8_SV_W7 1
#define EXL3_I8_SV_W8 1
#define EXL3_I8_SV_H3 1
#define EXL3_I8_SV_H5 1
#define EXL3_I8_SV_H7 1

#include "moe/prefill/arbi_moe_prefill_cell.cuh"

namespace arbi_kernels::moe {
namespace {

void arbi_moe_prefill(at::TensorList A, at::TensorList a_scale, at::TensorList C,
                      at::TensorList B_ptrs, at::TensorList svh_ptrs, at::Tensor tile_expert,
                      at::Tensor tile_row0, int64_t tile_m, int64_t M, int64_t K, int64_t N,
                      int64_t rate, int64_t cb, double w_scale, int64_t shape_id, int64_t nt_full,
                      bool split, int64_t walk) {
    const int n_proj = static_cast<int>(A.size());
    TORCH_CHECK(n_proj >= 1 && n_proj <= EXL3_I8_MOE_MAX_PROJ,
                "arbi_moe_prefill: expected 1..2 projections, got ", n_proj);
    TORCH_CHECK(static_cast<int>(a_scale.size()) == n_proj &&
                    static_cast<int>(C.size()) == n_proj &&
                    static_cast<int>(B_ptrs.size()) == n_proj &&
                    static_cast<int>(svh_ptrs.size()) == n_proj,
                "arbi_moe_prefill: projection lists must have equal length");
    TORCH_CHECK(cb == EXL3_I8_CB_ARBI_W20TB || cb == EXL3_I8_CB_MCG || cb == EXL3_I8_CB_MUL1,
                "arbi_moe_prefill: expected cb in {1 (mcg), 2 (mul1), ", EXL3_I8_CB_ARBI_W20TB,
                " (w20lloyd-tb)}, got ", cb);
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0,
                "arbi_moe_prefill: K and N must be multiples of 128; got K=", K, " N=", N);
    TORCH_CHECK(tile_expert.scalar_type() == at::kInt && tile_row0.scalar_type() == at::kInt &&
                    tile_expert.is_contiguous() && tile_row0.is_contiguous() &&
                    tile_expert.numel() == tile_row0.numel(),
                "arbi_moe_prefill: tile_expert and tile_row0 must be matching contiguous int32");

    const int n_experts = static_cast<int>(B_ptrs[0].numel());
    const int mt_max = static_cast<int>(tile_expert.numel());

    I8MoeSeg seg{};
    seg.tile_expert = tile_expert.data_ptr<int>();
    seg.tile_row0 = tile_row0.data_ptr<int>();
    seg.n_experts = n_experts;
    seg.mt_max = mt_max;
    seg.a_lo = split ? static_cast<size_t>(M) * static_cast<size_t>(K) : 0;
    seg.walk = static_cast<int>(walk);

    for (int z = 0; z < n_proj; ++z) {
        TORCH_CHECK(A[z].scalar_type() == at::kChar && A[z].is_contiguous() &&
                        A[z].numel() >= static_cast<int64_t>(split ? 2 : 1) * M * K,
                    "arbi_moe_prefill: A[", z, "] must be contiguous int8 fragments");
        TORCH_CHECK(a_scale[z].scalar_type() == at::kFloat && a_scale[z].is_contiguous() &&
                        a_scale[z].dim() == 2 && a_scale[z].size(0) == K / 128 &&
                        a_scale[z].size(1) == M,
                    "arbi_moe_prefill: a_scale[", z, "] must be [K/128, M] float32");
        TORCH_CHECK(C[z].scalar_type() == at::kHalf && C[z].is_contiguous() && C[z].dim() == 2 &&
                        C[z].size(0) >= M && C[z].size(1) == N,
                    "arbi_moe_prefill: C[", z, "] must be contiguous fp16 [>=M, N]");
        TORCH_CHECK(B_ptrs[z].scalar_type() == at::kLong &&
                        svh_ptrs[z].scalar_type() == at::kLong &&
                        B_ptrs[z].numel() == n_experts && svh_ptrs[z].numel() == n_experts,
                    "arbi_moe_prefill: B_ptrs / svh_ptrs must be int64 tables of length n_experts");
        seg.A[z] = reinterpret_cast<const int8_t*>(A[z].data_ptr());
        seg.a_scale[z] = a_scale[z].data_ptr<float>();
        seg.C[z] = OutC{C[z].data_ptr(), OUTC_F16};
        seg.B_ptrs[z] = B_ptrs[z].data_ptr<int64_t>();
        seg.svh_ptrs[z] = svh_ptrs[z].data_ptr<int64_t>();
    }
    if (mt_max == 0) return;

    const at::cuda::OptionalCUDAGuard guard(A[0].device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    arbi_i8_moe_dispatch(static_cast<int>(shape_id), static_cast<int>(rate), static_cast<int>(cb),
                         /*probe=*/false, seg, n_proj, static_cast<int>(tile_m),
                         static_cast<int>(M), static_cast<int>(K), static_cast<int>(N),
                         static_cast<int>(N), static_cast<int>(nt_full),
                         static_cast<float>(w_scale), static_cast<int>(M), stream,
                         /*one=*/nullptr);
    AT_CUDA_CHECK(cudaGetLastError());
}

void arbi_moe_prefill_meta(at::TensorList, at::TensorList, at::TensorList, at::TensorList,
                           at::TensorList, at::Tensor, at::Tensor, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, double, int64_t, int64_t, bool, int64_t) {}

}  // namespace
}  // namespace arbi_kernels::moe

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "arbi_moe_prefill(Tensor[] A, Tensor[] a_scale, Tensor(a!)[] C, Tensor[] B_ptrs, "
        "Tensor[] svh_ptrs, Tensor tile_expert, Tensor tile_row0, int tile_m, int M, int K, "
        "int N, int rate, int cb, float w_scale, int shape_id, int nt_full, bool split=False, "
        "int walk=-1) -> ()");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("arbi_moe_prefill", &arbi_kernels::moe::arbi_moe_prefill);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("arbi_moe_prefill", &arbi_kernels::moe::arbi_moe_prefill_meta);
}
