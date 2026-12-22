// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Routed-MoE INT8 prefill activation prep and combine ops (`moe_layout`, `moe_prep_in`,
// `moe_prep_dn`, `moe_combine`) registered under `torch.ops.arbi_kernels.*`.

#include "moe/prefill/a_prep_core.cuh"

namespace arbi_kernels::moe_prep {
using namespace arbi_serve_exl3_a_prep;
#include "moe/prefill/exl3_moe_prep.cuh"

void moe_layout_meta(const at::Tensor&, int64_t, at::IntArrayRef, at::IntArrayRef, at::IntArrayRef,
                     const at::Tensor&, const at::Tensor&, const at::Tensor&, bool) {}
void moe_prep_in_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::TensorList,
                      at::TensorList, at::TensorList, const at::Tensor&, bool, bool) {}
void moe_prep_dn_meta(const c10::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&, bool, int64_t,
                      double, double, bool) {}
void moe_combine_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&) {}
std::vector<at::Tensor> moe_dense_prep_meta(const at::Tensor& x, const at::Tensor& suh,
                                            int64_t tile, bool split) {
    const int64_t rows = x.size(0);
    const int64_t size_k = suh.numel();
    const int64_t p_pad = (rows + tile - 1) / tile * tile;
    const auto dev = x.device();
    auto a = at::empty({(split ? 2 : 1) * p_pad * size_k},
                       at::TensorOptions().dtype(at::kChar).device(dev));
    auto scale = at::empty({size_k / 128, p_pad},
                           at::TensorOptions().dtype(at::kFloat).device(dev));
    auto row_range = at::empty({p_pad}, at::TensorOptions().dtype(at::kFloat).device(dev));
    return {a, scale, row_range};
}
}  // namespace arbi_kernels::moe_prep

TORCH_LIBRARY_FRAGMENT(arbi_kernels, m) {
    m.def(
        "moe_layout(Tensor indices, int n_experts, int[] class_tile, int[] class_max, "
        "int[] class_mt, Tensor(a!) tile_expert, Tensor(b!) tile_row0, "
        "Tensor(c!) slot_pos, bool split_tails=False) -> ()");
    m.def(
        "moe_prep_in(Tensor x, Tensor indices, Tensor slot_pos, Tensor[] suh_ptrs, "
        "Tensor(a!)[] out, Tensor(b!)[] scale, Tensor(c!) row_range, bool split=False, "
        "bool identity_suh=False) -> ()");
    m.def(
        "moe_prep_dn(Tensor? gate, Tensor up, Tensor indices, Tensor weights, "
        "Tensor slot_pos, Tensor suh_ptrs, Tensor(a!) out, Tensor(b!) scale, "
        "Tensor row_range, Tensor(c!) row_range_out, bool split=False, int act=-1, "
        "float act_p0=0.0, float act_p1=0.0, bool identity_suh=False) -> ()");
    m.def(
        "moe_combine(Tensor y, Tensor slot_pos, Tensor row_range, Tensor(a!) out, "
        "Tensor? shared=None, Tensor? residual=None) -> ()");
    m.def("moe_dense_prep(Tensor x, Tensor suh, int tile, bool split=False) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(arbi_kernels, CUDA, m) {
    m.impl("moe_layout", &arbi_kernels::moe_prep::moe_layout);
    m.impl("moe_prep_in", &arbi_kernels::moe_prep::moe_prep_in);
    m.impl("moe_prep_dn", &arbi_kernels::moe_prep::moe_prep_dn);
    m.impl("moe_combine", &arbi_kernels::moe_prep::moe_combine);
    m.impl("moe_dense_prep", &arbi_kernels::moe_prep::moe_dense_prep);
}

TORCH_LIBRARY_IMPL(arbi_kernels, Meta, m) {
    m.impl("moe_layout", &arbi_kernels::moe_prep::moe_layout_meta);
    m.impl("moe_prep_in", &arbi_kernels::moe_prep::moe_prep_in_meta);
    m.impl("moe_prep_dn", &arbi_kernels::moe_prep::moe_prep_dn_meta);
    m.impl("moe_combine", &arbi_kernels::moe_prep::moe_combine_meta);
    m.impl("moe_dense_prep", &arbi_kernels::moe_prep::moe_dense_prep_meta);
}
