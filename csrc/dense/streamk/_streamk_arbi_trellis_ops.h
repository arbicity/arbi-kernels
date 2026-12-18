// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// The trellis ops the streamk arbi extension's other translation units define (streamk_arbi_trellis_prefill.cu,
// streamk_arbi_trellis_decode.cu), declared for the registrations in streamk_arbi_ops.cu.
#pragma once

#include <ATen/ATen.h>

#include <stdint.h>

namespace arbi::streamk {

void streamk_arbi_trellis_dequant(
    at::Tensor w_main, at::Tensor out_i8, int64_t r_bits, int64_t codebook_id);
void streamk_arbi_dense_trellis_zerodrain(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, int64_t stages, bool dual_had, int64_t codebook_id);
void streamk_arbi_dense_trellis_gemv_m1(
    at::Tensor X, at::Tensor w_main, at::Tensor w_scale, at::Tensor C, int64_t r_bits, int64_t codebook_id);
void streamk_arbi_dense_trellis_decode_i8_tc(
    at::Tensor X, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done, at::Tensor C,
    int64_t r_bits, int64_t ctas_per_sm, bool dual_had, int64_t codebook_id, bool ordered);
void streamk_arbi_dense_trellis_decode_prepped(
    at::Tensor A, at::Tensor a_scale, at::Tensor w_main, at::Tensor w_scale,
    at::Tensor partials_f32, at::Tensor tile_done, at::Tensor C,
    int64_t r_bits, int64_t body, bool dual_had, int64_t codebook_id);
void streamk_arbi_moe_trellis_gemv(
    at::Tensor X, at::Tensor src_idx, at::Tensor expert_ids,
    at::Tensor w_main, at::Tensor w_scale, at::Tensor C, int64_t r_bits, int64_t codebook_id);
void streamk_arbi_prep_exact_bf16(
    int64_t kind, at::Tensor x, at::Tensor y, at::Tensor weight, double eps, at::Tensor out);
void streamk_arbi_prep_group_int8(
    int64_t kind, at::Tensor x, at::Tensor y, at::Tensor weight, double eps, at::Tensor a_out, at::Tensor s_out);
void streamk_arbi_dense_trellis_exact_gemm(
    at::Tensor A, at::Tensor w_main, at::Tensor w_scale, at::Tensor partials_f32, at::Tensor tile_done,
    at::Tensor C, int64_t r_bits, bool dual_had, int64_t codebook_id);

}  // namespace arbi::streamk
