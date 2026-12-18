// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// The int8-operand walks' k cut (`_skinny_gemm_mma_i8.cuh`, `_skinny_gemm_mma_i8_wf.cuh`): one rule,
// so every int8 walk sums a row in the same slices. Host code, torch-free.

#pragma once

#include <utility>

//: The k cut: slices of whole 128-point blocks, from the shape and the card alone (never the row
//: count). One slice when the bands alone put two CTAs on every SM; else enough slices to, no
//: deeper than 512 and rounded down to 128, 256 or 512 (the fp16 walk's first rule, `ag_mma_plan`).
//: Returns (kc, splits).
inline std::pair<int, int> ag_i8_plan(int size_k, int size_n, int n_sms, int force_splits)
{
    constexpr int kBlock = 128;
    const int blocks = size_k / kBlock;
    const int bands = size_n / kBlock;
    int kc;
    if (force_splits > 0) {
        const int sp = force_splits < blocks ? force_splits : blocks;
        kc = ((blocks + sp - 1) / sp) * kBlock;
    } else {
        const int sp = (2 * n_sms + bands - 1) / bands;
        if (sp <= 1) {
            kc = size_k;
        } else {
            const int want = (blocks + sp - 1) / sp;
            int b = 1;
            while (2 * b <= want && 2 * b * kBlock <= 512) b *= 2;
            kc = b * kBlock;
        }
    }
    if (kc > size_k) kc = size_k;
    return {kc, (size_k + kc - 1) / kc};
}
