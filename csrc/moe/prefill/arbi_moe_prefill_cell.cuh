// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Self-contained umbrella header for sharded ARBI grouped-MoE INT8 prefill cells
// (`arbi_moe_prefill_r{6..10}.cu`) and the host hub (`arbi_moe_prefill_dispatch.cu`).
// Excludes dense ladders, LoRA, GGUF launchers, and microbench code for fast builds.
#pragma once

#if !defined(EXL3_I8_TU_CELL) && !defined(EXL3_I8_TU_HALF_CELL) && !defined(EXL3_I8_TU_ARBI_CELL)
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "common/had128.cuh"
#include "moe/prefill/arbi_i8_tu.cuh"
#include "moe/prefill/arbi_i8_constants.cuh"
#include "moe/prefill/arbi_i8_grid_tables.cuh"
#include "moe/prefill/arbi_i8_decode.cuh"
#include "moe/prefill/arbi_i8_unpack.cuh"
#include "moe/prefill/arbi_i8_mma.cuh"
#include "moe/prefill/arbi_i8_outc.cuh"
#include "moe/prefill/arbi_i8_mainloop.cuh"

#define EXL3_I8_DISPATCH_CAT2(a, b) a##b
#define EXL3_I8_DISPATCH_CAT(a, b) EXL3_I8_DISPATCH_CAT2(a, b)

#if defined(EXL3_I8_TU_CELL)
extern EXL3_I8_TU_LINK std::vector<int64_t> g_probe;
#else
EXL3_I8_TU_LINK std::vector<int64_t> g_probe;
#endif

static int exl3_max_dyn_smem() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        AT_CUDA_CHECK(cudaGetDevice(&dev));
        AT_CUDA_CHECK(
            cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    }
    return cached;
}

static int exl3_sm_count() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        AT_CUDA_CHECK(cudaGetDevice(&dev));
        AT_CUDA_CHECK(cudaDeviceGetAttribute(&cached, cudaDevAttrMultiProcessorCount, dev));
    }
    return cached;
}

static inline int arbi_i8_group_width(int shape_id) {
    switch (shape_id) {
        case 98:
        case 94:
        case 85:
        case 83:
        case 118:
        case 111:
            return 128;
        default:
            return 0;
    }
}

#include "moe/prefill/arbi_i8_moe_launch.cuh"
