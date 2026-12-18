// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Programmatic dependent launch (PDL) for arbi-serve's kernels: one device
// entry and one host launch, so a kernel that is launched early always waits.
//
// A kernel launched through `arbi_pdl::launch` on an sm_90+ build may start
// while the kernel before it on the stream is still draining. It must call
// `arbi_pdl_enter()` before it reads anything an earlier kernel wrote and
// before it writes any global memory; only parameter and index arithmetic,
// constant-weight loads and shared-memory work may precede it. Below sm_90
// both halves compile away and the launch is the plain stream-ordered one.

#pragma once

//: A unit that carries no torch (the int8 GEMM's cells, ``arbi_i8_tu.cuh``) defines
//: ``ARBI_PDL_TORCH_FREE`` and its own ``C10_CUDA_CHECK``.
#ifndef ARBI_PDL_TORCH_FREE
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda_runtime.h>

#include <utility>

//: Wait for the previous kernel's completion and memory flush, then let the
//: next PDL kernel's CTAs launch. A no-op when this launch was not programmatic.
__device__ __forceinline__ void arbi_pdl_enter()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

//: Wait for the previous kernel's completion and memory flush; nothing else. A kernel that
//: holds registers and shared memory for long releases its dependents itself, late
//: (`arbi_pdl_release`), so their early CTAs do not sit resident beside its own work or a
//: concurrent stream's. A no-op when this launch was not programmatic.
__device__ __forceinline__ void arbi_pdl_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

//: Let the next PDL kernel's CTAs launch once every CTA of this grid has passed here (or
//: exited): called after this CTA's last global access, so dependents overlap only its tail.
__device__ __forceinline__ void arbi_pdl_release()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

//: Whether this device pass compiles the PDL halves: a kernel may order its prologue
//: around the wait only where the wait exists, so older targets keep their code as it was.
__host__ __device__ constexpr bool arbi_pdl_arch()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return true;
#else
    return false;
#endif
}

namespace arbi_pdl {

//: Whether `kernel` was compiled with the wait: its PTX target is sm_90 or newer.
//: The device's own capability is not enough, since an older-target image JITs onto it.
inline bool kernel_waits(const void* kernel)
{
    cudaFuncAttributes fa{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
    return fa.ptxVersion >= 90;
}

//: `kernel<<<grid, block, smem, stream>>>(args...)`, programmatic when `pdl`.
template <typename... KArgs, typename... Args>
inline void launch_as(bool pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                      cudaStream_t stream, Args&&... args)
{
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

}  // namespace arbi_pdl

//: The launch a PDL kernel takes. The capability is read once per call site (and
//: per template instantiation of the function holding it), from the first kernel
//: it launches: every kernel of one module is built for the same target.
#define ARBI_PDL_LAUNCH(kernel, grid, block, smem, stream, ...)                          \
    do {                                                                                \
        static const bool _arbi_pdl = ::arbi_pdl::kernel_waits((const void*) (kernel)); \
        ::arbi_pdl::launch_as(_arbi_pdl, (kernel), (grid), (block), (smem), (stream),   \
                              __VA_ARGS__);                                             \
    } while (0)
