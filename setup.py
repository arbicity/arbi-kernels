# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Setuptools entry point with CUDA arch baking (matching turbo-attn's wheel pattern)."""

from __future__ import annotations

import json
import os
import pathlib

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

ROOT = pathlib.Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
DEFAULT_ARCH_LIST = "8.0;8.6;8.9;9.0+PTX;12.0a+PTX"


# Explicit sharded compilation units for parallel ninja builds (matching turbo-attn).
_EXTENSION_SOURCES: tuple[str, ...] = (
    "csrc/bindings.cpp",
    # Engine 1: Generalized dense decode (WeightFormat-parameterized tensor-core walk + ring)
    "csrc/dense/arbi_dense_decode_bind.cu",
    "csrc/dense/arbi_dense_decode_ring.cu",
    "csrc/dense/wf_fp16_dense_decode_bind.cu",
    "csrc/dense/nvfp4_w4a16_dense_decode_bind.cu",
    "csrc/dense/fp8_w8a16_dense_decode_bind.cu",
    "csrc/dense/sparse_lmhead_bind.cu",
    # Engine 2: Generalized dense prefill + exact dequant
    "csrc/dense/arbi_dense_prefill.cu",
    "csrc/dense/fractional_q4_bind.cu",
    # Engine 3: Generalized routed-MoE decode (ARBI R=6..10 + EXL3 K=1..8/H=1..3 + dispatch hub)
    "csrc/moe/arbi_moe_decode_dispatch.cu",
    "csrc/moe/arbi_moe_decode_r6.cu",
    "csrc/moe/arbi_moe_decode_r7.cu",
    "csrc/moe/arbi_moe_decode_r8.cu",
    "csrc/moe/arbi_moe_decode_r9.cu",
    "csrc/moe/arbi_moe_decode_r10.cu",
    "csrc/moe/exl3_moe_decode_k1.cu",
    "csrc/moe/exl3_moe_decode_k2.cu",
    "csrc/moe/exl3_moe_decode_k3.cu",
    "csrc/moe/exl3_moe_decode_k4.cu",
    "csrc/moe/exl3_moe_decode_k5.cu",
    "csrc/moe/exl3_moe_decode_k6.cu",
    "csrc/moe/exl3_moe_decode_k7.cu",
    "csrc/moe/exl3_moe_decode_k8.cu",
    "csrc/moe/exl3_moe_decode_h1.cu",
    "csrc/moe/exl3_moe_decode_h2.cu",
    "csrc/moe/exl3_moe_decode_h3.cu",
    # Engine 4: Generalized grouped-MoE INT8 prefill (prep + ARBI R=6..10 + EXL3 K=1..8/H=3,5,7 + hub)
    "csrc/moe/arbi_moe_prep.cu",
    "csrc/moe/arbi_moe_prefill_dispatch.cu",
    "csrc/moe/arbi_moe_prefill_r6.cu",
    "csrc/moe/arbi_moe_prefill_r7.cu",
    "csrc/moe/arbi_moe_prefill_r8.cu",
    "csrc/moe/arbi_moe_prefill_r9.cu",
    "csrc/moe/arbi_moe_prefill_r10.cu",
    "csrc/moe/exl3_moe_prefill_k1.cu",
    "csrc/moe/exl3_moe_prefill_k2.cu",
    "csrc/moe/exl3_moe_prefill_k3.cu",
    "csrc/moe/exl3_moe_prefill_k4.cu",
    "csrc/moe/exl3_moe_prefill_k5.cu",
    "csrc/moe/exl3_moe_prefill_k6.cu",
    "csrc/moe/exl3_moe_prefill_k7.cu",
    "csrc/moe/exl3_moe_prefill_k8.cu",
    "csrc/moe/exl3_moe_prefill_h3.cu",
    "csrc/moe/exl3_moe_prefill_h5.cu",
    "csrc/moe/exl3_moe_prefill_h7.cu",
    # Engine 5: Blackwell NVFP4 / MXFP4 / MXFP8 MoE (TMA prefill + W4A16/W8A16 decode)
    #           + Pre-Blackwell (sm_80/86/89/90) full-rate IMMA NVFP4 MoE prefill
    "csrc/moe/nvfp4/nvfp4_moe_tma.cu",
    "csrc/moe/nvfp4/nvfp4_moe_tma_t2.cu",
    "csrc/moe/nvfp4/nvfp4_moe_prefill_bind.cu",
    "csrc/moe/nvfp4/nvfp4_imma_moe_bind.cu",
    "csrc/moe/nvfp4/fused_quant_bind.cu",
    "csrc/moe/nvfp4/nvfp4_w4a16_moe_bind.cu",
    "csrc/moe/nvfp4/mxfp8_w8a16_moe_bind.cu",
    # Engine 6: GGUF grouped-MoE transposed Stream-K decode
    "csrc/moe/gguf/gguf_moe_bind.cu",
    # Engine 7: First-party Mamba-2 SSD decode & multi-step verify scan
    "csrc/mamba2/arbi_mamba2_decode.cu",
    # Engine 8: Unified WeightFormat BF16/FP16 & FP8 E4M3FN Fused MoE (decode + prefill)
    "csrc/moe/wf_moe_bind.cu",
)


def _cuda_sources() -> list[str]:
    """Return existing CUDA/C++ translation units for ``arbi_kernels._C``."""
    return [src for src in _EXTENSION_SOURCES if (ROOT / src).is_file()]


def _extra_cuda_include_dirs(cuda_home: str | None = None) -> list[str]:
    """Discover pip-installed NVIDIA header directories only when system CUDA headers are absent."""
    if cuda_home and (pathlib.Path(cuda_home) / "include" / "cuda_runtime.h").is_file():
        return []
    dirs: list[str] = []
    try:
        import sysconfig

        for key in ("platlib", "purelib"):
            base = sysconfig.get_paths().get(key)
            if not base:
                continue
            nvidia_dir = pathlib.Path(base) / "nvidia"
            if nvidia_dir.is_dir():
                for inc in sorted(nvidia_dir.glob("*/include")):
                    s = str(inc)
                    if inc.is_dir() and s not in dirs:
                        dirs.append(s)
    except Exception:
        pass
    return dirs


def _build_extensions():
    sources = _cuda_sources()
    if not sources or os.environ.get("ARBI_KERNELS_CPU_ONLY", "").strip() in ("1", "true", "yes"):
        return [], {}

    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

    arch_list = os.environ.get("ARBI_CUDA_ARCH_LIST") or os.environ.get(
        "TORCH_CUDA_ARCH_LIST", DEFAULT_ARCH_LIST
    )
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

    ext = CUDAExtension(
        name="arbi_kernels._C",
        sources=sources,
        include_dirs=[str(CSRC), *_extra_cuda_include_dirs(CUDA_HOME)],
        py_limited_api=True,
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20"],
            "nvcc": [
                "-O3",
                "-std=c++20",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
            ],
        },
    )
    return [ext], {"build_ext": BuildExtension.with_options(use_ninja=True)}


class _BuildPyWithArchRecord(build_py):
    """Record the baked CUDA arch list into arbi_kernels/data/build_info.json."""

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        arch_list = os.environ.get("ARBI_CUDA_ARCH_LIST") or os.environ.get(
            "TORCH_CUDA_ARCH_LIST", DEFAULT_ARCH_LIST
        )
        out = pathlib.Path(self.build_lib) / "arbi_kernels" / "data" / "build_info.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"cuda_arch_list": arch_list, "has_cuda_ext": bool(_cuda_sources())}) + "\n",
            encoding="utf-8",
        )


ext_modules, cmdclass = _build_extensions()
cmdclass["build_py"] = _BuildPyWithArchRecord

setup(
    packages=find_packages(include=["arbi_kernels*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    options={"bdist_wheel": {"py_limited_api": "cp312"}} if ext_modules else {},
)
