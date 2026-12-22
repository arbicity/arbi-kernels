# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Lazy loader for the compiled ``arbi_kernels._C`` CUDA extension."""

from __future__ import annotations

from typing import Any

import torch

_OPS: Any = None
_LOADED: bool = False


def get_cuda_ops() -> Any | None:
    """Return ``torch.ops.arbi_kernels`` if the compiled CUDA extension is available, else None."""
    global _OPS, _LOADED
    if _LOADED:
        return _OPS
    _LOADED = True
    try:
        import arbi_kernels._C  # noqa: F401

        ops = torch.ops.arbi_kernels
        if (
            hasattr(ops, "arbi_dense_decode")
            or hasattr(ops, "bf16_moe_forward")
            or hasattr(ops, "sparse_lmhead_bf16")
        ):
            _OPS = ops
            return _OPS
    except Exception:
        _OPS = None
    return _OPS


def has_cuda_extension() -> bool:
    """Return True when the compiled ``arbi_kernels._C`` CUDA extension is loaded."""
    return get_cuda_ops() is not None
