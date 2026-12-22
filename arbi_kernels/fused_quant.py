# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Epilogue-fused RMSNorm+Quant and SwiGLU+Quant ops (NVFP4 & FP8 E4M3FN).

Eliminates intermediate BF16 HBM activation round-trips and extra kernel launches
by fusing optional residual add + RMSNorm or SwiGLU directly into row-parallel
dynamic NVFP4 (per-16 E2M1 + UE4M3 block scale + per-row FP32 global scale) and
FP8 E4M3FN (per-token dynamic scale) quantization.
"""

from __future__ import annotations

import torch
from torch import Tensor

from arbi_kernels._ext import get_cuda_ops

_FP8_E4M3_AMAX = 448.0


def _rms_norm_ref(
    x: Tensor,
    residual: Tensor | None,
    norm_weight: Tensor,
    eps: float,
    weight_offset: float,
) -> Tensor:
    x32 = x.float()
    if residual is not None:
        r32 = residual.float() + x32
        residual.copy_(r32.to(residual.dtype))
        x32 = r32
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    w = norm_weight.float() + float(weight_offset)
    return x32 * torch.rsqrt(var + float(eps)) * w


def _swiglu_ref(x: Tensor, up: Tensor | None, clamp_limit: float) -> Tensor:
    if up is None:
        g, u = x.float().chunk(2, dim=-1)
    else:
        g, u = x.float(), up.float()
    if clamp_limit > 0.0:
        g = g.clamp(max=float(clamp_limit))
        u = u.clamp(min=-float(clamp_limit), max=float(clamp_limit))
    return torch.nn.functional.silu(g) * u


def _fp8_quant_ref(y32: Tensor) -> tuple[Tensor, Tensor]:
    sa = y32.abs().amax(dim=-1, keepdim=True).div(_FP8_E4M3_AMAX).clamp_min(1e-6).to(torch.float32)
    out_fp8 = (y32 / sa).clamp(-_FP8_E4M3_AMAX, _FP8_E4M3_AMAX).to(torch.float8_e4m3fn)
    return out_fp8, sa


@torch.no_grad()
def add_rmsnorm_nvfp4_quant(
    x: Tensor,
    norm_weight: Tensor,
    *,
    residual: Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    search: bool = True,
    terms: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused ``[residual += x] -> RMSNorm -> NVFP4 dynamic quant`` in 1 CUDA launch."""
    if not x.is_cuda:
        raise RuntimeError("add_rmsnorm_nvfp4_quant requires CUDA tensors")
    ops = get_cuda_ops()
    if ops is None or not hasattr(ops, "add_rmsnorm_nvfp4_quant"):
        raise RuntimeError("arbi_kernels CUDA extension with add_rmsnorm_nvfp4_quant is required")
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    rows, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    res_2d = None if residual is None else residual.reshape(rows, k)
    if res_2d is not None and not res_2d.is_contiguous():
        raise ValueError("add_rmsnorm_nvfp4_quant: residual must be contiguous for in-place update")
    w = norm_weight.contiguous()
    t = int(terms)
    dev = x_2d.device
    if t == 2:
        out_code = torch.empty((2, rows, k // 2), dtype=torch.uint8, device=dev)
        out_scale = torch.empty((2, rows, k // 16), dtype=torch.uint8, device=dev)
    else:
        out_code = torch.empty((rows, k // 2), dtype=torch.uint8, device=dev)
        out_scale = torch.empty((rows, k // 16), dtype=torch.uint8, device=dev)
    out_gs = torch.empty((rows,), dtype=torch.float32, device=dev)
    ops.add_rmsnorm_nvfp4_quant(
        x_2d,
        res_2d,
        w,
        float(eps),
        float(weight_offset),
        out_code,
        out_scale,
        out_gs,
        bool(search),
        t,
    )
    return out_code, out_scale, out_gs


@torch.no_grad()
def swiglu_nvfp4_quant(
    x: Tensor,
    up: Tensor | None = None,
    *,
    expert_offsets: Tensor | None = None,
    search: bool = True,
    terms: int = 1,
    clamp_limit: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused ``SwiGLU(gate, up) -> NVFP4 dynamic quant`` in 1 CUDA launch."""
    if not x.is_cuda:
        raise RuntimeError("swiglu_nvfp4_quant requires CUDA tensors")
    ops = get_cuda_ops()
    if ops is None or not hasattr(ops, "swiglu_nvfp4_quant"):
        raise RuntimeError("arbi_kernels CUDA extension with swiglu_nvfp4_quant is required")
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    up_2d = None if up is None else up.reshape(-1, up.shape[-1]).contiguous()
    rows = int(x_2d.shape[0])
    inter = int(x_2d.shape[1]) if up_2d is not None else int(x_2d.shape[1]) // 2
    t = int(terms)
    dev = x_2d.device
    if t == 2:
        out_code = torch.empty((2, rows, inter // 2), dtype=torch.uint8, device=dev)
        out_scale = torch.empty((2, rows, inter // 16), dtype=torch.uint8, device=dev)
    else:
        out_code = torch.empty((rows, inter // 2), dtype=torch.uint8, device=dev)
        out_scale = torch.empty((rows, inter // 16), dtype=torch.uint8, device=dev)
    out_gs = torch.empty((rows,), dtype=torch.float32, device=dev)
    ops.swiglu_nvfp4_quant(
        x_2d,
        up_2d,
        expert_offsets,
        out_code,
        out_scale,
        out_gs,
        bool(search),
        t,
        float(clamp_limit),
    )
    return out_code, out_scale, out_gs


@torch.no_grad()
def add_rmsnorm_fp8_quant(
    x: Tensor,
    norm_weight: Tensor | None = None,
    *,
    residual: Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Fused ``[residual += x] -> [RMSNorm] -> per-token dynamic FP8 E4M3FN quant`` in 1 launch."""
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    rows, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    res_2d = None if residual is None else residual.reshape(rows, k)
    ops = get_cuda_ops() if x_2d.is_cuda else None
    if (
        ops is not None
        and hasattr(ops, "add_rmsnorm_fp8_quant")
        and (k % 16) == 0
        and (res_2d is None or res_2d.is_contiguous())
    ):
        w = None if norm_weight is None else norm_weight.contiguous()
        out_fp8 = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
        out_scale = torch.empty((rows, 1), dtype=torch.float32, device=x_2d.device)
        ops.add_rmsnorm_fp8_quant(
            x_2d, res_2d, w, float(eps), float(weight_offset), out_fp8, out_scale
        )
        return out_fp8, out_scale
    y32 = (
        _rms_norm_ref(x_2d, res_2d, norm_weight, eps, weight_offset)
        if norm_weight is not None
        else x_2d.float()
    )
    return _fp8_quant_ref(y32)


@torch.no_grad()
def swiglu_fp8_quant(
    x: Tensor,
    up: Tensor | None = None,
    *,
    clamp_limit: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Fused ``SwiGLU(gate, up) -> per-token dynamic FP8 E4M3FN quant`` in 1 launch."""
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    up_2d = None if up is None else up.reshape(-1, up.shape[-1]).contiguous()
    rows = int(x_2d.shape[0])
    inter = int(x_2d.shape[1]) if up_2d is not None else int(x_2d.shape[1]) // 2
    ops = get_cuda_ops() if x_2d.is_cuda else None
    if ops is not None and hasattr(ops, "swiglu_fp8_quant") and (inter % 16) == 0:
        out_fp8 = torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=x_2d.device)
        out_scale = torch.empty((rows, 1), dtype=torch.float32, device=x_2d.device)
        ops.swiglu_fp8_quant(x_2d, up_2d, out_fp8, out_scale, float(clamp_limit))
        return out_fp8, out_scale
    y32 = _swiglu_ref(x_2d, up_2d, clamp_limit)
    return _fp8_quant_ref(y32)
