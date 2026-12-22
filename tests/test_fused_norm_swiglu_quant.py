# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Parity and Meta tests for Arch #11 fused RMSNorm+Quant & SwiGLU+Quant (NVFP4 & FP8)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import arbi_kernels
from arbi_kernels import (
    HAS_FUSED_NORM_SWIGLU_QUANT,
    add_rmsnorm_fp8_quant,
    add_rmsnorm_nvfp4_quant,
    has_cuda_extension,
    swiglu_fp8_quant,
    swiglu_nvfp4_quant,
)

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _dequant_nvfp4(code: torch.Tensor, scale: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(code.device)
    if code.ndim == 3:
        return sum(_dequant_nvfp4(code[t], scale[t], gs) for t in range(int(code.shape[0])))
    rows, half_k = code.shape
    k = half_k * 2
    lo = lut[(code & 0x0F).long()]
    hi = lut[((code >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(rows, k // 16, 16)
    s_fp8 = scale.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * s_fp8).reshape(rows, k) * gs.reshape(rows, 1)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def test_feature_flag_and_cpu_fp8_fallback():
    assert HAS_FUSED_NORM_SWIGLU_QUANT is True
    assert hasattr(arbi_kernels, "add_rmsnorm_nvfp4_quant")
    assert hasattr(arbi_kernels, "swiglu_nvfp4_quant")
    assert hasattr(arbi_kernels, "add_rmsnorm_fp8_quant")
    assert hasattr(arbi_kernels, "swiglu_fp8_quant")

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    out_fp8, sa = add_rmsnorm_fp8_quant(x, w, eps=1e-6)
    assert out_fp8.shape == (4, 64) and out_fp8.dtype == torch.float8_e4m3fn
    assert sa.shape == (4, 1) and sa.dtype == torch.float32

    gu = torch.randn(4, 128, dtype=torch.bfloat16)
    s_fp8, s_sa = swiglu_fp8_quant(gu)
    assert s_fp8.shape == (4, 64) and s_fp8.dtype == torch.float8_e4m3fn
    assert s_sa.shape == (4, 1) and s_sa.dtype == torch.float32


@pytest.mark.skipif(not has_cuda_extension(), reason="arbi_kernels CUDA extension not built")
def test_meta_registrations():
    ops = torch.ops.arbi_kernels
    x = torch.empty((8, 128), dtype=torch.bfloat16, device="meta")
    res = torch.empty((8, 128), dtype=torch.bfloat16, device="meta")
    w = torch.empty((128,), dtype=torch.bfloat16, device="meta")
    out_code = torch.empty((8, 64), dtype=torch.uint8, device="meta")
    out_scale = torch.empty((8, 8), dtype=torch.uint8, device="meta")
    out_gs = torch.empty((8,), dtype=torch.float32, device="meta")
    ops.add_rmsnorm_nvfp4_quant(x, res, w, 1e-6, 0.0, out_code, out_scale, out_gs, True, 1)

    gu = torch.empty((8, 256), dtype=torch.bfloat16, device="meta")
    ops.swiglu_nvfp4_quant(gu, None, None, out_code, out_scale, out_gs, True, 1, 0.0)

    out_fp8 = torch.empty((8, 128), dtype=torch.float8_e4m3fn, device="meta")
    out_sa = torch.empty((8, 1), dtype=torch.float32, device="meta")
    ops.add_rmsnorm_fp8_quant(x, res, w, 1e-6, 0.0, out_fp8, out_sa)
    ops.swiglu_fp8_quant(gu, None, out_fp8, out_sa, 0.0)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_extension()),
    reason="CUDA + arbi_kernels extension required",
)
@pytest.mark.parametrize("rows,k", [(1, 128), (7, 2048), (64, 4096), (128, 5120)])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("weight_offset", [0.0, 1.0])
@pytest.mark.parametrize("terms", [1, 2])
def test_add_rmsnorm_nvfp4_quant_parity(rows, k, with_residual, weight_offset, terms):
    torch.manual_seed(42)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(k, device="cuda", dtype=torch.bfloat16) * 0.2 + (0.0 if weight_offset else 1.0)
    res_fused = (
        torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5 if with_residual else None
    )
    res_ref = res_fused.clone() if with_residual else None

    code, scale, gs = add_rmsnorm_nvfp4_quant(
        x, w, residual=res_fused, eps=1e-6, weight_offset=weight_offset, search=True, terms=terms
    )

    # Reference: separate residual add + RMSNorm + nvfp4_quant_rows
    if with_residual:
        r32 = res_ref.float() + x.float()
        res_ref.copy_(r32.to(res_ref.dtype))
        torch.testing.assert_close(res_fused, res_ref, atol=0.0, rtol=0.0)
        base = r32
    else:
        base = x.float()
    var = base.pow(2).mean(dim=-1, keepdim=True)
    y_ref = base * torch.rsqrt(var + 1e-6) * (w.float() + weight_offset)

    ref_code = torch.empty_like(code)
    ref_scale = torch.empty_like(scale)
    ref_gs = torch.empty_like(gs)
    torch.ops.arbi_kernels.nvfp4_quant_rows(
        y_ref.contiguous(), None, ref_code, ref_scale, ref_gs, True, terms
    )

    deq_fused = _dequant_nvfp4(code, scale, gs)
    deq_ref = _dequant_nvfp4(ref_code, ref_scale, ref_gs)
    cos = _cos(deq_fused, deq_ref)
    assert cos >= 0.9999, (
        f"cos={cos:.6f} < 0.9999 (rows={rows}, k={k}, res={with_residual}, off={weight_offset}, t={terms})"
    )
    torch.testing.assert_close(gs, ref_gs, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_extension()),
    reason="CUDA + arbi_kernels extension required",
)
@pytest.mark.parametrize("rows,inter", [(1, 256), (17, 4096), (64, 8192)])
@pytest.mark.parametrize("separate_up", [False, True])
@pytest.mark.parametrize("clamp_limit", [0.0, 7.0])
@pytest.mark.parametrize("terms", [1, 2])
def test_swiglu_nvfp4_quant_parity(rows, inter, separate_up, clamp_limit, terms):
    torch.manual_seed(123)
    gate = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16) * 2.0
    up = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16) * 2.0
    if separate_up:
        code, scale, gs = swiglu_nvfp4_quant(
            gate, up, search=True, terms=terms, clamp_limit=clamp_limit
        )
    else:
        gu = torch.cat([gate, up], dim=-1).contiguous()
        code, scale, gs = swiglu_nvfp4_quant(
            gu, None, search=True, terms=terms, clamp_limit=clamp_limit
        )

    g32, u32 = gate.float(), up.float()
    if clamp_limit > 0.0:
        g32 = g32.clamp(max=clamp_limit)
        u32 = u32.clamp(min=-clamp_limit, max=clamp_limit)
    y_ref = F.silu(g32) * u32

    ref_code = torch.empty_like(code)
    ref_scale = torch.empty_like(scale)
    ref_gs = torch.empty_like(gs)
    torch.ops.arbi_kernels.nvfp4_quant_rows(
        y_ref.contiguous(), None, ref_code, ref_scale, ref_gs, True, terms
    )

    deq_fused = _dequant_nvfp4(code, scale, gs)
    deq_ref = _dequant_nvfp4(ref_code, ref_scale, ref_gs)
    cos = _cos(deq_fused, deq_ref)
    assert cos >= 0.9999, (
        f"cos={cos:.6f} < 0.9999 (rows={rows}, I={inter}, sep={separate_up}, clamp={clamp_limit}, t={terms})"
    )
    torch.testing.assert_close(gs, ref_gs, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_extension()),
    reason="CUDA + arbi_kernels extension required",
)
@pytest.mark.parametrize("rows,k", [(1, 128), (13, 4096), (64, 5120), (8, 24576)])
@pytest.mark.parametrize("mode", ["standalone", "norm", "add_norm", "add_norm_off1"])
def test_add_rmsnorm_fp8_quant_parity(rows, k, mode):
    torch.manual_seed(77)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w = (
        None
        if mode == "standalone"
        else (torch.randn(k, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0)
    )
    res_fused = (
        torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5 if "add" in mode else None
    )
    res_ref = res_fused.clone() if res_fused is not None else None
    w_off = 1.0 if mode == "add_norm_off1" else 0.0

    out_fp8, sa = add_rmsnorm_fp8_quant(x, w, residual=res_fused, eps=1e-6, weight_offset=w_off)

    if mode == "standalone":
        y_ref = x.float()
    else:
        if res_ref is not None:
            r32 = res_ref.float() + x.float()
            res_ref.copy_(r32.to(res_ref.dtype))
            torch.testing.assert_close(res_fused, res_ref, atol=0.0, rtol=0.0)
            base = r32
        else:
            base = x.float()
        var = base.pow(2).mean(dim=-1, keepdim=True)
        y_ref = base * torch.rsqrt(var + 1e-6) * (w.float() + w_off)

    sa_ref = y_ref.abs().amax(dim=-1, keepdim=True).div(448.0).clamp_min(1e-6).to(torch.float32)
    fp8_ref = (y_ref / sa_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    deq_fused = out_fp8.float() * sa
    deq_ref = fp8_ref.float() * sa_ref
    cos = _cos(deq_fused, deq_ref)
    assert cos >= 0.9999, f"cos={cos:.6f} < 0.9999 (rows={rows}, k={k}, mode={mode})"
    torch.testing.assert_close(sa, sa_ref, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_extension()),
    reason="CUDA + arbi_kernels extension required",
)
@pytest.mark.parametrize("rows,inter", [(1, 256), (17, 4096), (64, 14336), (8, 18944)])
@pytest.mark.parametrize("separate_up", [False, True])
@pytest.mark.parametrize("clamp_limit", [0.0, 7.0])
def test_swiglu_fp8_quant_parity(rows, inter, separate_up, clamp_limit):
    torch.manual_seed(99)
    gate = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16) * 2.0
    up = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16) * 2.0
    if separate_up:
        out_fp8, sa = swiglu_fp8_quant(gate, up, clamp_limit=clamp_limit)
    else:
        gu = torch.cat([gate, up], dim=-1).contiguous()
        out_fp8, sa = swiglu_fp8_quant(gu, None, clamp_limit=clamp_limit)

    g32, u32 = gate.float(), up.float()
    if clamp_limit > 0.0:
        g32 = g32.clamp(max=clamp_limit)
        u32 = u32.clamp(min=-clamp_limit, max=clamp_limit)
    y_ref = F.silu(g32) * u32
    sa_ref = y_ref.abs().amax(dim=-1, keepdim=True).div(448.0).clamp_min(1e-6).to(torch.float32)
    fp8_ref = (y_ref / sa_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    deq_fused = out_fp8.float() * sa
    deq_ref = fp8_ref.float() * sa_ref
    cos = _cos(deq_fused, deq_ref)
    assert cos >= 0.9999, (
        f"cos={cos:.6f} < 0.9999 (rows={rows}, I={inter}, sep={separate_up}, clamp={clamp_limit})"
    )
    torch.testing.assert_close(sa, sa_ref, rtol=1e-4, atol=1e-5)
