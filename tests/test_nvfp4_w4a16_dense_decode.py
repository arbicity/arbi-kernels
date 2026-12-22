# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Parity, edge-case, and CUDAGraph tests for ``arbi_kernels.nvfp4_w4a16_dense_decode``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import arbi_kernels
from arbi_kernels._ext import get_cuda_ops, has_cuda_extension
from arbi_kernels.linear import _nvfp4_dequant_ref, nvfp4_w4a16_dense_decode


def _rel_l2_and_cos(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    rel_l2 = float((o - r).norm() / r.norm().clamp(min=1e-12))
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item())
    return rel_l2, cos


def _make_nvfp4_problem(
    m: int,
    n: int,
    k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    device: torch.device | str = "cpu",
    seed: int = 1234,
    with_bias: bool = False,
    w_groups: int = 1,
    pad_scale_cols: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    w_packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8).to(device)
    # Positive normal E4M3FN scales in [0.125, 2.0] (raw bytes 0x20..0x40).
    sc_cols = k // 16 + pad_scale_cols
    w_scale_u8 = torch.randint(0x20, 0x41, (n, sc_cols), generator=gen, dtype=torch.uint8).to(
        device
    )
    w_scale = (
        w_scale_u8.view(torch.float8_e4m3fn) if scale_dtype == torch.float8_e4m3fn else w_scale_u8
    )
    if w_groups == 0:
        w_gs = None
    elif w_groups == 1:
        w_gs = torch.tensor(0.25, dtype=torch.float32, device=device)
    else:
        w_gs = (torch.rand((w_groups,), generator=gen, dtype=torch.float32) * 0.4 + 0.1).to(device)
    bias = (
        (torch.randn((n,), generator=gen, dtype=torch.float32) * 0.1).to(dtype).to(device)
        if with_bias
        else None
    )
    return x, w_packed, w_scale, w_gs, bias


def test_cpu_reference_nvfp4_w4a16_dense_decode() -> None:
    x, w_packed, w_scale, w_gs, bias = _make_nvfp4_problem(
        4, 64, 128, dtype=torch.bfloat16, device="cpu", with_bias=True, seed=42
    )
    out = nvfp4_w4a16_dense_decode(x, w_packed, w_scale, w_gs, bias=bias, alpha=0.5)
    w_ref = _nvfp4_dequant_ref(w_packed, w_scale, w_gs)
    ref = (F.linear(x.float(), w_ref) * 0.5 + bias.float()).to(torch.bfloat16)
    assert out.shape == (4, 64)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)

    # Fused RMSNorm CPU reference
    gen = torch.Generator(device="cpu").manual_seed(43)
    norm_w = (torch.randn((128,), generator=gen, dtype=torch.float32) * 0.5 + 1.0).to(
        torch.bfloat16
    )
    out_norm = nvfp4_w4a16_dense_decode(
        x, w_packed, w_scale, w_gs, bias=bias, alpha=0.5, norm_weight=norm_w, rms_eps=1e-5
    )
    x_f = x.float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * norm_w.float()
    ref_norm = (F.linear(x_norm, w_ref) * 0.5 + bias.float()).to(torch.bfloat16)
    assert torch.equal(out_norm, ref_norm)


def test_exported_top_level() -> None:
    assert hasattr(arbi_kernels, "nvfp4_w4a16_dense_decode")


def test_validation_errors() -> None:
    x, w_packed, w_scale, w_gs, _ = _make_nvfp4_problem(1, 32, 128, device="cpu")
    with pytest.raises(ValueError, match="M must be in 1..16"):
        nvfp4_w4a16_dense_decode(
            torch.zeros((17, 128), dtype=torch.bfloat16), w_packed, w_scale, w_gs
        )
    with pytest.raises(ValueError, match="K must be divisible by 128"):
        nvfp4_w4a16_dense_decode(
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros((32, 32), dtype=torch.uint8),
            torch.zeros((32, 4), dtype=torch.uint8),
            w_gs,
        )
    with pytest.raises(ValueError, match="N must be divisible by 16"):
        nvfp4_w4a16_dense_decode(
            x,
            torch.zeros((24, 64), dtype=torch.uint8),
            torch.zeros((24, 8), dtype=torch.uint8),
            w_gs,
        )


def _require_cuda_op():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    assert has_cuda_extension(), "Compiled arbi_kernels._C extension required"
    ops = get_cuda_ops()
    assert ops is not None and hasattr(ops, "nvfp4_w4a16_dense_decode")
    return ops


@pytest.mark.parametrize(
    ("n", "k"),
    [
        (4096, 4096),
        (4096, 6144),
        (6144, 2048),
        (248320, 2048),
        (202048, 4096),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_w4a16_dense_decode_gpu_parity_shapes(
    n: int, k: int, m: int, dtype: torch.dtype
) -> None:
    _require_cuda_op()
    dev = torch.device("cuda")
    # For huge lm_head shapes, keep seed deterministic and run reference in fp32 chunks if needed.
    x, w_packed, w_scale, w_gs, _ = _make_nvfp4_problem(
        m,
        n,
        k,
        dtype=dtype,
        scale_dtype=torch.float8_e4m3fn,
        device=dev,
        seed=1000 + m + (n & 0xFF),
    )
    dispatched: list[str] = []
    hooks = arbi_kernels.DispatchHooks(on_dispatch=dispatched.append)
    out = nvfp4_w4a16_dense_decode(x, w_packed, w_scale, w_gs, hooks=hooks)
    assert dispatched == ["nvfp4_w4a16_dense_decode"]
    assert out.shape == (m, n)
    assert out.dtype == dtype

    # Chunked fp32 reference so 248320 x 2048 / 202048 x 4096 never OOMs 24 GiB GPUs.
    chunk = 8192
    ref_chunks = []
    x_f32 = x.float()
    for n0 in range(0, n, chunk):
        n1 = min(n, n0 + chunk)
        w_chunk = _nvfp4_dequant_ref(w_packed[n0:n1], w_scale[n0:n1], w_gs)
        ref_chunks.append(F.linear(x_f32, w_chunk))
    ref = torch.cat(ref_chunks, dim=-1)

    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < 0.005, f"shape=({m}, {n}, {k}) dtype={dtype}: rel_l2={rel_l2:.6f} >= 0.005"
    assert cos > 0.9999, f"shape=({m}, {n}, {k}) dtype={dtype}: cos={cos:.6f} <= 0.9999"


@pytest.mark.parametrize("m", [1, 4, 8, 12, 16])
@pytest.mark.parametrize(
    "n,k", [(16, 128), (48, 256), (208, 384), (512, 1024), (512, 2048), (512, 4096)]
)
def test_nvfp4_w4a16_dense_decode_gpu_edge_shapes_and_options(m: int, n: int, k: int) -> None:
    _require_cuda_op()
    dev = torch.device("cuda")
    x, w_packed, w_scale, w_gs, bias = _make_nvfp4_problem(
        m,
        n,
        k,
        dtype=torch.bfloat16,
        scale_dtype=torch.uint8,
        device=dev,
        with_bias=True,
        w_groups=2 if n % 2 == 0 else 1,
        pad_scale_cols=8,
        seed=500 + m + n,
    )
    out = nvfp4_w4a16_dense_decode(x, w_packed, w_scale, w_gs, bias=bias, alpha=0.75)
    w_ref = _nvfp4_dequant_ref(w_packed, w_scale, w_gs)
    ref = F.linear(x.float(), w_ref) * 0.75 + bias.float()
    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < 0.005, f"edge shape=({m}, {n}, {k}): rel_l2={rel_l2:.6f}"
    assert cos > 0.9999, f"edge shape=({m}, {n}, {k}): cos={cos:.6f}"


@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("n,k", [(4096, 2048), (6144, 4096), (4096, 6144)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_w4a16_dense_decode_fused_rmsnorm_gpu_parity(
    m: int, n: int, k: int, dtype: torch.dtype
) -> None:
    _require_cuda_op()
    dev = torch.device("cuda")
    x, w_packed, w_scale, w_gs, bias = _make_nvfp4_problem(
        m,
        n,
        k,
        dtype=dtype,
        scale_dtype=torch.float8_e4m3fn,
        device=dev,
        with_bias=True,
        seed=700 + m + (k & 0xFF),
    )
    gen = torch.Generator(device="cpu").manual_seed(777 + m + k)
    norm_w = (torch.randn((k,), generator=gen, dtype=torch.float32) * 0.3 + 1.0).to(dtype).to(dev)
    rms_eps = 1e-6

    out = nvfp4_w4a16_dense_decode(
        x, w_packed, w_scale, w_gs, bias=bias, norm_weight=norm_w, rms_eps=rms_eps
    )
    w_ref = _nvfp4_dequant_ref(w_packed, w_scale, w_gs)
    x_f = x.float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * norm_w.float()
    ref = F.linear(x_norm, w_ref) + bias.float()

    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < 0.005, f"fused RMSNorm shape=({m}, {n}, {k}) dtype={dtype}: rel_l2={rel_l2:.6f}"
    assert cos > 0.9999, f"fused RMSNorm shape=({m}, {n}, {k}) dtype={dtype}: cos={cos:.6f}"


def test_nvfp4_w4a16_dense_decode_cudagraph_and_meta() -> None:
    ops = _require_cuda_op()
    dev = torch.device("cuda")

    # Meta tensor check (with and without norm_weight)
    x_meta = torch.empty((12, 256), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((512, 128), dtype=torch.uint8, device="meta")
    s_meta = torch.empty((512, 16), dtype=torch.float8_e4m3fn, device="meta")
    gs_meta = torch.empty((), dtype=torch.float32, device="meta")
    nw_meta = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    y_meta = ops.nvfp4_w4a16_dense_decode(x_meta, w_meta, s_meta, gs_meta, None, 1.0, nw_meta, 1e-6)
    assert y_meta.shape == (12, 512)
    assert y_meta.dtype == torch.bfloat16
    assert y_meta.device.type == "meta"

    # CUDAGraph capture & replay determinism for M=1 (Path 1), M=4/8 (Path 2 TileM=8), M=16 (TileM=16)
    for m in (1, 4, 8, 16):
        x, w_packed, w_scale, w_gs, _ = _make_nvfp4_problem(
            m, 4096, 2048, dtype=torch.bfloat16, device=dev, seed=900 + m
        )
        gen = torch.Generator(device="cpu").manual_seed(950 + m)
        norm_w = (
            (torch.randn((2048,), generator=gen, dtype=torch.float32) * 0.3 + 1.0)
            .to(torch.bfloat16)
            .to(dev)
        )
        for nw in (None, norm_w):
            # Eager warmup (initializes Stream-K workspace outside capture)
            eager = nvfp4_w4a16_dense_decode(x, w_packed, w_scale, w_gs, norm_weight=nw)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                captured = nvfp4_w4a16_dense_decode(x, w_packed, w_scale, w_gs, norm_weight=nw)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, eager), (
                f"CUDAGraph replay mismatch at M={m}, fused_norm={nw is not None}"
            )
