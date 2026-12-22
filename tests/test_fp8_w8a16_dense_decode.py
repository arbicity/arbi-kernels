# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Parity, edge-case, and CUDAGraph tests for ``arbi_kernels.fp8_w8a16_dense_decode``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import arbi_kernels
from arbi_kernels._ext import get_cuda_ops, has_cuda_extension
from arbi_kernels.linear import _fp8_dequant_ref, fp8_w8a16_dense_decode


def _rel_l2_and_cos(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    rel_l2 = float((o - r).norm() / r.norm().clamp(min=1e-12))
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item())
    return rel_l2, cos


def _make_fp8_problem(
    m: int,
    n: int,
    k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    scale_mode: str = "channel",
    block_size: tuple[int, int] | None = None,
    device: torch.device | str = "cpu",
    seed: int = 1234,
    with_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    w_f32 = torch.randn((n, k), generator=gen, dtype=torch.float32) * 2.0
    w_fp8 = w_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(device)
    if scale_mode == "tensor":
        w_scale = torch.tensor(0.125, dtype=torch.float32, device=device)
    elif scale_mode == "channel":
        w_scale = (torch.rand((n,), generator=gen, dtype=torch.float32) * 0.2 + 0.05).to(device)
    elif scale_mode == "block":
        assert block_size is not None
        bn, bk = block_size
        gn = (n + bn - 1) // bn
        gk = (k + bk - 1) // bk
        w_scale = (torch.rand((gn, gk), generator=gen, dtype=torch.float32) * 0.2 + 0.05).to(device)
    else:
        raise ValueError(scale_mode)
    bias = (
        (torch.randn((n,), generator=gen, dtype=torch.float32) * 0.1).to(dtype).to(device)
        if with_bias
        else None
    )
    return x, w_fp8, w_scale, bias


@pytest.mark.parametrize("scale_mode", ["tensor", "channel", "block"])
def test_cpu_reference_fp8_w8a16_dense_decode(scale_mode: str) -> None:
    bs = (128, 128) if scale_mode == "block" else None
    x, w_fp8, w_scale, bias = _make_fp8_problem(
        4, 128, 256, dtype=torch.bfloat16, scale_mode=scale_mode, block_size=bs, with_bias=True
    )
    out = fp8_w8a16_dense_decode(x, w_fp8, w_scale, bias=bias, block_size=bs, alpha=0.5)
    bn, bk = (0, 0) if bs is None else bs
    w_ref = _fp8_dequant_ref(w_fp8, w_scale, bn, bk)
    ref = (F.linear(x.float(), w_ref) * 0.5 + bias.float()).to(torch.bfloat16)
    assert out.shape == (4, 128)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)


def test_exported_top_level() -> None:
    assert hasattr(arbi_kernels, "fp8_w8a16_dense_decode")


def test_validation_errors() -> None:
    x, w_fp8, w_scale, _ = _make_fp8_problem(1, 32, 128, device="cpu")
    with pytest.raises(ValueError, match="M must be in 1..16"):
        fp8_w8a16_dense_decode(torch.zeros((17, 128), dtype=torch.bfloat16), w_fp8, w_scale)
    with pytest.raises(ValueError, match="K must be divisible by 128"):
        fp8_w8a16_dense_decode(
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros((32, 64), dtype=torch.float8_e4m3fn),
            w_scale,
        )
    with pytest.raises(ValueError, match="N must be divisible by 16"):
        fp8_w8a16_dense_decode(
            x,
            torch.zeros((24, 128), dtype=torch.float8_e4m3fn),
            torch.ones((24,), dtype=torch.float32),
        )


def _require_cuda_op():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    assert has_cuda_extension(), "Compiled arbi_kernels._C extension required"
    ops = get_cuda_ops()
    assert ops is not None and hasattr(ops, "fp8_w8a16_dense_decode")
    return ops


@pytest.mark.parametrize(
    ("n", "k"),
    [
        (4096, 4096),
        (6656, 6656),
        (6144, 2048),
        (202048, 4096),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_w8a16_dense_decode_gpu_parity_shapes(
    n: int, k: int, m: int, dtype: torch.dtype
) -> None:
    _require_cuda_op()
    dev = torch.device("cuda")
    x, w_fp8, w_scale, _ = _make_fp8_problem(
        m,
        n,
        k,
        dtype=dtype,
        scale_mode="channel",
        device=dev,
        seed=2000 + m + (n & 0xFF),
    )
    dispatched: list[str] = []
    hooks = arbi_kernels.DispatchHooks(on_dispatch=dispatched.append)
    out = fp8_w8a16_dense_decode(x, w_fp8, w_scale, hooks=hooks)
    assert dispatched == ["fp8_w8a16_dense_decode"]
    assert out.shape == (m, n)
    assert out.dtype == dtype

    chunk = 8192
    ref_chunks = []
    x_f32 = x.float()
    for n0 in range(0, n, chunk):
        n1 = min(n, n0 + chunk)
        w_chunk = _fp8_dequant_ref(w_fp8[n0:n1], w_scale[n0:n1])
        ref_chunks.append(F.linear(x_f32, w_chunk))
    ref = torch.cat(ref_chunks, dim=-1)

    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < 0.005, f"shape=({m}, {n}, {k}) dtype={dtype}: rel_l2={rel_l2:.6f}"
    assert cos > 0.9999, f"shape=({m}, {n}, {k}) dtype={dtype}: cos={cos:.6f}"


@pytest.mark.parametrize("scale_mode", ["tensor", "channel", "block"])
@pytest.mark.parametrize("m", [1, 4, 8, 12, 16])
@pytest.mark.parametrize(("n", "k"), [(16, 128), (208, 384), (1024, 1024)])
def test_fp8_w8a16_dense_decode_scale_modes_and_edge_shapes(
    scale_mode: str, m: int, n: int, k: int
) -> None:
    _require_cuda_op()
    dev = torch.device("cuda")
    bs = (128, 128) if scale_mode == "block" else None
    x, w_fp8, w_scale, bias = _make_fp8_problem(
        m,
        n,
        k,
        dtype=torch.bfloat16,
        scale_mode=scale_mode,
        block_size=bs,
        device=dev,
        with_bias=True,
        seed=500 + m + n,
    )
    out = fp8_w8a16_dense_decode(x, w_fp8, w_scale, bias=bias, block_size=bs, alpha=0.75)
    bn, bk = (0, 0) if bs is None else bs
    w_ref = _fp8_dequant_ref(w_fp8, w_scale, bn, bk)
    ref = F.linear(x.float(), w_ref) * 0.75 + bias.float()
    rel_l2, cos = _rel_l2_and_cos(out, ref)
    assert rel_l2 < 0.005, f"mode={scale_mode} shape=({m}, {n}, {k}): rel_l2={rel_l2:.6f}"
    assert cos > 0.9999, f"mode={scale_mode} shape=({m}, {n}, {k}): cos={cos:.6f}"


def test_fp8_w8a16_dense_decode_cudagraph_and_meta() -> None:
    ops = _require_cuda_op()
    dev = torch.device("cuda")

    x_meta = torch.empty((12, 256), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((512, 256), dtype=torch.float8_e4m3fn, device="meta")
    s_meta = torch.empty((512,), dtype=torch.float32, device="meta")
    y_meta = ops.fp8_w8a16_dense_decode(x_meta, w_meta, s_meta)
    assert y_meta.shape == (12, 512)
    assert y_meta.dtype == torch.bfloat16
    assert y_meta.device.type == "meta"

    for m in (1, 4, 8, 12, 16):
        x, w_fp8, w_scale, _ = _make_fp8_problem(
            m, 4096, 2048, dtype=torch.bfloat16, scale_mode="channel", device=dev, seed=900 + m
        )
        eager = fp8_w8a16_dense_decode(x, w_fp8, w_scale)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = fp8_w8a16_dense_decode(x, w_fp8, w_scale)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager), f"CUDAGraph replay mismatch at M={m}"
