# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unit, parity, and shape tests for generalized ``fractional_q4`` (W4A8) kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import (
    DispatchHooks,
    dequant_fractional_q4,
    fractional_q4_linear,
    has_cuda_extension,
    pack_fractional_q4,
    unpack_fractional_q4,
)


def _make_fq4_weights(
    n_out: int,
    k_in: int,
    group_size: int,
    seed: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    wp = torch.randint(0, 256, (n_out, k_in // 2), dtype=torch.uint8, generator=g)
    ws = (torch.rand((n_out, k_in // group_size), generator=g) * 0.04 + 0.005).to(torch.float16)
    # Fractional zero-point offset around -7.5 (typical affine INT4 range [-10.0, -5.0])
    wo = (torch.rand((n_out, k_in // group_size), generator=g) * 5.0 - 10.0).to(torch.float16)
    return wp.to(device), ws.to(device), wo.to(device)


def _rel_l2_and_cos(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = float((a - e).norm() / e.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return rel_l2, cos


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize(("n_out", "k_in"), [(128, 256), (192, 512), (80, 256), (67, 256)])
def test_pack_unpack_roundtrip(group_size: int, n_out: int, k_in: int) -> None:
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=10 + group_size + n_out)
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    wp2, ws2, wo2 = unpack_fractional_q4(packed, w_so, n_out=n_out, group_size=group_size)
    assert torch.equal(wp, wp2)
    assert torch.equal(ws, ws2)
    assert torch.equal(wo, wo2)


def test_cpu_reference_parity() -> None:
    n_out, k_in, group_size = 96, 256, 64
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=42)
    g = torch.Generator(device="cpu").manual_seed(43)
    x = torch.randn((5, k_in), dtype=torch.bfloat16, generator=g)

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref).to(torch.bfloat16)

    y_raw = fractional_q4_linear(x, wp, ws, wo, group_size=group_size)
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    y_packed = fractional_q4_linear(x, packed, w_so, group_size=group_size, n_out=n_out)
    assert torch.equal(y_raw, y_ref)
    assert torch.equal(y_packed, y_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m_rows", [1, 2, 4, 7, 8, 16, 33, 64, 128, 512])
def test_fractional_q4_gpu_parity_all_groups(group_size: int, m_rows: int) -> None:
    assert has_cuda_extension(), "Compiled arbi_kernels._C CUDA extension required"
    n_out, k_in = 512, 512
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=100 + group_size + m_rows, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(200 + group_size + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16, hooks=hooks
    )
    torch.cuda.synchronize()

    expected_path = "fractional_q4_decode" if m_rows <= 7 else "fractional_q4_prefill"
    assert paths == [expected_path], f"Expected {expected_path}, got {paths}"
    assert y.shape == (m_rows, n_out)
    assert y.dtype == torch.bfloat16

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.025, f"G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9995, f"G={group_size} M={m_rows}: cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m_rows", [1, 3, 16, 128])
def test_fractional_q4_gpu_dtypes_and_non_128_n(
    in_dtype: torch.dtype, out_dtype: torch.dtype, m_rows: int
) -> None:
    assert has_cuda_extension()
    # N=192 (divisible by 64, not 128, like lm_head=202048), K=512
    n_out, k_in, group_size = 192, 512, 256
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=700 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(800 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=in_dtype, generator=g).cuda()

    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=out_dtype
    )
    torch.cuda.synchronize()
    assert y.shape == (m_rows, n_out)
    assert y.dtype == out_dtype

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.025, f"in={in_dtype} out={out_dtype} M={m_rows}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9995, f"in={in_dtype} out={out_dtype} M={m_rows}: cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("name", "n_out", "k_in", "group_size", "m_rows"),
    [
        ("muse_qkv_decode", 8704, 6656, 256, 1),
        ("muse_o_proj_decode", 6656, 6656, 256, 1),
        ("muse_gate_up_decode", 39936, 6656, 256, 1),
        ("muse_down_decode", 6656, 19968, 256, 1),
        ("muse_lm_head_decode", 202048, 6656, 256, 1),
        ("muse_o_proj_prefill", 6656, 6656, 256, 256),
        ("muse_down_prefill", 6656, 19968, 256, 128),
        ("muse_vision_g32_decode", 1152, 1152, 32, 1),
        ("muse_vision_g32_prefill", 4304, 1152, 32, 128),
    ],
)
def test_muse_glimmer_shapes_gpu_parity(
    name: str, n_out: int, k_in: int, group_size: int, m_rows: int
) -> None:
    assert has_cuda_extension()
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=1000 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(2000 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16
    )
    torch.cuda.synchronize()
    assert y.shape == (m_rows, n_out)

    # For huge lm_head, check a slice of 4096 rows to keep reference memory small.
    if n_out > 65536:
        idx = torch.cat([torch.arange(0, 2048), torch.arange(n_out - 2048, n_out)]).cuda()
        w_sub = dequant_fractional_q4(
            wp[idx], ws[idx], wo[idx], group_size=group_size, dtype=torch.float32
        )
        y_ref = F.linear(x.float(), w_sub)
        rel_l2, cos = _rel_l2_and_cos(y[:, idx], y_ref)
    else:
        w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
        y_ref = F.linear(x.float(), w_ref)
        rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.025, f"{name}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9995, f"{name}: cos={cos:.6f}"
