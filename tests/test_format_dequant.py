# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Tests for ARBI v4 w20lloyd-tb reference dequantizer, linear/MoE APIs, and hooks."""

from __future__ import annotations

import pytest
import torch

import arbi_kernels as ak
from arbi_kernels._build_arch import arch_key, device_arch_covered
from arbi_kernels.adapters import ArbiLinearAdapter
from arbi_kernels.format import W20_RATES


@pytest.mark.parametrize("lead_dims", [(), (4,)], ids=["2d_dense", "3d_moe"])
@pytest.mark.parametrize("r_bits", list(W20_RATES))
@pytest.mark.parametrize("dual_had", [False, True])
def test_w20lloyd_tb_dequant_all_20_cases(
    lead_dims: tuple[int, ...], r_bits: int, dual_had: bool
) -> None:
    """Verify all 20 cases (2D + 3D MoE, R=6..10, dual_had=False/True) for w20lloyd-tb."""
    g = torch.Generator().manual_seed(42 + r_bits + (100 if lead_dims else 0) + int(dual_had))
    nt, kt = 16, 16
    n_out, k_in = nt * 16, kt * 16
    w_main = torch.randint(
        0, 256, (*lead_dims, nt, kt, 16 * r_bits), dtype=torch.uint8, generator=g
    )
    w_scale = (torch.rand((*lead_dims, n_out), generator=g) * 0.05 + 1e-4).to(torch.float16)

    got = ak.dequant(
        w_main, w_scale, codebook="w20lloyd-tb", dual_had=dual_had, dtype=torch.float32
    )
    assert got.shape == (*lead_dims, n_out, k_in)
    assert torch.isfinite(got).all()

    # Cross-check bit-exactness against arbi_serve when available in the environment.
    try:
        from arbi_serve.weight_quant.arbi.format import (
            trellis_mode_for_r_bits,
            unpack_weight_tensor,
        )
    except ImportError:
        return

    ref = unpack_weight_tensor(
        trellis_mode_for_r_bits(r_bits),
        w_main,
        w_scale,
        unrotate=True,
        dual_had=dual_had,
        codebook_id=3,
    )
    max_abs_err = float((ref - got).abs().max().item())
    assert max_abs_err == 0.0


def test_linear_and_moe_forward_and_hooks() -> None:
    """Verify public linear_forward, moe_forward, adapter, and DispatchHooks."""
    g = torch.Generator().manual_seed(7)
    r_bits = 7
    w_main = torch.randint(0, 256, (8, 8, 16 * r_bits), dtype=torch.uint8, generator=g)
    w_scale = (torch.rand((128,), generator=g) * 0.05 + 1e-4).to(torch.float16)
    x = torch.randn((3, 128), dtype=torch.bfloat16, generator=g)

    events: list[tuple[str, ...]] = []
    hooks = ak.DispatchHooks(
        on_kernel_site=lambda s, w, a: events.append(("site", s, w, a)),
        on_dispatch=lambda p: events.append(("dispatch", p)),
    )
    y = ak.linear_forward(x, w_main, w_scale, hooks=hooks)
    assert y.shape == (3, 128)
    assert y.dtype == torch.bfloat16
    assert ("dispatch", "reference_linear") in events

    adapter = ArbiLinearAdapter(w_main, w_scale)
    torch.testing.assert_close(adapter(x), y, atol=0.0, rtol=0.0)

    # 3D MoE smoke test (E=2, hidden=128, inter=128, top_k=2)
    gu_main = torch.randint(0, 256, (2, 16, 8, 16 * r_bits), dtype=torch.uint8, generator=g)
    gu_scale = (torch.rand((2, 256), generator=g) * 0.05 + 1e-4).to(torch.float16)
    dn_main = torch.randint(0, 256, (2, 8, 8, 16 * r_bits), dtype=torch.uint8, generator=g)
    dn_scale = (torch.rand((2, 128), generator=g) * 0.05 + 1e-4).to(torch.float16)
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32)

    y_moe = ak.moe_forward(x, gu_main, gu_scale, dn_main, dn_scale, topk_ids, topk_weights)
    assert y_moe.shape == (3, 128)
    assert y_moe.dtype == torch.bfloat16
    assert torch.isfinite(y_moe).all()


def test_build_arch_helpers() -> None:
    assert arch_key("8.0;8.6;8.9;9.0+PTX;12.0a+PTX") == "80_86_89_90+PTX_120a+PTX"
    assert device_arch_covered((8, 9), "8.6;8.9;12.0+PTX")
    assert device_arch_covered((10, 0), "8.0;8.6;8.9;9.0+PTX;12.0a")
    assert not device_arch_covered((10, 0), "8.0;8.6;8.9;9.0;12.0a")
    assert device_arch_covered((12, 1), "12.0+PTX")
    assert not device_arch_covered((9, 0), "8.6;8.9")
    assert ak.DENSE_TRELLIS_PREPPED_RATES == frozenset({7, 8, 9, 10})
