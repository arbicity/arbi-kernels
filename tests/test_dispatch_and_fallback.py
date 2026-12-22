# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Tests for linear/MoE dispatch, CPU reference fallback, hooks, and CUDA TU manifest."""

from __future__ import annotations

import pathlib

import pytest
import torch

import arbi_kernels as ak
from arbi_kernels import DispatchHooks, has_cuda_extension, linear_forward, moe_forward

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _rand_trellis(
    *batch: int, n_out: int, k_in: int, r_bits: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w_main = torch.randint(
        0, 256, (*batch, n_out // 16, k_in // 16, 16 * r_bits), dtype=torch.uint8, generator=g
    )
    w_scale = (torch.rand((*batch, n_out), generator=g) * 0.02 + 0.005).to(torch.float16)
    return w_main, w_scale


@pytest.mark.parametrize("dual_had", [True, False])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_linear_forward_3d_and_out_dtype_fallback(dual_had: bool, out_dtype: torch.dtype) -> None:
    w_main, w_scale = _rand_trellis(n_out=128, k_in=128, r_bits=7, seed=11)
    x = torch.randn((2, 3, 128), dtype=torch.bfloat16)
    paths: list[str] = []
    sites: list[tuple[str, str, str]] = []
    hooks = DispatchHooks(
        on_dispatch=paths.append,
        on_kernel_site=lambda s, w, a: sites.append((s, w, a)),
    )

    y = linear_forward(
        x, w_main, w_scale, dual_had=dual_had, out_dtype=out_dtype, ordered=True, hooks=hooks
    )
    assert y.shape == (2, 3, 128)
    assert y.dtype == out_dtype
    assert paths == ["reference_linear"]
    assert sites == [("arbi_dense", "exact", "f32_ref")]


@pytest.mark.parametrize("activation", ["silu", "gelu"])
@pytest.mark.parametrize("dual_had", [True, False])
def test_moe_forward_with_shared_and_hooks_fallback(activation: str, dual_had: bool) -> None:
    n_exp, k_in, inter = 4, 128, 128
    gu_main, gu_scale = _rand_trellis(n_exp, n_out=2 * inter, k_in=k_in, r_bits=7, seed=21)
    dn_main, dn_scale = _rand_trellis(n_exp, n_out=k_in, k_in=inter, r_bits=8, seed=22)
    x = torch.randn((3, k_in), dtype=torch.bfloat16)
    shared = torch.randn((3, k_in), dtype=torch.bfloat16) * 0.25
    topk_ids = torch.tensor([[0, 2], [1, 3], [2, 0]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.bfloat16)

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y_no_shared = moe_forward(
        x,
        gu_main,
        gu_scale,
        dn_main,
        dn_scale,
        topk_ids,
        topk_weights,
        dual_had=dual_had,
        activation=activation,
        hooks=hooks,
    )
    y_with_shared = moe_forward(
        x,
        gu_main,
        gu_scale,
        dn_main,
        dn_scale,
        topk_ids,
        topk_weights,
        dual_had=dual_had,
        activation=activation,
        shared=shared,
    )
    assert y_no_shared.shape == (3, k_in)
    assert y_with_shared.dtype == torch.bfloat16
    assert paths == ["reference_moe"]
    expected = (y_no_shared.float() + shared.float()).to(torch.bfloat16).float()
    rel = (y_with_shared.float() - expected).norm() / expected.norm().clamp(min=1e-6)
    assert float(rel) < 1e-2


def test_moe_forward_rejects_unknown_activation() -> None:
    gu_main, gu_scale = _rand_trellis(2, n_out=256, k_in=128, r_bits=7, seed=31)
    dn_main, dn_scale = _rand_trellis(2, n_out=128, k_in=128, r_bits=7, seed=32)
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.zeros((1, 1), dtype=torch.int64)
    topk_weights = torch.ones((1, 1), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Unsupported activation"):
        moe_forward(
            x, gu_main, gu_scale, dn_main, dn_scale, topk_ids, topk_weights, activation="relu"
        )


def test_cuda_tu_manifest_and_standalone_csrc() -> None:
    csrc = REPO_ROOT / "csrc"
    expected_tus = [
        "bindings.cpp",
        "dense/arbi_dense_decode_bind.cu",
        "dense/arbi_dense_decode_ring.cu",
        "dense/arbi_dense_prefill.cu",
        "moe/arbi_moe_decode_dispatch.cu",
        "moe/arbi_moe_decode_r6.cu",
        "moe/arbi_moe_decode_r7.cu",
        "moe/arbi_moe_decode_r8.cu",
        "moe/arbi_moe_decode_r9.cu",
        "moe/arbi_moe_decode_r10.cu",
        "moe/arbi_moe_prep.cu",
        "moe/arbi_moe_prefill_dispatch.cu",
        "moe/arbi_moe_prefill_r6.cu",
        "moe/arbi_moe_prefill_r7.cu",
        "moe/arbi_moe_prefill_r8.cu",
        "moe/arbi_moe_prefill_r9.cu",
        "moe/arbi_moe_prefill_r10.cu",
    ]
    for rel in expected_tus:
        assert (csrc / rel).is_file(), f"Missing expected CUDA/C++ TU: csrc/{rel}"

    # Verify zero dependency on turbo-attn (<tkv/...>) or arbi_serve namespaces
    for path in list(csrc.rglob("*.cu")) + list(csrc.rglob("*.cuh")) + list(csrc.rglob("*.cpp")):
        text = path.read_text(encoding="utf-8")
        assert "<tkv/" not in text, f"Found forbidden <tkv/...> include in {path}"
        assert "TORCH_LIBRARY(arbi_serve" not in text, f"Found arbi_serve TORCH_LIBRARY in {path}"
        assert "TORCH_LIBRARY_FRAGMENT(arbi_serve" not in text, (
            f"Found arbi_serve fragment in {path}"
        )


def test_public_exports_and_extension_probe() -> None:
    assert hasattr(ak, "linear_forward")
    assert hasattr(ak, "moe_forward")
    assert hasattr(ak, "dequant")
    assert hasattr(ak, "DispatchHooks")
    assert isinstance(has_cuda_extension(), bool)


def test_moe_gate_up_ptr_tables_zero_copy_and_cached() -> None:
    from arbi_kernels import moe as moe_mod

    n_exp, inter, k_in, r_bits = 4, 128, 128, 7
    gu_main, gu_scale = _rand_trellis(n_exp, n_out=2 * inter, k_in=k_in, r_bits=r_bits, seed=41)
    half_nt = gu_main.shape[1] // 2
    half_n = gu_scale.shape[1] // 2

    moe_mod._PTR_TABLE_CACHE.clear()
    g_w, g_s, u_w, u_s = moe_mod._gate_up_ptr_tables(gu_main, gu_scale)
    for e in range(n_exp):
        assert int(g_w[e]) == int(gu_main[e, :half_nt].data_ptr())
        assert int(u_w[e]) == int(gu_main[e, half_nt:].data_ptr())
        assert int(g_s[e]) == int(gu_scale[e, :half_n].data_ptr())
        assert int(u_s[e]) == int(gu_scale[e, half_n:].data_ptr())

    # Second call hits the bounded LRU cache and returns the exact same tensor objects.
    g_w2, g_s2, u_w2, u_s2 = moe_mod._gate_up_ptr_tables(gu_main, gu_scale)
    assert g_w2 is g_w
    assert g_s2 is g_s
    assert u_w2 is u_w
    assert u_s2 is u_s


def test_moe_ptr_table_cache_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from arbi_kernels import moe as moe_mod

    monkeypatch.setattr(moe_mod, "_PTR_TABLE_CACHE_MAX", 4)
    moe_mod._PTR_TABLE_CACHE.clear()
    tensors = [torch.empty((2, 4), dtype=torch.uint8) for _ in range(6)]
    for t in tensors:
        moe_mod._ptr_table(t)
    assert len(moe_mod._PTR_TABLE_CACHE) == 4
