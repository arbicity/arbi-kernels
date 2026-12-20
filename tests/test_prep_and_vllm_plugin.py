# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unit tests for ``prep_h128_int8`` and the vanilla vLLM backend plugin helpers."""

from __future__ import annotations

import pytest
import torch

import arbi_kernels as ak
from arbi_kernels.format import sylvester_had128
from arbi_kernels.vllm_plugin import (
    EXPLICIT_FORMAT_ALIASES,
    ArbiDenseBackend,
    _normalize_layer_prefixes,
    _parse_default_rate,
    register_format_backend,
)


@pytest.mark.parametrize("m_rows", [1, 16, 25, 32, 65, 130])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_prep_h128_int8_cpu_reference(m_rows: int, group_size: int) -> None:
    k_in = 256
    g = torch.Generator(device="cpu").manual_seed(1000 + m_rows * 10 + group_size)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g)

    a_i8, a_scale = ak.prep_h128_int8(x, group_size=group_size)
    assert a_i8.shape == (m_rows, k_in)
    assert a_i8.dtype == torch.int8
    assert int(a_i8.min()) >= -127 and int(a_i8.max()) <= 127

    expected_stride = (
        16
        if (group_size == 128 and m_rows <= 16)
        else 32
        if (group_size == 128 and m_rows <= 32)
        else ((m_rows + 3) & ~3)
    )
    assert a_scale.shape == (k_in // group_size, expected_stride)
    assert a_scale.dtype == torch.float32

    # Verify dequantized H_128(x) matches direct Sylvester Hadamard rotation within INT8 rounding.
    h128 = sylvester_had128(torch.device("cpu"))
    x_rot = (x.float().reshape(m_rows, k_in // 128, 128) @ h128).reshape(m_rows, k_in)
    deq = (
        a_i8.float().reshape(m_rows, k_in // group_size, group_size)
        * a_scale[:, :m_rows].t().unsqueeze(-1)
    ).reshape(m_rows, k_in)
    rel_err = float((deq - x_rot).norm() / x_rot.norm().clamp(min=1e-6))
    assert rel_err < 0.015, f"rel_err={rel_err:.5f} for M={m_rows}, G={group_size}"


def test_prep_h128_int8_3d_shape_and_validation() -> None:
    x = torch.randn((2, 5, 128), dtype=torch.bfloat16)
    a_i8, a_scale = ak.prep_h128_int8(x, group_size=128)
    assert a_i8.shape == (2, 5, 128)
    assert a_scale.shape == (1, 16)

    with pytest.raises(ValueError, match="group_size"):
        ak.prep_h128_int8(x, group_size=16)
    with pytest.raises(ValueError, match="divisible by 128"):
        ak.prep_h128_int8(torch.randn((2, 64), dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m_rows", [1, 16, 32, 128])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_prep_h128_int8_gpu_bit_exact_with_prep_group_int8(m_rows: int, group_size: int) -> None:
    if not ak.has_cuda_extension():
        pytest.skip("arbi_kernels._C not built")
    ops = torch.ops.arbi_kernels
    x = torch.randn((m_rows, 512), dtype=torch.bfloat16, device="cuda")
    a1, s1 = ops.prep_h128_int8(x, group_size)
    a2, s2 = ak.prep_h128_int8(x, group_size=group_size)
    a3 = torch.empty_like(a1)
    s3 = torch.empty_like(s1)
    empty = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    ops.prep_group_int8(0, x, empty, empty, 0.0, a3, s3)
    assert torch.equal(a1, a3)
    assert torch.equal(s1[:, :m_rows], s3[:, :m_rows])
    assert torch.equal(a1, a2)
    assert torch.equal(s1[:, :m_rows], s2[:, :m_rows])


def test_vllm_plugin_helpers() -> None:
    assert _parse_default_rate("trellis_2d_l16_r7") == 7
    assert _parse_default_rate("trellis_2d_l16_r8") == 8
    assert _parse_default_rate("trellis_2d_l16_r10") == 10
    assert _parse_default_rate(None) == 8

    cands = _normalize_layer_prefixes("language_model.model.layers.0.linear_attn.in_proj_ba")
    assert "model.language_model.layers.0.linear_attn.in_proj_ba" in cands
    assert "model.visual.blocks.0.attn.qkv" in _normalize_layer_prefixes("visual.blocks.0.attn.qkv")

    # Explicit format+kernel aliases registered alongside 'arbi'
    alias_names = [a for a, _ in EXPLICIT_FORMAT_ALIASES]
    assert alias_names == ["gguf_arbi", "awq_arbi", "exl3_arbi"]

    # Backend hook registration seam
    called: list[str] = []
    register_format_backend("dummy_test_hook", lambda: called.append("ok"))
    assert "dummy_test_hook" not in called  # not invoked until vLLM calls register()

    # ArbiDenseBackend CPU fallback matches linear_forward
    g = torch.Generator(device="cpu").manual_seed(7)
    w_main = torch.randint(0, 256, (8, 8, 16 * 8), dtype=torch.uint8, generator=g)
    w_scale = (torch.rand((128,), generator=g) * 0.02 + 0.005).to(torch.float16)
    x = torch.randn((3, 128), dtype=torch.bfloat16, generator=g)
    y_be = ArbiDenseBackend.apply(x, w_main, w_scale, r_bits=8, codebook=3, dual_had=True)
    y_ref = ak.linear_forward(x, w_main, w_scale, codebook="w20lloyd-tb", dual_had=True)
    assert torch.equal(y_be, y_ref)
