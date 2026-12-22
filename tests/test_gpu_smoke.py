# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""GPU smoke and parity tests for the compiled ``arbi_kernels._C`` CUDA extension."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import (
    DispatchHooks,
    dequant,
    has_cuda_extension,
    linear_forward,
    moe_forward,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for arbi_kernels._C smoke tests"
)


def _rand_trellis_cuda(
    *batch: int, n_out: int, k_in: int, r_bits: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_main = torch.randint(
        0, 256, (*batch, n_out // 16, k_in // 16, 16 * r_bits), dtype=torch.uint8, generator=g
    ).cuda()
    w_scale = (torch.rand((*batch, n_out), generator=g) * 0.02 + 0.005).to(torch.float16).cuda()
    return w_main, w_scale


def _rel_l2_and_cos(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = float((a - e).norm() / e.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return rel_l2, cos


def test_cuda_extension_loaded() -> None:
    assert has_cuda_extension(), "Compiled arbi_kernels._C CUDA extension failed to load"


@pytest.mark.parametrize("r_bits", [7, 8])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("m_rows", "expected_path"),
    [
        (1, "arbi_dense_decode"),
        (8, "arbi_dense_decode"),
        (128, "arbi_dense_prefill"),
    ],
)
def test_linear_forward_gpu_parity(
    r_bits: int, x_dtype: torch.dtype, m_rows: int, expected_path: str
) -> None:
    k_in, n_out = 512, 512
    w_main, w_scale = _rand_trellis_cuda(
        n_out=n_out, k_in=k_in, r_bits=r_bits, seed=100 + r_bits * 10 + m_rows
    )
    g = torch.Generator(device="cpu").manual_seed(200 + r_bits * 10 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=x_dtype, generator=g).cuda()

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y = linear_forward(
        x,
        w_main,
        w_scale,
        codebook="w20lloyd-tb",
        dual_had=True,
        out_dtype=x_dtype,
        hooks=hooks,
    )
    torch.cuda.synchronize()

    assert paths == [expected_path], f"Expected CUDA dispatch {expected_path}, got {paths}"
    assert y.shape == (m_rows, n_out)
    assert y.dtype == x_dtype

    w_ref = dequant(w_main, w_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.03, (
        f"linear_forward {expected_path} R={r_bits} M={m_rows}: rel_l2={rel_l2:.5f}"
    )
    assert cos > 0.999, f"linear_forward {expected_path} R={r_bits} M={m_rows}: cos={cos:.6f}"


@pytest.mark.parametrize("r_bits", [7, 8])
@pytest.mark.parametrize(
    ("m_tokens", "expected_path"),
    [
        (4, "arbi_moe_decode"),
        (48, "arbi_moe_prefill"),
    ],
)
def test_moe_forward_gpu_parity(r_bits: int, m_tokens: int, expected_path: str) -> None:
    n_exp, top_k, hidden, inter = 4, 2, 512, 512
    gu_main, gu_scale = _rand_trellis_cuda(
        n_exp, n_out=2 * inter, k_in=hidden, r_bits=r_bits, seed=300 + r_bits * 10 + m_tokens
    )
    dn_main, dn_scale = _rand_trellis_cuda(
        n_exp, n_out=hidden, k_in=inter, r_bits=r_bits, seed=400 + r_bits * 10 + m_tokens
    )
    g = torch.Generator(device="cpu").manual_seed(500 + r_bits * 10 + m_tokens)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).cuda()
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int64) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int64) + 1) % n_exp,
        ],
        dim=1,
    ).cuda()
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    topk_weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.bfloat16).cuda()

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y = moe_forward(
        x,
        gu_main,
        gu_scale,
        dn_main,
        dn_scale,
        topk_ids,
        topk_weights,
        codebook="w20lloyd-tb",
        dual_had=True,
        activation="silu",
        hooks=hooks,
    )
    torch.cuda.synchronize()

    assert paths == [expected_path], f"Expected CUDA dispatch {expected_path}, got {paths}"
    assert y.shape == (m_tokens, hidden)
    assert y.dtype == torch.bfloat16

    w_gu = dequant(gu_main, gu_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    w_dn = dequant(dn_main, dn_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    x_f = x.float()
    y_ref = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=x.device)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            w_tok = float(topk_weights[t, k_idx].item())
            gu = F.linear(x_f[t : t + 1], w_gu[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += w_tok * F.linear(mid, w_dn[e]).squeeze(0)

    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.04, (
        f"moe_forward {expected_path} R={r_bits} M={m_tokens}: rel_l2={rel_l2:.5f}"
    )
    assert cos > 0.998, f"moe_forward {expected_path} R={r_bits} M={m_tokens}: cos={cos:.6f}"


@pytest.mark.parametrize("r_bits", [8, 10])
@pytest.mark.parametrize("m_rows", [32, 64, 128, 256])
@pytest.mark.parametrize("dual_had", [True, False])
def test_dense_trellis_short_prefill_variants_parity(
    r_bits: int, m_rows: int, dual_had: bool
) -> None:
    """Verify Arm A (nt128) & Arm B (transposed 32/64) variants match legacy zerodrain and FP32 ref."""
    if not has_cuda_extension():
        pytest.skip("arbi_kernels._C not built")
    ops = torch.ops.arbi_kernels
    k_in, n_out = 512, 512
    w_main, w_scale = _rand_trellis_cuda(
        n_out=n_out, k_in=k_in, r_bits=r_bits, seed=700 + r_bits * 17 + m_rows
    )
    g = torch.Generator(device="cpu").manual_seed(800 + r_bits * 17 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()
    a_i8, a_blk = ops.prep_h128_int8(x, 128)
    a_row = (torch.rand((m_rows,), generator=g) * 0.02 + 0.005).cuda()
    partials = torch.zeros((512, 128 * 128), dtype=torch.float32, device="cuda")
    done = torch.zeros((512,), dtype=torch.int32, device="cuda")

    for a_sc in (a_blk, a_row):
        y_legacy = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device="cuda")
        ops.dense_trellis_zerodrain_variant(
            a_i8, a_sc, w_main, w_scale, partials, done, y_legacy, r_bits, 2, dual_had, 3, 1
        )
        for variant in (0, 2, 3, 4, 5, 6, 7):
            y = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device="cuda")
            ops.dense_trellis_zerodrain_variant(
                a_i8, a_sc, w_main, w_scale, partials, done, y, r_bits, 2, dual_had, 3, variant
            )
            rel_l2, cos = _rel_l2_and_cos(y, y_legacy)
            assert rel_l2 < 0.005, (
                f"variant={variant} R={r_bits} M={m_rows} dh={dual_had} scale_dim={a_sc.dim()}: "
                f"rel_l2={rel_l2:.6f}"
            )
            assert cos > 0.9999, f"variant={variant}: cos={cos:.6f}"
