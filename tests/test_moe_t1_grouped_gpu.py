# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City
"""GPU parity tests for grouped-expert M=2..8 MoE decode (arbi_moe_decode_t1_dp4a)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import dequant, moe_forward
from arbi_kernels._ext import get_cuda_ops, has_cuda_extension
from arbi_kernels.moe import _decode_scratch, _ptr_table, _split_gate_up

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for MoE T1 grouped parity tests"
)


def _rand_trellis_cuda(
    *batch: int, n_out: int, k_in: int, r_bits: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    main = torch.randint(
        0, 256, (*batch, n_out // 16, k_in // 16, 16 * r_bits), dtype=torch.uint8, generator=g
    ).cuda()
    scale = (
        (torch.rand((*batch, n_out), dtype=torch.float32, generator=g) * 0.04 + 0.005)
        .to(torch.float16)
        .cuda()
    )
    return main, scale


def _rel_l2_and_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    rel = float(torch.linalg.vector_norm(af - bf) / (torch.linalg.vector_norm(bf) + 1e-12))
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)))
    return rel, cos


@pytest.mark.parametrize("r_bits", [6, 8, 10])
@pytest.mark.parametrize("m_tokens", [1, 2, 4, 8])
@pytest.mark.parametrize("pattern", ["correlated", "disjoint", "all_same", "inactive_ep"])
def test_moe_t1_grouped_routing_patterns(r_bits: int, m_tokens: int, pattern: str) -> None:
    assert has_cuda_extension()
    ops = get_cuda_ops()
    assert ops is not None

    n_exp, top_k, hidden, inter = 64, 4, 512, 256
    gu_main, gu_scale = _rand_trellis_cuda(
        n_exp, n_out=2 * inter, k_in=hidden, r_bits=r_bits, seed=101 + r_bits
    )
    dn_main, dn_scale = _rand_trellis_cuda(
        n_exp, n_out=hidden, k_in=inter, r_bits=r_bits, seed=202 + r_bits
    )
    g = torch.Generator(device="cpu").manual_seed(303 + m_tokens)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).cuda()

    if pattern == "correlated":
        # Tokens share top-1 and top-2 experts heavily, mimicking speculative verify.
        ids = torch.zeros((m_tokens, top_k), dtype=torch.int64)
        for t in range(m_tokens):
            ids[t, 0] = 3
            ids[t, 1] = 7 if t % 2 == 0 else 11
            ids[t, 2] = 15 + (t % 3)
            ids[t, 3] = 20 + t
    elif pattern == "disjoint":
        ids = torch.arange(m_tokens * top_k, dtype=torch.int64).reshape(m_tokens, top_k) % n_exp
    elif pattern == "all_same":
        # Every slot hits expert 5 (even duplicate within same token -> tests >8 split if slots>8).
        ids = torch.full((m_tokens, top_k), 5, dtype=torch.int64)
    else:  # inactive_ep
        ids = torch.arange(m_tokens * top_k, dtype=torch.int64).reshape(m_tokens, top_k) % n_exp
    topk_ids = ids.cuda()

    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    if pattern == "inactive_ep":
        # Zero out all weights on row 0 and half on other rows to test inactive-slot handling.
        raw_w[0, :] = 0.0
        if m_tokens > 1:
            raw_w[1:, 0] = 0.0
    topk_weights = (raw_w / (raw_w.sum(dim=1, keepdim=True) + 1e-6)).to(torch.bfloat16).cuda()
    if pattern == "inactive_ep":
        topk_weights[0, :] = 0.0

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
    )
    torch.cuda.synchronize()

    w_gu = dequant(gu_main, gu_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    w_dn = dequant(dn_main, dn_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    x_f = x.float()
    y_ref = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=x.device)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            w_tok = float(topk_weights[t, k_idx].item())
            if w_tok == 0.0:
                continue
            gu = F.linear(x_f[t : t + 1], w_gu[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += w_tok * F.linear(mid, w_dn[e]).squeeze(0)

    if pattern == "inactive_ep":
        assert torch.allclose(y[0].float(), torch.zeros_like(y[0].float()), atol=1e-6)
        if m_tokens > 1:
            rel_l2, cos = _rel_l2_and_cos(y[1:], y_ref[1:])
            assert rel_l2 < 0.04 and cos > 0.998, f"rel_l2={rel_l2:.5f}, cos={cos:.6f}"
    else:
        rel_l2, cos = _rel_l2_and_cos(y, y_ref)
        assert rel_l2 < 0.04 and cos > 0.998, (
            f"R={r_bits} M={m_tokens} {pattern}: rel_l2={rel_l2:.5f}, cos={cos:.6f}"
        )


@pytest.mark.parametrize("m_tokens", [2, 4, 8])
def test_moe_t1_grouped_fused_shared_and_cudagraph(m_tokens: int) -> None:
    """Verify fused shared expert (R_sh=10, sh_gate_w, residual) + CUDA graph capture."""
    assert has_cuda_extension()
    ops = get_cuda_ops()
    assert ops is not None

    n_exp, top_k, hidden, inter, inter_sh = 32, 8, 512, 256, 256
    r_routed, r_sh = 8, 10
    gu_main, gu_scale = _rand_trellis_cuda(
        n_exp, n_out=2 * inter, k_in=hidden, r_bits=r_routed, seed=701
    )
    dn_main, dn_scale = _rand_trellis_cuda(
        n_exp, n_out=hidden, k_in=inter, r_bits=r_routed, seed=702
    )
    sh_gu_main, sh_gu_scale = _rand_trellis_cuda(
        n_out=2 * inter_sh, k_in=hidden, r_bits=r_sh, seed=703
    )
    sh_dn_main, sh_dn_scale = _rand_trellis_cuda(n_out=hidden, k_in=inter_sh, r_bits=r_sh, seed=704)

    g = torch.Generator(device="cpu").manual_seed(705 + m_tokens)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).cuda()
    res = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).cuda()
    sh_gate_w = (torch.randn((hidden,), dtype=torch.bfloat16, generator=g) * 0.05).cuda()

    ids = torch.zeros((m_tokens, top_k), dtype=torch.int64)
    for t in range(m_tokens):
        ids[t] = torch.tensor(
            [0, 1, 2, 3, (4 + t) % n_exp, (8 + t) % n_exp, (12 + t // 2) % n_exp, (16 + t) % n_exp]
        )
    sel = ids.cuda().contiguous()
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    rw = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.bfloat16).cuda().contiguous()

    g_main, g_scale, u_main, u_scale = _split_gate_up(gu_main, gu_scale)
    sh_g_main = sh_gu_main[: inter_sh // 16].contiguous()
    sh_g_scale = sh_gu_scale[:inter_sh].contiguous()
    sh_u_main = sh_gu_main[inter_sh // 16 :].contiguous()
    sh_u_scale = sh_gu_scale[inter_sh:].contiguous()

    sc = _decode_scratch(x.device, m_tokens * top_k, inter, hidden)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=x.device)
    g_ptrs = _ptr_table(g_main)
    gs_ptrs = _ptr_table(g_scale)
    u_ptrs = _ptr_table(u_main)
    us_ptrs = _ptr_table(u_scale)
    d_ptrs = _ptr_table(dn_main.contiguous())
    ds_ptrs = _ptr_table(dn_scale.contiguous())

    def _call():
        ops.arbi_moe_decode(
            x,
            sel,
            rw,
            -1,
            -1,
            hidden,
            g_ptrs,
            gs_ptrs,
            u_ptrs,
            us_ptrs,
            d_ptrs,
            ds_ptrs,
            r_routed,
            r_routed,
            r_routed,
            3,
            True,
            0,
            True,
            sc["part_a"],
            sc["act32"],
            sc["peak"],
            sc["part_b"],
            sc["ctr"],
            out,
            None,
            None,
            True,
            0,
            0,
            0.0,
            0.0,
            0,
            0,
            res,
            sh_g_main,
            sh_g_scale,
            sh_u_main,
            sh_u_scale,
            sh_dn_main.contiguous(),
            sh_dn_scale.contiguous(),
            sh_gate_w,
            r_sh,
            True,
        )

    # Eager call (initializes workspace) + CUDA graph capture & replay
    _call()
    torch.cuda.synchronize()
    out_eager = out.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    # Graph replay must match eager closely (atomicAdd order may differ by ~1 ULP in bf16)
    rel_g, cos_g = _rel_l2_and_cos(out, out_eager)
    assert rel_g < 0.005 and cos_g > 0.9999, (
        f"CUDA graph mismatch: rel={rel_g:.6f}, cos={cos_g:.6f}"
    )

    # Reference comparison
    w_gu = dequant(gu_main, gu_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    w_dn = dequant(dn_main, dn_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32)
    w_sh_gu = dequant(
        sh_gu_main, sh_gu_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32
    )
    w_sh_dn = dequant(
        sh_dn_main, sh_dn_scale, codebook="w20lloyd-tb", dual_had=True, dtype=torch.float32
    )
    x_f = x.float()
    y_ref = res.float().clone()
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(sel[t, k_idx].item())
            wt = float(rw[t, k_idx].item())
            gu = F.linear(x_f[t : t + 1], w_gu[e])
            y_ref[t] += wt * F.linear(F.silu(gu[:, :inter]) * gu[:, inter:], w_dn[e]).squeeze(0)
        sh_gu = F.linear(x_f[t : t + 1], w_sh_gu)
        sh_gate = torch.sigmoid(torch.dot(x_f[t], sh_gate_w.float()))
        y_ref[t] += sh_gate * F.linear(
            F.silu(sh_gu[:, :inter_sh]) * sh_gu[:, inter_sh:], w_sh_dn
        ).squeeze(0)

    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.04 and cos > 0.998, (
        f"M={m_tokens} fused shared: rel_l2={rel_l2:.5f}, cos={cos:.6f}"
    )
