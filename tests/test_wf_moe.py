# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Parity, CUDAGraph bit-exactness, and fallback tests for unified WeightFormat BF16/FP16 & FP8 MoE."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import bf16_moe_forward, fp8_moe_forward, has_cuda_extension


def _ref_moe(
    x: torch.Tensor,
    weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_f32: torch.Tensor,
    w2_f32: torch.Tensor,
    *,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    t_rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    n_experts = w13_f32.shape[0]
    inter = w2_f32.shape[2]
    x_f = x.float()
    out = torch.zeros((t_rows, hidden), dtype=torch.float32, device=x.device)
    for t in range(t_rows):
        for q in range(top_k):
            e = int(topk_ids[t, q].item())
            if e < 0 or e >= n_experts:
                continue
            gu = F.linear(x_f[t : t + 1], w13_f32[e])
            if w13_bias is not None:
                gu = gu + w13_bias[e].float().unsqueeze(0)
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            dn = F.linear(mid, w2_f32[e]).squeeze(0)
            if w2_bias is not None:
                dn = dn + w2_bias[e].float()
            out[t] += float(weights[t, q].item()) * dn
    if shared is not None:
        out = out + shared.float()
    return out


def _assert_parity(actual: torch.Tensor, expected: torch.Tensor, *, rel_tol: float = 0.005) -> None:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    rel_l2 = float((a - b).norm().item() / max(b.norm().item(), 1e-8))
    assert cos >= 0.9999, f"cos={cos:.6f} < 0.9999 (rel_l2={rel_l2:.6f})"
    assert rel_l2 < rel_tol, f"rel_l2={rel_l2:.6f} >= {rel_tol} (cos={cos:.6f})"


def _make_fp8_quant(w_f32: torch.Tensor, mode: str, block_shape: tuple[int, int] = (128, 128)):
    e, n, k = w_f32.shape
    fp8_max = 448.0
    if mode == "per_tensor":
        amax = w_f32.abs().amax(dim=(1, 2)).clamp(min=1e-6)
        scale = (amax / fp8_max).to(torch.float32)
        q = (w_f32 / scale.reshape(e, 1, 1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        deq = q.float() * scale.reshape(e, 1, 1)
        return q, scale, deq
    if mode == "per_channel":
        amax = w_f32.abs().amax(dim=2).clamp(min=1e-6)
        scale = (amax / fp8_max).to(torch.float32)
        q = (w_f32 / scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        deq = q.float() * scale.unsqueeze(-1)
        return q, scale, deq
    bn, bk = block_shape
    nb = (n + bn - 1) // bn
    kb = (k + bk - 1) // bk
    w_pad = F.pad(w_f32, (0, kb * bk - k, 0, nb * bn - n))
    blocks = w_pad.reshape(e, nb, bn, kb, bk)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-6)
    scale = (amax / fp8_max).to(torch.float32)
    q_pad = (
        (blocks / scale.unsqueeze(2).unsqueeze(4)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    )
    q = q_pad.reshape(e, nb * bn, kb * bk)[:, :n, :k].contiguous()
    deq = (q_pad.float() * scale.unsqueeze(2).unsqueeze(4)).reshape(e, nb * bn, kb * bk)[:, :n, :k]
    return q, scale.contiguous(), deq.contiguous()


def test_cpu_bf16_and_fp8_fallback():
    torch.manual_seed(0)
    t_rows, hidden, inter, n_exp, top_k = 3, 64, 64, 4, 2
    x = torch.randn(t_rows, hidden, dtype=torch.bfloat16) * 0.5
    w13 = torch.randn(n_exp, 2 * inter, hidden, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(n_exp, hidden, inter, dtype=torch.bfloat16) * 0.1
    b13 = torch.randn(n_exp, 2 * inter, dtype=torch.bfloat16) * 0.05
    b2 = torch.randn(n_exp, hidden, dtype=torch.bfloat16) * 0.05
    shared = torch.randn(t_rows, hidden, dtype=torch.bfloat16) * 0.2
    topk_ids = torch.tensor([[0, 2], [1, -1], [3, 0]], dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn(t_rows, top_k), dim=-1)

    out_bf16 = bf16_moe_forward(
        x, topk_weights, topk_ids, w13, w2, w13_bias=b13, w2_bias=b2, shared=shared
    )
    ref_bf16 = _ref_moe(
        x, topk_weights, topk_ids, w13.float(), w2.float(), w13_bias=b13, w2_bias=b2, shared=shared
    )
    _assert_parity(out_bf16, ref_bf16)

    q13, s13, d13 = _make_fp8_quant(w13.float(), "per_tensor")
    q2, s2, d2 = _make_fp8_quant(w2.float(), "per_tensor")
    out_fp8 = fp8_moe_forward(x, topk_weights, topk_ids, q13, s13, q2, s2, shared=shared)
    ref_fp8 = _ref_moe(x, topk_weights, topk_ids, d13, d2, shared=shared)
    _assert_parity(out_fp8, ref_fp8)


_NEEDS_GPU = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_extension()),
    reason="CUDA GPU and compiled arbi_kernels extension required",
)


@_NEEDS_GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("t_rows", [1, 2, 8, 16, 48, 128])
@pytest.mark.parametrize("with_extras", [False, True])
def test_gpu_bf16_fp16_moe_parity(dtype: torch.dtype, t_rows: int, with_extras: bool):
    torch.manual_seed(42 + t_rows)
    dev = torch.device("cuda")
    hidden, inter, n_exp, top_k = 256, 256, 8, 2
    x = (torch.randn(t_rows, hidden, device=dev) * 0.25).to(dtype)
    w13 = (torch.randn(n_exp, 2 * inter, hidden, device=dev) * 0.08).to(dtype)
    w2 = (torch.randn(n_exp, hidden, inter, device=dev) * 0.08).to(dtype)
    b13 = (torch.randn(n_exp, 2 * inter, device=dev) * 0.03).to(dtype) if with_extras else None
    b2 = (torch.randn(n_exp, hidden, device=dev) * 0.03).to(dtype) if with_extras else None
    shared = (torch.randn(t_rows, hidden, device=dev) * 0.1).to(dtype) if with_extras else None

    logits = torch.randn(t_rows, n_exp, device=dev)
    topk_weights, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    if with_extras and t_rows >= 2:
        topk_ids[0, 1] = -1  # exercise off-rank EP sentinel

    out = bf16_moe_forward(
        x, topk_weights, topk_ids, w13, w2, w13_bias=b13, w2_bias=b2, shared=shared
    )
    ref = _ref_moe(
        x, topk_weights, topk_ids, w13.float(), w2.float(), w13_bias=b13, w2_bias=b2, shared=shared
    )
    _assert_parity(out, ref)


@_NEEDS_GPU
@pytest.mark.parametrize("scale_mode", ["per_tensor", "per_channel", "block128"])
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("t_rows", [1, 2, 8, 16, 48, 128])
def test_gpu_fp8_moe_parity(scale_mode: str, act_dtype: torch.dtype, t_rows: int):
    torch.manual_seed(100 + t_rows)
    dev = torch.device("cuda")
    hidden, inter, n_exp, top_k = 256, 256, 8, 2
    x = (torch.randn(t_rows, hidden, device=dev) * 0.25).to(act_dtype)
    w13_f = torch.randn(n_exp, 2 * inter, hidden, device=dev) * 0.08
    w2_f = torch.randn(n_exp, hidden, inter, device=dev) * 0.08
    q13, s13, d13 = _make_fp8_quant(w13_f, scale_mode)
    q2, s2, d2 = _make_fp8_quant(w2_f, scale_mode)
    shared = (torch.randn(t_rows, hidden, device=dev) * 0.1).to(act_dtype)

    logits = torch.randn(t_rows, n_exp, device=dev)
    topk_weights, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    if t_rows >= 2:
        topk_ids[0, 1] = -1

    block_shape = (128, 128) if scale_mode == "block128" else None
    out = fp8_moe_forward(
        x, topk_weights, topk_ids, q13, s13, q2, s2, block_shape=block_shape, shared=shared
    )
    ref = _ref_moe(x, topk_weights, topk_ids, d13, d2, shared=shared)
    _assert_parity(out, ref)


@_NEEDS_GPU
@pytest.mark.parametrize("t_rows", [1, 8, 48])
def test_gpu_wf_moe_cudagraph_bitexact(t_rows: int):
    torch.manual_seed(777 + t_rows)
    dev = torch.device("cuda")
    hidden, inter, n_exp, top_k = 256, 256, 8, 2
    x = (torch.randn(t_rows, hidden, device=dev) * 0.25).to(torch.bfloat16)
    w13 = (torch.randn(n_exp, 2 * inter, hidden, device=dev) * 0.08).to(torch.bfloat16)
    w2 = (torch.randn(n_exp, hidden, inter, device=dev) * 0.08).to(torch.bfloat16)
    q13, s13, _ = _make_fp8_quant(w13.float(), "block128")
    q2, s2, _ = _make_fp8_quant(w2.float(), "block128")
    logits = torch.randn(t_rows, n_exp, device=dev)
    topk_weights, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    topk_ids = topk_ids.to(torch.int32)

    # Warmup outside capture so scratch pool is allocated
    ref_bf16 = bf16_moe_forward(x, topk_weights, topk_ids, w13, w2)
    ref_fp8 = fp8_moe_forward(x, topk_weights, topk_ids, q13, s13, q2, s2, block_shape=(128, 128))
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_bf16 = bf16_moe_forward(x, topk_weights, topk_ids, w13, w2)
        cap_fp8 = fp8_moe_forward(
            x, topk_weights, topk_ids, q13, s13, q2, s2, block_shape=(128, 128)
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_bf16, ref_bf16), "BF16 MoE CUDAGraph replay not bit-exact"
    assert torch.equal(cap_fp8, ref_fp8), "FP8 MoE CUDAGraph replay not bit-exact"
