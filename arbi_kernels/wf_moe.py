# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unified WeightFormat BF16/FP16 & FP8 E4M3FN Fused MoE wrappers (decode & prefill)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops

_WF_MOE_SCRATCH_POOL: dict[str, dict[str, torch.Tensor]] = {}


def _wf_moe_scratch(
    device: torch.device,
    *,
    t_rows: int,
    top_k: int,
    hidden: int,
    inter: int,
    n_experts: int,
    need_x_f16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return growing per-device scratch buffers (CUDAGraph-safe once warmed to max shape)."""
    key = str(device)
    pool = _WF_MOE_SCRATCH_POOL.setdefault(key, {})
    slots = max(1, t_rows * top_k)
    max_tiles = min(slots, n_experts + slots // 8)
    need_i32 = 3 * max_tiles + 2 * slots + 1
    need_h_mid = slots * inter
    need_slot_out = slots * hidden
    need_x = max(1, t_rows * hidden) if need_x_f16 else 1

    i32 = pool.get("i32")
    if i32 is None or i32.numel() < need_i32:
        i32 = torch.empty((need_i32,), dtype=torch.int32, device=device)
        pool["i32"] = i32

    x_f16 = pool.get("x_f16")
    if x_f16 is None or x_f16.numel() < need_x:
        x_f16 = torch.empty((need_x,), dtype=torch.float16, device=device)
        pool["x_f16"] = x_f16

    h_mid = pool.get("h_mid")
    if h_mid is None or h_mid.numel() < need_h_mid:
        h_mid = torch.empty((need_h_mid,), dtype=torch.bfloat16, device=device)
        pool["h_mid"] = h_mid

    slot_out = pool.get("slot_out")
    if slot_out is None or slot_out.numel() < need_slot_out:
        slot_out = torch.empty((need_slot_out,), dtype=torch.bfloat16, device=device)
        pool["slot_out"] = slot_out

    return i32, x_f16, h_mid, slot_out


def _apply_activation_ref(
    g: torch.Tensor, u: torch.Tensor, act: int, p0: float, p1: float
) -> torch.Tensor:
    if act == 3:
        sg = p0 * torch.tanh(g / p0)
        su = p1 * torch.tanh(u / p1)
        return sg * torch.sigmoid(g) * su
    if act in (4, 5):
        gc = g.clamp(max=p0)
        uc = u.clamp(min=-p0, max=p0)
        return gc * torch.sigmoid(p1 * gc) * (uc + (1.0 if act == 5 else 0.0))
    return F.silu(g) * u


def _dequant_fp8_ref(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    w_f = w_fp8.to(torch.float32)
    e, n, k = w_f.shape
    sc = w_scale.to(torch.float32)
    if block_n > 0 and block_k > 0:
        bn = (n + block_n - 1) // block_n
        bk = (k + block_k - 1) // block_k
        sc_exp = (
            sc.reshape(e, bn, 1, bk, 1)
            .expand(e, bn, block_n, bk, block_k)
            .reshape(e, bn * block_n, bk * block_k)[:, :n, :k]
        )
        return w_f * sc_exp
    if sc.dim() == 2 and sc.shape[1] == n:
        return w_f * sc.unsqueeze(-1)
    return w_f * sc.reshape(e, 1, 1)


def _reference_moe_forward(
    x: torch.Tensor,
    weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_f32: torch.Tensor,
    w2_f32: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    shared: torch.Tensor | None,
    act: int,
    p0: float,
    p1: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    t_rows, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[1])
    n_experts = int(w13_f32.shape[0])
    inter = int(w2_f32.shape[2])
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
            mid = _apply_activation_ref(gu[:, :inter], gu[:, inter:], act, p0, p1)
            dn = F.linear(mid, w2_f32[e]).squeeze(0)
            if w2_bias is not None:
                dn = dn + w2_bias[e].float()
            out[t] += float(weights[t, q].item()) * dn
    if shared is not None:
        out = out + shared.float()
    return out.to(out_dtype)


@torch.no_grad()
def bf16_moe_forward(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
    act: int = 0,
    p0: float = 0.0,
    p1: float = 0.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Unified WeightFormat BF16/FP16 dense Fused MoE forward (decode & prefill)."""
    dst_dtype = x.dtype if out_dtype is None else out_dtype
    t_rows, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[1])
    n_experts = int(w13.shape[0])
    inter = int(w2.shape[2])

    ops = get_cuda_ops() if (x.is_cuda and w13.is_cuda and w2.is_cuda) else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "bf16_moe_forward")
        and w13.dtype in (torch.bfloat16, torch.float16)
        and w2.dtype == w13.dtype
        and x.dtype == w13.dtype
        and n_experts <= 512
        and top_k <= 32
        and (
            (t_rows == 1 and hidden % 16 == 0 and inter % 16 == 0)
            or (hidden % 64 == 0 and inter % 64 == 0)
        )
    )
    if can_cuda:
        x_c = x.contiguous()
        w_c = topk_weights.to(torch.float32).contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        w13_c = w13.contiguous()
        w2_c = w2.contiguous()
        b13_c = None if w13_bias is None else w13_bias.contiguous()
        b2_c = None if w2_bias is None else w2_bias.contiguous()
        sh_c = None if shared is None else shared.to(dst_dtype).contiguous()
        i32, _, h_mid, slot_out = _wf_moe_scratch(
            x.device,
            t_rows=t_rows,
            top_k=top_k,
            hidden=hidden,
            inter=inter,
            n_experts=n_experts,
            need_x_f16=False,
        )
        out = torch.empty((t_rows, hidden), dtype=dst_dtype, device=x.device)
        ops.bf16_moe_forward(
            x_c,
            w_c,
            ids_c,
            w13_c,
            w2_c,
            b13_c,
            b2_c,
            sh_c,
            i32,
            h_mid,
            slot_out,
            out,
            int(act),
            float(p0),
            float(p1),
        )
        return out

    return _reference_moe_forward(
        x,
        topk_weights,
        topk_ids,
        w13.float(),
        w2.float(),
        w13_bias,
        w2_bias,
        shared,
        act,
        p0,
        p1,
        dst_dtype,
    )


@torch.no_grad()
def fp8_moe_forward(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    block_shape: tuple[int, int] | list[int] | None = None,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
    act: int = 0,
    p0: float = 0.0,
    p1: float = 0.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Unified WeightFormat FP8 E4M3FN Fused MoE forward (per-tensor, per-channel, block-128x128)."""
    dst_dtype = x.dtype if out_dtype is None else out_dtype
    t_rows, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[1])
    n_experts = int(w13.shape[0])
    inter = int(w2.shape[2])
    block_n = int(block_shape[0]) if block_shape is not None else 0
    block_k = int(block_shape[1]) if block_shape is not None else 0

    ops = get_cuda_ops() if (x.is_cuda and w13.is_cuda and w2.is_cuda) else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "fp8_moe_forward")
        and x.dtype in (torch.bfloat16, torch.float16)
        and w13.element_size() == 1
        and w2.element_size() == 1
        and n_experts <= 512
        and top_k <= 32
        and (block_k == 0 or block_k % 128 == 0)
        and (
            (t_rows == 1 and hidden % 16 == 0 and inter % 16 == 0)
            or (hidden % 128 == 0 and inter % 128 == 0)
        )
    )
    if can_cuda:
        x_c = x.contiguous()
        w_c = topk_weights.to(torch.float32).contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        w13_c = w13.contiguous()
        w2_c = w2.contiguous()
        s13_c = w13_scale.to(torch.float32).contiguous()
        s2_c = w2_scale.to(torch.float32).contiguous()
        b13_c = None if w13_bias is None else w13_bias.contiguous()
        b2_c = None if w2_bias is None else w2_bias.contiguous()
        sh_c = None if shared is None else shared.to(dst_dtype).contiguous()
        i32, x_f16, h_mid, slot_out = _wf_moe_scratch(
            x.device,
            t_rows=t_rows,
            top_k=top_k,
            hidden=hidden,
            inter=inter,
            n_experts=n_experts,
            need_x_f16=(x.dtype == torch.bfloat16),
        )
        out = torch.empty((t_rows, hidden), dtype=dst_dtype, device=x.device)
        ops.fp8_moe_forward(
            x_c,
            w_c,
            ids_c,
            w13_c,
            s13_c,
            w2_c,
            s2_c,
            b13_c,
            b2_c,
            sh_c,
            i32,
            x_f16,
            h_mid,
            slot_out,
            out,
            block_n,
            block_k,
            int(act),
            float(p0),
            float(p1),
        )
        return out

    w13_f = _dequant_fp8_ref(w13, w13_scale, block_n, block_k)
    w2_f = _dequant_fp8_ref(w2, w2_scale, block_n, block_k)
    return _reference_moe_forward(
        x,
        topk_weights,
        topk_ids,
        w13_f,
        w2_f,
        w13_bias,
        w2_bias,
        shared,
        act,
        p0,
        p1,
        dst_dtype,
    )
