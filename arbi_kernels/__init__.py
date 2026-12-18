# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""arbi-kernels: Parameterized ARBI, GGUF, and EXL3 trellis inference kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels.format import (
    CODEBOOK_W20LLOYD_TB,
    FORMAT_VERSION,
    dequant_w20lloyd_tb,
    resolve_codebook_id,
)
from arbi_kernels.hooks import DispatchHooks

__all__ = [
    "FORMAT_VERSION",
    "DispatchHooks",
    "dequant",
    "linear_forward",
    "moe_forward",
]


@torch.no_grad()
def dequant(
    w_main: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    unrotate: bool = True,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed ARBI v4 trellis planes to dense weights."""
    cb_id = resolve_codebook_id(codebook)
    if cb_id != CODEBOOK_W20LLOYD_TB:
        raise NotImplementedError(
            f"Reference dequantizer currently implements codebook 3 (w20lloyd-tb), got {codebook!r}"
        )
    return dequant_w20lloyd_tb(
        w_main,
        w_scale,
        dual_had=dual_had,
        unrotate=unrotate,
        su=su,
        sv=sv,
        dtype=dtype,
    )


@torch.no_grad()
def linear_forward(
    x: torch.Tensor,
    w_main: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    ordered: bool = False,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Dense linear forward (dispatches to CUDA engines when built, else reference fallback)."""
    del ordered
    target_dtype = out_dtype or x.dtype
    if hooks is not None:
        hooks.record_dispatch("reference_linear")
        hooks.record_site("arbi_dense", "exact", "f32_ref")
    w = dequant(
        w_main,
        w_scale,
        codebook=codebook,
        dual_had=dual_had,
        unrotate=True,
        su=su,
        sv=sv,
        dtype=torch.float32,
    )
    return F.linear(x.float(), w).to(target_dtype)


@torch.no_grad()
def moe_forward(
    x: torch.Tensor,
    gate_up_main: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_main: torch.Tensor,
    down_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    activation: str = "silu",
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Routed MoE forward (dispatches to CUDA MoE engines when built, else reference fallback)."""
    if activation not in ("silu", "gelu"):
        raise ValueError(f"Unsupported activation={activation!r}; expected 'silu' or 'gelu'")
    if hooks is not None:
        hooks.record_dispatch("reference_moe")
        hooks.record_site("arbi_moe", "exact", "f32_ref")

    w_gu = dequant(
        gate_up_main, gate_up_scale, codebook=codebook, dual_had=dual_had, dtype=torch.float32
    )
    w_dn = dequant(down_main, down_scale, codebook=codebook, dual_had=dual_had, dtype=torch.float32)

    m_tokens, hidden = x.shape
    inter = w_gu.shape[1] // 2
    act_fn = F.silu if activation == "silu" else F.gelu
    x_f = x.float()
    out = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=x.device)
    for t in range(m_tokens):
        for k_idx in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k_idx].item())
            w_tok = float(topk_weights[t, k_idx].item())
            gu = F.linear(x_f[t : t + 1], w_gu[e])
            mid = act_fn(gu[:, :inter]) * gu[:, inter:]
            out[t] += w_tok * F.linear(mid, w_dn[e]).squeeze(0)
    return out.to(x.dtype)
