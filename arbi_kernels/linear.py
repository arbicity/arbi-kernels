# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Dense linear forward dispatching to compiled CUDA engines with PyTorch fallback."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.format import (
    CODEBOOK_W20LLOYD_TB,
    dequant_w20lloyd_tb,
    resolve_codebook_id,
)
from arbi_kernels.hooks import DispatchHooks

#: Supported ARBI trellis rates for compiled CUDA dense kernels.
DENSE_FAST_RATES: frozenset[int] = frozenset({6, 7, 8, 9, 10})
#: Maximum token rows for the low-batch tensor-core decode walk.
DENSE_DECODE_MAX_ROWS = 64

_DECODE_CTR_POOL: dict[tuple[str, int], torch.Tensor] = {}
_PREFILL_SCRATCH_POOL: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _decode_ctr(device: torch.device, bands: int) -> torch.Tensor:
    key = (str(device), bands)
    buf = _DECODE_CTR_POOL.get(key)
    if buf is None:
        buf = torch.zeros((bands,), dtype=torch.int32, device=device)
        _DECODE_CTR_POOL[key] = buf
    return buf


def _prefill_scratch(device: torch.device, max_tiles: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), max_tiles, 128)
    entry = _PREFILL_SCRATCH_POOL.get(key)
    if entry is None:
        partials = torch.empty((max_tiles, 128 * 128), dtype=torch.float32, device=device)
        done = torch.zeros((max_tiles,), dtype=torch.int32, device=device)
        entry = (partials, done)
        _PREFILL_SCRATCH_POOL[key] = entry
    return entry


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
    cb_id = resolve_codebook_id(codebook)
    target_dtype = out_dtype or x.dtype
    r_bits = int(w_main.shape[-1]) // 16 if w_main.ndim == 3 and w_main.shape[-1] % 16 == 0 else 0
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_out = int(w_scale.shape[-1])

    ops = get_cuda_ops() if x.is_cuda and w_main.is_cuda and w_scale.is_cuda else None
    can_cuda = (
        ops is not None
        and cb_id == CODEBOOK_W20LLOYD_TB
        and r_bits in DENSE_FAST_RATES
        and su is None
        and sv is None
        and k_in % 128 == 0
        and n_out % 128 == 0
        and w_scale.dtype == torch.float16
        and x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
    )

    if can_cuda and 1 <= m_rows <= DENSE_DECODE_MAX_ROWS and hasattr(ops, "arbi_dense_decode"):
        if hooks is not None:
            hooks.record_dispatch("arbi_dense_decode")
            hooks.record_site("arbi_dense", f"trellis_r{r_bits}", "i8_tc")
        x_c = x_2d.contiguous()
        out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
        bands = n_out // 128
        ctr = _decode_ctr(x.device, bands)
        ops.arbi_dense_decode(
            x_c,
            w_main.contiguous(),
            w_scale.contiguous(),
            ctr,
            out,
            r_bits,
            cb_id,
            dual_had,
            1 if ordered else 0,
        )
        return out.reshape(*orig_shape[:-1], n_out)

    if (
        can_cuda
        and m_rows > DENSE_DECODE_MAX_ROWS
        and x_2d.dtype == torch.bfloat16
        and target_dtype in (torch.bfloat16, torch.float16)
        and hasattr(ops, "prep_group_int8")
        and hasattr(ops, "dense_trellis_zerodrain")
    ):
        if hooks is not None:
            hooks.record_dispatch("arbi_dense_prefill")
            hooks.record_site("arbi_dense", f"trellis_r{r_bits}", "i8_streamk")
        x_c = x_2d.contiguous()
        s_stride = ((m_rows + 3) // 4) * 4
        a_i8 = torch.empty((m_rows, k_in), dtype=torch.int8, device=x.device)
        a_scale = torch.empty((k_in // 128, s_stride), dtype=torch.float32, device=x.device)
        empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=x.device)
        ops.prep_group_int8(0, x_c, empty_bf16, empty_bf16, 0.0, a_i8, a_scale)
        max_tiles = max(256, ((m_rows + 127) // 128) * (n_out // 128))
        partials, done = _prefill_scratch(x.device, max_tiles)
        out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
        ops.dense_trellis_zerodrain(
            a_i8,
            a_scale,
            w_main.contiguous(),
            w_scale.contiguous(),
            partials,
            done,
            out,
            r_bits,
            2,
            dual_had,
            cb_id,
        )
        return out.reshape(*orig_shape[:-1], n_out)

    # Verified PyTorch reference fallback (CPU, non-CUDA, or uncompiled extension)
    if hooks is not None:
        hooks.record_dispatch("reference_linear")
        hooks.record_site("arbi_dense", "exact", "f32_ref")
    if cb_id != CODEBOOK_W20LLOYD_TB:
        raise NotImplementedError(
            f"Reference linear currently implements codebook 3 (w20lloyd-tb), got {codebook!r}"
        )
    w = dequant_w20lloyd_tb(
        w_main,
        w_scale,
        dual_had=dual_had,
        unrotate=True,
        su=su,
        sv=sv,
        dtype=torch.float32,
    )
    return F.linear(x.float(), w).to(target_dtype)
