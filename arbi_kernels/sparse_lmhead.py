# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Grammar-masked sparse LM-head projection (CUDAGraph-safe, zero host sync)."""

from __future__ import annotations

import torch

from arbi_kernels._ext import get_cuda_ops

#: Default maximum allowed token count handled by the sparse LM-head fast path.
DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED = 8192


@torch.no_grad()
def bitmask_to_allowed_ids(
    bitmask: torch.Tensor,
    allowed_ids: torch.Tensor,
    num_allowed: torch.Tensor,
    *,
    vocab_size: int,
    max_allowed: int = DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED,
    active_flag: torch.Tensor | None = None,
) -> None:
    """Compact the union of allowed token IDs from a packed int32 grammar bitmask.

    CUDAGraph-safe and zero-host-sync. Writes ascending token IDs into
    ``allowed_ids[:count]`` and stores ``count`` into ``num_allowed[0]``
    (or ``max_allowed + 1`` on overflow, or ``-1`` when ``active_flag[0] == 0``).
    """
    ops = get_cuda_ops() if bitmask.is_cuda else None
    if ops is not None and hasattr(ops, "bitmask_to_allowed_ids"):
        ops.bitmask_to_allowed_ids(
            bitmask.contiguous(),
            allowed_ids,
            num_allowed,
            int(vocab_size),
            int(max_allowed),
            active_flag,
        )
        return

    # Reference fallback (CPU or uncompiled extension).
    if active_flag is not None and int(active_flag.reshape(-1)[0].item()) == 0:
        num_allowed.fill_(-1)
        return
    bm = bitmask.to(torch.int64)
    union = bm[0].clone()
    for m in range(1, bm.shape[0]):
        union |= bm[m]
    words = (int(vocab_size) + 31) // 32
    union = union[:words]
    shifts = torch.arange(32, device=bitmask.device, dtype=torch.int64)
    bits = ((union.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).reshape(-1)[: int(vocab_size)]
    idx = torch.nonzero(bits, as_tuple=False).reshape(-1).to(torch.int32)
    count = int(idx.numel())
    if count > int(max_allowed):
        num_allowed.fill_(int(max_allowed) + 1)
    else:
        if count > 0:
            allowed_ids[:count].copy_(idx)
        num_allowed.fill_(count)


@torch.no_grad()
def sparse_lmhead_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    allowed_ids: torch.Tensor,
    num_allowed: torch.Tensor,
    out: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    max_allowed: int = DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED,
) -> torch.Tensor:
    """Compute exact BF16/FP16 LM-head logits only on ``allowed_ids[:num_allowed]``.

    Fills disallowed columns with ``-inf`` and leaves ``out`` untouched when
    ``num_allowed[0] < 0`` or ``num_allowed[0] > max_allowed``.
    """
    ops = get_cuda_ops() if x.is_cuda else None
    if ops is not None and hasattr(ops, "sparse_lmhead_bf16"):
        ops.sparse_lmhead_bf16(
            x.contiguous(),
            weight.contiguous(),
            allowed_ids,
            num_allowed,
            out,
            bias.contiguous() if bias is not None else None,
            int(max_allowed),
        )
        return out

    # Reference fallback.
    n = int(num_allowed.reshape(-1)[0].item())
    if n < 0 or n > int(max_allowed):
        return out
    out.fill_(float("-inf"))
    if n == 0:
        return out
    ids = allowed_ids[:n].to(torch.long)
    w_sel = weight.index_select(0, ids)
    y = torch.matmul(x.float(), w_sel.float().t())
    if bias is not None:
        y = y + bias.index_select(0, ids).float().unsqueeze(0)
    out.index_copy_(1, ids, y.to(out.dtype))
    return out


@torch.no_grad()
def sparse_lmhead_nvfp4(
    x: torch.Tensor,
    w_code: torch.Tensor,
    w_scale: torch.Tensor,
    allowed_ids: torch.Tensor,
    num_allowed: torch.Tensor,
    out: torch.Tensor,
    *,
    w_gs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    max_allowed: int = DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED,
) -> torch.Tensor:
    """Compute exact NVFP4 W4A16 LM-head logits only on ``allowed_ids[:num_allowed]``.

    Fills disallowed columns with ``-inf`` and leaves ``out`` untouched when
    ``num_allowed[0] < 0`` or ``num_allowed[0] > max_allowed``.
    """
    ops = get_cuda_ops() if x.is_cuda else None
    if ops is not None and hasattr(ops, "sparse_lmhead_nvfp4"):
        ops.sparse_lmhead_nvfp4(
            x.contiguous(),
            w_code.contiguous(),
            w_scale.contiguous(),
            w_gs.contiguous() if w_gs is not None else None,
            allowed_ids,
            num_allowed,
            out,
            bias.contiguous() if bias is not None else None,
            float(alpha),
            int(max_allowed),
        )
        return out

    raise RuntimeError("sparse_lmhead_nvfp4 requires the compiled arbi_kernels CUDA extension")
