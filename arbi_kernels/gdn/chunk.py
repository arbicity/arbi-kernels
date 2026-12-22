# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party forward-only GDN (``chunk_gated_delta_rule``) prefill orchestrator.

Zero ``fla`` / ``fla-core`` imports. Pipeline:
1. Optional fused Q/K L2-norm + strided post-conv materialization (1 launch)
2. Fused chunk-local cumsum + KKT + true-fp32 block-16 triangular solve + W/U (1 launch)
3. Fused chunk-local cumsum + state-walk + output emission + optional savepoint emit (1 launch)

Total: 3 launches (2 when Q/K are pre-normalized), zero ``g_cumsum`` DRAM tensor,
zero ``A_inv`` DRAM tensor, zero ``h`` / ``v_new`` DRAM tensors.
"""

from __future__ import annotations

import torch

from arbi_kernels.gdn._ho_fused import GDN_CHUNK_SIZE, gdn_ho_fused_fwd
from arbi_kernels.gdn._l2norm import gdn_qkv_l2norm_fwd
from arbi_kernels.gdn._wy import _HAS_TRITON, gdn_fused_wy_fwd
from arbi_kernels.gdn.recurrent import _recurrent_pytorch_oracle


def prepare_chunk_indices(
    cu_seqlens: torch.Tensor,
    chunk_size: int = GDN_CHUNK_SIZE,
    *,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build ``(NT, 2)`` ``(seq_idx, chunk_in_seq)`` index table for varlen chunks.

    Uses ``cu_seqlens_cpu`` when provided to avoid a blocking GPU->CPU sync.
    """
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    if src.is_cuda:
        # Pure-device construction without D2H sync when cu_seqlens_cpu is absent
        # isn't possible if NT is unknown on host; use lengths on CPU cleanly.
        lengths = (src[1:] - src[:-1]).tolist()
    else:
        lengths = (src[1:] - src[:-1]).tolist()

    pairs: list[tuple[int, int]] = []
    for seq_idx, length in enumerate(lengths):
        n_chunks = (int(length) + chunk_size - 1) // chunk_size
        for c_idx in range(n_chunks):
            pairs.append((seq_idx, c_idx))

    if not pairs:
        return torch.empty((0, 2), dtype=torch.int32, device=cu_seqlens.device)
    return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device)


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    o_out: torch.Tensor | None = None,
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    bv_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """First-party forward-only chunked Gated Delta Rule prefill.

    Drop-in compatible with ``fla_vendored.chunk_gated_delta_rule_inference_fwd``
    and ``fla.ops.gated_delta_rule.chunk_gated_delta_rule`` (forward-only,
    CUDAGraph-capture-safe when ``chunk_indices`` is precomputed or
    ``cu_seqlens is None``).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4-D, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if q.shape != k.shape:
        raise ValueError(
            f"q and k must have identical shapes, got {tuple(q.shape)} vs {tuple(k.shape)}"
        )
    B, T, H, K = q.shape
    HV = v.shape[2]
    if HV % H != 0:
        raise ValueError(f"HV ({HV}) must be divisible by H ({H})")
    if cu_seqlens is not None and B != 1:
        raise ValueError(f"Batch size must be 1 when cu_seqlens is provided, got B={B}")
    if (
        cu_seqlens is not None
        and initial_state is not None
        and state_indices is None
        and int(initial_state.shape[0]) != int(cu_seqlens.numel()) - 1
    ):
        raise ValueError(
            f"initial_state batch ({initial_state.shape[0]}) must match "
            f"len(cu_seqlens) - 1 ({int(cu_seqlens.numel()) - 1})"
        )

    if scale is None:
        scale = float(K) ** -0.5

    # CPU or non-Triton fallback: exact fp32 recurrence oracle.
    if not (_HAS_TRITON and q.is_cuda) or K > 128 or q.dtype not in (torch.bfloat16, torch.float16):
        out, ht = _recurrent_pytorch_oracle(
            q,
            k,
            v,
            g,
            beta,
            scale=float(scale),
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            snapshot_out=None,
            state_indices=state_indices,
        )
        if o_out is not None:
            o_out.copy_(out)
            out = o_out
        return out.to(q.dtype), ht

    # Stage 1: optional fused Q/K L2-norm + contiguous materialization.
    if use_qk_l2norm_in_kernel:
        q, k, v = gdn_qkv_l2norm_fwd(q, k, v)
    else:
        if not q.is_contiguous():
            q = q.contiguous()
        if not k.is_contiguous():
            k = k.contiguous()
        if not v.is_contiguous():
            v = v.contiguous()

    if not g.is_contiguous():
        g = g.contiguous()
    if not beta.is_contiguous():
        beta = beta.contiguous()
    if state_indices is None and initial_state is not None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(
            cu_seqlens, GDN_CHUNK_SIZE, cu_seqlens_cpu=cu_seqlens_cpu
        )

    # Stage 2: fused cumsum + KKT + fp32 triangular solve + WY (W, U).
    w, u = gdn_fused_wy_fwd(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    # Stage 3: fused cumsum + state-walk + output emission.
    o, final_state = gdn_ho_fused_fwd(
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        scale=float(scale),
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        o_out=o_out,
        emit_chunk=emit_chunk,
        emit_out=emit_out,
        state_indices=state_indices,
        bv_override=bv_override,
    )
    return o.to(q.dtype), final_state
