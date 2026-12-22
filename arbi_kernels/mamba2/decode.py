# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party Mamba-2 SSD decode and multi-step verify scan kernels.

Dispatches to the vectorized CUDA kernels in ``arbi_kernels._C``
(``torch.ops.arbi_kernels.mamba2_ssd_decode`` and
``torch.ops.arbi_kernels.mamba2_ssd_verify_scan``) on CUDA, with a
numerically faithful pure-PyTorch fp32 reference on CPU or when the
compiled CUDA extension is unavailable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops


def _normalize_update_inputs(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
) -> tuple[
    bool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Normalize 2D/3D single-head and compact-broadcast inputs to canonical multi-head shapes."""
    has_heads = state.dim() > 3
    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    _, nheads, dim, dstate = state.shape
    total_tok = x.shape[0]
    if dt.dim() == 2:
        if has_heads and dt.shape == (total_tok, nheads):
            dt = dt.unsqueeze(-1).expand(total_tok, nheads, dim)
        else:
            dt = dt.unsqueeze(1)
    if A.dim() == 1:
        A = A[:, None, None].expand(nheads, dim, dstate)
    elif A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        if has_heads and D.shape == (nheads,):
            D = D[:, None].expand(nheads, dim)
        else:
            D = D.unsqueeze(0)
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if dt_bias is not None and dt_bias.dim() == 1:
        if has_heads and dt_bias.shape == (nheads,):
            dt_bias = dt_bias[:, None].expand(nheads, dim)
        else:
            dt_bias = dt_bias.unsqueeze(0)
    return has_heads, state, x, dt, A, B, C, D, z, dt_bias


def _mamba2_ssd_update_ref(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    state_batch_indices: torch.Tensor | None,
    dt_softplus: bool,
    steps: int,
    round_state_between_steps: bool,
) -> torch.Tensor:
    """Pure-PyTorch fp32 reference for single-step decode and multi-step verify scan."""
    _, nheads, dim, dstate = state.shape
    total_tok = x.shape[0]
    batch = total_tok // steps
    ngroups = B.shape[1]
    ratio = nheads // ngroups

    out = torch.empty_like(x)
    A_f = A.float()
    D_f = D.float() if D is not None else None
    dt_bias_f = dt_bias.float() if dt_bias is not None else None

    for b in range(batch):
        sb = b if state_batch_indices is None else int(state_batch_indices[b].item())
        tok0 = b * steps
        if sb < 0:
            out[tok0 : tok0 + steps].zero_()
            continue
        s = state[sb].float()  # (H, P, N)
        for t in range(steps):
            tok = tok0 + t
            x_t = x[tok].float()  # (H, P)
            dt_t = dt[tok].float()  # (H, P)
            if dt_bias_f is not None:
                dt_t = dt_t + dt_bias_f
            if dt_softplus:
                dt_t = torch.where(dt_t <= 20.0, F.softplus(dt_t), dt_t)
            dA = torch.exp(A_f * dt_t.unsqueeze(-1))  # (H, P, N)
            B_t = B[tok].float().repeat_interleave(ratio, dim=0)  # (H, N)
            C_t = C[tok].float().repeat_interleave(ratio, dim=0)  # (H, N)
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)  # (H, P, N)
            s = s * dA + dB * x_t.unsqueeze(-1)
            y_t = (s * C_t.unsqueeze(1)).sum(dim=-1)  # (H, P)
            if D_f is not None:
                y_t = y_t + x_t * D_f
            if z is not None:
                z_t = z[tok].float()
                y_t = y_t * (z_t * torch.sigmoid(z_t))
            out[tok] = y_t.to(x.dtype)
            if round_state_between_steps:
                s = s.to(state.dtype).float()
        state[sb].copy_(s.to(state.dtype))
    return out


def mamba2_ssd_decode(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    state_batch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """First-party vectorized Mamba-2 SSD decode step (in-place state update).

    Supports both full-rank ``(B, H, P)`` / ``(H, P, N)`` operands (matching
    ``selective_state_update``) and compact per-head ``(B, H)`` / ``(H,)``
    operands via zero-copy stride-0 broadcasts. CUDAGraph-safe.
    """
    has_heads, state_4d, x_3d, dt_3d, A_3d, B_3d, C_3d, D_2d, z_3d, dt_bias_2d = (
        _normalize_update_inputs(state, x, dt, A, B, C, D, z, dt_bias)
    )
    _, nheads, dim, dstate = state_4d.shape
    batch = x_3d.shape[0]
    ngroups = B_3d.shape[1]
    if x_3d.shape != (batch, nheads, dim):
        raise ValueError(f"Expected x shape {(batch, nheads, dim)}, got {tuple(x_3d.shape)}")
    if dt_3d.shape != x_3d.shape:
        raise ValueError(f"Expected dt shape {tuple(x_3d.shape)}, got {tuple(dt_3d.shape)}")
    if A_3d.shape != (nheads, dim, dstate):
        raise ValueError(f"Expected A shape {(nheads, dim, dstate)}, got {tuple(A_3d.shape)}")
    if nheads % ngroups != 0:
        raise ValueError(f"nheads={nheads} must be divisible by ngroups={ngroups}")
    if B_3d.shape != (batch, ngroups, dstate) or C_3d.shape != (batch, ngroups, dstate):
        raise ValueError(
            f"Expected B, C shape {(batch, ngroups, dstate)}, got {tuple(B_3d.shape)}, {tuple(C_3d.shape)}"
        )
    if state_batch_indices is not None and state_batch_indices.shape != (batch,):
        raise ValueError(
            f"Expected state_batch_indices shape {(batch,)}, got {tuple(state_batch_indices.shape)}"
        )

    ops = get_cuda_ops()
    if state_4d.is_cuda and ops is not None and hasattr(ops, "mamba2_ssd_decode"):
        out = torch.empty_like(x_3d)
        ops.mamba2_ssd_decode(
            state_4d,
            x_3d,
            dt_3d,
            A_3d,
            B_3d,
            C_3d,
            D_2d,
            z_3d,
            dt_bias_2d,
            state_batch_indices,
            bool(dt_softplus),
            out,
        )
    else:
        out = _mamba2_ssd_update_ref(
            state_4d,
            x_3d,
            dt_3d,
            A_3d,
            B_3d,
            C_3d,
            D_2d,
            z_3d,
            dt_bias_2d,
            state_batch_indices,
            bool(dt_softplus),
            steps=1,
            round_state_between_steps=False,
        )
    return out if has_heads else out.squeeze(1)


def mamba2_ssd_verify_scan(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    steps: int,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    state_batch_indices: torch.Tensor | None = None,
    round_state_between_steps: bool = True,
) -> torch.Tensor:
    """Fused multi-step (T = 1..8) Mamba-2 SSD verify scan for speculative decoding.

    Holds ``state`` in registers across all ``steps`` draft positions per batch
    row and writes the final state once, avoiding ``(T - 1)`` full state slab
    round-trips. ``x``, ``dt``, ``B``, ``C`` have leading dim ``B * steps``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    has_heads, state_4d, x_3d, dt_3d, A_3d, B_3d, C_3d, D_2d, z_3d, dt_bias_2d = (
        _normalize_update_inputs(state, x, dt, A, B, C, D, z, dt_bias)
    )
    if x_3d.shape[0] % steps != 0:
        raise ValueError(f"x.shape[0]={x_3d.shape[0]} not divisible by steps={steps}")

    ops = get_cuda_ops()
    if state_4d.is_cuda and ops is not None and hasattr(ops, "mamba2_ssd_verify_scan"):
        out = torch.empty_like(x_3d)
        ops.mamba2_ssd_verify_scan(
            state_4d,
            x_3d,
            dt_3d,
            A_3d,
            B_3d,
            C_3d,
            D_2d,
            z_3d,
            dt_bias_2d,
            state_batch_indices,
            bool(dt_softplus),
            int(steps),
            bool(round_state_between_steps),
            out,
        )
    else:
        out = _mamba2_ssd_update_ref(
            state_4d,
            x_3d,
            dt_3d,
            A_3d,
            B_3d,
            C_3d,
            D_2d,
            z_3d,
            dt_bias_2d,
            state_batch_indices,
            bool(dt_softplus),
            steps=int(steps),
            round_state_between_steps=bool(round_state_between_steps),
        )
    return out if has_heads else out.squeeze(1)


def selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    state_batch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in first-party replacement for ``mamba_ssm``'s ``selective_state_update``."""
    return mamba2_ssd_decode(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
    )


__all__ = [
    "mamba2_ssd_decode",
    "mamba2_ssd_verify_scan",
    "selective_state_update",
]
