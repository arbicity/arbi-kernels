# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Fused Q/K L2-normalization and strided post-conv materialization for GDN prefill."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _gdn_qk_l2norm_kernel(
        Q_ptr,
        K_ptr,
        Q_out_ptr,
        K_out_ptr,
        q_stride_t,
        q_stride_h,
        k_stride_t,
        k_stride_h,
        T,
        eps,
        H: tl.constexpr,
        K: tl.constexpr,
        BK: tl.constexpr,
        BT: tl.constexpr,
    ):
        """Fused L2-norm for both Q and K in a single launch, reading arbitrary row strides."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        is_k = pid_h >= H
        h = pid_h - H if is_k else pid_h

        offs_t = pid_t * BT + tl.arange(0, BT)
        offs_k = tl.arange(0, BK)
        mask_t = offs_t < T
        mask_k = offs_k < K
        mask = mask_t[:, None] & mask_k[None, :]

        if is_k:
            in_ptr = K_ptr + offs_t[:, None] * k_stride_t + h * k_stride_h + offs_k[None, :]
            out_ptr = K_out_ptr + (offs_t[:, None] * H + h) * K + offs_k[None, :]
        else:
            in_ptr = Q_ptr + offs_t[:, None] * q_stride_t + h * q_stride_h + offs_k[None, :]
            out_ptr = Q_out_ptr + (offs_t[:, None] * H + h) * K + offs_k[None, :]

        x = tl.load(in_ptr, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x_f32 * x_f32, axis=1) + eps)
        y = (x_f32 * rstd[:, None]).to(x.dtype)
        tl.store(out_ptr, y, mask=mask)


def _l2norm_pytorch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def gdn_qkv_l2norm_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2-normalize Q and K over the head dim and ensure Q, K, V are contiguous.

    Reads arbitrary token/head strides on Q and K (such as slices of a fused
    ``[Q|K|V]`` conv output) in a single fused Triton launch, avoiding separate
    ``.contiguous()`` copies and separate Q/K normalization launches.
    """
    if q.shape != k.shape or q.ndim != 4:
        raise ValueError(
            f"gdn_qkv_l2norm_fwd expects 4-D (B, T, H, K) Q/K with matching shapes, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}."
        )
    if v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError(
            f"gdn_qkv_l2norm_fwd expects 4-D (B, T, HV, V) V matching (B, T), "
            f"got q={tuple(q.shape)}, v={tuple(v.shape)}."
        )

    v_out = v if v.is_contiguous() else v.contiguous()

    if not (_HAS_TRITON and q.is_cuda):
        return (
            _l2norm_pytorch(q, eps).contiguous(),
            _l2norm_pytorch(k, eps).contiguous(),
            v_out,
        )

    B, T, H, K = q.shape
    # Flatten B and T when B==1 or contiguous along B->T; otherwise make contiguous first.
    if B == 1:
        q_2d = q[0]
        k_2d = k[0]
        total_t = T
    else:
        if q.stride(0) == T * q.stride(1) and k.stride(0) == T * k.stride(1):
            q_2d = q
            k_2d = k
            total_t = B * T
        else:
            q_2d = q.contiguous()
            k_2d = k.contiguous()
            total_t = B * T

    if q_2d.stride(-1) != 1:
        q_2d = q_2d.contiguous()
    if k_2d.stride(-1) != 1:
        k_2d = k_2d.contiguous()

    q_stride_t = q_2d.stride(-3)
    q_stride_h = q_2d.stride(-2)
    k_stride_t = k_2d.stride(-3)
    k_stride_h = k_2d.stride(-2)

    q_out = torch.empty((B, T, H, K), dtype=q.dtype, device=q.device)
    k_out = torch.empty((B, T, H, K), dtype=k.dtype, device=k.device)

    BK = triton.next_power_of_2(K)
    BT = 16 if total_t >= 256 else 8
    grid = (triton.cdiv(total_t, BT), 2 * H)
    _gdn_qk_l2norm_kernel[grid](
        q_2d,
        k_2d,
        q_out,
        k_out,
        q_stride_t,
        q_stride_h,
        k_stride_t,
        k_stride_h,
        total_t,
        float(eps),
        H=H,
        K=K,
        BK=BK,
        BT=BT,
        num_warps=4,
        num_stages=2,
    )
    return q_out, k_out, v_out
