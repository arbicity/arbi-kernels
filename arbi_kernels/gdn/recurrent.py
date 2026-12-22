# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party fused recurrent GDN kernel for decode (M=1) and speculative verify (M=1..8).

Provides a clean, CUDAGraph-capture-safe recurrent delta-rule step with:
- in-register Q/K L2-normalization (``use_qk_l2norm_in_kernel=True``)
- optional per-token state snapshot emission (``snapshot_out``) directly from
  fp32 registers for speculative-decode rollback (``M=1..8``)
- dense ``(N, HV, K, V)`` or native slab ``(N_slab, HV, V, K)`` addressing via
  ``state_indices``
- pure-PyTorch CPU/fp32 fallback for unit testing and non-CUDA devices
"""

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

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
            "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
            "STORE_SNAPSHOT": lambda args: args["snap_out"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _gdn_recurrent_step_kernel(
        q,
        k,
        v,
        g,
        beta,
        o,
        h0,
        ht,
        snap_out,
        state_indices,
        cu_seqlens,
        scale,
        T,
        STATE_STRIDE,
        SNAP_T_STRIDE,
        SNAP_N_STRIDE,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        STORE_SNAPSHOT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        NATIVE_SLAB: tl.constexpr,
    ):
        """Fused recurrent step for M=1 decode or M=1..8 spec-decode verify."""
        i_v = tl.program_id(0)
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            seq_len = (eos - bos).to(tl.int32)
        else:
            bos = i_n.to(tl.int64) * T
            seq_len = T

        ok = tl.arange(0, BK)
        ov = i_v * BV + tl.arange(0, BV)
        mk = ok < K
        mv = ov < V
        mkv = mk[:, None] & mv[None, :]

        if NATIVE_SLAB:
            slot = tl.load(state_indices + i_n).to(tl.int64)
            state_offset = slot * STATE_STRIDE + i_hv.to(tl.int64) * K * V
            stride_k: tl.constexpr = 1
            stride_v: tl.constexpr = K
        else:
            slot = i_n.to(tl.int64)
            state_offset = i_nh.to(tl.int64) * K * V
            stride_k: tl.constexpr = V
            stride_v: tl.constexpr = 1

        b_h = tl.zeros([BK, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            p_h0 = h0 + state_offset + ok[:, None] * stride_k + ov[None, :] * stride_v
            b_h += tl.load(p_h0, mask=mkv, other=0.0).to(tl.float32)

        q_base = q + i_h.to(tl.int64) * K
        k_base = k + i_h.to(tl.int64) * K
        v_base = v + i_hv.to(tl.int64) * V
        o_base = o + i_hv.to(tl.int64) * V
        g_base = g + i_hv.to(tl.int64)
        b_base = beta + i_hv.to(tl.int64)

        for i_t in range(seq_len):
            row = bos + i_t
            b_q = tl.load(q_base + row * (H * K) + ok, mask=mk, other=0.0).to(tl.float32)
            b_k = tl.load(k_base + row * (H * K) + ok, mask=mk, other=0.0).to(tl.float32)
            if USE_QK_L2NORM:
                b_q = b_q * tl.math.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6)
                b_k = b_k * tl.math.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)

            b_v = tl.load(v_base + row * (HV * V) + ov, mask=mv, other=0.0).to(tl.float32)
            b_g = tl.load(g_base + row * HV).to(tl.float32)
            b_beta = tl.load(b_base + row * HV).to(tl.float32)

            b_h *= tl.math.exp(b_g)
            b_v_pred = tl.sum(b_h * b_k[:, None], axis=0)
            b_delta = (b_v - b_v_pred) * b_beta
            b_h += b_k[:, None] * b_delta[None, :]

            b_o = tl.sum(b_h * b_q[:, None], axis=0) * scale
            tl.store(o_base + row * (HV * V) + ov, b_o.to(o.dtype.element_ty), mask=mv)

            if STORE_SNAPSHOT:
                # Snapshot layout: (T, N_slab, HV, V, K) when NATIVE_SLAB else (N, T, HV, K, V)
                snap_ptr = (
                    snap_out
                    + i_t.to(tl.int64) * SNAP_T_STRIDE
                    + slot * SNAP_N_STRIDE
                    + i_hv.to(tl.int64) * K * V
                    + ok[:, None] * stride_k
                    + ov[None, :] * stride_v
                )
                tl.store(snap_ptr, b_h.to(snap_out.dtype.element_ty), mask=mkv)

        if STORE_FINAL_STATE:
            p_ht = ht + i_nh.to(tl.int64) * K * V + ok[:, None] * V + ov[None, :]
            tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mkv)


def _recurrent_pytorch_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    snapshot_out: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact fp32 recurrent GDN oracle (CPU/non-Triton fallback + test reference)."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    rep = HV // H
    N = B if cu_seqlens is None else int(cu_seqlens.numel()) - 1

    out = torch.empty_like(v)
    final_states = (
        torch.empty((N, HV, K, V), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )

    cu_list = cu_seqlens.tolist() if cu_seqlens is not None else None
    idx_list = state_indices.tolist() if state_indices is not None else None

    for i_n in range(N):
        if cu_list is not None:
            bos, eos = int(cu_list[i_n]), int(cu_list[i_n + 1])
            q_seq = q[0, bos:eos]
            k_seq = k[0, bos:eos]
            v_seq = v[0, bos:eos]
            g_seq = g[0, bos:eos]
            b_seq = beta[0, bos:eos]
        else:
            q_seq = q[i_n]
            k_seq = k[i_n]
            v_seq = v[i_n]
            g_seq = g[i_n]
            b_seq = beta[i_n]

        if initial_state is not None:
            if idx_list is not None:
                # Native slab (N_slab, HV, V, K) -> (HV, K, V)
                st = initial_state[int(idx_list[i_n])].transpose(-1, -2).float().clone()
            else:
                st = initial_state[i_n].float().clone()
        else:
            st = torch.zeros((HV, K, V), dtype=torch.float32, device=q.device)

        seq_len = int(q_seq.shape[0])
        seq_outs = []
        for t in range(seq_len):
            qt = q_seq[t].float()
            kt = k_seq[t].float()
            if use_qk_l2norm_in_kernel:
                qt = qt * torch.rsqrt(qt.square().sum(dim=-1, keepdim=True) + 1e-6)
                kt = kt * torch.rsqrt(kt.square().sum(dim=-1, keepdim=True) + 1e-6)
            if rep > 1:
                qt = qt.repeat_interleave(rep, dim=0)
                kt = kt.repeat_interleave(rep, dim=0)
            vt = v_seq[t].float()
            gt = g_seq[t].float()
            bt = b_seq[t].float()

            st = st * gt.exp().unsqueeze(-1).unsqueeze(-1)
            v_pred = (st * kt.unsqueeze(-1)).sum(dim=-2)
            delta = (vt - v_pred) * bt.unsqueeze(-1)
            st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            ot = (st * qt.unsqueeze(-1)).sum(dim=-2) * scale
            seq_outs.append(ot.to(v.dtype))

            if snapshot_out is not None:
                if idx_list is not None:
                    snapshot_out[t, int(idx_list[i_n])].copy_(
                        st.transpose(-1, -2).to(snapshot_out.dtype)
                    )
                else:
                    snapshot_out[i_n, t].copy_(st.to(snapshot_out.dtype))

        if seq_outs:
            stacked = torch.stack(seq_outs, dim=0)
            if cu_list is not None:
                out[0, bos:eos].copy_(stacked)
            else:
                out[i_n].copy_(stacked)
        if final_states is not None:
            final_states[i_n].copy_(st)

    return out, final_states


def recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    snapshot_out: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Forward-only recurrent GDN step for decode (M=1) and spec-decode verify (M=1..8).

    When ``snapshot_out`` is provided:
    - With ``state_indices`` (native slab mode): ``snapshot_out`` has shape
      ``(M, N_slab, HV, V, K)`` and writes step ``t``'s post-update state at
      ``snapshot_out[t, state_indices[n]]``.
    - Without ``state_indices`` (dense mode): ``snapshot_out`` has shape
      ``(N, M, HV, K, V)`` and writes step ``t``'s post-update state at
      ``snapshot_out[n, t]``.
    """
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if HV % H != 0:
        raise ValueError(f"HV ({HV}) must be divisible by H ({H})")
    if scale is None:
        scale = float(K) ** -0.5

    if not (_HAS_TRITON and q.is_cuda):
        return _recurrent_pytorch_oracle(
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
            snapshot_out=snapshot_out,
            state_indices=state_indices,
        )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    if initial_state is not None and state_indices is None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()

    N = B if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    out = torch.empty_like(v)
    final_state = (
        torch.empty((N, HV, K, V), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )

    BK = max(16, triton.next_power_of_2(K))
    BV = min(32, max(16, triton.next_power_of_2(V)))
    native_slab = state_indices is not None

    snap_t_stride = 0
    snap_n_stride = 0
    if snapshot_out is not None:
        if native_slab:
            snap_t_stride = int(snapshot_out.stride(0))
            snap_n_stride = int(snapshot_out.stride(1))
        else:
            snap_n_stride = int(snapshot_out.stride(0))
            snap_t_stride = int(snapshot_out.stride(1))

    grid = (triton.cdiv(V, BV), N * HV)
    _gdn_recurrent_step_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=out,
        h0=initial_state,
        ht=final_state,
        snap_out=snapshot_out,
        state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        scale=float(scale),
        T=T,
        STATE_STRIDE=int(initial_state.stride(0))
        if (native_slab and initial_state is not None)
        else 0,
        SNAP_T_STRIDE=snap_t_stride,
        SNAP_N_STRIDE=snap_n_stride,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM=bool(use_qk_l2norm_in_kernel),
        NATIVE_SLAB=native_slab,
        num_warps=4,
        num_stages=1,
    )
    return out, final_state
