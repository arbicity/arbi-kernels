# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party forward-only Mamba-2 SSD prefill kernels (fused Triton + CPU fp32 ref).

Zero ``mamba_ssm`` or ``einops`` dependencies, zero ``torch.autograd.Function``
overhead. Tuned for RTX 4090 (``sm_89``) Nemotron-3 / Mamba-2 geometries
(``nheads=64/128, headdim=64, dstate=128, chunk_size=128/256``):

  1. ``_chunk_cumsum_fwd``  — fused ``softplus(dt + dt_bias)`` clamp + ``dA_cumsum``.
  2. ``_chunk_state_fwd``   — fp32 per-chunk state accumulation with exact 64x128 tiles.
  3. ``_state_passing_fwd`` — fp32 inter-chunk state scan with optional savepoint emit.
  4. ``_bmm_chunk_fwd``     — **causal** lower-triangular ``C @ B^T`` (half the work!).
  5. ``_chunk_scan_fwd``    — fused state projection + intra-chunk scan + ``D`` + ``SiLU(z)``.
  6. ``chunk_state_varlen`` — per-sequence fp32 final states for packed ``cu_seqlens``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from arbi_kernels.mamba2._prefill_triton import _get_triton_kernels

# ── Stage wrappers ───────────────────────────────────────────────────────────


def _chunk_cumsum_fwd(
    dt: torch.Tensor,
    A: torch.Tensor,
    chunk_size: int,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    batch, seqlen, nheads = dt.shape
    nchunks = math.ceil(seqlen / chunk_size)
    dt_out = torch.empty(
        (batch, nheads, nchunks, chunk_size), device=dt.device, dtype=torch.float32
    )
    dA_cumsum = torch.empty(
        (batch, nheads, nchunks, chunk_size), device=dt.device, dtype=torch.float32
    )
    kernels = _get_triton_kernels()

    def grid(meta):
        return (batch, nchunks, triton.cdiv(nheads, meta["BLOCK_SIZE_H"]))

    with torch.cuda.device(dt.device.index):
        kernels["chunk_cumsum"][grid](
            dt,
            A,
            dt_bias,
            dt_out,
            dA_cumsum,
            batch,
            seqlen,
            nheads,
            chunk_size,
            dt_limit[0],
            dt_limit[1],
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            A.stride(0),
            dt_bias.stride(0) if dt_bias is not None else 0,
            dt_out.stride(0),
            dt_out.stride(2),
            dt_out.stride(1),
            dt_out.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            DT_SOFTPLUS=dt_softplus,
            HAS_DT_BIAS=dt_bias is not None,
            BLOCK_SIZE_CHUNK=triton.next_power_of_2(chunk_size),
        )
    return dA_cumsum, dt_out


def _chunk_state_fwd(
    B: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    states: torch.Tensor | None = None,
    states_in_fp32: bool = True,
) -> torch.Tensor:
    import triton

    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = B.shape
    if states is None:
        states_dtype = torch.float32 if states_in_fp32 else B.dtype
        states = torch.empty(
            (batch, nchunks, nheads, headdim, dstate), device=x.device, dtype=states_dtype
        )
    kernels = _get_triton_kernels()

    def grid(meta):
        return (
            triton.cdiv(headdim, meta["BLOCK_SIZE_M"]) * triton.cdiv(dstate, meta["BLOCK_SIZE_N"]),
            batch * nchunks,
            nheads,
        )

    with torch.cuda.device(x.device.index):
        kernels["chunk_state"][grid](
            x,
            B,
            states,
            dt,
            dA_cumsum,
            seq_idx,
            headdim,
            dstate,
            chunk_size,
            batch,
            seqlen,
            nheads // ngroups,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(-1),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            dt.stride(0),
            dt.stride(2),
            dt.stride(1),
            dt.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            HAS_SEQ_IDX=seq_idx is not None,
        )
    return states


def _state_passing_fwd(
    states: torch.Tensor,
    dA_chunk_cumsum: torch.Tensor,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    chunk_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    batch, nchunks, nheads, dim = states.shape
    seqlen = seq_idx.shape[-1] if seq_idx is not None else 0
    if (emit_chunk is None) != (emit_out is None):
        raise ValueError("emit_chunk and emit_out must both be set or both be None")
    out_dtype = states.dtype if out_dtype is None else out_dtype
    out = torch.empty((batch, nchunks, nheads, dim), device=states.device, dtype=out_dtype)
    final_states = torch.empty((batch, nheads, dim), device=states.device, dtype=torch.float32)
    kernels = _get_triton_kernels()

    def grid(meta):
        return (triton.cdiv(dim, meta["BLOCK_SIZE"]), batch, nheads)

    with torch.cuda.device(states.device.index):
        kernels["state_passing"][grid](
            states,
            out,
            final_states,
            dA_chunk_cumsum,
            initial_states,
            seq_idx,
            emit_chunk,
            emit_out,
            dim,
            nchunks,
            seqlen,
            chunk_size if seq_idx is not None else 0,
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            final_states.stride(0),
            final_states.stride(1),
            final_states.stride(2),
            dA_chunk_cumsum.stride(0),
            dA_chunk_cumsum.stride(2),
            dA_chunk_cumsum.stride(1),
            *(
                (initial_states.stride(0), initial_states.stride(1), initial_states.stride(2))
                if initial_states is not None
                else (0, 0, 0)
            ),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            dim if emit_out is None else emit_out.stride(0),
        )
    return out, final_states


def _bmm_chunk_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int,
    seq_idx: torch.Tensor | None = None,
    causal: bool = False,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    import triton
    import triton.language as tl

    has_groups = a.dim() == 4
    if not has_groups:
        batch, seqlen, k = a.shape
        ngroups = 1
    else:
        batch, seqlen, ngroups, k = a.shape
    if a.stride(-1) != 1 and a.stride(1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1 and b.stride(1) != 1:
        b = b.contiguous()
    nchunks = math.ceil(seqlen / chunk_size)
    out_dtype = a.dtype if output_dtype is None else output_dtype
    out_shape = (
        (batch, nchunks, ngroups, chunk_size, chunk_size)
        if has_groups
        else (batch, nchunks, chunk_size, chunk_size)
    )
    out = torch.empty(out_shape, device=a.device, dtype=out_dtype)
    dot_dtype = (
        tl.bfloat16
        if a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16
        else (tl.float16 if a.dtype == torch.float16 or b.dtype == torch.float16 else tl.float32)
    )
    kernels = _get_triton_kernels()

    def grid(meta):
        return (
            triton.cdiv(chunk_size, meta["BLOCK_SIZE_M"])
            * triton.cdiv(chunk_size, meta["BLOCK_SIZE_N"]),
            batch,
            nchunks * ngroups if has_groups else nchunks,
        )

    with torch.cuda.device(a.device.index):
        kernels["bmm_chunk"][grid](
            a,
            b,
            out,
            seq_idx,
            seqlen,
            chunk_size,
            k,
            ngroups,
            a.stride(0),
            a.stride(1),
            a.stride(2) if has_groups else 0,
            a.stride(-1),
            b.stride(0),
            b.stride(1),
            b.stride(2) if has_groups else 0,
            b.stride(-1),
            out.stride(0),
            out.stride(1),
            out.stride(2) if has_groups else 0,
            out.stride(-2),
            out.stride(-1),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            IS_CAUSAL=causal,
            dot_dtype=dot_dtype,
            HAS_SEQ_IDX=seq_idx is not None,
        )
    return out


def _chunk_scan_fwd(
    cb: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    C: torch.Tensor,
    states: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    import triton

    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = C.shape
    out = torch.empty((batch, seqlen, nheads, headdim), device=x.device, dtype=x.dtype)
    out_x = torch.empty_like(out) if z is not None else None
    z_strides = (
        (z.stride(0), z.stride(1), z.stride(2), z.stride(3)) if z is not None else (0, 0, 0, 0)
    )
    kernels = _get_triton_kernels()

    def grid(meta):
        return (
            triton.cdiv(chunk_size, meta["BLOCK_SIZE_M"])
            * triton.cdiv(headdim, meta["BLOCK_SIZE_N"]),
            batch * nchunks,
            nheads,
        )

    with torch.cuda.device(x.device.index):
        kernels["chunk_scan"][grid](
            cb,
            x,
            z,
            out,
            out_x,
            dt,
            dA_cumsum,
            seq_idx,
            C,
            states,
            D,
            chunk_size,
            headdim,
            dstate,
            batch,
            seqlen,
            nheads // ngroups,
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            z_strides[0],
            z_strides[1],
            z_strides[2],
            z_strides[3],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            dt.stride(0),
            dt.stride(2),
            dt.stride(1),
            dt.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            D.stride(0) if D is not None else 0,
            IS_CAUSAL=True,
            HAS_D=D is not None,
            D_HAS_HDIM=(D.dim() == 2) if D is not None else True,
            HAS_Z=z is not None,
            HAS_SEQ_IDX=seq_idx is not None,
            BLOCK_SIZE_DSTATE=max(triton.next_power_of_2(dstate), 16),
        )
    return out, out_x


def chunk_state_varlen(
    B: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_states: torch.Tensor,
) -> torch.Tensor:
    import triton

    total_seqlen, nheads, headdim = x.shape
    _, _nchunks, chunk_size = dt.shape
    _, ngroups, dstate = B.shape
    batch = cu_seqlens.shape[0] - 1
    cu_seqlens = cu_seqlens.contiguous()
    states = torch.empty(
        (batch, nheads, headdim, dstate), dtype=chunk_states.dtype, device=chunk_states.device
    )
    kernels = _get_triton_kernels()

    def grid(meta):
        return (
            triton.cdiv(headdim, meta["BLOCK_SIZE_M"]) * triton.cdiv(dstate, meta["BLOCK_SIZE_N"]),
            batch,
            nheads,
        )

    with torch.cuda.device(x.device.index):
        kernels["chunk_state_varlen"][grid](
            x,
            B,
            dt,
            dA_cumsum,
            chunk_states,
            cu_seqlens,
            states,
            headdim,
            dstate,
            chunk_size,
            total_seqlen,
            nheads // ngroups,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            dt.stride(1),
            dt.stride(0),
            dt.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            chunk_states.stride(0),
            chunk_states.stride(1),
            chunk_states.stride(2),
            chunk_states.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
        )
    return states


# ── Pure-PyTorch fp32 CPU / fallback reference ───────────────────────────────


def _mamba2_ssd_prefill_ref(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    *,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Sequential fp32 reference matching the chunked SSD recurrence."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, dstate = B.shape
    ratio = nheads // ngroups

    dt_f = dt.float()
    if dt_bias is not None:
        dt_f = dt_f + dt_bias.float().view(1, 1, nheads)
    if dt_softplus:
        dt_f = torch.where(dt_f <= 20.0, F.softplus(dt_f), dt_f)
    dt_f = dt_f.clamp(min=dt_limit[0], max=dt_limit[1])

    A_f = A.float()
    D_f = None
    if D is not None:
        D_f = D.float().view(nheads, 1) if D.dim() == 1 else D.float()

    out = torch.empty_like(x)
    final_states = torch.zeros(
        (batch, nheads, headdim, dstate), device=x.device, dtype=torch.float32
    )

    for b in range(batch):
        h = (
            torch.zeros((nheads, headdim, dstate), device=x.device, dtype=torch.float32)
            if initial_states is None
            else initial_states[b].float().clone()
        )
        prev_seq = 0
        i_emit = -1 if emit_chunk is None else int(emit_chunk[b].item())
        for t in range(seqlen):
            if emit_out is not None and t % chunk_size == 0 and (t // chunk_size) == i_emit:
                emit_out.copy_(h.to(emit_out.dtype))
            if seq_idx is not None:
                cur_seq = int(seq_idx[b, t].item())
                if t > 0 and cur_seq != prev_seq:
                    h.zero_()
                prev_seq = cur_seq
            dt_t = dt_f[b, t]  # (H,)
            dA = torch.exp(dt_t * A_f)  # (H,)
            x_t = x[b, t].float()  # (H, P)
            B_t = B[b, t].float().repeat_interleave(ratio, dim=0)  # (H, N)
            C_t = C[b, t].float().repeat_interleave(ratio, dim=0)  # (H, N)
            h = h * dA[:, None, None] + (dt_t[:, None] * x_t)[:, :, None] * B_t[:, None, :]
            y_t = (h * C_t[:, None, :]).sum(dim=-1)
            if D_f is not None:
                y_t = y_t + x_t * D_f
            if z is not None:
                z_t = z[b, t].float()
                y_t = y_t * (z_t * torch.sigmoid(z_t))
            out[b, t] = y_t.to(x.dtype)
        nchunks = math.ceil(seqlen / chunk_size)
        if emit_out is not None and i_emit == nchunks:
            emit_out.copy_(h.to(emit_out.dtype))
        final_states[b] = h

    varlen_states: torch.Tensor | None = None
    if cu_seqlens is not None:
        num_seqs = int(cu_seqlens.shape[0]) - 1
        varlen_states = torch.zeros(
            (num_seqs, nheads, headdim, dstate), device=x.device, dtype=torch.float32
        )
        for s_idx in range(num_seqs):
            t0 = int(cu_seqlens[s_idx].item())
            t1 = int(cu_seqlens[s_idx + 1].item())
            h = torch.zeros((nheads, headdim, dstate), device=x.device, dtype=torch.float32)
            for t in range(t0, t1):
                dt_t = dt_f[0, t]
                dA = torch.exp(dt_t * A_f)
                x_t = x[0, t].float()
                B_t = B[0, t].float().repeat_interleave(ratio, dim=0)
                h = h * dA[:, None, None] + (dt_t[:, None] * x_t)[:, :, None] * B_t[:, None, :]
            varlen_states[s_idx] = h
    return out, final_states, varlen_states


# ── High-level entry points ──────────────────────────────────────────────────


def mamba2_ssd_prefill(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    *,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = True,
    return_varlen_states: bool = False,
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """First-party forward-only Mamba-2 SSD chunked prefill.

    Uses causal lower-triangular ``C @ B^T`` (2x fewer BMM FLOPs/writes than
    non-causal), zero autograd overhead, and optional savepoint state emit.
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, dstate = B.shape
    if nheads % ngroups != 0:
        raise ValueError(f"nheads={nheads} must be divisible by ngroups={ngroups}")
    if B.shape != (batch, seqlen, ngroups, dstate) or C.shape != B.shape:
        raise ValueError(f"B and C must have shape {(batch, seqlen, ngroups, dstate)}")
    if dt.shape != (batch, seqlen, nheads):
        raise ValueError(f"dt must have shape {(batch, seqlen, nheads)}, got {tuple(dt.shape)}")
    if A.shape != (nheads,):
        raise ValueError(f"A must have shape {(nheads,)}, got {tuple(A.shape)}")
    if return_varlen_states and cu_seqlens is None:
        raise ValueError("cu_seqlens must be provided when return_varlen_states=True")
    if cu_seqlens is not None and not return_varlen_states:
        cu_seqlens_eff = None
    else:
        cu_seqlens_eff = cu_seqlens

    if not x.is_cuda:
        out, final_states, varlen_states = _mamba2_ssd_prefill_ref(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            z=z,
            dt_bias=dt_bias,
            initial_states=initial_states,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens_eff,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            emit_chunk=emit_chunk,
            emit_out=emit_out,
        )
    else:
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if x.stride(-1) != 1 and x.stride(1) != 1:
            x = x.contiguous()
        if z is not None and z.stride(-1) != 1 and z.stride(1) != 1:
            z = z.contiguous()
        if D is not None and D.stride(-1) != 1:
            D = D.contiguous()

        dA_cumsum, dt_proc = _chunk_cumsum_fwd(
            dt, A, chunk_size, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit
        )
        states = _chunk_state_fwd(B, x, dt_proc, dA_cumsum, seq_idx=seq_idx, states_in_fp32=True)
        nchunks = states.shape[1]
        dim_flat = headdim * dstate
        init_flat = (
            initial_states.reshape(batch, nheads, dim_flat) if initial_states is not None else None
        )
        states_flat, final_flat = _state_passing_fwd(
            states.reshape(batch, nchunks, nheads, dim_flat),
            dA_cumsum[:, :, :, -1],
            initial_states=init_flat,
            seq_idx=seq_idx,
            chunk_size=chunk_size,
            out_dtype=torch.float32 if cu_seqlens_eff is not None else C.dtype,
            emit_chunk=emit_chunk,
            emit_out=None if emit_out is None else emit_out.view(nheads, dim_flat),
        )
        states_out = states_flat.reshape(batch, nchunks, nheads, headdim, dstate)
        final_states = final_flat.reshape(batch, nheads, headdim, dstate)

        # Causal BMM: skips upper-triangular tiles (2x fewer FLOPs & memory writes).
        cb = _bmm_chunk_fwd(
            C, B, chunk_size, seq_idx=seq_idx, causal=True, output_dtype=torch.float32
        )
        scan_states = states_out.to(C.dtype) if cu_seqlens_eff is not None else states_out
        out, _out_x = _chunk_scan_fwd(
            cb, x, dt_proc, dA_cumsum, C, scan_states, D=D, z=z, seq_idx=seq_idx
        )
        varlen_states = None
        if cu_seqlens_eff is not None:
            if batch != 1:
                raise ValueError("cu_seqlens varlen states require batch == 1")
            varlen_states = chunk_state_varlen(
                B.squeeze(0),
                x.squeeze(0),
                dt_proc.squeeze(0),
                dA_cumsum.squeeze(0),
                cu_seqlens_eff,
                states_out.squeeze(0),
            )

    if not return_varlen_states:
        return (out, final_states) if return_final_states else out
    assert varlen_states is not None
    return (out, final_states, varlen_states) if return_final_states else (out, varlen_states)


def mamba_chunk_scan_combined(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    return_varlen_states: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Drop-in first-party replacement for ``mamba_ssm``'s ``mamba_chunk_scan_combined``."""
    return mamba2_ssd_prefill(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        z=z,
        dt_bias=dt_bias,
        initial_states=initial_states,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=return_final_states,
        return_varlen_states=return_varlen_states,
    )


def mamba_chunk_scan_combined_inference_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    *,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in first-party replacement for ``arbi_serve``'s emitting inference prefill."""
    return mamba2_ssd_prefill(  # type: ignore[return-value]
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        initial_states=initial_states,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=True,
        return_varlen_states=cu_seqlens is not None,
        emit_chunk=emit_chunk,
        emit_out=emit_out,
    )


__all__ = [
    "_bmm_chunk_fwd",
    "_chunk_cumsum_fwd",
    "_chunk_scan_fwd",
    "_chunk_state_fwd",
    "_state_passing_fwd",
    "chunk_state_varlen",
    "mamba2_ssd_prefill",
    "mamba_chunk_scan_combined",
    "mamba_chunk_scan_combined_inference_fwd",
]
