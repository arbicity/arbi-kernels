# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Lazy-compiled first-party Triton JIT kernels for Mamba-2 SSD prefill."""

from __future__ import annotations

from typing import Any

_TRITON_KERNELS: dict[str, Any] | None = None


def _get_triton_kernels() -> dict[str, Any]:  # pragma: no cover — GPU-only
    """Build Triton kernels lazily so CPU-only environments never require Triton."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE_H": 8}, num_warps=4),
            triton.Config({"BLOCK_SIZE_H": 16}, num_warps=4),
            triton.Config({"BLOCK_SIZE_H": 32}, num_warps=4),
            triton.Config({"BLOCK_SIZE_H": 64}, num_warps=8),
        ],
        key=["chunk_size", "nheads"],
    )
    @triton.jit
    def _chunk_cumsum_fwd_kernel(
        dt_ptr,
        A_ptr,
        dt_bias_ptr,
        dt_out_ptr,
        dA_cumsum_ptr,
        batch,
        seqlen,
        nheads,
        chunk_size,
        dt_min,
        dt_max,
        stride_dt_batch,
        stride_dt_seqlen,
        stride_dt_head,
        stride_A_head,
        stride_dt_bias_head,
        stride_dt_out_batch,
        stride_dt_out_chunk,
        stride_dt_out_head,
        stride_dt_out_csize,
        stride_dA_cs_batch,
        stride_dA_cs_chunk,
        stride_dA_cs_head,
        stride_dA_cs_csize,
        DT_SOFTPLUS: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        BLOCK_SIZE_H: tl.constexpr,
        BLOCK_SIZE_CHUNK: tl.constexpr,
    ):
        pid_b = tl.program_id(axis=0)
        pid_c = tl.program_id(axis=1)
        pid_h = tl.program_id(axis=2)

        dt_ptr += pid_b * stride_dt_batch + pid_c * chunk_size * stride_dt_seqlen
        dt_out_ptr += pid_b * stride_dt_out_batch + pid_c * stride_dt_out_chunk
        dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk

        offs_h = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
        offs_c = tl.arange(0, BLOCK_SIZE_CHUNK)
        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)

        dt_ptrs = dt_ptr + (offs_h[:, None] * stride_dt_head + offs_c[None, :] * stride_dt_seqlen)
        dt = tl.load(
            dt_ptrs,
            mask=(offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size_limit),
            other=0.0,
        ).to(tl.float32)
        if HAS_DT_BIAS:
            dt_bias = tl.load(
                dt_bias_ptr + offs_h * stride_dt_bias_head, mask=offs_h < nheads, other=0.0
            ).to(tl.float32)
            dt += dt_bias[:, None]
        if DT_SOFTPLUS:
            dt = tl.where(dt <= 20.0, tl.extra.cuda.libdevice.log1p(tl.exp(dt)), dt)
        dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
        dt = tl.where((offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size_limit), dt, 0.0)

        dt_out_ptrs = dt_out_ptr + (
            offs_h[:, None] * stride_dt_out_head + offs_c[None, :] * stride_dt_out_csize
        )
        tl.store(dt_out_ptrs, dt, mask=(offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size))

        A = tl.load(A_ptr + offs_h * stride_A_head, mask=offs_h < nheads, other=0.0).to(tl.float32)
        dA = dt * A[:, None]
        dA_cs = tl.cumsum(dA, axis=1)
        dA_cs_ptrs = dA_cumsum_ptr + (
            offs_h[:, None] * stride_dA_cs_head + offs_c[None, :] * stride_dA_cs_csize
        )
        tl.store(
            dA_cs_ptrs, dA_cs, mask=(offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size)
        )

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=2,
            ),
        ],
        key=["hdim", "dstate", "chunk_size"],
    )
    @triton.jit
    def _chunk_state_fwd_kernel(
        x_ptr,
        b_ptr,
        states_ptr,
        dt_ptr,
        dA_cumsum_ptr,
        seq_idx_ptr,
        hdim,
        dstate,
        chunk_size,
        batch,
        seqlen,
        nheads_ngroups_ratio,
        stride_x_batch,
        stride_x_seqlen,
        stride_x_head,
        stride_x_hdim,
        stride_b_batch,
        stride_b_seqlen,
        stride_b_head,
        stride_b_dstate,
        stride_states_batch,
        stride_states_chunk,
        stride_states_head,
        stride_states_hdim,
        stride_states_dstate,
        stride_dt_batch,
        stride_dt_chunk,
        stride_dt_head,
        stride_dt_csize,
        stride_dA_cs_batch,
        stride_dA_cs_chunk,
        stride_dA_cs_head,
        stride_dA_cs_csize,
        stride_seq_idx_batch,
        stride_seq_idx_seqlen,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        pid_bc = tl.program_id(axis=1)
        pid_c = pid_bc // batch
        pid_b = pid_bc - pid_c * batch
        pid_h = tl.program_id(axis=2)
        num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
        pid_m = tl.program_id(axis=0) // num_pid_n
        pid_n = tl.program_id(axis=0) % num_pid_n

        b_ptr += (
            pid_b * stride_b_batch
            + pid_c * chunk_size * stride_b_seqlen
            + (pid_h // nheads_ngroups_ratio) * stride_b_head
        )
        x_ptr += (
            pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
        )
        dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
        dA_cumsum_ptr += (
            pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
        )
        if HAS_SEQ_IDX:
            seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        x_ptrs = x_ptr + (offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen)
        b_ptrs = b_ptr + (offs_n[None, :] * stride_b_dstate + offs_k[:, None] * stride_b_seqlen)
        dt_ptrs = dt_ptr + offs_k * stride_dt_csize
        dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dA_cs_csize).to(tl.float32)
        dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
        if HAS_SEQ_IDX:
            seq_idx_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
        if HAS_SEQ_IDX:
            seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
            k_mask = offs_k < chunk_size_limit - k
            x = tl.load(x_ptrs, mask=(offs_m[:, None] < hdim) & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < dstate), other=0.0).to(
                tl.float32
            )
            dA_cs_k = tl.load(dA_cumsum_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            dt_k = tl.load(dt_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            if not HAS_SEQ_IDX:
                scale = tl.exp(tl.minimum(dA_cs_last - dA_cs_k, 0.0)) * dt_k
            else:
                seq_idx_k = tl.load(seq_idx_ptrs, mask=k_mask, other=-1)
                scale = tl.where(
                    (seq_idx_last >= 0) & (seq_idx_k == seq_idx_last),
                    tl.exp(tl.minimum(dA_cs_last - dA_cs_k, 0.0)) * dt_k,
                    0.0,
                )
            b = (b * scale[:, None]).to(x_ptr.dtype.element_ty)
            acc += tl.dot(x, b)
            x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
            b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
            dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
            dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize
            if HAS_SEQ_IDX:
                seq_idx_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen

        states_ptr += (
            pid_b * stride_states_batch + pid_c * stride_states_chunk + pid_h * stride_states_head
        )
        states_ptrs = states_ptr + (
            offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate
        )
        tl.store(
            states_ptrs,
            acc.to(states_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < hdim) & (offs_n[None, :] < dstate),
        )

    @triton.heuristics(
        {
            "HAS_INITSTATES": lambda args: args["initstates_ptr"] is not None,
            "HAS_SEQ_IDX": lambda args: args["seq_idx_ptr"] is not None,
            "EMIT_STATE": lambda args: args["emit_out_ptr"] is not None,
        }
    )
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        ],
        key=["dim"],
    )
    @triton.jit
    def _state_passing_fwd_kernel(
        states_ptr,
        out_ptr,
        final_states_ptr,
        dA_cs_ptr,
        initstates_ptr,
        seq_idx_ptr,
        emit_chunk_ptr,
        emit_out_ptr,
        dim,
        nchunks,
        seqlen,
        chunk_size,
        stride_states_batch,
        stride_states_chunk,
        stride_states_head,
        stride_states_dim,
        stride_out_batch,
        stride_out_chunk,
        stride_out_head,
        stride_out_dim,
        stride_final_states_batch,
        stride_final_states_head,
        stride_final_states_dim,
        stride_dA_cs_batch,
        stride_dA_cs_chunk,
        stride_dA_cs_head,
        stride_initstates_batch,
        stride_initstates_head,
        stride_initstates_dim,
        stride_seq_idx_batch,
        stride_seq_idx_seqlen,
        stride_emit_out_head,
        HAS_INITSTATES: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        EMIT_STATE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_b = tl.program_id(axis=1)
        pid_h = tl.program_id(axis=2)
        pid_m = tl.program_id(axis=0)
        states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
        dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
        out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
        final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
        if HAS_INITSTATES:
            initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
        if HAS_SEQ_IDX:
            seq_idx_ptr += pid_b * stride_seq_idx_batch

        offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m_mask = offs_m < dim
        states_ptrs = states_ptr + offs_m * stride_states_dim
        out_ptrs = out_ptr + offs_m * stride_out_dim
        final_states_ptrs = final_states_ptr + offs_m * stride_final_states_dim

        if EMIT_STATE:
            emit_out_ptrs = emit_out_ptr + pid_h * stride_emit_out_head + offs_m
            i_emit = tl.load(emit_chunk_ptr + pid_b).to(tl.int32)

        if not HAS_INITSTATES:
            states = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        else:
            initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
            states = tl.load(initstates_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        tl.store(out_ptrs, states, mask=m_mask)
        out_ptrs += stride_out_chunk
        seq_idx = 0
        for c in range(nchunks):
            if EMIT_STATE:  # noqa: SIM102
                if c == i_emit:
                    tl.store(emit_out_ptrs, states.to(emit_out_ptrs.dtype.element_ty), mask=m_mask)
            new_states = tl.load(states_ptrs, mask=m_mask, other=0.0).to(tl.float32)
            dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
            scale = tl.exp(dA_cs)
            if HAS_SEQ_IDX:
                seq_idx_new = tl.load(
                    seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen
                )
                scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
                seq_idx = seq_idx_new
            states = scale * states + new_states
            if c < nchunks - 1:
                tl.store(out_ptrs, states, mask=m_mask)
            else:
                tl.store(final_states_ptrs, states, mask=m_mask)
            states_ptrs += stride_states_chunk
            dA_cs_ptr += stride_dA_cs_chunk
            out_ptrs += stride_out_chunk
        if EMIT_STATE:  # noqa: SIM102
            if i_emit == nchunks:
                tl.store(emit_out_ptrs, states.to(emit_out_ptrs.dtype.element_ty), mask=m_mask)

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=2,
            ),
        ],
        key=["chunk_size", "K", "IS_CAUSAL"],
    )
    @triton.jit
    def _bmm_chunk_fwd_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        seq_idx_ptr,
        seqlen,
        chunk_size,
        K,
        ngroups,
        stride_a_batch,
        stride_a_seqlen,
        stride_a_head,
        stride_ak,
        stride_b_batch,
        stride_b_seqlen,
        stride_b_head,
        stride_bk,
        stride_out_batch,
        stride_out_chunk,
        stride_out_head,
        stride_outm,
        stride_outn,
        stride_seq_idx_batch,
        stride_seq_idx_seqlen,
        IS_CAUSAL: tl.constexpr,
        dot_dtype: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        pid_b = tl.program_id(axis=1)
        pid_ch = tl.program_id(axis=2)
        pid_c = pid_ch // ngroups
        pid_h = pid_ch - pid_c * ngroups
        num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
        pid_m = tl.program_id(axis=0) // num_pid_n
        pid_n = tl.program_id(axis=0) % num_pid_n
        if IS_CAUSAL:  # noqa: SIM102
            if pid_n * BLOCK_SIZE_N >= (pid_m + 1) * BLOCK_SIZE_M:
                return

        a_ptr += (
            pid_b * stride_a_batch + pid_c * chunk_size * stride_a_seqlen + pid_h * stride_a_head
        )
        b_ptr += (
            pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_h * stride_b_head
        )
        if HAS_SEQ_IDX:
            seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_a_seqlen + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_b_seqlen)
        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            k_rem = K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < chunk_size_limit) & (offs_k[None, :] < k_rem),
                other=0.0,
            ).to(dot_dtype)
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < chunk_size_limit),
                other=0.0,
            ).to(dot_dtype)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        if HAS_SEQ_IDX:
            seq_idx_m = tl.load(
                seq_idx_ptr + offs_m * stride_seq_idx_seqlen,
                mask=offs_m < chunk_size_limit,
                other=-1,
            )
            seq_idx_n = tl.load(
                seq_idx_ptr + offs_n * stride_seq_idx_seqlen,
                mask=offs_n < chunk_size_limit,
                other=-2,
            )
            acc = tl.where(seq_idx_m[:, None] == seq_idx_n[None, :], acc, 0.0)

        out_ptr += pid_b * stride_out_batch + pid_c * stride_out_chunk + pid_h * stride_out_head
        out_ptrs = out_ptr + (stride_outm * offs_m[:, None] + offs_n[None, :] * stride_outn)
        tl.store(
            out_ptrs,
            acc.to(out_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size),
        )

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=2,
            ),
        ],
        key=["chunk_size", "hdim", "dstate", "IS_CAUSAL"],
    )
    @triton.jit
    def _chunk_scan_fwd_kernel(
        cb_ptr,
        x_ptr,
        z_ptr,
        out_ptr,
        out_x_ptr,
        dt_ptr,
        dA_cumsum_ptr,
        seq_idx_ptr,
        C_ptr,
        prev_states_ptr,
        D_ptr,
        chunk_size,
        hdim,
        dstate,
        batch,
        seqlen,
        nheads_ngroups_ratio,
        stride_cb_batch,
        stride_cb_chunk,
        stride_cb_head,
        stride_cb_csize_m,
        stride_cb_csize_k,
        stride_x_batch,
        stride_x_seqlen,
        stride_x_head,
        stride_x_hdim,
        stride_z_batch,
        stride_z_seqlen,
        stride_z_head,
        stride_z_hdim,
        stride_out_batch,
        stride_out_seqlen,
        stride_out_head,
        stride_out_hdim,
        stride_dt_batch,
        stride_dt_chunk,
        stride_dt_head,
        stride_dt_csize,
        stride_dA_cs_batch,
        stride_dA_cs_chunk,
        stride_dA_cs_head,
        stride_dA_cs_csize,
        stride_seq_idx_batch,
        stride_seq_idx_seqlen,
        stride_C_batch,
        stride_C_seqlen,
        stride_C_head,
        stride_C_dstate,
        stride_states_batch,
        stride_states_chunk,
        stride_states_head,
        stride_states_hdim,
        stride_states_dstate,
        stride_D_head,
        IS_CAUSAL: tl.constexpr,
        HAS_D: tl.constexpr,
        D_HAS_HDIM: tl.constexpr,
        HAS_Z: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        BLOCK_SIZE_DSTATE: tl.constexpr,
    ):
        pid_bc = tl.program_id(axis=1)
        pid_c = pid_bc // batch
        pid_b = pid_bc - pid_c * batch
        pid_h = tl.program_id(axis=2)
        num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
        pid_m = tl.program_id(axis=0) // num_pid_n
        pid_n = tl.program_id(axis=0) % num_pid_n

        g = pid_h // nheads_ngroups_ratio
        cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + g * stride_cb_head
        x_ptr += (
            pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
        )
        dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
        dA_cumsum_ptr += (
            pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
        )
        C_ptr += pid_b * stride_C_batch + pid_c * chunk_size * stride_C_seqlen + g * stride_C_head
        prev_states_ptr += (
            pid_b * stride_states_batch + pid_c * stride_states_chunk + pid_h * stride_states_head
        )
        if HAS_SEQ_IDX:
            seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        dA_cs_m = tl.load(
            dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=offs_m < chunk_size, other=0.0
        ).to(tl.float32)

        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
        if HAS_SEQ_IDX:
            seq_idx_prev = tl.load(seq_idx_ptr - stride_seq_idx_seqlen, mask=pid_c >= 1, other=0)
            seq_idx_m = tl.load(
                seq_idx_ptr + offs_m * stride_seq_idx_seqlen,
                mask=offs_m < chunk_size_limit,
                other=-1,
            )

        # Inter-chunk state contribution: exp(dA_cs_m) * (C @ prev_states)
        offs_k_dstate = tl.arange(
            0, BLOCK_SIZE_DSTATE if BLOCK_SIZE_DSTATE <= 128 else BLOCK_SIZE_K
        )
        C_ptrs = C_ptr + (
            offs_m[:, None] * stride_C_seqlen + offs_k_dstate[None, :] * stride_C_dstate
        )
        prev_states_ptrs = prev_states_ptr + (
            offs_n[None, :] * stride_states_hdim + offs_k_dstate[:, None] * stride_states_dstate
        )
        if not HAS_SEQ_IDX:
            scale_m = tl.exp(dA_cs_m)
        else:
            scale_m = tl.where(seq_idx_m == seq_idx_prev, tl.exp(dA_cs_m), 0.0)
        if BLOCK_SIZE_DSTATE <= 128:
            C = tl.load(
                C_ptrs,
                mask=(offs_m[:, None] < chunk_size_limit) & (offs_k_dstate[None, :] < dstate),
                other=0.0,
            )
            prev_states = tl.load(
                prev_states_ptrs,
                mask=(offs_k_dstate[:, None] < dstate) & (offs_n[None, :] < hdim),
                other=0.0,
            ).to(C_ptr.dtype.element_ty)
            acc = tl.dot(C, prev_states) * scale_m[:, None]
        else:
            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k in range(0, dstate, BLOCK_SIZE_K):
                C = tl.load(
                    C_ptrs,
                    mask=(offs_m[:, None] < chunk_size_limit)
                    & (offs_k_dstate[None, :] < dstate - k),
                    other=0.0,
                )
                prev_states = tl.load(
                    prev_states_ptrs,
                    mask=(offs_k_dstate[:, None] < dstate - k) & (offs_n[None, :] < hdim),
                    other=0.0,
                ).to(C_ptr.dtype.element_ty)
                acc += tl.dot(C, prev_states)
                C_ptrs += BLOCK_SIZE_K * stride_C_dstate
                prev_states_ptrs += BLOCK_SIZE_K * stride_states_dstate
            acc *= scale_m[:, None]

        # Intra-chunk contribution: sum_k (CB[m, k] * exp(dA_cs_m - dA_cs_k) * dt_k) @ x[k]
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        cb_ptrs = cb_ptr + (
            offs_m[:, None] * stride_cb_csize_m + offs_k[None, :] * stride_cb_csize_k
        )
        x_ptrs = x_ptr + (offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim)
        dt_ptrs = dt_ptr + offs_k * stride_dt_csize
        dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
        K_MAX = (
            chunk_size_limit if not IS_CAUSAL else min((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit)
        )
        for k in range(0, K_MAX, BLOCK_SIZE_K):
            cb = tl.load(
                cb_ptrs,
                mask=(offs_m[:, None] < chunk_size) & (offs_k[None, :] < chunk_size - k),
                other=0.0,
            ).to(tl.float32)
            dA_cs_k = tl.load(dA_cumsum_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(
                tl.float32
            )
            dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(tl.float32)
            cb *= tl.exp(tl.minimum(dA_cs_m[:, None] - dA_cs_k[None, :], 0.0)) * dt_k[None, :]
            if IS_CAUSAL:
                cb = tl.where(offs_m[:, None] >= k + offs_k[None, :], cb, 0.0)
            cb = cb.to(x_ptr.dtype.element_ty)
            x = tl.load(
                x_ptrs,
                mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < hdim),
                other=0.0,
            )
            acc += tl.dot(cb, x)
            cb_ptrs += BLOCK_SIZE_K * stride_cb_csize_k
            x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
            dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
            dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

        if HAS_D:
            if D_HAS_HDIM:
                D = tl.load(
                    D_ptr + pid_h * stride_D_head + offs_n, mask=offs_n < hdim, other=0.0
                ).to(tl.float32)
            else:
                D = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
            x_res = tl.load(
                x_ptr + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim),
                mask=(offs_m[:, None] < chunk_size_limit) & (offs_n[None, :] < hdim),
                other=0.0,
            ).to(tl.float32)
            acc += x_res * D

        out_mask = (offs_m[:, None] < chunk_size_limit) & (offs_n[None, :] < hdim)
        if HAS_Z:
            out_x_ptr += (
                pid_b * stride_out_batch
                + pid_c * chunk_size * stride_out_seqlen
                + pid_h * stride_out_head
            )
            out_x_ptrs = out_x_ptr + (
                offs_m[:, None] * stride_out_seqlen + offs_n[None, :] * stride_out_hdim
            )
            tl.store(out_x_ptrs, acc, mask=out_mask)
            z_ptr += (
                pid_b * stride_z_batch
                + pid_c * chunk_size * stride_z_seqlen
                + pid_h * stride_z_head
            )
            z = tl.load(
                z_ptr + (offs_m[:, None] * stride_z_seqlen + offs_n[None, :] * stride_z_hdim),
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
            acc *= z * tl.sigmoid(z)

        out_ptr += (
            pid_b * stride_out_batch
            + pid_c * chunk_size * stride_out_seqlen
            + pid_h * stride_out_head
        )
        out_ptrs = out_ptr + (
            offs_m[:, None] * stride_out_seqlen + offs_n[None, :] * stride_out_hdim
        )
        tl.store(out_ptrs, acc, mask=out_mask)

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
                num_stages=4,
                num_warps=2,
            ),
        ],
        key=["hdim", "dstate", "chunk_size"],
    )
    @triton.jit
    def _chunk_state_varlen_kernel(
        x_ptr,
        b_ptr,
        dt_ptr,
        dA_cumsum_ptr,
        chunk_states_ptr,
        cu_seqlens_ptr,
        states_ptr,
        hdim,
        dstate,
        chunk_size,
        seqlen,
        nheads_ngroups_ratio,
        stride_x_seqlen,
        stride_x_head,
        stride_x_hdim,
        stride_b_seqlen,
        stride_b_head,
        stride_b_dstate,
        stride_dt_chunk,
        stride_dt_head,
        stride_dt_csize,
        stride_dA_cs_chunk,
        stride_dA_cs_head,
        stride_dA_cs_csize,
        stride_chunk_states_chunk,
        stride_chunk_states_head,
        stride_chunk_states_hdim,
        stride_chunk_states_dstate,
        stride_states_batch,
        stride_states_head,
        stride_states_hdim,
        stride_states_dstate,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        pid_b = tl.program_id(axis=1)
        pid_h = tl.program_id(axis=2)
        num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
        pid_m = tl.program_id(axis=0) // num_pid_n
        pid_n = tl.program_id(axis=0) % num_pid_n

        end_idx = tl.load(cu_seqlens_ptr + pid_b + 1)
        pid_c = (end_idx - 1) // chunk_size
        b_ptr += (
            pid_c * chunk_size * stride_b_seqlen + (pid_h // nheads_ngroups_ratio) * stride_b_head
        )
        x_ptr += pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
        dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
        dA_cumsum_ptr += pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
        chunk_states_ptr += pid_c * stride_chunk_states_chunk + pid_h * stride_chunk_states_head

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        x_ptrs = x_ptr + (offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen)
        b_ptrs = b_ptr + (offs_n[None, :] * stride_b_dstate + offs_k[:, None] * stride_b_seqlen)
        dt_ptrs = dt_ptr + offs_k * stride_dt_csize
        dA_cs_last = tl.load(
            dA_cumsum_ptr + (end_idx - pid_c * chunk_size - 1) * stride_dA_cs_csize
        ).to(tl.float32)
        dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

        chunk_size_limit = end_idx - pid_c * chunk_size
        start_idx = tl.load(cu_seqlens_ptr + pid_b)
        start_idx_cur = tl.maximum(start_idx - pid_c * chunk_size, 0)

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
            k_valid = (offs_k >= start_idx_cur - k) & (offs_k < chunk_size_limit - k)
            x = tl.load(x_ptrs, mask=(offs_m[:, None] < hdim) & k_valid[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_valid[:, None] & (offs_n[None, :] < dstate), other=0.0).to(
                tl.float32
            )
            dA_cs_k = tl.load(dA_cumsum_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0).to(
                tl.float32
            )
            dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0).to(tl.float32)
            scale = tl.where(k_valid, tl.exp(tl.minimum(dA_cs_last - dA_cs_k, 0.0)) * dt_k, 0.0)
            b = (b * scale[:, None]).to(x_ptr.dtype.element_ty)
            acc += tl.dot(x, b)
            x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
            b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
            dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
            dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

        if start_idx < pid_c * chunk_size:
            chunk_states_ptrs = chunk_states_ptr + (
                offs_m[:, None] * stride_chunk_states_hdim
                + offs_n[None, :] * stride_chunk_states_dstate
            )
            chunk_states = tl.load(
                chunk_states_ptrs,
                mask=(offs_m[:, None] < hdim) & (offs_n[None, :] < dstate),
                other=0.0,
            ).to(tl.float32)
            acc += chunk_states * tl.exp(dA_cs_last)

        states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
        states_ptrs = states_ptr + (
            offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate
        )
        tl.store(
            states_ptrs,
            acc.to(states_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < hdim) & (offs_n[None, :] < dstate),
        )

    _TRITON_KERNELS = {
        "chunk_cumsum": _chunk_cumsum_fwd_kernel,
        "chunk_state": _chunk_state_fwd_kernel,
        "state_passing": _state_passing_fwd_kernel,
        "bmm_chunk": _bmm_chunk_fwd_kernel,
        "chunk_scan": _chunk_scan_fwd_kernel,
        "chunk_state_varlen": _chunk_state_varlen_kernel,
    }
    return _TRITON_KERNELS
