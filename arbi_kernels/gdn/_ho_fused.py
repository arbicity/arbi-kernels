# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Fused GDN state-walk + output-emission kernel (zero intermediate h / v_new / g_cumsum DRAM).

Carries the recurrent state ``h`` in fp32 registers across chunks, computes the
in-register chunk-local ``g_cumsum`` directly from raw log-decay ``g``, emits
the output ``o`` directly from registers, and supports:

- variable-length packed batches (``cu_seqlens``) and fixed-length ``(B, T)``
- dense ``(N, HV, K, V)`` initial/final state OR native ``(N_slab, HV, V, K)``
  slab load/store via ``state_indices``
- caller-owned ``o_out``
- in-kernel savepoint state emission (``emit_chunk`` / ``emit_out``)
- SM-occupancy-aware ``BV`` tiling (32 on low-CTA-count batches so all 128 SMs
  of RTX 4090 stay saturated even at B=1, HV=32!)
"""

from __future__ import annotations

import torch

RCP_LN2: float = 1.4426950408889634
GDN_CHUNK_SIZE: int = 64

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_TMEM_CACHE: dict[int, bool] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _has_tensor_memory(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hit = _TMEM_CACHE.get(idx)
    if hit is None:
        hit = _TMEM_CACHE[idx] = torch.cuda.get_device_capability(idx)[0] in (10, 11)
    return hit


def _sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hit = _SM_COUNT_CACHE.get(idx)
    if hit is None:
        hit = _SM_COUNT_CACHE[idx] = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
    return hit


def validate_emit(
    emit_chunk: torch.Tensor | None,
    emit_out: torch.Tensor | None,
    *,
    N: int,
    HV: int,
    K: int,
    V: int,
) -> tuple[bool, int, int, int]:
    """Validate optional savepoint emit buffers; return ``(slotted, lanes, emit_rows, emit_stride)``."""
    if (emit_chunk is None) != (emit_out is None):
        raise ValueError("emit_chunk and emit_out must both be set or both be None.")
    slotted, lanes, emit_rows, emit_stride = False, 1, 0, 0
    if emit_out is not None:
        assert emit_chunk is not None
        if not emit_out.dtype.is_floating_point:
            raise ValueError(f"emit_out must be a float dtype, got {emit_out.dtype}.")
        if emit_chunk.dtype != torch.int32 or not emit_chunk.is_contiguous():
            raise ValueError(f"emit_chunk must be contiguous int32, got {emit_chunk.dtype}.")
        if emit_chunk.dim() == 3:
            slotted = True
            lanes, two, emit_rows = (int(x) for x in emit_chunk.shape)
            if two != 2 or lanes not in (1, 2) or emit_rows < N:
                raise ValueError(
                    f"slotted emit_chunk must be (lanes<=2, 2, R>={N}), got {tuple(emit_chunk.shape)}."
                )
            if (
                emit_out.dim() != 4
                or tuple(emit_out.shape[1:]) != (HV, V, K)
                or not emit_out[0].is_contiguous()
                or emit_out.stride(0) < HV * V * K
            ):
                raise ValueError(
                    f"slotted emit_out must be (S, HV={HV}, V={V}, K={K}), got "
                    f"{tuple(emit_out.shape)} strides {tuple(emit_out.stride())}."
                )
            emit_stride = int(emit_out.stride(0))
        else:
            if emit_out.shape != (HV, V, K) or not emit_out.is_contiguous():
                raise ValueError(
                    f"emit_out must be contiguous (HV={HV}, V={V}, K={K}), got {tuple(emit_out.shape)}."
                )
            if emit_chunk.shape != (N,):
                raise ValueError(
                    f"emit_chunk must be (N={N},) int32, got {tuple(emit_chunk.shape)}."
                )
    return slotted, lanes, emit_rows, emit_stride


if _HAS_TRITON:

    @triton.jit
    def _dot_safe(a, b, ISOLATE: tl.constexpr):
        """Guard accumulated dots against TMEM fold miscompilation on sm_100/sm_110."""
        if ISOLATE:
            return tl.inline_asm_elementwise(
                asm="mov.f32 $0, $1;",
                constraints="=r,r",
                args=[tl.dot(a, b)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        return tl.dot(a, b)

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
            "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
            "EMIT_STATE": lambda args: args["emit_out"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _gdn_ho_fused_kernel(
        q,
        k,
        v,
        w,
        g,
        o,
        h0,
        ht,
        state_indices,
        emit_chunk,
        emit_out,
        cu_seqlens,
        scale,
        T,
        EMIT_ROWS,
        EMIT_STRIDE,
        STATE_STRIDE,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        EMIT_STATE: tl.constexpr,
        NATIVE_SLAB: tl.constexpr,
        EMIT_SLOTTED: tl.constexpr,
        EMIT_LANES: tl.constexpr,
        ISOLATE_ACC_DOTS: tl.constexpr,
    ):
        i_v = tl.program_id(0)
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_h = i_nh % HV

        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
            NT = tl.cdiv(T, BT)
        else:
            bos = i_n * T
            NT = tl.cdiv(T, BT)

        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)

        v += (bos * HV + i_h).to(tl.int64) * V
        o += (bos * HV + i_h).to(tl.int64) * V
        q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
        k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
        w += (bos * HV + i_h).to(tl.int64) * K
        g += (bos * HV + i_h).to(tl.int64)

        if NATIVE_SLAB:
            slot = tl.load(state_indices + i_n).to(tl.int64)
            state_offset = slot * STATE_STRIDE + i_h * K * V
            stride_k: tl.constexpr = 1
            stride_v: tl.constexpr = K
        else:
            state_offset = i_nh.to(tl.int64) * K * V
            stride_k: tl.constexpr = V
            stride_v: tl.constexpr = 1

        if USE_INITIAL_STATE:
            h0 = h0 + state_offset
        if STORE_FINAL_STATE:
            ht = ht + i_nh.to(tl.int64) * K * V

        if EMIT_STATE:
            emit_out = emit_out + i_h.to(tl.int64) * K * V
            if EMIT_SLOTTED:
                i_emit = tl.load(emit_chunk + i_n).to(tl.int32)
                s_emit = tl.load(emit_chunk + EMIT_ROWS + i_n).to(tl.int64)
                if EMIT_LANES > 1:
                    i_emit2 = tl.load(emit_chunk + 2 * EMIT_ROWS + i_n).to(tl.int32)
                    s_emit2 = tl.load(emit_chunk + 3 * EMIT_ROWS + i_n).to(tl.int64)
                else:
                    i_emit2 = -1
                    s_emit2 = 0
            else:
                i_emit = tl.load(emit_chunk + i_n).to(tl.int32)
                s_emit = 0
                i_emit2 = -1
                s_emit2 = 0

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K

        if USE_INITIAL_STATE:
            p_h0_1 = h0 + o_k1[:, None] * stride_k + o_v[None, :] * stride_v
            b_h1 += tl.load(p_h0_1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if K > 64:
                p_h0_2 = h0 + o_k2[:, None] * stride_k + o_v[None, :] * stride_v
                b_h2 += tl.load(p_h0_2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)

        rcp_ln2: tl.constexpr = 1.4426950408889634
        for i_t in range(NT):
            if EMIT_STATE:
                if (i_t == i_emit) | (i_t == i_emit2):
                    emit_ptr = emit_out + tl.where(i_t == i_emit, s_emit, s_emit2) * EMIT_STRIDE
                    p_em = emit_ptr + o_k1[:, None] + o_v[None, :] * K
                    tl.store(
                        p_em, b_h1.to(p_em.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :]
                    )
                    if K > 64:
                        p_em = emit_ptr + o_k2[:, None] + o_v[None, :] * K
                        tl.store(
                            p_em, b_h2.to(p_em.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :]
                        )

            o_t = i_t * BT + tl.arange(0, BT)
            m_t = o_t < T

            # In-register chunk-local cumsum in log2 space.
            b_g_raw = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            b_g = tl.cumsum(b_g_raw, axis=0) * rcp_ln2
            b_g_last = tl.sum(b_g_raw, axis=0) * rcp_ln2

            b_hb1 = b_h1.to(q.dtype.element_ty)
            if K > 64:
                b_hb2 = b_h2.to(q.dtype.element_ty)

            # Output pass: inter-chunk q @ h and intra-chunk q @ k^T.
            b_o = tl.zeros([BT, BV], dtype=tl.float32)
            b_A = tl.zeros([BT, BT], dtype=tl.float32)
            p_q = q + o_t[:, None] * (H * K) + o_k1[None, :]
            b_q = tl.load(p_q, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            p_k = k + o_k1[:, None] + o_t[None, :] * (H * K)
            b_k1 = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_o += _dot_safe(b_q, b_hb1, ISOLATE_ACC_DOTS >= 2)
            b_A += _dot_safe(b_q, b_k1, ISOLATE_ACC_DOTS >= 2)
            if K > 64:
                p_q = q + o_t[:, None] * (H * K) + o_k2[None, :]
                b_q = tl.load(p_q, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                p_k = k + o_k2[:, None] + o_t[None, :] * (H * K)
                b_k2 = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_o += _dot_safe(b_q, b_hb2, ISOLATE_ACC_DOTS >= 1)
                b_A += _dot_safe(b_q, b_k2, ISOLATE_ACC_DOTS >= 1)

            # State pass: v_new = u - w @ h.
            p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_v = tl.dot(b_w, b_hb1)
            if K > 64:
                p_w = w + o_t[:, None] * (HV * K) + o_k2[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_v += tl.dot(b_w, b_hb2)
            p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v
            b_vn = b_v.to(q.dtype.element_ty)

            # Output epilogue.
            b_o = b_o * tl.math.exp2(b_g)[:, None]
            b_A = b_A * tl.math.exp2(b_g[:, None] - b_g[None, :])
            m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
            b_A = tl.where(m_A, b_A, 0.0)
            b_d = tl.dot(b_A.to(b_vn.dtype), b_vn)
            b_o = tl.fma(b_d, scale, b_o * scale)
            p_o = o + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

            # State decay and rank-BT update.
            b_v = b_v * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]
            b_g_last_exp = tl.math.exp2(b_g_last)
            b_h1 *= b_g_last_exp
            if K > 64:
                b_h2 *= b_g_last_exp
            b_v = b_v.to(k.dtype.element_ty)
            b_h1 += tl.dot(b_k1, b_v)
            if K > 64:
                b_h2 += tl.dot(b_k2, b_v)

        if EMIT_STATE:
            if (i_emit == NT) | (i_emit2 == NT):
                emit_ptr = emit_out + tl.where(i_emit == NT, s_emit, s_emit2) * EMIT_STRIDE
                p_em = emit_ptr + o_k1[:, None] + o_v[None, :] * K
                tl.store(p_em, b_h1.to(p_em.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
                if K > 64:
                    p_em = emit_ptr + o_k2[:, None] + o_v[None, :] * K
                    tl.store(
                        p_em, b_h2.to(p_em.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :]
                    )

        if STORE_FINAL_STATE:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])


def _select_bv(N: int, HV: int, V: int, device: torch.device) -> int:
    """Choose BV tile to maximize SM occupancy without sacrificing tensor-core width."""
    v_pow2 = triton.next_power_of_2(V)
    if v_pow2 <= 32:
        return v_pow2
    sms = _sm_count(device)
    # If BV=64 under-fills the GPU's SMs (e.g. B=1, HV=32, V=128 on 128-SM RTX 4090
    # -> 64 CTAs vs 128 SMs), drop to BV=32 to saturate all SMs with half the registers!
    if N * HV * triton.cdiv(V, 64) < sms:
        return 32
    return 64


def gdn_ho_fused_fwd(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    o_out: torch.Tensor | None = None,
    emit_chunk: torch.Tensor | None = None,
    emit_out: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    bv_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused state-walk + output emission from raw log-decay ``g``."""
    if not _HAS_TRITON:
        raise RuntimeError("gdn_ho_fused_fwd requires triton")

    B, T, H, K = q.shape
    HV, V = u.shape[2], u.shape[3]
    if K > 128:
        raise ValueError(f"gdn_ho_fused_fwd supports K <= 128, got K={K}")

    N = B if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    slotted, lanes, emit_rows, emit_stride = validate_emit(
        emit_chunk, emit_out, N=N, HV=HV, K=K, V=V
    )

    if o_out is None:
        o = torch.empty_like(u)
    else:
        if o_out.shape != u.shape or o_out.dtype != u.dtype or not o_out.is_contiguous():
            raise ValueError(
                f"o_out must match u shape/dtype and be contiguous, got {tuple(o_out.shape)} {o_out.dtype}"
            )
        o = o_out

    final_state = (
        torch.empty((N, HV, K, V), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )

    bv = bv_override if bv_override is not None else _select_bv(N, HV, V, q.device)
    bv = min(bv, triton.next_power_of_2(V))
    grid = (triton.cdiv(V, bv), N * HV)

    _gdn_ho_fused_kernel[grid](
        q=q,
        k=k,
        v=u,
        w=w,
        g=g,
        o=o,
        h0=initial_state,
        ht=final_state,
        state_indices=state_indices,
        emit_chunk=emit_chunk,
        emit_out=emit_out,
        cu_seqlens=cu_seqlens,
        scale=float(scale),
        T=T,
        EMIT_ROWS=emit_rows,
        EMIT_STRIDE=emit_stride,
        STATE_STRIDE=int(initial_state.stride(0)) if state_indices is not None else 0,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=GDN_CHUNK_SIZE,
        BV=bv,
        NATIVE_SLAB=state_indices is not None,
        EMIT_SLOTTED=slotted,
        EMIT_LANES=lanes,
        ISOLATE_ACC_DOTS=2 if _has_tensor_memory(q.device) else 0,
        num_warps=4,
        num_stages=2,
    )
    return o, final_state
