# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Fused chunk-local cumsum + KKT + fp32 triangular solve + WY (W, U) builder.

Computes the chunk-64 WY representation ``(W, U)`` in a SINGLE Triton launch:

1. In-register ``g_cs = cumsum(g) * RCP_LN2`` (eliminates ``chunk_local_cumsum``
   kernel launch and the ``g_cumsum`` DRAM tensor).
2. Block-16 ``K @ K^T`` scaled by ``beta_i * exp2(g_cs_i - g_cs_j)`` (K loaded
   once from DRAM and reused for both ``K @ K^T`` and ``W``).
3. Exact true-FP32 (``input_precision="ieee"``) inversion of the 4 diagonal
   16x16 unit lower-triangular blocks via recursive doubling
   ``(I + N)^{-1} = (I - N)(I + N^2)(I + N^4)(I + N^8)`` (exact since
   ``N^{16} = 0`` for strictly lower-triangular 16x16 ``N``).
4. Block-16 forward substitution directly producing ``W = L^{-1} (k * beta * exp2(g_cs))``
   and ``U = L^{-1} (v * beta)`` without materializing the 64x64 inverse matrix
   ``A_inv`` in DRAM or computing its 6 off-diagonal inverse blocks.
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


if _HAS_TRITON:

    @triton.jit
    def _inv_unit_tril_16(N):
        """Exact true-fp32 inverse of ``(I + N)`` for strictly lower-triangular 16x16 ``N``."""
        eye = (tl.arange(0, 16)[:, None] == tl.arange(0, 16)[None, :]).to(tl.float32)
        inv = eye - N
        p = tl.dot(N, N, input_precision="ieee")
        inv = inv + tl.dot(inv, p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = inv + tl.dot(inv, p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = inv + tl.dot(inv, p, input_precision="ieee")
        return inv

    @triton.jit(do_not_specialize=["T"])
    def _gdn_fused_wy_kernel(
        K_ptr,
        V_ptr,
        G_ptr,
        B_ptr,
        W_ptr,
        U_ptr,
        CU_ptr,
        IDX_ptr,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """One CTA per ``(chunk, hv)`` computes W and U in a single fused pass."""
        pid = tl.program_id(0)
        i_hv = pid % HV
        i_chunk = pid // HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_n = tl.load(IDX_ptr + 2 * i_chunk).to(tl.int64)
            i_c = tl.load(IDX_ptr + 2 * i_chunk + 1).to(tl.int64)
            bos = tl.load(CU_ptr + i_n).to(tl.int64)
            eos = tl.load(CU_ptr + i_n + 1).to(tl.int64)
            seq_len = eos - bos
        else:
            nt = tl.cdiv(T, 64)
            i_n = i_chunk // nt
            i_c = i_chunk % nt
            bos = i_n.to(tl.int64) * T
            seq_len = T

        t_base = i_c * 64
        o16 = tl.arange(0, 16)
        ok = tl.arange(0, BK)
        mk = ok < K
        ov = tl.arange(0, BV)
        mv = ov < V

        r0 = t_base + o16
        r1 = t_base + 16 + o16
        r2 = t_base + 32 + o16
        r3 = t_base + 48 + o16
        m0 = r0 < seq_len
        m1 = r1 < seq_len
        m2 = r2 < seq_len
        m3 = r3 < seq_len

        # 1. In-register chunk-local cumsum in log2 space (4 x 16-token slices).
        s0 = (bos + r0) * HV + i_hv
        s1 = (bos + r1) * HV + i_hv
        s2 = (bos + r2) * HV + i_hv
        s3 = (bos + r3) * HV + i_hv

        rcp_ln2: tl.constexpr = 1.4426950408889634
        g0_raw = tl.load(G_ptr + s0, mask=m0, other=0.0).to(tl.float32)
        g1_raw = tl.load(G_ptr + s1, mask=m1, other=0.0).to(tl.float32)
        g2_raw = tl.load(G_ptr + s2, mask=m2, other=0.0).to(tl.float32)
        g3_raw = tl.load(G_ptr + s3, mask=m3, other=0.0).to(tl.float32)

        g0 = tl.cumsum(g0_raw, axis=0) * rcp_ln2
        g0_end = tl.sum(g0_raw, axis=0) * rcp_ln2
        g1 = g0_end + tl.cumsum(g1_raw, axis=0) * rcp_ln2
        g1_end = g0_end + tl.sum(g1_raw, axis=0) * rcp_ln2
        g2 = g1_end + tl.cumsum(g2_raw, axis=0) * rcp_ln2
        g2_end = g1_end + tl.sum(g2_raw, axis=0) * rcp_ln2
        g3 = g2_end + tl.cumsum(g3_raw, axis=0) * rcp_ln2

        b0 = tl.load(B_ptr + s0, mask=m0, other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + s1, mask=m1, other=0.0).to(tl.float32)
        b2 = tl.load(B_ptr + s2, mask=m2, other=0.0).to(tl.float32)
        b3 = tl.load(B_ptr + s3, mask=m3, other=0.0).to(tl.float32)

        # 2. Load K blocks ONCE (4 x [16, BK]).
        k_base = K_ptr + i_h.to(tl.int64) * K
        k_stride = H * K
        k0 = tl.load(
            k_base + (bos + r0)[:, None] * k_stride + ok[None, :],
            mask=m0[:, None] & mk[None, :],
            other=0.0,
        )
        k1 = tl.load(
            k_base + (bos + r1)[:, None] * k_stride + ok[None, :],
            mask=m1[:, None] & mk[None, :],
            other=0.0,
        )
        k2 = tl.load(
            k_base + (bos + r2)[:, None] * k_stride + ok[None, :],
            mask=m2[:, None] & mk[None, :],
            other=0.0,
        )
        k3 = tl.load(
            k_base + (bos + r3)[:, None] * k_stride + ok[None, :],
            mask=m3[:, None] & mk[None, :],
            other=0.0,
        )

        # 3. Compute 4 diagonal strictly-lower-triangular 16x16 blocks & invert in true fp32.
        tril16 = o16[:, None] > o16[None, :]
        L00 = tl.where(
            tril16,
            tl.dot(k0, tl.trans(k0)) * (b0[:, None] * tl.math.exp2(g0[:, None] - g0[None, :])),
            0.0,
        )
        L11 = tl.where(
            tril16,
            tl.dot(k1, tl.trans(k1)) * (b1[:, None] * tl.math.exp2(g1[:, None] - g1[None, :])),
            0.0,
        )
        L22 = tl.where(
            tril16,
            tl.dot(k2, tl.trans(k2)) * (b2[:, None] * tl.math.exp2(g2[:, None] - g2[None, :])),
            0.0,
        )
        L33 = tl.where(
            tril16,
            tl.dot(k3, tl.trans(k3)) * (b3[:, None] * tl.math.exp2(g3[:, None] - g3[None, :])),
            0.0,
        )

        M00 = _inv_unit_tril_16(L00)
        M11 = _inv_unit_tril_16(L11)
        M22 = _inv_unit_tril_16(L22)
        M33 = _inv_unit_tril_16(L33)

        # 4. Compute 6 off-diagonal 16x16 blocks L_{ab} = beta_a * exp2(g_a - g_b) * (k_a @ k_b^T).
        L10 = tl.dot(k1, tl.trans(k0)) * (b1[:, None] * tl.math.exp2(g1[:, None] - g0[None, :]))
        L20 = tl.dot(k2, tl.trans(k0)) * (b2[:, None] * tl.math.exp2(g2[:, None] - g0[None, :]))
        L21 = tl.dot(k2, tl.trans(k1)) * (b2[:, None] * tl.math.exp2(g2[:, None] - g1[None, :]))
        L30 = tl.dot(k3, tl.trans(k0)) * (b3[:, None] * tl.math.exp2(g3[:, None] - g0[None, :]))
        L31 = tl.dot(k3, tl.trans(k1)) * (b3[:, None] * tl.math.exp2(g3[:, None] - g1[None, :]))
        L32 = tl.dot(k3, tl.trans(k2)) * (b3[:, None] * tl.math.exp2(g3[:, None] - g2[None, :]))

        # Zero out-of-bounds rows on off-diagonal blocks for partial tail chunks.
        L10 = tl.where(m1[:, None] & m0[None, :], L10, 0.0)
        L20 = tl.where(m2[:, None] & m0[None, :], L20, 0.0)
        L21 = tl.where(m2[:, None] & m1[None, :], L21, 0.0)
        L30 = tl.where(m3[:, None] & m0[None, :], L30, 0.0)
        L31 = tl.where(m3[:, None] & m1[None, :], L31, 0.0)
        L32 = tl.where(m3[:, None] & m2[None, :], L32, 0.0)

        # 5. Compute the 6 off-diagonal 16x16 blocks of M = (I + L)^{-1} in true fp32.
        #    Avoids cascaded bf16 rounding across the 4 sub-blocks while keeping
        #    the entire 64x64 inverse in registers (zero A_inv DRAM traffic).
        M10 = -tl.dot(M11, tl.dot(L10, M00, input_precision="ieee"), input_precision="ieee")
        M21 = -tl.dot(M22, tl.dot(L21, M11, input_precision="ieee"), input_precision="ieee")
        M32 = -tl.dot(M33, tl.dot(L32, M22, input_precision="ieee"), input_precision="ieee")
        M20 = -tl.dot(
            M22,
            tl.dot(L20, M00, input_precision="ieee") + tl.dot(L21, M10, input_precision="ieee"),
            input_precision="ieee",
        )
        M31 = -tl.dot(
            M33,
            tl.dot(L31, M11, input_precision="ieee") + tl.dot(L32, M21, input_precision="ieee"),
            input_precision="ieee",
        )
        M30 = -tl.dot(
            M33,
            tl.dot(L30, M00, input_precision="ieee")
            + tl.dot(L31, M10, input_precision="ieee")
            + tl.dot(L32, M20, input_precision="ieee"),
            input_precision="ieee",
        )

        act_ty = K_ptr.dtype.element_ty
        M00_a = M00.to(act_ty)
        M11_a = M11.to(act_ty)
        M22_a = M22.to(act_ty)
        M33_a = M33.to(act_ty)
        M10_a = M10.to(act_ty)
        M20_a = M20.to(act_ty)
        M21_a = M21.to(act_ty)
        M30_a = M30.to(act_ty)
        M31_a = M31.to(act_ty)
        M32_a = M32.to(act_ty)

        # 6. Compute W = M @ (k * beta * exp2(g_cs)) directly from k0..k3 in registers.
        xk0 = (k0.to(tl.float32) * (b0 * tl.math.exp2(g0))[:, None]).to(act_ty)
        xk1 = (k1.to(tl.float32) * (b1 * tl.math.exp2(g1))[:, None]).to(act_ty)
        xk2 = (k2.to(tl.float32) * (b2 * tl.math.exp2(g2))[:, None]).to(act_ty)
        xk3 = (k3.to(tl.float32) * (b3 * tl.math.exp2(g3))[:, None]).to(act_ty)

        w0 = tl.dot(M00_a, xk0).to(act_ty)
        w1 = (tl.dot(M10_a, xk0) + tl.dot(M11_a, xk1)).to(act_ty)
        w2 = (tl.dot(M20_a, xk0) + tl.dot(M21_a, xk1) + tl.dot(M22_a, xk2)).to(act_ty)
        w3 = (tl.dot(M30_a, xk0) + tl.dot(M31_a, xk1) + tl.dot(M32_a, xk2) + tl.dot(M33_a, xk3)).to(
            act_ty
        )

        w_base = W_ptr + i_hv.to(tl.int64) * K
        w_stride = HV * K
        tl.store(
            w_base + (bos + r0)[:, None] * w_stride + ok[None, :],
            w0,
            mask=m0[:, None] & mk[None, :],
        )
        tl.store(
            w_base + (bos + r1)[:, None] * w_stride + ok[None, :],
            w1,
            mask=m1[:, None] & mk[None, :],
        )
        tl.store(
            w_base + (bos + r2)[:, None] * w_stride + ok[None, :],
            w2,
            mask=m2[:, None] & mk[None, :],
        )
        tl.store(
            w_base + (bos + r3)[:, None] * w_stride + ok[None, :],
            w3,
            mask=m3[:, None] & mk[None, :],
        )

        # 7. Load V blocks (4 x [16, BV]) and compute U = M @ (v * beta).
        v_base = V_ptr + i_hv.to(tl.int64) * V
        u_base = U_ptr + i_hv.to(tl.int64) * V
        v_stride = HV * V

        v0 = tl.load(
            v_base + (bos + r0)[:, None] * v_stride + ov[None, :],
            mask=m0[:, None] & mv[None, :],
            other=0.0,
        )
        v1 = tl.load(
            v_base + (bos + r1)[:, None] * v_stride + ov[None, :],
            mask=m1[:, None] & mv[None, :],
            other=0.0,
        )
        v2 = tl.load(
            v_base + (bos + r2)[:, None] * v_stride + ov[None, :],
            mask=m2[:, None] & mv[None, :],
            other=0.0,
        )
        v3 = tl.load(
            v_base + (bos + r3)[:, None] * v_stride + ov[None, :],
            mask=m3[:, None] & mv[None, :],
            other=0.0,
        )

        xv0 = (v0.to(tl.float32) * b0[:, None]).to(act_ty)
        xv1 = (v1.to(tl.float32) * b1[:, None]).to(act_ty)
        xv2 = (v2.to(tl.float32) * b2[:, None]).to(act_ty)
        xv3 = (v3.to(tl.float32) * b3[:, None]).to(act_ty)

        u0 = tl.dot(M00_a, xv0).to(act_ty)
        u1 = (tl.dot(M10_a, xv0) + tl.dot(M11_a, xv1)).to(act_ty)
        u2 = (tl.dot(M20_a, xv0) + tl.dot(M21_a, xv1) + tl.dot(M22_a, xv2)).to(act_ty)
        u3 = (tl.dot(M30_a, xv0) + tl.dot(M31_a, xv1) + tl.dot(M32_a, xv2) + tl.dot(M33_a, xv3)).to(
            act_ty
        )

        tl.store(
            u_base + (bos + r0)[:, None] * v_stride + ov[None, :],
            u0,
            mask=m0[:, None] & mv[None, :],
        )
        tl.store(
            u_base + (bos + r1)[:, None] * v_stride + ov[None, :],
            u1,
            mask=m1[:, None] & mv[None, :],
        )
        tl.store(
            u_base + (bos + r2)[:, None] * v_stride + ov[None, :],
            u2,
            mask=m2[:, None] & mv[None, :],
        )
        tl.store(
            u_base + (bos + r3)[:, None] * v_stride + ov[None, :],
            u3,
            mask=m3[:, None] & mv[None, :],
        )


def gdn_fused_wy_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute WY representation ``(w, u)`` from raw log-decay ``g`` in one fused launch.

    ``k``: ``(B, T, H, K)``, ``v``: ``(B, T, HV, V)``, ``g`` / ``beta``: ``(B, T, HV)``.
    Returns ``(w, u)`` with ``w`` of shape ``(B, T, HV, K)`` and ``u`` of shape
    ``(B, T, HV, V)`` in ``k.dtype``.
    """
    if not _HAS_TRITON:
        raise RuntimeError("gdn_fused_wy_fwd requires triton")
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    is_varlen = cu_seqlens is not None
    if is_varlen:
        if chunk_indices is None:
            raise ValueError("chunk_indices must be provided when cu_seqlens is set")
        num_chunks = int(chunk_indices.shape[0])
    else:
        num_chunks = B * triton.cdiv(T, GDN_CHUNK_SIZE)

    w = torch.empty((B, T, HV, K), dtype=k.dtype, device=k.device)
    u = torch.empty((B, T, HV, V), dtype=v.dtype, device=v.device)
    if num_chunks == 0:
        return w, u

    BK = max(16, triton.next_power_of_2(K))
    BV = max(16, triton.next_power_of_2(V))

    _gdn_fused_wy_kernel[(num_chunks * HV,)](
        k,
        v,
        g,
        beta,
        w,
        u,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=2,
    )
    return w, u
