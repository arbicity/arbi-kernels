# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Generalized ``fractional_q4`` (INT4w x INT8a -> INT32) affine group-wise INT4 linear.

Exact weight dequantization specification (e.g. ``meta-models/Muse-Glimmer-1.5-30B-INT4``):
    ``W[n, k] = (float(q_u4[n, k]) + float(offset[n, k // G])) * float(scale[n, k // G])``
where ``q_u4 in [0..15]`` (low nibble = even col, high nibble = odd col),
``scale`` and ``offset`` are ``float16 [N, K // G]``, and ``G in {32, 64, 128, 256}``.

Algebraic zero-point split (zero FP16 dequant in mainloop):
    ``q_s = q_u4 - 8`` (signed ``int8`` in ``[-8, +7]``), ``off_s = offset + 8.0``
    ``Y_g = scale * (s_X * sum_{k in g}(X_i8[k] * q_s[k]) + off_s * sum_{k in g}(X[k]))``
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.hooks import DispatchHooks

FRACTIONAL_Q4_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128, 256})


def _validate_group_size(group_size: int) -> int:
    g = int(group_size)
    if g not in FRACTIONAL_Q4_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {sorted(FRACTIONAL_Q4_GROUP_SIZES)}, got {group_size}"
        )
    return g


@torch.no_grad()
def pack_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor | None = None,
    group_size: int = 256,
    *,
    w_zero_point: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack raw HuggingFace/Muse-Glimmer ``fractional_q4`` or AWQ/GPTQ-asym INT4 tensors.

    Lossless and bit-exact reversible via :func:`unpack_fractional_q4`.

    Args:
        weight_packed: ``uint8 [N, K // 2]`` (low nibble = even k, high nibble = odd k).
        weight_scale: ``float16 [N, K // group_size]``.
        weight_offset: Optional ``float16 [N, K // group_size]`` (fractional zero-point for
            ``(q + offset) * scale``). Mutually exclusive with ``w_zero_point``.
        group_size: Group size in ``{32, 64, 128, 256}``.
        w_zero_point: Optional ``[N, K // group_size]`` zero-point for asymmetric INT4
            ``(q - zp) * scale`` (packed as ``offset = -zp``). If both ``weight_offset`` and
            ``w_zero_point`` are ``None``, defaults to symmetric unsigned INT4 (``offset = -8.0``).

    Returns:
        ``(w_packed, w_so)`` where:
        - ``w_packed``: ``uint8 [N_pad16 // 16, K // 32, 16, 16]`` where each 16-byte chunk
          holds 32 nibbles with low nibbles ``k=0..15`` and high nibbles ``k=16..31``.
        - ``w_so``: ``float16 [K // group_size, N_pad16, 2]`` with ``[..., 0] = scale`` and
          ``[..., 1] = offset``.
    """
    g = _validate_group_size(group_size)
    if weight_offset is not None and w_zero_point is not None:
        raise ValueError("Pass at most one of weight_offset and w_zero_point")
    if weight_packed.dtype != torch.uint8 or weight_packed.ndim != 2:
        raise ValueError(
            f"weight_packed must be uint8 [N, K//2], got {weight_packed.dtype} {tuple(weight_packed.shape)}"
        )
    n_out = int(weight_packed.shape[0])
    k_in = int(weight_packed.shape[1]) * 2
    if k_in == 0 or k_in % g != 0:
        raise ValueError(f"K={k_in} must be a positive multiple of group_size={g}")
    num_g = k_in // g
    if weight_offset is None:
        if w_zero_point is not None:
            weight_offset = -w_zero_point.to(torch.float16)
        else:
            weight_offset = torch.full(
                (n_out, num_g), -8.0, dtype=torch.float16, device=weight_scale.device
            )
    if tuple(weight_scale.shape) != (n_out, num_g) or tuple(weight_offset.shape) != (n_out, num_g):
        raise ValueError(
            f"weight_scale/weight_offset must have shape {(n_out, num_g)}, "
            f"got {tuple(weight_scale.shape)} and {tuple(weight_offset.shape)}"
        )

    n_pad16 = ((n_out + 15) // 16) * 16
    wp = weight_packed.contiguous()
    if n_pad16 != n_out:
        wp = F.pad(wp, (0, 0, 0, n_pad16 - n_out), value=0)

    # Unpack [N_pad16, K//2] -> [N_pad16, K] uint8 nibbles in [0..15]
    q_even = wp & 0x0F
    q_odd = (wp >> 4) & 0x0F
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n_pad16, k_in)

    # Tile to [N_pad16//16, K//32, 16, 16] with low nibble = k[0..15], high nibble = k[16..31]
    q_tiled = q.reshape(n_pad16 // 16, 16, k_in // 32, 2, 16).permute(0, 2, 1, 3, 4)
    w_packed = (q_tiled[..., 0, :] | (q_tiled[..., 1, :] << 4)).contiguous()

    # Pack (scale, offset) -> [K//G, N_pad16, 2] float16
    ws = weight_scale.to(torch.float16).contiguous()
    wo = weight_offset.to(torch.float16).contiguous()
    if n_pad16 != n_out:
        ws = F.pad(ws, (0, 0, 0, n_pad16 - n_out), value=0.0)
        wo = F.pad(wo, (0, 0, 0, n_pad16 - n_out), value=0.0)
    w_so = torch.stack((ws.t(), wo.t()), dim=-1).contiguous()
    return w_packed, w_so


@torch.no_grad()
def unpack_fractional_q4(
    w_packed: torch.Tensor,
    w_so: torch.Tensor,
    n_out: int,
    group_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit inverse of :func:`pack_fractional_q4`."""
    _validate_group_size(group_size)
    if w_packed.ndim != 4 or w_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected 4D uint8 w_packed, got {w_packed.dtype} {tuple(w_packed.shape)}"
        )
    n_pad16 = int(w_packed.shape[0]) * 16
    k_in = int(w_packed.shape[1]) * 32
    lo = w_packed & 0x0F
    hi = (w_packed >> 4) & 0x0F
    q = torch.stack((lo, hi), dim=-2).permute(0, 2, 1, 3, 4).reshape(n_pad16, k_in)[:n_out]
    weight_packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    weight_scale = w_so[:, :n_out, 0].t().contiguous()
    weight_offset = w_so[:, :n_out, 1].t().contiguous()
    return weight_packed, weight_scale, weight_offset


@torch.no_grad()
def dequant_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference dequantization of ``fractional_q4`` weights.

    ``W[n, k] = (float(q_u4[n, k]) + float(offset[n, k // G])) * float(scale[n, k // G])``.
    """
    g = _validate_group_size(group_size)
    n_out = int(weight_packed.shape[0])
    k_in = int(weight_packed.shape[1]) * 2
    q_even = (weight_packed & 0x0F).to(torch.float32)
    q_odd = ((weight_packed >> 4) & 0x0F).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n_out, k_in // g, g)
    scale = weight_scale.to(torch.float32).unsqueeze(-1)
    offset = weight_offset.to(torch.float32).unsqueeze(-1)
    w = ((q + offset) * scale).reshape(n_out, k_in)
    return w.to(dtype)


@torch.no_grad()
def fractional_q4_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor | None = None,
    *,
    group_size: int = 256,
    n_out: int | None = None,
    out_dtype: torch.dtype | None = None,
    act_bits: int = 8,
    act_group_size: int | None = None,
    act_clip: float = 1.0,
    had128: bool = False,
    force_mma: int = 0,
    w_zero_point: torch.Tensor | None = None,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Generalized ``fractional_q4`` (W4A8 / native W4A4 ``m16n8k64``) linear forward.

    Accepts either:
    - **Pre-packed weights** from :func:`pack_fractional_q4`:
      ``fractional_q4_linear(x, w_packed, w_so, group_size=256, n_out=N)``
      (detected when ``weight_offset is None`` and ``weight_packed.ndim == 4``).
    - **Raw unpacked weights**:
      ``fractional_q4_linear(x, weight_packed, weight_scale, weight_offset, group_size=256)``.

    Args:
        act_bits: Activation bitwidth (``8`` for bit-exact W4A8 via 2-plane ``m16n8k64`` on
            Ampere/Ada or ``m16n8k32`` on Hopper/Blackwell; ``4`` for native W4A4 ``s4 x s4``).
        act_group_size: Optional activation quantization group size (``32``, ``64``, ``128``, or
            ``256``; must be ``<= group_size``). Defaults to ``group_size``.
        act_clip: Symmetric clipping ratio in ``(0, 1]`` applied to ``amax`` for ``act_bits=4``.
        had128: If ``True``, apply online Sylvester ``H_128`` rotation to activations before
            quantization (for use with ``H_128``-rotated weights).
        force_mma: Backend override: ``0`` (auto), ``4`` (force ``m16n8k64`` on ``sm_80..89``),
            or ``8`` (force ``m16n8k32`` ``s8 x s8``).

    Supports ``M = 1..4096+`` (arbitrary leading batch dimensions),
    ``group_size in {32, 64, 128, 256}``, and ``bfloat16`` / ``float16`` outputs.
    """
    g = _validate_group_size(group_size)
    if act_bits not in (4, 8):
        raise ValueError(f"act_bits must be 4 or 8, got {act_bits}")
    act_g = g if act_group_size is None else _validate_group_size(act_group_size)
    if act_g > g:
        raise ValueError(f"act_group_size ({act_g}) must be <= group_size ({g})")
    if not (0.0 < float(act_clip) <= 1.0):
        raise ValueError(f"act_clip must be in (0, 1], got {act_clip}")
    if force_mma not in (0, 4, 8):
        raise ValueError(f"force_mma must be 0, 4, or 8, got {force_mma}")

    target_dtype = out_dtype or x.dtype
    orig_shape = x.shape
    k_in = int(orig_shape[-1])
    x_2d = x.reshape(-1, k_in)
    m_rows = int(x_2d.shape[0])

    is_packed = (
        weight_offset is None
        and weight_packed.ndim == 4
        and weight_scale.ndim == 3
        and weight_scale.shape[-1] == 2
    )

    if is_packed:
        w_packed = weight_packed
        w_so = weight_scale
        n_resolved = int(n_out) if n_out is not None else int(w_packed.shape[0]) * 16
        w_zp_packed: torch.Tensor | None = None
        if w_zero_point is not None:
            n_pad16 = int(w_packed.shape[0]) * 16
            num_g = k_in // g
            zp = w_zero_point.to(torch.float16)
            if tuple(zp.shape) == (num_g, n_pad16):
                w_zp_packed = zp.contiguous()
            elif tuple(zp.shape) == (n_resolved, num_g):
                if n_pad16 != n_resolved:
                    zp = F.pad(zp, (0, 0, 0, n_pad16 - n_resolved), value=0.0)
                w_zp_packed = zp.t().contiguous()
            else:
                raise ValueError(
                    f"w_zero_point must have shape {(num_g, n_pad16)} or {(n_resolved, num_g)}, "
                    f"got {tuple(w_zero_point.shape)}"
                )
    else:
        if weight_offset is not None and w_zero_point is not None:
            raise ValueError("Pass at most one of weight_offset and w_zero_point")
        if weight_offset is None and w_zero_point is not None:
            weight_offset = -w_zero_point.to(torch.float16)
        if weight_offset is None:
            raise ValueError(
                "weight_offset or w_zero_point is required when passing unpacked 2D weight_packed/weight_scale"
            )
        n_resolved = int(weight_packed.shape[0])
        w_zp_packed = None

    ops = get_cuda_ops() if x.is_cuda and weight_packed.is_cuda and weight_scale.is_cuda else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "fractional_q4_linear")
        and k_in % g == 0
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and target_dtype in (torch.bfloat16, torch.float16)
    )

    if can_cuda:
        if not is_packed:
            w_packed, w_so = pack_fractional_q4(
                weight_packed, weight_scale, weight_offset, group_size=g
            )
        if hooks is not None:
            use_decode = (
                force_mma == 0
                and act_bits == 8
                and not had128
                and act_g == g
                and 1 <= m_rows <= 16
                and k_in % 128 == 0
            )
            path = (
                "fractional_q4_decode"
                if use_decode
                else ("fractional_q4_w4a4_prefill" if act_bits == 4 else "fractional_q4_prefill")
            )
            hooks.record_dispatch(path)
            hooks.record_site(
                "fractional_q4",
                f"g{g}",
                "w4a16_tc"
                if (use_decode and m_rows >= 2)
                else ("w4a4_i4" if act_bits == 4 else "w4a8_i8"),
            )
        out = torch.empty((m_rows, n_resolved), dtype=target_dtype, device=x.device)
        if w_zp_packed is not None:
            ops.fractional_q4_linear(
                x_2d.contiguous(),
                w_packed.contiguous(),
                w_so.contiguous(),
                g,
                n_resolved,
                None,
                None,
                out,
                int(act_bits),
                int(act_g),
                float(act_clip),
                bool(had128),
                int(force_mma),
                w_zp_packed,
            )
        else:
            ops.fractional_q4_linear(
                x_2d.contiguous(),
                w_packed.contiguous(),
                w_so.contiguous(),
                g,
                n_resolved,
                None,
                None,
                out,
                int(act_bits),
                int(act_g),
                float(act_clip),
                bool(had128),
                int(force_mma),
            )
        return out.reshape(*orig_shape[:-1], n_resolved)

    # Verified PyTorch reference fallback (CPU or uncompiled extension)
    if hooks is not None:
        hooks.record_dispatch("fractional_q4_reference")
        hooks.record_site("fractional_q4", f"g{g}", "f32_ref")
    if is_packed:
        raw_wp, raw_ws, raw_wo = unpack_fractional_q4(
            w_packed, w_so, n_out=n_resolved, group_size=g
        )
        if w_zp_packed is not None:
            raw_wo = (-w_zp_packed[:, :n_resolved]).t().contiguous()
    else:
        raw_wp, raw_ws, raw_wo = weight_packed, weight_scale, weight_offset
    w = dequant_fractional_q4(raw_wp, raw_ws, raw_wo, group_size=g, dtype=torch.float32)
    x_ref = x.float()
    if had128:
        from arbi_kernels.format import sylvester_had128

        h128 = sylvester_had128(x.device)
        x_ref = (x_ref.reshape(-1, k_in // 128, 128) @ h128).reshape(*orig_shape)
    return F.linear(x_ref, w).to(target_dtype)


@torch.no_grad()
def w4a4_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor | None = None,
    *,
    group_size: int = 256,
    act_group_size: int | None = None,
    act_clip: float = 1.0,
    had128: bool = False,
    n_out: int | None = None,
    out_dtype: torch.dtype | None = None,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Native ``W4A4`` (``m16n8k64`` ``s4 x s4``) linear forward for ``fractional_q4`` weights."""
    return fractional_q4_linear(
        x,
        weight_packed,
        weight_scale,
        weight_offset,
        group_size=group_size,
        n_out=n_out,
        out_dtype=out_dtype,
        act_bits=4,
        act_group_size=act_group_size,
        act_clip=act_clip,
        had128=had128,
        hooks=hooks,
    )
