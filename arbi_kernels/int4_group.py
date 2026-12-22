# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""AWQ and GPTQ INT4 groupwise tile repacking and dense decode wrappers.

Wraps ``torch.ops.arbi_kernels.awq_int4_dense_decode`` and
``torch.ops.arbi_kernels.gptq_int4_dense_decode`` (backed by
``AwqInt4Policy<GroupSize>`` and ``GptqInt4Policy<GroupSize, V1Zero>`` in
``csrc/format/int4_group_policy.cuh``), with pure-PyTorch reference fallbacks
and chunked ``tensor_core_perm`` weight repacking.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.fractional_q4 import FRACTIONAL_Q4_GROUP_SIZES
from arbi_kernels.hooks import DispatchHooks

#: Supported group sizes for ``awq_int4_dense_decode``.
AWQ_INT4_GROUP_SIZES: frozenset[int] = frozenset({16, 32, 64, 128})
#: Supported group sizes for ``gptq_int4_dense_decode``.
GPTQ_INT4_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})
#: Maximum token rows for the FP16-operand ``WeightFormat`` dense decode ring.
INT4_GROUP_DECODE_MAX_ROWS = 64

#: AWQ reverse-order nibble permutation ``{0, 4, 1, 5, 2, 6, 3, 7}``.
_AWQ_NIBBLE_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

# Position-order index tables for 16x16 tensor_core_perm tiles:
# lane t = 4*g + a holds cols (g, g+8) over k rows {2a, 2a+1, 2a+8, 2a+9}.
_N_IDX_TUPLE: tuple[int, ...] = tuple(
    ((t >> 2) + 8 * (p >> 2)) for t in range(32) for p in range(8)
)
_K_IDX_TUPLE: tuple[int, ...] = tuple(
    (2 * (t & 3) + (p & 1) + 8 * ((p >> 1) & 1)) for t in range(32) for p in range(8)
)

_PERM_IDX_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_CTR_POOL: dict[tuple[str, int], torch.Tensor] = {}


def _perm_indices(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _PERM_IDX_CACHE.get(key)
    if cached is None:
        n_idx = torch.tensor(_N_IDX_TUPLE, dtype=torch.long, device=device)
        k_idx = torch.tensor(_K_IDX_TUPLE, dtype=torch.long, device=device)
        awq_order = torch.tensor(_AWQ_NIBBLE_ORDER, dtype=torch.long, device=device)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device)
        cached = (n_idx, k_idx, awq_order, shifts)
        _PERM_IDX_CACHE[key] = cached
    return cached


def _int4_decode_ctr(device: torch.device, bands: int) -> torch.Tensor:
    key = (str(device), bands)
    buf = _CTR_POOL.get(key)
    if buf is None:
        buf = torch.zeros((bands,), dtype=torch.int32, device=device)
        _CTR_POOL[key] = buf
    return buf


def _pack_nk_u4_to_tiles(q_nk: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, K]`` unsigned 4-bit integers (0..15) into ``[K//16, N//16, 32]`` int32 tiles."""
    n_dim, k_dim = int(q_nk.shape[0]), int(q_nk.shape[1])
    n_idx, k_idx, _, shifts = _perm_indices(q_nk.device)
    # [N//16, 16, K//16, 16] -> [K//16, N//16, 16, 16]
    tiles_16 = q_nk.reshape(n_dim // 16, 16, k_dim // 16, 16).permute(2, 0, 1, 3)
    # [K//16, N//16, 32, 8] in lane/position order
    lp = tiles_16[:, :, n_idx, k_idx].reshape(k_dim // 16, n_dim // 16, 32, 8).to(torch.int32)
    packed = torch.zeros((k_dim // 16, n_dim // 16, 32), dtype=torch.int32, device=q_nk.device)
    for p in range(8):
        packed |= (lp[..., p] & 0xF) << shifts[p]
    return packed


@torch.no_grad()
def repack_int4_tiles(
    qweight: torch.Tensor,
    *,
    layout: str = "awq",
    chunk_n: int = 1024,
) -> torch.Tensor:
    """Repack INT4 weights into K-major 16x16 ``tensor_core_perm`` tiles ``[K//16, N//16, 32]``.

    Chunked along ``N`` to keep transient memory bounded even on large vocab heads.

    Supported layouts:
    - ``"awq"``: legacy AWQ ``qweight`` ``[K, N // 8]`` int32, AWQ nibble order
      ``{0, 4, 1, 5, 2, 6, 3, 7}``.
    - ``"gptq"``: standard GPTQ ``qweight`` ``[K // 8, N]`` int32, sequential nibbles
      along ``K``.
    - ``"pack_quantized"``: compressed-tensors ``weight_packed`` ``[N, K // 8]`` int32,
      sequential nibbles along ``K``.
    """
    if qweight.ndim != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"repack_int4_tiles: expected 2D int32 tensor, got shape={tuple(qweight.shape)} "
            f"dtype={qweight.dtype}"
        )
    if chunk_n <= 0 or chunk_n % 16 != 0:
        raise ValueError(
            f"repack_int4_tiles: chunk_n must be a positive multiple of 16, got {chunk_n}"
        )

    dev = qweight.device
    _, _, awq_order, shifts = _perm_indices(dev)

    if layout == "awq":
        k_dim = int(qweight.shape[0])
        n_dim = int(qweight.shape[1]) * 8
    elif layout == "gptq":
        k_dim = int(qweight.shape[0]) * 8
        n_dim = int(qweight.shape[1])
    elif layout == "pack_quantized":
        n_dim = int(qweight.shape[0])
        k_dim = int(qweight.shape[1]) * 8
    else:
        raise ValueError(
            f"repack_int4_tiles: layout must be 'awq', 'gptq', or 'pack_quantized'; got {layout!r}"
        )

    if k_dim % 16 != 0 or n_dim % 16 != 0:
        raise ValueError(
            f"repack_int4_tiles: K and N must be multiples of 16; got K={k_dim}, N={n_dim}"
        )

    out = torch.empty((k_dim // 16, n_dim // 16, 32), dtype=torch.int32, device=dev)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        cn = n1 - n0
        if layout == "awq":
            # qweight[:, n0//8 : n1//8] is [K, cn//8] int32 with AWQ nibble order
            qw_slice = qweight[:, n0 // 8 : n1 // 8]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF  # [K, cn//8, 8]
            unpacked = unpacked[:, :, awq_order].reshape(k_dim, cn)  # [K, cn]
            q_nk = unpacked.t().contiguous()  # [cn, K]
        elif layout == "gptq":
            # qweight[:, n0:n1] is [K//8, cn] int32 with sequential nibbles along K
            qw_slice = qweight[:, n0:n1]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF  # [K//8, cn, 8]
            q_nk = unpacked.permute(1, 0, 2).reshape(cn, k_dim).contiguous()
        else:
            # pack_quantized: qweight[n0:n1, :] is [cn, K//8] int32 sequential along K
            qw_slice = qweight[n0:n1, :]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF  # [cn, K//8, 8]
            q_nk = unpacked.reshape(cn, k_dim).contiguous()
        out[:, n0 // 16 : n1 // 16, :] = _pack_nk_u4_to_tiles(q_nk)
    return out


def repack_awq_int4_tiles(qweight: torch.Tensor, *, chunk_n: int = 1024) -> torch.Tensor:
    """Repack legacy AWQ ``qweight`` ``[K, N//8]`` int32 into ``[K//16, N//16, 32]`` tiles."""
    return repack_int4_tiles(qweight, layout="awq", chunk_n=chunk_n)


def repack_gptq_int4_tiles(
    qweight: torch.Tensor, *, layout: str = "gptq", chunk_n: int = 1024
) -> torch.Tensor:
    """Repack GPTQ (``[K//8, N]``) or pack-quantized (``[N, K//8]``) int32 weights into tiles."""
    if layout not in ("gptq", "pack_quantized"):
        raise ValueError(
            f"repack_gptq_int4_tiles: layout must be 'gptq' or 'pack_quantized'; got {layout!r}"
        )
    return repack_int4_tiles(qweight, layout=layout, chunk_n=chunk_n)


_RING_N_IDX_TUPLE: tuple[int, ...] = tuple(
    ((t >> 2) + 8 * ((p >> 1) & 1)) for t in range(32) for p in range(8)
)
_RING_K_IDX_TUPLE: tuple[int, ...] = tuple(
    (2 * (t & 3) + (p >> 2) + 8 * (p & 1)) for t in range(32) for p in range(8)
)
_RING_PERM_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _ring_perm_indices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _RING_PERM_CACHE.get(key)
    if cached is None:
        cached = (
            torch.tensor(_RING_N_IDX_TUPLE, dtype=torch.long, device=device),
            torch.tensor(_RING_K_IDX_TUPLE, dtype=torch.long, device=device),
        )
        _RING_PERM_CACHE[key] = cached
    return cached


@torch.no_grad()
def repack_int4_to_ring(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    layout: str = "awq",
    group_size: int = 128,
    v1_zero: bool = True,
    chunk_n: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack AWQ/GPTQ/pack-quantized INT4 weights into the MMA-interleaved 1-Wave Stream-K ring.

    Produces ``(w_ring, w_so)`` compatible with :func:`int4_ring_dense_decode`:
    - ``w_ring``: ``int32 [N_pad16 // 16, K // 64, 32, 4]`` (512B coalesced ``uint4`` per warp,
      zero-shuffle ``lop3`` + ``m16n8k16`` fragment order).
    - ``w_so``: ``float16 [K // group_size, N_pad16, 2]`` with ``[..., 0] = scale`` and
      ``[..., 1] = -zp`` (``-8.0`` when ``qzeros is None``).
    """
    if qweight.ndim != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"repack_int4_to_ring: expected 2D int32 qweight, got shape={tuple(qweight.shape)} "
            f"dtype={qweight.dtype}"
        )
    if group_size not in FRACTIONAL_Q4_GROUP_SIZES:
        raise ValueError(
            f"repack_int4_to_ring: group_size must be in {sorted(FRACTIONAL_Q4_GROUP_SIZES)}, "
            f"got {group_size}"
        )
    if chunk_n <= 0 or chunk_n % 16 != 0:
        raise ValueError(
            f"repack_int4_to_ring: chunk_n must be a positive multiple of 16, got {chunk_n}"
        )

    dev = qweight.device
    _, _, awq_order, shifts = _perm_indices(dev)
    rn_idx, rk_idx = _ring_perm_indices(dev)

    if layout == "awq":
        k_dim = int(qweight.shape[0])
        n_dim = int(qweight.shape[1]) * 8
    elif layout == "gptq":
        k_dim = int(qweight.shape[0]) * 8
        n_dim = int(qweight.shape[1])
    elif layout == "pack_quantized":
        n_dim = int(qweight.shape[0])
        k_dim = int(qweight.shape[1]) * 8
    else:
        raise ValueError(
            f"repack_int4_to_ring: layout must be 'awq', 'gptq', or 'pack_quantized'; got {layout!r}"
        )

    if k_dim <= 0 or k_dim % 64 != 0 or k_dim % group_size != 0:
        raise ValueError(
            f"repack_int4_to_ring: K={k_dim} must be a positive multiple of 64 and "
            f"group_size={group_size}"
        )
    n_groups = k_dim // group_size
    if tuple(scales.shape) != (n_groups, n_dim):
        raise ValueError(
            f"repack_int4_to_ring: scales must have shape {(n_groups, n_dim)}, "
            f"got {tuple(scales.shape)}"
        )

    n_pad16 = ((n_dim + 15) // 16) * 16
    w_ring = torch.zeros((n_pad16 // 16, k_dim // 64, 32, 4), dtype=torch.int32, device=dev)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        cn = n1 - n0
        if layout == "awq":
            qw_slice = qweight[:, n0 // 8 : n1 // 8]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF
            q_nk = unpacked[:, :, awq_order].reshape(k_dim, cn).t().contiguous()
        elif layout == "gptq":
            qw_slice = qweight[:, n0:n1]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF
            q_nk = unpacked.permute(1, 0, 2).reshape(cn, k_dim).contiguous()
        else:
            qw_slice = qweight[n0:n1, :]
            unpacked = (qw_slice.unsqueeze(-1) >> shifts) & 0xF
            q_nk = unpacked.reshape(cn, k_dim).contiguous()
        cn_pad16 = ((cn + 15) // 16) * 16
        if cn_pad16 != cn:
            q_nk = F.pad(q_nk, (0, 0, 0, cn_pad16 - cn), value=0)
        # [cn_pad16//16, K//64, 4, 16, 16] -> gather (32 lanes x 8 nibbles) -> pack int32
        tiles = q_nk.reshape(cn_pad16 // 16, 16, k_dim // 64, 4, 16).permute(0, 2, 3, 1, 4)
        lp = tiles[:, :, :, rn_idx, rk_idx].reshape(cn_pad16 // 16, k_dim // 64, 4, 32, 8)
        packed = torch.zeros((cn_pad16 // 16, k_dim // 64, 4, 32), dtype=torch.int32, device=dev)
        for p in range(8):
            packed |= (lp[..., p].to(torch.int32) & 0xF) << shifts[p]
        w_ring[n0 // 16 : (n0 + cn_pad16) // 16] = packed.permute(0, 1, 3, 2).contiguous()

    sc_f16 = scales.to(device=dev, dtype=torch.float16).contiguous()
    if qzeros is None:
        off_f16 = torch.full((n_groups, n_dim), -8.0, dtype=torch.float16, device=dev)
    else:
        if qzeros.ndim != 2 or tuple(qzeros.shape) != (n_groups, n_dim // 8):
            raise ValueError(
                f"repack_int4_to_ring: qzeros must have shape {(n_groups, n_dim // 8)}, "
                f"got {tuple(qzeros.shape)}"
            )
        qz_unpacked = (qzeros.to(device=dev, dtype=torch.int32).unsqueeze(-1) >> shifts) & 0xF
        if layout == "awq":
            qz_unpacked = qz_unpacked[:, :, awq_order]
        elif v1_zero:
            qz_unpacked = qz_unpacked + 1
        off_f16 = (-qz_unpacked.reshape(n_groups, n_dim)).to(torch.float16)

    if n_pad16 != n_dim:
        sc_f16 = F.pad(sc_f16, (0, n_pad16 - n_dim), value=0.0)
        off_f16 = F.pad(off_f16, (0, n_pad16 - n_dim), value=0.0)
    w_so = torch.stack((sc_f16, off_f16), dim=-1).contiguous()
    return w_ring, w_so


def repack_awq_to_int4_ring(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    chunk_n: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack legacy AWQ ``qweight``/``scales``/``qzeros`` into ``(w_ring, w_so)`` ring layout."""
    return repack_int4_to_ring(
        qweight,
        scales,
        qzeros,
        layout="awq",
        group_size=group_size,
        v1_zero=False,
        chunk_n=chunk_n,
    )


def repack_gptq_to_int4_ring(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    layout: str = "gptq",
    group_size: int = 128,
    v1_zero: bool = True,
    chunk_n: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack GPTQ or pack-quantized INT4 weights into ``(w_ring, w_so)`` ring layout."""
    if layout not in ("gptq", "pack_quantized"):
        raise ValueError(
            f"repack_gptq_to_int4_ring: layout must be 'gptq' or 'pack_quantized'; got {layout!r}"
        )
    return repack_int4_to_ring(
        qweight,
        scales,
        qzeros,
        layout=layout,
        group_size=group_size,
        v1_zero=v1_zero,
        chunk_n=chunk_n,
    )


@torch.no_grad()
def _dequant_int4_ring_ref(
    w_ring: torch.Tensor,
    w_so: torch.Tensor,
    *,
    group_size: int,
    n_out: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    dev = w_ring.device
    nb, kb64 = int(w_ring.shape[0]), int(w_ring.shape[1])
    k_dim = kb64 * 64
    n_pad16 = nb * 16
    _, _, _, shifts = _perm_indices(dev)
    rn_idx, rk_idx = _ring_perm_indices(dev)
    # w_ring: [nb, kb64, 32, 4] -> [nb, kb64, 4, 32, 8]
    lp = (w_ring.permute(0, 1, 3, 2).unsqueeze(-1) >> shifts) & 0xF
    tiles = torch.empty((nb, kb64, 4, 16, 16), dtype=torch.int32, device=dev)
    tiles[:, :, :, rn_idx, rk_idx] = lp.reshape(nb, kb64, 4, 256)
    q_nk = tiles.permute(0, 3, 1, 2, 4).reshape(n_pad16, k_dim)[:n_out].to(torch.float32)
    sc = w_so[:, :n_out, 0].to(torch.float32).t().repeat_interleave(group_size, dim=1)
    off = w_so[:, :n_out, 1].to(torch.float32).t().repeat_interleave(group_size, dim=1)
    return ((q_nk + off) * sc).to(dtype)


@torch.no_grad()
def int4_ring_dense_decode(
    x: torch.Tensor,
    w_ring: torch.Tensor,
    w_so: torch.Tensor,
    *,
    group_size: int = 128,
    n_out: int | None = None,
    out_dtype: torch.dtype | None = None,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Exact W4A16 INT4 dense decode via zero-sync M=1 GEMV + M=2..16 transposed m16n8k16 ring."""
    if group_size not in FRACTIONAL_Q4_GROUP_SIZES:
        raise ValueError(
            f"int4_ring_dense_decode: group_size must be in {sorted(FRACTIONAL_Q4_GROUP_SIZES)}, "
            f"got {group_size}"
        )
    orig_shape = x.shape
    k_in = int(orig_shape[-1])
    x_2d = x.reshape(-1, k_in)
    m_rows = int(x_2d.shape[0])
    n_resolved = int(n_out) if n_out is not None else int(w_ring.shape[0]) * 16
    target_dtype = out_dtype or x.dtype

    ops = get_cuda_ops() if (x_2d.is_cuda and w_ring.is_cuda and w_so.is_cuda) else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "int4_ring_w4a16_decode")
        and 0 <= m_rows <= 16
        and k_in % 128 == 0
        and k_in % group_size == 0
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and target_dtype in (torch.bfloat16, torch.float16)
    )
    if can_cuda:
        if hooks is not None:
            hooks.record_dispatch("int4_ring_w4a16_decode")
            hooks.record_site(
                "int4_ring", f"g{group_size}", "m1_gemv" if m_rows == 1 else "tc_ring"
            )
        out = torch.empty((m_rows, n_resolved), dtype=target_dtype, device=x.device)
        ops.int4_ring_w4a16_decode(
            x_2d.contiguous(),
            w_ring.contiguous(),
            w_so.contiguous(),
            int(group_size),
            int(n_resolved),
            out,
        )
        return out.reshape(*orig_shape[:-1], n_resolved)

    if hooks is not None:
        hooks.record_dispatch("reference_int4_ring_w4a16_decode")
        hooks.record_site("int4_ring", f"g{group_size}", "f32_ref")
    w_ref = _dequant_int4_ring_ref(
        w_ring, w_so, group_size=group_size, n_out=n_resolved, dtype=torch.float32
    )
    return F.linear(x_2d.float(), w_ref).to(target_dtype).reshape(*orig_shape[:-1], n_resolved)


@torch.no_grad()
def dequant_int4_tiles(
    tiles: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    fmt: str = "awq",
    group_size: int = 128,
    v1_zero: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference PyTorch dequantizer for ``AwqInt4Policy`` / ``GptqInt4Policy`` tiles -> ``[N, K]``."""
    kt, nt, words = int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2])
    if words != 32:
        raise ValueError(f"dequant_int4_tiles: expected 32 words per tile, got {words}")
    k_dim, n_dim = kt * 16, nt * 16
    n_groups = k_dim // group_size
    dev = tiles.device
    n_idx, k_idx, awq_order, shifts = _perm_indices(dev)

    # Unpack [Kt, Nt, 32] -> [Kt, Nt, 32, 8] -> [Kt, Nt, 16, 16] -> [N, K]
    lp = (tiles.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    tiles_16 = torch.empty((kt, nt, 16, 16), dtype=torch.int32, device=dev)
    tiles_16[:, :, n_idx, k_idx] = lp.reshape(kt, nt, 256)
    q_nk = tiles_16.permute(1, 2, 0, 3).reshape(n_dim, k_dim).to(torch.float32)

    if qzeros is None:
        zp_gn = torch.full((n_groups, n_dim), 8.0, dtype=torch.float32, device=dev)
    else:
        qz_unpacked = (qzeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF  # [G, N//8, 8]
        if fmt == "awq":
            qz_unpacked = qz_unpacked[:, :, awq_order]
        elif fmt == "gptq":
            if v1_zero:
                qz_unpacked = qz_unpacked + 1
        else:
            raise ValueError(f"dequant_int4_tiles: fmt must be 'awq' or 'gptq', got {fmt!r}")
        zp_gn = qz_unpacked.reshape(n_groups, n_dim).to(torch.float32)

    sc_ng = scales.to(torch.float32).t().repeat_interleave(group_size, dim=1)
    zp_ng = zp_gn.t().repeat_interleave(group_size, dim=1)
    return ((q_nk - zp_ng) * sc_ng).to(dtype)


@torch.no_grad()
def awq_int4_dense_decode(
    x: torch.Tensor,
    tiles: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    out_dtype: torch.dtype | None = None,
    force_splits: int = 0,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """AWQ INT4 groupwise dense decode (`AwqInt4Policy<GroupSize>`).

    Dispatches to ``torch.ops.arbi_kernels.awq_int4_dense_decode`` on CUDA for
    ``1 <= M <= 64``, ``K % 128 == 0``, ``N % 128 == 0``, and
    ``group_size in {16, 32, 64, 128}``; falls back to an exact PyTorch FP32
    reference otherwise.
    """
    if group_size not in AWQ_INT4_GROUP_SIZES:
        raise ValueError(
            f"awq_int4_dense_decode: group_size must be in {sorted(AWQ_INT4_GROUP_SIZES)}, "
            f"got {group_size}"
        )
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_out = int(scales.shape[1])
    target_dtype = out_dtype or x.dtype

    ops = get_cuda_ops() if (x_2d.is_cuda and tiles.is_cuda and scales.is_cuda) else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "awq_int4_dense_decode")
        and 1 <= m_rows <= INT4_GROUP_DECODE_MAX_ROWS
        and k_in % 128 == 0
        and n_out % 128 == 0
        and scales.dtype == torch.float16
        and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and target_dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if can_cuda:
        if hooks is not None:
            hooks.record_dispatch("awq_int4_dense_decode")
            hooks.record_site("awq_dense", f"int4_g{group_size}", "f16_tc")
        out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
        ctr = _int4_decode_ctr(x.device, n_out // 128)
        qz = qzeros.contiguous() if qzeros is not None else None
        ops.awq_int4_dense_decode(
            x_2d.contiguous(),
            tiles.contiguous(),
            scales.contiguous(),
            qz,
            ctr,
            out,
            int(group_size),
            int(force_splits),
        )
        return out.reshape(*orig_shape[:-1], n_out)

    if hooks is not None:
        hooks.record_dispatch("reference_awq_int4_dense_decode")
        hooks.record_site("awq_dense", "exact", "f32_ref")
    w_f32 = dequant_int4_tiles(
        tiles, scales, qzeros, fmt="awq", group_size=group_size, dtype=torch.float32
    )
    return F.linear(x_2d.float(), w_f32).to(target_dtype).reshape(*orig_shape[:-1], n_out)


@torch.no_grad()
def gptq_int4_dense_decode(
    x: torch.Tensor,
    tiles: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    v1_zero: bool = True,
    out_dtype: torch.dtype | None = None,
    force_splits: int = 0,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """GPTQ INT4 groupwise dense decode (`GptqInt4Policy<GroupSize, V1Zero>`).

    Dispatches to ``torch.ops.arbi_kernels.gptq_int4_dense_decode`` on CUDA for
    ``1 <= M <= 64``, ``K % 128 == 0``, ``N % 128 == 0``, and
    ``group_size in {32, 64, 128}``; falls back to an exact PyTorch FP32
    reference otherwise.
    """
    if group_size not in GPTQ_INT4_GROUP_SIZES:
        raise ValueError(
            f"gptq_int4_dense_decode: group_size must be in {sorted(GPTQ_INT4_GROUP_SIZES)}, "
            f"got {group_size}"
        )
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_out = int(scales.shape[1])
    target_dtype = out_dtype or x.dtype

    ops = get_cuda_ops() if (x_2d.is_cuda and tiles.is_cuda and scales.is_cuda) else None
    can_cuda = (
        ops is not None
        and hasattr(ops, "gptq_int4_dense_decode")
        and 1 <= m_rows <= INT4_GROUP_DECODE_MAX_ROWS
        and k_in % 128 == 0
        and n_out % 128 == 0
        and scales.dtype == torch.float16
        and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and target_dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if can_cuda:
        if hooks is not None:
            hooks.record_dispatch("gptq_int4_dense_decode")
            hooks.record_site("gptq_dense", f"int4_g{group_size}", "f16_tc")
        out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
        ctr = _int4_decode_ctr(x.device, n_out // 128)
        qz = qzeros.contiguous() if qzeros is not None else None
        ops.gptq_int4_dense_decode(
            x_2d.contiguous(),
            tiles.contiguous(),
            scales.contiguous(),
            qz,
            ctr,
            out,
            int(group_size),
            bool(v1_zero),
            int(force_splits),
        )
        return out.reshape(*orig_shape[:-1], n_out)

    if hooks is not None:
        hooks.record_dispatch("reference_gptq_int4_dense_decode")
        hooks.record_site("gptq_dense", "exact", "f32_ref")
    w_f32 = dequant_int4_tiles(
        tiles,
        scales,
        qzeros,
        fmt="gptq",
        group_size=group_size,
        v1_zero=v1_zero,
        dtype=torch.float32,
    )
    return F.linear(x_2d.float(), w_f32).to(target_dtype).reshape(*orig_shape[:-1], n_out)


__all__ = [
    "AWQ_INT4_GROUP_SIZES",
    "GPTQ_INT4_GROUP_SIZES",
    "INT4_GROUP_DECODE_MAX_ROWS",
    "awq_int4_dense_decode",
    "dequant_int4_tiles",
    "gptq_int4_dense_decode",
    "int4_ring_dense_decode",
    "repack_awq_int4_tiles",
    "repack_awq_to_int4_ring",
    "repack_gptq_int4_tiles",
    "repack_gptq_to_int4_ring",
    "repack_int4_tiles",
    "repack_int4_to_ring",
]
