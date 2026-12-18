# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""ARBI v4 format constants and verified standalone PyTorch reference dequantizer."""

from __future__ import annotations

import math

import torch

FORMAT_VERSION = 4

CODEBOOK_IH4 = 0
CODEBOOK_GAUSS256 = 1
CODEBOOK_GAUSS256W = 2
CODEBOOK_W20LLOYD_TB = 3

W20_NAME = "w20lloyd-tb"
W20_WINDOW_BITS = 20
W20_RING = True
W20_MUL = 0x3C51F050
W20_ADD = 0x85EBCA77
W20_RATES = range(6, 11)

#: 256-entry ascending int8 Lloyd-trained table (RMS 38.28, range [-120, 121]).
W20_TABLE: tuple[int, ...] = (
    -120, -101, -90, -84, -80, -77, -74, -72, -70, -68, -66, -64, -63, -62, -60, -59,
    -58, -57, -55, -54, -53, -52, -51, -51, -50, -49, -48, -47, -46, -46, -45, -44,
    -43, -43, -42, -41, -41, -40, -39, -39, -38, -37, -37, -36, -36, -35, -35, -34,
    -33, -33, -32, -32, -31, -31, -30, -30, -29, -29, -28, -28, -27, -27, -26, -26,
    -25, -25, -24, -24, -24, -23, -23, -22, -22, -21, -21, -20, -20, -20, -19, -19,
    -18, -18, -18, -17, -17, -16, -16, -15, -15, -15, -14, -14, -13, -13, -13, -12,
    -12, -12, -11, -11, -10, -10, -10, -9, -9, -8, -8, -8, -7, -7, -7, -6,
    -6, -5, -5, -5, -4, -4, -4, -3, -3, -2, -2, -2, -1, -1, -1, 0,
    0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12,
    12, 13, 13, 13, 14, 14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 18,
    19, 19, 20, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 24, 25, 25,
    26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32, 32, 33, 33,
    34, 35, 35, 36, 36, 37, 37, 38, 39, 39, 40, 41, 41, 42, 43, 43,
    44, 45, 46, 46, 47, 48, 49, 50, 51, 51, 52, 53, 54, 55, 57, 58,
    59, 60, 62, 63, 64, 66, 68, 70, 72, 74, 77, 80, 84, 90, 101, 121,
)  # fmt: skip

_HAD128_CACHE: dict[torch.device, torch.Tensor] = {}
_W20_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def sylvester_had128(device: torch.device) -> torch.Tensor:
    """Return cached orthonormal 128x128 Sylvester Hadamard matrix on ``device``."""
    h = _HAD128_CACHE.get(device)
    if h is None:
        m = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        for _ in range(7):
            m = torch.cat((torch.cat((m, m), dim=1), torch.cat((m, -m), dim=1)), dim=0)
        h = (m / math.sqrt(128.0)).contiguous()
        _HAD128_CACHE[device] = h
    return h


def w20_lut(device: torch.device) -> torch.Tensor:
    """Return cached 256-entry int8 ``w20lloyd-tb`` LUT on ``device``."""
    t = _W20_LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(W20_TABLE, dtype=torch.int8, device=device)
        _W20_LUT_CACHE[device] = t
    return t


def resolve_codebook_id(codebook: int | str) -> int:
    """Resolve codebook name or integer ID."""
    if isinstance(codebook, int):
        if 0 <= codebook <= CODEBOOK_W20LLOYD_TB:
            return codebook
        raise ValueError(f"Unsupported trellis codebook id: {codebook}")
    name = codebook.strip().lower()
    mapping = {
        "ih4": CODEBOOK_IH4,
        "gauss256": CODEBOOK_GAUSS256,
        "gauss256w": CODEBOOK_GAUSS256W,
        "w20lloyd-tb": CODEBOOK_W20LLOYD_TB,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported trellis codebook: {codebook!r}")
    return mapping[name]


@torch.no_grad()
def dequant_w20lloyd_tb(
    w_main: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    dual_had: bool = True,
    unrotate: bool = True,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Bit-exact PyTorch reference dequantizer for ARBI v4 ``w20lloyd-tb`` (codebook 3).

    Accepts 2D ``[N//16, K//16, 16*R]`` or 3D MoE ``[E, N//16, K//16, 16*R]`` ``uint8``
    tiles and ``[..., N]`` ``float16`` scales, returning ``[..., N, K]`` weights.
    """
    *lead, nt, kt, tile_bytes = w_main.shape
    if tile_bytes % 16 != 0:
        raise ValueError(f"tile_bytes must be 16*R, got {tile_bytes}")
    r_bits = tile_bytes // 16
    if r_bits not in W20_RATES:
        raise ValueError(f"w20lloyd-tb requires R in 6..10, got R={r_bits}")
    dev = w_main.device

    u8 = w_main.reshape(-1, tile_bytes).to(torch.int64)
    buf = torch.cat([u8[:, -4:], u8, u8.new_zeros((u8.shape[0], 1))], dim=1)
    end = (torch.arange(128, device=dev) + 1) * r_bits + 32
    byte, sh = (end - W20_WINDOW_BITS) >> 3, (end - W20_WINDOW_BITS) & 7
    word = (
        buf[:, byte]
        | (buf[:, byte + 1] << 8)
        | (buf[:, byte + 2] << 16)
        | (buf[:, byte + 3] << 24)
    )
    win = (word >> sh) & ((1 << W20_WINDOW_BITS) - 1)
    h = (win * W20_MUL + W20_ADD) & 0xFFFFFFFF
    lut = w20_lut(dev)
    q = torch.stack([lut[h >> 24], lut[(h >> 16) & 0xFF]], dim=-1).float()

    n_out, k_in = nt * 16, kt * 16
    w = q.reshape(*lead, nt, kt, 16, 16).movedim(-3, -2).reshape(*lead, n_out, k_in)

    if unrotate:
        h128 = sylvester_had128(dev)
        if dual_had:
            w = (
                h128
                @ (w.reshape(*lead, n_out, k_in // 128, 128) @ h128).reshape(
                    *lead, n_out // 128, 128, k_in
                )
            ).reshape(*lead, n_out, k_in)
            w = w * w_scale.float().unsqueeze(-1)
        else:
            w = (
                (w * w_scale.float().unsqueeze(-1)).reshape(*lead, n_out, k_in // 128, 128) @ h128
            ).reshape(*lead, n_out, k_in)
    elif not dual_had:
        w = w * w_scale.float().unsqueeze(-1)

    if su is not None:
        w = w * su.float().unsqueeze(-2)
    if sv is not None:
        w = w * sv.float().unsqueeze(-1)
    return w.to(dtype)
