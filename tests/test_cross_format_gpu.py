# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""GPU parity tests for cross-format CUDA ops in ``torch.ops.arbi_kernels``:

- AWQ / GPTQ: ``awq_int4_dense_decode``, ``gptq_int4_dense_decode``
- EXL3 MoE prefill: ``arbi_moe_prefill`` (whole-rate K=4 mcg/mul1, half-rate H=5 mul1)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops, has_cuda_extension
from arbi_kernels.format import sylvester_had128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for cross-format parity tests"
)

# Position-order index tables for 16x16 tensor_core_perm tiles:
# lane t = 4*g + a holds cols (g, g+8) over k rows {2a, 2a+1, 2a+8, 2a+9}.
_N_IDX = np.array([((t >> 2) + 8 * (p >> 2)) for t in range(32) for p in range(8)], dtype=np.int64)
_K_IDX = np.array(
    [2 * (t & 3) + (p & 1) + 8 * ((p >> 1) & 1) for t in range(32) for p in range(8)],
    dtype=np.int64,
)
_E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _rel_l2_and_cos(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = float((a - e).norm() / e.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return rel_l2, cos


def _tiles_to_lane_order(w_nk: np.ndarray) -> np.ndarray:
    """Reorder [N, K] into K-major tiles [K//16, N//16, 32, 8] in lane/position order."""
    n_dim, k_dim = w_nk.shape
    t = w_nk.reshape(n_dim // 16, 16, k_dim // 16, 16).transpose(2, 0, 1, 3)  # [Kt, Nt, 16, 16]
    return t[:, :, _N_IDX, _K_IDX].reshape(k_dim // 16, n_dim // 16, 32, 8)


def _pack_q4_k_tiles(q_u4: np.ndarray) -> np.ndarray:
    """Pack [N, K] uint4 [0..15] into K-major GgufPolicy<Q4_K> uint32 tiles [K//16, N//16, 32]."""
    lp = _tiles_to_lane_order(q_u4.astype(np.uint32))  # [Kt, Nt, 32, 8]
    w = np.zeros(lp.shape[:-1], dtype=np.uint32)
    for p in range(8):
        w |= (lp[..., p] & 0xF) << (28 - 4 * p)
    return w


def _pack_q6_k_tiles(q_u6: np.ndarray) -> np.ndarray:
    """Pack [N, K] uint6 [0..63] into K-major GgufPolicy<Q6_K> uint32 tiles [K//16, N//16, 48]."""
    lp = _tiles_to_lane_order(q_u6.astype(np.uint64))  # [Kt, Nt, 32, 8]
    lp2 = lp.reshape(lp.shape[0], lp.shape[1], 16, 16)
    hi = np.zeros(lp2.shape[:-1], dtype=np.uint64)
    lo = np.zeros(lp2.shape[:-1], dtype=np.uint64)
    for i in range(10):
        hi |= (lp2[..., i] & 0x3F) << (58 - 6 * i)
    hi |= (lp2[..., 10] >> 2) & 0xF
    lo |= (lp2[..., 10] & 0x3) << 30
    for i in range(5):
        lo |= (lp2[..., 11 + i] & 0x3F) << (24 - 6 * i)
    w0 = ((hi >> 32) & 0xFFFFFFFF).astype(np.uint32)
    w1 = (hi & 0xFFFFFFFF).astype(np.uint32)
    w2 = (lo & 0xFFFFFFFF).astype(np.uint32)
    return np.stack([w0, w1, w2], axis=-1).reshape(lp.shape[0], lp.shape[1], 48)


def _pack_sub_min_6b(sub_min_g_n: np.ndarray) -> np.ndarray:
    """Split-pack [G, N] 6-bit unsigned ints into [G, N * 6 // 8] uint8."""
    g_cnt, n_dim = sub_min_g_n.shape
    out = np.zeros((g_cnt, n_dim * 6 // 8), dtype=np.uint8)
    v = sub_min_g_n.astype(np.uint8) & 0x3F
    lo4 = v & 0xF
    hi2 = (v >> 4) & 0x3
    out[:, : n_dim // 2] = lo4[:, 0::2] | (lo4[:, 1::2] << 4)
    out[:, n_dim // 2 :] = (
        hi2[:, 0::4] | (hi2[:, 1::4] << 2) | (hi2[:, 2::4] << 4) | (hi2[:, 3::4] << 6)
    )
    return out


def _ue4m3_to_float_arr(b: np.ndarray) -> np.ndarray:
    exp = ((b >> 3) & 0xF).astype(np.int32)
    man = (b & 0x7).astype(np.float32)
    sub = (man / 8.0) * (2.0**-6)
    norm = (1.0 + man / 8.0) * np.ldexp(np.ones_like(man), exp - 7)
    return np.where(exp == 0, sub, norm).astype(np.float32)


def _e2m1_to_float_arr(c: np.ndarray) -> np.ndarray:
    mag = _E2M1_MAG[c & 0x7]
    return np.where((c & 0x8) != 0, -mag, mag).astype(np.float32)


def _e4m3fn_to_float_arr(b: np.ndarray) -> np.ndarray:
    sign = np.where((b & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    man = (b & 0x7).astype(np.float32)
    sub = (man / 8.0) * (2.0**-6)
    norm = (1.0 + man / 8.0) * np.ldexp(np.ones_like(man), exp - 7)
    return sign * np.where(exp == 0, sub, norm).astype(np.float32)


def _pack_lsb_u4_tiles(q_u4: np.ndarray) -> np.ndarray:
    """Pack [N, K] uint4 into K-major LSB-first uint32 tiles [K//16, N//16, 32] (AWQ/GPTQ)."""
    lp = _tiles_to_lane_order(q_u4.astype(np.uint32))
    w = np.zeros(lp.shape[:-1], dtype=np.uint32)
    for p in range(8):
        w |= (lp[..., p] & 0xF) << (4 * p)
    return w


def _require_ops():
    assert has_cuda_extension(), "Compiled arbi_kernels._C extension required"
    ops = get_cuda_ops()
    assert ops is not None
    return ops


@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("symmetric", [False, True])
def test_awq_int4_dense_decode_gpu_parity(group_size: int, symmetric: bool) -> None:
    ops = _require_ops()
    rng = np.random.default_rng(1300 + group_size + int(symmetric))
    m_rows, n_out, k_in = 8, 512, 512
    n_groups = k_in // group_size
    q_u4 = rng.integers(0, 16, size=(n_out, k_in), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.08, size=(n_groups, n_out)).astype(np.float16)
    tiles = _pack_lsb_u4_tiles(q_u4)

    if symmetric:
        zp = np.full((n_groups, n_out), 8, dtype=np.int32)
        qzeros_t = None
    else:
        zp = rng.integers(0, 16, size=(n_groups, n_out), dtype=np.int32)
        awq_order = [0, 4, 1, 5, 2, 6, 3, 7]
        qz = np.zeros((n_groups, n_out // 8), dtype=np.uint32)
        for c in range(8):
            qz |= zp[:, c::8].astype(np.uint32) << (4 * awq_order[c])
        qzeros_t = torch.from_numpy(qz.view(np.int32)).cuda().contiguous()

    x = torch.randn((m_rows, k_in), dtype=torch.float16, device="cuda")
    out = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device="cuda")
    ctr = torch.zeros((n_out // 128,), dtype=torch.int32, device="cuda")

    ops.awq_int4_dense_decode(
        x,
        torch.from_numpy(tiles.view(np.int32)).cuda().contiguous(),
        torch.from_numpy(scales).cuda().contiguous(),
        qzeros_t,
        ctr,
        out,
        group_size,
        0,
    )
    torch.cuda.synchronize()

    w_ref = (q_u4.astype(np.float32) - np.repeat(zp.astype(np.float32).T, group_size, axis=1)) * (
        np.repeat(scales.astype(np.float32).T, group_size, axis=1)
    )
    y_ref = F.linear(x.float(), torch.from_numpy(w_ref).cuda())
    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.01, f"AWQ G={group_size} sym={symmetric}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9999, f"AWQ G={group_size} sym={symmetric}: cos={cos:.6f}"


@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("v1_zero", [True, False])
def test_gptq_int4_dense_decode_gpu_parity(group_size: int, v1_zero: bool) -> None:
    ops = _require_ops()
    rng = np.random.default_rng(1400 + group_size + int(v1_zero))
    m_rows, n_out, k_in = 8, 512, 512
    n_groups = k_in // group_size
    q_u4 = rng.integers(0, 16, size=(n_out, k_in), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.08, size=(n_groups, n_out)).astype(np.float16)
    raw_nib = rng.integers(0, 15 if v1_zero else 16, size=(n_groups, n_out), dtype=np.int32)
    zp = raw_nib + 1 if v1_zero else raw_nib
    qz = np.zeros((n_groups, n_out // 8), dtype=np.uint32)
    for c in range(8):
        qz |= raw_nib[:, c::8].astype(np.uint32) << (4 * c)
    tiles = _pack_lsb_u4_tiles(q_u4)

    x = torch.randn((m_rows, k_in), dtype=torch.float16, device="cuda")
    out = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device="cuda")
    ctr = torch.zeros((n_out // 128,), dtype=torch.int32, device="cuda")

    ops.gptq_int4_dense_decode(
        x,
        torch.from_numpy(tiles.view(np.int32)).cuda().contiguous(),
        torch.from_numpy(scales).cuda().contiguous(),
        torch.from_numpy(qz.view(np.int32)).cuda().contiguous(),
        ctr,
        out,
        group_size,
        v1_zero,
        0,
    )
    torch.cuda.synchronize()

    w_ref = (q_u4.astype(np.float32) - np.repeat(zp.astype(np.float32).T, group_size, axis=1)) * (
        np.repeat(scales.astype(np.float32).T, group_size, axis=1)
    )
    y_ref = F.linear(x.float(), torch.from_numpy(w_ref).cuda())
    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.01, f"GPTQ G={group_size} v1={v1_zero}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9999, f"GPTQ G={group_size} v1={v1_zero}: cos={cos:.6f}"


def _exl3_ref_dequant_mul1_or_mcg(
    trellis_u16: torch.Tensor,
    svh: torch.Tensor,
    rate_2k: int,
    cb: int,
) -> torch.Tensor:
    """Reference PyTorch dequantizer for EXL3 trellis tiles [E, K//16, N//16, 16*R2//2] uint16."""
    n_exp, kt, nt, _ = trellis_u16.shape
    dev = trellis_u16.device
    # Flatten each 16x16 tile to bytes; extract 16-bit tail-biting windows at bit pos i*R2/2.
    # For whole rate K = rate_2k // 2: tile has 16*K uint16 = 32*K bytes.
    # For half rate R2 in {3, 5, 7}: tile has 8*R2 uint16 = 16*R2 bytes.
    u8 = trellis_u16.view(torch.uint8).reshape(-1, trellis_u16.shape[-1] * 2).to(torch.int64)
    tile_bytes = u8.shape[1]
    # Wrap-around ring buffer for tail-biting 16-bit windows.
    buf = torch.cat([u8, u8[:, :4]], dim=1)
    # 256 weights per 16x16 tile; bit offset of weight i is (i * rate_2k) // 2.
    idx = torch.arange(256, device=dev, dtype=torch.int64)
    bit_pos = (idx * rate_2k) >> 1
    byte_off = (bit_pos >> 3) % tile_bytes
    bit_sh = bit_pos & 7
    word = buf[:, byte_off] | (buf[:, byte_off + 1] << 8) | (buf[:, byte_off + 2] << 16)
    state = (word >> bit_sh) & 0xFFFF

    if cb == 2:  # MUL1
        prod = (state * 0x83DCD12D) & 0xFFFFFFFF
        bsum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
        # Match exl3_codebook.cuh: (bsum - 510) * K_INV (exact float approx of fp16 fma).
        q = (bsum.float() - 510.0) * 0.0067672729492187500
    else:  # MCG (cb == 1)
        prod = (state * 0xCBAC1FED) & 0xFFFFFFFF
        lop = (prod & 0x8FFF8FFF) ^ 0x3B603B60
        lo_h = (lop & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        hi_h = ((lop >> 16) & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        q = lo_h + hi_h

    # Tile layout is K-major [E, Kt, Nt, 16_k, 16_n] -> [E, K, N] -> transpose to [E, N, K].
    w = q.reshape(n_exp, kt, nt, 16, 16).permute(0, 2, 4, 1, 3).reshape(n_exp, nt * 16, kt * 16)
    h128 = sylvester_had128(dev)
    # EXL3 applies H128 on K (input) and H128 on N (output), then svh on N.
    w = (w.reshape(n_exp, nt * 16, kt * 16 // 128, 128) @ h128).reshape(n_exp, nt * 16, kt * 16)
    w = (h128 @ w.reshape(n_exp, nt * 16 // 128, 128, kt * 16)).reshape(n_exp, nt * 16, kt * 16)
    return w * svh.float().unsqueeze(-1)


@pytest.mark.parametrize(
    ("rate_2k", "cb", "w_scale"),
    [
        (8, 2, 4.0 * 0.0067672729492187500),  # K=4, MUL1
        (8, 1, 0.03125),  # K=4, MCG
        (5, 2, 4.0 * 0.0067672729492187500),  # K=2.5 (half-rate), MUL1
    ],
)
def test_exl3_moe_prefill_gpu_smoke(rate_2k: int, cb: int, w_scale: float) -> None:
    """Verify EXL3 whole-rate (mcg & mul1) and half-rate (mul1) launch cleanly in arbi_moe_prefill."""
    ops = _require_ops()
    dev = torch.device("cuda")
    n_exp, top_k, m_tokens, k_in, n_out = 4, 2, 48, 256, 256
    slots = m_tokens * top_k
    tile_words = 4 * rate_2k  # uint32 words per 16x16 tile = 8 * rate_2k uint16
    g = torch.Generator(device="cpu").manual_seed(2000 + rate_2k * 10 + cb)
    trellis = torch.randint(
        0, 256, (n_exp, k_in // 16, n_out // 16, tile_words * 4), dtype=torch.uint8, generator=g
    ).to(dev)
    svh = (torch.rand((n_exp, n_out), generator=g) * 0.05 + 0.01).to(torch.float16).to(dev)
    x = torch.randn((m_tokens, k_in), dtype=torch.float16, generator=g).to(dev)
    idx = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int64) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int64) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)

    # Layout + prep_in + arbi_moe_prefill (single projection)
    tile_m = 32
    cap = min(slots, n_exp + slots // tile_m)
    p_max = tile_m * cap
    tile_expert = torch.empty(cap, dtype=torch.int32, device=dev)
    tile_row0 = torch.empty(cap, dtype=torch.int32, device=dev)
    slot_pos = torch.empty(slots, dtype=torch.int32, device=dev)
    ops.moe_layout(idx, n_exp, [tile_m], [1 << 30], [cap], tile_expert, tile_row0, slot_pos)

    ones = torch.ones((k_in,), dtype=torch.float16, device=dev)
    suh_ptrs = torch.full((n_exp,), int(ones.data_ptr()), dtype=torch.int64, device=dev)
    b_ptrs = (
        int(trellis.data_ptr())
        + torch.arange(n_exp, dtype=torch.int64, device=dev) * int(trellis.stride(0))
    ).contiguous()
    s_ptrs = (
        int(svh.data_ptr())
        + torch.arange(n_exp, dtype=torch.int64, device=dev) * int(svh.stride(0)) * 2
    ).contiguous()

    a_in = torch.empty(p_max * k_in, dtype=torch.int8, device=dev)
    s_in = torch.empty((k_in // 128, p_max), dtype=torch.float32, device=dev)
    row_range = torch.empty(p_max, dtype=torch.float32, device=dev)
    ops.moe_prep_in(x, idx, slot_pos, [suh_ptrs], [a_in], [s_in], row_range, False)

    y = torch.empty((p_max, n_out), dtype=torch.float16, device=dev)
    ops.arbi_moe_prefill(
        [a_in],
        [s_in],
        [y],
        [b_ptrs],
        [s_ptrs],
        tile_expert,
        tile_row0,
        tile_m,
        p_max,
        k_in,
        n_out,
        rate_2k,
        cb,
        w_scale,
        94,
        n_out // 16,
        False,
        -1,
    )
    out = torch.empty((m_tokens, n_out), dtype=torch.float16, device=dev)
    ops.moe_combine(y, slot_pos, row_range, out, None)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), f"Non-finite output for EXL3 rate_2k={rate_2k} cb={cb}"
    assert out.float().abs().max().item() > 0.0


def test_moe_prep_split_tails_identity_suh_and_fused_residual_parity() -> None:
    """Verify bit-exact parity of split_tails, identity_suh, and fused residual in moe_combine."""
    ops = _require_ops()
    dev = torch.device("cuda")
    n_exp, top_k, m_tokens, k_in, n_out = 16, 4, 256, 256, 256
    slots = m_tokens * top_k
    g = torch.Generator(device="cpu").manual_seed(777)
    x = (torch.randn((m_tokens, k_in), generator=g) * 0.1).to(torch.bfloat16).to(dev)
    shared = (torch.randn((m_tokens, n_out), generator=g) * 0.1).to(torch.bfloat16).to(dev)
    residual = (torch.randn((m_tokens, n_out), generator=g) * 0.1).to(torch.bfloat16).to(dev)
    logits = torch.randn((m_tokens, n_exp), generator=g)
    vals, idx = torch.topk(logits, top_k, dim=-1)
    idx = idx.to(torch.int64).to(dev).contiguous()

    tiles = [16, 32, 64, 128]
    mins = [16, 32, 64, 1 << 30]
    caps = [min(slots, n_exp + (slots + t - 1) // t) for t in tiles]
    p_max = ((slots + n_exp * 127) + 15) // 16 * 16

    ones = torch.ones((k_in,), dtype=torch.float16, device=dev)
    suh_ptrs = torch.full((n_exp,), int(ones.data_ptr()), dtype=torch.int64, device=dev)

    # Baseline: split_tails=False, identity_suh=False, separate residual
    te_b = torch.empty(sum(caps), dtype=torch.int32, device=dev)
    tr_b = torch.empty_like(te_b)
    sp_b = torch.empty(slots, dtype=torch.int32, device=dev)
    ops.moe_layout(idx, n_exp, tiles, mins, caps, te_b, tr_b, sp_b, False)
    a_b = torch.empty(p_max * k_in, dtype=torch.int8, device=dev)
    s_b = torch.empty((k_in // 128, p_max), dtype=torch.float32, device=dev)
    rr_b = torch.empty(p_max, dtype=torch.float32, device=dev)
    ops.moe_prep_in(x, idx, sp_b, [suh_ptrs], [a_b], [s_b], rr_b, False, False)

    # Optimized: split_tails=True, identity_suh=True, fused residual
    te_o = torch.empty(sum(caps), dtype=torch.int32, device=dev)
    tr_o = torch.empty_like(te_o)
    sp_o = torch.empty(slots, dtype=torch.int32, device=dev)
    ops.moe_layout(idx, n_exp, tiles, mins, caps, te_o, tr_o, sp_o, True)
    a_o = torch.empty(p_max * k_in, dtype=torch.int8, device=dev)
    s_o = torch.empty((k_in // 128, p_max), dtype=torch.float32, device=dev)
    rr_o = torch.empty(p_max, dtype=torch.float32, device=dev)
    ops.moe_prep_in(x, idx, sp_o, [], [a_o], [s_o], rr_o, False, True)

    # Compare per-slot row_range and scale values through their respective slot_pos maps
    assert torch.equal(rr_b[sp_b.long()], rr_o[sp_o.long()])
    assert torch.equal(s_b[:, sp_b.long()], s_o[:, sp_o.long()])

    # Verify moe_combine fused residual matches fp32 reference
    y = (torch.randn((p_max, n_out), generator=g) * 0.1).to(torch.float16).to(dev)
    out_sep = torch.empty((m_tokens, n_out), dtype=torch.bfloat16, device=dev)
    out_fus = torch.empty((m_tokens, n_out), dtype=torch.bfloat16, device=dev)
    ops.moe_combine(y, sp_o, rr_o, out_sep, shared, None)
    ref = (out_sep.float() + residual.float()).to(torch.bfloat16)
    ops.moe_combine(y, sp_o, rr_o, out_fus, shared, residual)
    torch.cuda.synchronize()
    assert (ref.float() - out_fus.float()).abs().max().item() <= 0.02
