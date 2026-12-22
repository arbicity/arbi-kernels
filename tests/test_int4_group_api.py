# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unit & GPU parity tests for ``arbi_kernels.int4_group`` (AWQ & GPTQ INT4 decode)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import (
    HAS_INT4_RING_W4A16_DECODE,
    DispatchHooks,
    awq_int4_dense_decode,
    dequant_int4_tiles,
    gptq_int4_dense_decode,
    has_cuda_extension,
    int4_ring_dense_decode,
    repack_awq_int4_tiles,
    repack_awq_to_int4_ring,
    repack_gptq_int4_tiles,
    repack_gptq_to_int4_ring,
)

_AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def _pack_awq_u4(q_kn: torch.Tensor) -> torch.Tensor:
    """Pack [K, N] uint4 (0..15) into legacy AWQ [K, N//8] int32."""
    k_dim, n_dim = q_kn.shape
    out = torch.zeros((k_dim, n_dim // 8), dtype=torch.int32, device=q_kn.device)
    for c in range(8):
        out |= (q_kn[:, c::8].to(torch.int32) & 0xF) << (4 * _AWQ_ORDER[c])
    return out


def _pack_gptq_u4(q_kn: torch.Tensor) -> torch.Tensor:
    """Pack [K, N] uint4 (0..15) into GPTQ [K//8, N] int32 (sequential along K)."""
    k_dim, n_dim = q_kn.shape
    out = torch.zeros((k_dim // 8, n_dim), dtype=torch.int32, device=q_kn.device)
    for r in range(8):
        out |= (q_kn[r::8, :].to(torch.int32) & 0xF) << (4 * r)
    return out


def _pack_seq_n(q_gn: torch.Tensor) -> torch.Tensor:
    """Pack [G, N] uint4 (0..15) into GPTQ qzeros [G, N//8] int32 (sequential along N)."""
    g_cnt, n_dim = q_gn.shape
    out = torch.zeros((g_cnt, n_dim // 8), dtype=torch.int32, device=q_gn.device)
    for c in range(8):
        out |= (q_gn[:, c::8].to(torch.int32) & 0xF) << (4 * c)
    return out


def _rel_l2_and_cos(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = float((a - e).norm() / e.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return rel_l2, cos


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
def test_awq_repack_and_cpu_reference(group_size: int, symmetric: bool) -> None:
    g = torch.Generator().manual_seed(100 + group_size + int(symmetric))
    m_rows, k_in, n_out = 4, 256, 256
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16)
    qweight = _pack_awq_u4(q_kn)
    if symmetric:
        zp = torch.full((n_groups, n_out), 8, dtype=torch.int32)
        qzeros = None
    else:
        zp = torch.randint(0, 16, (n_groups, n_out), dtype=torch.int32, generator=g)
        qzeros = _pack_awq_u4(zp)

    tiles = repack_awq_int4_tiles(qweight, chunk_n=64)
    assert tiles.shape == (k_in // 16, n_out // 16, 32)
    assert tiles.dtype == torch.int32

    w_deq = dequant_int4_tiles(tiles, scales, qzeros, fmt="awq", group_size=group_size)
    w_ref = (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1)) * (
        scales.t().float().repeat_interleave(group_size, dim=1)
    )
    torch.testing.assert_close(w_deq, w_ref, atol=1e-6, rtol=1e-6)

    x = torch.randn((m_rows, k_in), dtype=torch.float16, generator=g)
    dispatched: list[str] = []
    hooks = DispatchHooks(on_dispatch=dispatched.append)
    y = awq_int4_dense_decode(x, tiles, scales, qzeros, group_size=group_size, hooks=hooks)
    assert dispatched == ["reference_awq_int4_dense_decode"]
    rel_l2, cos = _rel_l2_and_cos(y, F.linear(x.float(), w_ref))
    assert rel_l2 < 0.002 and cos > 0.99999


@pytest.mark.parametrize("layout", ["gptq", "pack_quantized"])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("v1_zero", [True, False])
def test_gptq_repack_and_cpu_reference(layout: str, group_size: int, v1_zero: bool) -> None:
    g = torch.Generator().manual_seed(200 + group_size + int(v1_zero))
    m_rows, k_in, n_out = 4, 256, 256
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16)
    raw_zp = torch.randint(
        0, 15 if v1_zero else 16, (n_groups, n_out), dtype=torch.int32, generator=g
    )
    zp = raw_zp + 1 if v1_zero else raw_zp
    qzeros = _pack_seq_n(raw_zp)

    qw_gptq = _pack_gptq_u4(q_kn)
    qw_in = qw_gptq if layout == "gptq" else qw_gptq.t().contiguous()
    tiles = repack_gptq_int4_tiles(qw_in, layout=layout, chunk_n=64)
    assert tiles.shape == (k_in // 16, n_out // 16, 32)

    w_deq = dequant_int4_tiles(
        tiles, scales, qzeros, fmt="gptq", group_size=group_size, v1_zero=v1_zero
    )
    w_ref = (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1)) * (
        scales.t().float().repeat_interleave(group_size, dim=1)
    )
    torch.testing.assert_close(w_deq, w_ref, atol=1e-6, rtol=1e-6)

    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g)
    y = gptq_int4_dense_decode(x, tiles, scales, qzeros, group_size=group_size, v1_zero=v1_zero)
    rel_l2, cos = _rel_l2_and_cos(y, F.linear(x.float(), w_ref))
    assert rel_l2 < 0.005 and cos > 0.9999


@pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_extension(),
    reason="CUDA GPU + compiled arbi_kernels._C required",
)
@pytest.mark.parametrize("m_rows", [1, 4, 8])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
def test_awq_int4_dense_decode_gpu_parity_and_cudagraph(
    m_rows: int, group_size: int, symmetric: bool
) -> None:
    g = torch.Generator().manual_seed(300 + m_rows * 17 + group_size + int(symmetric))
    k_in, n_out = 1024, 1024
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16).cuda()
    qweight = _pack_awq_u4(q_kn).cuda()
    qzeros = None
    if not symmetric:
        zp = torch.randint(0, 16, (n_groups, n_out), dtype=torch.int32, generator=g)
        qzeros = _pack_awq_u4(zp).cuda()

    tiles = repack_awq_int4_tiles(qweight)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()
    w_ref = dequant_int4_tiles(tiles, scales, qzeros, fmt="awq", group_size=group_size)
    y_ref = F.linear(x.float(), w_ref)

    dispatched: list[str] = []
    hooks = DispatchHooks(on_dispatch=dispatched.append)
    y = awq_int4_dense_decode(x, tiles, scales, qzeros, group_size=group_size, hooks=hooks)
    torch.cuda.synchronize()
    assert dispatched == ["awq_int4_dense_decode"]
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.005, f"AWQ M={m_rows} G={group_size} sym={symmetric}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9999, f"AWQ M={m_rows} G={group_size} sym={symmetric}: cos={cos:.6f}"

    # Verify CUDA graph capture & replay
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_g = awq_int4_dense_decode(x, tiles, scales, qzeros, group_size=group_size)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_g, y, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_extension(),
    reason="CUDA GPU + compiled arbi_kernels._C required",
)
@pytest.mark.parametrize("m_rows", [1, 4, 8])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("v1_zero", [True, False])
def test_gptq_int4_dense_decode_gpu_parity(m_rows: int, group_size: int, v1_zero: bool) -> None:
    g = torch.Generator().manual_seed(400 + m_rows * 19 + group_size + int(v1_zero))
    k_in, n_out = 1024, 1024
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16).cuda()
    raw_zp = torch.randint(
        0, 15 if v1_zero else 16, (n_groups, n_out), dtype=torch.int32, generator=g
    )
    qzeros = _pack_seq_n(raw_zp).cuda()
    tiles = repack_gptq_int4_tiles(_pack_gptq_u4(q_kn).cuda(), layout="gptq")

    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()
    w_ref = dequant_int4_tiles(
        tiles, scales, qzeros, fmt="gptq", group_size=group_size, v1_zero=v1_zero
    )
    y_ref = F.linear(x.float(), w_ref)

    dispatched: list[str] = []
    hooks = DispatchHooks(on_dispatch=dispatched.append)
    y = gptq_int4_dense_decode(
        x, tiles, scales, qzeros, group_size=group_size, v1_zero=v1_zero, hooks=hooks
    )
    torch.cuda.synchronize()
    assert dispatched == ["gptq_int4_dense_decode"]
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.005, f"GPTQ M={m_rows} G={group_size} v1={v1_zero}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9999, f"GPTQ M={m_rows} G={group_size} v1={v1_zero}: cos={cos:.6f}"


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
def test_awq_ring_repack_and_cpu_reference(group_size: int, symmetric: bool) -> None:
    assert HAS_INT4_RING_W4A16_DECODE is True
    g = torch.Generator().manual_seed(500 + group_size + int(symmetric))
    m_rows, k_in, n_out = 4, 256, 256
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16)
    qweight = _pack_awq_u4(q_kn)
    if symmetric:
        zp = torch.full((n_groups, n_out), 8, dtype=torch.int32)
        qzeros = None
    else:
        zp = torch.randint(0, 16, (n_groups, n_out), dtype=torch.int32, generator=g)
        qzeros = _pack_awq_u4(zp)

    w_packed, w_so = repack_awq_to_int4_ring(
        qweight, scales, qzeros, group_size=group_size, chunk_n=64
    )
    assert w_packed.shape == (n_out // 16, k_in // 64, 32, 4)
    assert w_packed.dtype == torch.int32
    assert w_so.shape == (n_groups, n_out, 2)
    assert w_so.dtype == torch.float16

    w_ref = (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1)) * (
        scales.t().float().repeat_interleave(group_size, dim=1)
    )
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g)
    y = int4_ring_dense_decode(x, w_packed, w_so, group_size=group_size, n_out=n_out)
    rel_l2, cos = _rel_l2_and_cos(y, F.linear(x.float(), w_ref))
    assert rel_l2 < 0.005 and cos > 0.9999


@pytest.mark.parametrize("layout", ["gptq", "pack_quantized"])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("v1_zero", [True, False])
def test_gptq_ring_repack_and_cpu_reference(layout: str, group_size: int, v1_zero: bool) -> None:
    g = torch.Generator().manual_seed(600 + group_size + int(v1_zero))
    m_rows, k_in, n_out = 4, 256, 256
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16)
    raw_zp = torch.randint(
        0, 15 if v1_zero else 16, (n_groups, n_out), dtype=torch.int32, generator=g
    )
    zp = raw_zp + 1 if v1_zero else raw_zp
    qzeros = _pack_seq_n(raw_zp)

    qw_gptq = _pack_gptq_u4(q_kn)
    qw_in = qw_gptq if layout == "gptq" else qw_gptq.t().contiguous()
    w_packed, w_so = repack_gptq_to_int4_ring(
        qw_in, scales, qzeros, layout=layout, group_size=group_size, v1_zero=v1_zero, chunk_n=64
    )
    w_ref = (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1)) * (
        scales.t().float().repeat_interleave(group_size, dim=1)
    )
    x = torch.randn((m_rows, k_in), dtype=torch.float16, generator=g)
    y = int4_ring_dense_decode(x, w_packed, w_so, group_size=group_size, n_out=n_out)
    rel_l2, cos = _rel_l2_and_cos(y, F.linear(x.float(), w_ref))
    assert rel_l2 < 0.002 and cos > 0.99999


@pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_extension(),
    reason="CUDA GPU + compiled arbi_kernels._C required",
)
@pytest.mark.parametrize("m_rows", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_awq_int4_ring_gpu_parity_and_cudagraph(
    m_rows: int, group_size: int, symmetric: bool, dtype: torch.dtype
) -> None:
    g = torch.Generator().manual_seed(700 + m_rows * 23 + group_size + int(symmetric))
    k_in, n_out = 1024, 1024
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16).cuda()
    qweight = _pack_awq_u4(q_kn).cuda()
    if symmetric:
        zp = torch.full((n_groups, n_out), 8, dtype=torch.int32)
        qzeros = None
    else:
        zp = torch.randint(0, 16, (n_groups, n_out), dtype=torch.int32, generator=g)
        qzeros = _pack_awq_u4(zp).cuda()

    w_packed, w_so = repack_awq_to_int4_ring(qweight, scales, qzeros, group_size=group_size)
    x = torch.randn((m_rows, k_in), dtype=dtype, generator=g).cuda()
    w_ref = (
        (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1))
        * scales.cpu().t().float().repeat_interleave(group_size, dim=1)
    ).cuda()
    y_ref = F.linear(x.float(), w_ref)

    dispatched: list[str] = []
    hooks = DispatchHooks(on_dispatch=dispatched.append)
    y = int4_ring_dense_decode(x, w_packed, w_so, group_size=group_size, n_out=n_out, hooks=hooks)
    torch.cuda.synchronize()
    assert dispatched == ["int4_ring_w4a16_decode"]
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.005, (
        f"AWQ ring M={m_rows} G={group_size} sym={symmetric} {dtype}: rel_l2={rel_l2:.5f}"
    )
    assert cos >= 0.9999, (
        f"AWQ ring M={m_rows} G={group_size} sym={symmetric} {dtype}: cos={cos:.6f}"
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_g = int4_ring_dense_decode(x, w_packed, w_so, group_size=group_size, n_out=n_out)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_g, y, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_extension(),
    reason="CUDA GPU + compiled arbi_kernels._C required",
)
@pytest.mark.parametrize("m_rows", [1, 4, 8, 16])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("v1_zero", [True, False])
def test_gptq_int4_ring_gpu_parity(m_rows: int, group_size: int, v1_zero: bool) -> None:
    g = torch.Generator().manual_seed(800 + m_rows * 29 + group_size + int(v1_zero))
    k_in, n_out = 1024, 1024
    n_groups = k_in // group_size
    q_kn = torch.randint(0, 16, (k_in, n_out), dtype=torch.int32, generator=g)
    scales = (torch.rand((n_groups, n_out), generator=g) * 0.06 + 0.01).to(torch.float16).cuda()
    raw_zp = torch.randint(
        0, 15 if v1_zero else 16, (n_groups, n_out), dtype=torch.int32, generator=g
    )
    zp = raw_zp + 1 if v1_zero else raw_zp
    qzeros = _pack_seq_n(raw_zp).cuda()

    w_packed, w_so = repack_gptq_to_int4_ring(
        _pack_gptq_u4(q_kn).cuda(),
        scales,
        qzeros,
        layout="gptq",
        group_size=group_size,
        v1_zero=v1_zero,
    )
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()
    w_ref = (
        (q_kn.t().float() - zp.t().float().repeat_interleave(group_size, dim=1))
        * scales.cpu().t().float().repeat_interleave(group_size, dim=1)
    ).cuda()
    y_ref = F.linear(x.float(), w_ref)

    y = int4_ring_dense_decode(x, w_packed, w_so, group_size=group_size, n_out=n_out)
    torch.cuda.synchronize()
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.005, f"GPTQ ring M={m_rows} G={group_size} v1={v1_zero}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9999, f"GPTQ ring M={m_rows} G={group_size} v1={v1_zero}: cos={cos:.6f}"
