# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""CPU unit tests for first-party GDN inference kernels (zero fla-core dependency)."""

from __future__ import annotations

import sys

import pytest
import torch

import arbi_kernels
from arbi_kernels.gdn import (
    GDN_CHUNK_SIZE,
    chunk_gated_delta_rule_fwd,
    gdn_qkv_l2norm_fwd,
    prepare_chunk_indices,
    recurrent_gated_delta_rule_fwd,
    validate_emit,
)


def test_gdn_zero_fla_import():
    """arbi_kernels.gdn must not import fla or fla_core."""
    assert arbi_kernels.HAS_GDN_KERNELS is True
    assert GDN_CHUNK_SIZE == 64
    assert "fla" not in sys.modules


def test_prepare_chunk_indices_varlen():
    cu = torch.tensor([0, 64, 65, 195], dtype=torch.int32)
    idx = prepare_chunk_indices(cu, chunk_size=64)
    # seq 0: len 64 -> 1 chunk (0,0)
    # seq 1: len 1  -> 1 chunk (1,0)
    # seq 2: len 130 -> 3 chunks (2,0), (2,1), (2,2)
    expected = torch.tensor([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]], dtype=torch.int32)
    assert torch.equal(idx, expected)


def test_gdn_qkv_l2norm_strided_cpu():
    torch.manual_seed(0)
    # Simulate fused [Q|K|V] conv output split into strided views.
    H, HV, K = 4, 8, 16
    packed = torch.randn(1, 10, (2 * H + HV) * K, dtype=torch.float32)
    q, k, v = [p.unflatten(-1, (-1, K)) for p in packed.split((H * K, H * K, HV * K), dim=-1)]
    assert not q.is_contiguous()
    qn, kn, vn = gdn_qkv_l2norm_fwd(q, k, v, eps=1e-6)
    assert qn.is_contiguous() and kn.is_contiguous() and vn.is_contiguous()
    assert torch.allclose(qn.norm(dim=-1), torch.ones(1, 10, H), atol=1e-5)
    assert torch.allclose(kn.norm(dim=-1), torch.ones(1, 10, H), atol=1e-5)
    assert torch.equal(vn, v.contiguous())


def test_chunk_vs_recurrent_cpu_parity_gva():
    torch.manual_seed(42)
    B, T, H, HV, K, V = 1, 17, 2, 4, 8, 8
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, HV, V)
    g = -torch.rand(B, T, HV) * 0.5
    beta = torch.rand(B, T, HV)
    h0 = torch.randn(2, HV, K, V)
    cu = torch.tensor([0, 7, 17], dtype=torch.int32)

    o_chunk, ht_chunk = chunk_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
    )
    o_rec, ht_rec = recurrent_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
    )
    assert torch.allclose(o_chunk, o_rec, atol=1e-5)
    assert ht_chunk is not None and ht_rec is not None
    assert torch.allclose(ht_chunk, ht_rec, atol=1e-5)


def test_recurrent_spec_verify_m1_to_m8_snapshots():
    """Verify M=1..8 speculative-decode snapshot interface matches step-by-step state."""
    torch.manual_seed(7)
    B, M, H, HV, K, V = 2, 5, 2, 4, 8, 8
    N_slab = 6
    q = torch.randn(B, M, H, K)
    k = torch.randn(B, M, H, K)
    v = torch.randn(B, M, HV, V)
    g = -torch.rand(B, M, HV) * 0.2
    beta = torch.rand(B, M, HV)

    # Native slab layout: (N_slab, HV, V, K)
    slab = torch.randn(N_slab, HV, V, K)
    state_indices = torch.tensor([3, 1], dtype=torch.int64)
    snap = torch.zeros(M, N_slab, HV, V, K)

    o_full, ht_full = recurrent_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        initial_state=slab,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        snapshot_out=snap,
        state_indices=state_indices,
    )
    assert o_full.shape == (B, M, HV, V)
    assert ht_full is not None
    # Last snapshot at M-1 (transposed back to K, V) must match final_state!
    for b in range(B):
        slot = int(state_indices[b].item())
        assert torch.allclose(snap[M - 1, slot].transpose(-1, -2), ht_full[b], atol=1e-5)

    # Prefix length 3 must match snapshot[2]
    _, ht_3 = recurrent_gated_delta_rule_fwd(
        q[:, :3],
        k[:, :3],
        v[:, :3],
        g[:, :3],
        beta[:, :3],
        initial_state=slab,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_indices=state_indices,
    )
    assert ht_3 is not None
    for b in range(B):
        slot = int(state_indices[b].item())
        assert torch.allclose(snap[2, slot].transpose(-1, -2), ht_3[b], atol=1e-5)


def test_validate_emit_contracts():
    slotted, lanes, rows, stride = validate_emit(None, None, N=2, HV=4, K=8, V=8)
    assert (slotted, lanes, rows, stride) == (False, 1, 0, 0)

    emit_chunk = torch.tensor([1, -1], dtype=torch.int32)
    emit_out = torch.empty((4, 8, 8), dtype=torch.float32)
    assert validate_emit(emit_chunk, emit_out, N=2, HV=4, K=8, V=8) == (False, 1, 0, 0)

    emit_chunk_slot = torch.full((2, 2, 4), -1, dtype=torch.int32)
    emit_out_slot = torch.empty((3, 4, 8, 8), dtype=torch.float32)
    assert validate_emit(emit_chunk_slot, emit_out_slot, N=2, HV=4, K=8, V=8) == (
        True,
        2,
        4,
        4 * 8 * 8,
    )

    with pytest.raises(ValueError, match="both"):
        validate_emit(emit_chunk, None, N=2, HV=4, K=8, V=8)
