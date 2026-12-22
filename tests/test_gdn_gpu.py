# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""GPU parity, CUDAGraph capture, and A/B benchmark for first-party GDN kernels."""

from __future__ import annotations

import pytest
import torch

from arbi_kernels.gdn import (
    chunk_gated_delta_rule_fwd,
    prepare_chunk_indices,
    recurrent_gated_delta_rule_fwd,
)
from arbi_kernels.gdn.recurrent import _recurrent_pytorch_oracle

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float((af - bf).norm() / (bf.norm() + 1e-12))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0))


@pytest.mark.parametrize(
    "T, H, HV, K, V, varlen",
    [
        (64, 16, 32, 128, 128, True),
        (100, 8, 16, 128, 128, True),
        (256, 16, 32, 128, 128, False),
        (512, 16, 32, 128, 128, True),
        (130, 4, 12, 64, 64, True),
    ],
)
def test_gpu_chunk_matches_fp32_oracle(T: int, H: int, HV: int, K: int, V: int, varlen: bool):
    device = torch.device("cuda")
    torch.manual_seed(42)
    q = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    beta = torch.rand(1, T, HV, dtype=torch.bfloat16, device=device).sigmoid()
    g = torch.nn.functional.logsigmoid(torch.rand(1, T, HV, dtype=torch.float32, device=device))

    if varlen and T >= 100:
        cu = torch.tensor([0, T // 3, T], dtype=torch.int32, device=device)
        N = 2
    elif varlen:
        cu = torch.tensor([0, T], dtype=torch.int32, device=device)
        N = 1
    else:
        cu = None
        N = 1
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device)

    with torch.inference_mode():
        o_got, ht_got = chunk_gated_delta_rule_fwd(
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
        o_ref, ht_ref = _recurrent_pytorch_oracle(
            q,
            k,
            v,
            g,
            beta,
            scale=K**-0.5,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            snapshot_out=None,
            state_indices=None,
        )

    assert _rel_l2(o_got, o_ref) < 2e-2, f"o rel_l2={_rel_l2(o_got, o_ref)}"
    assert _cos(o_got, o_ref) > 0.9999, f"o cos={_cos(o_got, o_ref)}"
    assert ht_got is not None and ht_ref is not None
    assert _rel_l2(ht_got, ht_ref) < 2e-2, f"ht rel_l2={_rel_l2(ht_got, ht_ref)}"
    assert _cos(ht_got, ht_ref) > 0.9999, f"ht cos={_cos(ht_got, ht_ref)}"


def test_gpu_cudagraph_capture_bit_exact():
    device = torch.device("cuda")
    torch.manual_seed(123)
    T, H, HV, K, V = 512, 16, 32, 128, 128
    q = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    beta = torch.rand(1, T, HV, dtype=torch.bfloat16, device=device).sigmoid()
    g = torch.nn.functional.logsigmoid(torch.rand(1, T, HV, dtype=torch.float32, device=device))
    h0 = torch.randn(1, HV, K, V, dtype=torch.float32, device=device)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    cidx = prepare_chunk_indices(cu, 64)
    o_eager, ht_eager = chunk_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        chunk_indices=cidx,
    )

    o_cap = torch.empty_like(v)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        _, ht_cap = chunk_gated_delta_rule_fwd(
            q,
            k,
            v,
            g,
            beta,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            chunk_indices=cidx,
            o_out=o_cap,
        )
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(o_cap, o_eager)
    assert ht_cap is not None and ht_eager is not None
    assert torch.equal(ht_cap, ht_eager)


def test_gpu_recurrent_spec_verify_m1_to_m8():
    device = torch.device("cuda")
    torch.manual_seed(99)
    B, M, H, HV, K, V = 4, 8, 16, 32, 128, 128
    N_slab = 8
    q = torch.randn(B, M, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, M, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, M, HV, V, dtype=torch.bfloat16, device=device)
    g = -torch.rand(B, M, HV, dtype=torch.float32, device=device) * 0.2
    beta = torch.rand(B, M, HV, dtype=torch.bfloat16, device=device)
    slab = torch.randn(N_slab, HV, V, K, dtype=torch.float32, device=device)
    state_indices = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device=device)
    snap = torch.zeros(M, N_slab, HV, V, K, dtype=torch.float32, device=device)

    o_gpu, ht_gpu = recurrent_gated_delta_rule_fwd(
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
    snap_ref = torch.zeros_like(snap)
    o_ref, ht_ref = _recurrent_pytorch_oracle(
        q,
        k,
        v,
        g,
        beta,
        scale=K**-0.5,
        initial_state=slab,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
        snapshot_out=snap_ref,
        state_indices=state_indices,
    )
    assert _rel_l2(o_gpu, o_ref) < 5e-3
    assert _cos(o_gpu, o_ref) > 0.99999
    assert ht_gpu is not None and ht_ref is not None
    assert _rel_l2(ht_gpu, ht_ref) < 5e-3
    assert _rel_l2(snap, snap_ref) < 5e-3
