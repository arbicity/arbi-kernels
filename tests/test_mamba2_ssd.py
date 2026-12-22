# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""CPU reference, CUDA parity, and CUDAGraph tests for ``arbi_kernels.mamba2``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import arbi_kernels
from arbi_kernels._ext import has_cuda_extension
from arbi_kernels.mamba2 import (
    mamba2_ssd_decode,
    mamba2_ssd_prefill,
    mamba2_ssd_verify_scan,
    mamba_chunk_scan_combined,
    mamba_chunk_scan_combined_inference_fwd,
    selective_state_update,
)
from arbi_kernels.mamba2.decode import _mamba2_ssd_update_ref, _normalize_update_inputs
from arbi_kernels.mamba2.prefill import _mamba2_ssd_prefill_ref


def _rel_l2_and_cos(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    o = out.double().reshape(-1)
    r = ref.double().reshape(-1)
    rel_l2 = float((o - r).norm() / r.norm().clamp(min=1e-12))
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item())
    return rel_l2, cos


def _make_decode_inputs(
    batch: int,
    nheads: int,
    headdim: int,
    dstate: int,
    ngroups: int,
    *,
    slab_rows: int | None = None,
    state_dtype: torch.dtype = torch.bfloat16,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    with_z: bool = False,
    seed: int = 42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_slab = batch if slab_rows is None else slab_rows
    state = (torch.randn(n_slab, nheads, headdim, dstate, generator=gen) * 0.2).to(
        device=device, dtype=state_dtype
    )
    x = (torch.randn(batch, nheads, headdim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    dt = (torch.randn(batch, nheads, generator=gen) * 0.5 - 1.0).to(device=device, dtype=dtype)
    A = (-torch.rand(nheads, generator=gen) - 0.1).to(device=device, dtype=torch.float32)
    B = (torch.randn(batch, ngroups, dstate, generator=gen) * 0.3).to(device=device, dtype=dtype)
    C = (torch.randn(batch, ngroups, dstate, generator=gen) * 0.3).to(device=device, dtype=dtype)
    D = (torch.randn(nheads, generator=gen) * 0.5).to(device=device, dtype=torch.float32)
    dt_bias = (torch.randn(nheads, generator=gen) * 0.3).to(device=device, dtype=torch.float32)
    z = (
        (torch.randn(batch, nheads, headdim, generator=gen) * 0.5).to(device=device, dtype=dtype)
        if with_z
        else None
    )
    return state, x, dt, A, B, C, D, z, dt_bias


def test_top_level_exports() -> None:
    assert hasattr(arbi_kernels, "mamba2_ssd_decode")
    assert hasattr(arbi_kernels, "mamba2_ssd_prefill")
    assert hasattr(arbi_kernels, "mamba2_ssd_verify_scan")


@pytest.mark.parametrize("with_z", [False, True])
@pytest.mark.parametrize("use_indices", [False, True])
def test_cpu_decode_and_broadcast_equivalence(with_z: bool, use_indices: bool) -> None:
    batch, nheads, headdim, dstate, ngroups = 3, 4, 8, 16, 2
    slab_rows = 6 if use_indices else batch
    state, x, dt, A, B, C, D, z, dt_bias = _make_decode_inputs(
        batch,
        nheads,
        headdim,
        dstate,
        ngroups,
        slab_rows=slab_rows,
        state_dtype=torch.float32,
        dtype=torch.float32,
        with_z=with_z,
    )
    idx = torch.tensor([4, -1, 1], dtype=torch.int32) if use_indices else None
    state_a = state.clone()
    state_b = state.clone()

    # Compact per-head operands via mamba2_ssd_decode
    y_a = mamba2_ssd_decode(
        state_a,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
    )
    # Stride-0 expanded operands via selective_state_update drop-in
    y_b = selective_state_update(
        state_b,
        x,
        dt[:, :, None].expand(batch, nheads, headdim),
        A[:, None, None].expand(nheads, headdim, dstate),
        B,
        C,
        D=D[:, None].expand(nheads, headdim),
        z=z,
        dt_bias=dt_bias[:, None].expand(nheads, headdim),
        dt_softplus=True,
        state_batch_indices=idx,
    )
    torch.testing.assert_close(y_a, y_b, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(state_a, state_b, rtol=1e-6, atol=1e-6)
    if use_indices:
        assert torch.all(y_a[1] == 0.0)
        # Untouched slab rows stay identical
        torch.testing.assert_close(state_a[0], state[0])
        torch.testing.assert_close(state_a[2], state[2])


def test_cpu_verify_scan_matches_sequential_decode() -> None:
    batch, steps, nheads, headdim, dstate, ngroups = 2, 4, 4, 8, 16, 2
    state, x, dt, A, B, C, D, z, dt_bias = _make_decode_inputs(
        batch * steps,
        nheads,
        headdim,
        dstate,
        ngroups,
        slab_rows=5,
        state_dtype=torch.float32,
        dtype=torch.float32,
        with_z=True,
    )
    idx = torch.tensor([3, 1], dtype=torch.int32)
    state_scan = state.clone()
    y_scan = mamba2_ssd_verify_scan(
        state_scan,
        x,
        dt,
        A,
        B,
        C,
        steps=steps,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
    )

    state_seq = state.clone()
    ys = []
    for t in range(steps):
        tok_idx = torch.arange(batch) * steps + t
        y_t = mamba2_ssd_decode(
            state_seq,
            x[tok_idx],
            dt[tok_idx],
            A,
            B[tok_idx],
            C[tok_idx],
            D=D,
            z=z[tok_idx],
            dt_bias=dt_bias,
            dt_softplus=True,
            state_batch_indices=idx,
        )
        ys.append(y_t)
    y_seq = torch.stack(ys, dim=1).reshape(batch * steps, nheads, headdim)
    torch.testing.assert_close(y_scan, y_seq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state_scan, state_seq, rtol=1e-5, atol=1e-5)


def test_cpu_prefill_matches_sequential_decode_and_emit() -> None:
    batch, seqlen, nheads, headdim, dstate, ngroups, chunk_size = 1, 20, 4, 8, 16, 2, 8
    gen = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(batch, seqlen, nheads, headdim, generator=gen) * 0.3
    dt = torch.randn(batch, seqlen, nheads, generator=gen) * 0.5 - 1.0
    A = -torch.rand(nheads, generator=gen) - 0.1
    B = torch.randn(batch, seqlen, ngroups, dstate, generator=gen) * 0.3
    C = torch.randn(batch, seqlen, ngroups, dstate, generator=gen) * 0.3
    D = torch.randn(nheads, generator=gen) * 0.5
    dt_bias = torch.randn(nheads, generator=gen) * 0.2
    h0 = torch.randn(batch, nheads, headdim, dstate, generator=gen) * 0.2

    emit_chunk = torch.tensor([1], dtype=torch.int32)
    emit_out = torch.empty(nheads, headdim, dstate, dtype=torch.float32)
    y_pre, final_pre = mamba_chunk_scan_combined_inference_fwd(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        initial_states=h0,
        dt_softplus=True,
        emit_chunk=emit_chunk,
        emit_out=emit_out,
    )

    state = h0.clone()
    ys = []
    for t in range(seqlen):
        if t == chunk_size:
            torch.testing.assert_close(emit_out, state[0], rtol=1e-5, atol=1e-5)
        y_t = mamba2_ssd_decode(
            state,
            x[:, t],
            dt[:, t],
            A,
            B[:, t],
            C[:, t],
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
        )
        ys.append(y_t)
    y_seq = torch.stack(ys, dim=1)
    torch.testing.assert_close(y_pre, y_seq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(final_pre, state, rtol=1e-5, atol=1e-5)


def test_cpu_prefill_varlen_cu_seqlens() -> None:
    nheads, headdim, dstate, ngroups, chunk_size = 4, 8, 16, 2, 8
    lengths = [5, 11, 7]
    total = sum(lengths)
    cu = torch.tensor([0, 5, 16, 23], dtype=torch.int32)
    seq_idx = torch.repeat_interleave(torch.arange(3, dtype=torch.int32), torch.tensor(lengths))[
        None, :
    ]
    gen = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn(1, total, nheads, headdim, generator=gen) * 0.3
    dt = torch.randn(1, total, nheads, generator=gen) * 0.5 - 1.0
    A = -torch.rand(nheads, generator=gen) - 0.1
    B = torch.randn(1, total, ngroups, dstate, generator=gen) * 0.3
    C = torch.randn(1, total, ngroups, dstate, generator=gen) * 0.3
    D = torch.randn(nheads, generator=gen) * 0.5
    dt_bias = torch.randn(nheads, generator=gen) * 0.2

    y_var, _final, var_states = mamba_chunk_scan_combined(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        seq_idx=seq_idx,
        cu_seqlens=cu,
        dt_softplus=True,
        return_final_states=True,
        return_varlen_states=True,
    )
    for i in range(3):
        t0, t1 = int(cu[i]), int(cu[i + 1])
        y_i, s_i = mamba2_ssd_prefill(
            x[:, t0:t1],
            dt[:, t0:t1],
            A,
            B[:, t0:t1],
            C[:, t0:t1],
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
            return_final_states=True,
        )
        torch.testing.assert_close(y_var[:, t0:t1], y_i, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(var_states[i], s_i[0], rtol=1e-5, atol=1e-5)


# ── GPU parity & CUDAGraph tests ─────────────────────────────────────────────


def _require_cuda_ext() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if not has_cuda_extension():
        pytest.skip("Compiled arbi_kernels._C extension required")


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_z", [False, True])
def test_gpu_decode_parity_vs_fp32_oracle(
    batch: int, state_dtype: torch.dtype, with_z: bool
) -> None:
    _require_cuda_ext()
    nheads, headdim, dstate, ngroups = 64, 64, 128, 8
    slab_rows = batch + 4
    state, x, dt, A, B, C, D, z, dt_bias = _make_decode_inputs(
        batch,
        nheads,
        headdim,
        dstate,
        ngroups,
        slab_rows=slab_rows,
        state_dtype=state_dtype,
        dtype=torch.bfloat16,
        device="cuda",
        with_z=with_z,
    )
    idx = torch.arange(batch, device="cuda", dtype=torch.int32) + 2
    if batch >= 4:
        idx[1] = -1  # test padding row

    state_gpu = state.clone()
    y_gpu = mamba2_ssd_decode(
        state_gpu,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
    )

    state_ref = state.cpu().clone()
    _, s4, x3, dt3, A3, B3, C3, D2, z3, db2 = _normalize_update_inputs(
        state_ref,
        x.cpu(),
        dt.cpu(),
        A.cpu(),
        B.cpu(),
        C.cpu(),
        D.cpu(),
        z.cpu() if z is not None else None,
        dt_bias.cpu(),
    )
    y_ref = _mamba2_ssd_update_ref(
        s4,
        x3,
        dt3,
        A3,
        B3,
        C3,
        D2,
        z3,
        db2,
        idx.cpu(),
        dt_softplus=True,
        steps=1,
        round_state_between_steps=False,
    )

    rel_y, cos_y = _rel_l2_and_cos(y_gpu.cpu(), y_ref)
    rel_s, cos_s = _rel_l2_and_cos(state_gpu.cpu(), state_ref)
    assert rel_y < 1e-3 and cos_y > 0.99999, f"y parity failed: rel_l2={rel_y}, cos={cos_y}"
    assert rel_s < 1e-3 and cos_s > 0.99999, f"state parity failed: rel_l2={rel_s}, cos={cos_s}"


def test_gpu_verify_scan_parity() -> None:
    _require_cuda_ext()
    batch, steps, nheads, headdim, dstate, ngroups = 4, 4, 64, 64, 128, 8
    state, x, dt, A, B, C, D, z, dt_bias = _make_decode_inputs(
        batch * steps,
        nheads,
        headdim,
        dstate,
        ngroups,
        slab_rows=batch + 2,
        state_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        device="cuda",
        with_z=False,
    )
    idx = torch.arange(batch, device="cuda", dtype=torch.int32) + 1
    state_scan = state.clone()
    y_scan = mamba2_ssd_verify_scan(
        state_scan,
        x,
        dt,
        A,
        B,
        C,
        steps=steps,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
        round_state_between_steps=True,
    )

    state_seq = state.clone()
    ys = []
    for t in range(steps):
        tok_idx = torch.arange(batch, device="cuda") * steps + t
        ys.append(
            mamba2_ssd_decode(
                state_seq,
                x[tok_idx],
                dt[tok_idx],
                A,
                B[tok_idx],
                C[tok_idx],
                D=D,
                dt_bias=dt_bias,
                dt_softplus=True,
                state_batch_indices=idx,
            )
        )
    y_seq = torch.stack(ys, dim=1).reshape(batch * steps, nheads, headdim)
    rel_y, cos_y = _rel_l2_and_cos(y_scan, y_seq)
    rel_s, cos_s = _rel_l2_and_cos(state_scan, state_seq)
    assert rel_y < 1e-3 and cos_y > 0.99999, f"verify y parity: rel_l2={rel_y}, cos={cos_y}"
    assert rel_s < 1e-3 and cos_s > 0.99999, f"verify s parity: rel_l2={rel_s}, cos={cos_s}"


def test_gpu_decode_cudagraph_bit_exact() -> None:
    _require_cuda_ext()
    batch, nheads, headdim, dstate, ngroups = 4, 64, 64, 128, 8
    state0, x, dt, A, B, C, D, z, dt_bias = _make_decode_inputs(
        batch,
        nheads,
        headdim,
        dstate,
        ngroups,
        slab_rows=batch + 2,
        state_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        device="cuda",
        with_z=True,
    )
    idx = torch.arange(batch, device="cuda", dtype=torch.int32) + 1

    # Eager reference
    state_eager = state0.clone()
    y_eager = mamba2_ssd_decode(
        state_eager,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
    )

    # CUDAGraph capture & replay
    state_g = state0.clone()
    # Warmup
    _ = mamba2_ssd_decode(
        state_g,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=idx,
    )
    torch.cuda.synchronize()
    state_g.copy_(state0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = mamba2_ssd_decode(
            state_g,
            x,
            dt,
            A,
            B,
            C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=True,
            state_batch_indices=idx,
        )
    state_g.copy_(state0)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(y_g, y_eager), "CUDAGraph decode output not bit-exact!"
    assert torch.equal(state_g, state_eager), "CUDAGraph decode state not bit-exact!"


@pytest.mark.parametrize("dtype,rel_tol", [(torch.float16, 1e-3), (torch.bfloat16, 5e-3)])
def test_gpu_prefill_parity_and_varlen(dtype: torch.dtype, rel_tol: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    nheads, headdim, dstate, ngroups, chunk_size = 16, 64, 128, 4, 128
    seqlen = 300
    gen = torch.Generator(device="cpu").manual_seed(99)
    x = (torch.randn(1, seqlen, nheads, headdim, generator=gen) * 0.2).to(
        device="cuda", dtype=dtype
    )
    dt = (torch.randn(1, seqlen, nheads, generator=gen) * 0.5 - 1.0).to(device="cuda", dtype=dtype)
    A = (-torch.rand(nheads, generator=gen) - 0.1).to(device="cuda", dtype=torch.float32)
    B = (torch.randn(1, seqlen, ngroups, dstate, generator=gen) * 0.2).to(
        device="cuda", dtype=dtype
    )
    C = (torch.randn(1, seqlen, ngroups, dstate, generator=gen) * 0.2).to(
        device="cuda", dtype=dtype
    )
    D = (torch.randn(nheads, generator=gen) * 0.5).to(device="cuda", dtype=torch.float32)
    dt_bias = (torch.randn(nheads, generator=gen) * 0.2).to(device="cuda", dtype=torch.float32)
    h0 = (torch.randn(1, nheads, headdim, dstate, generator=gen) * 0.1).to(
        device="cuda", dtype=torch.float32
    )

    y_gpu, final_gpu = mamba2_ssd_prefill(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        initial_states=h0,
        dt_softplus=True,
        return_final_states=True,
    )
    y_ref, final_ref, _ = _mamba2_ssd_prefill_ref(
        x.cpu(),
        dt.cpu(),
        A.cpu(),
        B.cpu(),
        C.cpu(),
        chunk_size,
        D=D.cpu(),
        dt_bias=dt_bias.cpu(),
        initial_states=h0.cpu(),
        dt_softplus=True,
    )
    rel_y, cos_y = _rel_l2_and_cos(y_gpu.cpu(), y_ref)
    rel_s, cos_s = _rel_l2_and_cos(final_gpu.cpu(), final_ref)
    assert rel_y < rel_tol and cos_y > 0.99999, f"prefill y parity: rel_l2={rel_y}, cos={cos_y}"
    assert rel_s < rel_tol and cos_s > 0.99999, f"prefill s parity: rel_l2={rel_s}, cos={cos_s}"
