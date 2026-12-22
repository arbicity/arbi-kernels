# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Tests for Grammar-Masked Sparse LM-Head Projection (bitmask compaction + BF16/NVFP4)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import (
    bitmask_to_allowed_ids,
    has_cuda_extension,
    nvfp4_w4a16_dense_decode,
    sparse_lmhead_bf16,
    sparse_lmhead_nvfp4,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not has_cuda_extension(),
    reason="CUDA + compiled arbi_kernels extension required",
)


def _make_bitmask(
    M: int,
    V: int,
    allowed_per_row: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    words = (V + 31) // 32
    bm = torch.zeros((M, words), dtype=torch.int64, device="cpu")
    for m, ids in enumerate(allowed_per_row):
        ids_cpu = ids.to("cpu", dtype=torch.int64)
        if ids_cpu.numel() > 0:
            w_idx = ids_cpu >> 5
            b_idx = ids_cpu & 31
            for w, b in zip(w_idx.tolist(), b_idx.tolist(), strict=True):
                bm[m, w] |= 1 << b
    # Reinterpret lower 32 bits as signed int32 (matches xgrammar bitmask format).
    bm_i32 = bm.to(torch.int32).to(device)
    return bm_i32


@pytest.mark.parametrize("V", [151936, 248320, 248317])
@pytest.mark.parametrize("M", [1, 8])
@pytest.mark.parametrize("K_allowed", [0, 1, 16, 128, 1024, 4096])
def test_bitmask_to_allowed_ids_exact(V: int, M: int, K_allowed: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(42 + V + M + K_allowed)
    max_allowed = 8192

    if K_allowed == 0:
        per_row = [torch.empty(0, dtype=torch.int32) for _ in range(M)]
        expected = torch.empty(0, dtype=torch.int32)
    else:
        # Spread K_allowed across rows so their union has exact size <= K_allowed.
        base = torch.randperm(V, generator=gen)[:K_allowed].to(torch.int32)
        per_row = []
        for m in range(M):
            if M == 1:
                per_row.append(base)
            else:
                # Partition + overlap so union == base
                chunk = base[m::M]
                per_row.append(chunk)
        expected = torch.sort(base).values

    bm = _make_bitmask(M, V, per_row, device)
    allowed_ids = torch.full((max_allowed,), -99, dtype=torch.int32, device=device)
    num_allowed = torch.full((1,), -99, dtype=torch.int32, device=device)

    bitmask_to_allowed_ids(bm, allowed_ids, num_allowed, vocab_size=V, max_allowed=max_allowed)

    n = int(num_allowed.item())
    assert n == expected.numel()
    if n > 0:
        torch.testing.assert_close(allowed_ids[:n].cpu(), expected)


def test_bitmask_overflow_and_inactive_flag() -> None:
    device = torch.device("cuda")
    V = 248320
    max_allowed = 512
    words = (V + 31) // 32

    # Overflow: set all bits -> count > max_allowed
    bm_full = torch.full((1, words), -1, dtype=torch.int32, device=device)
    allowed_ids = torch.full((max_allowed + 16,), -7, dtype=torch.int32, device=device)
    num_allowed = torch.zeros((1,), dtype=torch.int32, device=device)
    bitmask_to_allowed_ids(
        bm_full, allowed_ids[:max_allowed], num_allowed, vocab_size=V, max_allowed=max_allowed
    )
    assert int(num_allowed.item()) == max_allowed + 1
    # Sentinel tail untouched
    assert torch.all(allowed_ids[max_allowed:] == -7)

    # Inactive flag = 0 -> num_allowed = -1
    active_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    bitmask_to_allowed_ids(
        bm_full,
        allowed_ids[:max_allowed],
        num_allowed,
        vocab_size=V,
        max_allowed=max_allowed,
        active_flag=active_flag,
    )
    assert int(num_allowed.item()) == -1


@pytest.mark.parametrize("M", [1, 8])
@pytest.mark.parametrize("K_allowed", [16, 128, 1024])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_sparse_lmhead_bf16_parity(
    M: int, K_allowed: int, out_dtype: torch.dtype, with_bias: bool
) -> None:
    device = torch.device("cuda")
    V, H = 32768, 2048
    max_allowed = 4096
    torch.manual_seed(123 + M + K_allowed)

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn((V, H), dtype=torch.bfloat16, device=device) * 0.05
    bias = torch.randn((V,), dtype=torch.bfloat16, device=device) * 0.1 if with_bias else None

    ids = torch.sort(torch.randperm(V)[:K_allowed].to(torch.int32)).values
    bm = _make_bitmask(M, V, [ids for _ in range(M)], device)

    allowed_ids = torch.empty((max_allowed,), dtype=torch.int32, device=device)
    num_allowed = torch.empty((1,), dtype=torch.int32, device=device)
    out = torch.zeros((M, V), dtype=out_dtype, device=device)

    bitmask_to_allowed_ids(bm, allowed_ids, num_allowed, vocab_size=V, max_allowed=max_allowed)
    sparse_lmhead_bf16(x, w, allowed_ids, num_allowed, out, bias=bias, max_allowed=max_allowed)

    ref = F.linear(x.float(), w.float(), bias.float() if bias is not None else None).to(out_dtype)
    ids_long = ids.to(device=device, dtype=torch.long)

    # Exact parity on allowed tokens
    atol = 1e-2 if out_dtype == torch.bfloat16 else 1e-4
    rtol = 1e-2 if out_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out[:, ids_long], ref[:, ids_long], atol=atol, rtol=rtol)

    # All disallowed tokens must be -inf
    mask = torch.ones((V,), dtype=torch.bool, device=device)
    mask[ids_long] = False
    assert torch.all(torch.isneginf(out[:, mask]))


@pytest.mark.parametrize("M", [1, 8])
@pytest.mark.parametrize("K_allowed", [16, 128, 1024])
def test_sparse_lmhead_nvfp4_parity(M: int, K_allowed: int) -> None:
    device = torch.device("cuda")
    V, H = 32768, 2048
    max_allowed = 4096
    torch.manual_seed(456 + M + K_allowed)

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w_code = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8, device=device)
    # Valid non-NaN/Inf positive E4M3FN scales (codes 0x20..0x48)
    w_scale = torch.randint(0x20, 0x48, (V, H // 16), dtype=torch.uint8, device=device)
    w_gs = torch.tensor([0.05], dtype=torch.float32, device=device)
    bias = torch.randn((V,), dtype=torch.bfloat16, device=device) * 0.1

    ids = torch.sort(torch.randperm(V)[:K_allowed].to(torch.int32)).values
    bm = _make_bitmask(M, V, [ids for _ in range(M)], device)

    allowed_ids = torch.empty((max_allowed,), dtype=torch.int32, device=device)
    num_allowed = torch.empty((1,), dtype=torch.int32, device=device)
    out = torch.zeros((M, V), dtype=torch.bfloat16, device=device)

    bitmask_to_allowed_ids(bm, allowed_ids, num_allowed, vocab_size=V, max_allowed=max_allowed)
    sparse_lmhead_nvfp4(
        x,
        w_code,
        w_scale,
        allowed_ids,
        num_allowed,
        out,
        w_gs=w_gs,
        bias=bias,
        max_allowed=max_allowed,
    )

    ref = nvfp4_w4a16_dense_decode(x, w_code, w_scale, w_gs, bias=bias)
    ids_long = ids.to(device=device, dtype=torch.long)

    # M=1 uses identical dot32_nvfp4_f16_regs math -> tight parity; M=8 matches dense TC kernel
    atol = 2e-2 if M == 1 else 5e-2
    rtol = 2e-2 if M == 1 else 5e-2
    torch.testing.assert_close(out[:, ids_long], ref[:, ids_long], atol=atol, rtol=rtol)

    mask = torch.ones((V,), dtype=torch.bool, device=device)
    mask[ids_long] = False
    assert torch.all(torch.isneginf(out[:, mask]))


def test_sparse_lmhead_cudagraph_safe() -> None:
    device = torch.device("cuda")
    M, V, H = 1, 32768, 2048
    max_allowed = 4096
    words = (V + 31) // 32
    torch.manual_seed(999)

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn((V, H), dtype=torch.bfloat16, device=device) * 0.05
    bm_buf = torch.zeros((M, words), dtype=torch.int32, device=device)
    allowed_ids = torch.empty((max_allowed,), dtype=torch.int32, device=device)
    num_allowed = torch.empty((1,), dtype=torch.int32, device=device)
    active_flag = torch.ones((1,), dtype=torch.int32, device=device)
    out = torch.zeros((M, V), dtype=torch.bfloat16, device=device)

    # Warmup
    ids0 = torch.tensor([10, 500, 12345], dtype=torch.int32)
    bm_buf.copy_(_make_bitmask(M, V, [ids0], device))
    bitmask_to_allowed_ids(
        bm_buf,
        allowed_ids,
        num_allowed,
        vocab_size=V,
        max_allowed=max_allowed,
        active_flag=active_flag,
    )
    sparse_lmhead_bf16(x, w, allowed_ids, num_allowed, out, max_allowed=max_allowed)
    torch.cuda.synchronize()

    # Capture once
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        bitmask_to_allowed_ids(
            bm_buf,
            allowed_ids,
            num_allowed,
            vocab_size=V,
            max_allowed=max_allowed,
            active_flag=active_flag,
        )
        sparse_lmhead_bf16(x, w, allowed_ids, num_allowed, out, max_allowed=max_allowed)

    # Replay with a DIFFERENT bitmask (128 tokens) — zero host sync inside graph!
    ids1 = torch.sort(torch.randperm(V)[:128].to(torch.int32)).values
    bm_buf.copy_(_make_bitmask(M, V, [ids1], device))
    g.replay()
    ref = F.linear(x.float(), w.float()).to(torch.bfloat16)
    ids1_l = ids1.to(device=device, dtype=torch.long)
    torch.testing.assert_close(out[:, ids1_l], ref[:, ids1_l], atol=1e-2, rtol=1e-2)
    mask1 = torch.ones((V,), dtype=torch.bool, device=device)
    mask1[ids1_l] = False
    assert torch.all(torch.isneginf(out[:, mask1]))

    # Replay with active_flag = 0 -> out must be untouched (sentinel preserved)
    out.fill_(3.25)
    active_flag.zero_()
    g.replay()
    assert int(num_allowed.item()) == -1
    assert torch.all(out == 3.25)
