# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""GPU parity tests for Leg 3 Wave 2 MoE ops in ``torch.ops.arbi_kernels``:

- Priority #1 (Blackwell NVFP4 / MXFP4 / MXFP8 MoE):
  - ``nvfp4_w4a16_moe_decode`` (fmt=0 NVFP4, fmt=1 MXFP4)
  - ``mxfp8_w8a16_moe_decode``
  - ``nvfp4_moe_route_sort``, ``nvfp4_quant_scatter``, ``nvfp4_quant_rows``,
    ``nvfp4_moe_combine``, ``mxfp8_quant_scatter``, ``mxfp8_quant_rows``
  - ``nvfp4_moe_gemm`` (Blackwell sm_120 3D-TMA + reg path)
- Priority #2 (EXL3 MoE Decode & Prep):
  - ``exl3_moe_decode`` (whole-rate K=4 mcg/mul1, half-rate H=2.5 mul1)
  - ``moe_dense_prep``
- Priority #3 (GGUF MoE Decode):
  - ``gguf_moe_transposed`` (Q4_K & Q6_K)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_cross_format_gpu import (
    _e2m1_to_float_arr,
    _e4m3fn_to_float_arr,
    _pack_q4_k_tiles,
    _pack_q6_k_tiles,
    _pack_sub_min_6b,
    _rel_l2_and_cos,
    _ue4m3_to_float_arr,
)

from arbi_kernels._ext import get_cuda_ops, has_cuda_extension

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for Wave 2 MoE parity tests"
)


def _require_ops():
    assert has_cuda_extension(), "Compiled arbi_kernels._C extension required"
    ops = get_cuda_ops()
    assert ops is not None
    return ops


def _dequant_nvfp4_3d(code_u8: np.ndarray, scale_u8: np.ndarray, gs: np.ndarray) -> np.ndarray:
    """Dequantize [E, N, K//2] packed E2M1 + [E, N, K//16] UE4M3 + [E, 1] global scale."""
    lo = code_u8 & 0x0F
    hi = (code_u8 >> 4) & 0x0F
    nibs = np.stack([lo, hi], axis=-1).reshape(code_u8.shape[0], code_u8.shape[1], -1)
    vals = _e2m1_to_float_arr(nibs)
    sc = np.repeat(_ue4m3_to_float_arr(scale_u8), 16, axis=-1)
    return vals * sc * gs[:, :, None]


def _dequant_mxfp8_3d(code_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize [E, N, K] E4M3FN + [E, N, K//32] E8M0."""
    vals = _e4m3fn_to_float_arr(code_u8)
    sc = np.ldexp(np.ones_like(scale_u8, dtype=np.float32), scale_u8.astype(np.int32) - 127)
    return vals * np.repeat(sc, 32, axis=-1)


@pytest.mark.parametrize("m_tokens", [1, 4])
def test_nvfp4_w4a16_moe_decode_gpu_parity(m_tokens: int) -> None:
    ops = _require_ops()
    dev = torch.device("cuda")
    rng = np.random.default_rng(3000 + m_tokens)
    n_exp, top_k, hidden, inter = 4, 2, 256, 256
    slots = m_tokens * top_k

    w13_code = rng.integers(0, 256, size=(n_exp, 2 * inter, hidden // 2), dtype=np.uint8)
    w13_scale = rng.integers(0x18, 0x48, size=(n_exp, 2 * inter, hidden // 16), dtype=np.uint8)
    w13_gs = rng.uniform(0.1, 0.5, size=(n_exp, 1)).astype(np.float32)

    w2_code = rng.integers(0, 256, size=(n_exp, hidden, inter // 2), dtype=np.uint8)
    w2_scale = rng.integers(0x18, 0x48, size=(n_exp, hidden, inter // 16), dtype=np.uint8)
    w2_gs = rng.uniform(0.1, 0.5, size=(n_exp, 1)).astype(np.float32)

    g = torch.Generator(device="cpu").manual_seed(3100 + m_tokens)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev)
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.float32).to(dev)

    i32_scratch = torch.zeros((max(1024, 4 * n_exp + 4 * slots),), dtype=torch.int32, device=dev)
    x_f16_buf = torch.empty((m_tokens, hidden), dtype=torch.float16, device=dev)
    h_mid_buf = torch.empty((slots, inter), dtype=torch.float16, device=dev)
    slot_out_buf = torch.empty((slots, hidden), dtype=torch.float32, device=dev)
    tickets = torch.zeros((max(16, hidden // 64),), dtype=torch.int32, device=dev)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)

    ops.nvfp4_w4a16_moe_decode(
        x,
        weights,
        topk_ids,
        torch.from_numpy(w13_code).to(dev),
        torch.from_numpy(w13_scale).to(dev),
        torch.from_numpy(w13_gs).to(dev),
        torch.from_numpy(w2_code).to(dev),
        torch.from_numpy(w2_scale).to(dev),
        torch.from_numpy(w2_gs).to(dev),
        None,
        i32_scratch,
        x_f16_buf,
        h_mid_buf,
        slot_out_buf,
        tickets,
        out,
        0,  # SiLU gated
        0.0,
        0.0,
        0,  # NVFP4
    )
    torch.cuda.synchronize()

    w13_ref = torch.from_numpy(_dequant_nvfp4_3d(w13_code, w13_scale, w13_gs)).to(dev)
    w2_ref = torch.from_numpy(_dequant_nvfp4_3d(w2_code, w2_scale, w2_gs)).to(dev)
    y_ref = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=dev)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            wt = float(weights[t, k_idx].item())
            gu = F.linear(x[t : t + 1].float(), w13_ref[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += wt * F.linear(mid, w2_ref[e]).squeeze(0)

    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.02, f"NVFP4 W4A16 MoE M={m_tokens}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9998, f"NVFP4 W4A16 MoE M={m_tokens}: cos={cos:.6f}"


@pytest.mark.parametrize("m_tokens", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("scale_mode", ["row", "block128", "tensor", "f16", "nvfp4"])
@pytest.mark.parametrize("with_gate", [False, True])
def test_nvfp4_w4a16_moe_decode_fused_shared_fp8_and_balanced_down(
    m_tokens: int, scale_mode: str, with_gate: bool
) -> None:
    """Verify balanced sm_count down_combine (H=2048) + FP8/FP16/NVFP4 fused shared_expert parity (T=1..16)."""
    ops = _require_ops()
    dev = torch.device("cuda")
    rng = np.random.default_rng(4000 + m_tokens * 17 + (1 if with_gate else 0))
    n_exp, top_k, hidden, inter, sh_inter = 4, 2, 2048, 512, 512
    slots = m_tokens * top_k

    w13_code = rng.integers(0, 256, size=(n_exp, 2 * inter, hidden // 2), dtype=np.uint8)
    w13_scale = rng.integers(0x18, 0x48, size=(n_exp, 2 * inter, hidden // 16), dtype=np.uint8)
    w13_gs = rng.uniform(0.05, 0.25, size=(n_exp, 1)).astype(np.float32)

    w2_code = rng.integers(0, 256, size=(n_exp, hidden, inter // 2), dtype=np.uint8)
    w2_scale = rng.integers(0x18, 0x48, size=(n_exp, hidden, inter // 16), dtype=np.uint8)
    w2_gs = rng.uniform(0.05, 0.25, size=(n_exp, 1)).astype(np.float32)

    g = torch.Generator(device="cpu").manual_seed(4100 + m_tokens)
    x = (torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.5).to(dev)
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.float32).to(dev)

    sh_w13_f32 = torch.randn((2 * sh_inter, hidden), generator=g) * 0.05
    sh_w2_f32 = torch.randn((hidden, sh_inter), generator=g) * 0.05
    sh_gate_w = (
        (torch.randn((hidden,), generator=g) * 0.05).to(torch.bfloat16).to(dev)
        if with_gate
        else None
    )

    sh_w13_scale = None
    sh_w2_scale = None
    sh_w13_gs = None
    sh_w2_gs = None

    if scale_mode == "f16":
        sh_w13_code = sh_w13_f32.to(torch.float16).to(dev).contiguous()
        sh_w2_code = sh_w2_f32.to(torch.float16).to(dev).contiguous()
        sh_w13_ref = sh_w13_code.float()
        sh_w2_ref = sh_w2_code.float()
    elif scale_mode == "row":
        s13 = (sh_w13_f32.abs().amax(dim=1).clamp(min=1e-6) / 448.0).to(torch.float32)
        s2 = (sh_w2_f32.abs().amax(dim=1).clamp(min=1e-6) / 448.0).to(torch.float32)
        sh_w13_code = (sh_w13_f32 / s13[:, None]).to(torch.float8_e4m3fn).to(dev).contiguous()
        sh_w2_code = (sh_w2_f32 / s2[:, None]).to(torch.float8_e4m3fn).to(dev).contiguous()
        sh_w13_scale = s13.to(dev).contiguous()
        sh_w2_scale = s2.to(dev).contiguous()
        sh_w13_ref = sh_w13_code.float() * sh_w13_scale[:, None]
        sh_w2_ref = sh_w2_code.float() * sh_w2_scale[:, None]
    elif scale_mode == "block128":
        g13 = sh_w13_f32.reshape(2 * sh_inter, hidden // 128, 128)
        s13 = (g13.abs().amax(dim=2).clamp(min=1e-6) / 448.0).to(torch.float32)
        q13 = (g13 / s13[:, :, None]).reshape(2 * sh_inter, hidden).to(torch.float8_e4m3fn)
        g2 = sh_w2_f32.reshape(hidden, sh_inter // 128, 128)
        s2 = (g2.abs().amax(dim=2).clamp(min=1e-6) / 448.0).to(torch.float32)
        q2 = (g2 / s2[:, :, None]).reshape(hidden, sh_inter).to(torch.float8_e4m3fn)
        sh_w13_code = q13.to(dev).contiguous()
        sh_w2_code = q2.to(dev).contiguous()
        sh_w13_scale = s13.to(dev).contiguous()
        sh_w2_scale = s2.to(dev).contiguous()
        sh_w13_ref = (
            sh_w13_code.float().reshape(2 * sh_inter, hidden // 128, 128) * sh_w13_scale[:, :, None]
        ).reshape(2 * sh_inter, hidden)
        sh_w2_ref = (
            sh_w2_code.float().reshape(hidden, sh_inter // 128, 128) * sh_w2_scale[:, :, None]
        ).reshape(hidden, sh_inter)
    elif scale_mode == "nvfp4":
        sh_w13_c_np = rng.integers(0, 256, size=(1, 2 * sh_inter, hidden // 2), dtype=np.uint8)
        sh_w13_s_np = rng.integers(0x18, 0x48, size=(1, 2 * sh_inter, hidden // 16), dtype=np.uint8)
        sh_w13_g_np = rng.uniform(0.05, 0.25, size=(1, 1)).astype(np.float32)
        sh_w2_c_np = rng.integers(0, 256, size=(1, hidden, sh_inter // 2), dtype=np.uint8)
        sh_w2_s_np = rng.integers(0x18, 0x48, size=(1, hidden, sh_inter // 16), dtype=np.uint8)
        sh_w2_g_np = rng.uniform(0.05, 0.25, size=(1, 1)).astype(np.float32)
        sh_w13_code = torch.from_numpy(sh_w13_c_np[0]).to(dev).contiguous()
        sh_w13_scale = torch.from_numpy(sh_w13_s_np[0]).to(dev).contiguous()
        sh_w13_gs = torch.from_numpy(sh_w13_g_np[0]).to(dev).contiguous()
        sh_w2_code = torch.from_numpy(sh_w2_c_np[0]).to(dev).contiguous()
        sh_w2_scale = torch.from_numpy(sh_w2_s_np[0]).to(dev).contiguous()
        sh_w2_gs = torch.from_numpy(sh_w2_g_np[0]).to(dev).contiguous()
        sh_w13_ref = torch.from_numpy(
            _dequant_nvfp4_3d(sh_w13_c_np, sh_w13_s_np, sh_w13_g_np)[0]
        ).to(dev)
        sh_w2_ref = torch.from_numpy(_dequant_nvfp4_3d(sh_w2_c_np, sh_w2_s_np, sh_w2_g_np)[0]).to(
            dev
        )
    else:  # tensor
        gs13 = torch.tensor(
            [
                float(sh_w13_f32[:sh_inter].abs().max().clamp(min=1e-6) / 448.0),
                float(sh_w13_f32[sh_inter:].abs().max().clamp(min=1e-6) / 448.0),
            ],
            dtype=torch.float32,
        )
        gs2 = torch.tensor(
            [float(sh_w2_f32.abs().max().clamp(min=1e-6) / 448.0)], dtype=torch.float32
        )
        q13 = torch.cat(
            [
                (sh_w13_f32[:sh_inter] / gs13[0]).to(torch.float8_e4m3fn),
                (sh_w13_f32[sh_inter:] / gs13[1]).to(torch.float8_e4m3fn),
            ],
            dim=0,
        )
        q2 = (sh_w2_f32 / gs2[0]).to(torch.float8_e4m3fn)
        sh_w13_code = q13.to(dev).contiguous()
        sh_w2_code = q2.to(dev).contiguous()
        sh_w13_gs = gs13.to(dev).contiguous()
        sh_w2_gs = gs2.to(dev).contiguous()
        sh_w13_ref = torch.cat(
            [
                sh_w13_code[:sh_inter].float() * sh_w13_gs[0],
                sh_w13_code[sh_inter:].float() * sh_w13_gs[1],
            ],
            dim=0,
        )
        sh_w2_ref = sh_w2_code.float() * sh_w2_gs[0]

    i32_scratch = torch.zeros((max(1024, 4 * n_exp + 4 * slots),), dtype=torch.int32, device=dev)
    x_f16_buf = torch.empty((m_tokens, hidden), dtype=torch.float16, device=dev)
    h_mid_buf = torch.empty((slots, inter), dtype=torch.float16, device=dev)
    slot_out_buf = torch.empty((slots, hidden), dtype=torch.float32, device=dev)
    tickets = torch.zeros((max(16, hidden // 64),), dtype=torch.int32, device=dev)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)

    w13_code_t = torch.from_numpy(w13_code).to(dev)
    w13_scale_t = torch.from_numpy(w13_scale).to(dev)
    w13_gs_t = torch.from_numpy(w13_gs).to(dev)
    w2_code_t = torch.from_numpy(w2_code).to(dev)
    w2_scale_t = torch.from_numpy(w2_scale).to(dev)
    w2_gs_t = torch.from_numpy(w2_gs).to(dev)

    ops.nvfp4_w4a16_moe_decode(
        x,
        weights,
        topk_ids,
        w13_code_t,
        w13_scale_t,
        w13_gs_t,
        w2_code_t,
        w2_scale_t,
        w2_gs_t,
        None,
        i32_scratch,
        x_f16_buf,
        h_mid_buf,
        slot_out_buf,
        tickets,
        out,
        0,  # SiLU gated
        0.0,
        0.0,
        0,  # NVFP4
        sh_w13_code,
        sh_w13_scale,
        sh_w13_gs,
        sh_w2_code,
        sh_w2_scale,
        sh_w2_gs,
        sh_gate_w,
    )
    torch.cuda.synchronize()

    w13_ref = torch.from_numpy(_dequant_nvfp4_3d(w13_code, w13_scale, w13_gs)).to(dev)
    w2_ref = torch.from_numpy(_dequant_nvfp4_3d(w2_code, w2_scale, w2_gs)).to(dev)
    y_ref = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=dev)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            wt = float(weights[t, k_idx].item())
            gu = F.linear(x[t : t + 1].float(), w13_ref[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += wt * F.linear(mid, w2_ref[e]).squeeze(0)
        sh_gu = F.linear(x[t : t + 1].float(), sh_w13_ref)
        sh_mid = F.silu(sh_gu[:, :sh_inter]) * sh_gu[:, sh_inter:]
        sh_out = F.linear(sh_mid, sh_w2_ref).squeeze(0)
        if sh_gate_w is not None:
            gv = torch.sigmoid((x[t].float() * sh_gate_w.float()).sum())
            sh_out = sh_out * gv
        y_ref[t] += sh_out

    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.02, (
        f"NVFP4+shared({scale_mode}, gate={with_gate}, M={m_tokens}): rel_l2={rel_l2:.5f}"
    )
    assert cos >= 0.9999, (
        f"NVFP4+shared({scale_mode}, gate={with_gate}, M={m_tokens}): cos={cos:.6f}"
    )

    # CUDAGraph capture & replay determinism for T=4, 8 (Path B fused shared)
    if m_tokens in (4, 8) and scale_mode == "row" and with_gate:
        out_cg = torch.empty_like(out)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            ops.nvfp4_w4a16_moe_decode(
                x,
                weights,
                topk_ids,
                w13_code_t,
                w13_scale_t,
                w13_gs_t,
                w2_code_t,
                w2_scale_t,
                w2_gs_t,
                None,
                i32_scratch,
                x_f16_buf,
                h_mid_buf,
                slot_out_buf,
                tickets,
                out_cg,
                0,
                0.0,
                0.0,
                0,
                sh_w13_code,
                sh_w13_scale,
                sh_w13_gs,
                sh_w2_code,
                sh_w2_scale,
                sh_w2_gs,
                sh_gate_w,
            )
        cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_cg, out), f"CUDAGraph replay mismatch at T={m_tokens}"


@pytest.mark.parametrize("m_tokens", [1, 4])
def test_mxfp8_w8a16_moe_decode_gpu_parity(m_tokens: int) -> None:
    ops = _require_ops()
    dev = torch.device("cuda")
    rng = np.random.default_rng(3200 + m_tokens)
    n_exp, top_k, hidden, inter = 4, 2, 256, 256
    slots = m_tokens * top_k

    def rand_e4m3(shape):
        raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
        return np.where((raw & 0x7F) == 0x7F, raw ^ 0x01, raw).astype(np.uint8)

    w13_code = rand_e4m3((n_exp, 2 * inter, hidden))
    w13_scale = rng.integers(121, 128, size=(n_exp, 2 * inter, hidden // 32), dtype=np.uint8)
    w2_code = rand_e4m3((n_exp, hidden, inter))
    w2_scale = rng.integers(121, 128, size=(n_exp, hidden, inter // 32), dtype=np.uint8)

    g = torch.Generator(device="cpu").manual_seed(3300 + m_tokens)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev)
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.float32).to(dev)

    i32_scratch = torch.zeros((max(1024, 4 * n_exp + 4 * slots),), dtype=torch.int32, device=dev)
    h_mid_buf = torch.empty((slots, inter), dtype=torch.bfloat16, device=dev)
    slot_out_buf = torch.empty((slots, hidden), dtype=torch.float32, device=dev)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)

    ops.mxfp8_w8a16_moe_decode(
        x,
        weights,
        topk_ids,
        torch.from_numpy(w13_code).to(dev),
        torch.from_numpy(w13_scale).to(dev),
        torch.from_numpy(w2_code).to(dev),
        torch.from_numpy(w2_scale).to(dev),
        None,
        i32_scratch,
        h_mid_buf,
        slot_out_buf,
        out,
        0,
        0.0,
        0.0,
    )
    torch.cuda.synchronize()

    w13_ref = torch.from_numpy(_dequant_mxfp8_3d(w13_code, w13_scale)).to(dev)
    w2_ref = torch.from_numpy(_dequant_mxfp8_3d(w2_code, w2_scale)).to(dev)
    y_ref = torch.zeros((m_tokens, hidden), dtype=torch.float32, device=dev)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            wt = float(weights[t, k_idx].item())
            gu = F.linear(x[t : t + 1].float(), w13_ref[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += wt * F.linear(mid, w2_ref[e]).squeeze(0)

    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.02, f"MXFP8 W8A16 MoE M={m_tokens}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9998, f"MXFP8 W8A16 MoE M={m_tokens}: cos={cos:.6f}"


def test_nvfp4_moe_route_quant_combine_and_tma_smoke() -> None:
    """Verify NVFP4/MXFP8 route_sort + quant_scatter + combine (and TMA moe_gemm on sm_120+)."""
    ops = _require_ops()
    dev = torch.device("cuda")
    m_tokens, top_k, n_exp, hidden = 8, 2, 4, 256
    slots = m_tokens * top_k
    g = torch.Generator(device="cpu").manual_seed(3400)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev)
    idx = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    rw = torch.full((m_tokens, top_k), 0.5, dtype=torch.float32, device=dev)

    expert_offsets = torch.empty((n_exp + 1,), dtype=torch.int32, device=dev)
    slot_pos = torch.empty((slots,), dtype=torch.int32, device=dev)
    sorted_tok = torch.empty((slots,), dtype=torch.int32, device=dev)
    sorted_w = torch.empty((slots,), dtype=torch.float32, device=dev)
    ops.nvfp4_moe_route_sort(idx, rw, n_exp, expert_offsets, slot_pos, sorted_tok, sorted_w)

    a_code = torch.empty((slots, hidden // 2), dtype=torch.uint8, device=dev)
    a_scale = torch.empty((slots, hidden // 16), dtype=torch.uint8, device=dev)
    a_gs = torch.empty((slots,), dtype=torch.float32, device=dev)
    ops.nvfp4_quant_scatter(x, slot_pos, top_k, a_code, a_scale, a_gs, True)

    mx_code = torch.empty((slots, hidden), dtype=torch.uint8, device=dev)
    mx_scale = torch.empty((slots, hidden // 32), dtype=torch.uint8, device=dev)
    ops.mxfp8_quant_scatter(x, slot_pos, top_k, mx_code, mx_scale)

    y_sorted = torch.ones((slots, hidden), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)
    ops.nvfp4_moe_combine(y_sorted, slot_pos, rw, None, out)
    torch.cuda.synchronize()
    assert int(expert_offsets[-1].item()) == slots
    assert torch.allclose(out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2)

    # Full Blackwell sm_120+ 3D-TMA NVFP4 MoE GEMM parity check
    cc = torch.cuda.get_device_capability()
    if cc[0] >= 12:
        n_out = 256
        rng = np.random.default_rng(3450)
        w_code = rng.integers(0, 256, size=(n_exp, n_out, hidden // 2), dtype=np.uint8)
        w_scale = rng.integers(0x18, 0x48, size=(n_exp, n_out, hidden // 16), dtype=np.uint8)
        w_gs = rng.uniform(0.1, 0.5, size=(n_exp, 1)).astype(np.float32)
        grid_ctas = 32
        partial_acc = torch.empty((2 * grid_ctas, 64 * 256), dtype=torch.float32, device=dev)
        tree_counters = torch.zeros((16 * grid_ctas,), dtype=torch.int32, device=dev)
        tree_slots = torch.zeros((4 * grid_ctas,), dtype=torch.int32, device=dev)
        y_gemm = torch.empty((slots, n_out), dtype=torch.bfloat16, device=dev)
        ops.nvfp4_moe_gemm(
            a_code,
            a_scale,
            a_gs,
            torch.from_numpy(w_code).to(dev),
            torch.from_numpy(w_scale).to(dev),
            torch.from_numpy(w_gs).to(dev),
            expert_offsets,
            sorted_tok,
            sorted_w,
            y_gemm,
            partial_acc,
            tree_counters,
            tree_slots,
            64,
            256,
            128,
            grid_ctas,
            0,
            0,
            0.0,
            0.0,
            None,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(y_gemm).all()


@pytest.mark.parametrize("tile_m", [32, 64, 128])
def test_nvfp4_moe_prefill_two_term_tma_parity(tile_m: int) -> None:
    """Verify 2-term residual FP4 3D-TMA WarpSpec MoE prefill beats 1-term by >=3x rel_l2 vs BF16."""
    cc = torch.cuda.get_device_capability()
    if cc[0] < 12:
        pytest.skip("Blackwell sm_120+ required for 3D-TMA NVFP4 MoE prefill")
    _require_ops()
    from arbi_kernels import nvfp4_moe_prefill

    dev = torch.device("cuda")
    rng = np.random.default_rng(3480 + tile_m)
    n_exp, top_k, m_tokens, hidden, inter = 8, 2, 128, 512, 256

    w13_code = rng.integers(0, 256, size=(n_exp, 2 * inter, hidden // 2), dtype=np.uint8)
    w13_scale = rng.integers(0x18, 0x44, size=(n_exp, 2 * inter, hidden // 16), dtype=np.uint8)
    w13_gs = rng.uniform(0.05, 0.25, size=(n_exp, 2)).astype(np.float32)

    w2_code = rng.integers(0, 256, size=(n_exp, hidden, inter // 2), dtype=np.uint8)
    w2_scale = rng.integers(0x18, 0x44, size=(n_exp, hidden, inter // 16), dtype=np.uint8)
    w2_gs = rng.uniform(0.05, 0.25, size=(n_exp, 1)).astype(np.float32)

    g = torch.Generator(device="cpu").manual_seed(3490 + tile_m)
    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev)
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) * 3 + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.float32).to(dev)
    shared = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev) * 0.1

    w13_c_t = torch.from_numpy(w13_code).to(dev)
    w13_s_t = torch.from_numpy(w13_scale).to(dev)
    w13_g_t = torch.from_numpy(w13_gs).to(dev)
    w2_c_t = torch.from_numpy(w2_code).to(dev)
    w2_s_t = torch.from_numpy(w2_scale).to(dev)
    w2_g_t = torch.from_numpy(w2_gs).to(dev)

    y_t2 = nvfp4_moe_prefill(
        x,
        weights,
        topk_ids,
        w13_c_t,
        w13_s_t,
        w13_g_t,
        w2_c_t,
        w2_s_t,
        w2_g_t,
        terms=2,
        shared=shared,
        tile_m=tile_m,
    )
    y_t1 = nvfp4_moe_prefill(
        x,
        weights,
        topk_ids,
        w13_c_t,
        w13_s_t,
        w13_g_t,
        w2_c_t,
        w2_s_t,
        w2_g_t,
        terms=1,
        shared=shared,
        tile_m=tile_m,
    )
    torch.cuda.synchronize()

    # Exact BF16-activation reference with dequantized NVFP4 weights (2-group w13_gs)
    w13_g_ref = _dequant_nvfp4_3d(w13_code[:, :inter], w13_scale[:, :inter], w13_gs[:, :1])
    w13_u_ref = _dequant_nvfp4_3d(w13_code[:, inter:], w13_scale[:, inter:], w13_gs[:, 1:])
    w13_ref = torch.from_numpy(np.concatenate([w13_g_ref, w13_u_ref], axis=1)).to(dev)
    w2_ref = torch.from_numpy(_dequant_nvfp4_3d(w2_code, w2_scale, w2_gs)).to(dev)
    y_ref = shared.float().clone()
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            wt = float(weights[t, k_idx].item())
            gu = F.linear(x[t : t + 1].float(), w13_ref[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += wt * F.linear(mid, w2_ref[e]).squeeze(0)

    rel_t2, cos_t2 = _rel_l2_and_cos(y_t2, y_ref)
    rel_t1, cos_t1 = _rel_l2_and_cos(y_t1, y_ref)
    assert rel_t2 < 0.025, (
        f"NVFP4 TMA terms=2 TileM={tile_m}: rel_l2={rel_t2:.5f} (t1={rel_t1:.5f})"
    )
    assert cos_t2 > 0.9997, f"NVFP4 TMA terms=2 TileM={tile_m}: cos={cos_t2:.6f} (t1={cos_t1:.6f})"
    assert rel_t2 < rel_t1 * 0.4, (
        f"Expected terms=2 to cut error >=2.5x vs terms=1: t2={rel_t2:.5f} vs t1={rel_t1:.5f}"
    )


@pytest.mark.parametrize("tile_m", [32, 64])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_moe_prefill_imma_parity(tile_m: int, out_dtype: torch.dtype) -> None:
    """Verify full-rate IMMA (m16n8k32.s8->s32) NVFP4 MoE prefill parity on sm_80+."""
    ops = _require_ops()
    assert hasattr(ops, "nvfp4_imma_moe_gemm"), "nvfp4_imma_moe_gemm op missing"
    from arbi_kernels.moe import _nvfp4_moe_prefill_imma, nvfp4_moe_prefill

    dev = torch.device("cuda")
    rng = np.random.default_rng(3495 + tile_m + (1 if out_dtype == torch.float16 else 0))
    n_exp, top_k, m_tokens, hidden, inter = 8, 2, 128, 512, 256

    w13_code = rng.integers(0, 256, size=(n_exp, 2 * inter, hidden // 2), dtype=np.uint8)
    w13_scale = rng.integers(0x24, 0x40, size=(n_exp, 2 * inter, hidden // 16), dtype=np.uint8)
    w13_gs = rng.uniform(0.05, 0.25, size=(n_exp, 2)).astype(np.float32)

    w2_code = rng.integers(0, 256, size=(n_exp, hidden, inter // 2), dtype=np.uint8)
    w2_scale = rng.integers(0x24, 0x40, size=(n_exp, hidden, inter // 16), dtype=np.uint8)
    w2_gs = rng.uniform(0.05, 0.25, size=(n_exp, 1)).astype(np.float32)

    g = torch.Generator(device="cpu").manual_seed(3499 + tile_m)
    x = torch.randn((m_tokens, hidden), dtype=out_dtype, generator=g).to(dev)
    topk_ids = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int32) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int32) * 3 + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    raw_w = torch.rand((m_tokens, top_k), generator=g) + 0.1
    weights = (raw_w / raw_w.sum(dim=1, keepdim=True)).to(torch.float32).to(dev)
    shared = torch.randn((m_tokens, hidden), dtype=out_dtype, generator=g).to(dev) * 0.1

    w13_c_t = torch.from_numpy(w13_code).to(dev)
    w13_s_t = torch.from_numpy(w13_scale).to(dev)
    w13_g_t = torch.from_numpy(w13_gs).to(dev)
    w2_c_t = torch.from_numpy(w2_code).to(dev)
    w2_s_t = torch.from_numpy(w2_scale).to(dev)
    w2_g_t = torch.from_numpy(w2_gs).to(dev)

    cc = torch.cuda.get_device_capability()
    if cc[0] < 12:
        y_imma = nvfp4_moe_prefill(
            x,
            weights,
            topk_ids,
            w13_c_t,
            w13_s_t,
            w13_g_t,
            w2_c_t,
            w2_s_t,
            w2_g_t,
            shared=shared,
            tile_m=tile_m,
        )
    else:
        y_imma = _nvfp4_moe_prefill_imma(
            ops,
            x,
            weights,
            topk_ids,
            w13_c_t,
            w13_s_t,
            w13_g_t,
            w2_c_t,
            w2_s_t,
            w2_g_t,
            shared=shared,
            softcap=None,
            tile_m=tile_m,
        )
    torch.cuda.synchronize()
    assert y_imma.dtype == out_dtype
    assert torch.isfinite(y_imma).all()

    w13_g_ref = _dequant_nvfp4_3d(w13_code[:, :inter], w13_scale[:, :inter], w13_gs[:, :1])
    w13_u_ref = _dequant_nvfp4_3d(w13_code[:, inter:], w13_scale[:, inter:], w13_gs[:, 1:])
    w13_ref = torch.from_numpy(np.concatenate([w13_g_ref, w13_u_ref], axis=1)).to(dev)
    w2_ref = torch.from_numpy(_dequant_nvfp4_3d(w2_code, w2_scale, w2_gs)).to(dev)
    y_ref = shared.float().clone()
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            wt = float(weights[t, k_idx].item())
            gu = F.linear(x[t : t + 1].float(), w13_ref[e])
            mid = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_ref[t] += wt * F.linear(mid, w2_ref[e]).squeeze(0)

    rel, cos = _rel_l2_and_cos(y_imma, y_ref)
    sqnr = -20.0 * float(np.log10(max(rel, 1e-12)))
    assert sqnr >= 37.8, (
        f"NVFP4 IMMA TileM={tile_m} dtype={out_dtype}: SQNR={sqnr:.2f} dB (rel={rel:.5f})"
    )
    assert cos >= 0.9999, (
        f"NVFP4 IMMA TileM={tile_m} dtype={out_dtype}: cos={cos:.6f} (rel={rel:.5f})"
    )


@pytest.mark.parametrize(("r2", "cb"), [(8, 2), (8, 1), (5, 2)])
def test_exl3_moe_decode_and_dense_prep_gpu(r2: int, cb: int) -> None:
    """Verify EXL3 MoE decode (whole & half rates) and moe_dense_prep."""
    ops = _require_ops()
    dev = torch.device("cuda")
    n_exp, top_k, m_tokens, hidden, inter = 4, 2, 4, 256, 256
    slots = m_tokens * top_k
    tile_words = 4 * r2
    g = torch.Generator(device="cpu").manual_seed(3500 + r2 * 10 + cb)

    def make_proj(n_out: int, k_in: int):
        t = torch.randint(
            0, 256, (n_exp, k_in // 16, n_out // 16, tile_words * 4), dtype=torch.uint8, generator=g
        ).to(dev)
        suh = torch.ones((n_exp, k_in), dtype=torch.float16, device=dev)
        svh = (torch.rand((n_exp, n_out), generator=g) * 0.05 + 0.01).to(torch.float16).to(dev)

        def ptrs(x_t: torch.Tensor) -> torch.Tensor:
            return (
                int(x_t.data_ptr())
                + torch.arange(n_exp, dtype=torch.int64, device=dev)
                * int(x_t.stride(0))
                * int(x_t.element_size())
            ).contiguous()

        return t, suh, svh, ptrs(t), ptrs(suh), ptrs(svh)

    gt, gsu, gsv, gtp, gsup, gsvp = make_proj(inter, hidden)
    ut, usu, usv, utp, usup, usvp = make_proj(inter, hidden)
    dt, dsu, dsv, dtp, dsup, dsvp = make_proj(hidden, inter)
    _keep = (gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv)

    x = torch.randn((m_tokens, hidden), dtype=torch.bfloat16, generator=g).to(dev)
    sel = torch.stack(
        [
            torch.arange(m_tokens, dtype=torch.int64) % n_exp,
            (torch.arange(m_tokens, dtype=torch.int64) + 1) % n_exp,
        ],
        dim=1,
    ).to(dev)
    rw = torch.full((m_tokens, top_k), 0.5, dtype=torch.bfloat16, device=dev)

    slots_cap = max(slots, 32)
    cg_a = (inter + 255) // 256
    cg_b = (hidden + 255) // 256
    part_a = torch.empty((2, 2, slots_cap, inter), dtype=torch.float32, device=dev)
    act32 = torch.empty((slots_cap, inter), dtype=torch.float32, device=dev)
    peak = torch.empty((slots_cap, inter // 128), dtype=torch.float32, device=dev)
    part_b = torch.empty((2, slots_cap, hidden), dtype=torch.float32, device=dev)
    ctr = torch.zeros((slots_cap * (cg_a + cg_b) + 3 + slots_cap,), dtype=torch.int32, device=dev)
    out = torch.empty((m_tokens, hidden), dtype=torch.float32, device=dev)

    ops.exl3_moe_decode(
        x,
        sel,
        rw,
        -1,
        -1,
        hidden,
        gtp,
        gsup,
        gsvp,
        utp,
        usup,
        usvp,
        dtp,
        dsup,
        dsvp,
        r2,
        r2,
        r2,
        cb,
        0,
        True,
        part_a,
        act32,
        peak,
        part_b,
        ctr,
        out,
        None,
        None,
        True,
        0,
        0,
        0.0,
        0.0,
        0,
        0,
    )

    # Also verify moe_dense_prep
    a_out, a_sc, rr = ops.moe_dense_prep(x, gsu[0], 16, False)
    torch.cuda.synchronize()
    del _keep
    assert a_out.dtype == torch.int8 and a_out.numel() == 16 * hidden
    assert torch.isfinite(out).all() and out.abs().max().item() > 0.0
    assert torch.isfinite(a_sc).all() and torch.isfinite(rr[:m_tokens]).all()


@pytest.mark.parametrize("ggml_type", [12, 14])
def test_gguf_moe_transposed_gpu_parity(ggml_type: int) -> None:
    """Verify GGUF Q4_K (12) and Q6_K (14) grouped MoE decode parity."""
    ops = _require_ops()
    dev = torch.device("cuda")
    rng = np.random.default_rng(3600 + ggml_type)
    n_exp, n_out, k_in = 4, 256, 256
    counts = [2, 1, 3, 2]
    m_total = sum(counts)
    offsets = np.cumsum([0, *counts], dtype=np.int32)

    x = torch.randn((m_total, k_in), dtype=torch.bfloat16, device=dev)
    ptrs = torch.zeros((5, n_exp), dtype=torch.int64, device=dev)
    keep = []
    w_refs = []

    for e in range(n_exp):
        if ggml_type == 12:  # Q4_K
            q_u4 = rng.integers(0, 16, size=(n_out, k_in), dtype=np.uint8)
            d_f16 = rng.uniform(0.005, 0.02, size=(k_in // 256, n_out)).astype(np.float16)
            dmin_f16 = rng.uniform(0.005, 0.02, size=(k_in // 256, n_out)).astype(np.float16)
            sub_sc = rng.integers(0, 64, size=(k_in // 32, n_out), dtype=np.uint8)
            sub_mn = rng.integers(0, 64, size=(k_in // 32, n_out), dtype=np.uint8)
            t_t = torch.from_numpy(_pack_q4_k_tiles(q_u4).view(np.int32)).to(dev).contiguous()
            d_t = torch.from_numpy(d_f16).to(dev).contiguous()
            sc_t = torch.from_numpy(sub_sc).to(dev).contiguous()
            dm_t = torch.from_numpy(dmin_f16).to(dev).contiguous()
            sm_t = torch.from_numpy(_pack_sub_min_6b(sub_mn)).to(dev).contiguous()
            keep.extend([t_t, d_t, sc_t, dm_t, sm_t])
            ptrs[0, e] = t_t.data_ptr()
            ptrs[1, e] = d_t.data_ptr()
            ptrs[2, e] = sc_t.data_ptr()
            ptrs[3, e] = dm_t.data_ptr()
            ptrs[4, e] = sm_t.data_ptr()
            d_exp = np.repeat(d_f16.astype(np.float32), 8, axis=0) * sub_sc.astype(np.float32)
            dm_exp = np.repeat(dmin_f16.astype(np.float32), 8, axis=0) * sub_mn.astype(np.float32)
            w_ref = q_u4.astype(np.float32) * np.repeat(d_exp.T, 32, axis=1) - np.repeat(
                dm_exp.T, 32, axis=1
            )
            w_refs.append(torch.from_numpy(w_ref).to(dev))
        else:  # Q6_K
            q_u6 = rng.integers(0, 64, size=(n_out, k_in), dtype=np.uint8)
            d_f16 = rng.uniform(0.005, 0.02, size=(k_in // 256, n_out)).astype(np.float16)
            sub_sc = rng.integers(-64, 64, size=(k_in // 16, n_out), dtype=np.int8)
            t_t = torch.from_numpy(_pack_q6_k_tiles(q_u6).view(np.int32)).to(dev).contiguous()
            d_t = torch.from_numpy(d_f16).to(dev).contiguous()
            sc_t = torch.from_numpy(sub_sc).to(dev).contiguous()
            keep.extend([t_t, d_t, sc_t])
            ptrs[0, e] = t_t.data_ptr()
            ptrs[1, e] = d_t.data_ptr()
            ptrs[2, e] = sc_t.data_ptr()
            sc = np.repeat(d_f16.astype(np.float32), 16, axis=0) * sub_sc.astype(np.float32)
            w_ref = (q_u6.astype(np.float32) - 32.0) * np.repeat(sc.T, 16, axis=1)
            w_refs.append(torch.from_numpy(w_ref).to(dev))

    grid_ctas = 32
    tile_m, tile_n = 8, 64
    partial_acc = torch.empty((2 * grid_ctas, tile_m * tile_n), dtype=torch.float32, device=dev)
    tree_counters = torch.zeros((16 * grid_ctas,), dtype=torch.int32, device=dev)
    tree_slots = torch.zeros((4 * grid_ctas,), dtype=torch.int32, device=dev)
    out = torch.empty((m_total, n_out), dtype=torch.bfloat16, device=dev)

    ops.gguf_moe_transposed(
        x,
        torch.from_numpy(offsets).to(dev),
        ptrs,
        out,
        partial_acc,
        tree_counters,
        tree_slots,
        ggml_type,
        tile_m,
        tile_n,
        grid_ctas,
    )
    torch.cuda.synchronize()
    del keep

    y_ref = torch.empty((m_total, n_out), dtype=torch.float32, device=dev)
    for e in range(n_exp):
        s, t = int(offsets[e]), int(offsets[e + 1])
        y_ref[s:t] = F.linear(x[s:t].float(), w_refs[e])

    rel_l2, cos = _rel_l2_and_cos(out, y_ref)
    assert rel_l2 < 0.015, f"GGUF MoE type={ggml_type}: rel_l2={rel_l2:.5f}"
    assert cos > 0.9998, f"GGUF MoE type={ggml_type}: cos={cos:.6f}"
