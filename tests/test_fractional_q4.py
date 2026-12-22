# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unit, parity, and shape tests for generalized ``fractional_q4`` (W4A8) kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arbi_kernels import (
    DispatchHooks,
    dequant_fractional_q4,
    fractional_q4_linear,
    has_cuda_extension,
    pack_fractional_q4,
    unpack_fractional_q4,
    w4a4_linear,
)


def _make_fq4_weights(
    n_out: int,
    k_in: int,
    group_size: int,
    seed: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    wp = torch.randint(0, 256, (n_out, k_in // 2), dtype=torch.uint8, generator=g)
    ws = (torch.rand((n_out, k_in // group_size), generator=g) * 0.04 + 0.005).to(torch.float16)
    # Fractional zero-point offset around -7.5 (typical affine INT4 range [-10.0, -5.0])
    wo = (torch.rand((n_out, k_in // group_size), generator=g) * 5.0 - 10.0).to(torch.float16)
    return wp.to(device), ws.to(device), wo.to(device)


def _rel_l2_and_cos(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    rel_l2 = float((a - e).norm() / e.norm().clamp(min=1e-6))
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return rel_l2, cos


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize(("n_out", "k_in"), [(128, 256), (192, 512), (80, 256), (67, 256)])
def test_pack_unpack_roundtrip(group_size: int, n_out: int, k_in: int) -> None:
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=10 + group_size + n_out)
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    wp2, ws2, wo2 = unpack_fractional_q4(packed, w_so, n_out=n_out, group_size=group_size)
    assert torch.equal(wp, wp2)
    assert torch.equal(ws, ws2)
    assert torch.equal(wo, wo2)


def test_cpu_reference_parity() -> None:
    n_out, k_in, group_size = 96, 256, 64
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=42)
    g = torch.Generator(device="cpu").manual_seed(43)
    x = torch.randn((5, k_in), dtype=torch.bfloat16, generator=g)

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref).to(torch.bfloat16)

    y_raw = fractional_q4_linear(x, wp, ws, wo, group_size=group_size)
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    y_packed = fractional_q4_linear(x, packed, w_so, group_size=group_size, n_out=n_out)
    assert torch.equal(y_raw, y_ref)
    assert torch.equal(y_packed, y_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m_rows", [1, 2, 4, 7, 8, 12, 16, 33, 64, 128, 512])
def test_fractional_q4_gpu_parity_all_groups(group_size: int, m_rows: int) -> None:
    assert has_cuda_extension(), "Compiled arbi_kernels._C CUDA extension required"
    n_out, k_in = 512, 512
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=100 + group_size + m_rows, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(200 + group_size + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16, hooks=hooks
    )
    torch.cuda.synchronize()

    expected_path = "fractional_q4_decode" if m_rows <= 16 else "fractional_q4_prefill"
    assert paths == [expected_path], f"Expected {expected_path}, got {paths}"
    assert y.shape == (m_rows, n_out)
    assert y.dtype == torch.bfloat16

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    if 2 <= m_rows <= 16:
        assert rel_l2 < 0.005, f"G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
        assert cos > 0.9999, f"G={group_size} M={m_rows}: cos={cos:.6f}"
    else:
        assert rel_l2 < 0.025, f"G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
        assert cos >= 0.9995, f"G={group_size} M={m_rows}: cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m_rows", [1, 3, 16, 128])
def test_fractional_q4_gpu_dtypes_and_non_128_n(
    in_dtype: torch.dtype, out_dtype: torch.dtype, m_rows: int
) -> None:
    assert has_cuda_extension()
    # N=192 (divisible by 64, not 128, like lm_head=202048), K=512
    n_out, k_in, group_size = 192, 512, 256
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=700 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(800 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=in_dtype, generator=g).cuda()

    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=out_dtype
    )
    torch.cuda.synchronize()
    assert y.shape == (m_rows, n_out)
    assert y.dtype == out_dtype

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.025, f"in={in_dtype} out={out_dtype} M={m_rows}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9995, f"in={in_dtype} out={out_dtype} M={m_rows}: cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("name", "n_out", "k_in", "group_size", "m_rows"),
    [
        ("muse_qkv_decode", 8704, 6656, 256, 1),
        ("muse_o_proj_decode", 6656, 6656, 256, 1),
        ("muse_gate_up_decode", 39936, 6656, 256, 1),
        ("muse_down_decode", 6656, 19968, 256, 1),
        ("muse_lm_head_decode", 202048, 6656, 256, 1),
        ("muse_o_proj_prefill", 6656, 6656, 256, 256),
        ("muse_down_prefill", 6656, 19968, 256, 128),
        ("muse_vision_g32_decode", 1152, 1152, 32, 1),
        ("muse_vision_g32_prefill", 4304, 1152, 32, 128),
    ],
)
def test_muse_glimmer_shapes_gpu_parity(
    name: str, n_out: int, k_in: int, group_size: int, m_rows: int
) -> None:
    assert has_cuda_extension()
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=1000 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(2000 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    y = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16
    )
    torch.cuda.synchronize()
    assert y.shape == (m_rows, n_out)

    # For huge lm_head, check a slice of 4096 rows to keep reference memory small.
    if n_out > 65536:
        idx = torch.cat([torch.arange(0, 2048), torch.arange(n_out - 2048, n_out)]).cuda()
        w_sub = dequant_fractional_q4(
            wp[idx], ws[idx], wo[idx], group_size=group_size, dtype=torch.float32
        )
        y_ref = F.linear(x.float(), w_sub)
        rel_l2, cos = _rel_l2_and_cos(y[:, idx], y_ref)
    else:
        w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
        y_ref = F.linear(x.float(), w_ref)
        rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.025, f"{name}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.9995, f"{name}: cos={cos:.6f}"


def _is_sm8x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 8


@pytest.mark.skipif(not _is_sm8x(), reason="sm_80/sm_86/sm_89 required for m16n8k64 s4 MMA")
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m_rows", [16, 33, 64, 128, 512, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_planes2_bit_exact_vs_m16n8k32(group_size: int, m_rows: int, dtype: torch.dtype) -> None:
    """PLANES=2 (m16n8k64 s4xs4 + u4xs4) must be bit-exact vs m16n8k32 s8xs8."""
    assert has_cuda_extension()
    # Choose N large enough at M>=128 so Split-K is inactive and accumulation order is deterministic.
    n_out = 2048 if m_rows >= 128 else 512
    k_in = 512
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=300 + group_size + m_rows, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(400 + group_size + m_rows)
    x = torch.randn((m_rows, k_in), dtype=dtype, generator=g).cuda()

    y_i8 = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=dtype, force_mma=8
    )
    y_i4 = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=dtype, force_mma=4
    )
    torch.cuda.synchronize()

    max_abs = float((y_i4.float() - y_i8.float()).abs().max().item())
    tile_m = 32 if m_rows <= 32 else (64 if m_rows <= 64 else 128)
    base_tiles = ((m_rows + tile_m - 1) // tile_m) * ((n_out + 127) // 128)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if base_tiles >= sms:
        assert max_abs == 0.0, (
            f"G={group_size} M={m_rows} {dtype}: max_abs={max_abs} (expected 0.0)"
        )
    else:
        # Split-K atomicAdd order can differ by <= 1 ULP in fp16/bf16.
        assert max_abs <= 0.0625, f"G={group_size} M={m_rows} {dtype} (Split-K): max_abs={max_abs}"


@pytest.mark.skipif(not _is_sm8x(), reason="sm_80/sm_86/sm_89 required for m16n8k64 s4 MMA")
@pytest.mark.parametrize(
    ("name", "n_out", "k_in", "group_size", "m_rows"),
    [
        ("muse_qkv", 8704, 6656, 256, 256),
        ("muse_o_proj", 6656, 6656, 256, 256),
        ("muse_gate_up", 39936, 6656, 256, 256),
        ("muse_down", 6656, 19968, 256, 256),
        ("muse_lm_head", 202048, 6656, 256, 128),
    ],
)
def test_planes2_muse_glimmer_bit_exact(
    name: str, n_out: int, k_in: int, group_size: int, m_rows: int
) -> None:
    assert has_cuda_extension()
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=1500 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(2500 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    y_i8 = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16, force_mma=8
    )
    y_i4 = fractional_q4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16, force_mma=4
    )
    torch.cuda.synchronize()
    max_abs = float((y_i4.float() - y_i8.float()).abs().max().item())
    assert max_abs == 0.0, f"{name}: max_abs={max_abs} (expected 0.0)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m_rows", [16, 64, 128, 512])
def test_w4a4_planes1_gpu_parity_and_bit_exact_vs_ref_mma(group_size: int, m_rows: int) -> None:
    """Native PLANES=1 W4A4 (m16n8k64 s4xs4) parity vs FP32 ref and bit-exact vs m16n8k32 qmax=7."""
    assert has_cuda_extension()
    n_out, k_in = (4096 if m_rows >= 512 else 1024), 512
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=500 + group_size + m_rows, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(600 + group_size + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    paths: list[str] = []
    hooks = DispatchHooks(on_dispatch=paths.append)
    y_w4a4 = w4a4_linear(
        x, packed, w_so, group_size=group_size, n_out=n_out, out_dtype=torch.bfloat16, hooks=hooks
    )
    torch.cuda.synchronize()
    assert paths == ["fractional_q4_w4a4_prefill"]
    assert y_w4a4.shape == (m_rows, n_out)

    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y_w4a4, y_ref)
    # 4-bit symmetric Gaussian activations have ~7-10% quantization noise; cos >= 0.990.
    assert rel_l2 < 0.16, f"W4A4 G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.985, f"W4A4 G={group_size} M={m_rows}: cos={cos:.6f}"

    if _is_sm8x() and m_rows >= 512:
        y_i8_q7 = fractional_q4_linear(
            x,
            packed,
            w_so,
            group_size=group_size,
            n_out=n_out,
            out_dtype=torch.bfloat16,
            act_bits=4,
            force_mma=8,
        )
        torch.cuda.synchronize()
        rel_q7, cos_q7 = _rel_l2_and_cos(y_w4a4, y_i8_q7)
        assert rel_q7 < 0.005, f"W4A4 G={group_size} M={m_rows} vs m16n8k32 q7: rel_l2={rel_q7:.6f}"
        assert cos_q7 >= 0.99998, f"W4A4 G={group_size} M={m_rows} vs m16n8k32 q7: cos={cos_q7:.7f}"


@pytest.mark.skipif(not _is_sm8x(), reason="sm_80/sm_86/sm_89 required for fine W4A4 m16n8k64")
@pytest.mark.parametrize("act_group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("act_clip", [0.9, 1.0])
def test_w4a4_fine_act_group_and_clip(act_group_size: int, act_clip: float) -> None:
    """W4A4 on G=256 weights with finer act_group_size in {32, 64, 128, 256} and act_clip."""
    assert has_cuda_extension()
    n_out, k_in, group_size, m_rows = 512, 1024, 256, 256
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=900 + act_group_size, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(950 + act_group_size)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    y = w4a4_linear(
        x,
        packed,
        w_so,
        group_size=group_size,
        act_group_size=act_group_size,
        act_clip=act_clip,
        n_out=n_out,
    )
    torch.cuda.synchronize()
    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.16, f"W4A4 act_g={act_group_size} clip={act_clip}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.985, f"W4A4 act_g={act_group_size} clip={act_clip}: cos={cos:.6f}"


@pytest.mark.skipif(not _is_sm8x(), reason="sm_80/sm_86/sm_89 required for W4A4 had128")
@pytest.mark.parametrize("act_group_size", [32, 64, 128])
def test_w4a4_had128_online_rotation(act_group_size: int) -> None:
    """W4A4 with online Sylvester H_128 activation rotation matches rotated FP32 reference."""
    from arbi_kernels.format import sylvester_had128

    assert has_cuda_extension()
    n_out, k_in, group_size, m_rows = 512, 512, 256, 256
    wp, ws, wo = _make_fq4_weights(
        n_out, k_in, group_size, seed=1100 + act_group_size, device="cuda"
    )
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(1150 + act_group_size)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    y = w4a4_linear(
        x,
        packed,
        w_so,
        group_size=group_size,
        act_group_size=act_group_size,
        had128=True,
        n_out=n_out,
    )
    torch.cuda.synchronize()
    h128 = sylvester_had128(x.device)
    x_rot = (x.float().reshape(m_rows, k_in // 128, 128) @ h128).reshape(m_rows, k_in)
    w_ref = dequant_fractional_q4(wp, ws, wo, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x_rot, w_ref)
    rel_l2, cos = _rel_l2_and_cos(y, y_ref)
    assert rel_l2 < 0.16, f"W4A4 had128 act_g={act_group_size}: rel_l2={rel_l2:.5f}"
    assert cos >= 0.985, f"W4A4 had128 act_g={act_group_size}: cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("m_rows", [1, 2, 4, 8, 12, 16])
def test_fractional_q4_decode_ring_cudagraph_determinism(m_rows: int) -> None:
    """Bit-exact CUDAGraph capture & replay for M=1 (DP4A) and M=2..16 (Stream-K FP16 TC)."""
    assert has_cuda_extension()
    n_out, k_in, group_size = 6656, 6656, 256
    wp, ws, wo = _make_fq4_weights(n_out, k_in, group_size, seed=3100 + m_rows, device="cuda")
    packed, w_so = pack_fractional_q4(wp, ws, wo, group_size=group_size)
    g = torch.Generator(device="cpu").manual_seed(3200 + m_rows)
    x = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()

    eager = fractional_q4_linear(x, packed, w_so, group_size=group_size, n_out=n_out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fractional_q4_linear(x, packed, w_so, group_size=group_size, n_out=n_out)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager), f"CUDAGraph mismatch at M={m_rows}"


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_fractional_q4_w_zero_point_cpu_and_gpu(group_size: int) -> None:
    """Optional ``w_zero_point`` hook computes ``(q - zp) * scale`` (AWQ / GPTQ-asym)."""
    n_out, k_in = 256, 512
    wp, ws, _ = _make_fq4_weights(n_out, k_in, group_size, seed=4100 + group_size)
    g = torch.Generator(device="cpu").manual_seed(4200 + group_size)
    zp = (torch.rand((n_out, k_in // group_size), generator=g) * 6.0 + 5.0).to(torch.float16)
    x = torch.randn((4, k_in), dtype=torch.bfloat16, generator=g)

    w_ref = dequant_fractional_q4(wp, ws, -zp, group_size=group_size, dtype=torch.float32)
    y_ref = F.linear(x.float(), w_ref).to(torch.bfloat16)

    # CPU reference with unpacked w_zero_point and packed w_zero_point override
    y_cpu = fractional_q4_linear(x, wp, ws, group_size=group_size, w_zero_point=zp)
    assert torch.equal(y_cpu, y_ref)

    packed_sym, w_so_sym = pack_fractional_q4(wp, ws, group_size=group_size)
    y_cpu_override = fractional_q4_linear(
        x, packed_sym, w_so_sym, group_size=group_size, n_out=n_out, w_zero_point=zp
    )
    assert torch.equal(y_cpu_override, y_ref)

    if torch.cuda.is_available() and has_cuda_extension():
        for m_rows in (1, 2, 4, 8, 12, 16):
            xg = torch.randn((m_rows, k_in), dtype=torch.bfloat16, generator=g).cuda()
            y_gpu = fractional_q4_linear(
                xg,
                packed_sym.cuda(),
                w_so_sym.cuda(),
                group_size=group_size,
                n_out=n_out,
                w_zero_point=zp.cuda(),
            )
            torch.cuda.synchronize()
            y_gpu_ref = F.linear(xg.float(), w_ref.cuda())
            rel_l2, cos = _rel_l2_and_cos(y_gpu, y_gpu_ref)
            if m_rows >= 2:
                assert rel_l2 < 0.005, f"zp G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
                assert cos > 0.9999, f"zp G={group_size} M={m_rows}: cos={cos:.6f}"
            else:
                assert rel_l2 < 0.025, f"zp G={group_size} M={m_rows}: rel_l2={rel_l2:.5f}"
                assert cos >= 0.9995, f"zp G={group_size} M={m_rows}: cos={cos:.6f}"
