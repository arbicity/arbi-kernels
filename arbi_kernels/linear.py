# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Dense linear forward dispatching to compiled CUDA engines with PyTorch fallback."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.format import (
    CODEBOOK_W20LLOYD_TB,
    dequant_w20lloyd_tb,
    resolve_codebook_id,
    sylvester_had128,
)
from arbi_kernels.hooks import DispatchHooks

#: Supported ARBI trellis rates for compiled CUDA dense kernels.
DENSE_FAST_RATES: frozenset[int] = frozenset({6, 7, 8, 9, 10})
#: Maximum token rows for the low-batch tensor-core decode walk.
DENSE_DECODE_MAX_ROWS = 64

_DECODE_CTR_POOL: dict[tuple[str, int], torch.Tensor] = {}
_PREFILL_SCRATCH_POOL: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _decode_ctr(device: torch.device, bands: int) -> torch.Tensor:
    key = (str(device), bands)
    buf = _DECODE_CTR_POOL.get(key)
    if buf is None:
        buf = torch.zeros((bands,), dtype=torch.int32, device=device)
        _DECODE_CTR_POOL[key] = buf
    return buf


def _prefill_scratch(device: torch.device, max_tiles: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a single per-device Stream-K scratch pair sized to ``2 * num_sms`` CTA slots."""
    del max_tiles
    key = str(device)
    entry = _PREFILL_SCRATCH_POOL.get(key)
    if entry is None:
        num_sms = (
            int(torch.cuda.get_device_properties(device).multi_processor_count)
            if device.type == "cuda"
            else 128
        )
        # Stream-K launches at most 2 * num_sms CTAs (128x128) or num_sms CTAs (256x128);
        # 2 * num_sms 128x128 slots (= num_sms 256x128 slots) is ~16 MiB on RTX 4090.
        slots = max(256, num_sms * 2)
        partials = torch.zeros((slots, 128 * 128), dtype=torch.float32, device=device)
        done = torch.zeros((slots,), dtype=torch.int32, device=device)
        entry = (partials, done)
        _PREFILL_SCRATCH_POOL[key] = entry
    return entry


def _prep_scale_stride(m_rows: int, group_size: int) -> int:
    if group_size == 128 and m_rows <= 16:
        return 16
    if group_size == 128 and m_rows <= 32:
        return 32
    return (m_rows + 3) & ~3


@torch.no_grad()
def prep_h128_int8(
    x: torch.Tensor,
    *,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Online Sylvester ``H_128`` rotation + dynamic symmetric INT8 activation quantization.

    Bit-exact with ``arbi-serve``'s Stream-K ``prep_group_int8`` runtime kernel.

    Returns ``(a_i8, a_scale)`` where:
    - ``a_i8`` has the same shape as ``x`` and dtype ``torch.int8`` (range ``[-127, 127]``).
    - ``a_scale`` has shape ``[K // group_size, s_stride]`` and dtype ``torch.float32``,
      formatted directly for ``torch.ops.arbi_kernels.dense_trellis_zerodrain``.
    """
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size must be 32, 64, or 128, got {group_size}")
    orig_shape = x.shape
    k_in = int(orig_shape[-1])
    if k_in % 128 != 0:
        raise ValueError(f"prep_h128_int8 requires K divisible by 128, got {k_in}")
    x_2d = x.reshape(-1, k_in)
    m_rows = int(x_2d.shape[0])

    ops = get_cuda_ops() if x.is_cuda else None
    if ops is not None and hasattr(ops, "prep_h128_int8"):
        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        a_i8, a_scale = ops.prep_h128_int8(x_bf16, int(group_size))
        return a_i8.reshape(*orig_shape), a_scale
    if ops is not None and hasattr(ops, "prep_group_int8"):
        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        s_stride = _prep_scale_stride(m_rows, group_size)
        a_i8 = torch.empty((m_rows, k_in), dtype=torch.int8, device=x.device)
        a_scale = torch.empty((k_in // group_size, s_stride), dtype=torch.float32, device=x.device)
        empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=x.device)
        ops.prep_group_int8(0, x_bf16, empty_bf16, empty_bf16, 0.0, a_i8, a_scale)
        return a_i8.reshape(*orig_shape), a_scale

    # Reference PyTorch implementation (CPU or uncompiled extension).
    s_stride = _prep_scale_stride(m_rows, group_size)
    if m_rows == 0:
        return (
            torch.empty(orig_shape, dtype=torch.int8, device=x.device),
            torch.zeros((k_in // group_size, s_stride), dtype=torch.float32, device=x.device),
        )
    h128 = sylvester_had128(x.device)
    x_f = x_2d.to(torch.bfloat16).float()
    x_rot = (x_f.reshape(m_rows, k_in // 128, 128) @ h128).reshape(
        m_rows, k_in // group_size, group_size
    )
    amax = x_rot.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax > 0.0, 127.0 / amax.clamp(min=1e-30), torch.zeros_like(amax))
    a_i8 = torch.round(x_rot * inv).clamp(-127.0, 127.0).to(torch.int8).reshape(*orig_shape)
    a_scale = torch.zeros((k_in // group_size, s_stride), dtype=torch.float32, device=x.device)
    a_scale[:, :m_rows] = (amax.squeeze(-1) * (1.0 / 127.0)).t()
    return a_i8, a_scale


@torch.no_grad()
def linear_forward(
    x: torch.Tensor,
    w_main: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    ordered: bool = False,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Dense linear forward (dispatches to CUDA engines when built, else reference fallback)."""
    cb_id = resolve_codebook_id(codebook)
    target_dtype = out_dtype or x.dtype
    r_bits = int(w_main.shape[-1]) // 16 if w_main.ndim == 3 and w_main.shape[-1] % 16 == 0 else 0
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m_rows, k_in = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_out = int(w_scale.shape[-1])

    ops = get_cuda_ops() if x.is_cuda and w_main.is_cuda and w_scale.is_cuda else None
    can_cuda = (
        ops is not None
        and cb_id == CODEBOOK_W20LLOYD_TB
        and r_bits in DENSE_FAST_RATES
        and su is None
        and sv is None
        and k_in % 128 == 0
        and n_out % 128 == 0
        and w_scale.dtype == torch.float16
        and x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
    )

    if can_cuda and 1 <= m_rows <= DENSE_DECODE_MAX_ROWS and hasattr(ops, "arbi_dense_decode"):
        if hooks is not None:
            hooks.record_dispatch("arbi_dense_decode")
            hooks.record_site("arbi_dense", f"trellis_r{r_bits}", "i8_tc")
        x_c = x_2d.contiguous()
        out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
        bands = n_out // 128
        ctr = _decode_ctr(x.device, bands)
        ops.arbi_dense_decode(
            x_c,
            w_main.contiguous(),
            w_scale.contiguous(),
            ctr,
            out,
            r_bits,
            cb_id,
            dual_had,
            1 if ordered else 0,
        )
        return out.reshape(*orig_shape[:-1], n_out)

    if (
        can_cuda
        and m_rows > DENSE_DECODE_MAX_ROWS
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and target_dtype in (torch.bfloat16, torch.float16)
        and (hasattr(ops, "prep_h128_int8") or hasattr(ops, "prep_group_int8"))
        and hasattr(ops, "dense_trellis_zerodrain")
    ):
        if hooks is not None:
            hooks.record_dispatch("arbi_dense_prefill")
            hooks.record_site("arbi_dense", f"trellis_r{r_bits}", "i8_streamk")
        a_i8, a_scale = prep_h128_int8(x_2d, group_size=128)
        partials, done = _prefill_scratch(x.device)
        # dense_trellis_zerodrain supports group scales past M=32 with BF16 output;
        # cast to target_dtype when FP16 output is requested.
        out = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device=x.device)
        ops.dense_trellis_zerodrain(
            a_i8,
            a_scale,
            w_main.contiguous(),
            w_scale.contiguous(),
            partials,
            done,
            out,
            r_bits,
            2,
            dual_had,
            cb_id,
        )
        if target_dtype != torch.bfloat16:
            out = out.to(target_dtype)
        return out.reshape(*orig_shape[:-1], n_out)

    # Verified PyTorch reference fallback (CPU, non-CUDA, or uncompiled extension)
    if hooks is not None:
        hooks.record_dispatch("reference_linear")
        hooks.record_site("arbi_dense", "exact", "f32_ref")
    if cb_id != CODEBOOK_W20LLOYD_TB:
        raise NotImplementedError(
            f"Reference linear currently implements codebook 3 (w20lloyd-tb), got {codebook!r}"
        )
    w = dequant_w20lloyd_tb(
        w_main,
        w_scale,
        dual_had=dual_had,
        unrotate=True,
        su=su,
        sv=sv,
        dtype=torch.float32,
    )
    return F.linear(x.float(), w).to(target_dtype)


_NVFP4_E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _nvfp4_dequant_ref(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Reference PyTorch NVFP4 dequantizer -> float32 [N, K]."""
    n_out, k_half = int(w_packed.shape[0]), int(w_packed.shape[1])
    k_in = k_half * 2
    lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=torch.float32, device=w_packed.device)
    lo = lut[(w_packed & 0x0F).long()]
    hi = lut[((w_packed >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(n_out, k_in // 16, 16)
    scale_fp8 = (
        w_scale[:n_out, : k_in // 16].view(torch.float8_e4m3fn)
        if w_scale.dtype == torch.uint8
        else w_scale[:n_out, : k_in // 16]
    )
    w = (vals * scale_fp8.to(torch.float32).unsqueeze(-1)).reshape(n_out, k_in)
    if w_global_scale is not None:
        gs = w_global_scale.to(torch.float32)
        if gs.numel() == 1:
            w = w * gs.reshape(())
        else:
            groups = int(gs.numel())
            w = (w.reshape(groups, n_out // groups, k_in) * gs.reshape(groups, 1, 1)).reshape(
                n_out, k_in
            )
    return w


@torch.no_grad()
def nvfp4_w4a16_dense_decode(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    norm_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """High-throughput NVFP4 W4A16 dense decode linear (`M = 1..16`, BF16/FP16).

    Dispatches to the compiled Blackwell (sm_120a) / Ada (sm_89) / Ampere (sm_80+)
    CUDA engine ``torch.ops.arbi_kernels.nvfp4_w4a16_dense_decode`` when available,
    falling back to an exact PyTorch FP32 reference on CPU or uncompiled builds.

    Args:
        x: Activations ``[..., K]`` in ``bfloat16`` or ``float16`` with flattened
            ``1 <= M <= 16`` and ``K % 128 == 0``.
        w_packed: Packed E2M1 weights ``[N, K // 2]`` (``uint8``, low nibble = even k),
            with ``N % 16 == 0``.
        w_scale: Row-major block-16 FP8 E4M3FN scales ``[N, K // 16]`` (or padded
            row-major ``[>=N, >=K // 16]`` with row stride divisible by 8) in
            ``float8_e4m3fn`` or ``uint8``.
        w_global_scale: Optional scalar or per-group ``float32`` global scale
            (``weight_scale_2``).
        bias: Optional ``[N]`` bias matching ``x.dtype``.
        alpha: Optional scalar output multiplier (default ``1.0``).
        norm_weight: Optional ``[K]`` RMSNorm weight fused into ``x`` staging
            (zero overhead when ``None``).
        rms_eps: Epsilon for fused RMSNorm when ``norm_weight`` is provided.
        hooks: Optional :class:`DispatchHooks` telemetry collector.
    """
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(f"nvfp4_w4a16_dense_decode: x must be >=2D, got {x.ndim}D")
    k_in = int(orig_shape[-1])
    x_2d = x.reshape(-1, k_in)
    m_rows = int(x_2d.shape[0])
    n_out = int(w_packed.shape[0])
    if not (1 <= m_rows <= 16):
        raise ValueError(f"nvfp4_w4a16_dense_decode: M must be in 1..16, got {m_rows}")
    if k_in <= 0 or k_in % 128 != 0:
        raise ValueError(f"nvfp4_w4a16_dense_decode: K must be divisible by 128, got {k_in}")
    if n_out <= 0 or n_out % 16 != 0:
        raise ValueError(f"nvfp4_w4a16_dense_decode: N must be divisible by 16, got {n_out}")
    if x_2d.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"nvfp4_w4a16_dense_decode: x must be bf16 or fp16, got {x_2d.dtype}")
    if norm_weight is not None and norm_weight.numel() != k_in:
        raise ValueError(
            f"nvfp4_w4a16_dense_decode: norm_weight numel {norm_weight.numel()} != K={k_in}"
        )

    ops = get_cuda_ops() if (x_2d.is_cuda and w_packed.is_cuda and w_scale.is_cuda) else None
    if ops is not None and hasattr(ops, "nvfp4_w4a16_dense_decode"):
        if hooks is not None:
            hooks.record_dispatch("nvfp4_w4a16_dense_decode")
            hooks.record_site("nvfp4_dense", "w4a16_decode", "f16_tc" if m_rows > 1 else "f16_gemv")
        ws = w_scale
        if ws.ndim != 2 or ws.stride(1) != 1 or (ws.stride(0) & 7) != 0:
            ws = ws[:n_out, : k_in // 16].contiguous()
        gs = w_global_scale.to(torch.float32).contiguous() if w_global_scale is not None else None
        b = bias.contiguous() if bias is not None else None
        nw = norm_weight.to(x_2d.dtype).contiguous() if norm_weight is not None else None
        out_2d = ops.nvfp4_w4a16_dense_decode(
            x_2d.contiguous(),
            w_packed.contiguous(),
            ws,
            gs,
            b,
            float(alpha),
            nw,
            float(rms_eps),
        )
        return out_2d.reshape(*orig_shape[:-1], n_out)

    if hooks is not None:
        hooks.record_dispatch("reference_nvfp4_w4a16_dense_decode")
        hooks.record_site("nvfp4_dense", "exact", "f32_ref")
    w_f32 = _nvfp4_dequant_ref(w_packed, w_scale, w_global_scale)
    x_f32 = x_2d.float()
    if norm_weight is not None:
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
        x_f32 = x_f32 * inv_rms * norm_weight.reshape(1, k_in).float()
    out_f32 = F.linear(x_f32, w_f32) * float(alpha)
    if bias is not None:
        out_f32 = out_f32 + bias.float()
    return out_f32.to(x.dtype).reshape(*orig_shape[:-1], n_out)


def _fp8_dequant_ref(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    block_n: int = 0,
    block_k: int = 0,
) -> torch.Tensor:
    """Reference PyTorch FP8 E4M3FN dequantizer -> float32 [N, K]."""
    w_e4m3 = w_fp8.view(torch.float8_e4m3fn) if w_fp8.dtype == torch.uint8 else w_fp8
    w_f32 = w_e4m3.to(torch.float32)
    sc = w_scale.to(torch.float32)
    if block_n > 0 and block_k > 0:
        n_out, k_in = int(w_f32.shape[0]), int(w_f32.shape[1])
        sc_exp = sc.repeat_interleave(block_n, dim=0)[:n_out]
        sc_exp = sc_exp.repeat_interleave(block_k, dim=1)[:, :k_in]
        return w_f32 * sc_exp
    if sc.numel() == 1:
        return w_f32 * sc.reshape(())
    return w_f32 * sc.reshape(-1, 1)


@torch.no_grad()
def fp8_w8a16_dense_decode(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    block_size: tuple[int, int] | None = None,
    alpha: float = 1.0,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """High-throughput FP8 E4M3FN W8A16 dense decode linear (``M = 1..16``, BF16/FP16).

    Dispatches to the compiled Blackwell (sm_120a) / Ada (sm_89) / Ampere (sm_80+)
    CUDA engine ``torch.ops.arbi_kernels.fp8_w8a16_dense_decode`` when available,
    falling back to an exact PyTorch FP32 reference on CPU or uncompiled builds.

    Args:
        x: Activations ``[..., K]`` in ``bfloat16`` or ``float16`` with flattened
            ``1 <= M <= 16`` and ``K % 128 == 0``.
        w_fp8: Row-major FP8 E4M3FN weights ``[N, K]`` (``float8_e4m3fn`` or ``uint8``)
            with ``N % 16 == 0``.
        w_scale: FP32 (or castable) scale tensor: scalar (per-tensor), ``[N]`` / ``[N, 1]``
            (per-channel), or 2D ``[ceil(N / block_n), ceil(K / block_k)]`` (block-wise,
            requires ``block_size=(block_n, block_k)`` with ``block_k % 128 == 0``).
        bias: Optional ``[N]`` bias matching ``x.dtype``.
        block_size: Optional ``(block_n, block_k)`` for block-wise FP8 scales.
        alpha: Optional scalar output multiplier (default ``1.0``).
        hooks: Optional :class:`DispatchHooks` telemetry collector.
    """
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(f"fp8_w8a16_dense_decode: x must be >=2D, got {x.ndim}D")
    k_in = int(orig_shape[-1])
    x_2d = x.reshape(-1, k_in)
    m_rows = int(x_2d.shape[0])
    n_out = int(w_fp8.shape[0])
    if not (1 <= m_rows <= 16):
        raise ValueError(f"fp8_w8a16_dense_decode: M must be in 1..16, got {m_rows}")
    if k_in <= 0 or k_in % 128 != 0:
        raise ValueError(f"fp8_w8a16_dense_decode: K must be divisible by 128, got {k_in}")
    if n_out <= 0 or n_out % 16 != 0:
        raise ValueError(f"fp8_w8a16_dense_decode: N must be divisible by 16, got {n_out}")
    if x_2d.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"fp8_w8a16_dense_decode: x must be bf16 or fp16, got {x_2d.dtype}")

    block_n, block_k = (0, 0) if block_size is None else (int(block_size[0]), int(block_size[1]))
    if (block_n > 0) != (block_k > 0):
        raise ValueError(f"fp8_w8a16_dense_decode: invalid block_size={block_size}")
    if block_k > 0 and block_k % 128 != 0:
        raise ValueError(f"fp8_w8a16_dense_decode: block_k must be divisible by 128, got {block_k}")

    ops = get_cuda_ops() if (x_2d.is_cuda and w_fp8.is_cuda and w_scale.is_cuda) else None
    if ops is not None and hasattr(ops, "fp8_w8a16_dense_decode"):
        if hooks is not None:
            hooks.record_dispatch("fp8_w8a16_dense_decode")
            hooks.record_site("fp8_dense", "w8a16_decode", "f16_tc" if m_rows > 1 else "f16_gemv")
        ws = w_scale.to(torch.float32).contiguous()
        b = bias.contiguous() if bias is not None else None
        out_2d = ops.fp8_w8a16_dense_decode(
            x_2d.contiguous(),
            w_fp8.contiguous(),
            ws,
            b,
            block_n,
            block_k,
            float(alpha),
        )
        return out_2d.reshape(*orig_shape[:-1], n_out)

    if hooks is not None:
        hooks.record_dispatch("reference_fp8_w8a16_dense_decode")
        hooks.record_site("fp8_dense", "exact", "f32_ref")
    w_f32 = _fp8_dequant_ref(w_fp8, w_scale, block_n, block_k)
    out_f32 = F.linear(x_2d.float(), w_f32) * float(alpha)
    if bias is not None:
        out_f32 = out_f32 + bias.float()
    return out_f32.to(x.dtype).reshape(*orig_shape[:-1], n_out)
