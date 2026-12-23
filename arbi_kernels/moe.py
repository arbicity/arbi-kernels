# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Routed MoE forward dispatching to compiled CUDA MoE engines with PyTorch fallback."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.format import (
    CODEBOOK_W20LLOYD_TB,
    dequant_w20lloyd_tb,
    resolve_codebook_id,
)
from arbi_kernels.hooks import DispatchHooks

#: Supported ARBI trellis rates for compiled CUDA MoE kernels.
MOE_FAST_RATES: frozenset[int] = frozenset({6, 7, 8, 9, 10})
#: Codebook id in ``arbi_moe_prefill`` for ``w20lloyd-tb`` (``EXL3_I8_CB_ARBI_W20TB``).
MOE_PREFILL_W20TB_CB = 40

MOE_DECODE_MAX_ROWS = 32
_DECODE_MAX_SLOTS = 512
_DECODE_GROUP_COLS = 256
_DECODE_PART_ROWS = 2

_PREFILL_CLASSES: tuple[tuple[int, int], ...] = ((16, 16), (32, 32), (64, 64), (128, 1 << 30))
_PREFILL_TILE_SHAPES: dict[int, int] = {16: 98, 32: 94, 64: 85, 128: 111}
_PREFILL_WALK_PLANNED = -1

_DECODE_SCRATCH_POOL: dict[tuple[str, int, int, int], dict[str, torch.Tensor]] = {}
_ONES_SUH_POOL: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PTR_TABLE_CACHE_MAX = 2048
_PTR_TABLE_CACHE: OrderedDict[
    tuple[int, tuple[int, ...], tuple[int, ...], int, str, int], torch.Tensor
] = OrderedDict()


def _ptr_table(tensor: torch.Tensor, *, byte_offset: int = 0) -> torch.Tensor:
    """Build (and LRU-cache) an int64 device pointer table for stacked ``[E, ...]`` tensors."""
    key = (
        int(tensor.data_ptr()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        int(tensor.element_size()),
        str(tensor.device),
        int(byte_offset),
    )
    cached = _PTR_TABLE_CACHE.get(key)
    if cached is not None:
        _PTR_TABLE_CACHE.move_to_end(key)
        return cached
    n_exp = int(tensor.shape[0])
    base = int(tensor.data_ptr()) + int(byte_offset)
    stride_bytes = int(tensor.stride(0)) * int(tensor.element_size())
    idx = torch.arange(n_exp, dtype=torch.int64, device=tensor.device)
    ptrs = (base + idx * stride_bytes).contiguous()
    _PTR_TABLE_CACHE[key] = ptrs
    if len(_PTR_TABLE_CACHE) > _PTR_TABLE_CACHE_MAX:
        _PTR_TABLE_CACHE.popitem(last=False)
    return ptrs


def _gate_up_ptr_tables(
    gate_up_main: torch.Tensor, gate_up_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(g_main_ptrs, g_scale_ptrs, u_main_ptrs, u_scale_ptrs)`` without copying."""
    half_nt = int(gate_up_main.shape[1]) // 2
    half_n = int(gate_up_scale.shape[1]) // 2
    up_main_off = half_nt * int(gate_up_main.stride(1)) * int(gate_up_main.element_size())
    up_scale_off = half_n * int(gate_up_scale.stride(1)) * int(gate_up_scale.element_size())
    return (
        _ptr_table(gate_up_main),
        _ptr_table(gate_up_scale),
        _ptr_table(gate_up_main, byte_offset=up_main_off),
        _ptr_table(gate_up_scale, byte_offset=up_scale_off),
    )


def _ones_suh_ptrs(device: torch.device, k_dim: int, n_experts: int) -> torch.Tensor:
    key = (str(device), k_dim, n_experts)
    entry = _ONES_SUH_POOL.get(key)
    if entry is not None:
        return entry[1]
    ones = torch.ones((k_dim,), dtype=torch.float16, device=device)
    ptrs = torch.full((n_experts,), int(ones.data_ptr()), dtype=torch.int64, device=device)
    _ONES_SUH_POOL[key] = (ones, ptrs)
    return ptrs


def _decode_scratch(
    device: torch.device, slots_cap: int, n_mid: int, n_out: int
) -> dict[str, torch.Tensor]:
    key = (str(device), slots_cap, n_mid, n_out)
    sc = _DECODE_SCRATCH_POOL.get(key)
    if sc is not None:
        return sc
    cg_a = (n_mid + _DECODE_GROUP_COLS - 1) // _DECODE_GROUP_COLS
    cg_b = (n_out + _DECODE_GROUP_COLS - 1) // _DECODE_GROUP_COLS
    ctr_len = slots_cap * (cg_a + cg_b) + 3 + slots_cap
    sc = {
        "part_a": torch.empty(
            (2, _DECODE_PART_ROWS, slots_cap, n_mid), dtype=torch.float32, device=device
        ),
        "act32": torch.empty((slots_cap, n_mid), dtype=torch.float32, device=device),
        "peak": torch.empty((slots_cap, n_mid // 128), dtype=torch.float32, device=device),
        "part_b": torch.empty(
            (_DECODE_PART_ROWS, slots_cap, n_out), dtype=torch.float32, device=device
        ),
        "ctr": torch.zeros((ctr_len,), dtype=torch.int32, device=device),
    }
    _DECODE_SCRATCH_POOL[key] = sc
    return sc


def _prefill_mt_max(slots: int, n_experts: int, tile: int) -> int:
    return min(slots, n_experts + (slots // tile))


def _prefill_layout_rows(slots: int, n_experts: int) -> int:
    if slots <= 0:
        return 0
    return sum(t * _prefill_mt_max(slots, n_experts, t) for t, _ in _PREFILL_CLASSES)


@torch.no_grad()
def moe_forward(
    x: torch.Tensor,
    gate_up_main: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_main: torch.Tensor,
    down_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    activation: str = "silu",
    shared: torch.Tensor | None = None,
    hooks: DispatchHooks | None = None,
) -> torch.Tensor:
    """Routed MoE forward (dispatches to CUDA MoE engines when built, else reference fallback)."""
    if activation not in ("silu", "gelu"):
        raise ValueError(f"Unsupported activation={activation!r}; expected 'silu' or 'gelu'")
    cb_id = resolve_codebook_id(codebook)

    m_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[1])
    slots = m_tokens * top_k
    n_exp = int(gate_up_main.shape[0])
    inter = int(gate_up_scale.shape[1]) // 2
    n_out = int(down_scale.shape[1])
    r_gu = int(gate_up_main.shape[-1]) // 16 if gate_up_main.shape[-1] % 16 == 0 else 0
    r_dn = int(down_main.shape[-1]) // 16 if down_main.shape[-1] % 16 == 0 else 0
    act_id = 0 if activation == "silu" else 1

    ops = get_cuda_ops() if x.is_cuda and gate_up_main.is_cuda and down_main.is_cuda else None
    can_cuda = (
        ops is not None
        and cb_id == CODEBOOK_W20LLOYD_TB
        and r_gu in MOE_FAST_RATES
        and r_dn in MOE_FAST_RATES
        and hidden % 128 == 0
        and inter % 128 == 0
        and n_out % 128 == 0
        and gate_up_scale.dtype == torch.float16
        and down_scale.dtype == torch.float16
        and x.dtype in (torch.bfloat16, torch.float16)
    )

    # Engine 3: arbi_moe_decode (cooperative decode for M <= 32, slots <= 512)
    if (
        can_cuda
        and 1 <= m_tokens <= MOE_DECODE_MAX_ROWS
        and slots <= _DECODE_MAX_SLOTS
        and hasattr(ops, "arbi_moe_decode")
    ):
        if hooks is not None:
            hooks.record_dispatch("arbi_moe_decode")
            hooks.record_site("arbi_moe", f"trellis_r{r_gu}_r{r_dn}", "fp16_coop2")
        gu_m = (
            gate_up_main
            if (n_exp == 0 or gate_up_main[0].is_contiguous())
            else gate_up_main.contiguous()
        )
        gu_s = (
            gate_up_scale
            if (n_exp == 0 or gate_up_scale[0].is_contiguous())
            else gate_up_scale.contiguous()
        )
        g_w, g_s, u_w, u_s = _gate_up_ptr_tables(gu_m, gu_s)
        d_main = down_main.contiguous()
        d_scale = down_scale.contiguous()
        x_in = x if (x.is_contiguous() and x.stride(0) % 4 == 0) else x.contiguous()
        sel = topk_ids.reshape(m_tokens, top_k).to(torch.int64).contiguous()
        rw = topk_weights.reshape(m_tokens, top_k)
        if rw.dtype not in (torch.bfloat16, torch.float16):
            rw = rw.to(x.dtype)
        rw = rw.contiguous()
        slots_cap = min(_DECODE_MAX_SLOTS, max(slots, MOE_DECODE_MAX_ROWS * top_k))
        sc = _decode_scratch(x.device, slots_cap, inter, n_out)
        out_f32 = torch.empty((m_tokens, n_out), dtype=torch.float32, device=x.device)
        sh_arg = (
            shared
            if (
                shared is not None
                and shared.dtype in (torch.float32, torch.float16)
                and shared.is_contiguous()
            )
            else None
        )
        ops.arbi_moe_decode(
            x_in,
            sel,
            rw,
            -1,
            -1,
            hidden,
            g_w,
            g_s,
            u_w,
            u_s,
            _ptr_table(d_main),
            _ptr_table(d_scale),
            r_gu,
            r_gu,
            r_dn,
            cb_id,
            dual_had,
            act_id,
            True,
            sc["part_a"],
            sc["act32"],
            sc["peak"],
            sc["part_b"],
            sc["ctr"],
            out_f32,
            sh_arg,
            None,
            True,
            0,
            0,
            0.0,
            0.0,
            0,
            0,
        )
        if shared is not None and sh_arg is None:
            out_f32 = out_f32 + shared.float()
        return out_f32.to(x.dtype)

    # Engine 4: arbi_moe_prefill (grouped INT8 prefill for M > 32, dual_had=True)
    if (
        can_cuda
        and m_tokens > MOE_DECODE_MAX_ROWS
        and dual_had
        and hidden <= 8192
        and inter <= 8192
        and hasattr(ops, "arbi_moe_prefill")
        and hasattr(ops, "moe_layout")
    ):
        if hooks is not None:
            hooks.record_dispatch("arbi_moe_prefill")
            hooks.record_site("arbi_moe", f"trellis_r{r_gu}_r{r_dn}", "i8_grouped")
        gu_m = (
            gate_up_main
            if (n_exp == 0 or gate_up_main[0].is_contiguous())
            else gate_up_main.contiguous()
        )
        gu_s = (
            gate_up_scale
            if (n_exp == 0 or gate_up_scale[0].is_contiguous())
            else gate_up_scale.contiguous()
        )
        g_w, g_s, u_w, u_s = _gate_up_ptr_tables(gu_m, gu_s)
        d_main = down_main.contiguous()
        d_scale = down_scale.contiguous()
        dev = x.device
        p_max = _prefill_layout_rows(slots, n_exp)
        idx = topk_ids.reshape(m_tokens, top_k).to(torch.int64).contiguous()
        tiles = [t for t, _ in _PREFILL_CLASSES]
        caps = [_prefill_mt_max(slots, n_exp, t) for t in tiles]
        tile_expert = torch.empty(sum(caps), dtype=torch.int32, device=dev)
        tile_row0 = torch.empty_like(tile_expert)
        slot_pos = torch.empty(slots, dtype=torch.int32, device=dev)
        ops.moe_layout(
            idx,
            n_exp,
            tiles,
            [m for _, m in _PREFILL_CLASSES],
            caps,
            tile_expert,
            tile_row0,
            slot_pos,
            True,
        )
        tables = []
        off = 0
        for t, cap in zip(tiles, caps, strict=True):
            tables.append((t, tile_expert[off : off + cap], tile_row0[off : off + cap]))
            off += cap

        d_w, d_s = _ptr_table(d_main), _ptr_table(d_scale)
        suh_dn = _ones_suh_ptrs(dev, inter, n_exp)

        a_in = torch.empty(p_max * hidden, dtype=torch.int8, device=dev)
        s_in = torch.empty((hidden // 128, p_max), dtype=torch.float32, device=dev)
        row_range = torch.empty(p_max, dtype=torch.float32, device=dev)
        ops.moe_prep_in(x.contiguous(), idx, slot_pos, [], [a_in], [s_in], row_range, False, True)

        mid_g = torch.empty((p_max, inter), dtype=torch.float16, device=dev)
        mid_u = torch.empty((p_max, inter), dtype=torch.float16, device=dev)
        for t, te, tr in tables:
            ops.arbi_moe_prefill(
                [a_in, a_in],
                [s_in, s_in],
                [mid_g, mid_u],
                [g_w, u_w],
                [g_s, u_s],
                te,
                tr,
                t,
                p_max,
                hidden,
                inter,
                r_gu,
                MOE_PREFILL_W20TB_CB,
                1.0,
                _PREFILL_TILE_SHAPES[t],
                inter // 16,
                False,
                _PREFILL_WALK_PLANNED,
            )
        del a_in, s_in

        a_dn = torch.empty(p_max * inter, dtype=torch.int8, device=dev)
        s_dn = torch.empty((inter // 128, p_max), dtype=torch.float32, device=dev)
        dn_range = torch.empty(p_max, dtype=torch.float32, device=dev)
        w_in = topk_weights.reshape(m_tokens, top_k)
        if w_in.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            w_in = w_in.to(torch.float32)
        ops.moe_prep_dn(
            mid_g,
            mid_u,
            idx,
            w_in.contiguous(),
            slot_pos,
            suh_dn,
            a_dn,
            s_dn,
            row_range,
            dn_range,
            False,
            act_id,
            0.0,
            0.0,
            True,
        )
        del mid_g, mid_u, row_range

        y = torch.empty((p_max, n_out), dtype=torch.float16, device=dev)
        for t, te, tr in tables:
            ops.arbi_moe_prefill(
                [a_dn],
                [s_dn],
                [y],
                [d_w],
                [d_s],
                te,
                tr,
                t,
                p_max,
                inter,
                n_out,
                r_dn,
                MOE_PREFILL_W20TB_CB,
                1.0,
                _PREFILL_TILE_SHAPES[t],
                n_out // 16,
                False,
                _PREFILL_WALK_PLANNED,
            )
        out = torch.empty((m_tokens, n_out), dtype=x.dtype, device=dev)
        sh_c = None if shared is None else shared.to(x.dtype).contiguous()
        ops.moe_combine(y, slot_pos, dn_range, out, sh_c)
        return out

    # Verified PyTorch reference fallback (CPU, non-CUDA, or uncompiled extension)
    if hooks is not None:
        hooks.record_dispatch("reference_moe")
        hooks.record_site("arbi_moe", "exact", "f32_ref")
    if cb_id != CODEBOOK_W20LLOYD_TB:
        raise NotImplementedError(
            f"Reference MoE currently implements codebook 3 (w20lloyd-tb), got {codebook!r}"
        )

    w_gu = dequant_w20lloyd_tb(gate_up_main, gate_up_scale, dual_had=dual_had, dtype=torch.float32)
    w_dn = dequant_w20lloyd_tb(down_main, down_scale, dual_had=dual_had, dtype=torch.float32)

    act_fn = F.silu if activation == "silu" else F.gelu
    x_f = x.float()
    out = torch.zeros((m_tokens, n_out), dtype=torch.float32, device=x.device)
    for t in range(m_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            w_tok = float(topk_weights[t, k_idx].item())
            gu = F.linear(x_f[t : t + 1], w_gu[e])
            mid = act_fn(gu[:, :inter]) * gu[:, inter:]
            out[t] += w_tok * F.linear(mid, w_dn[e]).squeeze(0)
    if shared is not None:
        out = out + shared.float()
    return out.to(x.dtype)


_NVFP4_MOE_WS_POOL: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_NVFP4_MOE_BUF_POOL: dict[tuple[str, int, int, int, int, int, int], dict[str, torch.Tensor]] = {}
_NVFP4_IMMA_BUF_POOL: dict[tuple[str, int, int, int, int, int, int], dict[str, torch.Tensor]] = {}


def _nvfp4_imma_buffers(
    device: torch.device,
    m_tokens: int,
    slots: int,
    hidden: int,
    inter: int,
    n_exp: int,
    tile_m: int,
) -> dict[str, torch.Tensor]:
    key = (str(device), m_tokens, slots, hidden, inter, n_exp, tile_m)
    buf = _NVFP4_IMMA_BUF_POOL.get(key)
    if buf is not None:
        return buf
    if len(_NVFP4_IMMA_BUF_POOL) >= 8:
        _NVFP4_IMMA_BUF_POOL.clear()
    max_tiles = max(1, min(slots, n_exp + slots // tile_m))
    buf = {
        "expert_offsets": torch.empty((n_exp + 1,), dtype=torch.int32, device=device),
        "slot_pos": torch.empty((slots,), dtype=torch.int32, device=device),
        "sorted_tok": torch.empty((slots,), dtype=torch.int32, device=device),
        "sorted_w": torch.empty((slots,), dtype=torch.float32, device=device),
        "tile_expert": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "tile_m_start": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "tile_m_end": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "total_m_tiles": torch.empty((1,), dtype=torch.int32, device=device),
        "a1_i8": torch.empty((m_tokens, hidden), dtype=torch.int8, device=device),
        "a1_scale": torch.empty((m_tokens, hidden // 64), dtype=torch.float32, device=device),
        "a2_i8": torch.empty((slots, inter), dtype=torch.int8, device=device),
        "a2_scale": torch.empty((slots, inter // 64), dtype=torch.float32, device=device),
    }
    _NVFP4_IMMA_BUF_POOL[key] = buf
    return buf


def _nvfp4_moe_prefill_imma(
    ops,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_code: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gs: torch.Tensor | None,
    w2_code: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gs: torch.Tensor | None,
    *,
    shared: torch.Tensor | None,
    softcap: tuple[float, float] | None,
    tile_m: int | None,
) -> torch.Tensor:
    """Pre-Blackwell (sm_80/sm_86/sm_89/sm_90) full-rate IMMA NVFP4 MoE prefill."""
    m_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[-1])
    n_exp = int(w13_code.shape[0])
    inter = int(w2_code.shape[2]) * 2
    slots = m_tokens * top_k
    dev = x.device

    avg_m = slots / max(1, n_exp)
    if tile_m is None:
        tm = 32 if avg_m <= 32.0 else 64
    else:
        tm = 32 if int(tile_m) <= 32 else 64

    buf = _nvfp4_imma_buffers(dev, m_tokens, slots, hidden, inter, n_exp, tm)
    expert_offsets = buf["expert_offsets"]
    slot_pos = buf["slot_pos"]
    sorted_tok = buf["sorted_tok"]
    sorted_w = buf["sorted_w"]
    ops.nvfp4_moe_route_sort(
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        n_exp,
        expert_offsets,
        slot_pos,
        sorted_tok,
        sorted_w,
    )
    ops.nvfp4_imma_build_tiles(
        expert_offsets,
        tm,
        buf["tile_expert"],
        buf["tile_m_start"],
        buf["tile_m_end"],
        buf["total_m_tiles"],
    )
    ops.nvfp4_imma_quant_rows(x.contiguous(), buf["a1_i8"], buf["a1_scale"])

    p0 = float(softcap[0]) if softcap is not None else 0.0
    p1 = float(softcap[1]) if softcap is not None else 0.0
    ops.nvfp4_imma_moe_gemm(
        buf["a1_i8"],
        buf["a1_scale"],
        w13_code.contiguous(),
        w13_scale.view(torch.uint8).contiguous(),
        None if w13_gs is None else w13_gs.to(torch.float32).contiguous(),
        buf["tile_expert"],
        buf["tile_m_start"],
        buf["tile_m_end"],
        buf["total_m_tiles"],
        sorted_tok,
        sorted_w,
        buf["a2_i8"],
        buf["a2_scale"],
        tm,
        7,
        True,
        p0,
        p1,
    )

    out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    if out_dtype == torch.bfloat16:
        out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)
        if shared is not None:
            out.copy_(shared.to(torch.bfloat16))
        else:
            out.zero_()
        ops.nvfp4_imma_moe_gemm(
            buf["a2_i8"],
            buf["a2_scale"],
            w2_code.contiguous(),
            w2_scale.view(torch.uint8).contiguous(),
            None if w2_gs is None else w2_gs.to(torch.float32).contiguous(),
            buf["tile_expert"],
            buf["tile_m_start"],
            buf["tile_m_end"],
            buf["total_m_tiles"],
            sorted_tok,
            sorted_w,
            out,
            None,
            tm,
            2,
            False,
            0.0,
            0.0,
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    y_bf16 = torch.empty((slots, hidden), dtype=torch.bfloat16, device=dev)
    ops.nvfp4_imma_moe_gemm(
        buf["a2_i8"],
        buf["a2_scale"],
        w2_code.contiguous(),
        w2_scale.view(torch.uint8).contiguous(),
        None if w2_gs is None else w2_gs.to(torch.float32).contiguous(),
        buf["tile_expert"],
        buf["tile_m_start"],
        buf["tile_m_end"],
        buf["total_m_tiles"],
        sorted_tok,
        sorted_w,
        y_bf16,
        None,
        tm,
        0,
        False,
        0.0,
        0.0,
    )
    out = torch.empty((m_tokens, hidden), dtype=out_dtype, device=dev)
    sh_c = None if shared is None else shared.to(out_dtype).contiguous()
    ops.nvfp4_moe_combine(y_bf16, slot_pos, topk_weights.contiguous(), sh_c, out)
    return out if out.dtype == x.dtype else out.to(x.dtype)


def _nvfp4_moe_workspace(
    device: torch.device, grid_ctas: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), grid_ctas)
    ws = _NVFP4_MOE_WS_POOL.get(key)
    if ws is not None:
        return ws
    partial_acc = torch.empty((2 * grid_ctas, 128 * 256), dtype=torch.float32, device=device)
    tree_counters = torch.zeros((16 * grid_ctas,), dtype=torch.int32, device=device)
    tree_slots = torch.zeros((4 * grid_ctas,), dtype=torch.int32, device=device)
    ws = (partial_acc, tree_counters, tree_slots)
    _NVFP4_MOE_WS_POOL[key] = ws
    return ws


def _nvfp4_moe_buffers(
    device: torch.device,
    m_tokens: int,
    slots: int,
    hidden: int,
    inter: int,
    n_exp: int,
    terms: int,
) -> dict[str, torch.Tensor]:
    key = (str(device), m_tokens, slots, hidden, inter, n_exp, terms)
    buf = _NVFP4_MOE_BUF_POOL.get(key)
    if buf is not None:
        return buf
    if len(_NVFP4_MOE_BUF_POOL) >= 8:
        _NVFP4_MOE_BUF_POOL.clear()
    a1_c_sh = (2, slots, hidden // 2) if terms == 2 else (slots, hidden // 2)
    a1_s_sh = (2, slots, hidden // 16) if terms == 2 else (slots, hidden // 16)
    a1_tc_sh = (2, m_tokens, hidden // 2) if terms == 2 else (m_tokens, hidden // 2)
    a1_ts_sh = (2, m_tokens, hidden // 16) if terms == 2 else (m_tokens, hidden // 16)
    a2_c_sh = (2, slots, inter // 2) if terms == 2 else (slots, inter // 2)
    a2_s_sh = (2, slots, inter // 16) if terms == 2 else (slots, inter // 16)
    buf = {
        "expert_offsets": torch.empty((n_exp + 1,), dtype=torch.int32, device=device),
        "slot_pos": torch.empty((slots,), dtype=torch.int32, device=device),
        "sorted_tok": torch.empty((slots,), dtype=torch.int32, device=device),
        "sorted_w": torch.empty((slots,), dtype=torch.float32, device=device),
        "a1_code": torch.empty(a1_c_sh, dtype=torch.uint8, device=device),
        "a1_scale": torch.empty(a1_s_sh, dtype=torch.uint8, device=device),
        "a1_gs": torch.empty((slots,), dtype=torch.float32, device=device),
        "a1_tok_code": torch.empty(a1_tc_sh, dtype=torch.uint8, device=device),
        "a1_tok_scale": torch.empty(a1_ts_sh, dtype=torch.uint8, device=device),
        "a1_tok_gs": torch.empty((m_tokens,), dtype=torch.float32, device=device),
        "mid": torch.empty((slots, inter), dtype=torch.bfloat16, device=device),
        "a2_code": torch.empty(a2_c_sh, dtype=torch.uint8, device=device),
        "a2_scale": torch.empty(a2_s_sh, dtype=torch.uint8, device=device),
        "a2_gs": torch.empty((slots,), dtype=torch.float32, device=device),
    }
    _NVFP4_MOE_BUF_POOL[key] = buf
    return buf


def _nvfp4_select_tile_m(slots: int, n_exp: int, terms: int = 1) -> int:
    avg_m = slots / max(1, n_exp)
    if avg_m <= 32.0:
        return 32
    if terms == 2:
        return 64 if avg_m < 96.0 else 128
    return 64 if avg_m <= 144.0 else 128


@torch.no_grad()
def nvfp4_moe_prefill(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_code: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gs: torch.Tensor | None,
    w2_code: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gs: torch.Tensor | None,
    *,
    terms: int = 2,
    search: bool = True,
    shared: torch.Tensor | None = None,
    softcap: tuple[float, float] | None = None,
    tile_m: int | None = None,
) -> torch.Tensor:
    """Blackwell sm_120+ 3D-TMA WarpSpec NVFP4 gated MoE prefill.

    Defaults to ``terms=2`` (2-term residual E2M1 activation quantization, ~8-bit
    activation precision with single weight load per K-tile). Set ``terms=1`` for
    single-term W4A4 opt-in.
    """
    if terms not in (1, 2):
        raise ValueError(f"nvfp4_moe_prefill: terms must be 1 or 2, got {terms}")
    ops = get_cuda_ops()
    if ops is None or not (hasattr(ops, "nvfp4_moe_gemm") or hasattr(ops, "nvfp4_imma_moe_gemm")):
        raise RuntimeError("nvfp4_moe_prefill requires the compiled arbi_kernels CUDA extension")

    m_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[-1])
    n_exp = int(w13_code.shape[0])
    inter = int(w2_code.shape[2]) * 2
    slots = m_tokens * top_k
    dev = x.device
    if m_tokens == 0 or slots == 0:
        out = torch.zeros((m_tokens, hidden), dtype=x.dtype, device=dev)
        return out if shared is None else out.copy_(shared)

    props = torch.cuda.get_device_properties(dev)
    sm_count = int(props.multi_processor_count)
    is_sm120 = int(props.major) >= 12
    if not is_sm120 and hasattr(ops, "nvfp4_imma_moe_gemm"):
        return _nvfp4_moe_prefill_imma(
            ops,
            x,
            topk_weights,
            topk_ids,
            w13_code,
            w13_scale,
            w13_gs,
            w2_code,
            w2_scale,
            w2_gs,
            shared=shared,
            softcap=softcap,
            tile_m=tile_m,
        )

    buf = _nvfp4_moe_buffers(dev, m_tokens, slots, hidden, inter, n_exp, int(terms))
    expert_offsets = buf["expert_offsets"]
    slot_pos = buf["slot_pos"]
    sorted_tok = buf["sorted_tok"]
    sorted_w = buf["sorted_w"]
    ops.nvfp4_moe_route_sort(
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        n_exp,
        expert_offsets,
        slot_pos,
        sorted_tok,
        sorted_w,
    )

    tm = _nvfp4_select_tile_m(slots, n_exp, int(terms)) if tile_m is None else int(tile_m)
    use_gather_a = (
        is_sm120
        and top_k > 1
        and (hidden % 256 == 0)
        and tm in (32, 64, 128)
        and ((slots + tm - 1) // tm) * ((2 * inter + 255) // 256) >= sm_count
    )

    if use_gather_a:
        a1_code = buf["a1_tok_code"]
        a1_scale = buf["a1_tok_scale"]
        a1_gs = buf["a1_tok_gs"]
        ops.nvfp4_quant_rows(
            x.contiguous(), None, a1_code, a1_scale, a1_gs, bool(search), int(terms)
        )
    else:
        a1_code = buf["a1_code"]
        a1_scale = buf["a1_scale"]
        a1_gs = buf["a1_gs"]
        ops.nvfp4_quant_scatter(
            x.contiguous(), slot_pos, top_k, a1_code, a1_scale, a1_gs, bool(search), int(terms)
        )

    partial_acc, tree_counters, tree_slots = _nvfp4_moe_workspace(dev, sm_count)

    mid = buf["mid"]
    if softcap is not None:
        ep1, p0, p1 = 3, float(softcap[0]), float(softcap[1])
    else:
        ep1, p0, p1 = 1, 0.0, 0.0

    ops.nvfp4_moe_gemm(
        a1_code,
        a1_scale,
        a1_gs,
        w13_code.contiguous(),
        w13_scale.view(torch.uint8).contiguous(),
        None if w13_gs is None else w13_gs.to(torch.float32).contiguous(),
        expert_offsets,
        sorted_tok,
        sorted_w,
        mid,
        partial_acc,
        tree_counters,
        tree_slots,
        tm,
        256,
        128,
        sm_count,
        ep1,
        0,
        p0,
        p1,
        None,
        int(terms),
    )

    a2_code = buf["a2_code"]
    a2_scale = buf["a2_scale"]
    a2_gs = buf["a2_gs"]
    ops.nvfp4_quant_rows(mid, expert_offsets, a2_code, a2_scale, a2_gs, bool(search), int(terms))

    out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    if out_dtype == torch.bfloat16:
        out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=dev)
        if shared is not None:
            out.copy_(shared.to(torch.bfloat16))
        else:
            out.zero_()
        ops.nvfp4_moe_gemm(
            a2_code,
            a2_scale,
            a2_gs,
            w2_code.contiguous(),
            w2_scale.view(torch.uint8).contiguous(),
            None if w2_gs is None else w2_gs.to(torch.float32).contiguous(),
            expert_offsets,
            sorted_tok,
            sorted_w,
            out,
            partial_acc,
            tree_counters,
            tree_slots,
            tm,
            256,
            128,
            sm_count,
            2,
            0,
            0.0,
            0.0,
            None,
            int(terms),
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    y_bf16 = torch.empty((slots, hidden), dtype=torch.bfloat16, device=dev)
    ops.nvfp4_moe_gemm(
        a2_code,
        a2_scale,
        a2_gs,
        w2_code.contiguous(),
        w2_scale.view(torch.uint8).contiguous(),
        None if w2_gs is None else w2_gs.to(torch.float32).contiguous(),
        expert_offsets,
        sorted_tok,
        sorted_w,
        y_bf16,
        partial_acc,
        tree_counters,
        tree_slots,
        tm,
        256,
        128,
        sm_count,
        0,
        0,
        0.0,
        0.0,
        None,
        int(terms),
    )

    out = torch.empty((m_tokens, hidden), dtype=out_dtype, device=dev)
    sh_c = None if shared is None else shared.to(out_dtype).contiguous()
    ops.nvfp4_moe_combine(y_bf16, slot_pos, topk_weights.contiguous(), sh_c, out)
    return out if out.dtype == x.dtype else out.to(x.dtype)
