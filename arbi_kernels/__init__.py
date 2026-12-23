# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""arbi-kernels: Parameterized ARBI, GGUF, and EXL3 trellis inference kernels."""

from __future__ import annotations

import torch

from arbi_kernels._ext import has_cuda_extension
from arbi_kernels.format import (
    CODEBOOK_W20LLOYD_TB,
    FORMAT_VERSION,
    dequant_w20lloyd_tb,
    resolve_codebook_id,
)
from arbi_kernels.fractional_q4 import (
    dequant_fractional_q4,
    fractional_q4_linear,
    pack_fractional_q4,
    unpack_fractional_q4,
    w4a4_linear,
)
from arbi_kernels.fused_quant import (
    add_rmsnorm_fp8_quant,
    add_rmsnorm_nvfp4_quant,
    swiglu_fp8_quant,
    swiglu_nvfp4_quant,
)
from arbi_kernels.gdn import (
    GDN_CHUNK_SIZE,
    chunk_gated_delta_rule_fwd,
    gdn_qkv_l2norm_fwd,
    prepare_chunk_indices,
    recurrent_gated_delta_rule_fwd,
)
from arbi_kernels.hooks import DispatchHooks
from arbi_kernels.int4_group import (
    awq_int4_dense_decode,
    dequant_int4_tiles,
    gptq_int4_dense_decode,
    int4_ring_dense_decode,
    repack_awq_int4_tiles,
    repack_awq_to_int4_ring,
    repack_gptq_int4_tiles,
    repack_gptq_to_int4_ring,
    repack_int4_tiles,
    repack_int4_to_ring,
)
from arbi_kernels.linear import (
    fp8_w8a16_dense_decode,
    linear_forward,
    nvfp4_w4a16_dense_decode,
    prep_h128_int8,
)
from arbi_kernels.mamba2 import (
    mamba2_ssd_decode,
    mamba2_ssd_prefill,
    mamba2_ssd_verify_scan,
)
from arbi_kernels.moe import moe_forward, nvfp4_moe_prefill
from arbi_kernels.sparse_lmhead import (
    DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED,
    bitmask_to_allowed_ids,
    sparse_lmhead_bf16,
    sparse_lmhead_nvfp4,
)
from arbi_kernels.wf_moe import bf16_moe_forward, fp8_moe_forward

#: Supported ARBI trellis rates for ``torch.ops.arbi_kernels.dense_trellis_decode_prepped``.
DENSE_TRELLIS_PREPPED_RATES: frozenset[int] = frozenset({7, 8, 9, 10})
#: True when ``nvfp4_w4a16_moe_decode`` supports dense FP16 ``sh_w13_code``/``sh_w2_code`` fused shared experts.
NVFP4_MOE_FUSED_SHARED_F16 = True
#: True when ``nvfp4_w4a16_moe_decode`` supports dense FP8 E4M3FN ``sh_w13_code``/``sh_w2_code`` fused shared experts.
NVFP4_MOE_FUSED_SHARED_FP8 = True
#: True when first-party GDN (``chunk_gated_delta_rule_fwd``) kernels are exported.
HAS_GDN_KERNELS = True
#: True when zero-sync M=1 W4A16 GEMV + M=2..16 transposed m16n8k16 INT4 ring is exported.
HAS_INT4_RING_W4A16_DECODE = True
#: True when epilogue-fused RMSNorm+Quant and SwiGLU+Quant (NVFP4 & FP8) ops are exported.
HAS_FUSED_NORM_SWIGLU_QUANT = True

__all__ = [
    "DEFAULT_SPARSE_LMHEAD_MAX_ALLOWED",
    "DENSE_TRELLIS_PREPPED_RATES",
    "FORMAT_VERSION",
    "GDN_CHUNK_SIZE",
    "HAS_FUSED_NORM_SWIGLU_QUANT",
    "HAS_GDN_KERNELS",
    "HAS_INT4_RING_W4A16_DECODE",
    "NVFP4_MOE_FUSED_SHARED_F16",
    "NVFP4_MOE_FUSED_SHARED_FP8",
    "DispatchHooks",
    "add_rmsnorm_fp8_quant",
    "add_rmsnorm_nvfp4_quant",
    "awq_int4_dense_decode",
    "bf16_moe_forward",
    "bitmask_to_allowed_ids",
    "chunk_gated_delta_rule_fwd",
    "dequant",
    "dequant_fractional_q4",
    "dequant_int4_tiles",
    "fp8_moe_forward",
    "fp8_w8a16_dense_decode",
    "fractional_q4_linear",
    "gdn_qkv_l2norm_fwd",
    "gptq_int4_dense_decode",
    "has_cuda_extension",
    "int4_ring_dense_decode",
    "linear_forward",
    "mamba2_ssd_decode",
    "mamba2_ssd_prefill",
    "mamba2_ssd_verify_scan",
    "moe_forward",
    "nvfp4_moe_prefill",
    "nvfp4_w4a16_dense_decode",
    "pack_fractional_q4",
    "prep_h128_int8",
    "prepare_chunk_indices",
    "recurrent_gated_delta_rule_fwd",
    "repack_awq_int4_tiles",
    "repack_awq_to_int4_ring",
    "repack_gptq_int4_tiles",
    "repack_gptq_to_int4_ring",
    "repack_int4_tiles",
    "repack_int4_to_ring",
    "sparse_lmhead_bf16",
    "sparse_lmhead_nvfp4",
    "swiglu_fp8_quant",
    "swiglu_nvfp4_quant",
    "unpack_fractional_q4",
    "w4a4_linear",
]


@torch.no_grad()
def dequant(
    w_main: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    codebook: int | str = "w20lloyd-tb",
    dual_had: bool = True,
    unrotate: bool = True,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed ARBI v4 trellis planes to dense weights."""
    cb_id = resolve_codebook_id(codebook)
    if cb_id != CODEBOOK_W20LLOYD_TB:
        raise NotImplementedError(
            f"Reference dequantizer currently implements codebook 3 (w20lloyd-tb), got {codebook!r}"
        )
    return dequant_w20lloyd_tb(
        w_main,
        w_scale,
        dual_had=dual_had,
        unrotate=unrotate,
        su=su,
        sv=sv,
        dtype=dtype,
    )
