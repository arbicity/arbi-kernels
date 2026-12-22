# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party GDN (Gated Delta Net) forward-only inference kernel suite.

Zero ``fla`` / ``fla-core`` imports. Provides:
- :func:`chunk_gated_delta_rule_fwd` — fused 3-launch prefill pipeline
- :func:`gdn_qkv_l2norm_fwd` — fused Q/K L2-norm + strided view materialization
- :func:`recurrent_gated_delta_rule_fwd` — fused recurrent decode & M=1..8 spec-decode verify
- :func:`prepare_chunk_indices` — varlen chunk-index table builder
"""

from __future__ import annotations

from arbi_kernels.gdn._ho_fused import GDN_CHUNK_SIZE, gdn_ho_fused_fwd, validate_emit
from arbi_kernels.gdn._l2norm import gdn_qkv_l2norm_fwd
from arbi_kernels.gdn._wy import _HAS_TRITON, gdn_fused_wy_fwd
from arbi_kernels.gdn.chunk import chunk_gated_delta_rule_fwd, prepare_chunk_indices
from arbi_kernels.gdn.recurrent import recurrent_gated_delta_rule_fwd


def has_triton() -> bool:
    """Return True iff Triton is importable for GPU GDN kernels."""
    return _HAS_TRITON


__all__ = [
    "GDN_CHUNK_SIZE",
    "chunk_gated_delta_rule_fwd",
    "gdn_fused_wy_fwd",
    "gdn_ho_fused_fwd",
    "gdn_qkv_l2norm_fwd",
    "has_triton",
    "prepare_chunk_indices",
    "recurrent_gated_delta_rule_fwd",
    "validate_emit",
]
