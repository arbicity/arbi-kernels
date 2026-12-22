# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""First-party Mamba-2 SSD inference kernel suite (decode, verify scan, prefill)."""

from __future__ import annotations

from arbi_kernels.mamba2.decode import (
    mamba2_ssd_decode,
    mamba2_ssd_verify_scan,
    selective_state_update,
)
from arbi_kernels.mamba2.prefill import (
    _bmm_chunk_fwd,
    _chunk_cumsum_fwd,
    _chunk_scan_fwd,
    _chunk_state_fwd,
    _state_passing_fwd,
    chunk_state_varlen,
    mamba2_ssd_prefill,
    mamba_chunk_scan_combined,
    mamba_chunk_scan_combined_inference_fwd,
)

__all__ = [
    "_bmm_chunk_fwd",
    "_chunk_cumsum_fwd",
    "_chunk_scan_fwd",
    "_chunk_state_fwd",
    "_state_passing_fwd",
    "chunk_state_varlen",
    "mamba2_ssd_decode",
    "mamba2_ssd_prefill",
    "mamba2_ssd_verify_scan",
    "mamba_chunk_scan_combined",
    "mamba_chunk_scan_combined_inference_fwd",
    "selective_state_update",
]
