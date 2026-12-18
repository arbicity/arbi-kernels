# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Thin engine adapter examples for vLLM, SGLang, and HuggingFace transformers.

Core ``arbi_kernels`` modules never import any serving engine. Each engine wraps
``arbi_kernels.linear_forward`` and ``arbi_kernels.moe_forward`` in ~30-50 lines.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import arbi_kernels as ak


class ArbiLinearAdapter(nn.Module):
    """Minimal ~30-line reference module usable by transformers / vLLM / SGLang adapters.

    Integration pattern:
    - **vLLM**: Register ``QuantizationConfig`` for ``quant_method="arbi"`` whose
      ``ArbiLinearMethod.apply`` calls ``ak.linear_forward(x, layer.arbi_main, layer.arbi_scale, ...)``
      and ``ArbiMoEMethod.apply`` calls ``ak.moe_forward(...)``.
    - **SGLang**: Subclass ``LinearMethodBase`` / ``FusedMoEMethodBase`` delegating to
      ``ak.linear_forward`` / ``ak.moe_forward`` with a shared CUDA-graph workspace.
    - **transformers**: Implement ``HfQuantizer(quant_method="arbi")`` swapping ``nn.Linear``
      for ``ArbiLinearAdapter`` and loading ``*.arbi_main``, ``*.arbi_scale``, ``*.arbi_meta``.
    """

    def __init__(
        self,
        w_main: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        codebook: int | str = "w20lloyd-tb",
        dual_had: bool = True,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("arbi_main", w_main)
        self.register_buffer("arbi_scale", w_scale)
        self.bias = nn.Parameter(bias) if bias is not None else None
        self.codebook = codebook
        self.dual_had = dual_had

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = ak.linear_forward(
            x,
            self.arbi_main,
            self.arbi_scale,
            codebook=self.codebook,
            dual_had=self.dual_had,
        )
        return y if self.bias is None else y + self.bias
