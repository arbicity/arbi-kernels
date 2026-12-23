# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Upstream SGLang backend plugin for ``arbi-kernels``.

Registered automatically via ``pyproject.toml``::

    [project.entry-points."sglang.srt.plugins"]
    arbi_kernels = "arbi_kernels.sglang_plugin:register"

This module mirrors :mod:`arbi_kernels.vllm_plugin` for upstream SGLang (``v1.0.0``
and earlier) with zero fork changes: it registers the native ``"arbi"`` quantization
format (``ArbiQuantConfig`` + ``ArbiLinearMethod`` + ``ArbiEmbeddingMethod``) backed
by ``torch.ops.arbi_kernels.*``, wires explicit cross-format aliases
(``gguf_arbi``, ``awq_arbi``, ``exl3_arbi``), updates ``QUANTIZATION_METHODS`` and
``QUANTIZATION_CHOICES``, and integrates with SGLang's ``HookRegistry`` when present.

Core ``arbi_kernels`` never imports ``sglang``; if ``sglang`` is not installed,
importing this module and calling :func:`register` are graceful no-ops.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from arbi_kernels._ext import get_cuda_ops
from arbi_kernels.format import CODEBOOK_W20LLOYD_TB, resolve_codebook_id
from arbi_kernels.linear import (
    DENSE_DECODE_MAX_ROWS,
    DENSE_FAST_RATES,
    _decode_ctr,
    _prefill_scratch,
    linear_forward,
    prep_h128_int8,
)

logger = logging.getLogger(__name__)

_REGISTERED: bool = False
_MODE_RATE_RE = re.compile(r"r(\d+)$")

#: Extension registry for cross-format backend hooks (e.g., gguf_arbi, awq_arbi, exl3_arbi).
_BACKEND_HOOKS: dict[str, Callable[[], None]] = {}
#: Explicit format+kernel aliases registered alongside ``arbi`` (mirroring ``*_marlin``).
EXPLICIT_FORMAT_ALIASES: tuple[tuple[str, str], ...] = (
    ("gguf_arbi", "gguf"),
    ("awq_arbi", "awq"),
    ("exl3_arbi", "exl3"),
)
#: Registered cross-format QuantizationConfig implementations populated by format backends.
_FORMAT_CONFIG_REGISTRY: dict[str, type] = {}

#: SGLang hook target used with ``HookRegistry`` when available.
_VERIFY_QUANT_HOOK_TARGET = "sglang.srt.configs.model_config.ModelConfig._verify_quantization"


def register_format_backend(
    name: str,
    hook: Callable[[], None],
    *,
    quant_config_cls: type | None = None,
) -> None:
    """Register an additional format backend hook (and optional QuantizationConfig) for SGLang."""
    _BACKEND_HOOKS[name] = hook
    if quant_config_cls is not None:
        _FORMAT_CONFIG_REGISTRY[name] = quant_config_cls
    if _REGISTERED:
        hook()


def _parse_default_rate(default_mode: str | None) -> int:
    if not default_mode:
        return 8
    m = _MODE_RATE_RE.search(default_mode.strip())
    if m:
        r = int(m.group(1))
        if 4 <= r <= 12:
            return r
    return 8


def _normalize_layer_prefixes(prefix: str) -> tuple[str, ...]:
    """Return candidate prefix spellings bridging SGLang and HF checkpoint module paths."""
    candidates = [prefix]
    if prefix.startswith("language_model.model."):
        candidates.append("model.language_model." + prefix[len("language_model.model.") :])
    elif prefix.startswith("model.language_model."):
        candidates.append("language_model.model." + prefix[len("model.language_model.") :])
    if prefix.startswith("visual."):
        candidates.append("model." + prefix)
    elif prefix.startswith("model.visual."):
        candidates.append(prefix[len("model.") :])
    return tuple(candidates)


class ArbiDenseBackend:
    """Thin CUDA dispatch layer calling ``torch.ops.arbi_kernels.*`` for dense linears."""

    @staticmethod
    def apply(
        x: torch.Tensor,
        w_main: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        r_bits: int,
        codebook: int,
        dual_had: bool,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_out = int(w_scale.shape[-1])
        if x.numel() == 0:
            out = x.new_empty((*orig_shape[:-1], n_out))
            return out if bias is None else out + bias

        x_2d = x.reshape(-1, orig_shape[-1])
        m_rows, k_in = int(x_2d.shape[0]), int(x_2d.shape[1])
        target_dtype = x.dtype

        ops = get_cuda_ops() if x.is_cuda and w_main.is_cuda and w_scale.is_cuda else None
        can_cuda = (
            ops is not None
            and codebook == CODEBOOK_W20LLOYD_TB
            and r_bits in DENSE_FAST_RATES
            and k_in % 128 == 0
            and n_out % 128 == 0
            and w_scale.dtype == torch.float16
            and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

        if can_cuda and m_rows <= DENSE_DECODE_MAX_ROWS and hasattr(ops, "arbi_dense_decode"):
            x_c = x_2d.contiguous()
            out = torch.empty((m_rows, n_out), dtype=target_dtype, device=x.device)
            ctr = _decode_ctr(x.device, n_out // 128)
            ops.arbi_dense_decode(
                x_c,
                w_main,
                w_scale,
                ctr,
                out,
                r_bits,
                codebook,
                dual_had,
                0,
            )
            out = out.reshape(*orig_shape[:-1], n_out)
            return out if bias is None else out + bias

        if (
            can_cuda
            and m_rows > DENSE_DECODE_MAX_ROWS
            and target_dtype in (torch.bfloat16, torch.float16)
            and hasattr(ops, "dense_trellis_zerodrain")
        ):
            a_i8, a_scale = prep_h128_int8(x_2d, group_size=128)
            partials, done = _prefill_scratch(x.device)
            # 256-row group-scale prefill writes bf16; cast if caller asked for fp16.
            out_bf16 = torch.empty((m_rows, n_out), dtype=torch.bfloat16, device=x.device)
            ops.dense_trellis_zerodrain(
                a_i8,
                a_scale,
                w_main,
                w_scale,
                partials,
                done,
                out_bf16,
                r_bits,
                2,
                dual_had,
                codebook,
            )
            out = out_bf16 if target_dtype == torch.bfloat16 else out_bf16.to(target_dtype)
            out = out.reshape(*orig_shape[:-1], n_out)
            return out if bias is None else out + bias

        out = linear_forward(
            x,
            w_main,
            w_scale,
            codebook=codebook,
            dual_had=dual_had,
            out_dtype=target_dtype,
        )
        return out if bias is None else out + bias


try:
    from sglang.srt.layers import quantization as _sg_quant
    from sglang.srt.layers.linear import (
        ColumnParallelLinear,
        LinearBase,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from sglang.srt.layers.quantization import QUANTIZATION_METHODS
    from sglang.srt.layers.quantization.base_config import (
        LinearMethodBase,
        QuantizationConfig,
        QuantizeMethodBase,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.layers.quantization.utils import is_layer_skipped
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    _HAS_SGLANG = True
except ImportError:
    _HAS_SGLANG = False


if _HAS_SGLANG:

    class ArbiEmbeddingMethod(QuantizeMethodBase):
        """SGLang embedding method supporting verbatim BF16 and ARBI grouped-UINT8 embeddings."""

        def create_weights(
            self,
            layer: nn.Module,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            del args, kwargs
            n_vocab_part = int(layer.num_embeddings_per_partition)
            emb_dim = int(layer.embedding_dim)
            params_dtype = layer.params_dtype
            layer._arbi_embed_is_q8 = False

            def _shard_copy(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                target_cols: int,
                target_dtype: torch.dtype,
            ) -> None:
                start_idx = int(layer.shard_indices.org_vocab_start_index)
                end_idx = int(layer.shard_indices.org_vocab_end_index)
                shard = loaded_weight[start_idx:end_idx]
                if param.data.numel() == 0:
                    param.data = torch.zeros(
                        (n_vocab_part, target_cols), dtype=target_dtype, device=param.device
                    )
                copy_rows = min(n_vocab_part, int(shard.shape[0]))
                param.data[:copy_rows].copy_(shard[:copy_rows].to(dtype=target_dtype))

            weight = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            weight_q8 = nn.Parameter(torch.empty((0,), dtype=torch.uint8), requires_grad=False)
            weight_q8_min = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            weight_q8_scale = nn.Parameter(
                torch.empty((0,), dtype=params_dtype), requires_grad=False
            )

            weight.weight_loader = lambda p, w: _shard_copy(  # type: ignore[attr-defined]
                p, w, emb_dim, params_dtype
            )
            weight_q8.weight_loader = lambda p, w: _shard_copy(  # type: ignore[attr-defined]
                p, w, int(w.shape[1]), torch.uint8
            )
            weight_q8_min.weight_loader = lambda p, w: _shard_copy(  # type: ignore[attr-defined]
                p, w, int(w.shape[1]), w.dtype
            )
            weight_q8_scale.weight_loader = lambda p, w: _shard_copy(  # type: ignore[attr-defined]
                p, w, int(w.shape[1]), w.dtype
            )

            layer.register_parameter("weight", weight)
            layer.register_parameter("weight_q8", weight_q8)
            layer.register_parameter("weight_q8_min", weight_q8_min)
            layer.register_parameter("weight_q8_scale", weight_q8_scale)

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            layer._arbi_embed_is_q8 = layer.weight_q8.numel() > 0

        def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
            if layer._arbi_embed_is_q8:
                q = F.embedding(input_, layer.weight_q8)
                mn = F.embedding(input_, layer.weight_q8_min)
                sc = F.embedding(input_, layer.weight_q8_scale)
                g_cnt = int(mn.shape[-1])
                g_sz = int(q.shape[-1]) // g_cnt
                out = (
                    q.reshape(*q.shape[:-1], g_cnt, g_sz).float() * sc.float().unsqueeze(-1)
                    + mn.float().unsqueeze(-1)
                ).reshape(q.shape)
                return out.to(mn.dtype)
            return F.embedding(input_, layer.weight)

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if layer._arbi_embed_is_q8:
                g_cnt = int(layer.weight_q8_min.shape[-1])
                g_sz = int(layer.weight_q8.shape[-1]) // g_cnt
                w = (
                    (
                        layer.weight_q8.reshape(-1, g_cnt, g_sz).float()
                        * layer.weight_q8_scale.float().unsqueeze(-1)
                        + layer.weight_q8_min.float().unsqueeze(-1)
                    )
                    .reshape(layer.weight_q8.shape)
                    .to(x.dtype)
                )
                return F.linear(x, w, bias)
            return F.linear(x, layer.weight, bias)

    class ArbiLinearMethod(LinearMethodBase):
        """SGLang linear method executing ARBI v4 trellis weights via ``arbi-kernels``."""

        def __init__(self, quant_config: ArbiQuantConfig) -> None:
            self.quant_config = quant_config

        def _shard_slice_n(
            self,
            layer: nn.Module,
            loaded_shard_id: Any,
        ) -> tuple[int, int, int]:
            """Return ``(dst_offset_n, shard_size_n, src_offset_n)`` for N-dim loading."""
            output_sizes: list[int] = layer._arbi_output_partition_sizes
            total_n = sum(output_sizes)

            if isinstance(layer, QKVParallelLinear):
                shard_map = {"q": 0, "k": 1, "v": 2}
                if loaded_shard_id not in shard_map:
                    raise ValueError(f"Unexpected QKV shard id: {loaded_shard_id!r}")
                idx = shard_map[loaded_shard_id]
                dst_off = sum(output_sizes[:idx])
                shard_sz = output_sizes[idx]
                tp_rank = getattr(layer, "tp_rank", 0)
                src_off = tp_rank * shard_sz
                return dst_off, shard_sz, src_off

            if isinstance(layer, MergedColumnParallelLinear):
                if loaded_shard_id is None:
                    tp_rank = getattr(layer, "tp_rank", 0)
                    return 0, total_n, tp_rank * total_n
                if isinstance(loaded_shard_id, tuple):
                    idx0 = min(loaded_shard_id)
                    dst_off = sum(output_sizes[:idx0])
                    shard_sz = sum(output_sizes[i] for i in loaded_shard_id)
                else:
                    idx = int(loaded_shard_id)
                    dst_off = sum(output_sizes[:idx])
                    shard_sz = output_sizes[idx]
                tp_rank = getattr(layer, "tp_rank", 0)
                src_off = tp_rank * shard_sz
                return dst_off, shard_sz, src_off

            if isinstance(layer, (ColumnParallelLinear, ParallelLMHead)):
                tp_rank = getattr(layer, "tp_rank", 0)
                return 0, total_n, tp_rank * total_n

            # ReplicatedLinear or RowParallelLinear (N is not partitioned)
            return 0, total_n, 0

        def create_weights(
            self,
            layer: nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del params_dtype, extra_weight_attrs
            n_part = sum(output_partition_sizes)
            k_part = int(input_size_per_partition)
            if n_part % 16 != 0 or k_part % 128 != 0:
                raise ValueError(
                    f"ARBI linear requires N%16==0 and K%128==0, got N={n_part}, K={k_part}"
                )

            layer._arbi_output_partition_sizes = list(output_partition_sizes)
            layer._arbi_input_size_per_partition = k_part
            layer._arbi_input_size = int(input_size)
            layer._arbi_output_size = int(output_size)
            layer._arbi_r_bits = self.quant_config.default_rate
            layer._arbi_dual_had = n_part % 128 == 0
            layer._arbi_codebook = self.quant_config.codebook_id
            layer._arbi_rate_locked = False

            n_tiles = n_part // 16
            k_tiles = k_part // 16
            tile_bytes = 16 * self.quant_config.default_rate

            arbi_main = nn.Parameter(
                torch.empty((n_tiles, k_tiles, tile_bytes), dtype=torch.uint8),
                requires_grad=False,
            )
            arbi_scale = nn.Parameter(
                torch.zeros((n_part,), dtype=torch.float16),
                requires_grad=False,
            )
            arbi_meta = nn.Parameter(
                torch.tensor(
                    [
                        self.quant_config.default_rate,
                        n_part,
                        k_part,
                        1 if (n_part % 128 == 0) else 0,
                        self.quant_config.codebook_id,
                    ],
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )

            is_row_parallel = isinstance(layer, RowParallelLinear)

            def _load_arbi_main(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                loaded_shard_id: Any = None,
            ) -> None:
                loaded_tile_bytes = int(loaded_weight.shape[-1])
                if not layer._arbi_rate_locked:
                    if loaded_tile_bytes != int(param.data.shape[-1]):
                        param.data = torch.empty(
                            (n_tiles, k_tiles, loaded_tile_bytes),
                            dtype=torch.uint8,
                            device=param.device,
                        )
                    layer._arbi_r_bits = loaded_tile_bytes // 16
                    layer._arbi_rate_locked = True
                elif loaded_tile_bytes != int(param.data.shape[-1]):
                    raise ValueError(
                        f"Mismatched ARBI trellis rate inside fused layer: "
                        f"expected tile_bytes={param.data.shape[-1]}, got {loaded_tile_bytes}"
                    )

                if is_row_parallel:
                    tp_rank = getattr(layer, "tp_rank", 0)
                    src_k0 = tp_rank * k_tiles
                    src = loaded_weight[:, src_k0 : src_k0 + k_tiles, :]
                    copy_n = min(n_tiles, int(src.shape[0]))
                    param.data[:copy_n].copy_(src[:copy_n])
                else:
                    dst_n, shard_n, src_n = self._shard_slice_n(layer, loaded_shard_id)
                    dst_t0 = dst_n // 16
                    shard_t = shard_n // 16
                    src_t0 = src_n // 16
                    avail_t = max(0, min(shard_t, int(loaded_weight.shape[0]) - src_t0))
                    if avail_t > 0:
                        param.data[dst_t0 : dst_t0 + avail_t].copy_(
                            loaded_weight[src_t0 : src_t0 + avail_t]
                        )

            def _load_arbi_scale(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                loaded_shard_id: Any = None,
            ) -> None:
                if is_row_parallel:
                    copy_n = min(n_part, int(loaded_weight.shape[0]))
                    param.data[:copy_n].copy_(loaded_weight[:copy_n])
                else:
                    dst_n, shard_n, src_n = self._shard_slice_n(layer, loaded_shard_id)
                    avail_n = max(0, min(shard_n, int(loaded_weight.shape[0]) - src_n))
                    if avail_n > 0:
                        param.data[dst_n : dst_n + avail_n].copy_(
                            loaded_weight[src_n : src_n + avail_n]
                        )

            def _load_arbi_meta(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                loaded_shard_id: Any = None,
            ) -> None:
                del loaded_shard_id
                param.data.copy_(loaded_weight.to(dtype=torch.int32))

            arbi_main.weight_loader = _load_arbi_main  # type: ignore[attr-defined]
            arbi_scale.weight_loader = _load_arbi_scale  # type: ignore[attr-defined]
            arbi_meta.weight_loader = _load_arbi_meta  # type: ignore[attr-defined]

            layer.register_parameter("arbi_main", arbi_main)
            layer.register_parameter("arbi_scale", arbi_scale)
            layer.register_parameter("arbi_meta", arbi_meta)

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            layer.arbi_main = nn.Parameter(layer.arbi_main.data.contiguous(), requires_grad=False)
            layer.arbi_scale = nn.Parameter(
                layer.arbi_scale.data.to(torch.float16).contiguous(), requires_grad=False
            )
            layer._arbi_r_bits = int(layer.arbi_main.shape[-1]) // 16
            if hasattr(layer, "arbi_meta") and layer.arbi_meta is not None:
                meta = layer.arbi_meta.detach().cpu().tolist()
                if len(meta) >= 5:
                    layer._arbi_dual_had = bool(meta[3])
                    layer._arbi_codebook = int(meta[4])

        def tie_weights(
            self,
            layer: nn.Module,
            embed_tokens: nn.Module,
        ) -> nn.Module:
            del layer
            return embed_tokens

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return ArbiDenseBackend.apply(
                x,
                layer.arbi_main,
                layer.arbi_scale,
                r_bits=int(layer._arbi_r_bits),
                codebook=int(layer._arbi_codebook),
                dual_had=bool(layer._arbi_dual_had),
                bias=bias,
            )

    class ArbiQuantConfig(QuantizationConfig):
        """SGLang ``QuantizationConfig`` for ARBI v4 trellis checkpoints (``quant_method='arbi'``)."""

        def __init__(
            self,
            *,
            default_mode: str = "trellis_2d_l16_r8",
            codebook: int | str = "w20lloyd-tb",
            hadamard_block: int = 128,
            ignore: list[str] | None = None,
            version: int = 1,
            effective_bpw: float | None = None,
            packed_modules_mapping: dict[str, list[str]] | None = None,
        ) -> None:
            super().__init__()
            self.default_mode = default_mode
            self.default_rate = _parse_default_rate(default_mode)
            self.codebook = codebook
            self.codebook_id = resolve_codebook_id(codebook)
            self.hadamard_block = int(hadamard_block)
            self.ignore = list(ignore or [])
            self.version = int(version)
            self.effective_bpw = effective_bpw
            if packed_modules_mapping is not None:
                self.packed_modules_mapping = packed_modules_mapping

        def get_name(self) -> str:
            return "arbi"

        def get_supported_act_dtypes(self) -> list[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @staticmethod
        def get_config_filenames() -> list[str]:
            return []

        def get_scaled_act_names(self) -> list[str]:
            return []

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> ArbiQuantConfig:
            quant_method = str(config.get("quant_method", "arbi")).strip().lower()
            if quant_method != "arbi":
                alias = f"{quant_method}_arbi"
                delegate = _FORMAT_CONFIG_REGISTRY.get(alias)
                if delegate is not None:
                    return delegate.from_config(config)  # type: ignore[return-value]
                raise NotImplementedError(
                    f"--quantization arbi detected underlying format {quant_method!r}, "
                    f"which requires the {alias!r} backend in arbi-kernels >= 0.2.0."
                )
            return cls(
                default_mode=str(config.get("default_mode", "trellis_2d_l16_r8")),
                codebook=config.get("codebook", "w20lloyd-tb"),
                hadamard_block=int(config.get("hadamard_block", 128)),
                ignore=list(config.get("ignore") or []),
                version=int(config.get("version", 1)),
                effective_bpw=config.get("effective_bpw"),
            )

        def _is_skipped(self, prefix: str) -> bool:
            if not self.ignore:
                return False
            fused = getattr(self, "packed_modules_mapping", None) or {}
            for cand in _normalize_layer_prefixes(prefix):
                if is_layer_skipped(cand, self.ignore, fused):
                    return True
            return False

        def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
            if isinstance(layer, LinearBase):
                if self._is_skipped(prefix):
                    return UnquantizedLinearMethod()
                return ArbiLinearMethod(self)
            if isinstance(layer, ParallelLMHead):
                if self._is_skipped(prefix):
                    return None
                return ArbiLinearMethod(self)
            if isinstance(layer, VocabParallelEmbedding):
                return ArbiEmbeddingMethod()
            return None

    class _ArbiFormatAliasConfig(QuantizationConfig):
        """Base explicit alias config (``gguf_arbi``, ``awq_arbi``, ``exl3_arbi``)."""

        _ALIAS_NAME: str = ""
        _FORMAT_NAME: str = ""

        def get_name(self) -> str:
            return self._ALIAS_NAME

        def get_supported_act_dtypes(self) -> list[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @staticmethod
        def get_config_filenames() -> list[str]:
            return []

        def get_scaled_act_names(self) -> list[str]:
            return []

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> QuantizationConfig:
            delegate = _FORMAT_CONFIG_REGISTRY.get(cls._ALIAS_NAME)
            if delegate is not None:
                return delegate.from_config(config)  # type: ignore[return-value]
            raise NotImplementedError(
                f"Explicit arbi-kernels alias {cls._ALIAS_NAME!r} ({cls._FORMAT_NAME}) "
                f"is registered and awaits cross-format ops in arbi-kernels >= 0.2.0."
            )

        def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
            del layer, prefix
            return None

    class GgufArbiQuantConfig(_ArbiFormatAliasConfig):
        """Explicit SGLang alias ``--quantization gguf_arbi``."""

        _ALIAS_NAME = "gguf_arbi"
        _FORMAT_NAME = "gguf"

    class AwqArbiQuantConfig(_ArbiFormatAliasConfig):
        """Explicit SGLang alias ``--quantization awq_arbi``."""

        _ALIAS_NAME = "awq_arbi"
        _FORMAT_NAME = "awq"

    class Exl3ArbiQuantConfig(_ArbiFormatAliasConfig):
        """Explicit SGLang alias ``--quantization exl3_arbi``."""

        _ALIAS_NAME = "exl3_arbi"
        _FORMAT_NAME = "exl3"

    _ALIAS_CONFIG_CLASSES: dict[str, type[QuantizationConfig]] = {
        "gguf_arbi": GgufArbiQuantConfig,
        "awq_arbi": AwqArbiQuantConfig,
        "exl3_arbi": Exl3ArbiQuantConfig,
    }


def _register_quant_entries() -> list[str]:
    """Populate SGLang's quantization registries and CLI choices idempotently."""
    registered: list[str] = []
    all_entries: list[tuple[str, type]] = [("arbi", ArbiQuantConfig)]
    all_entries.extend(_ALIAS_CONFIG_CLASSES.items())

    base_methods = getattr(_sg_quant, "BASE_QUANTIZATION_METHODS", None)
    for name, cls in all_entries:
        if name not in QUANTIZATION_METHODS:
            QUANTIZATION_METHODS[name] = cls
            registered.append(name)
        if isinstance(base_methods, dict) and name not in base_methods:
            base_methods[name] = cls

    try:
        from sglang.srt import server_args as _sg_server_args

        choices = getattr(_sg_server_args, "QUANTIZATION_CHOICES", None)
        add_choices = getattr(_sg_server_args, "add_quantization_method_choices", None)
        missing = (
            [name for name, _ in all_entries if name not in choices]
            if isinstance(choices, list)
            else []
        )
        if missing:
            if callable(add_choices):
                add_choices(missing)
            elif isinstance(choices, list):
                choices.extend(missing)
    except ImportError:
        pass

    return registered


def _register_hook_registry_hooks() -> bool:
    """Register a lightweight guard with SGLang v1.0.0's ``HookRegistry`` when available."""
    try:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    except ImportError:
        return False

    hook_type = getattr(HookType, "BEFORE", None)
    if hook_type is None:
        return False

    def _ensure_arbi_quant_registered(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        _register_quant_entries()

    try:
        HookRegistry.register(_VERIFY_QUANT_HOOK_TARGET, _ensure_arbi_quant_registered, hook_type)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("arbi-kernels SGLang HookRegistry registration skipped: %s", exc)
        return False


def register() -> None:
    """Entry point invoked by SGLang's ``sglang.srt.plugins`` loader."""
    global _REGISTERED
    if _REGISTERED:
        return
    if not _HAS_SGLANG:
        logger.debug("sglang not installed; skipping arbi_kernels SGLang plugin registration")
        return

    registered = _register_quant_entries()
    hook_installed = _register_hook_registry_hooks()

    _REGISTERED = True
    for name, hook in list(_BACKEND_HOOKS.items()):
        try:
            hook()
        except Exception as exc:  # noqa: BLE001
            logger.warning("arbi-kernels SGLang backend hook %r failed: %s", name, exc)

    logger.info(
        "arbi-kernels SGLang backend plugin active (cuda_ext=%s, registered=%s, hook_registry=%s)",
        get_cuda_ops() is not None,
        registered,
        hook_installed,
    )
