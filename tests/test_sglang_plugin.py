# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Unit tests for ``arbi_kernels.sglang_plugin`` (pure CPU, mocked SGLang)."""

from __future__ import annotations

import enum
import importlib
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import arbi_kernels as ak
import arbi_kernels.sglang_plugin as sglang_plugin
from arbi_kernels.sglang_plugin import (
    EXPLICIT_FORMAT_ALIASES,
    ArbiDenseBackend,
    _normalize_layer_prefixes,
    _parse_default_rate,
    register_format_backend,
)


def _make_sglang_stubs(*, with_hook_registry: bool = True) -> dict[str, types.ModuleType]:
    """Build minimal in-memory ``sglang.*`` module stubs mirroring upstream SGLang v1.0.0."""
    mods: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]
        mods[name] = m
        return m

    sglang_pkg = _pkg("sglang")
    srt_pkg = _pkg("sglang.srt")
    layers_pkg = _pkg("sglang.srt.layers")
    quant_pkg = _pkg("sglang.srt.layers.quantization")
    plugins_pkg = _pkg("sglang.srt.plugins")

    sglang_pkg.srt = srt_pkg  # type: ignore[attr-defined]
    srt_pkg.layers = layers_pkg  # type: ignore[attr-defined]
    srt_pkg.plugins = plugins_pkg  # type: ignore[attr-defined]
    layers_pkg.quantization = quant_pkg  # type: ignore[attr-defined]

    # --- base_config ---
    base_config_mod = types.ModuleType("sglang.srt.layers.quantization.base_config")

    class QuantizeMethodBase:
        def create_weights(self, layer: nn.Module, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError

        def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            return

    class LinearMethodBase(QuantizeMethodBase):
        pass

    class QuantizationConfig:
        def __init__(self) -> None:
            self.packed_modules_mapping: dict[str, list[str]] = {}

    base_config_mod.QuantizeMethodBase = QuantizeMethodBase  # type: ignore[attr-defined]
    base_config_mod.LinearMethodBase = LinearMethodBase  # type: ignore[attr-defined]
    base_config_mod.QuantizationConfig = QuantizationConfig  # type: ignore[attr-defined]
    mods["sglang.srt.layers.quantization.base_config"] = base_config_mod
    quant_pkg.base_config = base_config_mod  # type: ignore[attr-defined]

    # --- unquant ---
    unquant_mod = types.ModuleType("sglang.srt.layers.quantization.unquant")

    class UnquantizedLinearMethod(LinearMethodBase):
        pass

    unquant_mod.UnquantizedLinearMethod = UnquantizedLinearMethod  # type: ignore[attr-defined]
    mods["sglang.srt.layers.quantization.unquant"] = unquant_mod
    quant_pkg.unquant = unquant_mod  # type: ignore[attr-defined]

    # --- utils ---
    utils_mod = types.ModuleType("sglang.srt.layers.quantization.utils")

    def is_layer_skipped(
        prefix: str,
        ignored_layers: list[str],
        fused_mapping: dict[str, list[str]] | None = None,
    ) -> bool:
        del fused_mapping
        return any(prefix == ig or prefix.endswith(f".{ig}") for ig in ignored_layers)

    utils_mod.is_layer_skipped = is_layer_skipped  # type: ignore[attr-defined]
    mods["sglang.srt.layers.quantization.utils"] = utils_mod
    quant_pkg.utils = utils_mod  # type: ignore[attr-defined]

    # --- quantization __init__ ---
    quant_pkg.BASE_QUANTIZATION_METHODS = {}  # type: ignore[attr-defined]
    quant_pkg.QUANTIZATION_METHODS = {}  # type: ignore[attr-defined]

    # --- linear ---
    linear_mod = types.ModuleType("sglang.srt.layers.linear")

    class LinearBase(nn.Module):
        tp_rank: int = 0

    class ColumnParallelLinear(LinearBase):
        pass

    class MergedColumnParallelLinear(ColumnParallelLinear):
        pass

    class QKVParallelLinear(ColumnParallelLinear):
        pass

    class RowParallelLinear(LinearBase):
        pass

    linear_mod.LinearBase = LinearBase  # type: ignore[attr-defined]
    linear_mod.ColumnParallelLinear = ColumnParallelLinear  # type: ignore[attr-defined]
    linear_mod.MergedColumnParallelLinear = MergedColumnParallelLinear  # type: ignore[attr-defined]
    linear_mod.QKVParallelLinear = QKVParallelLinear  # type: ignore[attr-defined]
    linear_mod.RowParallelLinear = RowParallelLinear  # type: ignore[attr-defined]
    mods["sglang.srt.layers.linear"] = linear_mod
    layers_pkg.linear = linear_mod  # type: ignore[attr-defined]

    # --- vocab_parallel_embedding ---
    vpe_mod = types.ModuleType("sglang.srt.layers.vocab_parallel_embedding")

    class _ShardIndices:
        def __init__(self, start: int, end: int) -> None:
            self.org_vocab_start_index = start
            self.org_vocab_end_index = end

    class VocabParallelEmbedding(nn.Module):
        def __init__(
            self,
            num_embeddings: int = 16,
            embedding_dim: int = 128,
            params_dtype: torch.dtype = torch.bfloat16,
        ) -> None:
            super().__init__()
            self.num_embeddings_per_partition = num_embeddings
            self.embedding_dim = embedding_dim
            self.params_dtype = params_dtype
            self.shard_indices = _ShardIndices(0, num_embeddings)
            self.tp_rank = 0

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    vpe_mod.VocabParallelEmbedding = VocabParallelEmbedding  # type: ignore[attr-defined]
    vpe_mod.ParallelLMHead = ParallelLMHead  # type: ignore[attr-defined]
    mods["sglang.srt.layers.vocab_parallel_embedding"] = vpe_mod
    layers_pkg.vocab_parallel_embedding = vpe_mod  # type: ignore[attr-defined]

    # --- server_args ---
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    server_args_mod.QUANTIZATION_CHOICES = ["fp8", "awq", "gptq"]  # type: ignore[attr-defined]

    def add_quantization_method_choices(choices: list[str]) -> None:
        server_args_mod.QUANTIZATION_CHOICES.extend(choices)  # type: ignore[attr-defined]

    server_args_mod.add_quantization_method_choices = add_quantization_method_choices  # type: ignore[attr-defined]
    mods["sglang.srt.server_args"] = server_args_mod
    srt_pkg.server_args = server_args_mod  # type: ignore[attr-defined]

    # --- plugins.hook_registry ---
    if with_hook_registry:
        hr_mod = types.ModuleType("sglang.srt.plugins.hook_registry")

        class HookType(enum.Enum):
            BEFORE = "before"
            AFTER = "after"
            AROUND = "around"

        class HookRegistry:
            registered_hooks: list[tuple[str, Any, HookType]] = []

            @classmethod
            def register(cls, target: str, fn: Any, hook_type: HookType) -> None:
                cls.registered_hooks.append((target, fn, hook_type))

        hr_mod.HookType = HookType  # type: ignore[attr-defined]
        hr_mod.HookRegistry = HookRegistry  # type: ignore[attr-defined]
        mods["sglang.srt.plugins.hook_registry"] = hr_mod
        plugins_pkg.hook_registry = hr_mod  # type: ignore[attr-defined]

    return mods


@contextmanager
def _loaded_with_sglang_stubs(
    *, with_hook_registry: bool = True
) -> Iterator[tuple[types.ModuleType, dict[str, types.ModuleType]]]:
    stubs = _make_sglang_stubs(with_hook_registry=with_hook_registry)
    saved: dict[str, types.ModuleType | None] = {k: sys.modules.get(k) for k in stubs}
    saved_hr = sys.modules.get("sglang.srt.plugins.hook_registry")
    try:
        if not with_hook_registry:
            sys.modules.pop("sglang.srt.plugins.hook_registry", None)
        sys.modules.update(stubs)
        mod = importlib.reload(sglang_plugin)
        yield mod, stubs
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        if saved_hr is not None:
            sys.modules["sglang.srt.plugins.hook_registry"] = saved_hr
        importlib.reload(sglang_plugin)


def test_sglang_plugin_helpers_and_noop_without_sglang() -> None:
    assert _parse_default_rate("trellis_2d_l16_r7") == 7
    assert _parse_default_rate("trellis_2d_l16_r8") == 8
    assert _parse_default_rate("trellis_2d_l16_r10") == 10
    assert _parse_default_rate(None) == 8

    cands = _normalize_layer_prefixes("language_model.model.layers.0.linear_attn.in_proj_ba")
    assert "model.language_model.layers.0.linear_attn.in_proj_ba" in cands
    assert "model.visual.blocks.0.attn.qkv" in _normalize_layer_prefixes("visual.blocks.0.attn.qkv")

    alias_names = [a for a, _ in EXPLICIT_FORMAT_ALIASES]
    assert alias_names == ["gguf_arbi", "awq_arbi", "exl3_arbi"]

    # Graceful no-op when sglang is not installed
    if not sglang_plugin._HAS_SGLANG:
        sglang_plugin.register()
        assert sglang_plugin._REGISTERED is False

    # Backend hook registration seam (does not invoke until registered)
    called: list[str] = []
    register_format_backend("dummy_sglang_hook", lambda: called.append("ok"))
    assert "dummy_sglang_hook" not in called
    sglang_plugin._BACKEND_HOOKS.pop("dummy_sglang_hook", None)

    # ArbiDenseBackend CPU fallback matches linear_forward
    g = torch.Generator(device="cpu").manual_seed(11)
    w_main = torch.randint(0, 256, (8, 8, 16 * 8), dtype=torch.uint8, generator=g)
    w_scale = (torch.rand((128,), generator=g) * 0.02 + 0.005).to(torch.float16)
    x = torch.randn((3, 128), dtype=torch.bfloat16, generator=g)
    y_be = ArbiDenseBackend.apply(x, w_main, w_scale, r_bits=8, codebook=3, dual_had=True)
    y_ref = ak.linear_forward(x, w_main, w_scale, codebook="w20lloyd-tb", dual_had=True)
    assert torch.equal(y_be, y_ref)


def test_sglang_plugin_register_with_hook_registry() -> None:
    with _loaded_with_sglang_stubs(with_hook_registry=True) as (mod, stubs):
        assert mod._HAS_SGLANG is True
        hook_calls: list[str] = []
        mod.register_format_backend("ext_test", lambda: hook_calls.append("ran"))
        assert hook_calls == []

        mod.register()
        assert mod._REGISTERED is True
        assert hook_calls == ["ran"]

        # Subsequent register_format_backend fires immediately once registered
        mod.register_format_backend("ext_late", lambda: hook_calls.append("late"))
        assert hook_calls == ["ran", "late"]

        q_methods = stubs["sglang.srt.layers.quantization"].QUANTIZATION_METHODS
        base_methods = stubs["sglang.srt.layers.quantization"].BASE_QUANTIZATION_METHODS
        choices = stubs["sglang.srt.server_args"].QUANTIZATION_CHOICES

        for name in ("arbi", "gguf_arbi", "awq_arbi", "exl3_arbi"):
            assert name in q_methods
            assert name in base_methods
            assert name in choices

        assert q_methods["arbi"] is mod.ArbiQuantConfig

        # HookRegistry integration
        hr = stubs["sglang.srt.plugins.hook_registry"].HookRegistry
        assert len(hr.registered_hooks) == 1
        target, fn, htype = hr.registered_hooks[0]
        assert target == mod._VERIFY_QUANT_HOOK_TARGET
        assert htype is stubs["sglang.srt.plugins.hook_registry"].HookType.BEFORE

        # Calling the hook re-populates QUANTIZATION_METHODS if cleared
        q_methods.clear()
        fn()
        assert "arbi" in q_methods

        # Idempotent register()
        choices_before = list(choices)
        mod.register()
        assert choices == choices_before
        assert len(hr.registered_hooks) == 1


def test_sglang_plugin_register_without_hook_registry() -> None:
    with _loaded_with_sglang_stubs(with_hook_registry=False) as (mod, stubs):
        mod.register()
        assert mod._REGISTERED is True
        assert "arbi" in stubs["sglang.srt.layers.quantization"].QUANTIZATION_METHODS
        assert "arbi" in stubs["sglang.srt.server_args"].QUANTIZATION_CHOICES


def test_sglang_quant_config_and_linear_embedding_methods() -> None:
    with _loaded_with_sglang_stubs(with_hook_registry=True) as (mod, stubs):
        cfg = mod.ArbiQuantConfig.from_config(
            {
                "quant_method": "arbi",
                "default_mode": "trellis_2d_l16_r8",
                "codebook": "w20lloyd-tb",
                "ignore": ["model.layers.0.mlp.down_proj", "lm_head"],
            }
        )
        assert cfg.get_name() == "arbi"
        assert cfg.get_min_capability() == 80
        assert cfg.get_config_filenames() == []
        assert cfg.get_scaled_act_names() == []
        assert cfg.get_supported_act_dtypes() == [torch.bfloat16, torch.float16]

        linear_mod = stubs["sglang.srt.layers.linear"]
        vpe_mod = stubs["sglang.srt.layers.vocab_parallel_embedding"]
        unquant_mod = stubs["sglang.srt.layers.quantization.unquant"]

        # Layer dispatch + ignore handling
        col_layer = linear_mod.ColumnParallelLinear()
        assert isinstance(
            cfg.get_quant_method(col_layer, "model.layers.0.self_attn.q_proj"),
            mod.ArbiLinearMethod,
        )
        assert isinstance(
            cfg.get_quant_method(col_layer, "model.layers.0.mlp.down_proj"),
            unquant_mod.UnquantizedLinearMethod,
        )
        lm_head = vpe_mod.ParallelLMHead()
        assert cfg.get_quant_method(lm_head, "lm_head") is None
        assert isinstance(cfg.get_quant_method(lm_head, "other_head"), mod.ArbiLinearMethod)

        embed_layer = vpe_mod.VocabParallelEmbedding(num_embeddings=8, embedding_dim=16)
        embed_method = cfg.get_quant_method(embed_layer, "model.embed_tokens")
        assert isinstance(embed_method, mod.ArbiEmbeddingMethod)

        # ArbiLinearMethod weight creation, loading, and CPU forward parity
        lin_method = mod.ArbiLinearMethod(cfg)
        qkv_layer = linear_mod.QKVParallelLinear()
        lin_method.create_weights(
            qkv_layer,
            input_size_per_partition=128,
            output_partition_sizes=[64, 32, 32],
            input_size=128,
            output_size=128,
            params_dtype=torch.bfloat16,
        )
        g = torch.Generator(device="cpu").manual_seed(42)
        w_q = torch.randint(0, 256, (4, 8, 16 * 8), dtype=torch.uint8, generator=g)
        w_k = torch.randint(0, 256, (2, 8, 16 * 8), dtype=torch.uint8, generator=g)
        w_v = torch.randint(0, 256, (2, 8, 16 * 8), dtype=torch.uint8, generator=g)
        s_q = (torch.rand((64,), generator=g) * 0.02 + 0.005).to(torch.float16)
        s_k = (torch.rand((32,), generator=g) * 0.02 + 0.005).to(torch.float16)
        s_v = (torch.rand((32,), generator=g) * 0.02 + 0.005).to(torch.float16)

        for sid, wm, ws in (("q", w_q, s_q), ("k", w_k, s_k), ("v", w_v, s_v)):
            qkv_layer.arbi_main.weight_loader(qkv_layer.arbi_main, wm, sid)
            qkv_layer.arbi_scale.weight_loader(qkv_layer.arbi_scale, ws, sid)
        lin_method.process_weights_after_loading(qkv_layer)

        x = torch.randn((2, 128), dtype=torch.bfloat16, generator=g)
        y = lin_method.apply(qkv_layer, x)
        w_cat = torch.cat([w_q, w_k, w_v], dim=0)
        s_cat = torch.cat([s_q, s_k, s_v], dim=0)
        y_ref = ak.linear_forward(x, w_cat, s_cat, codebook="w20lloyd-tb", dual_had=True)
        assert torch.equal(y, y_ref)

        # ArbiEmbeddingMethod grouped-UINT8 embedding + apply
        embed_method.create_weights(embed_layer)
        w_q8 = torch.randint(0, 256, (8, 16), dtype=torch.uint8, generator=g)
        w_min = torch.full((8, 2), -0.5, dtype=torch.bfloat16)
        w_sc = torch.full((8, 2), 0.01, dtype=torch.bfloat16)
        embed_layer.weight_q8.weight_loader(embed_layer.weight_q8, w_q8)
        embed_layer.weight_q8_min.weight_loader(embed_layer.weight_q8_min, w_min)
        embed_layer.weight_q8_scale.weight_loader(embed_layer.weight_q8_scale, w_sc)
        embed_method.process_weights_after_loading(embed_layer)
        assert embed_layer._arbi_embed_is_q8 is True

        emb_out = embed_method.embedding(embed_layer, torch.tensor([0, 3], dtype=torch.long))
        assert emb_out.shape == (2, 16)
        logits = embed_method.apply(embed_layer, torch.randn((2, 16), dtype=torch.bfloat16))
        assert logits.shape == (2, 8)

        # Explicit alias raises informative NotImplementedError until cross-format ops register
        with pytest.raises(NotImplementedError, match="gguf_arbi"):
            mod.GgufArbiQuantConfig.from_config({"quant_method": "gguf"})


def test_pyproject_declares_sglang_entry_point() -> None:
    pyproject_text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    try:
        import tomllib
    except ImportError:
        assert '[project.entry-points."sglang.srt.plugins"]' in pyproject_text
        assert 'arbi_kernels = "arbi_kernels.sglang_plugin:register"' in pyproject_text
        return
    data = tomllib.loads(pyproject_text)
    ep = data["project"]["entry-points"]
    assert ep["sglang.srt.plugins"]["arbi_kernels"] == "arbi_kernels.sglang_plugin:register"
