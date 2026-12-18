# arbi-kernels

Parameterized CUDA inference kernels for **ARBI v4 (`w20lloyd-tb` trellis)**, **GGUF**, and **EXL3** weight formats — powered by four `arbi::wf::WeightFormat`-parameterized engines:

1. `arbi_dense_decode` — Stream-K decode ring / cold-HBM `__dp4a` GEMV / skinny MMA walk (`M = 1..64`)
2. `arbi_dense_prefill` — 128×128 & 256×128 DP + Stream-K `m16n8k32.s8` prefill GEMM
3. `arbi_moe_decode` — Cooperative routed-MoE decode (`trellis_moe_coop2`)
4. `arbi_moe_prefill` — Grouped MoE prefill GEMM

Zero dependency on `arbi-serve` (only PyTorch + CUDA). Designed to drop cleanly into `arbi-serve`, `vLLM`, `SGLang`, `transformers`, and C++ engines (`llama.cpp`).

## Format Specification

See [`FORMAT_SPEC.md`](FORMAT_SPEC.md) for the complete ARBI v4 on-disk HuggingFace safetensors layout, 20-bit tail-biting trellis (`w20lloyd-tb`), 256-entry Lloyd LUT, `H_128` Sylvester Hadamard rotation, and standalone ~30-line PyTorch reference dequantizer.

## Quickstart

```python
import arbi_kernels as ak

w = ak.dequant(w_main, w_scale, dual_had=True)
y = ak.linear_forward(x, w_main, w_scale, dual_had=True)
y_moe = ak.moe_forward(
    x, gate_up_main, gate_up_scale, down_main, down_scale, topk_ids, topk_weights
)
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
