# arbi-kernels

Universal `WeightFormat`-parameterized CUDA inference kernels for **ARBI v4 (`w20lloyd-tb` trellis)**, **GGUF**, **EXL3**, **AWQ/GPTQ**, **NVFP4/FP4**, and **MXFP8/FP8** — powered by four generalized engines (replacing Marlin and per-format kernel silos):

1. `arbi_dense_decode` — low-batch (`M = 1..64`) dense tensor-core decode
2. `arbi_dense_prefill` — high-batch dense Stream-K prefill GEMM
3. `arbi_moe_decode` — fused routed-MoE decode
4. `arbi_moe_prefill` — fused grouped routed-MoE prefill GEMM

Adding a new weight format requires only a single `WeightFormat` policy header (`csrc/format/<format>_policy.cuh`), with zero new GEMM or MoE kernel bodies. Zero dependency on `arbi-serve` (only PyTorch + CUDA). Designed to drop cleanly into `arbi-serve`, `vLLM`, `SGLang`, `transformers`, and C++ engines (`llama.cpp`).

## Format Specification

See [`FORMAT_SPEC.md`](FORMAT_SPEC.md) for the complete ARBI v4 on-disk HuggingFace safetensors layout, 20-bit tail-biting trellis (`w20lloyd-tb`), 256-entry Lloyd LUT, `H_128` Sylvester Hadamard rotation, and standalone ~30-line PyTorch reference dequantizer.

## Requirements

- Linux x86_64 (Ubuntu `>= 24.04` / glibc `>= 2.39`)
- Python `>= 3.12` (prebuilt `cp312-abi3` Stable ABI wheels for Python 3.12+)
- CUDA `>= 13.0` (prebuilt `cu130`, `cu132`, and `cu134` wheels)
- PyTorch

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
