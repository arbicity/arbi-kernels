# ARBI v4 Weight Format Specification (`w20lloyd-tb` Trellis)

> **Status:** Draft v4.0 (codebook 3 — `w20lloyd-tb` tail-biting 20-bit 2D trellis)  
> **License:** Apache-2.0  
> **Reference implementation:** `arbi_serve/weight_quant/arbi/{format.py,_format_unpack.py,_trellis_w20.py,_trellis_wide.py}`

---

## 1. Overview

ARBI v4 is a self-contained, safetensors-based weight quantization format for dense and Mixture-of-Experts (MoE) LLMs. Every quantized weight matrix is encoded as **16×16 self-contained 2D trellis tiles** in the rotated Sylvester Hadamard domain (`H_128`), with a single FP16 per-output-row scale and **zero** per-group sub-scales.

Key properties:
- **Rates:** `R ∈ {4..12}` bits per 2D weight pair → exact `0.5 * R` bits/weight (`2.0` to `6.0` bpw in `0.5` bpw steps). Codebook 3 (`w20lloyd-tb`) covers `R ∈ {6..10}` (`3.0` to `5.0` bpw); out-of-range rates fall back to codebook 2 (`gauss256w`, `R ∈ {6..12}`) or codebook 1 (`gauss256`, `R ∈ {4..12}`).
- **Exact int8 operands:** Every decoded weight is an exact `int8 ∈ [-120, 121]`, feeding 1-MMA `m16n8k32.s8` / `__dp4a` with exact `int32` accumulation (or FP16/BF16 MMA via `arbi::wf::WeightFormat`).
- **Dual-Hadamard (`H_128`) rotation:** Normalized 128×128 Sylvester Hadamard `H_128` along `K` (always) and along `N` (when `dual_had = 1`, i.e., `N % 128 == 0`), with per-row FP16 `arbi_scale` applied *after* `H_128_N`.

---

## 2. On-Disk HuggingFace Safetensors Layout

An ARBI checkpoint is a standard HuggingFace model directory containing:

```text
<checkpoint>/
├── config.json                       # includes "quantization_config"
├── model.safetensors.index.json      # standard HF shard map (or single model.safetensors)
├── model-00001-of-NNNNN.safetensors  # quantized linear/MoE planes + verbatim tensors
├── arbi_manifest.json                # optional per-tensor summary (mode, shape, bytes)
└── tokenizer*.json / generation_config.json / chat_template.jinja
```

### 2.1 `config.json` `quantization_config`

```json
{
  "quantization_config": {
    "quant_method": "arbi",
    "version": 1,
    "effective_bpw": 3.512,
    "default_mode": "trellis_2d_l16_r7",
    "codebook": "w20lloyd-tb",
    "hadamard_block": 128,
    "ignore": [
      "model.layers.0.mlp.gate"
    ],
    "original_quantization_config": {}
  }
}
```

- `quant_method`: `"arbi"`.
- `codebook`: `"w20lloyd-tb"` (ID `3`), `"gauss256w"` (`2`), `"gauss256"` (`1`), or `"ih4"` (`0`).
- `hadamard_block`: `128` (normalized Sylvester `H_128` block size).
- `ignore`: list of linear prefixes kept unquantized (e.g., routers, norms, small linears).
- If `lm_head` is quantized separately from tied embeddings, `tie_word_embeddings` is set to `false`.

### 2.2 Verbatim Tensors (Unquantized)

- **`embed_tokens.weight`**: Stored **verbatim in `bfloat16`** (`[vocab_size, hidden_size]`, default `embed_dtype="bf16"` for exact 16-bit host/device embedding lookups).
- **Norms, biases, routers** (`*norm*.weight`, `*.gate.weight`, `*.bias`): Stored verbatim in original dtype (BF16/FP16/FP32).

### 2.3 Per-Linear Quantized Tensors

For each quantized linear `<prefix>.weight` of logical shape `[N, K]` (requiring `N % 16 == 0`, `K % 128 == 0`; and `N % 128 == 0` when `dual_had = 1`), the checkpoint replaces `<prefix>.weight` with:

| Safetensors Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `<prefix>.arbi_main` | `[N // 16, K // 16, 16 * R]` | `uint8` | Bit-packed 16×16 trellis tiles (`16 * R` bytes/tile, always 16B `uint4`-aligned) |
| `<prefix>.arbi_scale` | `[N]` | `float16` | Per-output-row scale `s_n` (applied after `H_128_N` when `dual_had=1`) |
| `<prefix>.arbi_meta` | `[5]` | `int32` | `[mode_id, N, K, dual_had, codebook_id]` |

Optional rotation sign/scale vectors (`su`, `sv`):
- In the unified `arbi::wf::WeightFormat` model (`y = out_scale * R_out(W_q · R_in(in_scale * x))`):
  - **`su` (`in_scale`)**: Omitted / identity (`nullptr`) for standard ARBI v4 trellis checkpoints (input equalization is folded into the preceding RMSNorm or skipped); if present as `<prefix>.su` (`[K]` FP16), multiply along `K` before `R_in` (equivalently `W[:, k] *= su[k]`).
  - **`sv` (`out_scale`)**: For ARBI v4, per-row scaling is carried directly by `<prefix>.arbi_scale` (`[N]` FP16) applied *after* `H_128_N`. If a separate `<prefix>.sv` (`[N]` FP16) sign/scale vector is present, it multiplies elementwise with `arbi_scale` after `H_128_N`.
  - *(Note: EXL3 checkpoints under the same kernel engine supply explicit `suh` `[K]` and `svh` `[N]` FP16 vectors.)*

### 2.4 `arbi_meta` Encoding (`int32[5]`)

| Index | Field | Values |
| :---: | :--- | :--- |
| `0` | `mode_id` | `13` (`R=4`), `14` (`R=5`), `6` (`R=6`), `7` (`R=7`), `8` (`R=8`), `9` (`R=9`), `10` (`R=10`), `11` (`R=11`), `12` (`R=12`) |
| `1` | `N` | Output features (`N % 16 == 0`) |
| `2` | `K` | Input features (`K % 128 == 0`) |
| `3` | `dual_had` | `0` = input-only `H_128` on `K`; `1` = Dual-`H_128` on both `K` and `N` |
| `4` | `codebook_id` | `0` = `ih4`, `1` = `gauss256`, `2` = `gauss256w`, `3` = `w20lloyd-tb` |

*(Rate `R` is also directly recoverable from `arbi_main.shape[-1] // 16` without host-syncing `arbi_meta`.)*

### 2.5 MoE 3D Expert Layout

MoE layers store experts either as stacked 3D tensors (e.g., `<layer>.mlp.experts.gate_up_proj.*`, `<layer>.mlp.experts.down_proj.*`) or per-expert 2D tensors (`<layer>.mlp.experts.<e>.{gate,up,down}_proj.*`) stacked at load time along axis 0:

| Tensor | 3D MoE Shape | Dtype |
| :--- | :--- | :--- |
| `<prefix>.arbi_main` | `[E, N // 16, K // 16, 16 * R]` | `uint8` |
| `<prefix>.arbi_scale` | `[E, N]` | `float16` |
| `<prefix>.arbi_meta` | `[5]` | `int32` (`[mode_id, N, K, dual_had, codebook_id]`) |

For fused `gate_up_proj`, `N = 2 * intermediate_size` with `gate` in `[0 : I]` and `up` in `[I : 2I]`.

---

## 3. Exact Bit-Packing & 20-Bit Tail-Biting Trellis (`w20lloyd-tb`)

### 3.1 16×16 Tile Geometry & Bitstream Layout

Each quantized weight matrix `[..., N, K]` is partitioned into `(N // 16) × (K // 16)` self-contained **16×16 tiles** in row-major tile order `(nt, kt)`:
- Inside tile `(nt, kt)`, the 256 weights are ordered row-major as **128 2D pairs** indexed by `step ∈ {0, 1, ..., 127}`:
  - Row inside tile: `r = step // 8 ∈ [0..15]`
  - Pair column inside tile: `c = step % 8 ∈ [0..7]`
  - Weight coordinates: `(16 * nt + r, 16 * kt + 2 * c)` and `(16 * nt + r, 16 * kt + 2 * c + 1)`.
- Each step stores an `R`-bit unsigned symbol `sym[step] ∈ [0, 2^R - 1]`.
- The 128 symbols are packed **little-endian (LSB-first)** into a contiguous bitstream of `128 * R` bits = `16 * R` bytes = `4 * R` `uint32` words:
  - `sym[step]` occupies bit range `[step * R, (step + 1) * R)` in the tile's bitstream.

### 3.2 20-Bit Tail-Biting Window (`W = 20`, `RING = true`)

At step `step ∈ {0..127}`, the 20-bit window `win[step] ∈ [0, 2^20 - 1]` consists of the **20 stored bits ending at bit `(step + 1) * R`**:
- Bit range: `[bit_start, bit_end)` where `bit_end = (step + 1) * R` and `bit_start = bit_end - 20`.
- **Tail-biting wrap (`RING = true`)**: When `bit_start < 0` (the first steps of the tile), negative bit indices wrap circularly modulo `128 * R` to the tile's trailing bits:
  ```text
  bit_idx = (bit_start + b) mod (128 * R),   for b = 0..19
  ```
  Equivalently, prepend the tile's last 4 bytes (`tile_bytes[-4:]`) before byte 0 of the tile and offset all bit indices by `+32`.
- The newest `R`-bit symbol `sym[step]` sits in the **top `R` bits** `[20 - R, 20)` of `win[step]`; the preceding `20 - R` state bits sit in the low bits `[0, 20 - R)`.

### 3.3 Hash Function & 256-Entry Lloyd LUT

Given the 20-bit unsigned window `win ∈ [0, 0xFFFFF]`:

```text
MUL = 0x3C51F050   (uint32; note low 4 bits are 0 -> K << 4)
ADD = 0x85EBCA77   (uint32)

h   = (win * MUL + ADD) mod 2^32
q0  = W20_LUT[(h >> 24) & 0xFF]     # weight at (r, 2*c)
q1  = W20_LUT[(h >> 16) & 0xFF]     # weight at (r, 2*c + 1)
```

`W20_LUT` is a fixed 256-entry ascending `int8` table (RMS = `38.28`, range `[-120, 121]`):

```text
[-120, -101,  -90,  -84,  -80,  -77,  -74,  -72,  -70,  -68,  -66,  -64,  -63,  -62,  -60,  -59,
  -58,  -57,  -55,  -54,  -53,  -52,  -51,  -51,  -50,  -49,  -48,  -47,  -46,  -46,  -45,  -44,
  -43,  -43,  -42,  -41,  -41,  -40,  -39,  -39,  -38,  -37,  -37,  -36,  -36,  -35,  -35,  -34,
  -33,  -33,  -32,  -32,  -31,  -31,  -30,  -30,  -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,
  -25,  -25,  -24,  -24,  -24,  -23,  -23,  -22,  -22,  -21,  -21,  -20,  -20,  -20,  -19,  -19,
  -18,  -18,  -18,  -17,  -17,  -16,  -16,  -15,  -15,  -15,  -14,  -14,  -13,  -13,  -13,  -12,
  -12,  -12,  -11,  -11,  -10,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,   -7,   -7,   -6,
   -6,   -5,   -5,   -5,   -4,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,   -1,    0,
    0,    1,    1,    1,    2,    2,    2,    3,    3,    4,    4,    4,    5,    5,    5,    6,
    6,    7,    7,    7,    8,    8,    8,    9,    9,   10,   10,   10,   11,   11,   12,   12,
   12,   13,   13,   13,   14,   14,   15,   15,   15,   16,   16,   17,   17,   18,   18,   18,
   19,   19,   20,   20,   20,   21,   21,   22,   22,   23,   23,   24,   24,   24,   25,   25,
   26,   26,   27,   27,   28,   28,   29,   29,   30,   30,   31,   31,   32,   32,   33,   33,
   34,   35,   35,   36,   36,   37,   37,   38,   39,   39,   40,   41,   41,   42,   43,   43,
   44,   45,   46,   46,   47,   48,   49,   50,   51,   51,   52,   53,   54,   55,   57,   58,
   59,   60,   62,   63,   64,   66,   68,   70,   72,   74,   77,   80,   84,   90,  101,  121]
```

### 3.4 Hadamard Rotation & Reconstruction Formula

Let `H_128` be the orthonormal 128×128 Sylvester Hadamard matrix (`H_0 = [1]`, `H_{2m} = [[H_m, H_m], [H_m, -H_m]]`, scaled by `1 / sqrt(128) = 0.088388347648f`, symmetric and orthogonal: `H_128 = H_128^T = H_128^{-1}`), applied blockwise to every 128-element slice.

*(Note: The trellis tiles are **16×16**; the Hadamard transform block size is **128×128** (`H_128`, 7 butterfly stages). An `H_128` block spans 8 tiles along `K` and 8 tiles along `N`.)*

Given decoded `int8` matrix `Q ∈ Z^{N × K}` and `s = arbi_scale.float() ∈ R^N`:
- **`dual_had = 1` (default when `N % 128 == 0`):**
  ```text
  W = diag(s) · H_128_N · Q · H_128_K
  ```
  At inference: `y = s ⊙ H_128_N( (H_128_K(x)) · Q^T )` (zero per-weight scale in the inner loop).
- **`dual_had = 0` (input-only rotation):**
  ```text
  W = (diag(s) · Q) · H_128_K
  ```
  At inference: `y = s ⊙ ( (H_128_K(x)) · Q^T )`.

---

## 4. Verified Standalone PyTorch Reference Dequantizer

The following ~30-line standalone PyTorch function has **zero external dependencies** (only `math` and `torch`) and was verified against `arbi_serve.weight_quant.arbi.format.unpack_weight_tensor` across 20 test cases (2D `[256, 256]` and 3D MoE `[4, 256, 256]`, `R ∈ {6, 7, 8, 9, 10}`, `dual_had ∈ {False, True}`) with **`0.000000` max absolute error**.

```python
import math
import torch

W20_MUL = 0x3C51F050
W20_ADD = 0x85EBCA77
W20_LUT = torch.tensor([
    -120, -101, -90, -84, -80, -77, -74, -72, -70, -68, -66, -64, -63, -62, -60, -59,
    -58, -57, -55, -54, -53, -52, -51, -51, -50, -49, -48, -47, -46, -46, -45, -44,
    -43, -43, -42, -41, -41, -40, -39, -39, -38, -37, -37, -36, -36, -35, -35, -34,
    -33, -33, -32, -32, -31, -31, -30, -30, -29, -29, -28, -28, -27, -27, -26, -26,
    -25, -25, -24, -24, -24, -23, -23, -22, -22, -21, -21, -20, -20, -20, -19, -19,
    -18, -18, -18, -17, -17, -16, -16, -15, -15, -15, -14, -14, -13, -13, -13, -12,
    -12, -12, -11, -11, -10, -10, -10, -9, -9, -8, -8, -8, -7, -7, -7, -6,
    -6, -5, -5, -5, -4, -4, -4, -3, -3, -2, -2, -2, -1, -1, -1, 0,
    0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12,
    12, 13, 13, 13, 14, 14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 18,
    19, 19, 20, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 24, 25, 25,
    26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32, 32, 33, 33,
    34, 35, 35, 36, 36, 37, 37, 38, 39, 39, 40, 41, 41, 42, 43, 43,
    44, 45, 46, 46, 47, 48, 49, 50, 51, 51, 52, 53, 54, 55, 57, 58,
    59, 60, 62, 63, 64, 66, 68, 70, 72, 74, 77, 80, 84, 90, 101, 121,
], dtype=torch.int8)

@torch.no_grad()
def dequant_arbi_w20lloyd_tb(
    w_main: torch.Tensor,            # [..., N//16, K//16, 16*R] uint8
    w_scale: torch.Tensor,           # [..., N] float16
    *,
    dual_had: bool = True,
    su: torch.Tensor | None = None,  # optional [..., K] float16
    sv: torch.Tensor | None = None,  # optional [..., N] float16
) -> torch.Tensor:                   # [..., N, K] float32
    *lead, nt, kt, tile_bytes = w_main.shape
    r_bits, dev = tile_bytes // 16, w_main.device
    u8 = w_main.reshape(-1, tile_bytes).to(torch.int64)
    buf = torch.cat([u8[:, -4:], u8, u8.new_zeros((u8.shape[0], 1))], dim=1)
    end = (torch.arange(128, device=dev) + 1) * r_bits + 32
    byte, sh = (end - 20) >> 3, (end - 20) & 7
    word = buf[:, byte] | (buf[:, byte + 1] << 8) | (buf[:, byte + 2] << 16) | (buf[:, byte + 3] << 24)
    win = (word >> sh) & 0xFFFFF
    h = (win * W20_MUL + W20_ADD) & 0xFFFFFFFF
    lut = W20_LUT.to(dev)
    q = torch.stack([lut[h >> 24], lut[(h >> 16) & 0xFF]], dim=-1).float()
    w = q.reshape(*lead, nt, kt, 16, 16).movedim(-3, -2).reshape(*lead, nt * 16, kt * 16)
    H = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    H = H / math.sqrt(128.0)
    n_out, k_in = nt * 16, kt * 16
    if dual_had:
        w = (H @ (w.reshape(*lead, n_out, k_in // 128, 128) @ H).reshape(*lead, n_out // 128, 128, k_in)).reshape(*lead, n_out, k_in)
        w = w * w_scale.float().unsqueeze(-1)
    else:
        w = ((w * w_scale.float().unsqueeze(-1)).reshape(*lead, n_out, k_in // 128, 128) @ H).reshape(*lead, n_out, k_in)
    if su is not None:
        w = w * su.float().unsqueeze(-2)
    if sv is not None:
        w = w * sv.float().unsqueeze(-1)
    return w
```
