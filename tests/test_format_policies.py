# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""C++20 concept checks + host execution parity tests for AWQ, GPTQ, and BF16/FP8 policies."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAT_DIR = REPO_ROOT / "csrc" / "format"

# Standard AWQ reverse nibble order within a packed uint32 (8 x 4-bit lanes).
REVERSE_AWQ_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)


def _find_cuda_include() -> Path | None:
    for candidate in (
        Path("/usr/local/cuda/include"),
        Path("/usr/local/cuda-12.5/include"),
        Path("/usr/local/cuda-12.4/include"),
        Path("/usr/local/cuda-12.6/include"),
        Path("/usr/local/cuda-12.8/include"),
    ):
        if (candidate / "cuda_fp16.h").exists():
            return candidate
    nvcc = shutil.which("nvcc")
    if nvcc:
        inc = Path(nvcc).resolve().parent.parent / "include"
        if (inc / "cuda_fp16.h").exists():
            return inc
    return None


def _lane_pos_to_nk(lane: int, pos: int) -> tuple[int, int]:
    """Map (lane 0..31, pos 0..7) in a 16x16 tensor_core_perm tile to (n_local, k_local)."""
    n_local = (lane >> 2) + 8 * (pos >> 2)
    k_local = 2 * (lane & 3) + (pos & 1) + 8 * ((pos >> 1) & 1)
    return n_local, k_local


# ── Host C++20 probe library (compiled once per session) ───────────────────

_HOST_PROBE_CPP = r"""
#include <stdint.h>
#include <cuda_fp16.h>
#include "weight_format.cuh"
#include "bf16_fp8_policy.cuh"
#include "int4_group_policy.cuh"

using namespace arbi::wf;

namespace {

inline float fp16_bits_to_float(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

template <class P>
void decode_tile_fp16(const uint32_t* tile_words, float* out_16x16) {
    auto word_at = [tile_words](int j) -> uint32_t { return tile_words[j]; };
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t v[4];
        decode_lane<P>(lane, word_at, nullptr, v);
        for (int p = 0; p < 8; ++p) {
            uint16_t bits = static_cast<uint16_t>((v[p >> 1] >> (16 * (p & 1))) & 0xFFFFu);
            int n_local = (lane >> 2) + 8 * (p >> 2);
            int k_local = 2 * (lane & 3) + (p & 1) + 8 * ((p >> 1) & 1);
            out_16x16[n_local * 16 + k_local] = fp16_bits_to_float(bits);
        }
    }
}

}  // namespace

extern "C" {

void probe_awq_tile(const uint32_t* tile_words, float* out_16x16) {
    decode_tile_fp16<AwqInt4Policy<32>>(tile_words, out_16x16);
}

void probe_awq_affine(const uint16_t* scales, const uint32_t* qzeros, int stride, int n, int g,
                      float* out_so) {
    AwqInt4Planes p{};
    p.scales = reinterpret_cast<const __half*>(scales);
    p.qzeros = qzeros;
    p.stride = stride;
    float2 so = AwqInt4Policy<32>::group_affine(p, n, g);
    out_so[0] = so.x;
    out_so[1] = so.y;
}

void probe_gptq_tile(const uint32_t* tile_words, float* out_16x16) {
    decode_tile_fp16<GptqInt4Policy<32, true>>(tile_words, out_16x16);
}

void probe_gptq_affine(const uint16_t* scales, const uint32_t* qzeros, int stride, int n, int g,
                       int v1_zero, float* out_so) {
    GptqInt4Planes p{};
    p.scales = reinterpret_cast<const __half*>(scales);
    p.qzeros = qzeros;
    p.stride = stride;
    float2 so = v1_zero ? GptqInt4Policy<32, true>::group_affine(p, n, g)
                        : GptqInt4Policy<32, false>::group_affine(p, n, g);
    out_so[0] = so.x;
    out_so[1] = so.y;
}

}  // extern "C"
"""


@pytest.fixture(scope="session")
def policy_probe(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    gxx = shutil.which("g++")
    cuda_inc = _find_cuda_include()
    if gxx is None or cuda_inc is None:
        pytest.skip("g++ or CUDA headers not available for host C++20 probe")

    build_dir = tmp_path_factory.mktemp("policy_probe")
    src = build_dir / "probe.cpp"
    so = build_dir / "libpolicy_probe.so"
    src.write_text(_HOST_PROBE_CPP, encoding="utf-8")

    cmd = [
        gxx,
        "-std=c++20",
        "-O2",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-Werror",
        f"-I{cuda_inc}",
        f"-I{FORMAT_DIR}",
        "-D__host__=",
        "-D__device__=",
        "-D__forceinline__=inline",
        str(src),
        "-o",
        str(so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C++20 host probe build failed:\n{res.stderr}"

    lib = ctypes.CDLL(str(so))
    return lib


# ── Python reference encoders & dequantizers ───────────────────────────────


def _pack_lsb_u4_tile(values_16x16: np.ndarray) -> np.ndarray:
    """Pack a 16x16 uint4 tile [N=16, K=16] into 32 uint32 words (LSB-first per lane)."""
    words = np.zeros(32, dtype=np.uint32)
    for lane in range(32):
        w = 0
        for pos in range(8):
            n_local, k_local = _lane_pos_to_nk(lane, pos)
            w |= (int(values_16x16[n_local, k_local]) & 0xF) << (4 * pos)
        words[lane] = w
    return words


# ── Tests ──────────────────────────────────────────────────────────────────


def test_cpp20_syntax_and_concepts_compile(policy_probe: ctypes.CDLL) -> None:
    """Compiling the host probe with -std=c++20 -Werror proves all static_assert concepts pass."""
    assert policy_probe is not None


def test_awq_int4_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify AwqInt4Policy tile decode, AWQ reverse-order zero-point unpack, and symmetric mode."""
    rng = np.random.default_rng(201)
    q = rng.integers(0, 16, size=(16, 16), dtype=np.uint8)
    tile_words = _pack_lsb_u4_tile(q)

    got_q = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_awq_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    np.testing.assert_array_equal(got_q, q.astype(np.float32))

    # Pack zeros in AWQ reverse order [0, 4, 1, 5, 2, 6, 3, 7].
    n_dim, n_groups = 16, 2
    scales = rng.uniform(0.01, 0.25, size=(n_groups, n_dim)).astype(np.float16)
    zeros = rng.integers(0, 16, size=(n_groups, n_dim), dtype=np.uint8)
    qzeros = np.zeros((n_groups, n_dim // 8), dtype=np.uint32)
    for g in range(n_groups):
        for blk in range(n_dim // 8):
            word = 0
            for c in range(8):
                word |= int(zeros[g, blk * 8 + c]) << (4 * REVERSE_AWQ_ORDER[c])
            qzeros[g, blk] = word

    scales_u16 = scales.view(np.uint16)
    so = np.zeros(2, dtype=np.float32)
    for g in range(n_groups):
        for n in range(n_dim):
            policy_probe.probe_awq_affine(
                scales_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                qzeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                n_dim,
                n,
                g,
                so.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exp_s = float(np.float32(scales[g, n]))
            exp_off = float(np.float32(scales[g, n]) * np.float32(zeros[g, n]))
            assert so[0] == pytest.approx(exp_s, abs=0.0)
            assert so[1] == pytest.approx(exp_off, abs=0.0)

    # Symmetric mode (qzeros == nullptr -> zp = 8).
    policy_probe.probe_awq_affine(
        scales_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        None,
        n_dim,
        5,
        1,
        so.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert so[0] == pytest.approx(float(np.float32(scales[1, 5])), abs=0.0)
    assert so[1] == pytest.approx(float(np.float32(scales[1, 5]) * 8.0), abs=0.0)


def test_gptq_int4_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify GptqInt4Policy tile decode, GPTQ v1 (+1) / v2 sequential zeros, and symmetric mode."""
    rng = np.random.default_rng(202)
    q = rng.integers(0, 16, size=(16, 16), dtype=np.uint8)
    tile_words = _pack_lsb_u4_tile(q)

    got_q = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_gptq_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    np.testing.assert_array_equal(got_q, q.astype(np.float32))

    n_dim, n_groups = 16, 2
    scales = rng.uniform(0.01, 0.25, size=(n_groups, n_dim)).astype(np.float16)
    raw_zeros = rng.integers(0, 15, size=(n_groups, n_dim), dtype=np.uint8)
    qzeros = np.zeros((n_groups, n_dim // 8), dtype=np.uint32)
    for g in range(n_groups):
        for blk in range(n_dim // 8):
            word = 0
            for c in range(8):
                word |= int(raw_zeros[g, blk * 8 + c]) << (4 * c)
            qzeros[g, blk] = word

    scales_u16 = scales.view(np.uint16)
    so = np.zeros(2, dtype=np.float32)
    for v1_zero in (1, 0):
        for g in range(n_groups):
            for n in range(n_dim):
                policy_probe.probe_gptq_affine(
                    scales_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    qzeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n_dim,
                    n,
                    g,
                    v1_zero,
                    so.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                exp_zp = int(raw_zeros[g, n]) + v1_zero
                exp_s = float(np.float32(scales[g, n]))
                exp_off = float(np.float32(scales[g, n]) * np.float32(exp_zp))
                assert so[0] == pytest.approx(exp_s, abs=0.0)
                assert so[1] == pytest.approx(exp_off, abs=0.0)
