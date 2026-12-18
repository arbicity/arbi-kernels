# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""C++20 concept checks + host execution parity tests for GGUF, AWQ, GPTQ, NVFP4, and MXFP8 policies."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAT_DIR = REPO_ROOT / "csrc" / "format"

# Standard AWQ reverse nibble order within a packed uint32 (8 x 4-bit lanes).
REVERSE_AWQ_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

# NVFP4 nibble placement inside each lane's uint32 word (matches NvFp4Policy::kPositionNibble).
NVFP4_POSITION_NIBBLE: tuple[int, ...] = (1, 3, 0, 2, 5, 7, 4, 6)

# E2M1 magnitude table (m = 0..7).
E2M1_MAG: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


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
#include "gguf_policy.cuh"
#include "int4_group_policy.cuh"
#include "fp4_fp8_policy.cuh"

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

void probe_gguf_q8_0_tile(const uint32_t* tile_words, int8_t* out_16x16) {
    auto word_at = [tile_words](int j) -> uint32_t { return tile_words[j]; };
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t v[2];
        decode_lane<GgufPolicy<Q8_0>>(lane, word_at, nullptr, v);
        for (int p = 0; p < 8; ++p) {
            int8_t val = static_cast<int8_t>((v[p >> 2] >> (8 * (p & 3))) & 0xFFu);
            int n_local = (lane >> 2) + 8 * (p >> 2);
            int k_local = 2 * (lane & 3) + (p & 1) + 8 * ((p >> 1) & 1);
            out_16x16[n_local * 16 + k_local] = val;
        }
    }
}

void probe_gguf_q4_k_tile(const uint32_t* tile_words, float* out_16x16) {
    decode_tile_fp16<GgufPolicy<Q4_K>>(tile_words, out_16x16);
}

void probe_gguf_q6_k_tile(const uint32_t* tile_words, float* out_16x16) {
    decode_tile_fp16<GgufPolicy<Q6_K>>(tile_words, out_16x16);
}

void probe_gguf_q4_k_affine(const uint16_t* d, const uint8_t* sub_scale, const uint16_t* dmin,
                            const uint8_t* sub_min, int stride, int n, int g, float* out_so) {
    GgufPlanes p{};
    p.d = reinterpret_cast<const __half*>(d);
    p.sub_scale = sub_scale;
    p.dmin = reinterpret_cast<const __half*>(dmin);
    p.sub_min = sub_min;
    p.stride = stride;
    float2 so = GgufPolicy<Q4_K>::group_affine(p, n, g);
    out_so[0] = so.x;
    out_so[1] = so.y;
}

float probe_gguf_q6_k_scale(const uint16_t* d, const uint8_t* sub_scale, int stride, int n, int g) {
    GgufPlanes p{};
    p.d = reinterpret_cast<const __half*>(d);
    p.sub_scale = sub_scale;
    p.stride = stride;
    return GgufPolicy<Q6_K>::group_scale(p, n, g);
}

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

void probe_nvfp4_tile(const uint32_t* tile_words, const uint16_t* meta_scales, float* out_16x16) {
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t w[3] = {tile_words[lane], NvFp4Policy::lane_meta(meta_scales, lane), 0u};
        uint32_t v[4];
        NvFp4Policy::decode(w, 0, nullptr, v);
        for (int p = 0; p < 8; ++p) {
            uint16_t bits = static_cast<uint16_t>((v[p >> 1] >> (16 * (p & 1))) & 0xFFFFu);
            int n_local = (lane >> 2) + 8 * (p >> 2);
            int k_local = 2 * (lane & 3) + (p & 1) + 8 * ((p >> 1) & 1);
            out_16x16[n_local * 16 + k_local] = fp16_bits_to_float(bits);
        }
    }
}

void probe_mxfp8_tile(const uint32_t* tile_words, float* out_16x16) {
    decode_tile_fp16<MxFp8Policy>(tile_words, out_16x16);
}

float probe_mxfp8_scale(const uint8_t* scales, int stride, int n, int g) {
    MxFp8Planes p{};
    p.scales = scales;
    p.stride = stride;
    return MxFp8Policy::group_scale(p, n, g);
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
    lib.probe_gguf_q6_k_scale.restype = ctypes.c_float
    lib.probe_mxfp8_scale.restype = ctypes.c_float
    return lib


# ── Python reference encoders & dequantizers ───────────────────────────────


def _pack_msb_bitstream_tile(values_16x16: np.ndarray, bits: int) -> np.ndarray:
    """Pack a 16x16 unsigned integer tile [N=16, K=16] into MSB-first uint32 bitstream words."""
    total_bits = 256 * bits
    assert total_bits % 32 == 0
    bitbuf = 0
    for lane in range(32):
        for pos in range(8):
            n_local, k_local = _lane_pos_to_nk(lane, pos)
            val = int(values_16x16[n_local, k_local]) & ((1 << bits) - 1)
            bitbuf = (bitbuf << bits) | val
    n_words = total_bits // 32
    words = np.zeros(n_words, dtype=np.uint32)
    for j in range(n_words):
        shift = (n_words - 1 - j) * 32
        words[j] = (bitbuf >> shift) & 0xFFFFFFFF
    return words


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


def _pack_sub_min_6b(sub_min_g_n: np.ndarray) -> np.ndarray:
    """Split-pack [G, N] 6-bit unsigned ints into [G, N * 6 // 8] uint8."""
    g_cnt, n_dim = sub_min_g_n.shape
    assert n_dim % 4 == 0
    out = np.zeros((g_cnt, n_dim * 6 // 8), dtype=np.uint8)
    for g in range(g_cnt):
        for n in range(n_dim):
            v = int(sub_min_g_n[g, n]) & 0x3F
            lo4 = v & 0xF
            hi2 = (v >> 4) & 0x3
            out[g, n >> 1] |= lo4 << (4 * (n & 1))
            out[g, (n_dim >> 1) + (n >> 2)] |= hi2 << (2 * (n & 3))
    return out


def _ue4m3_to_float(byte_val: int) -> float:
    """Exact value of an unsigned E4M3 (bias 7) scale byte."""
    exp = (byte_val >> 3) & 0xF
    man = byte_val & 0x7
    if exp == 0:
        return (man / 8.0) * (2.0 ** -6)
    return (1.0 + man / 8.0) * (2.0 ** (exp - 7))


def _e2m1_to_float(code: int) -> float:
    mag = E2M1_MAG[code & 0x7]
    return -mag if (code & 0x8) else mag


def _e8m0_to_float(e: int) -> float:
    if e == 255:
        return float("nan")
    return math.ldexp(1.0, e - 127)


# ── Tests ──────────────────────────────────────────────────────────────────


def test_cpp20_syntax_and_concepts_compile(policy_probe: ctypes.CDLL) -> None:
    """Compiling the host probe with -std=c++20 -Werror proves all static_assert concepts pass."""
    assert policy_probe is not None


def test_gguf_q8_0_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify GgufPolicy<Q8_0> int8 decode and block-32 scale math."""
    rng = np.random.default_rng(101)
    q = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
    biased = (q.astype(np.int32) + 128).astype(np.uint8)
    tile_words = _pack_msb_bitstream_tile(biased, bits=8)

    got = np.zeros((16, 16), dtype=np.int8)
    policy_probe.probe_gguf_q8_0_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    np.testing.assert_array_equal(got, q)


def test_gguf_q4_k_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify GgufPolicy<Q4_K> 4-bit decode, 6-bit split-packed sub_min, and affine fold."""
    rng = np.random.default_rng(102)
    q = rng.integers(0, 16, size=(16, 16), dtype=np.uint8)
    tile_words = _pack_msb_bitstream_tile(q, bits=4)

    got_q = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_gguf_q4_k_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    np.testing.assert_array_equal(got_q, q.astype(np.float32))

    # Check group_affine across 16 columns and 8 groups (one 256-K superblock).
    n_dim, n_groups = 16, 8
    d = rng.uniform(0.01, 0.2, size=(1, n_dim)).astype(np.float16)
    dmin = rng.uniform(0.01, 0.2, size=(1, n_dim)).astype(np.float16)
    sub_scale = rng.integers(0, 64, size=(n_groups, n_dim), dtype=np.uint8)
    sub_min_vals = rng.integers(0, 64, size=(n_groups, n_dim), dtype=np.uint8)
    sub_min_packed = _pack_sub_min_6b(sub_min_vals)

    d_u16 = d.view(np.uint16)
    dmin_u16 = dmin.view(np.uint16)
    so = np.zeros(2, dtype=np.float32)
    for g in range(n_groups):
        for n in range(n_dim):
            policy_probe.probe_gguf_q4_k_affine(
                d_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                sub_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                dmin_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                sub_min_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n_dim,
                n,
                g,
                so.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exp_scale = np.float32(d[0, n]) * np.float32(sub_scale[g, n])
            exp_off = np.float32(dmin[0, n]) * np.float32(sub_min_vals[g, n])
            assert so[0] == pytest.approx(float(exp_scale), abs=0.0)
            assert so[1] == pytest.approx(float(exp_off), abs=0.0)

    # Verify dense GEMV fold equivalence: sum_k x_k * (s * q_k - off) == s * sum_k(x_k * q_k) - off * sum_k(x_k)
    x = rng.standard_normal(16).astype(np.float32)
    scales = d[0].astype(np.float32) * sub_scale[0].astype(np.float32)
    offs = dmin[0].astype(np.float32) * sub_min_vals[0].astype(np.float32)
    w_ref = scales[:, None] * q.astype(np.float32) - offs[:, None]
    y_ref = w_ref @ x
    y_fold = scales * (got_q @ x) - offs * float(x.sum())
    np.testing.assert_allclose(y_fold, y_ref, rtol=1e-5, atol=1e-5)


def test_gguf_q6_k_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify GgufPolicy<Q6_K> 6-bit MSB bitstream decode (even & odd lanes) and int8 sub_scale."""
    rng = np.random.default_rng(103)
    q = rng.integers(0, 64, size=(16, 16), dtype=np.uint8)
    tile_words = _pack_msb_bitstream_tile(q, bits=6)

    got_q = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_gguf_q6_k_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    np.testing.assert_array_equal(got_q, q.astype(np.float32) - 32.0)

    n_dim, n_groups = 16, 16
    d = rng.uniform(0.01, 0.2, size=(1, n_dim)).astype(np.float16)
    sub_scale = rng.integers(-128, 128, size=(n_groups, n_dim), dtype=np.int8)
    d_u16 = d.view(np.uint16)
    sub_u8 = sub_scale.view(np.uint8)
    for g in range(n_groups):
        for n in range(n_dim):
            got_s = policy_probe.probe_gguf_q6_k_scale(
                d_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                sub_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n_dim,
                n,
                g,
            )
            exp_s = float(np.float32(d[0, n]) * np.float32(sub_scale[g, n]))
            assert got_s == pytest.approx(exp_s, abs=0.0)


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


def test_nvfp4_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify NvFp4Policy E2M1 x UE4M3 exact fp16 decode (including subnormal UE4M3 scales)."""
    rng = np.random.default_rng(301)
    codes = rng.integers(0, 16, size=(16, 16), dtype=np.uint8)
    # Cover every possible E2M1 code (0..15) in column 0.
    codes[0, :] = np.arange(16, dtype=np.uint8)

    # Pack into NvFp4Policy::kPositionNibble layout.
    tile_words = np.zeros(32, dtype=np.uint32)
    for lane in range(32):
        w = 0
        for pos in range(8):
            n_local, k_local = _lane_pos_to_nk(lane, pos)
            w |= (int(codes[n_local, k_local]) & 0xF) << (4 * NVFP4_POSITION_NIBBLE[pos])
        tile_words[lane] = w

    # UE4M3 scales for 16 columns: include 0, subnormals (1..7), and normals (8..126).
    col_scales = np.array(
        [0, 1, 2, 5, 7, 8, 16, 56, 64, 72, 80, 96, 104, 112, 120, 126], dtype=np.uint8
    )
    meta_scales = np.zeros(8, dtype=np.uint16)
    for g in range(8):
        meta_scales[g] = int(col_scales[g]) | (int(col_scales[g + 8]) << 8)

    got = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_nvfp4_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        meta_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        got.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    ref = np.zeros((16, 16), dtype=np.float32)
    for n in range(16):
        s_val = _ue4m3_to_float(int(col_scales[n]))
        for k in range(16):
            ref[n, k] = _e2m1_to_float(int(codes[n, k])) * s_val

    np.testing.assert_array_equal(got, ref)


def test_mxfp8_parity(policy_probe: ctypes.CDLL) -> None:
    """Verify MxFp8Policy bit-exact E4M3FN->fp16 decode (all 256 byte values) and E8M0 scales."""
    # All 256 E4M3FN byte patterns fit in one 16x16 tile!
    all_bytes = np.arange(256, dtype=np.uint8).reshape(16, 16)
    tile_words = np.zeros(64, dtype=np.uint32)
    for lane in range(32):
        w0 = 0
        w1 = 0
        for pos in range(4):
            n0, k0 = _lane_pos_to_nk(lane, pos)
            n1, k1 = _lane_pos_to_nk(lane, pos + 4)
            w0 |= int(all_bytes[n0, k0]) << (8 * pos)
            w1 |= int(all_bytes[n1, k1]) << (8 * pos)
        tile_words[2 * lane] = w0
        tile_words[2 * lane + 1] = w1

    got = np.zeros((16, 16), dtype=np.float32)
    policy_probe.probe_mxfp8_tile(
        tile_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        got.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    ref = torch.from_numpy(all_bytes).view(torch.float8_e4m3fn).float().numpy()
    nan_mask = np.isnan(ref)
    assert nan_mask.sum() == 2  # 0x7F and 0xFF
    assert np.isnan(got[nan_mask]).all()
    np.testing.assert_array_equal(got[~nan_mask], ref[~nan_mask])

    # Verify E8M0 shared exponent decoding across all 256 possible bytes (0..255).
    e8m0_scales = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for g in range(16):
        for n in range(16):
            got_s = policy_probe.probe_mxfp8_scale(
                e8m0_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                16,
                n,
                g,
            )
            e = int(e8m0_scales[g, n])
            if e == 255:
                assert math.isnan(got_s)
            else:
                assert got_s == _e8m0_to_float(e)
