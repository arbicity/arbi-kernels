# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City
"""CPU unit tests for Hopper sm_90a WGMMA (s8->s32 zero-drain) Dense Trellis R=6..10."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CPP_TEST = ROOT / "tests" / "test_sm90_wgmma_trellis_cpu.cpp"
CSRC_DIR = ROOT / "csrc"


def _swz128(row: int, chunk: int) -> int:
    return (chunk ^ (row & 7)) << 4


def _perm_row_wgmma(c: int) -> int:
    return (((c >> 1) & 15) << 3) | (((c >> 5) & 3) << 1) | (c & 1)


def _encode_wgmma_desc_128b(smem_addr: int) -> int:
    return ((smem_addr & 0x3FFFF) >> 4) | (1 << 16) | (64 << 32) | (1 << 62)


def test_sm90_swizzle_and_descriptor_python_oracle() -> None:
    """Cross-check 128B swizzle bijection, WGMMA permutation, and descriptor fields in Python."""
    offsets = {r * 128 + _swz128(r, c >> 4) + (c & 15) for r in range(128) for c in range(128)}
    assert len(offsets) == 128 * 128

    perm = [_perm_row_wgmma(c) for c in range(128)]
    assert sorted(perm) == list(range(128))

    desc = _encode_wgmma_desc_128b(0x14000)
    assert (desc & 0x3FFF) == (0x14000 >> 4)
    assert ((desc >> 16) & 0x3FFF) == 1
    assert ((desc >> 32) & 0x3FFF) == 64
    assert ((desc >> 49) & 0x7) == 0
    assert ((desc >> 62) & 0x3) == 1


def test_sm90_wgmma_trellis_cpp_header() -> None:
    """Compile and execute the C++20 unit test directly against _streamk_trellis_sm90_math.h."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++ compiler found on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = pathlib.Path(tmp) / "test_sm90_wgmma_trellis_cpu"
        res = subprocess.run(
            [cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{CSRC_DIR}", str(CPP_TEST), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"C++ compile failed:\n{res.stdout}\n{res.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ test failed:\n{run.stdout}\n{run.stderr}"
        assert "PASS test_sm90_wgmma_trellis_cpu" in run.stdout
