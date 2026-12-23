# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""CPU-only unit tests for Blackwell DC sm_100a tcgen05 NVFP4 Track A1.

Verifies:
1. Production C++20 header `csrc/moe/nvfp4/_streamk_nvfp4_tcgen05_sm100.cuh`:
   - tcgen05 SMEM descriptor bitfield encoding (start, LBO, SBO, version=1, swizzle)
   - tcgen05.mma NVFP4 instruction descriptor (idesc) bitfields (E2M1, UE4M3, M/N, sfa/sfb IDs)
   - Canonical 32x16B utccp block-16 scale-factor layout bijection & warp packing
   - TMEM column budget (<= 512 cols) and non-overlapping acc/SFA/SFB regions
   - SMEM budget (<= 227 KiB) across all (TileM, Terms) specializations
   - Host arch dispatch routing (sm_100a vs sm_80/89/90/120a & binaryVersion gate)
2. Python `arbi_kernels._build_arch` routing & coverage for `10.0a`.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

from arbi_kernels._build_arch import arch_key, device_arch_covered, parse_arch_list

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "csrc"

_CPP_HARNESS = r"""
#define ARBI_SM100_TCGEN05_HOST_ONLY 1
#include "moe/nvfp4/_streamk_nvfp4_tcgen05_sm100.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace arbi::streamk::sm100_tcgen05;

int main() {
    // 1. SMEM descriptor encoding
    {
        constexpr uint64_t d64 = make_smem_desc(0x1000u, 16u, 512u, kSwizzle64B);
        assert((d64 & 0x3FFFu) == (0x1000u >> 4));
        assert(((d64 >> 16) & 0x3FFFu) == (16u >> 4));
        assert(((d64 >> 32) & 0x3FFFu) == (512u >> 4));
        assert(((d64 >> 46) & 0x7u) == 1u);   // tcgen05 version = 1
        assert(((d64 >> 49) & 0x7u) == 0u);   // base_offset = 0
        assert(((d64 >> 52) & 0x1u) == 0u);   // lbo_mode = 0
        assert(((d64 >> 61) & 0x7u) == kSwizzle64B);

        constexpr uint64_t d128 = make_smem_desc(0x2080u, 16u, 1024u, kSwizzle128B);
        assert((d128 & 0x3FFFu) == (0x2080u >> 4));
        assert(((d128 >> 32) & 0x3FFFu) == (1024u >> 4));
        assert(((d128 >> 61) & 0x7u) == kSwizzle128B);

        constexpr uint64_t dnone = make_smem_desc(0x0040u, 16u, 128u, kSwizzleNone);
        assert(((dnone >> 61) & 0x7u) == kSwizzleNone);
    }

    // 2. NVFP4 tcgen05.mma instruction descriptor (idesc)
    {
        for (uint32_t sfa = 0; sfa < 4; ++sfa) {
            for (uint32_t sfb = 0; sfb < 4; ++sfb) {
                const uint32_t id = make_idesc_nvfp4(128, 256, sfa, sfb);
                assert(((id >> 4) & 0x3u) == sfb);
                assert(((id >> 7) & 0x7u) == 1u);    // E2M1
                assert(((id >> 10) & 0x7u) == 1u);   // E2M1
                assert(((id >> 15) & 0x1u) == 0u);   // A K-major
                assert(((id >> 16) & 0x1u) == 0u);   // B K-major
                assert(((id >> 17) & 0x3Fu) == (256u >> 3));
                assert(((id >> 23) & 0x1u) == 1u);   // UE4M3
                assert(((id >> 24) & 0x1Fu) == (128u >> 4));
                assert(((id >> 29) & 0x3u) == sfa);
            }
        }
    }

    // 3. Canonical 32x16B utccp scale-factor layout bijection (128 rows x 4 scale bytes = 512B)
    {
        std::vector<int> seen(kUtccpTileBytes, 0);
        for (int row = 0; row < 128; ++row) {
            for (int sk = 0; sk < 4; ++sk) {
                const int off = pack_sf_tile_offset(row, sk);
                assert(off >= 0 && off < kUtccpTileBytes);
                assert(off / 16 == (row & 31));      // dp = row % 32
                assert((off % 16) / 4 == (row >> 5)); // g4 = row / 32
                assert((off % 4) == sk);
                seen[off] += 1;
            }
        }
        for (int i = 0; i < kUtccpTileBytes; ++i) {
            assert(seen[i] == 1);
        }
    }

    // 4. TMEM column budget (<= 512 cols) & disjoint acc / SFA / SFB regions
    {
        static_assert(kTmemAllocCols <= kMaxTmemCols);
        static_assert(kTmemUsedCols <= kTmemAllocCols);
        std::vector<int> col_owner(kTmemAllocCols, 0);
        for (int c = 0; c < kTmemAccCols; ++c) {
            col_owner[c] = 1;
        }
        for (int slot = 0; slot < 2; ++slot) {
            for (int term = 0; term < 2; ++term) {
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t base = tmem_sfa_col(slot, term, ks);
                    assert(base >= static_cast<uint32_t>(kTmemSfaBase));
                    assert(base + 4 <= static_cast<uint32_t>(kTmemSfbBase));
                    for (uint32_t c = base; c < base + 4; ++c) {
                        assert(col_owner[c] == 0);
                        col_owner[c] = 2;
                    }
                }
            }
            for (int ks = 0; ks < 2; ++ks) {
                for (int h = 0; h < 2; ++h) {
                    const uint32_t base = tmem_sfb_col(slot, ks, h);
                    assert(base >= static_cast<uint32_t>(kTmemSfbBase));
                    assert(base + 4 <= static_cast<uint32_t>(kTmemUsedCols));
                    for (uint32_t c = base; c < base + 4; ++c) {
                        assert(col_owner[c] == 0);
                        col_owner[c] = 3;
                    }
                }
            }
        }
    }

    // 5. SMEM budget (<= 227 KiB) across all (TileM, Terms) configs
    {
        assert(sizeof(NvFp4Tcgen05Shared<32, 4, 1>) <= static_cast<size_t>(kMaxSmemBytes));
        assert(sizeof(NvFp4Tcgen05Shared<64, 4, 1>) <= static_cast<size_t>(kMaxSmemBytes));
        assert(sizeof(NvFp4Tcgen05Shared<128, 4, 1>) <= static_cast<size_t>(kMaxSmemBytes));
        assert(sizeof(NvFp4Tcgen05Shared<32, 4, 2>) <= static_cast<size_t>(kMaxSmemBytes));
        assert(sizeof(NvFp4Tcgen05Shared<64, 4, 2>) <= static_cast<size_t>(kMaxSmemBytes));
        assert(sizeof(NvFp4Tcgen05Shared<128, 4, 2>) <= static_cast<size_t>(kMaxSmemBytes));
        std::printf(
            "SMEM bytes: T1(32=%zu,64=%zu,128=%zu) T2(32=%zu,64=%zu,128=%zu) limit=%d\n",
            sizeof(NvFp4Tcgen05Shared<32, 4, 1>),
            sizeof(NvFp4Tcgen05Shared<64, 4, 1>),
            sizeof(NvFp4Tcgen05Shared<128, 4, 1>),
            sizeof(NvFp4Tcgen05Shared<32, 4, 2>),
            sizeof(NvFp4Tcgen05Shared<64, 4, 2>),
            sizeof(NvFp4Tcgen05Shared<128, 4, 2>),
            kMaxSmemBytes);
    }

    // 6. Arch dispatch routing (sm_100a only; rejects sm_80/89/90/120a & bad shapes)
    {
        for (int tm : {32, 64, 128}) {
            assert(should_dispatch_sm100_tcgen05(10, 0, 100, tm, 256, 128, 512));
            assert(should_dispatch_sm100_tcgen05(10, 0, 100, tm, 256, 128, 2048));
        }
        // Reject non-sm_100a architectures
        assert(!should_dispatch_sm100_tcgen05(8, 0, 80, 128, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(8, 9, 89, 128, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(9, 0, 90, 128, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(12, 0, 120, 128, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(10, 1, 100, 128, 256, 128, 2048));
        // Reject missing sm_100 binary image (e.g. PTX-JIT from sm_90)
        assert(!should_dispatch_sm100_tcgen05(10, 0, 90, 128, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(10, 0, 0, 128, 256, 128, 2048));
        // Reject incompatible tiles or unaligned K
        assert(!should_dispatch_sm100_tcgen05(10, 0, 100, 16, 256, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(10, 0, 100, 128, 128, 128, 2048));
        assert(!should_dispatch_sm100_tcgen05(10, 0, 100, 128, 256, 128, 128));
    }

    std::printf("ALL_SM100_TCGEN05_HOST_CHECKS_PASSED\n");
    return 0;
}
"""


def test_sm100_tcgen05_cpp_descriptors_layout_and_dispatch():
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No host C++20 compiler available")

    with tempfile.TemporaryDirectory() as tmpdir:
        src = pathlib.Path(tmpdir) / "test_sm100_tcgen05.cpp"
        exe = pathlib.Path(tmpdir) / "test_sm100_tcgen05"
        src.write_text(_CPP_HARNESS, encoding="utf-8")
        compile_res = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{CSRC_DIR}", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"Compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run_res.returncode == 0, f"Execution failed:\n{run_res.stdout}\n{run_res.stderr}"
        assert "ALL_SM100_TCGEN05_HOST_CHECKS_PASSED" in run_res.stdout


def test_sm100a_arch_list_parsing_and_coverage():
    assert parse_arch_list("10.0a") == [(10, 0, "a", False)]
    assert arch_key("8.0;8.9;9.0;10.0a;12.0a+PTX") == "80_89_90_100a_120a+PTX"
    assert device_arch_covered((10, 0), "8.0;8.6;8.9;9.0;10.0a;12.0a+PTX") is True
    assert device_arch_covered((10, 0), "8.0;8.6;8.9;9.0;12.0a+PTX") is False
    assert device_arch_covered((10, 1), "10.0a") is False
    assert device_arch_covered((12, 0), "8.0;8.6;8.9;9.0;10.0a;12.0a+PTX") is True
