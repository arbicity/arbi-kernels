# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City
"""Unit tests for scripts/sass_imad_audit.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "sass_imad_audit", REPO / "scripts" / "sass_imad_audit.py"
)
assert _SPEC and _SPEC.loader
audit = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit
_SPEC.loader.exec_module(audit)

SM89_SASS = """\
Fatbin elf code:
================
arch = sm_89
code version = [1,7]
host = linux
compile_size = 64bit

        code for sm_89
                Function : _Z18gemm_sm89_high_imadPKhS0_Pfiii
        .headerflags    @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM89"
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;                /* 0x00000a00ff017624 */
        /*0010*/                   IMAD.WIDE.U32 R2, R4, R5, c[0x0][0x160] ;              /* 0x0000580004027625 */
        /*0020*/                   LDG.E R10, [R2.64] ;                                   /* 0x00000000020a7981 */
        /*0030*/                   IMAD.SHL.U32 R12, R6, 0x4, RZ ;                        /* 0x00000004060c7824 */
        /*0040*/                   IMAD.IADD R13, R13, 0x1, R14 ;                         /* 0x000000010d0d7824 */
        /*0050*/                   IMAD.HI.U32 R15, R6, 0xaaaaaaab, RZ ;                  /* 0xaaaaaaab060f7824 */
        /*0060*/                   IMAD R16, R6, R7, R8 ;                                 /* 0x0000000706107224 */
        /*0070*/                   STL.E [R1+0x10], R16 ;                                 /* 0x0000100001107387 */
        /*0080*/                   HMMA.16816.F32 R20, R10, R12, R20 ;                    /* 0x0000000c0a14723c */
        /*0090*/                   HMMA.16816.F32 R24, R10, R12, R24 ;                    /* 0x0000000c0a18723c */
        /*00a0*/                   LDL.E R16, [R1+0x10] ;                                 /* 0x0000100001107983 */
        /*00b0*/               @P0 BRA 0x30 ;                                             /* 0xfffffff700000947 */
        /*00c0*/              @!P1 BRA 0x20 ;                                             /* 0xfffffff500008947 */
        /*00d0*/                   STG.E [R2.64], R20 ;                                   /* 0x0000000002147986 */
        /*00e0*/                   EXIT ;                                                 /* 0x000000000000794d */
"""

SM120A_SASS = """\
        code for sm_120a
                Function : _Z19nvfp4_sm120a_cleanPKjS0_Pfii
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;                /* 0x00000a00ff017624 */
        /*0010*/                   IMAD.WIDE.U32 R4, R2, R3, c[0x0][0x160] ;              /* 0x0000580002047625 */
        .L_x_loop:
        /*0020*/                   OMMA.16864.F32.E2M1.E2M1.SF.16 R8, R4, R6, R8 ;        /* 0x000000060408723c */
        /*0030*/                   OMMA.16864.F32.E2M1.E2M1.SF.16 R12, R4, R6, R12 ;      /* 0x00000006040c723c */
        /*0040*/                   OMMA.16864.F32.E2M1.E2M1.SF.16 R16, R4, R6, R16 ;      /* 0x000000060410723c */
        /*0050*/                   OMMA.16864.F32.E2M1.E2M1.SF.16 R20, R4, R6, R20 ;      /* 0x000000060414723c */
        /*0060*/                   IMAD.IADD R2, R2, 0x1, R3 ;                            /* 0x0000000102027824 */
        /*0070*/               @P0 BRA `(.L_x_loop) ;                                     /* 0xfffffffa00000947 */
        /*0080*/                   EXIT ;                                                 /* 0x000000000000794d */

                Function : _Z19async_tcgen05_sm120aPKjPf
        /*0000*/                   UTCOMMA.128x128x32 R4, R6, R8 ;                        /* 0x0000000000000000 */
        /*0010*/                   QGMMA.64x128x32.F32.E4M3.E4M3 R10, R12, R14 ;          /* 0x0000000000000000 */
        /*0020*/               @P0 BRA 0x0 ;                                              /* 0x0000000000000947 */
        /*0030*/                   EXIT ;                                                 /* 0x000000000000794d */
"""


def test_sm89_innermost_loop_imad_breakdown_and_spills():
    audits = audit.parse_sass(SM89_SASS, warn_imad_ratio=0.5)
    assert len(audits) == 1
    k = audits[0]
    assert k.arch == "sm_89"
    assert k.name == "_Z18gemm_sm89_high_imadPKhS0_Pfiii"
    # Innermost backward loop is [0x30, 0xb0], strictly inside outer [0x20, 0xc0]
    assert k.inner_loop_range == (0x30, 0xB0)
    assert k.inner_loop is not None
    loop = k.inner_loop
    assert loop.mma_total == 2
    assert loop.hmma == 2
    assert loop.imad_total == 4
    assert loop.imad_shl == 1
    assert loop.imad_iadd == 1
    assert loop.imad_hi == 1
    assert loop.imad_plain == 1
    assert loop.imad_wide == 0
    assert loop.imad_mov == 0
    assert loop.stl == 1
    assert loop.ldl == 1
    assert loop.spills == 2
    assert loop.imad_mma_ratio == pytest.approx(2.0)
    # 2*4 / (16*2 + 2*4) = 8 / 40 = 0.20
    assert loop.shared_pipe_tax == pytest.approx(0.20)
    assert k.warn is True
    assert any("imad/mma=2.00>=0.50" in r for r in k.warn_reasons)
    assert any("loop_spills=2" in r for r in k.warn_reasons)

    # Whole kernel includes prologue IMAD.MOV and IMAD.WIDE
    assert k.whole.imad_total == 6
    assert k.whole.imad_mov == 1
    assert k.whole.imad_wide == 1


def test_sm120a_label_loop_and_async_mma():
    audits = audit.parse_sass(SM120A_SASS, warn_imad_ratio=0.5)
    assert len(audits) == 2

    clean, async_k = audits
    assert clean.arch == "sm_120a"
    assert clean.inner_loop_range == (0x20, 0x70)
    assert clean.inner_loop is not None
    assert clean.inner_loop.omma == 4
    assert clean.inner_loop.imad_total == 1
    assert clean.inner_loop.imad_iadd == 1
    assert clean.inner_loop.spills == 0
    assert clean.inner_loop.imad_mma_ratio == pytest.approx(0.25)
    assert clean.warn is False

    assert async_k.inner_loop is not None
    assert async_k.inner_loop.async_mma == 2
    assert async_k.inner_loop.utcomma == 1
    assert async_k.inner_loop.qgmma == 1
    assert async_k.inner_loop.sync_mma == 0
    report = audit.format_report(audits, 0.5)
    assert "[async]" in report


def test_cli_json_filters_and_exit_codes(tmp_path, capsys):
    sass_file = tmp_path / "dump.sass"
    sass_file.write_text(SM89_SASS + "\n" + SM120A_SASS, encoding="utf-8")

    # JSON output + arch filter
    rc = audit.main(["--sass-file", str(sass_file), "--arch", "sm_120a", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["kernels"]) == 2
    assert all(k["arch"] == "sm_120a" for k in data["kernels"])

    # Kernel regex filter + --fail-on-warn triggers exit 1 on high-IMAD sm_89 kernel
    rc = audit.main(
        [
            "--sass-file",
            str(sass_file),
            "--kernel",
            "high_imad",
            "--warn-imad-ratio",
            "0.5",
            "--fail-on-warn",
        ]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "[WARN:" in out

    # Clean sm_120a kernel passes --fail-on-warn with exit 0
    rc = audit.main(
        [
            "--sass-file",
            str(sass_file),
            "--kernel",
            "nvfp4_sm120a_clean",
            "--warn-imad-ratio",
            "0.5",
            "--fail-on-warn",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # Missing file -> exit 2
    rc = audit.main(["--sass-file", str(tmp_path / "missing.sass")])
    assert rc == 2
    assert "not found" in capsys.readouterr().err

    # Neither target nor --sass-file -> exit 2
    rc = audit.main([])
    assert rc == 2
    assert "exactly one" in capsys.readouterr().err
