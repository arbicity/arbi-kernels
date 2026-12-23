#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City
"""Audit CUDA SASS for IMAD* vs MMA shared-pipe contention and loop spills.

Parses ``cuobjdump --dump-sass`` output (from a ``.so``/``.cubin``/``.o`` or
``--sass-file``) and reports innermost MMA-loop and whole-kernel counts for MMA
(IMMA/HMMA/OMMA, plus async QGMMA/UTCOMMA), IMAD* breakdown (WIDE/SHL/IADD/MOV/
HI/plain), local-memory spills (STL/LDL), IMAD/MMA ratio, and Ada/GeForce-
Blackwell FMA/TC shared-pipe tax: ``2 * IMAD / (16 * MMA + 2 * IMAD)``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_ARCH_RE = re.compile(r"^\s*code\s+for\s+(sm_\w+)")
_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
_LABEL_RE = re.compile(r"^\s*(\.[A-Za-z0-9_]+)\s*:")
_INSN_RE = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(?:[{}]\s*)*(?:@!?\S+\s+)?([A-Z][A-Za-z0-9_.]*)(?:\s+(.*?))?\s*;"
)
_HEX_TARGET_RE = re.compile(r"0x([0-9a-fA-F]+)")
_LABEL_TARGET_RE = re.compile(r"`\((\.[A-Za-z0-9_]+)\)")

_IMAD_CATS = ("wide", "shl", "iadd", "mov", "hi", "plain")
_MMA_CATS = ("imma", "hmma", "omma", "qgmma", "utcomma")
_MMA_FIELD = {k.upper(): k for k in _MMA_CATS} | {"UTCMMA": "utcomma"}


@dataclasses.dataclass(frozen=True)
class Insn:
    pc: int
    mnemonic: str
    operands: str


@dataclasses.dataclass
class RegionStats:
    insns: int = 0
    imma: int = 0
    hmma: int = 0
    omma: int = 0
    qgmma: int = 0
    utcomma: int = 0
    imad_wide: int = 0
    imad_shl: int = 0
    imad_iadd: int = 0
    imad_mov: int = 0
    imad_hi: int = 0
    imad_plain: int = 0
    stl: int = 0
    ldl: int = 0

    @property
    def sync_mma(self) -> int:
        return self.imma + self.hmma + self.omma

    @property
    def async_mma(self) -> int:
        return self.qgmma + self.utcomma

    @property
    def mma_total(self) -> int:
        return self.sync_mma + self.async_mma

    @property
    def imad_total(self) -> int:
        return sum(getattr(self, f"imad_{c}") for c in _IMAD_CATS)

    @property
    def spills(self) -> int:
        return self.stl + self.ldl

    @property
    def imad_mma_ratio(self) -> float | None:
        return self.imad_total / self.mma_total if self.mma_total > 0 else None

    @property
    def shared_pipe_tax(self) -> float | None:
        if self.mma_total == 0:
            return None
        return (2 * self.imad_total) / (16 * self.mma_total + 2 * self.imad_total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insns": self.insns,
            "mma_total": self.mma_total,
            "sync_mma": self.sync_mma,
            "async_mma": self.async_mma,
            "mma_breakdown": {k: getattr(self, k) for k in _MMA_CATS},
            "imad_total": self.imad_total,
            "imad_breakdown": {c: getattr(self, f"imad_{c}") for c in _IMAD_CATS},
            "stl": self.stl,
            "ldl": self.ldl,
            "spills": self.spills,
            "imad_mma_ratio": self.imad_mma_ratio,
            "shared_pipe_tax": self.shared_pipe_tax,
        }


@dataclasses.dataclass
class KernelAudit:
    arch: str
    name: str
    whole: RegionStats
    inner_loop: RegionStats | None
    inner_loop_range: tuple[int, int] | None
    warn: bool = False
    warn_reasons: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        rng = self.inner_loop_range
        return {
            "arch": self.arch,
            "name": self.name,
            "warn": self.warn,
            "warn_reasons": list(self.warn_reasons),
            "inner_loop_range": [f"0x{rng[0]:x}", f"0x{rng[1]:x}"] if rng else None,
            "inner_loop": self.inner_loop.to_dict() if self.inner_loop else None,
            "whole_kernel": self.whole.to_dict(),
        }


def _classify_imad(mnemonic: str) -> str:
    mods = set(mnemonic.split(".")[1:])
    for cat in ("WIDE", "SHL", "IADD", "MOV", "HI"):
        if cat in mods:
            return f"imad_{cat.lower()}"
    return "imad_plain"


def _tally_region(insns: list[Insn]) -> RegionStats:
    stats = RegionStats(insns=len(insns))
    for insn in insns:
        base = insn.mnemonic.split(".", 1)[0]
        if field := _MMA_FIELD.get(base):
            setattr(stats, field, getattr(stats, field) + 1)
        elif base == "IMAD":
            field = _classify_imad(insn.mnemonic)
            setattr(stats, field, getattr(stats, field) + 1)
        elif base == "STL":
            stats.stl += 1
        elif base == "LDL":
            stats.ldl += 1
    return stats


def _find_innermost_mma_loop(
    insns: list[Insn], labels: dict[str, int]
) -> tuple[tuple[int, int], RegionStats] | None:
    candidates: list[tuple[int, int, RegionStats]] = []
    seen: set[tuple[int, int]] = set()
    for insn in insns:
        if insn.mnemonic.split(".", 1)[0] != "BRA":
            continue
        target_pc: int | None = None
        if m := _HEX_TARGET_RE.search(insn.operands):
            target_pc = int(m.group(1), 16)
        elif m := _LABEL_TARGET_RE.search(insn.operands):
            target_pc = labels.get(m.group(1))
        if target_pc is None or target_pc > insn.pc or (target_pc, insn.pc) in seen:
            continue
        seen.add((target_pc, insn.pc))
        stats = _tally_region([i for i in insns if target_pc <= i.pc <= insn.pc])
        if stats.mma_total > 0:
            candidates.append((target_pc, insn.pc, stats))
    if not candidates:
        return None
    innermost = [
        c
        for c in candidates
        if not any(
            (o[0], o[1]) != (c[0], c[1]) and c[0] <= o[0] and o[1] <= c[1] for o in candidates
        )
    ]
    best = min(innermost, key=lambda c: (-c[2].mma_total, c[1] - c[0], c[0]))
    return (best[0], best[1]), best[2]


def parse_sass(
    text: str,
    *,
    kernel_regex: str | None = None,
    arch_filter: str | None = None,
    warn_imad_ratio: float = 0.5,
) -> list[KernelAudit]:
    """Parse ``cuobjdump --dump-sass`` text into per-kernel audit records."""
    k_pat = re.compile(kernel_regex) if kernel_regex else None
    arch, name = "unknown", None
    insns: list[Insn] = []
    labels: dict[str, int] = {}
    pending: list[str] = []
    raw: list[tuple[str, str, list[Insn], dict[str, int]]] = []

    def _flush() -> None:
        nonlocal name, insns, labels, pending
        if name is not None and insns:
            raw.append((arch, name, insns, labels))
        name, insns, labels, pending = None, [], {}, []

    for line in text.splitlines():
        if m := _ARCH_RE.match(line):
            _flush()
            arch = m.group(1)
        elif m := _FUNC_RE.match(line):
            _flush()
            name = m.group(1)
        elif name is not None:
            if m := _LABEL_RE.match(line):
                pending.append(m.group(1))
            elif m := _INSN_RE.match(line):
                pc = int(m.group(1), 16)
                for lbl in pending:
                    labels[lbl] = pc
                pending.clear()
                insns.append(Insn(pc=pc, mnemonic=m.group(2), operands=m.group(3) or ""))
    _flush()

    results: list[KernelAudit] = []
    for k_arch, k_name, k_insns, k_labels in raw:
        if (arch_filter and k_arch != arch_filter) or (k_pat and not k_pat.search(k_name)):
            continue
        whole = _tally_region(k_insns)
        found = _find_innermost_mma_loop(k_insns, k_labels)
        loop_range, loop_stats = found if found else (None, None)
        primary = loop_stats or whole
        reasons: list[str] = []
        if primary.imad_mma_ratio is not None and primary.imad_mma_ratio >= warn_imad_ratio:
            reasons.append(f"imad/mma={primary.imad_mma_ratio:.2f}>={warn_imad_ratio:.2f}")
        if loop_stats and loop_stats.spills > 0:
            reasons.append(
                f"loop_spills={loop_stats.spills}(STL={loop_stats.stl},LDL={loop_stats.ldl})"
            )
        results.append(
            KernelAudit(k_arch, k_name, whole, loop_stats, loop_range, bool(reasons), reasons)
        )
    return results


def dump_sass_from_binary(binary: Path, arch: str | None = None) -> str:
    """Invoke ``cuobjdump --dump-sass`` on ``binary`` and return stdout."""
    cmd = ["cuobjdump", "--dump-sass", *(["--arch", arch] if arch else []), str(binary)]
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except FileNotFoundError as exc:
        raise RuntimeError("cuobjdump not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        msg = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"cuobjdump failed (rc={exc.returncode}): {msg}") from exc


def _fmt_row(arch: str, scope: str, s: RegionStats, tail: str = "") -> str:
    tag = (
        " [async]"
        if s.async_mma and not s.sync_mma
        else (f" (+{s.async_mma}async)" if s.async_mma else "")
    )
    ratio = f"{s.imad_mma_ratio:.2f}" if s.imad_mma_ratio is not None else "n/a"
    tax = f"{s.shared_pipe_tax * 100:.1f}%" if s.shared_pipe_tax is not None else "n/a"
    brk = ",".join(f"{c}={getattr(s, f'imad_{c}')}" for c in _IMAD_CATS if getattr(s, f"imad_{c}"))
    sp = f"{s.stl}/{s.ldl}"
    return (
        f"{arch:<8} {scope:<10} {f'{s.mma_total}{tag}':>12} {s.imad_total:>6} "
        f"{ratio:>7} {tax:>8} {sp:>9}  {(brk or '-'):<28}" + (f" {tail}" if tail else "")
    )


def format_report(audits: list[KernelAudit], warn_imad_ratio: float) -> str:
    if not audits:
        return "No matching CUDA kernels found."
    sep = "-" * 116
    lines = [
        f"SASS IMAD vs MMA Audit (warn: IMAD/MMA >= {warn_imad_ratio:.2f} or loop spills > 0)",
        sep,
        f"{'Arch':<8} {'Scope':<10} {'MMA':>12} {'IMAD':>6} {'Ratio':>7} {'PipeTax':>8} "
        f"{'STL/LDL':>9}  {'IMAD Breakdown':<28} Kernel",
        sep,
    ]
    for a in audits:
        flag = f" [WARN: {'; '.join(a.warn_reasons)}]" if a.warn else ""
        if a.inner_loop is not None:
            lines.append(_fmt_row(a.arch, "inner-loop", a.inner_loop, f"{a.name}{flag}"))
            lines.append(_fmt_row("", "whole", a.whole))
        else:
            lines.append(_fmt_row(a.arch, "whole", a.whole, f"{a.name}{flag}"))
    lines.extend([sep, f"Audited {len(audits)} kernel(s); {sum(a.warn for a in audits)} flagged."])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit CUDA SASS for IMAD* vs MMA contention & spills.")
    p.add_argument("target", nargs="?", type=Path, help="Path to .so, .cubin, or .o binary")
    p.add_argument("--sass-file", type=Path, help="Pre-dumped cuobjdump --dump-sass text file")
    p.add_argument("--kernel", help="Regex filter on kernel function name")
    p.add_argument("--arch", help="Target SM architecture filter (e.g. sm_89, sm_120a)")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    p.add_argument("--warn-imad-ratio", type=float, default=0.5, help="Warn if IMAD/MMA >= value")
    p.add_argument("--fail-on-warn", action="store_true", help="Exit 1 when any kernel is flagged")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if bool(args.target) == bool(args.sass_file):
        print("error: provide exactly one of <target> or --sass-file", file=sys.stderr)
        return 2
    src = args.sass_file or args.target
    if not src.is_file():
        print(f"error: file not found: {src}", file=sys.stderr)
        return 2
    try:
        sass_text = (
            src.read_text(encoding="utf-8", errors="replace")
            if args.sass_file
            else dump_sass_from_binary(src, arch=args.arch)
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    audits = parse_sass(
        sass_text,
        kernel_regex=args.kernel,
        arch_filter=args.arch,
        warn_imad_ratio=args.warn_imad_ratio,
    )
    if args.as_json:
        payload = {
            "warn_imad_ratio": args.warn_imad_ratio,
            "kernels": [a.to_dict() for a in audits],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(audits, args.warn_imad_ratio))
    return 1 if (args.fail_on_warn and any(a.warn for a in audits)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
