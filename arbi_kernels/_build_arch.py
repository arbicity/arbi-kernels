# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Self-contained CUDA arch baking and compatibility checks (zero arbi-serve dependency)."""

from __future__ import annotations

import json
import os
import pathlib
import re

DEFAULT_ARCH_LIST = "8.0;8.6;8.9;9.0+PTX;12.0a+PTX"
_ARCH_RE = re.compile(r"^(\d+)\.(\d+)([a-z]?)(\+PTX)?$")


def parse_arch_list(arch_list: str) -> list[tuple[int, int, str, bool]]:
    """Parse a semicolon/space-separated TORCH_CUDA_ARCH_LIST string."""
    out: list[tuple[int, int, str, bool]] = []
    for raw in re.split(r"[;,\s]+", arch_list.strip()):
        if not raw:
            continue
        m = _ARCH_RE.match(raw)
        if m is None:
            raise ValueError(f"Unrecognized CUDA arch token: {raw!r}")
        out.append((int(m.group(1)), int(m.group(2)), m.group(3), bool(m.group(4))))
    return out


def arch_key(arch_list: str | None = None) -> str:
    """Canonical '_' joined SM arch key, e.g. '80_86_89_90_120+PTX'."""
    raw = (
        arch_list
        or os.environ.get("ARBI_CUDA_ARCH_LIST")
        or os.environ.get("TORCH_CUDA_ARCH_LIST", DEFAULT_ARCH_LIST)
    )
    entries = parse_arch_list(raw)
    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    return "_".join(f"{maj}{min_}{suf}{'+PTX' if ptx else ''}" for maj, min_, suf, ptx in entries)


def device_arch_covered(device_cc: tuple[int, int], baked_arch_list: str) -> bool:
    """Return True if a cubin or PTX entry in ``baked_arch_list`` covers ``device_cc``."""
    d_maj, d_min = int(device_cc[0]), int(device_cc[1])
    for maj, min_, suf, ptx in parse_arch_list(baked_arch_list):
        if ptx and suf != "a" and (d_maj, d_min) >= (maj, min_):
            return True
        if maj != d_maj:
            continue
        if suf == "a":
            if d_min == min_:
                return True
        elif d_min >= min_:
            return True
    return False


def build_jobs(default_cap: int | None = None) -> int:
    """Parallel ninja jobs bounded by container CPU affinity."""
    raw = os.environ.get("MAX_JOBS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return min(cpus, default_cap) if default_cap else max(1, cpus)


def baked_build_info() -> dict[str, object] | None:
    """Read arbi_kernels/data/build_info.json if shipped in a built wheel."""
    path = pathlib.Path(__file__).resolve().parent / "data" / "build_info.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
