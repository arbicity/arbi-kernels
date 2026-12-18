# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
"""Optional observability callbacks so callers (e.g. arbi-serve) can plug in telemetry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DispatchHooks:
    """Zero-overhead optional callbacks invoked on kernel dispatch.

    External engines leave ``hooks=None`` (no-op). ``arbi-serve`` passes its
    ``numerics_census`` / ``flag_truth`` counters here without creating a
    dependency from ``arbi-kernels`` back to ``arbi-serve``.
    """

    on_kernel_site: Callable[[str, str, str], None] | None = None
    on_dispatch: Callable[[str], None] | None = None

    def record_site(self, site: str, weights: str, acts: str) -> None:
        if self.on_kernel_site is not None:
            self.on_kernel_site(site, weights, acts)

    def record_dispatch(self, path: str) -> None:
        if self.on_dispatch is not None:
            self.on_dispatch(path)
