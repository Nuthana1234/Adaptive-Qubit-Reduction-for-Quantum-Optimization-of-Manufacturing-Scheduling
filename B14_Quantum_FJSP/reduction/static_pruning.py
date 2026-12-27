"""Static feasibility pruning (Method B) for time-indexed FJSP variables.

Applies job-level earliest-start (ES) and latest-start (LS) bounds derived
from predecessor and successor minimum processing times within a horizon H.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance
from reduction.variable_generator import DomainMap, count_domain_variables


@dataclass(frozen=True)
class StaticPruningResult:
    """Output and timing summary of static feasibility pruning."""

    domains: DomainMap
    initial_variables: int
    remaining_variables: int
    removed_variables: int
    reduction_pct: float
    elapsed_sec: float


def compute_static_time_windows(
    instance: FJSPInstance, horizon: int
) -> dict[int, tuple[int, int]]:
    """Compute (earliest_start, latest_completion) bounds per operation."""
    windows: dict[int, tuple[int, int]] = {}
    for job in instance.jobs:
        n = job.num_operations
        es = [0] * n
        for idx in range(1, n):
            es[idx] = es[idx - 1] + job.operations[idx - 1].min_processing_time

        succ_min = [0] * n
        for idx in range(n - 2, -1, -1):
            succ_min[idx] = (
                succ_min[idx + 1] + job.operations[idx + 1].min_processing_time
            )

        for idx, op in enumerate(job.operations):
            windows[op.op_id] = (es[idx], horizon - succ_min[idx])
    return windows


def apply_static_pruning(
    instance: FJSPInstance,
    initial_domains: DomainMap,
    horizon: int,
) -> StaticPruningResult:
    """Remove (machine, start_time) candidates outside static [ES, LS] bounds."""
    t0 = time.perf_counter()
    initial_count = count_domain_variables(initial_domains)
    windows = compute_static_time_windows(instance, horizon)

    pruned: DomainMap = {}
    for op in instance.operations:
        es, lct = windows[op.op_id]
        p_lookup = {alt.machine: alt.processing_time for alt in op.alternatives}
        pruned[op.op_id] = {
            (m, t)
            for (m, t) in initial_domains[op.op_id]
            if es <= t <= lct - p_lookup[m]
        }

    elapsed = time.perf_counter() - t0
    remaining = count_domain_variables(pruned)
    removed = initial_count - remaining
    reduction_pct = (removed / initial_count * 100.0) if initial_count > 0 else 0.0

    return StaticPruningResult(
        domains=pruned,
        initial_variables=initial_count,
        remaining_variables=remaining,
        removed_variables=removed,
        reduction_pct=reduction_pct,
        elapsed_sec=elapsed,
    )
