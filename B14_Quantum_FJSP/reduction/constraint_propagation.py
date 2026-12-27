"""Constraint propagation operators and Fixed-Depth Propagation (Method C).

Implements sound domain-reduction operators for time-indexed FJSP variables:
1. Job-precedence forward & backward support propagation.
2. Machine compulsory-part (timetable) conflict pruning.
3. Single-machine preemptive-EDD capacity feasibility pruning.
"""

from __future__ import annotations

import heapq
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance
from reduction.variable_generator import (
    DomainMap,
    copy_domains,
    count_domain_variables,
)


@dataclass(frozen=True)
class PropagationRoundStats:
    """Telemetry recorded after each constraint-propagation round."""

    round_num: int
    before_vars: int
    after_vars: int
    removed_vars: int
    precedence_removed: int
    compulsory_removed: int
    edd_removed: int
    round_reduction_pct: float
    cumulative_reduction_pct: float
    round_time_sec: float
    cumulative_time_sec: float


@dataclass(frozen=True)
class PropagationResult:
    """Complete output from fixed-depth or adaptive constraint propagation."""

    method_name: str
    domains: DomainMap
    initial_variables: int
    remaining_variables: int
    total_removed: int
    reduction_pct: float
    rounds_executed: int
    converged: bool
    stop_reason: str
    total_elapsed_sec: float
    round_history: tuple[PropagationRoundStats, ...]


def edd_preemptive_feasible(
    tasks: list[tuple[int, int, int]],
    fixed_interval: tuple[int, int] | None = None,
) -> bool:
    """Event-driven Earliest Deadline First (EDD) preemptive feasibility check.

    Tests whether a set of tasks `(est, lct, duration)` can be preemptively
    scheduled on a single machine without overlapping `fixed_interval = (fs, fe)`.
    Because preemptive feasibility is a relaxation of non-preemptive scheduling,
    returning False proves no non-preemptive schedule can exist with that block.
    """
    if not tasks:
        return True

    sorted_tasks = sorted(tasks, key=lambda item: item[0])
    n_tasks = len(sorted_tasks)
    rem = [item[2] for item in sorted_tasks]

    for est, lct, p in sorted_tasks:
        if est + p > lct:
            return False

    fs, fe = fixed_interval if fixed_interval is not None else (-1, -1)
    has_block = fixed_interval is not None and fs < fe

    t = 0
    idx = 0
    pq: list[tuple[int, int]] = []

    while idx < n_tasks or pq:
        while idx < n_tasks and sorted_tasks[idx][0] <= t:
            heapq.heappush(pq, (sorted_tasks[idx][1], idx))
            idx += 1

        if pq and pq[0][0] <= t:
            return False

        if not pq:
            t = sorted_tasks[idx][0]
            continue

        if has_block and fs <= t < fe:
            t = fe
            continue

        top_lct, top_idx = pq[0]
        next_t = t + rem[top_idx]
        if top_lct < next_t:
            next_t = top_lct
        if idx < n_tasks and sorted_tasks[idx][0] < next_t:
            next_t = sorted_tasks[idx][0]
        if has_block and t < fs < next_t:
            next_t = fs

        delta = next_t - t
        rem[top_idx] -= delta
        t = next_t

        if rem[top_idx] == 0:
            heapq.heappop(pq)

    return True


def _build_proc_lookup(instance: FJSPInstance) -> dict[int, dict[int, int]]:
    return {
        op.op_id: {alt.machine: alt.processing_time for alt in op.alternatives}
        for op in instance.operations
    }


def _propagate_precedence(
    instance: FJSPInstance,
    domains: DomainMap,
    p_lookup: dict[int, dict[int, int]],
) -> int:
    """Enforce job-precedence forward and backward support on surviving domains."""
    removed = 0
    for job in instance.jobs:
        # Forward pass: predecessor's earliest completion constrains successor start.
        for idx in range(job.num_operations - 1):
            u = job.operations[idx].op_id
            v = job.operations[idx + 1].op_id
            if not domains[u] or not domains[v]:
                continue
            min_end_u = min(t + p_lookup[u][m] for (m, t) in domains[u])
            before_v = len(domains[v])
            domains[v] = {(m, t) for (m, t) in domains[v] if t >= min_end_u}
            removed += before_v - len(domains[v])

        # Backward pass: successor's latest start constrains predecessor completion.
        for idx in range(job.num_operations - 2, -1, -1):
            u = job.operations[idx].op_id
            v = job.operations[idx + 1].op_id
            if not domains[u] or not domains[v]:
                continue
            max_start_v = max(t for (_, t) in domains[v])
            before_u = len(domains[u])
            domains[u] = {
                (m, t) for (m, t) in domains[u] if t + p_lookup[u][m] <= max_start_v
            }
            removed += before_u - len(domains[u])

    return removed


def _propagate_compulsory_parts(
    instance: FJSPInstance,
    domains: DomainMap,
    p_lookup: dict[int, dict[int, int]],
) -> int:
    """Prune candidates overlapping mandatory busy intervals on forced machines."""
    removed = 0
    for m_id in range(instance.num_machines):
        compulsory_windows: list[tuple[int, int, int]] = []
        for op_id, dom in domains.items():
            if not dom:
                continue
            machines_left = {m for (m, _) in dom}
            if machines_left == {m_id}:
                p = p_lookup[op_id][m_id]
                starts = [t for (_, t) in dom]
                lst = max(starts)
                ect = min(starts) + p
                if lst < ect:
                    compulsory_windows.append((op_id, lst, ect))

        if not compulsory_windows:
            continue

        for op_id, dom in domains.items():
            if not dom or m_id not in p_lookup[op_id]:
                continue
            p = p_lookup[op_id][m_id]
            bad: set[tuple[int, int]] = set()
            for m, t in dom:
                if m != m_id:
                    continue
                end_t = t + p
                for owner_id, comp_start, comp_end in compulsory_windows:
                    if owner_id == op_id:
                        continue
                    if t < comp_end and end_t > comp_start:
                        bad.add((m, t))
                        break
            if bad:
                domains[op_id] -= bad
                removed += len(bad)

    return removed


def _propagate_machine_edd(
    instance: FJSPInstance,
    domains: DomainMap,
    p_lookup: dict[int, dict[int, int]],
) -> int:
    """Prune (m, t) candidates failing single-machine preemptive-EDD feasibility."""
    removed = 0
    for m_id in range(instance.num_machines):
        forced_ops = [
            op_id
            for op_id, dom in domains.items()
            if dom and {m for (m, _) in dom} == {m_id}
        ]
        if not forced_ops:
            continue

        forced_tasks: dict[int, tuple[int, int, int]] = {}
        for u in forced_ops:
            p = p_lookup[u][m_id]
            starts = [t for (_, t) in domains[u]]
            forced_tasks[u] = (min(starts), max(starts) + p, p)

        all_forced_list = list(forced_tasks.values())
        non_forced_cache: dict[tuple[int, int], bool] = {}

        for op_id in range(instance.total_operations):
            dom = domains[op_id]
            if not dom or m_id not in p_lookup[op_id]:
                continue
            p = p_lookup[op_id][m_id]
            is_forced = op_id in forced_tasks
            tasks = (
                [forced_tasks[u] for u in forced_ops if u != op_id]
                if is_forced
                else all_forced_list
            )
            if not tasks:
                continue

            bad: set[tuple[int, int]] = set()
            for m, t in dom:
                if m != m_id:
                    continue
                if is_forced:
                    ok = edd_preemptive_feasible(tasks, (t, t + p))
                else:
                    cache_key = (p, t)
                    ok = non_forced_cache.get(cache_key)
                    if ok is None:
                        ok = edd_preemptive_feasible(tasks, (t, t + p))
                        non_forced_cache[cache_key] = ok
                if not ok:
                    bad.add((m, t))

            if bad:
                domains[op_id] -= bad
                removed += len(bad)

    return removed


def propagate_one_round(
    instance: FJSPInstance,
    domains: DomainMap,
    p_lookup: dict[int, dict[int, int]] | None = None,
) -> tuple[int, int, int, int]:
    """Execute one full round of precedence + compulsory-part + EDD propagation."""
    lookup = p_lookup if p_lookup is not None else _build_proc_lookup(instance)
    prec_rem = _propagate_precedence(instance, domains, lookup)
    comp_rem = _propagate_compulsory_parts(instance, domains, lookup)
    edd_rem = _propagate_machine_edd(instance, domains, lookup)
    return prec_rem + comp_rem + edd_rem, prec_rem, comp_rem, edd_rem


def run_fixed_depth_propagation(
    instance: FJSPInstance,
    starting_domains: DomainMap,
    initial_variable_count: int,
    max_rounds: int = 3,
    prior_elapsed_sec: float = 0.0,
) -> PropagationResult:
    """Method C: apply a predetermined number `max_rounds` of propagation rounds."""
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}.")
    domains = copy_domains(starting_domains)
    p_lookup = _build_proc_lookup(instance)
    history: list[PropagationRoundStats] = []
    t_start = time.perf_counter()
    last_removed = 0

    for round_num in range(1, max_rounds + 1):
        r0 = time.perf_counter()
        before = count_domain_variables(domains)
        removed, prec_rem, comp_rem, edd_rem = propagate_one_round(
            instance, domains, p_lookup
        )
        after = count_domain_variables(domains)
        r_elapsed = time.perf_counter() - r0
        cum_elapsed = prior_elapsed_sec + (time.perf_counter() - t_start)

        round_pct = (removed / before * 100.0) if before > 0 else 0.0
        cum_pct = (
            (initial_variable_count - after) / initial_variable_count * 100.0
            if initial_variable_count > 0
            else 0.0
        )
        history.append(
            PropagationRoundStats(
                round_num=round_num,
                before_vars=before,
                after_vars=after,
                removed_vars=removed,
                precedence_removed=prec_rem,
                compulsory_removed=comp_rem,
                edd_removed=edd_rem,
                round_reduction_pct=round_pct,
                cumulative_reduction_pct=cum_pct,
                round_time_sec=r_elapsed,
                cumulative_time_sec=cum_elapsed,
            )
        )
        last_removed = removed

    total_elapsed = prior_elapsed_sec + (time.perf_counter() - t_start)
    remaining = count_domain_variables(domains)
    total_removed = initial_variable_count - remaining
    reduction_pct = (
        total_removed / initial_variable_count * 100.0
        if initial_variable_count > 0
        else 0.0
    )

    return PropagationResult(
        method_name=f"Fixed-Depth (k={max_rounds})",
        domains=domains,
        initial_variables=initial_variable_count,
        remaining_variables=remaining,
        total_removed=total_removed,
        reduction_pct=reduction_pct,
        rounds_executed=max_rounds,
        converged=(last_removed == 0),
        stop_reason=f"Completed fixed depth of {max_rounds} rounds",
        total_elapsed_sec=total_elapsed,
        round_history=tuple(history),
    )
