"""Tests for Phase 2 variable generation, pruning, propagation, and adaptive stopping."""

from __future__ import annotations

import heapq

import pytest

from data.dataset_loader import load_brandimarte_instance
from reduction.adaptive_reduction import (
    compare_reduction_methods,
    verify_schedule_in_domains,
)
from reduction.constraint_propagation import edd_preemptive_feasible
from reduction.variable_generator import materialize_variables


def _unit_edd_reference(
    tasks: list[tuple[int, int, int]],
    fixed_interval: tuple[int, int] | None = None,
) -> bool:
    """Reference unit-time preemptive EDD implementation for differential testing."""
    blocked: set[int] = set()
    max_t = 0
    if fixed_interval is not None and fixed_interval[0] < fixed_interval[1]:
        for t in range(fixed_interval[0], fixed_interval[1]):
            blocked.add(t)
        max_t = max(max_t, fixed_interval[1])
    for est, lct, p in tasks:
        if est + p > lct:
            return False
        max_t = max(max_t, lct)
    by_est: dict[int, list[tuple[int, int, int]]] = {}
    for idx, (est, lct, p) in enumerate(tasks):
        by_est.setdefault(est, []).append((lct, p, idx))
    pq: list[tuple[int, int]] = []
    rem = {idx: p for idx, (_, _, p) in enumerate(tasks)}
    for t in range(max_t):
        for lct, _, idx in by_est.get(t, []):
            heapq.heappush(pq, (lct, idx))
        if pq and pq[0][0] <= t:
            return False
        if t in blocked:
            continue
        if pq:
            _, idx = pq[0]
            rem[idx] -= 1
            if rem[idx] == 0:
                heapq.heappop(pq)
    return len(pq) == 0


def test_event_driven_edd_matches_unit_reference() -> None:
    tasks = [(0, 12, 3), (2, 10, 4), (5, 16, 2), (8, 18, 3)]
    for block_start in range(0, 18):
        for dur in (1, 2, 4, 6):
            block = (block_start, block_start + dur)
            assert edd_preemptive_feasible(tasks, block) == _unit_edd_reference(
                tasks, block
            )


def test_mk01_phase2_reduction_and_soundness() -> None:
    inst = load_brandimarte_instance("mk01")
    h_res, rows, domains_map, prop_outputs = compare_reduction_methods(
        inst, fixed_depth_rounds=3
    )

    assert h_res.horizon == 43
    assert len(rows) == 4
    for row in rows:
        assert row.certifying_schedule_preserved is True

    # Monotonic reduction: Original > Static > Adaptive
    orig_vars = rows[0].remaining_variables
    static_vars = rows[1].remaining_variables
    fixed_vars = rows[2].remaining_variables
    adaptive_vars = rows[3].remaining_variables

    assert orig_vars > static_vars > adaptive_vars
    assert adaptive_vars == fixed_vars
    assert prop_outputs["adaptive"].converged is True
    assert prop_outputs["adaptive"].rounds_executed <= prop_outputs["fixed_depth"].rounds_executed

    vars_list = materialize_variables(inst, domains_map["adaptive"])
    assert len(vars_list) == adaptive_vars
    assert all(v.var_id == i for i, v in enumerate(vars_list))


@pytest.mark.parametrize("name", ["mk01", "mk02", "mk03", "mk04", "mk05"])
def test_all_instances_preserve_certifying_schedule(name: str) -> None:
    inst = load_brandimarte_instance(name)
    h_res, rows, domains_map, _ = compare_reduction_methods(inst, fixed_depth_rounds=3)
    assert h_res.horizon > 0
    for key, dom in domains_map.items():
        assert verify_schedule_in_domains(h_res, dom), f"{name} {key} dropped certifying op"
        assert all(len(d) > 0 for d in dom.values())
    assert rows[1].remaining_variables < rows[0].remaining_variables
    assert rows[3].remaining_variables <= rows[1].remaining_variables
