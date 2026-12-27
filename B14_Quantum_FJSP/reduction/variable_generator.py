"""Horizon derivation and time-indexed binary variable generation for FJSP.

Produces time-indexed decision variable candidates x_{o,m,t} from a validated
`FJSPInstance`, deriving a defensible scheduling horizon H via a deterministic
portfolio of constructive dispatching heuristics (no external solver required).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance


@dataclass(frozen=True)
class SchedulingVariable:
    """Represents a binary decision variable x_{o,m,t}."""

    var_id: int
    op_id: int
    job_id: int
    op_index: int
    op_label: str
    machine: int
    start_time: int
    processing_time: int

    @property
    def end_time(self) -> int:
        return self.start_time + self.processing_time

    @property
    def name(self) -> str:
        return f"x_{self.op_label}_M{self.machine}_t{self.start_time}"


@dataclass(frozen=True)
class ScheduledOperation:
    """Concrete scheduled assignment used to certify a constructive horizon."""

    op_id: int
    job_id: int
    op_index: int
    op_label: str
    machine: int
    start_time: int
    processing_time: int
    end_time: int


@dataclass(frozen=True)
class HorizonResult:
    """Defensible scheduling horizon and the feasible schedule certifying it."""

    horizon: int
    winning_rule: str
    rule_makespans: dict[str, int]
    certifying_schedule: tuple[ScheduledOperation, ...]
    trivial_sum_max_bound: int
    derivation_time_sec: float


# Type alias: op_id -> sorted set/list of (machine, start_time) candidates.
DomainMap = dict[int, set[tuple[int, int]]]


def _verify_constructive_schedule(
    instance: FJSPInstance, schedule: list[ScheduledOperation]
) -> int:
    """Verify assignment completeness, eligibility, precedence, and machine capacity."""
    if len(schedule) != instance.total_operations:
        raise AssertionError(
            f"Expected {instance.total_operations} scheduled ops, got {len(schedule)}."
        )

    by_op = {item.op_id: item for item in schedule}
    if len(by_op) != instance.total_operations:
        raise AssertionError("Duplicate op_id in constructive schedule.")

    for op in instance.operations:
        item = by_op[op.op_id]
        expected_p = op.processing_time_for(item.machine)
        if item.processing_time != expected_p or item.end_time != item.start_time + expected_p:
            raise AssertionError(f"Invalid processing time for {op.label}.")
        if item.start_time < 0:
            raise AssertionError(f"Negative start time for {op.label}.")

    for prev_id, next_id in instance.precedence_pairs():
        if by_op[prev_id].end_time > by_op[next_id].start_time:
            raise AssertionError(
                f"Precedence violated between op {prev_id} and {next_id}."
            )

    for m in range(instance.num_machines):
        intervals = sorted(
            (item.start_time, item.end_time)
            for item in schedule
            if item.machine == m
        )
        for idx in range(len(intervals) - 1):
            if intervals[idx][1] > intervals[idx + 1][0]:
                raise AssertionError(f"Machine {m} overlap detected.")

    return max(item.end_time for item in schedule)


def derive_scheduling_horizon(instance: FJSPInstance) -> HorizonResult:
    """Derive a tight, provably valid upper bound H using dispatching rules.

    Each dispatching rule constructs a complete feasible schedule in polynomial
    time; the minimum verified makespan across the portfolio certifies H >= C_max*.
    """
    t0 = time.perf_counter()

    rem_min_work: list[list[int]] = []
    for job in instance.jobs:
        suffix = [0] * (job.num_operations + 1)
        for idx in range(job.num_operations - 1, -1, -1):
            suffix[idx] = suffix[idx + 1] + job.operations[idx].min_processing_time
        rem_min_work.append(suffix)

    RuleKeyFn = Callable[[int, int, int, int, int, int, int], tuple[int, ...]]
    rules: dict[str, RuleKeyFn] = {
        "ect": lambda st, ct, p, rw, rw_next, j, m: (ct, p, j, m),
        "spt": lambda st, ct, p, rw, rw_next, j, m: (p, ct, j, m),
        "mwr_st": lambda st, ct, p, rw, rw_next, j, m: (st, -rw, ct, j, m),
        "mwr_only": lambda st, ct, p, rw, rw_next, j, m: (-rw, ct, p, j, m),
        "mor_ct": lambda st, ct, p, rw, rw_next, j, m: (-rw_next, ct, p, j, m),
        "slack": lambda st, ct, p, rw, rw_next, j, m: (st - rw, ct, p, j, m),
    }

    rule_makespans: dict[str, int] = {}
    best_makespan: int | None = None
    best_rule = ""
    best_schedule: list[ScheduledOperation] = []

    for rule_name, key_fn in rules.items():
        next_op = [0] * instance.num_jobs
        job_ready = [0] * instance.num_jobs
        machine_ready = [0] * instance.num_machines
        schedule: list[ScheduledOperation] = []

        for _ in range(instance.total_operations):
            best_move: tuple[tuple[int, ...], int, int, int, int, int, int] | None = None
            for job_id, op_idx in enumerate(next_op):
                job = instance.jobs[job_id]
                if op_idx >= job.num_operations:
                    continue
                op = job.operations[op_idx]
                for alt in op.alternatives:
                    st = max(job_ready[job_id], machine_ready[alt.machine])
                    ct = st + alt.processing_time
                    key = key_fn(
                        st,
                        ct,
                        alt.processing_time,
                        rem_min_work[job_id][op_idx],
                        rem_min_work[job_id][op_idx + 1],
                        job_id,
                        alt.machine,
                    )
                    if best_move is None or key < best_move[0]:
                        best_move = (
                            key,
                            op.op_id,
                            job_id,
                            op_idx,
                            alt.machine,
                            st,
                            alt.processing_time,
                        )

            assert best_move is not None
            _, op_id, job_id, op_idx, m, st, p = best_move
            ct = st + p
            job_ready[job_id] = ct
            machine_ready[m] = ct
            next_op[job_id] += 1
            schedule.append(
                ScheduledOperation(
                    op_id=op_id,
                    job_id=job_id,
                    op_index=op_idx,
                    op_label=instance.operations[op_id].label,
                    machine=m,
                    start_time=st,
                    processing_time=p,
                    end_time=ct,
                )
            )

        makespan = _verify_constructive_schedule(instance, schedule)
        rule_makespans[rule_name] = makespan
        if best_makespan is None or makespan < best_makespan:
            best_makespan = makespan
            best_rule = rule_name
            best_schedule = schedule

    assert best_makespan is not None
    trivial_bound = sum(op.max_processing_time for op in instance.operations)
    elapsed = time.perf_counter() - t0

    return HorizonResult(
        horizon=best_makespan,
        winning_rule=best_rule,
        rule_makespans=rule_makespans,
        certifying_schedule=tuple(best_schedule),
        trivial_sum_max_bound=trivial_bound,
        derivation_time_sec=elapsed,
    )


def build_initial_domains(instance: FJSPInstance, horizon: int) -> DomainMap:
    """Method A (Original): all horizon-fitting (machine, start_time) pairs.

    For each operation o, includes every eligible machine m and start time t
    satisfying 0 <= t <= horizon - p_{o,m}.
    """
    if horizon <= 0:
        raise ValueError(f"Horizon must be positive, got {horizon}.")

    domains: DomainMap = {}
    for op in instance.operations:
        op_dom: set[tuple[int, int]] = set()
        for alt in op.alternatives:
            max_start = horizon - alt.processing_time
            for t in range(0, max_start + 1):
                op_dom.add((alt.machine, t))
        domains[op.op_id] = op_dom
    return domains


def materialize_variables(
    instance: FJSPInstance, domains: DomainMap
) -> list[SchedulingVariable]:
    """Convert a DomainMap into deterministic ordered `SchedulingVariable` objects."""
    variables: list[SchedulingVariable] = []
    var_id = 0
    for op in instance.operations:
        p_lookup = {alt.machine: alt.processing_time for alt in op.alternatives}
        for machine, start_time in sorted(domains[op.op_id]):
            variables.append(
                SchedulingVariable(
                    var_id=var_id,
                    op_id=op.op_id,
                    job_id=op.job_id,
                    op_index=op.op_index,
                    op_label=op.label,
                    machine=machine,
                    start_time=start_time,
                    processing_time=p_lookup[machine],
                )
            )
            var_id += 1
    return variables


def count_domain_variables(domains: DomainMap) -> int:
    """Return total number of surviving binary variables across all operations."""
    return sum(len(dom) for dom in domains.values())


def copy_domains(domains: DomainMap) -> DomainMap:
    """Deep copy a DomainMap."""
    return {op_id: set(dom) for op_id, dom in domains.items()}
