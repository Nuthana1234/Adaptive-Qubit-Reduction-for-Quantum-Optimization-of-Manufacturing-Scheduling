"""Schedule feasibility validator for Flexible Job-Shop Scheduling."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance


@dataclass(frozen=True)
class ScheduleEntry:
    """A single scheduled operation assignment."""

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


@dataclass(frozen=True)
class ScheduleValidationResult:
    """Detailed feasibility report for a decoded FJSP schedule."""

    is_feasible: bool
    makespan: int | None
    assignment_valid: bool
    eligibility_valid: bool
    precedence_valid: bool
    machine_capacity_valid: bool
    horizon_valid: bool
    errors: tuple[str, ...]

    def format_summary(self) -> str:
        status = "FEASIBLE" if self.is_feasible else "INFEASIBLE"
        lines = [
            f"Schedule Validation [{status}] (makespan={self.makespan}):",
            f"  Assignment complete : {self.assignment_valid}",
            f"  Machine eligibility : {self.eligibility_valid}",
            f"  Job precedence      : {self.precedence_valid}",
            f"  Machine capacity    : {self.machine_capacity_valid}",
            f"  Horizon bounds      : {self.horizon_valid}",
        ]
        for err in self.errors:
            lines.append(f"  [ERROR] {err}")
        return "\n".join(lines)


def validate_schedule(
    instance: FJSPInstance,
    entries: list[ScheduleEntry] | tuple[ScheduleEntry, ...],
    horizon: int | None = None,
) -> ScheduleValidationResult:
    """Validate assignment, eligibility, precedence, machine capacity, and horizon."""
    errors: list[str] = []

    by_op: dict[int, list[ScheduleEntry]] = {}
    for entry in entries:
        by_op.setdefault(entry.op_id, []).append(entry)

    missing_ops = [
        op.label for op in instance.operations if op.op_id not in by_op
    ]
    duplicate_ops = [
        instance.operations[op_id].label
        for op_id, op_entries in by_op.items()
        if len(op_entries) > 1
    ]
    unknown_ops = [
        op_id
        for op_id in by_op
        if op_id < 0 or op_id >= instance.total_operations
    ]

    if missing_ops:
        errors.append(f"Unassigned operations ({len(missing_ops)}): {missing_ops[:10]}")
    if duplicate_ops:
        errors.append(
            f"Multiply-assigned operations ({len(duplicate_ops)}): {duplicate_ops[:10]}"
        )
    if unknown_ops:
        errors.append(f"Unknown operation IDs: {unknown_ops[:10]}")

    assignment_valid = not (missing_ops or duplicate_ops or unknown_ops)

    eligibility_errors: list[str] = []
    horizon_errors: list[str] = []
    single_by_op: dict[int, ScheduleEntry] = {}

    for op_id, op_entries in by_op.items():
        if op_id < 0 or op_id >= instance.total_operations:
            continue
        op = instance.operations[op_id]
        for entry in op_entries:
            try:
                expected_p = op.processing_time_for(entry.machine)
            except KeyError:
                eligibility_errors.append(
                    f"{op.label} assigned to ineligible M{entry.machine}"
                )
                continue
            if entry.processing_time != expected_p:
                eligibility_errors.append(
                    f"{op.label} on M{entry.machine} has p={entry.processing_time}, expected {expected_p}"
                )
            if entry.start_time < 0:
                horizon_errors.append(
                    f"{op.label} has negative start_time={entry.start_time}"
                )
            if horizon is not None and entry.end_time > horizon:
                horizon_errors.append(
                    f"{op.label} ends at {entry.end_time} > horizon {horizon}"
                )
        if len(op_entries) == 1:
            single_by_op[op_id] = op_entries[0]

    errors.extend(eligibility_errors)
    errors.extend(horizon_errors)
    eligibility_valid = len(eligibility_errors) == 0
    horizon_valid = len(horizon_errors) == 0

    precedence_errors: list[str] = []
    for pred_id, succ_id in instance.precedence_pairs():
        if pred_id in single_by_op and succ_id in single_by_op:
            pred = single_by_op[pred_id]
            succ = single_by_op[succ_id]
            if pred.end_time > succ.start_time:
                precedence_errors.append(
                    f"{pred.op_label} ends at {pred.end_time} > "
                    f"{succ.op_label} start {succ.start_time}"
                )
    errors.extend(precedence_errors)
    precedence_valid = len(precedence_errors) == 0

    capacity_errors: list[str] = []
    for m_id in range(instance.num_machines):
        m_entries = sorted(
            (e for e in entries if e.machine == m_id),
            key=lambda e: (e.start_time, e.end_time, e.op_id),
        )
        for idx in range(len(m_entries) - 1):
            cur = m_entries[idx]
            nxt = m_entries[idx + 1]
            if cur.end_time > nxt.start_time:
                capacity_errors.append(
                    f"M{m_id} overlap: {cur.op_label} [{cur.start_time},{cur.end_time}) "
                    f"vs {nxt.op_label} [{nxt.start_time},{nxt.end_time})"
                )
    errors.extend(capacity_errors)
    machine_capacity_valid = len(capacity_errors) == 0

    makespan = max((e.end_time for e in entries), default=None)
    is_feasible = (
        assignment_valid
        and eligibility_valid
        and precedence_valid
        and machine_capacity_valid
        and horizon_valid
    )

    return ScheduleValidationResult(
        is_feasible=is_feasible,
        makespan=makespan,
        assignment_valid=assignment_valid,
        eligibility_valid=eligibility_valid,
        precedence_valid=precedence_valid,
        machine_capacity_valid=machine_capacity_valid,
        horizon_valid=horizon_valid,
        errors=tuple(errors),
    )
