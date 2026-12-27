"""Standardized loader and validator for Brandimarte FJSP benchmark datasets.

This module parses JSON (and optionally cross-checks TXT) Brandimarte benchmark
instances into an immutable, standardized internal representation shared across
variable reduction, QUBO formulation, QAOA optimization, validation, and
benchmark evaluation modules.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

# Known Brandimarte (1993) benchmark structural properties (0-indexed machines).
KNOWN_BRANDIMARTE_SPECS: dict[str, dict[str, int]] = {
    "mk01": {"num_jobs": 10, "num_machines": 6, "total_operations": 55},
    "mk02": {"num_jobs": 10, "num_machines": 6, "total_operations": 58},
    "mk03": {"num_jobs": 15, "num_machines": 8, "total_operations": 150},
    "mk04": {"num_jobs": 15, "num_machines": 8, "total_operations": 90},
    "mk05": {"num_jobs": 15, "num_machines": 4, "total_operations": 106},
}


@dataclass(frozen=True)
class MachineAlternative:
    """An eligible machine assignment and its processing duration for an operation."""

    machine: int
    processing_time: int


@dataclass(frozen=True)
class Operation:
    """A single manufacturing operation belonging to a job."""

    op_id: int
    job_id: int
    op_index: int
    label: str
    alternatives: tuple[MachineAlternative, ...]

    @property
    def eligible_machines(self) -> tuple[int, ...]:
        """Return tuple of eligible 0-indexed machine IDs."""
        return tuple(alt.machine for alt in self.alternatives)

    @property
    def min_processing_time(self) -> int:
        """Minimum processing time across eligible machines."""
        return min(alt.processing_time for alt in self.alternatives)

    @property
    def max_processing_time(self) -> int:
        """Maximum processing time across eligible machines."""
        return max(alt.processing_time for alt in self.alternatives)

    def processing_time_for(self, machine: int) -> int:
        """Return processing time on the given machine, or raise KeyError."""
        for alt in self.alternatives:
            if alt.machine == machine:
                return alt.processing_time
        raise KeyError(
            f"Machine {machine} is not eligible for operation {self.label}."
        )


@dataclass(frozen=True)
class Job:
    """An ordered sequence of operations subject to linear precedence."""

    job_id: int
    operations: tuple[Operation, ...]

    @property
    def num_operations(self) -> int:
        return len(self.operations)

    @property
    def min_work_content(self) -> int:
        """Lower bound on job duration assuming fastest machine per operation."""
        return sum(op.min_processing_time for op in self.operations)

    @property
    def max_work_content(self) -> int:
        """Sum of worst-case processing times across the job's operations."""
        return sum(op.max_processing_time for op in self.operations)


@dataclass(frozen=True)
class ValidationReport:
    """Results of structural, TXT/JSON consistency, and benchmark checks."""

    instance_name: str
    passed: bool
    checks: tuple[tuple[str, bool, str], ...] = field(default_factory=tuple)

    def format_report(self) -> str:
        lines = [
            f"Validation Report for {self.instance_name.upper()} "
            f"[{'PASSED' if self.passed else 'FAILED'}]:"
        ]
        for name, ok, detail in self.checks:
            status = "PASS" if ok else "FAIL"
            lines.append(f"  [{status}] {name}: {detail}")
        return "\n".join(lines)


@dataclass(frozen=True)
class FJSPInstance:
    """Standardized internal representation of an FJSP benchmark instance."""

    name: str
    num_jobs: int
    num_machines: int
    jobs: tuple[Job, ...]
    operations: tuple[Operation, ...]
    source_path: str
    machine_index_base: int = 0
    has_explicit_horizon: bool = False
    validation_report: ValidationReport | None = None

    @property
    def total_operations(self) -> int:
        return len(self.operations)

    def precedence_pairs(self) -> list[tuple[int, int]]:
        """Return (predecessor_op_id, successor_op_id) pairs within every job."""
        pairs: list[tuple[int, int]] = []
        for job in self.jobs:
            for idx in range(len(job.operations) - 1):
                pairs.append(
                    (job.operations[idx].op_id, job.operations[idx + 1].op_id)
                )
        return pairs

    def summary(self) -> dict[str, Any]:
        """Compute descriptive dataset statistics without assuming a horizon."""
        alt_counts = [len(op.alternatives) for op in self.operations]
        proc_times = [
            alt.processing_time
            for op in self.operations
            for alt in op.alternatives
        ]
        return {
            "instance": self.name.upper(),
            "num_jobs": self.num_jobs,
            "num_machines": self.num_machines,
            "total_operations": self.total_operations,
            "ops_per_job": [job.num_operations for job in self.jobs],
            "total_machine_alternatives": sum(alt_counts),
            "min_alternatives_per_op": min(alt_counts),
            "max_alternatives_per_op": max(alt_counts),
            "avg_alternatives_per_op": round(sum(alt_counts) / len(alt_counts), 2),
            "min_processing_time": min(proc_times),
            "max_processing_time": max(proc_times),
            "total_min_work_content": sum(job.min_work_content for job in self.jobs),
            "total_max_work_content": sum(job.max_work_content for job in self.jobs),
            "machine_index_base": self.machine_index_base,
            "has_explicit_horizon": self.has_explicit_horizon,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tabular view of every operation's eligible machines and times."""
        rows: list[dict[str, Any]] = []
        for op in self.operations:
            pairs_str = ", ".join(
                f"M{alt.machine}:{alt.processing_time}" for alt in op.alternatives
            )
            machines_str = ", ".join(str(alt.machine) for alt in op.alternatives)
            rows.append(
                {
                    "Op ID": op.op_id,
                    "Job": op.job_id,
                    "Op Index": op.op_index,
                    "Label": op.label,
                    "Eligible Machines": machines_str,
                    "Machine:Time": pairs_str,
                    "Num Alts": len(op.alternatives),
                    "Min Time": op.min_processing_time,
                    "Max Time": op.max_processing_time,
                }
            )
        return pd.DataFrame(rows)

    def format_table(self, max_rows: int | None = None) -> str:
        """Render a readable fixed-width table of operations and alternatives."""
        df = self.to_dataframe()
        if max_rows is not None:
            df = df.head(max_rows)
        return df.to_string(index=False)


def parse_fjsp_txt(txt_path: str | Path) -> dict[str, Any]:
    """Parse a standard Brandimarte `.txt` file into the JSON-equivalent dict.

    Format:
        Line 0: <num_jobs> <num_machines> [optional avg_machines_per_op]
        Lines 1..num_jobs: <num_ops> (<num_alts> <machine> <proc_time>...)*
    """
    path = Path(txt_path)
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"TXT dataset file is empty: {path}")

    header = [int(tok) for tok in lines[0].split()]
    if len(header) < 2:
        raise ValueError(f"Invalid TXT header in {path}: {lines[0]!r}")
    num_jobs, num_machines = header[0], header[1]

    if len(lines) - 1 != num_jobs:
        raise ValueError(
            f"Expected {num_jobs} job lines in {path}, found {len(lines) - 1}."
        )

    jobs: list[list[list[dict[str, int]]]] = []
    for job_idx, line in enumerate(lines[1:]):
        tokens = [int(tok) for tok in line.split()]
        cursor = 0
        num_ops = tokens[cursor]
        cursor += 1
        ops: list[list[dict[str, int]]] = []
        for op_idx in range(num_ops):
            num_alts = tokens[cursor]
            cursor += 1
            alts: list[dict[str, int]] = []
            for _ in range(num_alts):
                if cursor + 1 >= len(tokens):
                    raise ValueError(
                        f"Truncated machine/time pair at job {job_idx}, op {op_idx} in {path}."
                    )
                machine = tokens[cursor]
                processing = tokens[cursor + 1]
                cursor += 2
                alts.append({"machine": machine, "processing": processing})
            ops.append(alts)
        if cursor != len(tokens):
            raise ValueError(
                f"Trailing tokens on job {job_idx} line in {path}: {tokens[cursor:]}"
            )
        jobs.append(ops)

    return {"machines": num_machines, "jobs": jobs}


def _validate_raw_data(
    raw: dict[str, Any],
    instance_name: str,
    txt_raw: dict[str, Any] | None = None,
) -> ValidationReport:
    """Run structural, indexing, TXT-consistency, and benchmark spec checks."""
    checks: list[tuple[str, bool, str]] = []

    has_keys = (
        isinstance(raw, dict)
        and isinstance(raw.get("machines"), int)
        and not isinstance(raw.get("machines"), bool)
        and raw["machines"] > 0
        and isinstance(raw.get("jobs"), list)
        and len(raw["jobs"]) > 0
    )
    checks.append(
        (
            "JSON top-level schema",
            has_keys,
            f"machines={raw.get('machines')}, jobs={len(raw.get('jobs', []))}"
            if isinstance(raw, dict)
            else "Invalid root object",
        )
    )
    if not has_keys:
        return ValidationReport(instance_name, False, tuple(checks))

    num_machines: int = raw["machines"]
    raw_jobs: list[Any] = raw["jobs"]

    no_horizon_key = "horizon" not in raw and "makespan" not in raw
    checks.append(
        (
            "No assumed scheduling horizon in raw JSON",
            no_horizon_key,
            "Dataset provides jobs and processing times only; horizon must be derived in Phase 2.",
        )
    )

    observed_machines: set[int] = set()
    invalid_machine_refs: list[str] = []
    invalid_proc_times: list[str] = []
    duplicate_machines: list[str] = []
    empty_ops_or_jobs: list[str] = []
    total_ops = 0

    for j_idx, job_ops in enumerate(raw_jobs):
        if not isinstance(job_ops, list) or len(job_ops) == 0:
            empty_ops_or_jobs.append(f"J{j_idx}")
            continue
        for o_idx, alts in enumerate(job_ops):
            total_ops += 1
            if not isinstance(alts, list) or len(alts) == 0:
                empty_ops_or_jobs.append(f"J{j_idx}_O{o_idx}")
                continue
            seen_m: set[int] = set()
            for alt in alts:
                m = alt.get("machine") if isinstance(alt, dict) else None
                p = alt.get("processing") if isinstance(alt, dict) else None
                if (
                    not isinstance(m, int)
                    or isinstance(m, bool)
                    or m < 0
                    or m >= num_machines
                ):
                    invalid_machine_refs.append(f"J{j_idx}_O{o_idx}:m={m}")
                else:
                    observed_machines.add(m)
                    if m in seen_m:
                        duplicate_machines.append(f"J{j_idx}_O{o_idx}:m={m}")
                    seen_m.add(m)
                if not isinstance(p, int) or isinstance(p, bool) or p <= 0:
                    invalid_proc_times.append(f"J{j_idx}_O{o_idx}:p={p}")

    checks.append(
        (
            "Non-empty jobs and operations",
            len(empty_ops_or_jobs) == 0,
            "All jobs and operations non-empty"
            if not empty_ops_or_jobs
            else f"Empty entries: {empty_ops_or_jobs}",
        )
    )
    checks.append(
        (
            "0-indexed machine range [0, num_machines - 1]",
            len(invalid_machine_refs) == 0
            and bool(observed_machines)
            and min(observed_machines) == 0,
            f"Observed machine IDs: {sorted(observed_machines)} in [0, {num_machines - 1}]"
            if not invalid_machine_refs and observed_machines
            else f"Out-of-range or missing machines: {invalid_machine_refs}",
        )
    )
    checks.append(
        (
            "Unique eligible machines per operation",
            len(duplicate_machines) == 0,
            "No duplicate machines within any operation"
            if not duplicate_machines
            else f"Duplicates: {duplicate_machines}",
        )
    )
    checks.append(
        (
            "Positive integer processing times",
            len(invalid_proc_times) == 0,
            "All processing times > 0"
            if not invalid_proc_times
            else f"Invalid processing times: {invalid_proc_times}",
        )
    )

    if txt_raw is not None:
        exact_match = raw == txt_raw
        checks.append(
            (
                "JSON vs TXT exact consistency",
                exact_match,
                "JSON matches TXT across jobs, machines, operations, machine IDs, and processing times."
                if exact_match
                else "Mismatch detected between JSON and TXT representations.",
            )
        )

    spec = KNOWN_BRANDIMARTE_SPECS.get(instance_name.lower())
    if spec is not None:
        spec_ok = (
            len(raw_jobs) == spec["num_jobs"]
            and num_machines == spec["num_machines"]
            and total_ops == spec["total_operations"]
        )
        checks.append(
            (
                f"Known Brandimarte {instance_name.upper()} specification",
                spec_ok,
                f"jobs={len(raw_jobs)} (expected {spec['num_jobs']}), "
                f"machines={num_machines} (expected {spec['num_machines']}), "
                f"operations={total_ops} (expected {spec['total_operations']})",
            )
        )

    all_passed = all(ok for _, ok, _ in checks)
    return ValidationReport(instance_name, all_passed, tuple(checks))


def load_fjsp_json(
    json_path: str | Path,
    txt_path: str | Path | None = None,
    validate: bool = True,
) -> FJSPInstance:
    """Load an FJSP JSON file into a standardized `FJSPInstance`.

    Args:
        json_path: Path to the benchmark `.json` file.
        txt_path: Optional path to the companion `.txt` file for cross-checking.
            If omitted and a `.txt` file with the same stem exists beside the
            JSON file, it is automatically checked.
        validate: When True, runs structural, TXT-consistency, and benchmark
            validation checks and raises ValueError if any check fails.
    """
    j_path = Path(json_path)
    if not j_path.is_file():
        raise FileNotFoundError(f"JSON dataset not found: {j_path}")

    raw = json.loads(j_path.read_text(encoding="utf-8"))
    instance_name = j_path.stem.lower()

    resolved_txt: Path | None = Path(txt_path) if txt_path is not None else None
    if resolved_txt is None:
        candidate = j_path.with_suffix(".txt")
        if candidate.is_file():
            resolved_txt = candidate

    txt_raw = parse_fjsp_txt(resolved_txt) if resolved_txt is not None else None
    report = _validate_raw_data(raw, instance_name, txt_raw=txt_raw)

    if validate and not report.passed:
        raise ValueError(
            f"Dataset validation failed for {j_path}:\n{report.format_report()}"
        )

    jobs: list[Job] = []
    all_ops: list[Operation] = []
    global_op_id = 0

    for job_id, raw_job_ops in enumerate(raw["jobs"]):
        job_ops: list[Operation] = []
        for op_index, raw_alts in enumerate(raw_job_ops):
            alts = tuple(
                MachineAlternative(
                    machine=int(alt["machine"]),
                    processing_time=int(alt["processing"]),
                )
                for alt in raw_alts
            )
            op = Operation(
                op_id=global_op_id,
                job_id=job_id,
                op_index=op_index,
                label=f"J{job_id}_O{op_index}",
                alternatives=alts,
            )
            job_ops.append(op)
            all_ops.append(op)
            global_op_id += 1
        jobs.append(Job(job_id=job_id, operations=tuple(job_ops)))

    return FJSPInstance(
        name=instance_name,
        num_jobs=len(jobs),
        num_machines=int(raw["machines"]),
        jobs=tuple(jobs),
        operations=tuple(all_ops),
        source_path=str(j_path.resolve()),
        machine_index_base=0,
        has_explicit_horizon=False,
        validation_report=report,
    )


def load_brandimarte_instance(
    instance_name: str = "mk01",
    datasets_dir: str | Path | None = None,
    validate: bool = True,
) -> FJSPInstance:
    """Load a named Brandimarte instance (e.g., 'mk01') from `Datasets/`."""
    base_dir = (
        Path(datasets_dir)
        if datasets_dir is not None
        else Path(__file__).resolve().parent.parent / "Datasets"
    )
    stem = instance_name.lower()
    return load_fjsp_json(
        json_path=base_dir / f"{stem}.json",
        txt_path=base_dir / f"{stem}.txt",
        validate=validate,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Load and validate Brandimarte FJSP JSON/TXT benchmark datasets."
    )
    parser.add_argument(
        "--instance",
        default="mk01",
        help="Benchmark instance name (mk01..mk05). Default: mk01.",
    )
    parser.add_argument(
        "--datasets-dir",
        default=None,
        help="Optional path to Datasets directory.",
    )
    args = parser.parse_args()

    instance = load_brandimarte_instance(
        instance_name=args.instance,
        datasets_dir=args.datasets_dir,
        validate=True,
    )
    summary = instance.summary()

    print("=" * 72)
    print(f"Brandimarte FJSP Benchmark Instance: {summary['instance']}")
    print("=" * 72)
    print(f"Source file          : {instance.source_path}")
    print(f"Jobs                 : {summary['num_jobs']}")
    print(f"Machines             : {summary['num_machines']} (0-indexed: M0..M{summary['num_machines'] - 1})")
    print(f"Total operations     : {summary['total_operations']}")
    print(f"Operations per job   : {summary['ops_per_job']}")
    print(
        f"Alternatives / op    : min={summary['min_alternatives_per_op']}, "
        f"max={summary['max_alternatives_per_op']}, "
        f"avg={summary['avg_alternatives_per_op']} "
        f"(total={summary['total_machine_alternatives']})"
    )
    print(
        f"Processing time range: [{summary['min_processing_time']}, "
        f"{summary['max_processing_time']}]"
    )
    print(f"Explicit horizon     : {summary['has_explicit_horizon']} (not provided by dataset)")
    print()

    if instance.validation_report is not None:
        print(instance.validation_report.format_report())
        print()

    print("Operations, Eligible Machines, and Processing Times:")
    print("-" * 72)
    print(instance.format_table())


if __name__ == "__main__":
    _main()
