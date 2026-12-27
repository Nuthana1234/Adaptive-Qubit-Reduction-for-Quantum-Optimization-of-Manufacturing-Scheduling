"""Evaluation metrics schemas and CSV persistence helpers."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)


@dataclass(frozen=True)
class BenchmarkMetricRow:
    """Full-benchmark evaluation metrics row across MK01-MK05."""

    instance: str
    num_jobs: int
    num_machines: int
    total_operations: int
    horizon: int
    method: str
    initial_variables: int
    remaining_variables: int
    removed_variables: int
    variable_reduction_pct: float
    quadratic_terms: int
    quadratic_reduction_pct: float
    assign_quad_terms: int
    prec_quad_terms: int
    cap_quad_terms: int
    preprocessing_rounds: int
    preprocessing_time_ms: float
    qubo_time_ms: float
    qubo_explicitly_built: bool
    logical_qubits: int
    estimated_qaoa_depth_p1: int
    estimated_qaoa_depth_p2: int
    certifying_makespan: int
    certifying_feasible: bool
    cpsat_status: str
    cpsat_makespan: int | None
    cpsat_lower_bound: float | None
    cpsat_time_sec: float
    cpsat_feasible: bool


@dataclass(frozen=True)
class QAOASliceMetricRow:
    """Metrics from AerSimulator QAOA runs on tractable real benchmark slices."""

    source_instance: str
    slice_name: str
    horizon: int
    method: str
    logical_qubits: int
    simulated_on_aer: bool
    transpiled_depth: int | None
    estimated_parallel_depth: int
    two_qubit_gates: int
    total_gates: int
    qaoa_runtime_sec: float
    feasible_shot_pct: float
    qaoa_best_makespan: int | None
    qaoa_feasible: bool
    cpsat_makespan: int | None
    cpsat_feasible: bool


def rows_to_dataframe(rows: Sequence[object]) -> pd.DataFrame:
    """Convert a sequence of dataclass metric rows to a Pandas DataFrame."""
    return pd.DataFrame([asdict(r) for r in rows])


def save_metrics_csv(rows: Sequence[object], output_path: str | Path) -> Path:
    """Save metric rows as a CSV file, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows_to_dataframe(rows)
    df.to_csv(path, index=False)
    return path
