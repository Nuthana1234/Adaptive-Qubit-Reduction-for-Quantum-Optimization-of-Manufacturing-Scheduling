"""Tests for Phase 5 CP-SAT baseline, benchmark metrics, CSV export, and charts."""

from __future__ import annotations

from pathlib import Path

from data.dataset_loader import load_brandimarte_instance
from evaluation.benchmark_runner import run_full_benchmarks, solve_fjsp_with_cpsat
from evaluation.metrics import save_metrics_csv
from evaluation.visualization import generate_benchmark_charts


def test_cpsat_solves_mk01_optimally() -> None:
    inst = load_brandimarte_instance("mk01")
    res = solve_fjsp_with_cpsat(inst, time_limit_sec=10.0)
    assert res.status == "OPTIMAL"
    assert res.is_feasible is True
    assert res.makespan == 40
    assert len(res.schedule) == 55


def test_mk01_benchmark_pipeline_csv_and_charts(tmp_path: Path) -> None:
    rows = run_full_benchmarks(("mk01",), explicit_qubo_var_limit=5000)
    assert len(rows) == 4

    orig, static, fixed, adaptive = rows
    assert orig.quadratic_terms == 734_829
    assert adaptive.quadratic_terms == 235_087
    assert adaptive.quadratic_reduction_pct > 65.0
    assert adaptive.cpsat_makespan == 40
    assert adaptive.cpsat_feasible is True

    csv_path = save_metrics_csv(rows, tmp_path / "bench.csv")
    assert csv_path.is_file() and csv_path.stat().st_size > 100

    charts = generate_benchmark_charts(rows, output_dir=tmp_path)
    assert len(charts) == 3
    for chart in charts:
        assert chart.is_file() and chart.stat().st_size > 1000
