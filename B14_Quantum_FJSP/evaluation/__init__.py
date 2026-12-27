"""Benchmark execution, metrics collection, and visualization."""

from typing import Any

__all__ = [
    "BenchmarkMetricRow",
    "CPSATResult",
    "QAOASliceMetricRow",
    "generate_benchmark_charts",
    "generate_schedule_gantt_chart",
    "rows_to_dataframe",
    "run_full_benchmarks",
    "run_qaoa_slice_benchmarks",
    "save_metrics_csv",
    "solve_fjsp_with_cpsat",
]


def __getattr__(name: str) -> Any:
    if name in {
        "BenchmarkMetricRow",
        "QAOASliceMetricRow",
        "rows_to_dataframe",
        "save_metrics_csv",
    }:
        from evaluation import metrics

        return getattr(metrics, name)
    if name in {
        "CPSATResult",
        "run_full_benchmarks",
        "run_qaoa_slice_benchmarks",
        "solve_fjsp_with_cpsat",
    }:
        from evaluation import benchmark_runner

        return getattr(benchmark_runner, name)
    if name in {"generate_benchmark_charts", "generate_schedule_gantt_chart"}:
        from evaluation import visualization

        return getattr(visualization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
