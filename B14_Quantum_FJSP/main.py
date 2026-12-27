"""End-to-end pipeline runner for B14 Adaptive Constraint-Propagation QUBO/QAOA FJSP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import load_brandimarte_instance
from evaluation.benchmark_runner import (
    run_full_benchmarks,
    run_qaoa_slice_benchmarks,
    solve_fjsp_with_cpsat,
)
from evaluation.metrics import rows_to_dataframe, save_metrics_csv
from evaluation.visualization import (
    generate_benchmark_charts,
    generate_schedule_gantt_chart,
)
from optimization.qaoa_solver import solve_qubo_with_qaoa
from optimization.qubo_builder import (
    build_fjsp_qubo,
    build_small_manual_example,
    exhaustive_search_qubo,
)
from reduction.static_pruning import apply_static_pruning
from reduction.variable_generator import build_initial_domains


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete B14 FJSP Adaptive Reduction + QUBO + QAOA + CP-SAT pipeline."
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        default=["mk01", "mk02", "mk03", "mk04", "mk05"],
        help="Brandimarte instances to benchmark (default: mk01..mk05).",
    )
    parser.add_argument(
        "--skip-qaoa-slices",
        action="store_true",
        help="Skip AerSimulator QAOA slice runs across instances.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for CSV tables and Matplotlib charts.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("B14 Quantum FJSP Pipeline: Phases 1-5 End-to-End Execution")
    print("=" * 96)

    # Phase 1 check
    print("\n[Phase 1] Validating Brandimarte Datasets:")
    for name in args.instances:
        inst = load_brandimarte_instance(name, validate=True)
        s = inst.summary()
        print(
            f"  {s['instance']}: jobs={s['num_jobs']}, machines={s['num_machines']}, "
            f"ops={s['total_operations']}, valid={inst.validation_report.passed}"  # type: ignore[union-attr]
        )

    # Small synthetic verification (kept strictly separate from benchmark metrics)
    print("\n[Phase 3/4 Synthetic Verification] Small 12-Qubit Manual FJSP:")
    small_inst, small_h = build_small_manual_example()
    small_static = apply_static_pruning(
        small_inst, build_initial_domains(small_inst, small_h), small_h
    )
    small_qubo = build_fjsp_qubo(
        small_inst, small_static.domains, small_h, method_name="Small-Demo"
    )
    exh_energy, exh_sol, _ = exhaustive_search_qubo(small_inst, small_qubo, top_k=1)[0]
    qaoa_small = solve_qubo_with_qaoa(small_inst, small_qubo, reps=2, shots=1024)
    qaoa_ms = (
        qaoa_small.best_feasible_solution.validation.makespan
        if qaoa_small.best_feasible_solution
        else None
    )
    print(
        f"  Exhaustive optimum: energy={exh_energy:.4f}, makespan={exh_sol.validation.makespan} | "
        f"QAOA Aer: makespan={qaoa_ms}, feasible_shots={qaoa_small.feasible_shot_pct:.2f}%"
    )

    # Full MK01-MK05 benchmarks + CP-SAT
    print("\n[Phase 2/3/5] Running Full Benchmarks + OR-Tools CP-SAT:")
    bench_rows = run_full_benchmarks(args.instances)
    bench_csv = save_metrics_csv(
        bench_rows, results_dir / "benchmark_metrics_mk01_mk05.csv"
    )
    bdf = rows_to_dataframe(bench_rows)
    print(
        bdf[
            [
                "instance",
                "horizon",
                "method",
                "remaining_variables",
                "variable_reduction_pct",
                "quadratic_terms",
                "quadratic_reduction_pct",
                "preprocessing_time_ms",
                "cpsat_makespan",
                "cpsat_status",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved benchmark CSV: {bench_csv}")

    # Real MK01-MK05 2-job slice QAOA Aer evaluation
    slice_rows = []
    if not args.skip_qaoa_slices:
        print("\n[Phase 4] Running AerSimulator QAOA on Real 2-Job Benchmark Slices:")
        slice_rows = run_qaoa_slice_benchmarks(args.instances)
        slice_csv = save_metrics_csv(
            slice_rows, results_dir / "qaoa_slice_metrics_mk01_mk05.csv"
        )
        sdf = rows_to_dataframe(slice_rows)
        print(
            sdf[
                [
                    "source_instance",
                    "horizon",
                    "method",
                    "logical_qubits",
                    "simulated_on_aer",
                    "transpiled_depth",
                    "two_qubit_gates",
                    "feasible_shot_pct",
                    "qaoa_best_makespan",
                    "cpsat_makespan",
                    "qaoa_runtime_sec",
                ]
            ].to_string(index=False)
        )
        print(f"\nSaved QAOA slice CSV: {slice_csv}")

    # Generate comparison charts
    charts = generate_benchmark_charts(
        bench_rows, slice_rows=slice_rows or None, output_dir=results_dir
    )
    mk01_inst = load_brandimarte_instance("mk01")
    mk01_cpsat = solve_fjsp_with_cpsat(mk01_inst, time_limit_sec=10.0)
    if mk01_cpsat.schedule:
        charts.append(
            generate_schedule_gantt_chart(
                mk01_cpsat.schedule,
                num_machines=mk01_inst.num_machines,
                num_jobs=mk01_inst.num_jobs,
                title=f"MK01 Reference Schedule (OR-Tools CP-SAT, Makespan = {mk01_cpsat.makespan})",
                output_path=results_dir / "mk01_cpsat_gantt.png",
            )
        )
    print("\n[Phase 5] Generated Visualization Charts:")
    for ch in charts:
        print(f"  {ch}")


if __name__ == "__main__":
    main()
