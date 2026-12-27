"""Benchmark runner integrating reduction, QUBO analysis, QAOA Aer, and OR-Tools CP-SAT."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ortools.sat.python import cp_model

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance, load_brandimarte_instance
from evaluation.metrics import BenchmarkMetricRow, QAOASliceMetricRow
from optimization.qaoa_solver import (
    extract_fjsp_subinstance,
    solve_qubo_with_qaoa,
)
from optimization.qubo_builder import (
    analyze_fjsp_qubo_structure,
    build_fjsp_qubo,
)
from reduction.adaptive_reduction import compare_reduction_methods
from validation.schedule_validator import ScheduleEntry, validate_schedule


@dataclass(frozen=True)
class CPSATResult:
    """Classical OR-Tools CP-SAT reference solution and validation."""

    status: str
    makespan: int | None
    lower_bound: float | None
    solve_time_sec: float
    is_feasible: bool
    schedule: tuple[ScheduleEntry, ...]


def solve_fjsp_with_cpsat(
    instance: FJSPInstance,
    time_limit_sec: float = 15.0,
    horizon_upper_bound: int | None = None,
    num_workers: int = 4,
) -> CPSATResult:
    """Solve an FJSP instance using Google OR-Tools CP-SAT and validate output."""
    t0 = time.perf_counter()
    model = cp_model.CpModel()
    horizon = (
        horizon_upper_bound
        if horizon_upper_bound is not None
        else sum(op.max_processing_time for op in instance.operations)
    )

    op_starts: dict[int, cp_model.IntVar] = {}
    op_ends: dict[int, cp_model.IntVar] = {}
    alt_presences: dict[tuple[int, int], cp_model.IntVar] = {}
    machine_intervals: dict[int, list[cp_model.IntervalVar]] = {
        m: [] for m in range(instance.num_machines)
    }

    for op in instance.operations:
        s_var = model.NewIntVar(0, horizon, f"s_{op.op_id}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.op_id}")
        op_starts[op.op_id] = s_var
        op_ends[op.op_id] = e_var
        lits: list[cp_model.IntVar] = []
        for alt in op.alternatives:
            lit = model.NewBoolVar(f"x_{op.op_id}_m{alt.machine}")
            lits.append(lit)
            alt_presences[(op.op_id, alt.machine)] = lit
            iv = model.NewOptionalFixedSizeIntervalVar(
                s_var, alt.processing_time, lit, f"iv_{op.op_id}_m{alt.machine}"
            )
            machine_intervals[alt.machine].append(iv)
            model.Add(e_var == s_var + alt.processing_time).OnlyEnforceIf(lit)
        model.AddExactlyOne(lits)

    for pred_id, succ_id in instance.precedence_pairs():
        model.Add(op_starts[succ_id] >= op_ends[pred_id])

    for m_id, intervals in machine_intervals.items():
        if intervals:
            model.AddNoOverlap(intervals)

    makespan_var = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(
        makespan_var, [op_ends[job.operations[-1].op_id] for job in instance.jobs]
    )
    model.Minimize(makespan_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    solver.parameters.num_search_workers = num_workers
    status_code = solver.Solve(model)
    elapsed = time.perf_counter() - t0
    status_name = solver.StatusName(status_code)

    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return CPSATResult(
            status=status_name,
            makespan=None,
            lower_bound=None,
            solve_time_sec=elapsed,
            is_feasible=False,
            schedule=(),
        )

    entries: list[ScheduleEntry] = []
    for op in instance.operations:
        for alt in op.alternatives:
            if solver.BooleanValue(alt_presences[(op.op_id, alt.machine)]):
                entries.append(
                    ScheduleEntry(
                        op_id=op.op_id,
                        job_id=op.job_id,
                        op_index=op.op_index,
                        op_label=op.label,
                        machine=alt.machine,
                        start_time=int(solver.Value(op_starts[op.op_id])),
                        processing_time=alt.processing_time,
                    )
                )
                break

    validation = validate_schedule(instance, entries, horizon=horizon)
    return CPSATResult(
        status=status_name,
        makespan=validation.makespan,
        lower_bound=float(solver.BestObjectiveBound()),
        solve_time_sec=elapsed,
        is_feasible=validation.is_feasible,
        schedule=tuple(entries),
    )


def run_full_benchmarks(
    instance_names: Sequence[str] = ("mk01", "mk02", "mk03", "mk04", "mk05"),
    fixed_depth_rounds: int = 3,
    explicit_qubo_var_limit: int = 15_000,
    cpsat_time_limit: float = 10.0,
) -> list[BenchmarkMetricRow]:
    """Run all 4 reduction methods, QUBO metrics, and CP-SAT across benchmarks."""
    all_rows: list[BenchmarkMetricRow] = []

    method_keys = (
        ("original", 0),
        ("static", 1),
        ("fixed_depth", 2),
        ("adaptive", 3),
    )

    for name in instance_names:
        inst = load_brandimarte_instance(name, validate=True)
        h_res, p2_rows, domains_map, _ = compare_reduction_methods(
            inst, fixed_depth_rounds=fixed_depth_rounds
        )
        H = h_res.horizon
        cpsat = solve_fjsp_with_cpsat(
            inst, time_limit_sec=cpsat_time_limit, horizon_upper_bound=H
        )

        orig_quad_terms: int | None = None
        for key, row_idx in method_keys:
            p2 = p2_rows[row_idx]
            dom = domains_map[key]
            stats = analyze_fjsp_qubo_structure(
                inst, dom, H, method_name=p2.method
            )

            explicitly_built = False
            qubo_time_ms = stats.analysis_time_sec * 1000.0
            if stats.num_variables <= explicit_qubo_var_limit:
                qubo = build_fjsp_qubo(inst, dom, H, method_name=p2.method)
                explicitly_built = True
                qubo_time_ms = qubo.build_time_sec * 1000.0

            if orig_quad_terms is None:
                orig_quad_terms = stats.num_quadratic_terms

            quad_red_pct = (
                (orig_quad_terms - stats.num_quadratic_terms)
                / orig_quad_terms
                * 100.0
                if orig_quad_terms > 0
                else 0.0
            )

            # Analytical parallel depth at p=1 and p=2 from edge degree bound
            rzz_layers = (
                stats.max_variable_degree + 1 if stats.num_quadratic_terms > 0 else 0
            )
            depth_p1 = 1 + (1 + rzz_layers + 1) + 1
            depth_p2 = 1 + 2 * (1 + rzz_layers + 1) + 1

            all_rows.append(
                BenchmarkMetricRow(
                    instance=inst.name.upper(),
                    num_jobs=inst.num_jobs,
                    num_machines=inst.num_machines,
                    total_operations=inst.total_operations,
                    horizon=H,
                    method=p2.method,
                    initial_variables=p2.initial_variables,
                    remaining_variables=p2.remaining_variables,
                    removed_variables=p2.removed_variables,
                    variable_reduction_pct=round(p2.reduction_pct, 2),
                    quadratic_terms=stats.num_quadratic_terms,
                    quadratic_reduction_pct=round(quad_red_pct, 2),
                    assign_quad_terms=stats.assign_quad_terms,
                    prec_quad_terms=stats.prec_quad_terms,
                    cap_quad_terms=stats.cap_quad_terms,
                    preprocessing_rounds=p2.rounds_executed,
                    preprocessing_time_ms=round(p2.preprocessing_time_sec * 1000.0, 2),
                    qubo_time_ms=round(qubo_time_ms, 2),
                    qubo_explicitly_built=explicitly_built,
                    logical_qubits=stats.logical_qubits,
                    estimated_qaoa_depth_p1=depth_p1,
                    estimated_qaoa_depth_p2=depth_p2,
                    certifying_makespan=H,
                    certifying_feasible=p2.certifying_schedule_preserved,
                    cpsat_status=cpsat.status,
                    cpsat_makespan=cpsat.makespan,
                    cpsat_lower_bound=cpsat.lower_bound,
                    cpsat_time_sec=round(cpsat.solve_time_sec, 4),
                    cpsat_feasible=cpsat.is_feasible,
                )
            )

    return all_rows


def run_qaoa_slice_benchmarks(
    instance_names: Sequence[str] = ("mk01", "mk02", "mk03", "mk04", "mk05"),
    qaoa_reps: int = 2,
    qaoa_shots: int = 1024,
    max_sim_qubits: int = 20,
    seed: int = 42,
) -> list[QAOASliceMetricRow]:
    """Run live AerSimulator QAOA on tractable real 2-job slices of MK01-MK05."""
    slice_rows: list[QAOASliceMetricRow] = []

    for name in instance_names:
        inst = load_brandimarte_instance(name, validate=True)
        sub = extract_fjsp_subinstance(inst, job_ids=(0, 1), max_ops_per_job=2)
        h_res, p2_rows, domains_map, _ = compare_reduction_methods(sub)
        cpsat = solve_fjsp_with_cpsat(
            sub, time_limit_sec=5.0, horizon_upper_bound=h_res.horizon
        )

        for key, idx in (("original", 0), ("static", 1), ("adaptive", 3)):
            label = p2_rows[idx].method
            qubo = build_fjsp_qubo(
                sub, domains_map[key], h_res.horizon, method_name=label
            )
            q_res = solve_qubo_with_qaoa(
                sub,
                qubo,
                reps=qaoa_reps,
                shots=qaoa_shots,
                eval_shots=512,
                maxiter=80,
                num_restarts=3,
                max_sim_qubits=max_sim_qubits,
                seed=seed,
            )
            best_sol = q_res.best_feasible_solution
            slice_rows.append(
                QAOASliceMetricRow(
                    source_instance=inst.name.upper(),
                    slice_name=sub.name,
                    horizon=h_res.horizon,
                    method=label,
                    logical_qubits=q_res.logical_qubits,
                    simulated_on_aer=q_res.simulated,
                    transpiled_depth=q_res.transpiled_depth,
                    estimated_parallel_depth=q_res.estimated_parallel_depth,
                    two_qubit_gates=q_res.two_qubit_gates,
                    total_gates=q_res.total_gates,
                    qaoa_runtime_sec=round(q_res.solver_time_sec, 4),
                    feasible_shot_pct=round(q_res.feasible_shot_pct, 2),
                    qaoa_best_makespan=(
                        best_sol.validation.makespan if best_sol is not None else None
                    ),
                    qaoa_feasible=(
                        best_sol.validation.is_feasible
                        if best_sol is not None
                        else False
                    ),
                    cpsat_makespan=cpsat.makespan,
                    cpsat_feasible=cpsat.is_feasible,
                )
            )

    return slice_rows


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full MK01-MK05 benchmark and QAOA slice evaluations."
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        default=["mk01", "mk02", "mk03", "mk04", "mk05"],
        help="Instances to evaluate (default: mk01 mk02 mk03 mk04 mk05).",
    )
    parser.add_argument(
        "--with-qaoa-slices",
        action="store_true",
        help="Also run AerSimulator QAOA on real 2-job slices of each instance.",
    )
    args = parser.parse_args()

    from evaluation.metrics import rows_to_dataframe

    rows = run_full_benchmarks(args.instances)
    print(rows_to_dataframe(rows).to_string(index=False))

    if args.with_qaoa_slices:
        print("\nQAOA Slice Benchmarks (AerSimulator):")
        s_rows = run_qaoa_slice_benchmarks(args.instances)
        print(rows_to_dataframe(s_rows).to_string(index=False))


if __name__ == "__main__":
    _main()
