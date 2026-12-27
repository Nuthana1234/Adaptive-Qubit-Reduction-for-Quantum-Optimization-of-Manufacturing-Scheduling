"""Adaptive constraint propagation (Method D) and 4-way Phase 2 comparison.

Continues constraint propagation rounds while marginal variable reduction
remains significant relative to preprocessing time, stopping dynamically when
convergence or diminishing returns are reached.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance, load_brandimarte_instance
from reduction.constraint_propagation import (
    PropagationResult,
    PropagationRoundStats,
    _build_proc_lookup,
    propagate_one_round,
    run_fixed_depth_propagation,
)
from reduction.static_pruning import apply_static_pruning
from reduction.variable_generator import (
    DomainMap,
    HorizonResult,
    build_initial_domains,
    copy_domains,
    count_domain_variables,
    derive_scheduling_horizon,
)


@dataclass(frozen=True)
class MethodComparisonRow:
    """Standardized metrics row for comparing Phase 2 reduction approaches."""

    instance: str
    horizon: int
    method: str
    initial_variables: int
    remaining_variables: int
    removed_variables: int
    reduction_pct: float
    rounds_executed: int
    preprocessing_time_sec: float
    stop_reason: str
    certifying_schedule_preserved: bool


def run_adaptive_propagation(
    instance: FJSPInstance,
    starting_domains: DomainMap,
    initial_variable_count: int,
    prior_elapsed_sec: float = 0.0,
    min_relative_gain_pct: float = 0.5,
    min_vars_per_ms: float = 1.0,
    max_rounds: int = 20,
) -> PropagationResult:
    """Method D: adaptive propagation with cost-benefit stopping criterion.

    Stops automatically when:
    1. A round removes 0 variables (fixed-point convergence), OR
    2. Relative round reduction drops below `min_relative_gain_pct` AND
       marginal throughput falls below `min_vars_per_ms` variables/ms, OR
    3. `max_rounds` is reached.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}.")
    domains = copy_domains(starting_domains)
    p_lookup = _build_proc_lookup(instance)
    history: list[PropagationRoundStats] = []
    t_start = time.perf_counter()

    converged = False
    stop_reason = f"Reached safety cap max_rounds={max_rounds}"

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

        if removed == 0:
            converged = True
            stop_reason = f"Converged at round {round_num} (0 variables removed)"
            break

        round_ms = max(r_elapsed * 1000.0, 1e-6)
        vars_per_ms = removed / round_ms
        if round_pct < min_relative_gain_pct and vars_per_ms < min_vars_per_ms:
            stop_reason = (
                f"Adaptive stop at round {round_num}: "
                f"gain={round_pct:.2f}% (<{min_relative_gain_pct}%), "
                f"rate={vars_per_ms:.2f} vars/ms (<{min_vars_per_ms})"
            )
            break

    total_elapsed = prior_elapsed_sec + (time.perf_counter() - t_start)
    remaining = count_domain_variables(domains)
    total_removed = initial_variable_count - remaining
    reduction_pct = (
        total_removed / initial_variable_count * 100.0
        if initial_variable_count > 0
        else 0.0
    )

    return PropagationResult(
        method_name="Proposed Adaptive Propagation",
        domains=domains,
        initial_variables=initial_variable_count,
        remaining_variables=remaining,
        total_removed=total_removed,
        reduction_pct=reduction_pct,
        rounds_executed=len(history),
        converged=converged,
        stop_reason=stop_reason,
        total_elapsed_sec=total_elapsed,
        round_history=tuple(history),
    )


def verify_schedule_in_domains(
    horizon_result: HorizonResult, domains: DomainMap
) -> bool:
    """Soundness check: every assignment in the certifying schedule must survive."""
    for item in horizon_result.certifying_schedule:
        if (item.machine, item.start_time) not in domains[item.op_id]:
            return False
    return True


def compare_reduction_methods(
    instance: FJSPInstance,
    fixed_depth_rounds: int = 3,
    min_relative_gain_pct: float = 0.5,
    min_vars_per_ms: float = 1.0,
) -> tuple[HorizonResult, list[MethodComparisonRow], dict[str, DomainMap], dict[str, PropagationResult]]:
    """Run all 4 Phase 2 methods on `instance` under an identical derived horizon."""
    horizon_res = derive_scheduling_horizon(instance)
    H = horizon_res.horizon

    # Method A: Original
    t0 = time.perf_counter()
    orig_domains = build_initial_domains(instance, H)
    orig_time = time.perf_counter() - t0
    orig_count = count_domain_variables(orig_domains)

    # Method B: Static Pruning
    static_res = apply_static_pruning(instance, orig_domains, H)

    # Method C: Fixed-Depth Propagation (starts after static pruning)
    fixed_res = run_fixed_depth_propagation(
        instance,
        starting_domains=static_res.domains,
        initial_variable_count=orig_count,
        max_rounds=fixed_depth_rounds,
        prior_elapsed_sec=static_res.elapsed_sec,
    )

    # Method D: Proposed Adaptive Propagation (starts after static pruning)
    adaptive_res = run_adaptive_propagation(
        instance,
        starting_domains=static_res.domains,
        initial_variable_count=orig_count,
        prior_elapsed_sec=static_res.elapsed_sec,
        min_relative_gain_pct=min_relative_gain_pct,
        min_vars_per_ms=min_vars_per_ms,
    )

    rows = [
        MethodComparisonRow(
            instance=instance.name.upper(),
            horizon=H,
            method="A. Original",
            initial_variables=orig_count,
            remaining_variables=orig_count,
            removed_variables=0,
            reduction_pct=0.0,
            rounds_executed=0,
            preprocessing_time_sec=orig_time,
            stop_reason="Baseline (all horizon-fitting candidates)",
            certifying_schedule_preserved=verify_schedule_in_domains(
                horizon_res, orig_domains
            ),
        ),
        MethodComparisonRow(
            instance=instance.name.upper(),
            horizon=H,
            method="B. Static Pruning",
            initial_variables=orig_count,
            remaining_variables=static_res.remaining_variables,
            removed_variables=static_res.removed_variables,
            reduction_pct=static_res.reduction_pct,
            rounds_executed=0,
            preprocessing_time_sec=static_res.elapsed_sec,
            stop_reason="Static [ES, LS] window bounds",
            certifying_schedule_preserved=verify_schedule_in_domains(
                horizon_res, static_res.domains
            ),
        ),
        MethodComparisonRow(
            instance=instance.name.upper(),
            horizon=H,
            method=f"C. {fixed_res.method_name}",
            initial_variables=orig_count,
            remaining_variables=fixed_res.remaining_variables,
            removed_variables=fixed_res.total_removed,
            reduction_pct=fixed_res.reduction_pct,
            rounds_executed=fixed_res.rounds_executed,
            preprocessing_time_sec=fixed_res.total_elapsed_sec,
            stop_reason=fixed_res.stop_reason,
            certifying_schedule_preserved=verify_schedule_in_domains(
                horizon_res, fixed_res.domains
            ),
        ),
        MethodComparisonRow(
            instance=instance.name.upper(),
            horizon=H,
            method=f"D. {adaptive_res.method_name}",
            initial_variables=orig_count,
            remaining_variables=adaptive_res.remaining_variables,
            removed_variables=adaptive_res.total_removed,
            reduction_pct=adaptive_res.reduction_pct,
            rounds_executed=adaptive_res.rounds_executed,
            preprocessing_time_sec=adaptive_res.total_elapsed_sec,
            stop_reason=adaptive_res.stop_reason,
            certifying_schedule_preserved=verify_schedule_in_domains(
                horizon_res, adaptive_res.domains
            ),
        ),
    ]

    domain_outputs = {
        "original": orig_domains,
        "static": static_res.domains,
        "fixed_depth": fixed_res.domains,
        "adaptive": adaptive_res.domains,
    }
    prop_outputs = {
        "fixed_depth": fixed_res,
        "adaptive": adaptive_res,
    }
    return horizon_res, rows, domain_outputs, prop_outputs


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2: Variable generation, propagation, and adaptive reduction comparison."
    )
    parser.add_argument(
        "--instance",
        default="mk01",
        help="Benchmark instance (mk01..mk05 or 'all'). Default: mk01.",
    )
    parser.add_argument(
        "--fixed-rounds",
        type=int,
        default=3,
        help="Number of propagation rounds for Fixed-Depth baseline. Default: 3.",
    )
    args = parser.parse_args()

    targets = (
        ["mk01", "mk02", "mk03", "mk04", "mk05"]
        if args.instance.lower() == "all"
        else [args.instance.lower()]
    )

    for name in targets:
        inst = load_brandimarte_instance(name, validate=True)
        h_res, rows, _, prop_outputs = compare_reduction_methods(
            inst, fixed_depth_rounds=args.fixed_rounds
        )

        print("=" * 84)
        print(f"Phase 2 Variable Reduction Comparison: {inst.name.upper()}")
        print("=" * 84)
        print(
            f"Derived Horizon H    : {h_res.horizon} "
            f"(rule={h_res.winning_rule}, trivial sum-max={h_res.trivial_sum_max_bound}, "
            f"time={h_res.derivation_time_sec * 1000:.2f} ms)"
        )
        print(f"Dispatching Portfolio: {h_res.rule_makespans}")
        print()

        df = pd.DataFrame(
            [
                {
                    "Method": r.method,
                    "Initial Vars": r.initial_variables,
                    "Remaining Vars": r.remaining_variables,
                    "Removed": r.removed_variables,
                    "Reduction (%)": f"{r.reduction_pct:.2f}%",
                    "Rounds": r.rounds_executed,
                    "Time (ms)": f"{r.preprocessing_time_sec * 1000:.2f}",
                    "Sound": r.certifying_schedule_preserved,
                }
                for r in rows
            ]
        )
        print(df.to_string(index=False))
        print()
        for key in ("fixed_depth", "adaptive"):
            res = prop_outputs[key]
            print(f"[{res.method_name}] {res.stop_reason}")
            for rnd in res.round_history:
                print(
                    f"  Round {rnd.round_num}: {rnd.before_vars} -> {rnd.after_vars} "
                    f"(-{rnd.removed_vars} total: prec={rnd.precedence_removed}, "
                    f"comp={rnd.compulsory_removed}, edd={rnd.edd_removed}, "
                    f"round={rnd.round_reduction_pct:.2f}%, "
                    f"cum={rnd.cumulative_reduction_pct:.2f}%, "
                    f"dt={rnd.round_time_sec * 1000:.2f} ms)"
                )
        print()


if __name__ == "__main__":
    _main()
