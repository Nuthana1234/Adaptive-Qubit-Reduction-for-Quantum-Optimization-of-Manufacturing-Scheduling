"""Variable generation, static pruning, constraint propagation, and adaptive reduction."""

from typing import Any

__all__ = [
    "DomainMap",
    "HorizonResult",
    "MethodComparisonRow",
    "PropagationResult",
    "PropagationRoundStats",
    "SchedulingVariable",
    "StaticPruningResult",
    "apply_static_pruning",
    "build_initial_domains",
    "compare_reduction_methods",
    "derive_scheduling_horizon",
    "materialize_variables",
    "run_adaptive_propagation",
    "run_fixed_depth_propagation",
]


def __getattr__(name: str) -> Any:
    if name in {
        "DomainMap",
        "HorizonResult",
        "SchedulingVariable",
        "build_initial_domains",
        "derive_scheduling_horizon",
        "materialize_variables",
    }:
        from reduction import variable_generator

        return getattr(variable_generator, name)
    if name in {"StaticPruningResult", "apply_static_pruning"}:
        from reduction import static_pruning

        return getattr(static_pruning, name)
    if name in {
        "PropagationResult",
        "PropagationRoundStats",
        "run_fixed_depth_propagation",
    }:
        from reduction import constraint_propagation

        return getattr(constraint_propagation, name)
    if name in {
        "MethodComparisonRow",
        "compare_reduction_methods",
        "run_adaptive_propagation",
    }:
        from reduction import adaptive_reduction

        return getattr(adaptive_reduction, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
