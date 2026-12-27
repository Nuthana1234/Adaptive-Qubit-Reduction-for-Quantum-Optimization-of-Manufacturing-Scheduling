"""QUBO construction, QAOA solver, and bitstring decoding."""

from typing import Any

__all__ = [
    "DecodedSolution",
    "EnergyBreakdown",
    "IsingHamiltonian",
    "QAOACircuitResources",
    "QAOAResult",
    "QUBOModel",
    "QUBOStructureStats",
    "analyze_fjsp_qubo_structure",
    "build_fjsp_qubo",
    "build_qaoa_circuit",
    "build_small_manual_example",
    "decode_bitstring",
    "encode_schedule_to_bitstring",
    "estimate_qaoa_resources",
    "exhaustive_search_qubo",
    "extract_fjsp_subinstance",
    "normalize_bitstring",
    "qubo_to_ising",
    "solve_qubo_with_qaoa",
]


def __getattr__(name: str) -> Any:
    if name in {
        "EnergyBreakdown",
        "QUBOModel",
        "QUBOStructureStats",
        "analyze_fjsp_qubo_structure",
        "build_fjsp_qubo",
        "build_small_manual_example",
        "exhaustive_search_qubo",
    }:
        from optimization import qubo_builder

        return getattr(qubo_builder, name)
    if name in {
        "DecodedSolution",
        "decode_bitstring",
        "encode_schedule_to_bitstring",
        "normalize_bitstring",
    }:
        from optimization import solution_decoder

        return getattr(solution_decoder, name)
    if name in {
        "IsingHamiltonian",
        "QAOACircuitResources",
        "QAOAResult",
        "build_qaoa_circuit",
        "estimate_qaoa_resources",
        "extract_fjsp_subinstance",
        "qubo_to_ising",
        "solve_qubo_with_qaoa",
    }:
        from optimization import qaoa_solver

        return getattr(qaoa_solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
