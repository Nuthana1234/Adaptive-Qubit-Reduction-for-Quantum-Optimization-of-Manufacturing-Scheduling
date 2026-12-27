"""Tests for Phase 3 QUBO formulation, exhaustive verification, decoding, and validation."""

from __future__ import annotations

import numpy as np

from data.dataset_loader import load_brandimarte_instance
from optimization.qubo_builder import (
    build_fjsp_qubo,
    build_small_manual_example,
    exhaustive_search_qubo,
)
from optimization.solution_decoder import (
    decode_bitstring,
    encode_schedule_to_bitstring,
)
from reduction.adaptive_reduction import compare_reduction_methods
from reduction.static_pruning import apply_static_pruning
from reduction.variable_generator import build_initial_domains
from validation.schedule_validator import ScheduleEntry, validate_schedule


def test_small_manual_qubo_exhaustive_optimality_and_matrix_equivalence() -> None:
    inst, H = build_small_manual_example()
    orig_dom = build_initial_domains(inst, H)
    static_res = apply_static_pruning(inst, orig_dom, H)
    qubo = build_fjsp_qubo(inst, static_res.domains, H, method_name="small_test")

    top = exhaustive_search_qubo(inst, qubo, max_vars=20, top_k=5)
    best_energy, best_sol, best_bits = top[0]
    assert best_sol.validation.is_feasible is True
    assert best_sol.validation.makespan == 3

    # Verify sparse evaluate() matches dense x^T Q x + c and evaluate_breakdown()
    q_upper = qubo.to_dense_matrix(symmetric=False)
    q_sym = qubo.to_dense_matrix(symmetric=True)
    rng = np.random.default_rng(42)
    for idx in range(25):
        bits = (
            [int(b) for b in best_bits]
            if idx == 0
            else [int(b) for b in rng.integers(0, 2, size=qubo.num_variables)]
        )
        vec = np.array(bits, dtype=float)
        sparse_e = qubo.evaluate(bits)
        dense_upper_e = float(vec @ q_upper @ vec + qubo.constant)
        dense_sym_e = float(vec @ q_sym @ vec + qubo.constant)
        bd = qubo.evaluate_breakdown(bits)
        assert abs(sparse_e - dense_upper_e) < 1e-9
        assert abs(sparse_e - dense_sym_e) < 1e-9
        assert abs(sparse_e - bd.total_energy) < 1e-9

    # Verify every feasible schedule has strictly lower energy than every infeasible bitstring
    max_feasible = -1e9
    min_infeasible = 1e9
    n = qubo.num_variables
    for state in range(1 << n):
        bits = [(state >> (n - 1 - k)) & 1 for k in range(n)]
        sol = decode_bitstring(inst, qubo.variables, bits, horizon=H, qubo_model=qubo)
        assert sol.energy is not None
        if sol.validation.is_feasible:
            max_feasible = max(max_feasible, sol.energy)
        else:
            min_infeasible = min(min_infeasible, sol.energy)
    assert max_feasible < min_infeasible


def test_schedule_validator_catches_all_constraint_violations() -> None:
    inst, H = build_small_manual_example()

    # Valid schedule
    valid = [
        ScheduleEntry(0, 0, 0, "J0_O0", 0, 0, 1),
        ScheduleEntry(1, 0, 1, "J0_O1", 1, 1, 2),
        ScheduleEntry(2, 1, 0, "J1_O0", 1, 0, 1),
    ]
    res_ok = validate_schedule(inst, valid, horizon=H)
    assert res_ok.is_feasible is True
    assert res_ok.makespan == 3

    # Precedence violation (J0_O1 starts at 0 before J0_O0 finishes at 1)
    bad_prec = [
        ScheduleEntry(0, 0, 0, "J0_O0", 0, 0, 1),
        ScheduleEntry(1, 0, 1, "J0_O1", 1, 0, 2),
        ScheduleEntry(2, 1, 0, "J1_O0", 0, 1, 2),
    ]
    res_prec = validate_schedule(inst, bad_prec, horizon=H)
    assert res_prec.is_feasible is False
    assert res_prec.precedence_valid is False

    # Machine capacity overlap on M1: [0,2) and [1,2)
    bad_cap = [
        ScheduleEntry(0, 0, 0, "J0_O0", 1, 0, 2),
        ScheduleEntry(1, 0, 1, "J0_O1", 1, 2, 2),
        ScheduleEntry(2, 1, 0, "J1_O0", 1, 1, 1),
    ]
    res_cap = validate_schedule(inst, bad_cap, horizon=H)
    assert res_cap.is_feasible is False
    assert res_cap.machine_capacity_valid is False

    # Missing assignment
    res_miss = validate_schedule(inst, valid[:2], horizon=H)
    assert res_miss.is_feasible is False
    assert res_miss.assignment_valid is False


def test_mk01_qubo_integration_and_quadratic_reduction() -> None:
    inst = load_brandimarte_instance("mk01")
    h_res, _, domains_map, _ = compare_reduction_methods(inst, fixed_depth_rounds=3)
    H = h_res.horizon

    qubo_orig = build_fjsp_qubo(inst, domains_map["original"], H, method_name="Original")
    qubo_adap = build_fjsp_qubo(inst, domains_map["adaptive"], H, method_name="Adaptive")

    assert qubo_orig.num_variables == 4595
    assert qubo_adap.num_variables == 2624
    assert qubo_adap.num_quadratic_terms < qubo_orig.num_quadratic_terms

    # Verify certifying schedule encodes and evaluates cleanly with 0 penalty
    for qubo in (qubo_orig, qubo_adap):
        bits = encode_schedule_to_bitstring(h_res.certifying_schedule, qubo.variables)
        bd = qubo.evaluate_breakdown(bits)
        assert bd.assignment_penalty == 0.0
        assert bd.precedence_penalty == 0.0
        assert bd.capacity_penalty == 0.0
        assert abs(qubo.evaluate(bits) - bd.total_energy) < 1e-8
        sol = decode_bitstring(inst, qubo.variables, bits, horizon=H, qubo_model=qubo)
        assert sol.validation.is_feasible is True
        assert sol.validation.makespan == H
