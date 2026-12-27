"""Tests for Phase 4 QUBO-to-Ising conversion, QAOA circuits, and Aer execution."""

from __future__ import annotations

import numpy as np

from data.dataset_loader import load_brandimarte_instance
from optimization.qaoa_solver import (
    estimate_qaoa_resources,
    extract_fjsp_subinstance,
    qubo_to_ising,
    solve_qubo_with_qaoa,
)
from optimization.qubo_builder import build_fjsp_qubo, build_small_manual_example
from reduction.adaptive_reduction import compare_reduction_methods
from reduction.static_pruning import apply_static_pruning
from reduction.variable_generator import build_initial_domains


def test_qubo_to_ising_exact_energy_equivalence() -> None:
    inst, H = build_small_manual_example()
    static_res = apply_static_pruning(inst, build_initial_domains(inst, H), H)
    qubo = build_fjsp_qubo(inst, static_res.domains, H, method_name="equiv_test")
    ising = qubo_to_ising(qubo)

    rng = np.random.default_rng(7)
    for _ in range(30):
        bits = [int(b) for b in rng.integers(0, 2, size=qubo.num_variables)]
        assert abs(qubo.evaluate(bits) - ising.evaluate_spin_bits(bits)) < 1e-8


def test_qaoa_aer_solves_small_manual_fjsp() -> None:
    inst, H = build_small_manual_example()
    static_res = apply_static_pruning(inst, build_initial_domains(inst, H), H)
    qubo = build_fjsp_qubo(inst, static_res.domains, H, method_name="small_qaoa")

    res = solve_qubo_with_qaoa(
        inst,
        qubo,
        reps=2,
        shots=1024,
        eval_shots=512,
        maxiter=80,
        num_restarts=3,
        seed=42,
    )
    assert res.simulated is True
    assert res.logical_qubits == 12
    assert res.transpiled_depth is not None and res.transpiled_depth > 0
    assert res.best_feasible_solution is not None
    assert res.best_feasible_solution.validation.is_feasible is True
    assert res.best_feasible_solution.validation.makespan == 3
    assert res.feasible_shot_count > 0


def test_qaoa_aer_on_real_mk01_slice_shows_reduction_benefits() -> None:
    mk01 = load_brandimarte_instance("mk01")
    sub = extract_fjsp_subinstance(mk01, job_ids=(0, 1), max_ops_per_job=2)
    h_res, _, dmap, _ = compare_reduction_methods(sub)

    q_orig = build_fjsp_qubo(sub, dmap["original"], h_res.horizon, method_name="Orig")
    q_static = build_fjsp_qubo(sub, dmap["static"], h_res.horizon, method_name="Static")
    q_adap = build_fjsp_qubo(sub, dmap["adaptive"], h_res.horizon, method_name="Adaptive")

    r_orig = solve_qubo_with_qaoa(sub, q_orig, reps=2, max_sim_qubits=20)
    r_static = solve_qubo_with_qaoa(sub, q_static, reps=2, shots=1024, seed=42)
    r_adap = solve_qubo_with_qaoa(sub, q_adap, reps=2, shots=1024, seed=42)

    assert r_orig.simulated is False
    assert r_orig.logical_qubits == 31

    assert r_static.simulated is True and r_adap.simulated is True
    assert r_adap.logical_qubits < r_static.logical_qubits
    assert r_adap.two_qubit_gates < r_static.two_qubit_gates
    assert (r_adap.transpiled_depth or 0) <= (r_static.transpiled_depth or 0)
    assert r_adap.best_feasible_solution is not None
    assert r_adap.best_feasible_solution.validation.is_feasible is True
    assert r_adap.best_feasible_solution.validation.makespan == h_res.horizon


def test_full_mk01_analytical_qaoa_resources() -> None:
    mk01 = load_brandimarte_instance("mk01")
    h_res, _, dmap, _ = compare_reduction_methods(mk01)
    q_orig = build_fjsp_qubo(mk01, dmap["original"], h_res.horizon, method_name="Orig")
    q_adap = build_fjsp_qubo(mk01, dmap["adaptive"], h_res.horizon, method_name="Adap")

    res_orig = estimate_qaoa_resources(q_orig, reps=2)
    res_adap = estimate_qaoa_resources(q_adap, reps=2)
    assert res_adap.logical_qubits < res_orig.logical_qubits
    assert res_adap.rzz_gates_per_layer < res_orig.rzz_gates_per_layer
    assert res_adap.estimated_parallel_depth < res_orig.estimated_parallel_depth

    qaoa_skip = solve_qubo_with_qaoa(mk01, q_adap, reps=2, max_sim_qubits=20)
    assert qaoa_skip.simulated is False
    assert qaoa_skip.logical_qubits == 2624
