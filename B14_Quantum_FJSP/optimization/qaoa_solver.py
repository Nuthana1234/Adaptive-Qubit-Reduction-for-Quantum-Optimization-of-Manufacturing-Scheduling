"""QAOA quantum optimization solver using Qiskit and Qiskit Aer.

Converts a `QUBOModel` into an Ising cost Hamiltonian:
    H_C = offset + sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j
via x_i = (1 - Z_i) / 2, builds a p-layer QAOA parameterized circuit, optimizes
angles (gamma, beta) using CVaR / expected energy on `AerSimulator`, and decodes
measured bitstrings into validated FJSP schedules.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import (
    FJSPInstance,
    Job,
    Operation,
    load_brandimarte_instance,
)
from optimization.qubo_builder import (
    QUBOModel,
    build_fjsp_qubo,
    build_small_manual_example,
)
from optimization.solution_decoder import DecodedSolution, decode_bitstring
from reduction.adaptive_reduction import compare_reduction_methods
from reduction.static_pruning import apply_static_pruning
from reduction.variable_generator import build_initial_domains


@dataclass(frozen=True)
class IsingHamiltonian:
    """Ising spin representation H_C = offset + sum h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j."""

    num_qubits: int
    offset: float
    h: dict[int, float]
    J: dict[tuple[int, int], float]

    def evaluate_spin_bits(self, bits: Sequence[int]) -> float:
        """Evaluate H_C for binary x_i in {0, 1} (where Z_i = 1 - 2*x_i)."""
        z = [1.0 - 2.0 * float(b) for b in bits]
        energy = self.offset
        for i, coeff in self.h.items():
            energy += coeff * z[i]
        for (i, j), coeff in self.J.items():
            energy += coeff * z[i] * z[j]
        return energy


@dataclass(frozen=True)
class QAOACircuitResources:
    """Analytical QAOA circuit resource metrics (applicable at any qubit scale)."""

    logical_qubits: int
    reps: int
    rzz_gates_per_layer: int
    rz_gates_per_layer: int
    rx_gates_per_layer: int
    total_gates: int
    estimated_parallel_depth: int


@dataclass(frozen=True)
class QAOAResult:
    """Execution summary, circuit metrics, and decoded schedule from QAOA."""

    instance_name: str
    method_name: str
    horizon: int
    reps: int
    shots: int
    cvar_alpha: float
    simulated: bool
    skip_reason: str | None
    logical_qubits: int
    transpiled_depth: int | None
    estimated_parallel_depth: int
    two_qubit_gates: int
    total_gates: int
    optimal_gammas: tuple[float, ...]
    optimal_betas: tuple[float, ...]
    best_energy: float | None
    expectation_energy: float | None
    num_evals: int
    solver_time_sec: float
    feasible_shot_count: int
    total_shots: int
    feasible_shot_pct: float
    best_feasible_solution: DecodedSolution | None
    lowest_energy_solution: DecodedSolution | None
    top_samples: tuple[tuple[str, int, float, bool, int | None], ...]


def qubo_to_ising(qubo: QUBOModel) -> IsingHamiltonian:
    """Exact algebraic conversion from QUBO x in {0,1} to Ising Z in {+1,-1}."""
    n = qubo.num_variables
    offset = qubo.constant
    h: dict[int, float] = defaultdict(float)
    J: dict[tuple[int, int], float] = {}

    for i, q_ii in qubo.linear.items():
        offset += 0.5 * q_ii
        h[i] -= 0.5 * q_ii

    for (i, j), q_ij in qubo.quadratic.items():
        quarter = 0.25 * q_ij
        offset += quarter
        h[i] -= quarter
        h[j] -= quarter
        if abs(quarter) > 1e-12:
            J[(i, j)] = quarter

    clean_h = {k: v for k, v in h.items() if abs(v) > 1e-12}
    return IsingHamiltonian(num_qubits=n, offset=offset, h=clean_h, J=J)


def _greedy_edge_coloring_layers(
    edges: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Partition 2-qubit interaction edges into disjoint parallel layers."""
    if not edges:
        return []
    layers: list[list[tuple[int, int]]] = []
    layer_used: list[set[int]] = []

    for u, v in edges:
        placed = False
        for idx, used in enumerate(layer_used):
            if u not in used and v not in used:
                layers[idx].append((u, v))
                used.add(u)
                used.add(v)
                placed = True
                break
        if not placed:
            layers.append([(u, v)])
            layer_used.append({u, v})
    return layers


def estimate_qaoa_resources(
    qubo: QUBOModel, reps: int = 1
) -> QAOACircuitResources:
    """Compute exact logical qubits, gate counts, and parallel circuit depth.

    Avoids constructing huge Qiskit QuantumCircuit objects when N > 1000 while
    providing exact analytical QAOA gate and greedy edge-colored layer counts.
    """
    n = qubo.num_variables
    ising = qubo_to_ising(qubo)
    edges = sorted(ising.J.keys())

    # Greedy edge-coloring gives parallel RZZ depth for small/medium graphs;
    # for large graphs, bound depth cleanly via maximum vertex degree + 1 (Vizing).
    if len(edges) <= 20_000:
        rzz_depth = len(_greedy_edge_coloring_layers(edges))
    else:
        deg: dict[int, int] = defaultdict(int)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        rzz_depth = (max(deg.values(), default=0) + 1) if edges else 0

    rz_count = len(ising.h)
    rzz_count = len(ising.J)
    rx_count = n
    per_layer_depth = rzz_depth + (1 if rz_count > 0 else 0) + 1
    # Initial Hadamard layer + p QAOA layers + final measurement layer
    parallel_depth = 1 + reps * per_layer_depth + 1
    total_gates = n + reps * (rz_count + rzz_count + rx_count) + n

    return QAOACircuitResources(
        logical_qubits=n,
        reps=reps,
        rzz_gates_per_layer=rzz_count,
        rz_gates_per_layer=rz_count,
        rx_gates_per_layer=rx_count,
        total_gates=total_gates,
        estimated_parallel_depth=parallel_depth,
    )


def build_qaoa_circuit(
    ising: IsingHamiltonian, reps: int = 2
) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """Construct a parameterized p-layer QAOA circuit with measurements."""
    n = ising.num_qubits
    gammas = ParameterVector("gamma", reps)
    betas = ParameterVector("beta", reps)

    qc = QuantumCircuit(n, n)
    qc.h(range(n))

    edges = sorted(ising.J.keys())
    layers = _greedy_edge_coloring_layers(edges)

    for layer_idx in range(reps):
        gamma = gammas[layer_idx]
        beta = betas[layer_idx]

        # Cost unitary: exp(-i * gamma * H_C)
        for qubit, h_val in sorted(ising.h.items()):
            qc.rz(2.0 * gamma * h_val, qubit)

        for edge_layer in layers:
            for u, v in edge_layer:
                qc.rzz(2.0 * gamma * ising.J[(u, v)], u, v)

        # Mixer unitary: exp(-i * beta * sum_i X_i)
        for qubit in range(n):
            qc.rx(2.0 * beta, qubit)

    qc.measure(range(n), range(n))
    return qc, gammas, betas


def _cvar_and_mean_from_counts(
    counts: dict[str, int],
    qubo: QUBOModel,
    alpha: float,
    energy_cache: dict[str, float],
) -> tuple[float, float]:
    """Compute CVaR_alpha energy and full mean expectation from Aer counts."""
    total_shots = sum(counts.values())
    samples: list[tuple[float, int]] = []
    mean_sum = 0.0

    for raw_bitstr, count in counts.items():
        bitstr = raw_bitstr[::-1]  # Qiskit orders bitstrings q_{n-1}...q_0
        energy = energy_cache.get(bitstr)
        if energy is None:
            energy = qubo.evaluate(bitstr)
            energy_cache[bitstr] = energy
        samples.append((energy, count))
        mean_sum += energy * count

    mean_energy = mean_sum / float(total_shots)
    if alpha >= 1.0:
        return mean_energy, mean_energy

    samples.sort(key=lambda item: item[0])
    cutoff = max(1, int(np.ceil(alpha * total_shots)))
    taken = 0
    cvar_sum = 0.0
    for energy, count in samples:
        use = min(count, cutoff - taken)
        cvar_sum += energy * use
        taken += use
        if taken >= cutoff:
            break
    return cvar_sum / float(taken), mean_energy


def solve_qubo_with_qaoa(
    instance: FJSPInstance,
    qubo: QUBOModel,
    reps: int = 2,
    shots: int = 2048,
    eval_shots: int = 512,
    cvar_alpha: float = 0.25,
    maxiter: int = 80,
    num_restarts: int = 3,
    max_sim_qubits: int = 20,
    seed: int = 42,
) -> QAOAResult:
    """Solve `qubo` via QAOA on `AerSimulator` (when logical_qubits <= max_sim_qubits)."""
    resources = estimate_qaoa_resources(qubo, reps=reps)
    n = qubo.num_variables

    if n > max_sim_qubits:
        return QAOAResult(
            instance_name=instance.name,
            method_name=qubo.method_name,
            horizon=qubo.horizon,
            reps=reps,
            shots=shots,
            cvar_alpha=cvar_alpha,
            simulated=False,
            skip_reason=(
                f"Logical qubit count ({n}) exceeds classical simulation cap "
                f"(max_sim_qubits={max_sim_qubits}); analytical QAOA circuit "
                "resources reported without statevector execution."
            ),
            logical_qubits=n,
            transpiled_depth=None,
            estimated_parallel_depth=resources.estimated_parallel_depth,
            two_qubit_gates=reps * resources.rzz_gates_per_layer,
            total_gates=resources.total_gates,
            optimal_gammas=(),
            optimal_betas=(),
            best_energy=None,
            expectation_energy=None,
            num_evals=0,
            solver_time_sec=0.0,
            feasible_shot_count=0,
            total_shots=0,
            feasible_shot_pct=0.0,
            best_feasible_solution=None,
            lowest_energy_solution=None,
            top_samples=(),
        )

    t0 = time.perf_counter()
    ising = qubo_to_ising(qubo)
    qc, gammas, betas = build_qaoa_circuit(ising, reps=reps)

    simulator = AerSimulator(seed_simulator=seed)
    transpiled = transpile(qc, simulator, optimization_level=1)
    transpiled_depth = transpiled.depth()
    ops_count = transpiled.count_ops()
    two_qubit_gates = sum(
        cnt
        for gate_name, cnt in ops_count.items()
        if gate_name in {"rzz", "cx", "cz", "ecr", "swap"}
    )
    total_gates = sum(
        cnt for gate_name, cnt in ops_count.items() if gate_name != "measure"
    )

    energy_cache: dict[str, float] = {}
    eval_counter = 0

    # Rescale QUBO angles internally if needed for stable QAOA phase separation
    max_coeff = max(
        [abs(v) for v in ising.h.values()]
        + [abs(v) for v in ising.J.values()]
        + [1.0]
    )
    angle_scale = 1.0 / max_coeff

    def objective_fn(theta: np.ndarray) -> float:
        nonlocal eval_counter
        eval_counter += 1
        g_vals = theta[:reps] * angle_scale
        b_vals = theta[reps:]
        param_map = {
            **{gammas[i]: float(g_vals[i]) for i in range(reps)},
            **{betas[i]: float(b_vals[i]) for i in range(reps)},
        }
        bound = transpiled.assign_parameters(param_map, inplace=False)
        counts = simulator.run(bound, shots=eval_shots).result().get_counts()
        cvar_val, _ = _cvar_and_mean_from_counts(
            counts, qubo, cvar_alpha, energy_cache
        )
        return cvar_val

    rng = np.random.default_rng(seed)
    initial_points: list[np.ndarray] = []
    # 1) Linear adiabatic-inspired ramp schedule
    ramp_g = np.linspace(0.4, 1.2, reps)
    ramp_b = np.linspace(0.7, 0.2, reps)
    initial_points.append(np.concatenate([ramp_g, ramp_b]))
    # 2) Seeded random restarts
    for _ in range(max(0, num_restarts - 1)):
        g_init = rng.uniform(0.1, np.pi, size=reps)
        b_init = rng.uniform(0.1, np.pi / 2.0, size=reps)
        initial_points.append(np.concatenate([g_init, b_init]))

    best_opt_val = float("inf")
    best_theta = initial_points[0]

    for init_theta in initial_points:
        res = minimize(
            objective_fn,
            init_theta,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.4},
        )
        if float(res.fun) < best_opt_val:
            best_opt_val = float(res.fun)
            best_theta = np.asarray(res.x, dtype=float)

    opt_gammas = tuple(float(v * angle_scale) for v in best_theta[:reps])
    opt_betas = tuple(float(v) for v in best_theta[reps:])

    final_map = {
        **{gammas[i]: opt_gammas[i] for i in range(reps)},
        **{betas[i]: opt_betas[i] for i in range(reps)},
    }
    final_qc = transpiled.assign_parameters(final_map, inplace=False)
    final_counts = simulator.run(final_qc, shots=shots).result().get_counts()
    _, mean_energy = _cvar_and_mean_from_counts(
        final_counts, qubo, cvar_alpha, energy_cache
    )

    decoded_rows: list[tuple[str, int, float, DecodedSolution]] = []
    feasible_shots = 0
    best_feasible: DecodedSolution | None = None
    best_feasible_energy = float("inf")
    lowest_energy_sol: DecodedSolution | None = None
    lowest_energy = float("inf")

    for raw_bitstr, count in final_counts.items():
        bitstr = raw_bitstr[::-1]
        sol = decode_bitstring(
            instance,
            qubo.variables,
            bitstr,
            horizon=qubo.horizon,
            qubo_model=qubo,
        )
        assert sol.energy is not None
        decoded_rows.append((bitstr, count, sol.energy, sol))
        if sol.energy < lowest_energy:
            lowest_energy = sol.energy
            lowest_energy_sol = sol
        if sol.validation.is_feasible:
            feasible_shots += count
            if sol.energy < best_feasible_energy:
                best_feasible_energy = sol.energy
                best_feasible = sol

    decoded_rows.sort(key=lambda item: (item[2], -item[1]))
    top_samples = tuple(
        (
            bitstr,
            count,
            energy,
            sol.validation.is_feasible,
            sol.validation.makespan,
        )
        for bitstr, count, energy, sol in decoded_rows[:8]
    )

    elapsed = time.perf_counter() - t0
    feasible_pct = (feasible_shots / float(shots) * 100.0) if shots > 0 else 0.0

    return QAOAResult(
        instance_name=instance.name,
        method_name=qubo.method_name,
        horizon=qubo.horizon,
        reps=reps,
        shots=shots,
        cvar_alpha=cvar_alpha,
        simulated=True,
        skip_reason=None,
        logical_qubits=n,
        transpiled_depth=transpiled_depth,
        estimated_parallel_depth=resources.estimated_parallel_depth,
        two_qubit_gates=two_qubit_gates,
        total_gates=total_gates,
        optimal_gammas=opt_gammas,
        optimal_betas=opt_betas,
        best_energy=lowest_energy,
        expectation_energy=mean_energy,
        num_evals=eval_counter,
        solver_time_sec=elapsed,
        feasible_shot_count=feasible_shots,
        total_shots=shots,
        feasible_shot_pct=feasible_pct,
        best_feasible_solution=best_feasible,
        lowest_energy_solution=lowest_energy_sol,
        top_samples=top_samples,
    )


def extract_fjsp_subinstance(
    instance: FJSPInstance,
    job_ids: tuple[int, ...] = (0, 1),
    max_ops_per_job: int = 2,
) -> FJSPInstance:
    """Extract a tractable sub-instance from a real benchmark dataset."""
    jobs: list[Job] = []
    ops: list[Operation] = []
    op_id = 0
    for new_job_id, src_job_id in enumerate(job_ids):
        src_job = instance.jobs[src_job_id]
        j_ops: list[Operation] = []
        for op_idx, src_op in enumerate(src_job.operations[:max_ops_per_job]):
            op = Operation(
                op_id=op_id,
                job_id=new_job_id,
                op_index=op_idx,
                label=src_op.label,
                alternatives=src_op.alternatives,
            )
            j_ops.append(op)
            ops.append(op)
            op_id += 1
        jobs.append(Job(job_id=new_job_id, operations=tuple(j_ops)))

    return FJSPInstance(
        name=f"{instance.name}_slice_{len(job_ids)}j_{max_ops_per_job}o",
        num_jobs=len(jobs),
        num_machines=instance.num_machines,
        jobs=tuple(jobs),
        operations=tuple(ops),
        source_path=instance.source_path,
        machine_index_base=instance.machine_index_base,
        has_explicit_horizon=False,
    )


def _print_qaoa_result(res: QAOAResult) -> None:
    print(f"--- {res.method_name} ({res.instance_name.upper()}, H={res.horizon}) ---")
    print(
        f"  Simulated       : {res.simulated} | Logical Qubits: {res.logical_qubits} | "
        f"Transpiled Depth: {res.transpiled_depth} | Est. Parallel Depth: {res.estimated_parallel_depth}"
    )
    print(
        f"  2-Qubit Gates   : {res.two_qubit_gates} | Total Gates: {res.total_gates} | "
        f"Runtime: {res.solver_time_sec:.3f}s ({res.num_evals} evals)"
    )
    if not res.simulated:
        print(f"  Note            : {res.skip_reason}")
        return

    print(
        f"  Feasible Shots  : {res.feasible_shot_count}/{res.total_shots} "
        f"({res.feasible_shot_pct:.2f}%) | Best Energy: {res.best_energy:.4f}"
    )
    if res.best_feasible_solution is not None:
        sol = res.best_feasible_solution
        sched = ", ".join(
            f"{e.op_label}:M{e.machine}[{e.start_time},{e.end_time})"
            for e in sol.schedule
        )
        print(
            f"  Best Feasible   : makespan={sol.validation.makespan}, "
            f"energy={sol.energy:.4f} | {sched}"
        )
    else:
        print("  Best Feasible   : None sampled in final shots")


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: QAOA quantum optimization with Qiskit Aer."
    )
    parser.add_argument(
        "--demo-small",
        action="store_true",
        help="Run QAOA on the 12-qubit small manual FJSP verification problem.",
    )
    parser.add_argument(
        "--mk01-slice",
        action="store_true",
        help="Run QAOA on a real MK01 sub-instance comparing reduction methods.",
    )
    parser.add_argument(
        "--instance",
        default="mk01",
        help="Full benchmark instance for analytical QAOA resource estimation (default: mk01).",
    )
    parser.add_argument("--reps", type=int, default=2, help="QAOA depth p (default: 2).")
    parser.add_argument("--shots", type=int, default=2048, help="Aer shots (default: 2048).")
    args = parser.parse_args()

    if args.demo_small:
        print("=" * 84)
        print("Phase 4A: QAOA on Small Manual FJSP (12 Qubits, AerSimulator)")
        print("=" * 84)
        inst, H = build_small_manual_example()
        static_res = apply_static_pruning(inst, build_initial_domains(inst, H), H)
        qubo = build_fjsp_qubo(inst, static_res.domains, H, method_name="Static-Pruned Small Demo")
        qaoa_res = solve_qubo_with_qaoa(inst, qubo, reps=args.reps, shots=args.shots)
        _print_qaoa_result(qaoa_res)
        print()

    if args.mk01_slice:
        print("=" * 84)
        print("Phase 4B: QAOA on Real MK01 Sub-Instance (J0[0..1], J1[0..1])")
        print("=" * 84)
        mk01 = load_brandimarte_instance("mk01")
        sub = extract_fjsp_subinstance(mk01, job_ids=(0, 1), max_ops_per_job=2)
        h_res, _, domains_map, _ = compare_reduction_methods(sub)
        for key, label in (
            ("original", "A. Original"),
            ("static", "B. Static Pruning"),
            ("adaptive", "D. Adaptive Propagation"),
        ):
            qubo = build_fjsp_qubo(sub, domains_map[key], h_res.horizon, method_name=label)
            qaoa_res = solve_qubo_with_qaoa(
                sub, qubo, reps=args.reps, shots=args.shots, max_sim_qubits=20
            )
            _print_qaoa_result(qaoa_res)
        print()

    print("=" * 84)
    print(f"Phase 4C: Analytical QAOA Circuit Resource Comparison on Full {args.instance.upper()}")
    print("=" * 84)
    inst = load_brandimarte_instance(args.instance)
    h_res, _, domains_map, _ = compare_reduction_methods(inst)
    for key, label in (
        ("original", "A. Original"),
        ("static", "B. Static Pruning"),
        ("fixed_depth", "C. Fixed-Depth (k=3)"),
        ("adaptive", "D. Adaptive Propagation"),
    ):
        qubo = build_fjsp_qubo(inst, domains_map[key], h_res.horizon, method_name=label)
        qaoa_res = solve_qubo_with_qaoa(
            inst, qubo, reps=args.reps, shots=args.shots, max_sim_qubits=20
        )
        _print_qaoa_result(qaoa_res)


if __name__ == "__main__":
    _main()
