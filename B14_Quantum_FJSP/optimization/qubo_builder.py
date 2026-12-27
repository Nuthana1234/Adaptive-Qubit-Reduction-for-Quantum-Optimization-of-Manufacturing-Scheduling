"""QUBO formulation and sparse/dense matrix builder for FJSP scheduling.

Formulates time-indexed Flexible Job-Shop Scheduling over binary variables
x_{o,m,t} in {0, 1} as a Quadratic Unconstrained Binary Optimization (QUBO):

    min_{x in {0,1}^N}  E(x) = sum_i Q_{ii} x_i + sum_{i<j} Q_{ij} x_i x_j + c

where:
1. Assignment penalty A * sum_o (sum_{i in V_o} x_i - 1)^2
2. Precedence penalty B * sum_{(u->v)} sum_{t_i+p_i > t_j} x_i x_j
3. Machine-capacity penalty C * sum_m sum_{overlap([t_i,e_i), [t_j,e_j))} x_i x_j
4. Bounded makespan-proxy objective on job completion times (< A / 2)
"""

from __future__ import annotations

import argparse
import bisect
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance, Job, MachineAlternative, Operation, load_brandimarte_instance
from optimization.solution_decoder import (
    DecodedSolution,
    decode_bitstring,
    encode_schedule_to_bitstring,
    normalize_bitstring,
)
from reduction.adaptive_reduction import compare_reduction_methods
from reduction.variable_generator import (
    DomainMap,
    SchedulingVariable,
    build_initial_domains,
    materialize_variables,
)


@dataclass(frozen=True)
class EnergyBreakdown:
    """Decomposed QUBO energy into constraint penalties and objective cost."""

    total_energy: float
    assignment_penalty: float
    precedence_penalty: float
    capacity_penalty: float
    objective_cost: float


@dataclass(frozen=True)
class QUBOModel:
    """Sparse upper-triangular QUBO representation for time-indexed FJSP."""

    instance_name: str
    horizon: int
    method_name: str
    variables: tuple[SchedulingVariable, ...]
    constant: float
    linear: dict[int, float]
    quadratic: dict[tuple[int, int], float]
    penalty_assign: float
    penalty_prec: float
    penalty_cap: float
    objective_weights: dict[int, float]
    assign_quad_terms: int
    prec_quad_terms: int
    cap_quad_terms: int
    build_time_sec: float
    last_op_ids: frozenset[int]
    precedence_pairs: tuple[tuple[int, int], ...]

    @property
    def num_variables(self) -> int:
        return len(self.variables)

    @property
    def logical_qubits(self) -> int:
        return len(self.variables)

    @property
    def num_linear_terms(self) -> int:
        return sum(1 for val in self.linear.values() if abs(val) > 1e-12)

    @property
    def num_quadratic_terms(self) -> int:
        return len(self.quadratic)

    @property
    def density_pct(self) -> float:
        n = self.num_variables
        max_pairs = n * (n - 1) // 2
        if max_pairs == 0:
            return 0.0
        return (self.num_quadratic_terms / max_pairs) * 100.0

    def evaluate(self, bitstring: str | Sequence[int]) -> float:
        """Evaluate exact QUBO energy E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + c."""
        bits = normalize_bitstring(bitstring, self.num_variables)
        active_set = {idx for idx, b in enumerate(bits) if b == 1}
        energy = self.constant
        for idx in active_set:
            energy += self.linear.get(idx, 0.0)
        for (i, j), coeff in self.quadratic.items():
            if i in active_set and j in active_set:
                energy += coeff
        return energy

    def evaluate_breakdown(self, bitstring: str | Sequence[int]) -> EnergyBreakdown:
        """Compute exact assignment, precedence, capacity, and objective terms."""
        bits = normalize_bitstring(bitstring, self.num_variables)
        active = [self.variables[idx] for idx, b in enumerate(bits) if b == 1]

        by_op: dict[int, int] = defaultdict(int)
        for var in active:
            by_op[var.op_id] += 1

        all_op_ids = {v.op_id for v in self.variables}
        assign_pen = self.penalty_assign * sum(
            (by_op[op_id] - 1) ** 2 for op_id in all_op_ids
        )

        active_by_op: dict[int, list[SchedulingVariable]] = defaultdict(list)
        for var in active:
            active_by_op[var.op_id].append(var)

        prec_violations = 0
        for u_id, v_id in self.precedence_pairs:
            for vu in active_by_op.get(u_id, ()):
                for vv in active_by_op.get(v_id, ()):
                    if vu.end_time > vv.start_time:
                        prec_violations += 1
        prec_pen = self.penalty_prec * prec_violations

        cap_violations = 0
        for idx_a in range(len(active)):
            va = active[idx_a]
            for idx_b in range(idx_a + 1, len(active)):
                vb = active[idx_b]
                if (
                    va.machine == vb.machine
                    and va.op_id != vb.op_id
                    and va.start_time < vb.end_time
                    and vb.start_time < va.end_time
                ):
                    cap_violations += 1
        cap_pen = self.penalty_cap * cap_violations

        obj_cost = sum(
            self.objective_weights.get(var.var_id, 0.0) for var in active
        )
        total = assign_pen + prec_pen + cap_pen + obj_cost

        return EnergyBreakdown(
            total_energy=total,
            assignment_penalty=assign_pen,
            precedence_penalty=prec_pen,
            capacity_penalty=cap_pen,
            objective_cost=obj_cost,
        )

    def to_dense_matrix(
        self, symmetric: bool = False, max_vars: int = 2000
    ) -> np.ndarray:
        """Materialize Q as an N x N NumPy array (upper-triangular or symmetric)."""
        n = self.num_variables
        if n > max_vars:
            raise MemoryError(
                f"Refusing dense matrix for {n} variables (> max_vars={max_vars})."
            )
        q_mat = np.zeros((n, n), dtype=float)
        for idx, val in self.linear.items():
            q_mat[idx, idx] = val
        for (i, j), val in self.quadratic.items():
            if symmetric:
                q_mat[i, j] = val / 2.0
                q_mat[j, i] = val / 2.0
            else:
                q_mat[i, j] = val
        return q_mat

    def metrics_summary(self) -> dict[str, object]:
        """Return compact dictionary of QUBO size and structural metrics."""
        return {
            "instance": self.instance_name.upper(),
            "method": self.method_name,
            "horizon": self.horizon,
            "variables": self.num_variables,
            "logical_qubits": self.logical_qubits,
            "linear_terms": self.num_linear_terms,
            "quadratic_terms": self.num_quadratic_terms,
            "assign_quad": self.assign_quad_terms,
            "prec_quad": self.prec_quad_terms,
            "cap_quad": self.cap_quad_terms,
            "density_pct": round(self.density_pct, 4),
            "build_time_ms": round(self.build_time_sec * 1000.0, 2),
        }


@dataclass(frozen=True)
class QUBOStructureStats:
    """Exact QUBO size and sparsity metrics without full matrix allocation."""

    instance_name: str
    horizon: int
    method_name: str
    num_variables: int
    logical_qubits: int
    num_linear_terms: int
    num_quadratic_terms: int
    assign_quad_terms: int
    prec_quad_terms: int
    cap_quad_terms: int
    prec_cap_overlap_terms: int
    max_variable_degree: int
    estimated_qaoa_parallel_depth_p1: int
    density_pct: float
    analysis_time_sec: float


def analyze_fjsp_qubo_structure(
    instance: FJSPInstance,
    domains: DomainMap,
    horizon: int,
    method_name: str = "QUBO",
) -> QUBOStructureStats:
    """Compute exact QUBO quadratic term counts and QAOA depth bound in O(N log N).

    Avoids allocating multi-million-entry sparse dictionaries for huge instances
    such as MK03 while producing exact term counts identical to `build_fjsp_qubo`.
    """
    t0 = time.perf_counter()
    variables = tuple(materialize_variables(instance, domains))
    n = len(variables)
    if any(not domains[op.op_id] for op in instance.operations):
        raise ValueError("Cannot analyze QUBO: at least one operation has empty domain.")

    vars_by_op: dict[int, list[SchedulingVariable]] = defaultdict(list)
    vars_by_op_machine: dict[tuple[int, int], list[SchedulingVariable]] = defaultdict(list)
    for var in variables:
        vars_by_op[var.op_id].append(var)
        vars_by_op_machine[(var.op_id, var.machine)].append(var)

    deg = [0] * n

    # 1. Assignment terms (disjoint from precedence & capacity)
    assign_quad = 0
    for op in instance.operations:
        op_vars = vars_by_op[op.op_id]
        k = len(op_vars)
        assign_quad += k * (k - 1) // 2
        if k > 1:
            for v in op_vars:
                deg[v.var_id] += k - 1

    # Pre-sort start_times per op and per (op, machine)
    op_starts: dict[int, list[int]] = {}
    op_ends: dict[int, list[int]] = {}
    for op_id, vlist in vars_by_op.items():
        # Sort by start_time for bisect
        s_sorted = sorted(vlist, key=lambda v: v.start_time)
        e_sorted = sorted(vlist, key=lambda v: v.end_time)
        op_starts[op_id] = [v.start_time for v in s_sorted]
        op_ends[op_id] = [v.end_time for v in e_sorted]

    om_starts: dict[tuple[int, int], list[int]] = {}
    om_proc: dict[tuple[int, int], int] = {}
    for key, vlist in vars_by_op_machine.items():
        vlist.sort(key=lambda v: v.start_time)
        om_starts[key] = [v.start_time for v in vlist]
        om_proc[key] = vlist[0].processing_time

    # 2. Precedence terms: end_u > start_v
    prec_pairs = instance.precedence_pairs()
    prec_quad = 0
    for u_id, v_id in prec_pairs:
        v_s = op_starts[v_id]
        for vu in vars_by_op[u_id]:
            cnt = bisect.bisect_left(v_s, vu.end_time)
            prec_quad += cnt
            deg[vu.var_id] += cnt
        u_e = op_ends[u_id]
        n_u = len(u_e)
        for vv in vars_by_op[v_id]:
            cnt = n_u - bisect.bisect_right(u_e, vv.start_time)
            deg[vv.var_id] += cnt

    # 3. Capacity terms: group by machine and distinct ops
    ops_on_machine: dict[int, list[int]] = defaultdict(list)
    for op_id, m_id in vars_by_op_machine:
        ops_on_machine[m_id].append(op_id)

    cap_double = 0
    for m_id, op_ids in ops_on_machine.items():
        for op_a in op_ids:
            va_list = vars_by_op_machine[(op_a, m_id)]
            for op_b in op_ids:
                if op_b == op_a:
                    continue
                vb_starts = om_starts[(op_b, m_id)]
                p_b = om_proc[(op_b, m_id)]
                for va in va_list:
                    lo = bisect.bisect_left(vb_starts, va.start_time - p_b + 1)
                    hi = bisect.bisect_left(vb_starts, va.end_time)
                    cnt = max(0, hi - lo)
                    cap_double += cnt
                    deg[va.var_id] += cnt

    cap_quad = cap_double // 2

    # 4. Exact overlap between E_prec and E_cap (same machine & adjacent op pair)
    prec_cap_overlap = 0
    for u_id, v_id in prec_pairs:
        for m_id in range(instance.num_machines):
            key_u = (u_id, m_id)
            key_v = (v_id, m_id)
            if key_u not in vars_by_op_machine or key_v not in vars_by_op_machine:
                continue
            v_starts = om_starts[key_v]
            p_v = om_proc[key_v]
            for vu in vars_by_op_machine[key_u]:
                lo = bisect.bisect_left(v_starts, vu.start_time - p_v + 1)
                hi = bisect.bisect_left(v_starts, vu.end_time)
                cnt = max(0, hi - lo)
                prec_cap_overlap += cnt
                deg[vu.var_id] -= cnt
            u_starts = om_starts[key_u]
            p_u = om_proc[key_u]
            for vv in vars_by_op_machine[key_v]:
                # Symmetric subtraction on vv: vu.end > vv.start and vv.end > vu.start
                lo = bisect.bisect_left(u_starts, vv.start_time - p_u + 1)
                hi = bisect.bisect_left(u_starts, vv.end_time)
                deg[vv.var_id] -= max(0, hi - lo)

    unique_quad = assign_quad + prec_quad + cap_quad - prec_cap_overlap
    max_deg = max(deg, default=0)
    rzz_depth = (max_deg + 1) if unique_quad > 0 else 0
    # 1 H + 1*(1 RZ + rzz_depth RZZ + 1 RX) + 1 M
    est_depth_p1 = 1 + (1 + rzz_depth + 1) + 1
    max_pairs = n * (n - 1) // 2
    density = (unique_quad / max_pairs * 100.0) if max_pairs > 0 else 0.0

    return QUBOStructureStats(
        instance_name=instance.name,
        horizon=horizon,
        method_name=method_name,
        num_variables=n,
        logical_qubits=n,
        num_linear_terms=n,
        num_quadratic_terms=unique_quad,
        assign_quad_terms=assign_quad,
        prec_quad_terms=prec_quad,
        cap_quad_terms=cap_quad,
        prec_cap_overlap_terms=prec_cap_overlap,
        max_variable_degree=max_deg,
        estimated_qaoa_parallel_depth_p1=est_depth_p1,
        density_pct=density,
        analysis_time_sec=time.perf_counter() - t0,
    )


def build_fjsp_qubo(
    instance: FJSPInstance,
    domains: DomainMap,
    horizon: int,
    method_name: str = "QUBO",
    penalty_assign: float = 10.0,
    penalty_prec: float = 10.0,
    penalty_cap: float = 10.0,
    last_op_obj_budget: float = 2.0,
    inter_op_obj_budget: float = 0.5,
) -> QUBOModel:
    """Construct an FJSP QUBO model from surviving Phase 2 variable domains.

    Total feasible-schedule objective cost is bounded above by
    `last_op_obj_budget + inter_op_obj_budget` (default 2.5 < penalty 10.0),
    ensuring every feasible schedule has strictly lower energy than any
    constraint-violating bitstring.
    """
    t0 = time.perf_counter()

    variables = tuple(materialize_variables(instance, domains))
    if any(not domains[op.op_id] for op in instance.operations):
        raise ValueError("Cannot build QUBO: at least one operation has empty domain.")

    linear: dict[int, float] = defaultdict(float)
    quadratic: dict[tuple[int, int], float] = defaultdict(float)
    constant = 0.0

    # Group variable IDs by operation and by machine.
    vars_by_op: dict[int, list[SchedulingVariable]] = defaultdict(list)
    vars_by_machine: dict[int, list[SchedulingVariable]] = defaultdict(list)
    for var in variables:
        vars_by_op[var.op_id].append(var)
        vars_by_machine[var.machine].append(var)

    # 1. Assignment constraints: A * (sum_{i in V_o} x_i - 1)^2
    assign_quad_terms = 0
    for op in instance.operations:
        op_vars = vars_by_op[op.op_id]
        constant += penalty_assign
        for v in op_vars:
            linear[v.var_id] -= penalty_assign
        n_v = len(op_vars)
        two_a = 2.0 * penalty_assign
        for idx_a in range(n_v):
            id_a = op_vars[idx_a].var_id
            for idx_b in range(idx_a + 1, n_v):
                id_b = op_vars[idx_b].var_id
                key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
                quadratic[key] += two_a
                assign_quad_terms += 1

    # 2. Precedence constraints: B * x_i * x_j when end_i > start_j
    prec_pairs = tuple(instance.precedence_pairs())
    prec_quad_terms = 0
    for u_id, v_id in prec_pairs:
        u_vars = vars_by_op[u_id]
        v_vars = vars_by_op[v_id]
        for vu in u_vars:
            end_u = vu.end_time
            id_u = vu.var_id
            for vv in v_vars:
                if end_u > vv.start_time:
                    id_v = vv.var_id
                    key = (id_u, id_v) if id_u < id_v else (id_v, id_u)
                    quadratic[key] += penalty_prec
                    prec_quad_terms += 1

    # 3. Machine capacity constraints: sort by start_time per machine for O(overlaps) scan.
    cap_quad_terms = 0
    for m_id in range(instance.num_machines):
        m_vars = sorted(
            vars_by_machine.get(m_id, []),
            key=lambda v: (v.start_time, v.end_time, v.var_id),
        )
        n_m = len(m_vars)
        for idx_a in range(n_m):
            va = m_vars[idx_a]
            end_a = va.end_time
            op_a = va.op_id
            id_a = va.var_id
            for idx_b in range(idx_a + 1, n_m):
                vb = m_vars[idx_b]
                if vb.start_time >= end_a:
                    break
                if vb.op_id == op_a:
                    continue
                id_b = vb.var_id
                key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
                quadratic[key] += penalty_cap
                cap_quad_terms += 1

    # 4. Bounded makespan-proxy linear objective
    last_op_ids = frozenset(job.operations[-1].op_id for job in instance.jobs)
    objective_weights: dict[int, float] = {}
    h_float = float(max(horizon, 1))
    last_scale = last_op_obj_budget / float(max(instance.num_jobs, 1))
    inter_count = max(instance.total_operations - instance.num_jobs, 1)
    inter_scale = inter_op_obj_budget / float(inter_count)

    for var in variables:
        ratio = var.end_time / h_float
        if var.op_id in last_op_ids:
            w = last_scale * (ratio * ratio)
        else:
            w = inter_scale * ratio
        objective_weights[var.var_id] = w
        linear[var.var_id] += w

    # Prune accidental exact-zero entries
    clean_linear = {k: v for k, v in linear.items() if abs(v) > 1e-12}
    clean_quadratic = {k: v for k, v in quadratic.items() if abs(v) > 1e-12}
    build_time = time.perf_counter() - t0

    return QUBOModel(
        instance_name=instance.name,
        horizon=horizon,
        method_name=method_name,
        variables=variables,
        constant=constant,
        linear=clean_linear,
        quadratic=clean_quadratic,
        penalty_assign=penalty_assign,
        penalty_prec=penalty_prec,
        penalty_cap=penalty_cap,
        objective_weights=objective_weights,
        assign_quad_terms=assign_quad_terms,
        prec_quad_terms=prec_quad_terms,
        cap_quad_terms=cap_quad_terms,
        build_time_sec=build_time,
        last_op_ids=last_op_ids,
        precedence_pairs=prec_pairs,
    )


def exhaustive_search_qubo(
    instance: FJSPInstance,
    qubo: QUBOModel,
    max_vars: int = 20,
    top_k: int = 5,
) -> list[tuple[float, DecodedSolution, str]]:
    """Brute-force all 2^N bitstrings for small QUBOs to verify optimality."""
    n = qubo.num_variables
    if n > max_vars:
        raise ValueError(
            f"Exhaustive search only supports <= {max_vars} variables, got {n}."
        )

    results: list[tuple[float, DecodedSolution, str]] = []
    for state in range(1 << n):
        bits = [(state >> (n - 1 - k)) & 1 for k in range(n)]
        energy = qubo.evaluate(bits)
        bitstr = "".join(str(b) for b in bits)
        results.append((energy, bits, bitstr))  # type: ignore[arg-type]

    results.sort(key=lambda item: item[0])
    decoded_top: list[tuple[float, DecodedSolution, str]] = []
    for energy, bits, bitstr in results[:top_k]:
        sol = decode_bitstring(
            instance, qubo.variables, bits, horizon=qubo.horizon, qubo_model=qubo  # type: ignore[arg-type]
        )
        decoded_top.append((energy, sol, bitstr))
    return decoded_top


def build_small_manual_example() -> tuple[FJSPInstance, int]:
    """Create a tiny 2-job, 2-machine, 3-operation FJSP example for QUBO verification.

    - Job 0: O0 (M0:2, M1:3) -> O1 (M1:2)
    - Job 1: O2 (M0:2, M1:1)
    - Horizon H = 4 -> 12 variables before static pruning, 10 after static pruning.
    Optimal schedule has makespan = 3 (e.g., J0_O0 on M0 [0,2), J1_O2 on M1 [0,1), J0_O1 on M1 [2,4)? No: M0 [0,2), M1 [2,4) gives 4; wait: J0_O0 M0 [0,2), J0_O1 M1 [2,4) -> 4; J0_O0 M1 [0,3)? No: J0_O1 needs [3,5)>4. So optimal makespan = 4!).
    Actually with H = 4: J0 needs min 2+2=4, so optimal makespan = 4, and J1_O2 can finish at 1 or 2!
    Even better: let J0_O0 (M0:1, M1:2) -> J0_O1 (M1:2), J1_O2 (M0:2, M1:1), H = 4!
    Then:
      - J0_O0 on M0 [0,1) -> J0_O1 on M1 [1,3) (Job 0 finishes at 3)
      - J1_O2 on M1 [0,1) or M0 [1,3) (Job 1 finishes at 1 or 3)
      -> Optimal makespan = 3!
    """
    op0 = Operation(
        op_id=0,
        job_id=0,
        op_index=0,
        label="J0_O0",
        alternatives=(MachineAlternative(0, 1), MachineAlternative(1, 2)),
    )
    op1 = Operation(
        op_id=1,
        job_id=0,
        op_index=1,
        label="J0_O1",
        alternatives=(MachineAlternative(1, 2),),
    )
    op2 = Operation(
        op_id=2,
        job_id=1,
        op_index=0,
        label="J1_O0",
        alternatives=(MachineAlternative(0, 2), MachineAlternative(1, 1)),
    )
    inst = FJSPInstance(
        name="small_manual_demo",
        num_jobs=2,
        num_machines=2,
        jobs=(Job(0, (op0, op1)), Job(1, (op2,))),
        operations=(op0, op1, op2),
        source_path="synthetic://small_manual_demo",
        machine_index_base=0,
        has_explicit_horizon=True,
    )
    return inst, 4


def _run_small_demo() -> None:
    from reduction.static_pruning import apply_static_pruning

    inst, H = build_small_manual_example()
    orig_dom = build_initial_domains(inst, H)
    static_res = apply_static_pruning(inst, orig_dom, H)
    qubo = build_fjsp_qubo(
        inst, static_res.domains, H, method_name="Static-Pruned Small Demo"
    )

    print("=" * 80)
    print("Phase 3A: Small Manual FJSP QUBO & Exhaustive-Search Verification")
    print("=" * 80)
    print(f"Variables (qubits): {qubo.num_variables} (reduced from {sum(len(d) for d in orig_dom.values())})")
    print(f"Linear terms      : {qubo.num_linear_terms}")
    print(f"Quadratic terms   : {qubo.num_quadratic_terms} (assign={qubo.assign_quad_terms}, prec={qubo.prec_quad_terms}, cap={qubo.cap_quad_terms})")
    print(f"Constant offset   : {qubo.constant:.2f}")
    print("\nVariable Index Map:")
    for v in qubo.variables:
        print(f"  x[{v.var_id:2d}] = {v.name} (p={v.processing_time}, end={v.end_time})")

    print("\nQUBO Matrix Q (upper-triangular):")
    q_mat = qubo.to_dense_matrix(symmetric=False)
    print(np.array2string(q_mat, precision=2, suppress_small=True, max_line_width=140))

    print(f"\nRunning exhaustive search over 2^{qubo.num_variables} = {1 << qubo.num_variables} states...")
    top = exhaustive_search_qubo(inst, qubo, max_vars=20, top_k=5)
    for rank, (energy, sol, bitstr) in enumerate(top, start=1):
        bd = qubo.evaluate_breakdown(bitstr)
        sched_str = ", ".join(
            f"{e.op_label}:M{e.machine}[{e.start_time},{e.end_time})"
            for e in sol.schedule
        )
        print(
            f"  #{rank}: energy={energy:.4f} (assign={bd.assignment_penalty:.1f}, "
            f"prec={bd.precedence_penalty:.1f}, cap={bd.capacity_penalty:.1f}, "
            f"obj={bd.objective_cost:.4f}) | feasible={sol.validation.is_feasible} "
            f"| makespan={sol.validation.makespan} | {sched_str}"
        )


def _run_benchmark_qubo(instance_name: str, fixed_rounds: int) -> None:
    inst = load_brandimarte_instance(instance_name, validate=True)
    h_res, phase2_rows, domains_map, _ = compare_reduction_methods(
        inst, fixed_depth_rounds=fixed_rounds
    )
    H = h_res.horizon

    print("=" * 92)
    print(f"Phase 3B: {inst.name.upper()} QUBO Integration Across All 4 Reduction Methods (H={H})")
    print("=" * 92)

    method_pairs = [
        ("original", "A. Original"),
        ("static", "B. Static Pruning"),
        ("fixed_depth", f"C. Fixed-Depth (k={fixed_rounds})"),
        ("adaptive", "D. Adaptive Propagation"),
    ]

    summary_rows: list[dict[str, object]] = []
    for key, label in method_pairs:
        qubo = build_fjsp_qubo(inst, domains_map[key], H, method_name=label)
        bits = encode_schedule_to_bitstring(h_res.certifying_schedule, qubo.variables)
        decoded = decode_bitstring(
            inst, qubo.variables, bits, horizon=H, qubo_model=qubo
        )
        breakdown = qubo.evaluate_breakdown(bits)
        assert decoded.validation.is_feasible
        assert breakdown.assignment_penalty == 0.0
        assert breakdown.precedence_penalty == 0.0
        assert breakdown.capacity_penalty == 0.0

        info = qubo.metrics_summary()
        info["cert_energy"] = round(breakdown.total_energy, 4)
        info["cert_makespan"] = decoded.validation.makespan
        summary_rows.append(info)

    df = pd.DataFrame(summary_rows)
    print(
        df[
            [
                "method",
                "variables",
                "linear_terms",
                "quadratic_terms",
                "assign_quad",
                "prec_quad",
                "cap_quad",
                "density_pct",
                "build_time_ms",
                "cert_energy",
                "cert_makespan",
            ]
        ].to_string(index=False)
    )

    orig_q = int(summary_rows[0]["quadratic_terms"])  # type: ignore[arg-type]
    adap_q = int(summary_rows[3]["quadratic_terms"])  # type: ignore[arg-type]
    q_red = (orig_q - adap_q) / orig_q * 100.0 if orig_q > 0 else 0.0
    print(
        f"\nQuadratic term reduction (Original -> Adaptive): "
        f"{orig_q:,} -> {adap_q:,} ({q_red:.2f}% reduction)"
    )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3: FJSP QUBO builder, small exhaustive verification, and MK01 integration."
    )
    parser.add_argument(
        "--demo-small",
        action="store_true",
        help="Run the small manual 2-job QUBO example and exhaustive search.",
    )
    parser.add_argument(
        "--instance",
        default="mk01",
        help="Benchmark instance to integrate (default: mk01).",
    )
    parser.add_argument(
        "--fixed-rounds",
        type=int,
        default=3,
        help="Fixed-depth rounds for baseline comparison (default: 3).",
    )
    args = parser.parse_args()

    if args.demo_small:
        _run_small_demo()
        print()
    _run_benchmark_qubo(args.instance, args.fixed_rounds)


if __name__ == "__main__":
    _main()
