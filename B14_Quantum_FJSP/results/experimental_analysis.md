# Experimental Analysis Report – B14 Final-Year Project

**Title:** Adaptive Constraint-Propagation-Based Variable Reduction for Quantum Optimization of Flexible Job-Shop Scheduling  
**Primary Author Focus:** Quantum Optimization, QUBO Formulation, QAOA Simulation, and Benchmark Evaluation  
**Benchmarks Used:** Unmodified Brandimarte FJSP instances `mk01`–`mk05` (`Datasets/`)

---

## 1. Experimental Setup & Methodological Integrity

1. **Data Integrity:** All `mk01`–`mk05` JSON files were cross-validated against their companion `.txt` files (`0`-indexed machines, positive integer processing times, exact operation counts). No scheduling horizon was assumed from raw files.
2. **Defensible Horizon Derivation:** For each benchmark, a valid scheduling upper bound $H$ was computed constructively via a deterministic 6-rule dispatching portfolio (`ect`, `spt`, `mwr_st`, `mwr_only`, `mor_ct`, `slack`) and verified for full feasibility before generating time-indexed variables $x_{o,m,t}$.
3. **Four-Way Comparison Protocol:** Under the identical derived horizon $H$:
   - **A. Original:** All horizon-fitting candidates $(o, m, t)$ with $0 \le t \le H - p_{o,m}$.
   - **B. Static Pruning:** Job-precedence earliest-start $ES(o)$ and latest-start $LS(o,m)$ bounds.
   - **C. Fixed-Depth ($k=3$):** Static pruning followed by 3 fixed rounds of precedence, compulsory-part timetable, and single-machine preemptive-EDD propagation.
   - **D. Proposed Adaptive Propagation:** Continues propagation only while marginal reduction remains significant relative to preprocessing time, stopping immediately upon convergence (`0` removed) or diminishing returns.
4. **Separation of Synthetic vs. Benchmark Experiments:** The 12-qubit manual QUBO example (`small_manual_demo`) is used strictly for exhaustive-search verification of QUBO correctness; all benchmark metrics come exclusively from `mk01`–`mk05`.

---

## 2. Variable & QUBO Size Reduction Results (`MK01`–`MK05`)

Recorded from [benchmark_metrics_mk01_mk05.csv](benchmark_metrics_mk01_mk05.csv):

| Instance | Jobs / Machines / Ops | Derived $H$ | Original Vars | Static Vars (% Red.) | Adaptive Vars (% Red.) | Original Quad Terms | Adaptive Quad Terms (% Red.) | Adaptive Rounds / Time |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **MK01** | 10 / 6 / 55 | 43 | 4,595 | 3,115 (32.21%) | **2,624 (42.89%)** | 734,829 | **235,087 (68.01%)** | 2 rounds / 23.84 ms |
| **MK02** | 10 / 6 / 58 | 30 | 6,469 | 3,679 (43.13%) | **3,642 (43.70%)** | 1,522,977 | **528,311 (65.31%)** | 2 rounds / 18.64 ms |
| **MK03** | 15 / 8 / 150 | 204 | 87,736 | 65,510 (25.33%) | **58,650 (33.15%)** | 102,402,877 | **50,976,663 (50.22%)** | 4 rounds / 579.14 ms |
| **MK04** | 15 / 8 / 90 | 75 | 12,204 | 8,740 (28.38%) | **8,740 (28.38%)** | 3,004,060 | **1,614,102 (46.27%)** | 1 round / 105.11 ms |
| **MK05** | 15 / 4 / 106 | 185 | 32,448 | 25,197 (22.35%) | **25,197 (22.35%)** | 18,814,387 | **11,999,324 (36.22%)** | 1 round / 166.44 ms |

### Key Analytical Findings

1. **Super-Linear Reduction in QUBO Quadratic Terms:** Removing $22.35\%\text{–}43.70\%$ of binary variables eliminates **$36.22\%\text{–}68.01\%$** of quadratic QUBO couplings (and correspondingly reduces `RZZ` two-qubit entangling gates in QAOA). On MK01, `qubo_time_ms` dropped from `795.18 ms` (Original) to `239.62 ms` (Adaptive).
2. **Bottleneck Machine Propagation (`MK01` & `MK03`):**
   - In **MK01**, machine `M1` has 6 mandatory operations totaling 36 time units inside $H = 43$, enabling single-machine preemptive-EDD pruning to remove `491` variables beyond static pruning in Round 1.
   - In **MK03**, Round 1 EDD pruning (`-5,282` vars) triggers a multi-round cascade of precedence and compulsory-part tightening across Rounds 2 (`-702` vars) and 3 (`-876` vars) before converging at Round 4.
3. **Adaptive Stopping Efficiency (`MK04` & `MK05`):** When machine slack prevents propagation beyond static bounds (`0` additional variables removed in Round 1 on MK04 and MK05), Adaptive Propagation halts immediately after Round 1 (`166.44 ms` vs. `460.98 ms` for Fixed-Depth $k=3$ on MK05), avoiding wasted preprocessing passes.
4. **Preserved Feasibility:** Across all 20 benchmark configurations (5 instances $\times$ 4 methods), `certifying_feasible = True` confirms that propagation never pruned away valid schedule assignments.

---

## 3. Quantum Optimization (QAOA on Qiskit Aer) & Classical Reference (OR-Tools CP-SAT)

### Classical Reference Baseline (OR-Tools CP-SAT)
- **MK01:** `OPTIMAL`, makespan `40` (`0.103s`) vs. constructive horizon `43`
- **MK02:** `FEASIBLE` (within 10s limit), makespan `27` (lower bound `25.0`, `10.019s`) vs. constructive `30`
- **MK03:** `OPTIMAL`, makespan `204` (`0.605s`) — matched by the constructive portfolio (`204`)
- **MK04:** `OPTIMAL`, makespan `60` (`0.655s`) vs. constructive `75`
- **MK05:** `FEASIBLE` (within 10s limit), makespan `177` (lower bound `59.0`, `10.036s`) vs. constructive `185`

### QAOA Simulation Scope & Observed Tractable-Slice Results
Full-scale Brandimarte QUBOs require `2,624`–`58,650` logical qubits after reduction, which exceeds classical statevector simulation capacity (`max_sim_qubits = 20`). Therefore:
- **Full Instances (`MK01`–`MK05`):** Evaluated via exact analytical QAOA resource estimation (logical qubits and edge-degree parallel circuit depth bounds, showing e.g. `1,096 → 702` estimated $p=2$ depth on MK01).
- **Synthetic 12-Qubit Verification:** QAOA on `AerSimulator` ($p=2$, `2048` shots) recovered the exact exhaustive-search optimum (`energy = 0.7500`, `makespan = 3`, `feasible = True`).
- **Real Benchmark 2-Job Slices (`qaoa_slice_metrics_mk01_mk05.csv`):**
  - On **MK01 (`J0[0..1], J1[0..1]`, $H=7$)**, Original (`31` qubits) exceeded the 20-qubit simulator cap, Static Pruning needed `11` qubits (`transpiled_depth = 24`, `56` two-qubit gates, `4.59%` feasible shots, `2.35s`), and **Adaptive Propagation** reduced the model further to **`9` qubits** (`transpiled_depth = 20`, `30` two-qubit gates, **`11.91%` feasible shots**, `1.65s`), finding the optimal slice `makespan = 7` matching OR-Tools CP-SAT.
  - On **MK02 slice ($H=6$)**, Original (`49` qubits) exceeded the simulator cap while Static & Adaptive (`11` qubits) ran on `AerSimulator` in `2.37s` (`11.72%` feasible shots, optimal `makespan = 6`).

---

## 4. Limitations & Honest Assessment

- **No Claim of Quantum Advantage:** Classical OR-Tools CP-SAT solves MK01, MK03, and MK04 to proven optimality in under 1 second, whereas current NISQ-scale simulators only execute small (`<= 20` qubit) slices.
- **Role of Adaptive Reduction:** Constraint propagation serves as a high-leverage quantum compilation/preprocessing stage that shrinks logical qubit counts by `22%–44%` and quadratic couplings by `36%–68%`, directly improving QAOA feasibility rates on simulated subproblems without sacrificing schedule validity.
