# B14 Final-Year Project: Adaptive Constraint-Propagation-Based Variable Reduction for Quantum Optimization of Flexible Job-Shop Scheduling

**Status:** Phases 1–5 Complete & Verified (`23` automated tests passing)  
**Benchmark Dataset:** Unmodified Brandimarte FJSP instances (`MK01`–`MK05`)

---

## Project Structure

```text
B14_Quantum_FJSP/
├── Datasets/                                   # Unmodified Brandimarte MK01-MK05 (.json & .txt)
├── data/
│   ├── __init__.py
│   └── dataset_loader.py                       # Phase 1: Standardized loader, TXT/JSON validator
├── reduction/
│   ├── __init__.py
│   ├── variable_generator.py                   # Phase 2: Constructive horizon & time-indexed variables
│   ├── static_pruning.py                       # Phase 2: Method B static [ES, LS] bounds
│   ├── constraint_propagation.py               # Phase 2: Method C fixed-depth & EDD/precedence rules
│   └── adaptive_reduction.py                   # Phase 2: Method D adaptive stopping & 4-way comparison
├── optimization/
│   ├── __init__.py
│   ├── qubo_builder.py                         # Phase 3: QUBO formulation, sparse/dense matrix, O(N log N) analyzer
│   ├── solution_decoder.py                     # Phase 3/4: Bitstring decoding & schedule encoding
│   └── qaoa_solver.py                          # Phase 4: Ising conversion, QAOA on Qiskit Aer, resource estimator
├── validation/
│   ├── __init__.py
│   └── schedule_validator.py                   # Phase 3/4/5: Assignment, precedence, capacity & makespan checks
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                              # Phase 5: Benchmark metrics & CSV persistence
│   ├── benchmark_runner.py                     # Phase 5: OR-Tools CP-SAT baseline & benchmark runner
│   └── visualization.py                        # Phase 5: Matplotlib comparison charts & Gantt chart
├── docs/
│   ├── uml_diagrams.md                         # Mermaid UML diagrams (Component, Class, Sequence, Activity, State)
│   ├── generate_uml_pdf.py                     # Vector PDF generator for UML diagrams
│   └── B14_UML_Diagrams.pdf                    # Rendered 5-page landscape UML diagrams PDF
├── notebooks/
│   └── B14_Quantum_FJSP_Walkthrough.ipynb      # Interactive Phases 1-5 walkthrough notebook
├── results/
│   ├── benchmark_metrics_mk01_mk05.csv         # Full 4-method benchmark & CP-SAT metrics
│   ├── qaoa_slice_metrics_mk01_mk05.csv        # Real 2-job slice QAOA AerSimulator metrics
│   ├── experimental_analysis.md                # Full experimental findings & scope analysis
│   ├── variable_reduction_comparison.png       # Variable counts & % reduction chart
│   ├── qubo_quadratic_terms_comparison.png     # QUBO quadratic couplings & % reduction chart
│   ├── preprocessing_and_makespan_comparison.png
│   ├── qaoa_slice_aer_comparison.png
│   └── mk01_cpsat_gantt.png                    # Optimal MK01 schedule Gantt chart (makespan = 40)
├── tests/
│   ├── conftest.py
│   ├── test_dataset_loader.py                  # Phase 1 tests
│   ├── test_phase2_reduction.py                # Phase 2 tests
│   ├── test_phase3_qubo.py                     # Phase 3 tests
│   ├── test_phase4_qaoa.py                     # Phase 4 tests
│   └── test_phase5_evaluation.py               # Phase 5 tests
├── main.py                                     # End-to-end runner (Phases 1-5)
├── pyproject.toml
├── requirements.txt                            # Documented dependencies & imported modules
└── README.md
```

---

## Setup

Install all documented dependencies from either `quantum_project/` or `B14_Quantum_FJSP/`:

```powershell
python -m pip install -r requirements.txt
```

*(See `requirements.txt` for every third-party package, standard-library module, and internal package used across the codebase.)*

---

## Implemented Phases & Summary Results

| Phase | Scope | Key Modules | Verified Highlights |
|---|---|---|---|
| **Phase 1** | Real Dataset Integration | `data/dataset_loader.py` | Validated `MK01–MK05` JSON vs. TXT consistency, `0`-indexed machines, and no assumed horizons. |
| **Phase 2** | Horizon & Variable Reduction | `reduction/*.py` | Constructive portfolio horizon (`MK01 H=43`), 4-way reduction (`MK01: 4,595 -> 2,624`, `42.89%`; `MK02: 43.70%`; `MK03: 33.15%`). |
| **Phase 3** | QUBO Formulation & Decoding | `optimization/qubo_builder.py`, `solution_decoder.py`, `validation/schedule_validator.py` | 12-qubit exhaustive search optimum (`energy=0.7500`, `makespan=3`); `MK01` quadratic terms cut `734,829 -> 235,087` (`68.01%`). |
| **Phase 4** | QAOA on Qiskit Aer | `optimization/qaoa_solver.py` | `MK01` 2-job slice shrunk `31 -> 11 -> 9` qubits (`11.91%` feasible shots, `makespan=7`); analytical depth/gates for full instances. |
| **Phase 5** | CP-SAT, CSVs & Charts | `evaluation/*.py`, `main.py`, `results/`, `docs/`, `notebooks/` | OR-Tools CP-SAT reference (`MK01: 40 OPTIMAL`, `MK03: 204 OPTIMAL`, `MK04: 60 OPTIMAL`), CSVs, 5 PNGs, UML PDF, and report. |

---

## Execution Commands (From `quantum_project`)

- **Run Full End-to-End Pipeline (Phases 1–5 + CSVs + Charts):**
  ```powershell
  python B14_Quantum_FJSP/main.py
  ```
- **Run Phase 1 – Dataset Loader & Validation:**
  ```powershell
  python B14_Quantum_FJSP/data/dataset_loader.py --instance mk01
  ```
- **Run Phase 2 – 4-Way Variable Reduction Comparison:**
  ```powershell
  python B14_Quantum_FJSP/reduction/adaptive_reduction.py --instance all
  ```
- **Run Phase 3 – Small Manual Exhaustive Search & MK01 QUBO Integration:**
  ```powershell
  python B14_Quantum_FJSP/optimization/qubo_builder.py --demo-small --instance mk01
  ```
- **Run Phase 4 – QAOA (`AerSimulator`) Demo & MK01 Resource Analysis:**
  ```powershell
  python B14_Quantum_FJSP/optimization/qaoa_solver.py --demo-small --mk01-slice --instance mk01
  ```
- **Run Phase 5 – Benchmark Evaluation & OR-Tools CP-SAT Comparison:**
  ```powershell
  python B14_Quantum_FJSP/evaluation/benchmark_runner.py --with-qaoa-slices
  ```
- **Regenerate 5-Page UML Diagrams PDF:**
  ```powershell
  python B14_Quantum_FJSP/docs/generate_uml_pdf.py
  ```
- **Run Full Automated Test Suite (`23` tests):**
  ```powershell
  python -m pytest -v
  ```

---

## Documentation & Artifacts

- **Experimental Report:** `results/experimental_analysis.md`
- **UML Diagrams (Mermaid + Vector PDF):** `docs/uml_diagrams.md`, `docs/B14_UML_Diagrams.pdf`
- **Interactive Notebook:** `notebooks/B14_Quantum_FJSP_Walkthrough.ipynb`
- **Benchmark Data:** `results/benchmark_metrics_mk01_mk05.csv`, `results/qaoa_slice_metrics_mk01_mk05.csv`
