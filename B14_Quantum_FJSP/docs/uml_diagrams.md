# UML Diagrams – B14 Quantum FJSP Project

**Title:** Adaptive Constraint-Propagation-Based Variable Reduction for Quantum Optimization of Flexible Job-Shop Scheduling

This document provides five UML diagrams reflecting the actual implemented modules and classes in `B14_Quantum_FJSP/`.

---

## 1. Component / Package Architecture Diagram

```mermaid
flowchart LR
    DS["Datasets (mk01..mk05 JSON & TXT)"] --> DL["data/dataset_loader.py"]
    DL -->|"FJSPInstance"| VG["reduction/variable_generator.py"]
    VG -->|"HorizonResult & DomainMap"| SP["reduction/static_pruning.py"]
    SP -->|"StaticPruningResult"| CP["reduction/constraint_propagation.py"]
    CP -->|"PropagationResult"| AR["reduction/adaptive_reduction.py"]

    AR -->|"Reduced Domains"| QB["optimization/qubo_builder.py"]
    QB -->|"QUBOModel"| QA["optimization/qaoa_solver.py"]
    QA -->|"Sampled Bitstrings"| SD["optimization/solution_decoder.py"]
    SD -->|"ScheduleEntry List"| SV["validation/schedule_validator.py"]

    DL -->|"FJSPInstance"| BR["evaluation/benchmark_runner.py"]
    AR -->|"4-Method Domains"| BR
    QB -->|"QUBOStructureStats"| BR
    QA -->|"QAOAResult"| BR
    SV -->|"ScheduleValidationResult"| BR

    BR -->|"Metrics Rows"| MT["evaluation/metrics.py"]
    BR -->|"Metrics & Schedules"| VZ["evaluation/visualization.py"]
    MT --> OUT["results/ (CSVs, Charts, Analysis)"]
    VZ --> OUT
```

---

## 2. UML Class Diagram

```mermaid
classDiagram
    class FJSPInstance {
        +str name
        +int num_jobs
        +int num_machines
        +tuple~Job~ jobs
        +tuple~Operation~ operations
        +int machine_index_base
        +bool has_explicit_horizon
        +ValidationReport validation_report
        +total_operations() int
        +precedence_pairs() list
        +summary() dict
        +to_dataframe() DataFrame
        +format_table() str
    }

    class Job {
        +int job_id
        +tuple~Operation~ operations
        +num_operations() int
        +min_work_content() int
        +max_work_content() int
    }

    class Operation {
        +int op_id
        +int job_id
        +int op_index
        +str label
        +tuple~MachineAlternative~ alternatives
        +eligible_machines() tuple
        +min_processing_time() int
        +max_processing_time() int
        +processing_time_for(machine) int
    }

    class MachineAlternative {
        +int machine
        +int processing_time
    }

    class ValidationReport {
        +str instance_name
        +bool passed
        +tuple checks
        +format_report() str
    }

    class HorizonResult {
        +int horizon
        +str winning_rule
        +dict rule_makespans
        +tuple~ScheduledOperation~ certifying_schedule
        +int trivial_sum_max_bound
        +float derivation_time_sec
    }

    class SchedulingVariable {
        +int var_id
        +int op_id
        +int job_id
        +int op_index
        +str op_label
        +int machine
        +int start_time
        +int processing_time
    }

    class PropagationResult {
        +str method_name
        +dict domains
        +int initial_variables
        +int remaining_variables
        +int total_removed
        +float reduction_pct
        +int rounds_executed
        +bool converged
        +str stop_reason
    }

    class QUBOModel {
        +str instance_name
        +int horizon
        +str method_name
        +tuple~SchedulingVariable~ variables
        +float constant
        +dict linear
        +dict quadratic
        +num_variables() int
        +logical_qubits() int
        +num_quadratic_terms() int
        +evaluate(bitstring) float
        +evaluate_breakdown(bitstring) EnergyBreakdown
        +to_dense_matrix(symmetric, max_vars) ndarray
        +metrics_summary() dict
    }

    class IsingHamiltonian {
        +int num_qubits
        +float offset
        +dict h
        +dict J
        +evaluate_spin_bits(bits) float
    }

    class QAOAResult {
        +bool simulated
        +int logical_qubits
        +int transpiled_depth
        +int estimated_parallel_depth
        +int two_qubit_gates
        +float best_energy
        +float feasible_shot_pct
        +DecodedSolution best_feasible_solution
    }

    class DecodedSolution {
        +tuple~SchedulingVariable~ active_variables
        +tuple~ScheduleEntry~ schedule
        +ScheduleValidationResult validation
        +float energy
    }

    class ScheduleEntry {
        +int op_id
        +int job_id
        +int op_index
        +str op_label
        +int machine
        +int start_time
        +int processing_time
        +end_time() int
    }

    class ScheduleValidationResult {
        +bool is_feasible
        +int makespan
        +bool assignment_valid
        +bool eligibility_valid
        +bool precedence_valid
        +bool machine_capacity_valid
        +bool horizon_valid
        +format_summary() str
    }

    class CPSATResult {
        +str status
        +int makespan
        +float lower_bound
        +float solve_time_sec
        +bool is_feasible
        +tuple~ScheduleEntry~ schedule
    }

    FJSPInstance "1" *-- "1..*" Job : contains
    Job "1" *-- "1..*" Operation : ordered ops
    Operation "1" *-- "1..*" MachineAlternative : eligible machines
    FJSPInstance "1" o-- "0..1" ValidationReport : validated by
    FJSPInstance --> HorizonResult : derives horizon
    PropagationResult --> SchedulingVariable : materializes
    QUBOModel "1" *-- "1..*" SchedulingVariable : indexes
    QUBOModel --> IsingHamiltonian : converts via qubo_to_ising
    QAOAResult o-- DecodedSolution : best feasible
    DecodedSolution "1" *-- "0..*" ScheduleEntry : decodes
    DecodedSolution "1" *-- "1" ScheduleValidationResult : checked by
    CPSATResult "1" *-- "0..*" ScheduleEntry : reference schedule
```

---

## 3. UML Sequence Diagram (End-to-End Pipeline)

```mermaid
sequenceDiagram
    actor User
    participant Main as main.py
    participant Loader as dataset_loader
    participant Red as adaptive_reduction
    participant QUBO as qubo_builder
    participant QAOA as qaoa_solver (Aer)
    participant Decoder as solution_decoder
    participant Val as schedule_validator
    participant CPSAT as benchmark_runner (OR-Tools)
    participant Out as metrics & visualization

    User->>Main: Run python B14_Quantum_FJSP/main.py
    Main->>Loader: load_brandimarte_instance("mk01".."mk05")
    Loader-->>Main: Validated FJSPInstance

    Main->>Red: compare_reduction_methods(instance)
    Red->>Red: derive_scheduling_horizon() -> H
    Red->>Red: Method A (Original) & Method B (Static)
    Red->>Red: Method C (Fixed-Depth) & Method D (Adaptive)
    Red-->>Main: Reduced DomainMaps & reduction metrics

    Main->>QUBO: build_fjsp_qubo() / analyze_fjsp_qubo_structure()
    QUBO-->>Main: QUBOModel / QUBOStructureStats

    Main->>QAOA: solve_qubo_with_qaoa(sub_instance, qubo)
    alt logical_qubits <= 20
        QAOA->>QAOA: qubo_to_ising() + build_qaoa_circuit()
        QAOA->>QAOA: COBYLA + AerSimulator sampling
        QAOA->>Decoder: decode_bitstring(sampled_bits)
        Decoder->>Val: validate_schedule(entries, H)
        Val-->>Decoder: ScheduleValidationResult
        Decoder-->>QAOA: DecodedSolution
    else logical_qubits > 20
        QAOA->>QAOA: estimate_qaoa_resources(qubo)
    end
    QAOA-->>Main: QAOAResult

    Main->>CPSAT: solve_fjsp_with_cpsat(instance, H)
    CPSAT->>Val: validate_schedule(cpsat_entries, H)
    Val-->>CPSAT: ScheduleValidationResult
    CPSAT-->>Main: CPSATResult

    Main->>Out: save_metrics_csv() & generate_benchmark_charts()
    Out-->>User: CSV tables & PNG charts in results/
```

---

## 4. UML Activity Diagram (Adaptive Constraint Propagation & QUBO Pipeline)

```mermaid
flowchart TD
    A(["Start"]) --> B["Load & Cross-Validate JSON/TXT Dataset"]
    B --> C["Derive Constructive Horizon H via 6-Rule Portfolio"]
    C --> D["Generate Initial Time-Indexed Candidates x_{o,m,t}"]
    D --> E["Apply Static Pruning: ES(o) <= t <= LS(o,m)"]
    E --> F["Run Propagation Round: Precedence + Compulsory Part + EDD"]
    F --> G{"removed_vars == 0?"}
    G -- "Yes (Converged)" --> H["Stop Propagation"]
    G -- "No" --> I{"gain < 0.5% AND rate < 1.0 var/ms?"}
    I -- "Yes (Diminishing Returns)" --> H
    I -- "No" --> J{"rounds < max_rounds?"}
    J -- "Yes" --> F
    J -- "No" --> H
    H --> K["Materialize Surviving Variables & Build QUBO Matrix"]
    K --> L{"logical_qubits <= 20?"}
    L -- "Yes" --> M["Convert to Ising & Run QAOA on AerSimulator"]
    M --> N["Decode Top Bitstrings & Validate Schedule"]
    L -- "No" --> O["Compute Analytical QAOA Gate & Depth Resources"]
    N --> P["Compare Against OR-Tools CP-SAT & Export CSV/Charts"]
    O --> P
    P --> Q(["End"])
```

---

## 5. UML State Diagram (Lifecycle of a Candidate Variable $x_{o,m,t}$)

```mermaid
stateDiagram-v2
    [*] --> Generated : build_initial_domains()
    Generated --> Pruned_Static : Outside [ES(o), LS(o,m)]
    Generated --> Active_Static : Inside static window

    Active_Static --> Pruned_Propagation : Violates precedence, compulsory part, or EDD
    Active_Static --> Surviving_Reduced : Survives adaptive stopping

    Surviving_Reduced --> Encoded_Qubit : Mapped to QUBOModel & Ising qubit
    Encoded_Qubit --> Sampled_One : Measured as 1 in QAOA shot
    Encoded_Qubit --> Sampled_Zero : Measured as 0 in QAOA shot

    Sampled_One --> Validated_Schedule : Passes validate_schedule()
    Sampled_One --> Rejected_Infeasible : Constraint penalty > 0

    Pruned_Static --> [*]
    Pruned_Propagation --> [*]
    Sampled_Zero --> [*]
    Validated_Schedule --> [*]
    Rejected_Infeasible --> [*]
```
