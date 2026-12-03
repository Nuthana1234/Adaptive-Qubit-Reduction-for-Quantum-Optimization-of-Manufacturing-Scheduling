# Adaptive Qubit Reduction for Quantum Optimization of Manufacturing Scheduling

## 📌 Project Overview

Flexible Job-Shop Scheduling Problem (FJSP) is a manufacturing optimization problem that involves assigning jobs to suitable machines while determining their processing order and starting times.

As the number of jobs and machines increases, the scheduling problem becomes more complex. Converting these problems into quantum optimization models can also result in a large number of decision variables.

This project proposes an **Adaptive Variable Reduction Approach** to remove unnecessary decision variables before applying quantum optimization. The aim is to reduce model complexity while maintaining valid scheduling solutions and schedule quality.

## 🎯 Objectives

- Understand and model the Flexible Job-Shop Scheduling Problem.
- Identify and remove impossible machine assignments and task starting times.
- Apply scheduling constraints to reduce unnecessary decision variables.
- Perform iterative variable reduction.
- Develop an adaptive stopping strategy to determine when reduction should stop.
- Evaluate the reduced model using quantum optimization simulation.
- Compare results with classical optimization methods.

## ⚙️ Proposed Methodology

The project follows these major steps:

1. **Preprocessing:** Identify impossible machine assignments and starting times.
2. **Constraint-Based Variable Reduction:** Remove variables that violate scheduling constraints.
3. **Iterative Reduction:** Repeatedly apply reduction rules to simplify the model.
4. **Adaptive Stopping:** Determine when additional reduction is no longer worth the processing cost.
5. **Quantum Optimization:** Evaluate the reduced problem using the Quantum Approximate Optimization Algorithm (QAOA).
6. **Classical Benchmarking:** Solve and compare the scheduling problem using Google OR-Tools CP-SAT.

## 🔬 Algorithms and Techniques

| Algorithm / Technique | Purpose |
|---|---|
| Constraint-Based Reduction | Eliminate unnecessary variables |
| Iterative Reduction | Apply reduction rules repeatedly |
| Adaptive Stopping | Decide when to stop reducing |
| QAOA | Quantum optimization simulation |
| OR-Tools CP-SAT | Classical optimization benchmark |

## 📂 Dataset

The project uses Flexible Job-Shop Scheduling benchmark instances.

Initial experiments will focus on the Brandimarte benchmark instances:

- MK01
- MK02
- MK03
- MK04
- MK05

These instances contain job and machine information, including processing times and machine eligibility.

## 📊 Evaluation Metrics

The proposed approach will be evaluated based on:

- Number of decision variables before and after reduction.
- Percentage of variables removed.
- Validity of generated schedules.
- Makespan (total time required to complete all jobs).
- Computational time.
- Comparison between reduced and original models.

## 🛠️ Technologies

- **Programming Language:** Python
- **Classical Optimization:** Google OR-Tools CP-SAT
- **Quantum Optimization:** QAOA
- **Quantum Simulation:** To be selected based on implementation requirements.
- **Datasets:** Brandimarte FJSP benchmark instances
- **Development Environment:** Visual Studio Code
- **Version Control:** Git and GitHub

## 📁 Project Structure

```text
Adaptive-Qubit-Reduction-FJSP/
│
├── Datasets/
│   ├── MK01
│   ├── MK02
│   ├── MK03
│   ├── MK04
│   └── MK05
│
├── preprocessing/
│
├── variable_reduction/
│
├── quantum_optimization/
│
├── classical_optimization/
│
├── results/
│
├── notebooks/
│
├── requirements.txt
│
└── README.md
```

*Note: The folder structure represents the planned organization and will be updated as implementation progresses.*

## 🌟 Expected Outcome

The project aims to develop an adaptive variable reduction method that simplifies Flexible Job-Shop Scheduling models before quantum optimization.

The expected outcomes include:

- Reduced decision-variable count.
- Lower model complexity.
- Valid scheduling solutions.
- Evaluation of the trade-off between reduction time and optimization benefits.
- Comparative analysis of quantum and classical optimization approaches.

## 👩‍💻 Project Team

**Project:** Adaptive Qubit Reduction for Quantum Optimization of Manufacturing Scheduling

**Project Type:** B.Tech Final-Year Project

**Domain:** Quantum Computing | Optimization | Manufacturing Scheduling | Artificial Intelligence

## 📌 Project Status

Currently under development. Dataset preparation, problem understanding, methodology design, and algorithm implementation are planned as part of the project.

## 📖 References

- Brandimarte, P. (1993). Routing and scheduling in a flexible job shop by tabu search.
- Google OR-Tools Documentation: https://developers.google.com/optimization
- QAOA: Quantum Approximate Optimization Algorithm.
- Flexible Job-Shop Scheduling benchmark datasets.
