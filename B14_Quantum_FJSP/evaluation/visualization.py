"""Matplotlib visualization generator for Phase 5 experimental comparisons."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from evaluation.metrics import (
    BenchmarkMetricRow,
    QAOASliceMetricRow,
    rows_to_dataframe,
)
from validation.schedule_validator import ScheduleEntry

METHOD_ORDER = [
    "A. Original",
    "B. Static Pruning",
    "C. Fixed-Depth (k=3)",
    "D. Proposed Adaptive Propagation",
]

METHOD_COLORS = {
    "A. Original": "#64748b",
    "B. Static Pruning": "#3b82f6",
    "C. Fixed-Depth (k=3)": "#f59e0b",
    "D. Proposed Adaptive Propagation": "#10b981",
}


def generate_benchmark_charts(
    benchmark_rows: Sequence[BenchmarkMetricRow],
    slice_rows: Sequence[QAOASliceMetricRow] | None = None,
    output_dir: str | Path = "results",
) -> list[Path]:
    """Generate and save comparison charts for MK01-MK05 experimental results."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []

    df = rows_to_dataframe(benchmark_rows)
    instances = list(dict.fromkeys(df["instance"].tolist()))
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]

    # 1. Variable count & reduction (%) across MK01-MK05
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(instances))
    width = 0.19

    for idx, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("instance").reindex(instances)
        offset = (idx - (len(methods) - 1) / 2.0) * width
        axes[0].bar(
            x + offset,
            sub["remaining_variables"].to_numpy(),
            width=width,
            label=method,
            color=METHOD_COLORS.get(method, None),
        )
        if method != "A. Original":
            axes[1].bar(
                x + offset,
                sub["variable_reduction_pct"].to_numpy(),
                width=width,
                label=method,
                color=METHOD_COLORS.get(method, None),
            )

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(instances)
    axes[0].set_ylabel("Binary Decision Variables (log scale)")
    axes[0].set_title("Remaining Decision Variables (MK01-MK05)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(instances)
    axes[1].set_ylabel("Variable Reduction (%)")
    axes[1].set_title("Variable Reduction Percentage vs. Original")
    axes[1].set_ylim(0, 55)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    var_chart = out_path / "variable_reduction_comparison.png"
    fig.savefig(var_chart, dpi=160)
    plt.close(fig)
    saved_files.append(var_chart)

    # 2. QUBO Quadratic Terms & Estimated QAOA Depth
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for idx, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("instance").reindex(instances)
        offset = (idx - (len(methods) - 1) / 2.0) * width
        axes[0].bar(
            x + offset,
            sub["quadratic_terms"].to_numpy(),
            width=width,
            label=method,
            color=METHOD_COLORS.get(method, None),
        )
        if method != "A. Original":
            axes[1].bar(
                x + offset,
                sub["quadratic_reduction_pct"].to_numpy(),
                width=width,
                label=method,
                color=METHOD_COLORS.get(method, None),
            )

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(instances)
    axes[0].set_ylabel("QUBO Quadratic Terms (log scale)")
    axes[0].set_title("QUBO Quadratic Couplings Across Methods")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(instances)
    axes[1].set_ylabel("Quadratic Term Reduction (%)")
    axes[1].set_title("QUBO Quadratic Term Reduction vs. Original")
    axes[1].set_ylim(0, 80)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    quad_chart = out_path / "qubo_quadratic_terms_comparison.png"
    fig.savefig(quad_chart, dpi=160)
    plt.close(fig)
    saved_files.append(quad_chart)

    # 3. Preprocessing Time & CP-SAT vs Constructive Horizon Makespan
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for idx, method in enumerate(methods):
        if method == "A. Original":
            continue
        sub = df[df["method"] == method].set_index("instance").reindex(instances)
        offset = (idx - 2.0) * 0.24
        axes[0].bar(
            x + offset,
            sub["preprocessing_time_ms"].to_numpy(),
            width=0.24,
            label=method,
            color=METHOD_COLORS.get(method, None),
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(instances)
    axes[0].set_ylabel("Preprocessing Time (ms)")
    axes[0].set_title("Preprocessing Overhead (Static vs Fixed-Depth vs Adaptive)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    adap_sub = (
        df[df["method"] == "D. Proposed Adaptive Propagation"]
        .set_index("instance")
        .reindex(instances)
    )
    axes[1].bar(
        x - 0.18,
        adap_sub["certifying_makespan"].to_numpy(),
        width=0.36,
        label="Derived Horizon (Constructive Portfolio)",
        color="#6366f1",
    )
    axes[1].bar(
        x + 0.18,
        adap_sub["cpsat_makespan"].to_numpy(),
        width=0.36,
        label="OR-Tools CP-SAT Reference Makespan",
        color="#14b8a6",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(instances)
    axes[1].set_ylabel("Makespan (time units)")
    axes[1].set_title("Constructive Upper Bound vs OR-Tools CP-SAT Makespan")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    ms_chart = out_path / "preprocessing_and_makespan_comparison.png"
    fig.savefig(ms_chart, dpi=160)
    plt.close(fig)
    saved_files.append(ms_chart)

    # 4. QAOA AerSimulator Slice Comparison (when provided)
    if slice_rows:
        sdf = rows_to_dataframe(slice_rows)
        s_insts = list(dict.fromkeys(sdf["source_instance"].tolist()))
        sx = np.arange(len(s_insts))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

        for idx, m_label in enumerate(
            ["A. Original", "B. Static Pruning", "D. Proposed Adaptive Propagation"]
        ):
            sub = sdf[sdf["method"] == m_label].set_index("source_instance").reindex(s_insts)
            offset = (idx - 1.0) * 0.25
            axes[0].bar(
                sx + offset,
                sub["logical_qubits"].to_numpy(),
                width=0.25,
                label=m_label,
                color=METHOD_COLORS.get(m_label, None),
            )
            if m_label != "A. Original":
                axes[1].bar(
                    sx + (0.18 if "Adaptive" in m_label else -0.18),
                    sub["feasible_shot_pct"].to_numpy(),
                    width=0.34,
                    label=m_label,
                    color=METHOD_COLORS.get(m_label, None),
                )

        axes[0].axhline(20, color="#ef4444", linestyle="--", linewidth=1.2, label="Aer Sim Cap (20 qubits)")
        axes[0].set_xticks(sx)
        axes[0].set_xticklabels(s_insts)
        axes[0].set_ylabel("Logical Qubits Required")
        axes[0].set_title("Real MK01-MK05 2-Job Slices: Qubits Required")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].set_xticks(sx)
        axes[1].set_xticklabels(s_insts)
        axes[1].set_ylabel("Feasible Shot Rate (%)")
        axes[1].set_title("AerSimulator QAOA Feasibility Rate (p=2, 1024 shots)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        qaoa_chart = out_path / "qaoa_slice_aer_comparison.png"
        fig.savefig(qaoa_chart, dpi=160)
        plt.close(fig)
        saved_files.append(qaoa_chart)

    return saved_files


def generate_schedule_gantt_chart(
    schedule: Sequence[ScheduleEntry],
    num_machines: int,
    num_jobs: int,
    title: str,
    output_path: str | Path,
) -> Path:
    """Render a machine-level Gantt chart for a validated FJSP schedule."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10" if num_jobs <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(12, max(4.2, 0.7 * num_machines)))

    for entry in schedule:
        color = cmap(entry.job_id % cmap.N)
        ax.barh(
            y=entry.machine,
            width=entry.processing_time,
            left=entry.start_time,
            height=0.62,
            color=color,
            edgecolor="#1e293b",
            linewidth=0.7,
            alpha=0.9,
        )
        if entry.processing_time >= 2:
            ax.text(
                entry.start_time + entry.processing_time / 2.0,
                entry.machine,
                entry.op_label,
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                fontweight="bold",
            )

    makespan = max((e.end_time for e in schedule), default=0)
    ax.axvline(makespan, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Makespan = {makespan}")
    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f"M{m}" for m in range(num_machines)])
    ax.invert_yaxis()
    ax.set_xlabel("Time")
    ax.set_ylabel("Machine")
    ax.set_title(title)
    ax.set_xlim(0, makespan + 2)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
