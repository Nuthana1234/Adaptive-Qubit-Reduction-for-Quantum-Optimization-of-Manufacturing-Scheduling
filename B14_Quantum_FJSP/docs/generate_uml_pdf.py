"""Generate a multi-page vector PDF containing all 5 UML diagrams for B14_Quantum_FJSP."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

PAGE_SIZE = (14.0, 9.5)  # Wide landscape format so dense UML fits cleanly


def _new_page(title: str, subtitle: str) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=PAGE_SIZE, facecolor="white")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.88])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    fig.text(
        0.5,
        0.965,
        title,
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.932,
        subtitle,
        ha="center",
        va="top",
        fontsize=9.5,
        color="#475569",
    )
    return fig, ax


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    fc: str = "#f8fafc",
    ec: str = "#334155",
    fontsize: float = 8.5,
    bold: bool = True,
    rounding: float = 1.0,
    lw: float = 1.2,
    text_color: str = "#0f172a",
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.2,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    dashed: bool = False,
    color: str = "#334155",
    rad: float = 0.0,
    fontsize: float = 7.5,
) -> None:
    style = "Simple,tail_width=0.6,head_width=4.5,head_length=5.5"
    arrow = patches.FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.15,
        linestyle="--" if dashed else "-",
        color=color,
        zorder=2,
    )
    ax.add_patch(arrow)
    if label:
        lx, ly = (
            label_pos
            if label_pos is not None
            else ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0 + 1.3)
        )
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
            zorder=5,
        )


def _page_component_architecture(pdf: PdfPages) -> None:
    fig, ax = _new_page(
        "1. UML Component / Package Architecture Diagram",
        "B14 Quantum FJSP Modular Pipeline (Datasets -> Reduction -> QUBO -> QAOA / CP-SAT -> Evaluation)",
    )

    # Package container helper
    def pkg(x: float, y: float, w: float, h: float, title: str, fc: str, ec: str) -> None:
        tab_w = min(w, max(16.0, len(title) * 0.65 + 2.0))
        tab = patches.Rectangle((x, y + h), tab_w, 3.4, fc=ec, ec=ec, zorder=1)
        body = patches.Rectangle((x, y), w, h, fc=fc, ec=ec, linewidth=1.4, zorder=1)
        ax.add_patch(body)
        ax.add_patch(tab)
        ax.text(
            x + 0.8,
            y + h + 1.7,
            title,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            zorder=2,
        )

    pkg(2, 66, 20, 22, "<<artifact>> Datasets/", "#f1f5f9", "#475569")
    _draw_box(ax, 3.8, 76, 16.4, 8, "mk01..mk05 (.json & .txt)\nBrandimarte FJSP Benchmarks", fc="white", ec="#64748b", fontsize=8)
    _draw_box(ax, 3.8, 68, 16.4, 6, "Unmodified Benchmark Files\n(10-15 Jobs, 4-8 Machines)", fc="#e2e8f0", ec="#64748b", fontsize=7.5, bold=False)

    pkg(27, 66, 20, 22, "<<package>> data/", "#eff6ff", "#2563eb")
    _draw_box(ax, 28.8, 71, 16.4, 12, "dataset_loader.py\nFJSPInstance, Job, Operation,\nMachineAlternative, ValidationReport", fc="white", ec="#2563eb", fontsize=7.8)

    pkg(52, 60, 45, 31, "<<package>> reduction/", "#ecfdf5", "#059669")
    _draw_box(ax, 54, 78, 19, 10, "variable_generator.py\nHorizon H & Method A (Original)", fc="white", ec="#059669", fontsize=7.6)
    _draw_box(ax, 76, 78, 19, 10, "static_pruning.py\nMethod B: Static [ES, LS]", fc="white", ec="#059669", fontsize=7.6)
    _draw_box(ax, 54, 63, 19, 10, "constraint_propagation.py\nMethod C: Precedence + EDD", fc="white", ec="#059669", fontsize=7.6)
    _draw_box(ax, 76, 63, 19, 10, "adaptive_reduction.py\nMethod D: Adaptive Stopping", fc="#d1fae5", ec="#047857", fontsize=7.6)

    pkg(52, 22, 45, 31, "<<package>> optimization/", "#fef3c7", "#d97706")
    _draw_box(ax, 54, 40, 20, 10, "qubo_builder.py\nQUBOModel & O(N log N) Analyzer", fc="white", ec="#d97706", fontsize=7.6)
    _draw_box(ax, 76, 40, 19, 10, "qaoa_solver.py\nIsing H_C & AerSimulator QAOA", fc="white", ec="#d97706", fontsize=7.6)
    _draw_box(ax, 63, 24.5, 23, 10, "solution_decoder.py\nBitstring <-> ScheduleEntry", fc="white", ec="#d97706", fontsize=7.6)

    pkg(27, 22, 20, 31, "<<package>> validation/", "#fdf2f8", "#db2777")
    _draw_box(ax, 28.8, 31, 16.4, 14, "schedule_validator.py\nAssignment, Eligibility,\nPrecedence, Capacity, Horizon", fc="white", ec="#db2777", fontsize=7.6)

    pkg(2, 2, 45, 16, "<<package>> evaluation/ & main.py", "#eef2ff", "#4f46e5")
    _draw_box(ax, 3.5, 4, 13, 11, "benchmark_runner.py\nOR-Tools CP-SAT +\nQAOA Slice Runner", fc="white", ec="#4f46e5", fontsize=7.2)
    _draw_box(ax, 18, 4, 13, 11, "metrics.py\nCSV Persistence", fc="white", ec="#4f46e5", fontsize=7.2)
    _draw_box(ax, 32.5, 4, 13, 11, "visualization.py\nCharts & Gantt", fc="white", ec="#4f46e5", fontsize=7.2)

    pkg(52, 2, 45, 16, "<<output>> results/ & docs/", "#f8fafc", "#334155")
    _draw_box(ax, 54, 4, 41, 11, "benchmark_metrics_mk01_mk05.csv | qaoa_slice_metrics_mk01_mk05.csv\n5 Matplotlib PNG Charts | experimental_analysis.md | B14_Quantum_FJSP_Walkthrough.ipynb", fc="white", ec="#334155", fontsize=7.4, bold=False)

    # Arrows
    _draw_arrow(ax, (20.3, 78), (28.6, 78), "read", (24.5, 80.2))
    _draw_arrow(ax, (45.4, 80), (53.8, 82), "FJSPInstance", (49.5, 83.2))
    _draw_arrow(ax, (73.2, 83), (75.8, 83), "", None)
    _draw_arrow(ax, (85.5, 77.8), (63.5, 73.2), "", None)
    _draw_arrow(ax, (73.2, 68), (75.8, 68), "", None)
    _draw_arrow(ax, (85.5, 62.8), (64, 50.2), "DomainMap", (77, 56.5))
    _draw_arrow(ax, (74.2, 45), (75.8, 45), "QUBO", (75, 47.2))
    _draw_arrow(ax, (85.5, 39.8), (76, 34.7), "shots", (83, 37.3))
    _draw_arrow(ax, (62.8, 29.5), (45.4, 37), "ScheduleEntry[]", (54, 30.5))
    _draw_arrow(ax, (37, 30.8), (11, 15.2), "Validation", (20, 21.5))
    ax.plot([53.8, 49.5, 49.5, 16], [42, 42, 19.8, 15.2], color="#334155", linestyle="--", linewidth=1.15, zorder=2)
    _draw_arrow(ax, (20, 16.0), (16, 15.2), "QUBOStats", (35, 19.6), dashed=True)
    _draw_arrow(ax, (47.2, 9.5), (53.8, 9.5), "export", (50.5, 11.8))

    pdf.savefig(fig)
    plt.close(fig)


def _draw_uml_class(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    title: str,
    attrs: list[str],
    methods: list[str],
    header_fc: str = "#1e3a8a",
    body_fc: str = "#ffffff",
) -> tuple[float, float, float, float]:
    line_h = 2.05
    title_h = 3.4
    attr_h = max(2.2, len(attrs) * line_h + 0.8) if attrs else 1.8
    meth_h = max(2.2, len(methods) * line_h + 0.8) if methods else 1.8
    total_h = title_h + attr_h + meth_h

    # Outer border
    outer = patches.Rectangle((x, y), w, total_h, fc=body_fc, ec="#334155", linewidth=1.1, zorder=2)
    ax.add_patch(outer)
    # Header
    hdr = patches.Rectangle((x, y + total_h - title_h), w, title_h, fc=header_fc, ec="#334155", linewidth=1.1, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2.0, y + total_h - title_h / 2.0, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4)

    # Divider line between attrs and methods
    div_y = y + meth_h
    ax.plot([x, x + w], [div_y, div_y], color="#475569", linewidth=0.9, zorder=3)

    # Attributes
    cur_y = y + total_h - title_h - 1.3
    for a in attrs:
        ax.text(x + 0.6, cur_y, a, ha="left", va="center", fontsize=6.4, color="#0f172a", zorder=4)
        cur_y -= line_h

    # Methods
    cur_y = div_y - 1.3
    for m in methods:
        ax.text(x + 0.6, cur_y, m, ha="left", va="center", fontsize=6.4, color="#1e293b", zorder=4)
        cur_y -= line_h

    return (x, y, w, total_h)


def _page_class_diagram(pdf: PdfPages) -> None:
    fig, ax = _new_page(
        "2. UML Class Diagram",
        "Core Data Model, Variable Reduction, QUBO/QAOA Optimization, Validation, and Classical Baseline Classes",
    )

    # Top Row: Domain model
    _draw_uml_class(
        ax, 2, 66, 22, "FJSPInstance",
        ["+ name: str", "+ num_jobs: int", "+ num_machines: int", "+ jobs: tuple[Job]", "+ operations: tuple[Operation]", "+ machine_index_base: int", "+ has_explicit_horizon: bool"],
        ["+ total_operations(): int", "+ precedence_pairs(): list", "+ summary(): dict", "+ to_dataframe(): DataFrame"],
        header_fc="#1d4ed8",
    )
    _draw_uml_class(
        ax, 29, 73, 18, "Job",
        ["+ job_id: int", "+ operations: tuple[Operation]"],
        ["+ num_operations(): int", "+ min_work_content(): int", "+ max_work_content(): int"],
        header_fc="#1d4ed8",
    )
    _draw_uml_class(
        ax, 52, 71, 21, "Operation",
        ["+ op_id: int", "+ job_id: int", "+ op_index: int", "+ label: str", "+ alternatives: tuple"],
        ["+ eligible_machines(): tuple", "+ min_processing_time(): int", "+ processing_time_for(m): int"],
        header_fc="#1d4ed8",
    )
    _draw_uml_class(
        ax, 78, 77.5, 20, "MachineAlternative",
        ["+ machine: int", "+ processing_time: int"],
        [],
        header_fc="#1d4ed8",
    )
    _draw_uml_class(
        ax, 78, 60.5, 20, "ValidationReport",
        ["+ instance_name: str", "+ passed: bool", "+ checks: tuple"],
        ["+ format_report(): str"],
        header_fc="#475569",
    )

    # Middle Row: Reduction & QUBO
    _draw_uml_class(
        ax, 2, 36, 22, "HorizonResult",
        ["+ horizon: int", "+ winning_rule: str", "+ rule_makespans: dict", "+ certifying_schedule: tuple", "+ derivation_time_sec: float"],
        [],
        header_fc="#047857",
    )
    _draw_uml_class(
        ax, 29, 36, 20, "PropagationResult",
        ["+ method_name: str", "+ domains: DomainMap", "+ initial_variables: int", "+ remaining_variables: int", "+ reduction_pct: float", "+ rounds_executed: int", "+ stop_reason: str"],
        [],
        header_fc="#047857",
    )
    _draw_uml_class(
        ax, 54, 34, 21, "SchedulingVariable",
        ["+ var_id: int", "+ op_id: int", "+ machine: int", "+ start_time: int", "+ processing_time: int"],
        ["+ end_time(): int", "+ name(): str"],
        header_fc="#b45309",
    )
    _draw_uml_class(
        ax, 78, 30, 20, "QUBOModel",
        ["+ horizon: int", "+ variables: tuple", "+ constant: float", "+ linear: dict", "+ quadratic: dict"],
        ["+ evaluate(bits): float", "+ evaluate_breakdown(bits)", "+ to_dense_matrix(): ndarray", "+ metrics_summary(): dict"],
        header_fc="#b45309",
    )

    # Bottom Row: QAOA, Decoder, Validator, CP-SAT
    _draw_uml_class(
        ax, 78, 3, 20, "IsingHamiltonian",
        ["+ num_qubits: int", "+ offset: float", "+ h: dict", "+ J: dict"],
        ["+ evaluate_spin_bits(bits)"],
        header_fc="#9333ea",
    )
    _draw_uml_class(
        ax, 53, 3, 21, "QAOAResult",
        ["+ simulated: bool", "+ logical_qubits: int", "+ transpiled_depth: int", "+ two_qubit_gates: int", "+ feasible_shot_pct: float", "+ best_feasible_solution"],
        [],
        header_fc="#9333ea",
    )
    _draw_uml_class(
        ax, 29, 3, 20, "DecodedSolution",
        ["+ active_variables: tuple", "+ schedule: tuple", "+ validation: Validation", "+ energy: float"],
        [],
        header_fc="#be185d",
    )
    _draw_uml_class(
        ax, 2, 3, 22, "ScheduleValidationResult",
        ["+ is_feasible: bool", "+ makespan: int", "+ assignment_valid: bool", "+ precedence_valid: bool", "+ machine_capacity_valid: bool"],
        ["+ format_summary(): str"],
        header_fc="#be185d",
    )

    # Relationship arrows
    _draw_arrow(ax, (24, 82), (29, 82), "1..*", (26.5, 83.5))
    _draw_arrow(ax, (47, 82), (52, 82), "1..*", (49.5, 83.5))
    _draw_arrow(ax, (73, 83), (78, 83), "1..*", (75.5, 84.5))
    _draw_arrow(ax, (24, 71), (78, 69), "0..1", (51, 68.5), dashed=True)
    _draw_arrow(ax, (13, 66), (13, 55.5), "derives", (16.5, 61))
    _draw_arrow(ax, (24, 46), (29, 46), "prunes", (26.5, 48))
    _draw_arrow(ax, (49, 46), (54, 46), "1..*", (51.5, 48))
    _draw_arrow(ax, (75, 45), (78, 45), "indexes", (76.5, 49.0))
    _draw_arrow(ax, (88, 30), (88, 19.5), "to_ising", (91.5, 25))
    _draw_arrow(ax, (78, 12), (74, 12), "solves", (76, 14))
    _draw_arrow(ax, (53, 12), (49, 12), "0..1", (51, 14))
    _draw_arrow(ax, (29, 12), (24, 12), "validates", (26.5, 14))

    pdf.savefig(fig)
    plt.close(fig)


def _page_sequence_diagram(pdf: PdfPages) -> None:
    fig, ax = _new_page(
        "3. UML Sequence Diagram",
        "End-to-End Execution Sequence (main.py -> Dataset -> Reduction -> QUBO -> QAOA / CP-SAT -> Validation & Output)",
    )

    participants = [
        (5.0, "User"),
        (16.25, "main.py"),
        (27.5, "dataset_\nloader"),
        (38.75, "adaptive_\nreduction"),
        (50.0, "qubo_\nbuilder"),
        (61.25, "qaoa_solver\n(Aer)"),
        (72.5, "decoder &\nvalidator"),
        (83.75, "benchmark_\n(CP-SAT)"),
        (95.0, "results/"),
    ]

    top_y = 89
    bot_y = 6
    for px, pname in participants:
        _draw_box(ax, px - 4.7, top_y, 9.4, 6.8, pname, fc="#eff6ff", ec="#1d4ed8", fontsize=7.0)
        ax.plot([px, px], [top_y, bot_y], linestyle="--", color="#94a3b8", linewidth=1.0, zorder=1)
        _draw_box(ax, px - 4.5, bot_y - 4.5, 9.0, 4.3, pname.replace("\n", " "), fc="#f8fafc", ec="#64748b", fontsize=6.0, bold=False)

    def msg(x1: float, x2: float, y: float, label: str, dashed: bool = False) -> None:
        _draw_arrow(ax, (x1, y), (x2, y), label, ((x1 + x2) / 2.0, y + 1.5), dashed=dashed, fontsize=6.8)

    msg(5.0, 16.25, 83, "run main.py")
    msg(16.25, 27.5, 78, "load_brandimarte_instance(mk01..mk05)")
    msg(27.5, 16.25, 73, "validated FJSPInstance", dashed=True)
    msg(16.25, 38.75, 68, "compare_reduction_methods(inst)")
    msg(38.75, 16.25, 63, "Horizon H, 4 DomainMaps (Original..Adaptive)", dashed=True)
    msg(16.25, 50.0, 58, "build_fjsp_qubo() / analyze_fjsp_qubo_structure()")
    msg(50.0, 16.25, 53, "QUBOModel / QUBOStructureStats", dashed=True)

    # Alt fragment box for QAOA simulation vs analytical resources
    alt_box = patches.Rectangle((13, 27), 64, 22, fc="#fefce8", ec="#ca8a04", linewidth=1.2, linestyle="-", alpha=0.55, zorder=1)
    ax.add_patch(alt_box)
    ax.text(14, 47.4, "alt [logical_qubits <= 20: Simulate on AerSimulator]", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#854d0e")
    ax.plot([13, 77], [34.5, 34.5], linestyle="--", color="#ca8a04", linewidth=0.9, zorder=2)
    ax.text(14, 32.8, "[else: logical_qubits > 20 -> Analytical QAOA Circuit Resources Only]", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#854d0e")

    msg(16.25, 61.25, 43.5, "solve_qubo_with_qaoa(sub_inst, qubo)")
    msg(61.25, 72.5, 39.5, "decode_bitstring() -> validate_schedule()")
    msg(72.5, 61.25, 36.0, "DecodedSolution (makespan, feasible)", dashed=True)
    msg(61.25, 16.25, 29.5, "QAOAResult (qubits, depth, 2q_gates, shot%)", dashed=True)

    msg(16.25, 83.75, 22, "solve_fjsp_with_cpsat(inst, H)")
    msg(83.75, 72.5, 17.5, "validate_schedule(cpsat_entries)")
    msg(83.75, 16.25, 13, "CPSATResult (makespan, status, time)", dashed=True)
    msg(16.25, 95.0, 8.5, "save CSVs & charts")

    pdf.savefig(fig)
    plt.close(fig)


def _draw_diamond(ax: plt.Axes, cx: float, cy: float, w: float, h: float, label: str) -> None:
    pts = [(cx, cy + h / 2.0), (cx + w / 2.0, cy), (cx, cy - h / 2.0), (cx - w / 2.0, cy)]
    poly = patches.Polygon(pts, closed=True, facecolor="#fef9c3", edgecolor="#b45309", linewidth=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=7.1, fontweight="bold", color="#78350f", zorder=4)


def _page_activity_diagram(pdf: PdfPages) -> None:
    fig, ax = _new_page(
        "4. UML Activity Diagram",
        "Proposed Adaptive Constraint Propagation, QUBO Construction, and QAOA / CP-SAT Decision Flow",
    )

    # Start node
    start = patches.Circle((50, 94), radius=1.5, fc="#0f172a", ec="#0f172a", zorder=4)
    ax.add_patch(start)

    _draw_box(ax, 33, 83, 34, 6.2, "Load & Cross-Validate JSON/TXT Dataset (MK01..MK05)", fc="#eff6ff", ec="#1d4ed8", fontsize=8)
    _draw_box(ax, 33, 73, 34, 6.2, "Derive Constructive Horizon H via 6-Rule Portfolio", fc="#eff6ff", ec="#1d4ed8", fontsize=8)
    _draw_box(ax, 33, 63, 34, 6.2, "Generate Initial Variables & Apply Static [ES, LS] Pruning", fc="#ecfdf5", ec="#059669", fontsize=8)
    _draw_box(ax, 33, 52, 34, 6.8, "Run 1 Propagation Round\n(Precedence Support + Compulsory Part + Preemptive EDD)", fc="#d1fae5", ec="#047857", fontsize=7.8)

    _draw_diamond(ax, 50, 41, 24, 9.5, "removed_vars == 0\nOR diminishing returns?")

    _draw_box(ax, 33, 25, 34, 6.2, "Materialize Surviving Variables & Build/Analyze QUBO", fc="#fef3c7", ec="#d97706", fontsize=8)
    _draw_diamond(ax, 50, 14.5, 22, 8.5, "logical_qubits <= 20?")

    _draw_box(ax, 6, 10.5, 26, 7.8, "Convert to Ising & Run QAOA\non AerSimulator -> Decode & Validate", fc="#f3e8ff", ec="#7e22ce", fontsize=7.6)
    _draw_box(ax, 68, 10.5, 26, 7.8, "Compute Analytical QAOA\nGate & Parallel Depth Resources", fc="#f1f5f9", ec="#475569", fontsize=7.6)

    _draw_box(ax, 33, 1.5, 34, 5.8, "Run OR-Tools CP-SAT Reference & Export CSVs / Charts", fc="#eef2ff", ec="#4f46e5", fontsize=7.8)

    # End node
    end_outer = patches.Circle((82, 4.4), radius=1.9, fc="white", ec="#0f172a", linewidth=1.4, zorder=4)
    end_inner = patches.Circle((82, 4.4), radius=1.1, fc="#0f172a", ec="#0f172a", zorder=5)
    ax.add_patch(end_outer)
    ax.add_patch(end_inner)

    _draw_arrow(ax, (50, 92.4), (50, 89.4))
    _draw_arrow(ax, (50, 82.8), (50, 79.4))
    _draw_arrow(ax, (50, 72.8), (50, 69.4))
    _draw_arrow(ax, (50, 62.8), (50, 59.0))
    _draw_arrow(ax, (50, 51.8), (50, 45.9))

    # Loop back No
    ax.plot([62, 76, 76, 67.3], [41, 41, 55.4, 55.4], color="#334155", linewidth=1.15, zorder=2)
    _draw_arrow(ax, (70, 55.4), (67.2, 55.4))
    ax.text(77.5, 48, "No\n(continue\nrounds)", ha="left", va="center", fontsize=7.2, color="#1e293b")

    _draw_arrow(ax, (50, 36.1), (50, 31.4), "Yes (Stop)", (54.5, 34))
    _draw_arrow(ax, (50, 24.8), (50, 18.9))

    _draw_arrow(ax, (38.8, 14.5), (32.2, 14.5), "Yes", (35.5, 16.3))
    _draw_arrow(ax, (61.2, 14.5), (67.8, 14.5), "No", (64.5, 16.3))

    _draw_arrow(ax, (19, 10.3), (32.8, 5.2))
    _draw_arrow(ax, (81, 10.3), (67.2, 5.2))
    _draw_arrow(ax, (67.2, 4.4), (80.0, 4.4))

    pdf.savefig(fig)
    plt.close(fig)


def _page_state_diagram(pdf: PdfPages) -> None:
    fig, ax = _new_page(
        "5. UML State Machine Diagram",
        "Lifecycle of a Scheduling Candidate Variable $x_{o,m,t}$ from Generation to QAOA Decoding & Validation",
    )

    start = patches.Circle((7, 74), radius=1.5, fc="#0f172a", ec="#0f172a", zorder=4)
    ax.add_patch(start)

    _draw_box(ax, 13, 69, 17, 10, "Generated\n(0 <= t <= H - p)", fc="#eff6ff", ec="#1d4ed8", fontsize=8, rounding=2.0)
    _draw_box(ax, 38, 80, 18, 9, "Pruned_Static\n(Outside [ES, LS])", fc="#fee2e2", ec="#dc2626", fontsize=7.8, rounding=2.0)
    _draw_box(ax, 38, 63, 18, 10, "Active_Static\n(Inside Time Window)", fc="#ecfdf5", ec="#059669", fontsize=7.8, rounding=2.0)
    _draw_box(ax, 66, 80, 20, 9, "Pruned_Propagation\n(Prec / Comp / EDD)", fc="#fee2e2", ec="#dc2626", fontsize=7.8, rounding=2.0)
    _draw_box(ax, 66, 63, 22, 10, "Surviving_Reduced\n(Post Adaptive Stop)", fc="#d1fae5", ec="#047857", fontsize=8, rounding=2.0)

    _draw_box(ax, 66, 40, 22, 10, "Encoded_Qubit\n(QUBOModel & Ising Z_i)", fc="#fef3c7", ec="#d97706", fontsize=8, rounding=2.0)
    _draw_box(ax, 36, 40, 20, 10, "Sampled_One (x=1)\nSelected in QAOA Shot", fc="#f3e8ff", ec="#7e22ce", fontsize=7.8, rounding=2.0)
    _draw_box(ax, 66, 19, 22, 9, "Sampled_Zero (x=0)\nInactive in QAOA Shot", fc="#f1f5f9", ec="#64748b", fontsize=7.8, rounding=2.0)

    _draw_box(ax, 10, 40, 19, 10, "Validated_Schedule\n(Feasible & Makespan)", fc="#dcfce7", ec="#15803d", fontsize=7.8, rounding=2.0)
    _draw_box(ax, 36, 19, 20, 9, "Rejected_Infeasible\n(Penalty > 0)", fc="#fee2e2", ec="#dc2626", fontsize=7.8, rounding=2.0)

    # Terminal bullseye states
    end1_o = patches.Circle((5, 23.5), radius=1.8, fc="white", ec="#0f172a", linewidth=1.3, zorder=4)
    end1_i = patches.Circle((5, 23.5), radius=1.0, fc="#0f172a", ec="#0f172a", zorder=5)
    ax.add_patch(end1_o)
    ax.add_patch(end1_i)
    ax.text(5, 27.2, "Final\nOutput", ha="center", va="bottom", fontsize=7, color="#334155")

    _draw_arrow(ax, (8.6, 74), (12.8, 74))
    _draw_arrow(ax, (30.2, 76), (37.8, 84), "out of bounds", (33, 82.8), fontsize=6.8)
    _draw_arrow(ax, (30.2, 72), (37.8, 68), "within [ES, LS]", (33, 67.5), fontsize=6.8)
    _draw_arrow(ax, (56.2, 70), (65.8, 84), "pruned", (60.5, 79.5), fontsize=6.8)
    _draw_arrow(ax, (56.2, 68), (65.8, 68), "survives", (61, 70), fontsize=6.8)
    _draw_arrow(ax, (77, 62.8), (77, 50.2), "materialize", (81.5, 56.5), fontsize=6.9)
    _draw_arrow(ax, (65.8, 45), (56.2, 45), "shot = 1", (61, 47), fontsize=6.9)
    _draw_arrow(ax, (77, 39.8), (77, 28.2), "shot = 0", (80.5, 34), fontsize=6.9)
    _draw_arrow(ax, (35.8, 45), (29.2, 45), "feasible", (32.5, 47), fontsize=6.9)
    _draw_arrow(ax, (46, 39.8), (46, 28.2), "conflict", (49.5, 34), fontsize=6.9)
    _draw_arrow(ax, (19.5, 39.8), (6.8, 25.0), "accept", (14.5, 34), fontsize=6.9)
    _draw_arrow(ax, (35.8, 23.5), (7.0, 23.5), "discard", (21, 25.3), fontsize=6.9)
    ax.plot([77, 77, 5.0, 5.0], [18.8, 11.5, 11.5, 21.5], color="#64748b", linewidth=1.1, linestyle="--", zorder=2)
    _draw_arrow(ax, (5.0, 17.0), (5.0, 21.5), "inactive", (12.0, 13.0), dashed=True, fontsize=6.8)

    pdf.savefig(fig)
    plt.close(fig)


def generate_all_uml_pdf(output_pdf: str | Path) -> Path:
    out_path = Path(output_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        _page_component_architecture(pdf)
        _page_class_diagram(pdf)
        _page_sequence_diagram(pdf)
        _page_activity_diagram(pdf)
        _page_state_diagram(pdf)
    return out_path


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / "B14_UML_Diagrams.pdf"
    res = generate_all_uml_pdf(dest)
    print(f"Generated UML PDF: {res} ({res.stat().st_size} bytes)")
