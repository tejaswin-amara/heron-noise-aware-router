from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from src.benchmark import BenchmarkRow
from src.calibration import CalibratedPatch


def plot_heron_patch_heatmap(patch: CalibratedPatch, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    pos = nx.kamada_kawai_layout(patch.graph)
    edges = list(patch.graph.edges(data=True))
    errs = [d["error"] * 100.0 for _, _, d in edges]
    vmin, vmax = min(errs), max(errs)
    if math.isclose(vmin, vmax):
        vmin, vmax = max(0.0, vmin - 0.1), vmax + 0.1
    cmap = plt.cm.RdYlGn_r
    norm = Normalize(vmin=vmin, vmax=vmax)

    nx.draw_networkx_nodes(patch.graph, pos, node_color="#1f2937", node_size=620, ax=ax)
    labels = {i: f"p{i}\n(q{patch.original_qubits[i]})" for i in patch.graph.nodes}
    nx.draw_networkx_labels(patch.graph, pos, labels=labels, font_color="white", font_size=7.5, ax=ax)

    nx.draw_networkx_edges(
        patch.graph,
        pos,
        edgelist=[(u, v) for u, v, _ in edges],
        edge_color=errs,
        edge_cmap=cmap,
        edge_vmin=vmin,
        edge_vmax=vmax,
        width=4.0,
        ax=ax,
    )
    edge_labels = {(u, v): f"{d['error']*100:.2f}%" for u, v, d in edges}
    nx.draw_networkx_edge_labels(patch.graph, pos, edge_labels=edge_labels, font_size=7.5, ax=ax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.85)
    cbar.set_label("Real Heron R2 CZ Error Rate (%)")
    ax.set_title(f"Extracted {patch.graph.number_of_nodes()}-Qubit Heavy-Hex Patch ({patch.backend_name})")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_routing_ablation(rows: list[BenchmarkRow], out_path: Path) -> None:
    strategies = [
        "Hop-BFS (trivial layout)",
        "Noise-Dijkstra (trivial layout)",
        "Noise-Dijkstra + Hub Layout",
        "Qiskit Preset L3",
    ]
    workloads = list(dict.fromkeys(r.workload for r in rows))
    lookup = {(r.workload, r.strategy): r.noisy_fidelity for r in rows}

    x = np.arange(len(workloads))
    width = 0.19
    colors = ["#94a3b8", "#3b82f6", "#10b981", "#6366f1"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, strat in enumerate(strategies):
        vals = [lookup.get((w, strat), 0.0) for w in workloads]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=strat, color=colors[i])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(workloads)
    ax.set_ylabel("Noisy AerSimulator Hellinger Fidelity")
    ax.set_title("Routing Ablation on Real IBM Heron R2 Calibration")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_compiler_levels(rows: list[BenchmarkRow], out_path: Path, workload: str = "qft_6q") -> None:
    order = [
        "Qiskit Preset L0",
        "Qiskit Preset L1",
        "Qiskit Preset L2",
        "Qiskit Preset L3",
        "Noise-Dijkstra + Hub Layout",
    ]
    available = {r.workload for r in rows}
    target_wl = workload if workload in available else next(iter(available), workload)
    sub = {r.strategy: r for r in rows if r.workload == target_wl and r.strategy in order}
    labels = [s.replace("Qiskit Preset ", "") for s in order if s in sub]
    czs = [sub[s].cz_count for s in order if s in sub]
    depths = [sub[s].depth for s in order if s in sub]
    fids = [sub[s].noisy_fidelity for s in order if s in sub]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(labels))
    ax1.bar(x - 0.18, czs, 0.35, label="CZ Gates", color="#0ea5e9")
    ax1.bar(x + 0.18, depths, 0.35, label="Circuit Depth", color="#f59e0b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Count")
    ax1.set_title(f"{target_wl}: Native CZ Count & Depth")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.plot(x, fids, marker="o", linewidth=2.2, color="#10b981")
    for xi, f in zip(x, fids):
        ax2.annotate(f"{f:.3f}", (xi, f), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax2.set_ylim(0, 1.08)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Noisy Hellinger Fidelity")
    ax2.set_title(f"{target_wl}: Compiler Optimization vs. Fidelity")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_topology_comparison(topo_rows: list[BenchmarkRow], out_path: Path) -> None:
    labels = [r.topology for r in topo_rows]
    czs = [r.cz_count for r in topo_rows]
    depths = [r.depth for r in topo_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x - 0.18, czs, 0.35, label="Native CZ Gates", color="#6366f1")
    ax.bar(x + 0.18, depths, 0.35, label="Circuit Depth", color="#ec4899")
    for xi, c, d in zip(x, czs, depths):
        ax.text(xi - 0.18, c + 1, str(c), ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + 0.18, d + 1, str(d), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count (Qiskit L3 on 6-qubit QFT)")
    ax.set_title("Hardware Connectivity Impact: Linear vs. 2x3 Grid vs. Heron R2 Heavy-Hex")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_figures(
    patch: CalibratedPatch,
    main_rows: list[BenchmarkRow],
    topo_rows: list[BenchmarkRow],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_heron_patch_heatmap(patch, out_dir / "fig1_heron_patch_heatmap.png")
    plot_routing_ablation(main_rows, out_dir / "fig2_routing_ablation.png")
    plot_compiler_levels(main_rows, out_dir / "fig3_compiler_levels.png", workload="qft_6q")
    plot_topology_comparison(topo_rows, out_dir / "fig4_topology_comparison.png")
