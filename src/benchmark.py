from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import hellinger_fidelity
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from src.calibration import CalibratedPatch, build_heron_patch, build_synthetic_topology
from src.router import route_circuit
from src.workloads import build_qft_no_swaps, default_workloads


@dataclass(frozen=True)
class BenchmarkRow:
    workload: str
    topology: str
    strategy: str
    cz_count: int
    depth: int
    swaps: int
    compile_ms: float
    noisy_fidelity: float


def ideal_probs(qc: QuantumCircuit, shots: int = 8192) -> dict[str, float]:
    meas_qc = qc.copy()
    meas_qc.measure_all()
    res = StatevectorSampler(seed=42).run([meas_qc], shots=shots).result()
    counts = res[0].data.meas.get_counts()
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def noisy_probs_mapped(
    isa_qc: QuantumCircuit,
    final_layout: dict[int, int],
    patch: CalibratedPatch,
    shots: int = 4096,
) -> dict[str, float]:
    """Measure final physical qubits mapped back into logical classical bit order 0..n-1."""
    n = len(final_layout)
    meas_qc = QuantumCircuit(isa_qc.num_qubits, n)
    meas_qc.compose(isa_qc, inplace=True)
    for v_qubit, p_qubit in final_layout.items():
        meas_qc.measure(p_qubit, v_qubit)

    sim = AerSimulator(noise_model=patch.noise_model, seed_simulator=42)
    counts = sim.run(meas_qc, shots=shots).result().get_counts()
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def run_suite(
    workloads: list[QuantumCircuit],
    patch: CalibratedPatch,
    shots: int = 4096,
    topology_label: str | None = None,
) -> list[BenchmarkRow]:
    topo = topology_label or patch.backend_name
    rows: list[BenchmarkRow] = []

    for qc in workloads:
        ideal = ideal_probs(qc, shots=max(shots, 8192))
        trivial = {i: i for i in range(qc.num_qubits)}

        for label, mode, init in [
            ("Hop-BFS (trivial layout)", "hop", trivial),
            ("Noise-Dijkstra (trivial layout)", "noise_aware", trivial),
            ("Noise-Dijkstra + Hub Layout", "noise_aware", None),
        ]:
            t0 = time.perf_counter()
            res = route_circuit(qc, patch.graph, patch.target, mode=mode, initial_layout=init)
            dt = (time.perf_counter() - t0) * 1000.0
            noisy = noisy_probs_mapped(res.isa_circuit, res.final_layout, patch, shots=shots)
            rows.append(
                BenchmarkRow(
                    workload=qc.name,
                    topology=topo,
                    strategy=label,
                    cz_count=res.cz_count,
                    depth=res.depth,
                    swaps=res.swap_count,
                    compile_ms=round(dt, 2),
                    noisy_fidelity=round(float(hellinger_fidelity(ideal, noisy)), 4),
                )
            )

        for lvl in (0, 1, 2, 3):
            t0 = time.perf_counter()
            pm = generate_preset_pass_manager(
                optimization_level=lvl, target=patch.target, seed_transpiler=42
            )
            tqc = pm.run(qc)
            dt = (time.perf_counter() - t0) * 1000.0
            if tqc.layout is not None:
                final_list = tqc.layout.final_index_layout(filter_ancillas=True)
                final_map = {v: p for v, p in enumerate(final_list)}
            else:
                final_map = {v: v for v in range(qc.num_qubits)}
            noisy = noisy_probs_mapped(tqc, final_map, patch, shots=shots)
            ops = tqc.count_ops()
            rows.append(
                BenchmarkRow(
                    workload=qc.name,
                    topology=topo,
                    strategy=f"Qiskit Preset L{lvl}",
                    cz_count=int(ops.get("cz", 0)),
                    depth=int(tqc.depth()),
                    swaps=-1,
                    compile_ms=round(dt, 2),
                    noisy_fidelity=round(float(hellinger_fidelity(ideal, noisy)), 4),
                )
            )
    return rows


def run_topology_comparison(heron_patch: CalibratedPatch, shots: int = 4096) -> list[BenchmarkRow]:
    """Compare 6-qubit QFT across Linear (6q), 2x3 Grid, and Heron R2 Heavy-Hex."""
    qft = build_qft_no_swaps(6)
    ideal = ideal_probs(qft, shots=max(shots, 8192))
    patches = [
        ("Linear (6q)", build_synthetic_topology("linear_6q")),
        ("2x3 Grid (6q)", build_synthetic_topology("grid_2x3")),
        (f"Heron R2 Heavy-Hex ({heron_patch.backend_name})", heron_patch),
    ]
    rows: list[BenchmarkRow] = []
    for label, p in patches:
        t0 = time.perf_counter()
        pm = generate_preset_pass_manager(optimization_level=3, target=p.target, seed_transpiler=42)
        tqc = pm.run(qft)
        dt = (time.perf_counter() - t0) * 1000.0
        final_list = tqc.layout.final_index_layout(filter_ancillas=True)
        final_map = {v: phys for v, phys in enumerate(final_list)}
        noisy = noisy_probs_mapped(tqc, final_map, p, shots=shots)
        ops = tqc.count_ops()
        rows.append(
            BenchmarkRow(
                workload=qft.name,
                topology=label,
                strategy="Qiskit Preset L3",
                cz_count=int(ops.get("cz", 0)),
                depth=int(tqc.depth()),
                swaps=-1,
                compile_ms=round(dt, 2),
                noisy_fidelity=round(float(hellinger_fidelity(ideal, noisy)), 4),
            )
        )
    return rows


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    header = "| Workload | Topology | Strategy | CZ Gates | Depth | SWAPs | Compile (ms) | Noisy Fidelity |"
    sep = "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in rows:
        sw = str(r.swaps) if r.swaps >= 0 else "—"
        lines.append(
            f"| {r.workload} | {r.topology} | {r.strategy} | {r.cz_count} | {r.depth} | {sw} | {r.compile_ms:.2f} | {r.noisy_fidelity:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Noise-Aware Qubit Router on IBM Heron R2.")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--patch-size", type=int, default=12)
    parser.add_argument("--live", action="store_true", help="Pull live IBM Heron R2 calibration via env creds.")
    parser.add_argument("--plots", action="store_true", help="Generate 300-DPI PPT figures into results/.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    from src.calibration import load_heron_backend

    backend = load_heron_backend(use_live=args.live)
    patch = build_heron_patch(backend=backend, patch_size=args.patch_size)
    errs = [d["error"] for _, _, d in patch.graph.edges(data=True)]
    print(
        f"Loaded {patch.backend_name} patch ({len(patch.original_qubits)}q, "
        f"original IDs={patch.original_qubits}, CZ error range={min(errs):.4%}..{max(errs):.4%})"
    )

    main_rows = run_suite(default_workloads(6), patch, shots=args.shots)
    topo_rows = run_topology_comparison(patch, shots=args.shots)

    print("\n### Heron R2 Benchmark\n")
    print(format_markdown_table(main_rows))
    print("\n### Multi-Topology QFT Comparison (L3)\n")
    print(format_markdown_table(topo_rows))

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": patch.backend_name,
        "original_qubits": list(patch.original_qubits),
        "cz_error_min": min(errs),
        "cz_error_max": max(errs),
        "heron_benchmark": [asdict(r) for r in main_rows],
        "topology_comparison": [asdict(r) for r in topo_rows],
    }
    (args.out / "benchmark_summary.json").write_text(json.dumps(payload, indent=2))

    if args.plots:
        from src.plots import generate_all_figures

        generate_all_figures(patch, main_rows, topo_rows, out_dir=args.out)
        print(f"\nSaved figures and JSON summary to {args.out.resolve()}")


if __name__ == "__main__":
    main()
