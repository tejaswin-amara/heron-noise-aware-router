from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, hellinger_fidelity
from qiskit.transpiler import Target, generate_preset_pass_manager
from qiskit_aer import AerSimulator

from src.calibration import (
    CalibratedPatch,
    build_heron_patch,
    build_synthetic_topology,
    load_heron_backend,
)
from src.router import RoutedResult, route_circuit
from src.workloads import (
    build_efficient_su2,
    build_qft_no_swaps,
    build_star_ghz,
    default_workloads,
)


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


def ideal_probs(qc: QuantumCircuit, shots: int | None = None) -> dict[str, float]:
    """Exact analytical measurement probabilities in little-endian bitstring order."""
    del shots  # retained for backwards-compatible signature; exact statevector has zero shot noise
    return {k: float(v) for k, v in Statevector.from_instruction(qc).probabilities_dict().items()}


def _extract_final_layout(tqc: QuantumCircuit, num_virtual: int) -> dict[int, int]:
    if tqc.layout is not None:
        final_list = tqc.layout.final_index_layout(filter_ancillas=True)
        return {v: p for v, p in enumerate(final_list)}
    return {v: v for v in range(num_virtual)}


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


def assert_isa_compliant(qc: QuantumCircuit, target: Target) -> None:
    """Preflight gate matching IBM Runtime's `is_isa_circuit` target validation."""
    if target.num_qubits is not None and qc.num_qubits > target.num_qubits:
        raise ValueError(
            f"Circuit has {qc.num_qubits} qubits but target {target.description or ''} has {target.num_qubits}."
        )
    for inst in qc.data:
        name = inst.operation.name
        if name in {"barrier", "store"}:
            continue
        qargs = tuple(qc.find_bit(q).index for q in inst.qubits)
        if not target.instruction_supported(name, qargs):
            raise ValueError(f"Non-ISA instruction {name} on physical qubits {qargs}")


def lift_to_backend_isa(
    res: RoutedResult,
    patch: CalibratedPatch,
    backend_target: Target,
    name: str | None = None,
) -> QuantumCircuit:
    """Lift a patch-routed ISA circuit onto full physical backend qubit indices."""
    num_backend_qubits = backend_target.num_qubits
    if num_backend_qubits is None:
        raise ValueError("Backend target must specify num_qubits")

    n_meas = len(res.final_layout)
    hw_qc = QuantumCircuit(num_backend_qubits, n_meas, name=name or f"{res.isa_circuit.name}_hw")
    hw_qc.global_phase = res.isa_circuit.global_phase

    for inst in res.isa_circuit.data:
        op = inst.operation
        if op.name == "measure":
            continue
        phys_mapped = [patch.original_qubits[res.isa_circuit.find_bit(q).index] for q in inst.qubits]
        if op.name == "cz" and len(phys_mapped) == 2:
            q0, q1 = phys_mapped
            if not backend_target.instruction_supported("cz", (q0, q1)) and backend_target.instruction_supported(
                "cz", (q1, q0)
            ):
                phys_mapped = [q1, q0]
        hw_qc.append(op, phys_mapped)

    for v_q, p_patch in res.final_layout.items():
        hw_qc.measure(patch.original_qubits[p_patch], v_q)

    assert_isa_compliant(hw_qc, backend_target)
    return hw_qc


def run_suite(
    workloads: list[QuantumCircuit],
    patch: CalibratedPatch,
    shots: int = 4096,
    topology_label: str | None = None,
) -> list[BenchmarkRow]:
    topo = topology_label or patch.backend_name
    rows: list[BenchmarkRow] = []

    for qc in workloads:
        ideal = ideal_probs(qc)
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
            final_map = _extract_final_layout(tqc, qc.num_qubits)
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
    ideal = ideal_probs(qft)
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
        final_map = _extract_final_layout(tqc, qft.num_qubits)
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


def _select_hw_workload(kind: str, num_qubits: int = 6) -> QuantumCircuit:
    builders = {
        "star_ghz": lambda: build_star_ghz(num_qubits),
        "qft": lambda: build_qft_no_swaps(num_qubits),
        "efficient_su2": lambda: build_efficient_su2(num_qubits, reps=1, seed=42),
    }
    if kind not in builders:
        raise ValueError(f"Unsupported hw workload: {kind}. Choose from {sorted(builders)}")
    return builders[kind]()


def run_ibm_hardware(
    qc: QuantumCircuit | None = None,
    shots: int = 1024,
    backend_name: str | None = None,
    patch_size: int = 12,
    out_dir: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Compile Hop-BFS and Noise-Dijkstra circuits onto a Heron backend and run 1 batched SamplerV2 job."""
    backend = load_heron_backend(use_live=not dry_run, backend_name=backend_name)
    patch = build_heron_patch(backend=backend, patch_size=patch_size)
    workload = qc or build_star_ghz(6)
    ideal = ideal_probs(workload)
    trivial = {i: i for i in range(workload.num_qubits)}

    hop_res = route_circuit(workload, patch.graph, patch.target, mode="hop", initial_layout=trivial)
    na_res = route_circuit(workload, patch.graph, patch.target, mode="noise_aware", initial_layout=None)

    hw_hop = lift_to_backend_isa(hop_res, patch, backend.target, name=f"{workload.name}_hop_hw")
    hw_na = lift_to_backend_isa(na_res, patch, backend.target, name=f"{workload.name}_noise_aware_hw")

    if dry_run:
        record = {
            "mode": "dry_run",
            "backend": backend.name,
            "workload": workload.name,
            "shots": shots,
            "patch_qubits": list(patch.original_qubits),
            "isa_validated": True,
            "hop_bfs": {"swaps": hop_res.swap_count, "cz_count": hop_res.cz_count, "depth": hw_hop.depth()},
            "noise_aware": {"swaps": na_res.swap_count, "cz_count": na_res.cz_count, "depth": hw_na.depth()},
        }
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "ibm_hw_dry_run.json").write_text(json.dumps(record, indent=2))
        return record

    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    job = sampler.run([hw_hop, hw_na], shots=shots)
    result = job.result()

    def _pub_summary(pub_res, hw_circ: QuantumCircuit, routed: RoutedResult) -> dict:
        creg_name = hw_circ.cregs[0].name
        counts = getattr(pub_res.data, creg_name).get_counts()
        total = sum(counts.values())
        probs = {k: v / total for k, v in counts.items()}
        return {
            "swaps": routed.swap_count,
            "cz_count": routed.cz_count,
            "depth": hw_circ.depth(),
            "hw_fidelity": round(float(hellinger_fidelity(ideal, probs)), 4),
            "counts": counts,
        }

    record = {
        "mode": "live_hardware",
        "job_id": job.job_id(),
        "backend": backend.name,
        "workload": workload.name,
        "shots": shots,
        "patch_qubits": list(patch.original_qubits),
        "hop_bfs": _pub_summary(result[0], hw_hop, hop_res),
        "noise_aware": _pub_summary(result[1], hw_na, na_res),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"ibm_hw_{job.job_id()}.json").write_text(json.dumps(record, indent=2))
    return record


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
    parser.add_argument("--live", action="store_true", help="Pull live IBM Heron calibration via env/saved creds.")
    parser.add_argument("--run-hw", action="store_true", help="Submit batched Hop vs. Noise-Aware SamplerV2 job.")
    parser.add_argument("--dry-run-hw", action="store_true", help="Validate full 156q ISA lift locally without QPU spend.")
    parser.add_argument(
        "--hw-workload",
        choices=("star_ghz", "qft", "efficient_su2"),
        default="star_ghz",
        help="Workload to execute on IBM Quantum hardware (default: star_ghz).",
    )
    parser.add_argument("--backend", type=str, default=None, help="Target IBM backend name or 'auto' for least-busy Heron.")
    parser.add_argument("--plots", action="store_true", help="Generate 300-DPI PPT figures into results/.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    backend = load_heron_backend(use_live=args.live, backend_name=args.backend)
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

    if args.dry_run_hw or args.run_hw:
        hw_qc = _select_hw_workload(args.hw_workload, num_qubits=6)
        hw_rec = run_ibm_hardware(
            qc=hw_qc,
            shots=min(args.shots, 2048),
            backend_name=args.backend,
            patch_size=args.patch_size,
            out_dir=args.out,
            dry_run=args.dry_run_hw and not args.run_hw,
        )
        if hw_rec["mode"] == "dry_run":
            print(
                f"\nHardware ISA dry-run PASSED on {hw_rec['backend']} "
                f"(Hop CZ={hw_rec['hop_bfs']['cz_count']}, Noise-Aware CZ={hw_rec['noise_aware']['cz_count']})"
            )
        else:
            print(
                f"\nIBM Quantum Hardware Run complete: job_id={hw_rec['job_id']} backend={hw_rec['backend']} | "
                f"Hop-BFS fidelity={hw_rec['hop_bfs']['hw_fidelity']:.4f} vs "
                f"Noise-Aware fidelity={hw_rec['noise_aware']['hw_fidelity']:.4f}"
            )

    if args.plots:
        from src.plots import generate_all_figures

        generate_all_figures(patch, main_rows, topo_rows, out_dir=args.out)
        print(f"\nSaved figures and JSON summary to {args.out.resolve()}")


if __name__ == "__main__":
    main()
