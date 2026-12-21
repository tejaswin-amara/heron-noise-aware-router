from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, hellinger_fidelity, partial_trace, state_fidelity

from src.benchmark import ideal_probs, noisy_probs_mapped, run_suite
from src.calibration import _assemble_patch, build_heron_patch
from src.router import route_circuit
from src.workloads import build_efficient_su2, build_qft_no_swaps, build_star_ghz


def _assert_statevector_equivalent(
    orig: QuantumCircuit,
    isa_qc: QuantumCircuit,
    final_layout: dict[int, int],
) -> None:
    sv_orig = Statevector.from_instruction(orig)
    sv_full = Statevector.from_instruction(isa_qc)

    used_phys = set(final_layout.values())
    unused = [q for q in range(isa_qc.num_qubits) if q not in used_phys]
    rho_used = partial_trace(sv_full, unused) if unused else sv_full

    sorted_used = sorted(used_phys)
    p2v = {p: v for v, p in final_layout.items()}
    perm = [p2v[p] for p in sorted_used]
    n = orig.num_qubits
    tensor = sv_orig.data.reshape((2,) * n)
    src_axes = [n - 1 - q for q in reversed(perm)]
    sv_expected = Statevector(np.transpose(tensor, src_axes).reshape(-1))
    assert state_fidelity(rho_used, sv_expected) > 1.0 - 1e-10


def test_heron_patch_has_real_cycle_and_error_contrast() -> None:
    patch = build_heron_patch(patch_size=12)
    assert patch.graph.number_of_nodes() == 12
    assert patch.graph.number_of_edges() >= 12  # guaranteed heavy-hex cycle
    errs = [d["error"] for _, _, d in patch.graph.edges(data=True)]
    assert max(errs) > min(errs) > 0.0


def test_heron_patch_routing_legality_and_exact_fidelity() -> None:
    patch = build_heron_patch(patch_size=12)
    for qc in (build_star_ghz(6), build_qft_no_swaps(6), build_efficient_su2(6, reps=1)):
        for mode in ("hop", "noise_aware"):
            res = route_circuit(qc, patch.graph, patch.target, mode=mode)
            for inst in res.isa_circuit.data:
                if len(inst.qubits) == 2:
                    u = res.isa_circuit.find_bit(inst.qubits[0]).index
                    v = res.isa_circuit.find_bit(inst.qubits[1]).index
                    assert patch.graph.has_edge(u, v)
                    assert inst.operation.name == "cz"
            _assert_statevector_equivalent(qc, res.isa_circuit, res.final_layout)


def test_noise_aware_beats_hop_bfs_on_degraded_bridge_hardware() -> None:
    """On a 5-qubit diamond with a degraded 18% shortcut vs. a clean 0.2% detour,
    Noise-Aware Dijkstra uses 1 extra SWAP yet achieves strictly higher AerSimulator fidelity."""
    edges = [(0, 1, 0.18), (1, 2, 0.18), (0, 3, 0.002), (3, 4, 0.002), (4, 2, 0.002)]
    sx = {i: 0.0005 for i in range(5)}
    ro = {i: 0.005 for i in range(5)}
    patch = _assemble_patch("diamond_test", tuple(range(5)), edges, sx, ro)

    qc = QuantumCircuit(3, name="bell_bridge")
    qc.h(0)
    qc.cx(0, 2)
    qc.cx(2, 0)
    qc.cx(0, 2)
    init = {0: 0, 1: 1, 2: 2}

    hop_res = route_circuit(qc, patch.graph, patch.target, mode="hop", initial_layout=init)
    na_res = route_circuit(qc, patch.graph, patch.target, mode="noise_aware", initial_layout=init)

    assert na_res.swap_count > hop_res.swap_count
    assert na_res.estimated_log_fidelity > hop_res.estimated_log_fidelity

    ideal = ideal_probs(qc, shots=8192)
    hop_fid = hellinger_fidelity(ideal, noisy_probs_mapped(hop_res.isa_circuit, hop_res.final_layout, patch, shots=4096))
    na_fid = hellinger_fidelity(ideal, noisy_probs_mapped(na_res.isa_circuit, na_res.final_layout, patch, shots=4096))
    assert na_fid > hop_fid + 0.10


def test_benchmark_suite_runs_and_l3_beats_l0() -> None:
    patch = build_heron_patch(patch_size=12)
    rows = run_suite([build_qft_no_swaps(6)], patch, shots=1024)
    by_strat = {r.strategy: r for r in rows}
    assert by_strat["Qiskit Preset L3"].cz_count <= by_strat["Qiskit Preset L0"].cz_count
    assert by_strat["Qiskit Preset L3"].depth <= by_strat["Qiskit Preset L0"].depth
