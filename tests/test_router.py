from __future__ import annotations

import math

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, hellinger_fidelity, partial_trace, state_fidelity
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from src.benchmark import (
    assert_isa_compliant,
    ideal_probs,
    inspect_staged_pipeline,
    lift_to_backend_isa,
    noisy_probs_mapped,
    run_ibm_hardware,
    run_suite,
    run_topology_comparison,
    summarize_workloads,
)
from src.calibration import _assemble_patch, build_heron_patch, build_uniform_control_patch
from src.router import route_circuit, select_noise_aware_layout
from src.workloads import build_efficient_su2, build_qft_no_swaps, build_star_ghz, default_workloads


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
    assert patch.graph.number_of_edges() >= 12
    errs = [d["error"] for _, _, d in patch.graph.edges(data=True)]
    assert max(errs) > min(errs) > 0.0


def test_select_layout_ignores_isolated_nodes() -> None:
    g = nx.Graph()
    g.add_nodes_from(range(6))
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5)]:
        g.add_edge(u, v, error=0.01, weight=0.01005)
    qc = build_star_ghz(4)
    layout = select_noise_aware_layout(qc, g)
    assert 0 not in layout.values()


def test_select_layout_deterministic_and_preserves_global_phase() -> None:
    edges = [(0, 1, 0.01), (1, 2, 0.01), (2, 3, 0.01), (3, 0, 0.01)]
    sx = {i: 0.001 for i in range(4)}
    ro = {i: 0.01 for i in range(4)}
    patch = _assemble_patch("uniform_ring", tuple(range(4)), edges, sx, ro)
    qc = build_star_ghz(4)
    qc.global_phase = math.pi / 4

    layout_a = select_noise_aware_layout(qc, patch.graph)
    layout_b = select_noise_aware_layout(qc, patch.graph)
    assert layout_a == layout_b

    res = route_circuit(qc, patch.graph, patch.target, mode="noise_aware")
    assert math.isclose(res.routed_circuit.global_phase, math.pi / 4)
    assert res.total_gates >= res.cz_count > 0


def test_heron_patch_routing_legality_and_exact_fidelity() -> None:
    patch = build_heron_patch(patch_size=12)
    for qc in (build_star_ghz(6), build_qft_no_swaps(6), build_efficient_su2(6, reps=1)):
        for mode in ("hop", "noise_aware"):
            res = route_circuit(qc, patch.graph, patch.target, mode=mode)
            assert_isa_compliant(res.isa_circuit, patch.target)
            for inst in res.isa_circuit.data:
                if len(inst.qubits) == 2:
                    u = res.isa_circuit.find_bit(inst.qubits[0]).index
                    v = res.isa_circuit.find_bit(inst.qubits[1]).index
                    assert patch.graph.has_edge(u, v)
                    assert inst.operation.name == "cz"
            _assert_statevector_equivalent(qc, res.isa_circuit, res.final_layout)


def test_lift_to_backend_isa_passes_strict_156q_heron_target() -> None:
    backend = FakeMarrakesh()
    patch = build_heron_patch(backend=backend, patch_size=12)
    qc = build_star_ghz(6)
    res = route_circuit(qc, patch.graph, patch.target, mode="noise_aware")
    hw_qc = lift_to_backend_isa(res, patch, backend.target)
    assert hw_qc.num_qubits == backend.num_qubits
    assert hw_qc.num_clbits == qc.num_qubits
    assert_isa_compliant(hw_qc, backend.target)

    dry = run_ibm_hardware(qc=qc, shots=512, dry_run=True)
    assert dry["isa_validated"] is True
    assert dry["backend"] == backend.name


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

    ideal = ideal_probs(qc)
    hop_fid = hellinger_fidelity(ideal, noisy_probs_mapped(hop_res.isa_circuit, hop_res.final_layout, patch, shots=4096))
    na_fid = hellinger_fidelity(ideal, noisy_probs_mapped(na_res.isa_circuit, na_res.final_layout, patch, shots=4096))
    assert na_fid > hop_fid + 0.10


def test_benchmark_suite_runs_and_l3_beats_l0() -> None:
    patch = build_heron_patch(patch_size=12)
    rows = run_suite([build_qft_no_swaps(6)], patch, shots=1024)
    by_strat = {r.strategy: r for r in rows}
    assert by_strat["Qiskit Preset L3"].cz_count <= by_strat["Qiskit Preset L0"].cz_count
    assert by_strat["Qiskit Preset L3"].depth <= by_strat["Qiskit Preset L0"].depth
    assert len(by_strat["Qiskit Preset L3"].final_layout) == 6
    assert by_strat["Qiskit Preset L3"].total_gates >= by_strat["Qiskit Preset L3"].cz_count


def test_workload_baselines_and_uniform_heavy_hex_control() -> None:
    baselines = summarize_workloads(default_workloads(6))
    assert len(baselines) == 3
    by_name = {b.workload: b for b in baselines}
    assert by_name["star_ghz_6q"].two_q_gates == 5
    assert by_name["qft_6q"].two_q_gates == 15

    patch = build_heron_patch(patch_size=12)
    uniform_patch = build_uniform_control_patch(patch, cz_error=0.015)
    assert all(math.isclose(d["error"], 0.015) for _, _, d in uniform_patch.graph.edges(data=True))
    topo_rows = run_topology_comparison(patch, shots=512)
    assert len(topo_rows) == 4


def test_staged_pass_manager_inspection_records_all_stages() -> None:
    patch = build_heron_patch(patch_size=12)
    stage_rows = inspect_staged_pipeline(build_star_ghz(6), patch.target, levels=(0, 3))
    stages_l0 = [r.stage for r in stage_rows if r.optimization_level == 0]
    stages_l3 = [r.stage for r in stage_rows if r.optimization_level == 3]
    for expected in ("init", "layout", "routing", "translation", "optimization"):
        assert expected in stages_l0
        assert expected in stages_l3
    final_l3 = [r for r in stage_rows if r.optimization_level == 3 and r.stage == "optimization"][0]
    assert final_l3.swap_count == 0
    assert final_l3.cz_count > 0
