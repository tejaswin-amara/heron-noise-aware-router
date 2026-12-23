from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
from qiskit import QuantumCircuit
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary as sel
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import (
    BasisTranslator,
    Optimize1qGatesDecomposition,
    Unroll3qOrMore,
)

from src.calibration import HERON_ISA

_TWO_CZ_GATES = frozenset({"cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"})


def _gate_cz_cost(op_name: str) -> float:
    """Native Heron CZ multiplicity for a 2-qubit operation."""
    if op_name == "swap":
        return 3.0
    return 2.0 if op_name in _TWO_CZ_GATES else 1.0


@dataclass(frozen=True)
class RoutedResult:
    routed_circuit: QuantumCircuit
    isa_circuit: QuantumCircuit
    initial_layout: dict[int, int]  # virtual -> physical
    final_layout: dict[int, int]    # virtual -> physical after SWAPs
    swap_count: int
    total_gates: int
    cz_count: int
    depth: int
    estimated_log_fidelity: float


def select_noise_aware_layout(qc: QuantumCircuit, graph: nx.Graph) -> dict[int, int]:
    """Map highest-interaction virtual qubits onto the cleanest connected physical hub."""
    n = qc.num_qubits
    if graph.number_of_nodes() < n:
        raise ValueError(f"Patch has {graph.number_of_nodes()} qubits, need at least {n}")
    v_deg = {q: 0 for q in range(n)}
    for inst in qc.data:
        if len(inst.qubits) == 2:
            q0 = qc.find_bit(inst.qubits[0]).index
            q1 = qc.find_bit(inst.qubits[1]).index
            v_deg[q0] += 1
            v_deg[q1] += 1
    v_order = sorted(v_deg, key=lambda q: (-v_deg[q], q))

    def _hub_score(p: int) -> tuple[float, int, int]:
        deg = graph.degree(p)
        if deg == 0:
            return (float("inf"), 0, p)
        avg_w = sum(graph[p][nbr]["weight"] for nbr in graph.neighbors(p)) / deg
        return (avg_w, -deg, p)

    best_hub = min(graph.nodes, key=_hub_score)
    chosen = [best_hub]
    while len(chosen) < n:
        candidates = {
            nbr
            for node in chosen
            for nbr in graph.neighbors(node)
            if nbr not in chosen
        }
        if not candidates:
            remaining = [node for node in graph.nodes if node not in chosen]
            chosen.append(min(remaining))
            continue
        next_p = min(
            candidates,
            key=lambda c: (
                min(
                    (graph[c][node]["weight"] for node in chosen if graph.has_edge(c, node)),
                    default=float("inf"),
                ),
                c,
            ),
        )
        chosen.append(next_p)
    return dict(zip(v_order, chosen))


def _best_meeting_paths(
    u: int,
    v: int,
    graph: nx.Graph,
    weight_key: str | None,
    gate_cz_cost: float = 1.0,
) -> tuple[list[int], list[int]]:
    """Find vertex-disjoint shortest paths to an adjacent meeting edge (p, q).

    Minimizes 3 * d_w(u, p) + 3 * d_w(v, q) + gate_cz_cost * w(p, q).
    """
    if graph.has_edge(u, v):
        return [u], [v]

    lengths_u, paths_u = nx.single_source_dijkstra(graph, u, weight=weight_key)
    lengths_v, paths_v = nx.single_source_dijkstra(graph, v, weight=weight_key)

    best_cost = float("inf")
    best_pair: tuple[list[int], list[int]] | None = None
    for a, b, data in graph.edges(data=True):
        edge_w = data["weight"] if weight_key else 1.0
        for p, q in ((a, b), (b, a)):
            if p not in lengths_u or q not in lengths_v:
                continue
            pu, pv = paths_u[p], paths_v[q]
            if set(pu) & set(pv):
                continue
            cost = 3.0 * lengths_u[p] + 3.0 * lengths_v[q] + gate_cz_cost * edge_w
            if cost < best_cost:
                best_cost = cost
                best_pair = (pu, pv)

    if best_pair is None:
        raise RuntimeError(f"Disconnected coupling graph between physical qubits {u} and {v}")
    return best_pair


def _validate_layout(layout: dict[int, int], num_virtual: int, graph: nx.Graph) -> None:
    expected = set(range(num_virtual))
    if set(layout.keys()) != expected:
        raise ValueError(f"initial_layout keys must be 0..{num_virtual - 1}, got {sorted(layout.keys())}")
    phys = list(layout.values())
    if len(set(phys)) != num_virtual:
        raise ValueError("initial_layout must map virtual qubits to distinct physical qubits")
    missing = [p for p in phys if p not in graph.nodes]
    if missing:
        raise ValueError(f"initial_layout physical qubits not in graph: {missing}")


def route_circuit(
    qc: QuantumCircuit,
    graph: nx.Graph,
    target: Target,
    mode: str = "noise_aware",
    initial_layout: dict[int, int] | None = None,
) -> RoutedResult:
    """Route `qc` onto `graph` via unweighted BFS ('hop') or Dijkstra ('noise_aware')."""
    if mode not in {"hop", "noise_aware"}:
        raise ValueError(f"Unsupported mode: {mode}")

    base_qc = PassManager([Unroll3qOrMore(target=target)]).run(qc)
    num_phys = graph.number_of_nodes()
    weight_key = "weight" if mode == "noise_aware" else None

    if initial_layout is None:
        v2p = (
            select_noise_aware_layout(base_qc, graph)
            if mode == "noise_aware"
            else {i: i for i in range(base_qc.num_qubits)}
        )
    else:
        v2p = dict(initial_layout)
    _validate_layout(v2p, base_qc.num_qubits, graph)

    init_snapshot = dict(v2p)
    p2v = {p: v for v, p in v2p.items()}

    routed = QuantumCircuit(num_phys, name=f"{qc.name}_{mode}")
    routed.global_phase = base_qc.global_phase
    swap_count = 0
    log_fid = 0.0

    def apply_swap(p1: int, p2: int) -> None:
        nonlocal swap_count, log_fid
        routed.swap(p1, p2)
        swap_count += 1
        log_fid -= 3.0 * graph[p1][p2]["weight"]
        v1, v2 = p2v.get(p1), p2v.get(p2)
        if v1 is not None:
            v2p[v1] = p2
        if v2 is not None:
            v2p[v2] = p1
        if v1 is not None:
            p2v[p2] = v1
        else:
            p2v.pop(p2, None)
        if v2 is not None:
            p2v[p1] = v2
        else:
            p2v.pop(p1, None)

    for inst in base_qc.data:
        op = inst.operation
        if op.name in {"barrier", "measure"}:
            continue
        v_indices = [base_qc.find_bit(q).index for q in inst.qubits]
        if len(v_indices) == 1:
            routed.append(op, [v2p[v_indices[0]]])
        elif len(v_indices) == 2:
            v0, v1 = v_indices
            p0, p1 = v2p[v0], v2p[v1]
            gate_cz_cost = _gate_cz_cost(op.name)
            if not graph.has_edge(p0, p1):
                path_u, path_v = _best_meeting_paths(p0, p1, graph, weight_key, gate_cz_cost=gate_cz_cost)
                for a, b in zip(path_u[:-1], path_u[1:]):
                    apply_swap(a, b)
                for a, b in zip(path_v[:-1], path_v[1:]):
                    apply_swap(a, b)
            p0, p1 = v2p[v0], v2p[v1]
            if not graph.has_edge(p0, p1):
                raise AssertionError(f"Routing invariant violated: ({p0}, {p1}) not an edge")
            routed.append(op, [p0, p1])
            log_fid -= gate_cz_cost * graph[p0][p1]["weight"]
        else:
            raise ValueError(f"Unexpected {len(v_indices)}-qubit gate after Unroll3qOrMore: {op.name}")

    isa_pm = PassManager(
        [
            BasisTranslator(sel, target_basis=list(HERON_ISA), target=target),
            Optimize1qGatesDecomposition(target=target),
        ]
    )
    isa_qc = isa_pm.run(routed)
    ops = isa_qc.count_ops()
    total_gates = sum(int(v) for k, v in ops.items() if k not in {"barrier", "measure"})
    return RoutedResult(
        routed_circuit=routed,
        isa_circuit=isa_qc,
        initial_layout=init_snapshot,
        final_layout=dict(v2p),
        swap_count=swap_count,
        total_gates=total_gates,
        cz_count=int(ops.get("cz", 0)),
        depth=int(isa_qc.depth()),
        estimated_log_fidelity=log_fid,
    )
