from __future__ import annotations

import math
import os
from dataclasses import dataclass

import networkx as nx
from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import CZGate, IGate, RZGate, SXGate, XGate
from qiskit.transpiler import CouplingMap, InstructionProperties, Target
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

HERON_ISA = ("cz", "id", "rz", "sx", "x")


@dataclass(frozen=True)
class CalibratedPatch:
    backend_name: str
    original_qubits: tuple[int, ...]
    graph: nx.Graph  # nodes 0..M-1; edge attrs: error, weight=-ln(1-error)
    coupling_map: CouplingMap
    target: Target
    noise_model: NoiseModel
    readout_errors: dict[int, float]


def connect_ibm_service() -> QiskitRuntimeService:
    """Connect to IBM Quantum Platform via env vars or a saved local account."""
    token = os.getenv("IBM_QUANTUM_TOKEN") or os.getenv("QISKIT_IBM_TOKEN")
    instance = os.getenv("IBM_QUANTUM_INSTANCE") or os.getenv("QISKIT_IBM_INSTANCE")
    channel = (
        os.getenv("IBM_QUANTUM_CHANNEL")
        or os.getenv("QISKIT_IBM_CHANNEL")
        or "ibm_quantum_platform"
    )
    if token:
        kwargs: dict[str, str] = {"channel": channel, "token": token}
        if instance:
            kwargs["instance"] = instance
        return QiskitRuntimeService(**kwargs)
    return QiskitRuntimeService()


def load_heron_backend(use_live: bool = False, backend_name: str | None = None):
    """Load FakeMarrakesh offline or a live IBM Heron (CZ-native) backend."""
    if not use_live:
        return FakeMarrakesh()

    service = connect_ibm_service()
    requested = backend_name or os.getenv("IBM_QUANTUM_BACKEND")
    if requested and requested.lower() != "auto":
        return service.backend(requested)
    return service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=12,
        filters=lambda b: "cz" in b.target,
    )


def _extract_full_graph(backend) -> tuple[nx.Graph, dict[int, float], dict[int, float]]:
    target = backend.target
    g = nx.Graph()
    cz_props = target["cz"] if "cz" in target else {}
    for (u, v), prop in cz_props.items():
        if prop is not None and prop.error is not None and float(prop.error) >= 0.5:
            continue  # skip non-operational/faulty couplers reported with >=50% error
        err = float(prop.error) if (prop is not None and prop.error is not None) else 0.01
        err = min(max(err, 1e-5), 0.49)
        if g.has_edge(u, v):
            err = min(err, g[u][v]["error"])
        g.add_edge(u, v, error=err, weight=-math.log(1.0 - err))

    if g.number_of_nodes() == 0 and target.coupling_map is not None:
        for u, v in target.coupling_map.get_edges():
            g.add_edge(u, v, error=0.01, weight=-math.log(0.99))

    ro_err: dict[int, float] = {}
    sx_err: dict[int, float] = {}
    meas_props = target["measure"] if "measure" in target else {}
    sx_props = target["sx"] if "sx" in target else {}
    for q in g.nodes:
        mp = meas_props.get((q,))
        sp = sx_props.get((q,))
        ro_err[q] = min(max(float(mp.error) if (mp and mp.error is not None) else 0.02, 1e-5), 0.49)
        sx_err[q] = min(max(float(sp.error) if (sp and sp.error is not None) else 0.001, 1e-5), 0.49)
    return g, ro_err, sx_err


def _assemble_patch(
    backend_name: str,
    original_qubits: tuple[int, ...],
    edge_errors: list[tuple[int, int, float]],
    sx_errors: dict[int, float],
    ro_errors: dict[int, float],
) -> CalibratedPatch:
    num_qubits = len(original_qubits)
    patch_g = nx.Graph()
    patch_g.add_nodes_from(range(num_qubits))
    directed_edges: list[tuple[int, int]] = []
    for u, v, raw_err in edge_errors:
        err = min(max(float(raw_err), 1e-5), 0.49)
        patch_g.add_edge(u, v, error=err, weight=-math.log(1.0 - err))
        directed_edges.extend([(u, v), (v, u)])

    cm = CouplingMap(directed_edges)
    target = Target(num_qubits=num_qubits)
    theta = Parameter("θ")
    target.add_instruction(
        RZGate(theta),
        {(i,): InstructionProperties(duration=0.0, error=0.0) for i in range(num_qubits)},
    )
    target.add_instruction(
        IGate(),
        {(i,): InstructionProperties(duration=3.2e-8, error=sx_errors[i]) for i in range(num_qubits)},
    )
    target.add_instruction(
        SXGate(),
        {(i,): InstructionProperties(duration=3.2e-8, error=sx_errors[i]) for i in range(num_qubits)},
    )
    target.add_instruction(
        XGate(),
        {(i,): InstructionProperties(duration=3.2e-8, error=sx_errors[i]) for i in range(num_qubits)},
    )
    target.add_instruction(
        CZGate(),
        {
            edge: InstructionProperties(duration=6.8e-8, error=patch_g[edge[0]][edge[1]]["error"])
            for edge in directed_edges
        },
    )
    target.add_instruction(
        Measure(),
        {(i,): InstructionProperties(duration=1.2e-6, error=ro_errors[i]) for i in range(num_qubits)},
    )

    nm = NoiseModel()
    for i in range(num_qubits):
        nm.add_quantum_error(depolarizing_error(sx_errors[i], 1), ["sx", "x", "id"], [i])
        r = ro_errors[i]
        nm.add_readout_error(ReadoutError([[1.0 - 0.5 * r, 0.5 * r], [r, 1.0 - r]]), [i])
    for u, v, d in patch_g.edges(data=True):
        err2 = depolarizing_error(d["error"], 2)
        nm.add_quantum_error(err2, ["cz"], [u, v])
        nm.add_quantum_error(err2, ["cz"], [v, u])

    return CalibratedPatch(
        backend_name=backend_name,
        original_qubits=original_qubits,
        graph=patch_g,
        coupling_map=cm,
        target=target,
        noise_model=nm,
        readout_errors=dict(ro_errors),
    )


def build_heron_patch(backend=None, patch_size: int = 12) -> CalibratedPatch:
    """Extract a connected heavy-hex cycle patch with maximal real CZ error contrast."""
    backend = backend or load_heron_backend(use_live=False)
    full_g, ro_map, sx_map = _extract_full_graph(backend)
    if full_g.number_of_nodes() < patch_size:
        raise ValueError(
            f"Backend {backend.name} has only {full_g.number_of_nodes()} operational qubits, need {patch_size}"
        )

    best_nodes: tuple[int, ...] | None = None
    best_spread = -1.0
    for cycle in nx.minimum_cycle_basis(full_g):
        if len(cycle) > patch_size:
            continue
        nodes = list(cycle)
        while len(nodes) < patch_size:
            frontier = [nbr for n in nodes for nbr in full_g.neighbors(n) if nbr not in nodes]
            if not frontier:
                break
            nodes.append(min(frontier))
        if len(nodes) != patch_size:
            continue
        sub = full_g.subgraph(nodes)
        errs = [d["error"] for _, _, d in sub.edges(data=True)]
        spread = max(errs) - min(errs)
        if spread > best_spread:
            best_spread = spread
            best_nodes = tuple(sorted(nodes))

    if best_nodes is None:
        # ponytail: acyclic fallback when patch_size < 12; upgrade to cycle-aware subgraph when cycle routing is needed
        largest_cc = max(nx.connected_components(full_g), key=len)
        root = min(largest_cc)
        best_nodes = tuple(sorted(list(nx.bfs_tree(full_g, root))[:patch_size]))

    remap = {old: i for i, old in enumerate(best_nodes)}
    edge_errors = [
        (remap[u], remap[v], data["error"])
        for u, v, data in full_g.subgraph(best_nodes).edges(data=True)
    ]
    sx_remapped = {remap[old]: sx_map[old] for old in best_nodes}
    ro_remapped = {remap[old]: ro_map[old] for old in best_nodes}
    return _assemble_patch(backend.name, best_nodes, edge_errors, sx_remapped, ro_remapped)


def build_synthetic_topology(
    kind: str,
    cz_error: float = 0.015,
    sx_error: float = 0.001,
    readout_error: float = 0.03,
) -> CalibratedPatch:
    """Build uniform Linear (6q) or 2x3 Grid (6q) patches for topology comparison."""
    if kind == "linear_6q":
        edges = [(i, i + 1, cz_error) for i in range(5)]
        n = 6
    elif kind == "grid_2x3":
        edges = [
            (0, 1, cz_error), (1, 2, cz_error),
            (3, 4, cz_error), (4, 5, cz_error),
            (0, 3, cz_error), (1, 4, cz_error), (2, 5, cz_error),
        ]
        n = 6
    else:
        raise ValueError(f"Unsupported topology kind: {kind}")

    sx_map = {i: sx_error for i in range(n)}
    ro_map = {i: readout_error for i in range(n)}
    return _assemble_patch(kind, tuple(range(n)), edges, sx_map, ro_map)


def build_uniform_control_patch(
    patch: CalibratedPatch,
    cz_error: float = 0.015,
    sx_error: float = 0.001,
    readout_error: float = 0.03,
    name: str | None = None,
) -> CalibratedPatch:
    """Clone `patch` geometry under uniform synthetic errors for noise-controlled topology comparisons."""
    n = patch.graph.number_of_nodes()
    edges = [(u, v, cz_error) for u, v in patch.graph.edges()]
    sx_map = {i: sx_error for i in range(n)}
    ro_map = {i: readout_error for i in range(n)}
    return _assemble_patch(
        name or f"{patch.backend_name}_uniform",
        patch.original_qubits,
        edges,
        sx_map,
        ro_map,
    )
