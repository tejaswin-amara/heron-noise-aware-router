from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2


def build_qft_no_swaps(num_qubits: int = 6) -> QuantumCircuit:
    """All-to-all controlled-phase QFT (do_swaps=False) applied to |010101>."""
    qc = QuantumCircuit(num_qubits, name=f"qft_{num_qubits}q")
    for q in range(0, num_qubits, 2):
        qc.x(q)
    for target in range(num_qubits - 1, -1, -1):
        qc.h(target)
        for ctrl in range(target - 1, -1, -1):
            qc.cp(np.pi / (2 ** (target - ctrl)), ctrl, target)
    return qc


def build_star_ghz(num_qubits: int = 6) -> QuantumCircuit:
    """Long-range star entangler connecting q0 to every other qubit."""
    qc = QuantumCircuit(num_qubits, name=f"star_ghz_{num_qubits}q")
    qc.h(0)
    for target in range(1, num_qubits):
        qc.cx(0, target)
    return qc


def build_efficient_su2(num_qubits: int = 6, reps: int = 2, seed: int = 42) -> QuantumCircuit:
    """2-repetition full-entanglement EfficientSU2 ansatz bound to fixed angles."""
    rng = np.random.default_rng(seed)
    ansatz = efficient_su2(num_qubits, entanglement="full", reps=reps)
    angles = rng.uniform(-np.pi, np.pi, size=ansatz.num_parameters)
    bound = ansatz.assign_parameters(angles).decompose()
    bound.name = f"efficient_su2_{num_qubits}q"
    return bound


def default_workloads(num_qubits: int = 6) -> list[QuantumCircuit]:
    return [
        build_star_ghz(num_qubits),
        build_qft_no_swaps(num_qubits),
        build_efficient_su2(num_qubits, reps=2, seed=42),
    ]
