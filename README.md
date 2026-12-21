# Noise-Aware Qubit Router on Real IBM Heron R2 Calibration

Hardware-aware quantum circuit transpiler and SWAP qubit router benchmarked on real 156-qubit IBM Heron R2 calibration data (`FakeMarrakesh`, native ISA `["cz", "id", "rz", "sx", "x"]`), built with Python, Qiskit 2.x, Qiskit Aer, and NetworkX.

## Core Thesis

On heterogeneous NISQ processors, **minimum hop count does not equal maximum execution fidelity**. Standard unweighted shortest-path routing can route a 2-qubit gate across a degraded physical coupler (1–5%+ `CZ` error), whereas routing around that coupler via one extra clean `SWAP` can yield strictly higher survival probability.

Each physical coupler $e = (u, v)$ is weighted by log-infidelity:

$$w(e) = -\ln(1 - \epsilon_e)$$

Because every `SWAP` decomposes into **3 native `CZ` gates** on Heron R2, the router solves for the vertex-disjoint adjacent meeting edge $(p, q) \in E$ minimizing:

$$\text{Cost}(u, v) = \min_{(p, q) \in E} \left[ 3 \cdot d_w(u, p) + 3 \cdot d_w(v, q) + w(p, q) \right]$$

## Repository Layout

```text
├── src/
│   ├── calibration.py    # Extracts highest-contrast 12-qubit heavy-hex ring from FakeMarrakesh / live IBM Heron R2
│   ├── workloads.py      # 6-qubit Star/GHZ, 6-qubit QFT (do_swaps=False), 2-rep EfficientSU2
│   ├── router.py         # Unweighted BFS vs. Calibration-Weighted Dijkstra SWAP router + Heron ISA translation
│   ├── benchmark.py      # Noisy AerSimulator Hellinger fidelity suite vs. Qiskit Preset L0–L3 + Linear/Grid/Heavy-Hex
│   └── plots.py          # Exports 4 publication-ready 300-DPI PNG figures to results/
├── tests/
│   └── test_router.py    # CouplingMap legality, exact Statevector fidelity (F=1.0), and noisy diamond ablation
└── notebooks/
    └── heron_router_demo.ipynb
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python -m src.benchmark --shots 4096 --plots
```

To pull live calibration from IBM Quantum Cloud (never commit tokens):

```bash
export IBM_QUANTUM_TOKEN="your_token"
export IBM_QUANTUM_INSTANCE="your_crn"
python -m src.benchmark --live --shots 4096 --plots
```

## Acknowledgments

- Built for the **1M1B x IBM SkillsBuild Quantum Computing Virtual Internship** (extended from Handbook Project 24: *Quantum Circuit Transpiler & Qubit Routing Optimizer*).
- References Qiskit 2.x Transpiler Stages, `FakeMarrakesh` Heron R2 calibration data (`qiskit-ibm-runtime`), and Qiskit Aer noise modeling.
- AI coding assistance was used during architecture review, test design, and documentation; all implementation, calibration logic, and verification checks were reviewed and verified via automated `pytest` checks.
