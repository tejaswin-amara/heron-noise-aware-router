# Noise-Aware Qubit Router on Real IBM Heron R2 Calibration

Hardware-aware quantum circuit transpiler and SWAP qubit router benchmarked on real 156-qubit IBM Heron R2 calibration data (`FakeMarrakesh` and live IBM Quantum Platform Heron QPUs, native ISA `["cz", "id", "rz", "sx", "x"]`), built with Python, Qiskit 2.x, Qiskit Aer, Qiskit IBM Runtime (`SamplerV2`), and NetworkX.

## Core Thesis

On heterogeneous NISQ processors, **minimum hop count does not equal maximum execution fidelity**. Standard unweighted shortest-path routing can route a 2-qubit gate across a degraded physical coupler (1–5%+ `CZ` error), whereas routing around that coupler via one extra clean `SWAP` can yield strictly higher survival probability.

Each physical coupler $e = (u, v)$ is weighted by log-infidelity:

$$w(e) = -\ln(1 - \epsilon_e)$$

Because every `SWAP` decomposes into **3 native `CZ` gates** on Heron R2, the router solves for the vertex-disjoint adjacent meeting edge $(p, q) \in E$ minimizing:

$$\text{Cost}(u, v) = \min_{(p, q) \in E} \left[ 3 \cdot d_w(u, p) + 3 \cdot d_w(v, q) + c_g \cdot w(p, q) \right]$$

where $c_g \in \{1, 2\}$ is the native `CZ` count of the routed 2-qubit gate (`1` for `CX`/`CZ`, `2` for `CP`/`RZZ`).

## Repository Layout

```text
├── src/
│   ├── calibration.py    # Minimum-cycle 12q heavy-hex patch extraction + IBM Quantum Platform connector
│   ├── workloads.py      # 6-qubit Star/GHZ, 6-qubit QFT (do_swaps=False), 2-rep EfficientSU2
│   ├── router.py         # Unweighted BFS vs. Calibration-Weighted Dijkstra SWAP router + target-aware Heron ISA pass
│   ├── benchmark.py      # Noisy AerSimulator suite vs. Qiskit L0–L3, ISA preflight lift, and batched SamplerV2 HW runner
│   └── plots.py          # Exports 4 publication-ready 300-DPI PNG figures to results/
├── tests/
│   └── test_router.py    # Legality, isolated-node guard, exact Statevector (F=1.0), 156q ISA lift, and diamond ablation
└── notebooks/
    └── heron_router_demo.ipynb
```

## Quickstart (Offline Calibration + ISA Preflight)

```bash
git clone https://github.com/tejaswin-amara/heron-noise-aware-router.git
cd heron-noise-aware-router
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python -m src.benchmark --shots 4096 --dry-run-hw --plots
```

## Live IBM Quantum Hardware Run (`SamplerV2`)

Submits **both** `Hop-BFS` and `Noise-Dijkstra + Hub Layout` in **1 single batched `SamplerV2` job** onto your operational Heron QPU (least-busy `cz`-native backend by default, or pass `--backend ibm_marrakesh` / `ibm_fez` / `ibm_torino`), validates strict `target.instruction_supported` ISA compliance before submission, and saves counts + Hellinger fidelities to `results/ibm_hw_<job_id>.json`:

```bash
export IBM_QUANTUM_TOKEN="your_api_key"          # or QISKIT_IBM_TOKEN / saved account
export IBM_QUANTUM_INSTANCE="your_crn"           # optional when default instance is configured
python -m src.benchmark --live --run-hw --hw-workload star_ghz --shots 1024 --plots
```

## Acknowledgments

- Built for the **1M1B x IBM SkillsBuild Quantum Computing Virtual Internship** (extended from Handbook Project 24: *Quantum Circuit Transpiler & Qubit Routing Optimizer*).
- References Qiskit 2.x Transpiler Passes, `FakeMarrakesh` Heron R2 calibration data (`qiskit-ibm-runtime >= 0.40`), and Qiskit Aer noise modeling.
- AI coding assistance was used during architecture review, test design, and documentation; all implementation, calibration logic, and verification checks were reviewed and verified via automated `pytest` checks.
