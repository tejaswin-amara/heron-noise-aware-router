# Calibration-Weighted Dijkstra SWAP Routing on IBM Heron R2 Heavy-Hex Processors: Overcoming Hop-Count Suboptimality Under Heterogeneous Coupler Noise

<p align="center">
  <strong>Tejaswin Amara</strong><br/>
  Department of Computer Science &amp; Information Technology, KL University (KLH Bachupally Campus), Hyderabad, India<br/>
  <code>tejaswinamara@klh.edu.in</code> &middot; <a href="https://github.com/tejaswin-amara">@tejaswin-amara</a><br/>
  <em>1M1B Foundation &times; IBM SkillsBuild Quantum Computing Virtual Internship &mdash; Extended Project 24</em><br/>
  <em>Manuscript &amp; Reference Implementation v0.1.0 &middot; Python 3.10+ &middot; Qiskit 2.x &middot; IBM Heron R2 ISA &middot; December 2026</em>
</p>

---

## Abstract

Superconducting Noisy Intermediate-Scale Quantum (NISQ) processors exhibit sparse physical connectivity and pronounced spatial heterogeneity across two-qubit coupler error rates. On 156-qubit IBM Heron revision 2 (R2) heavy-hexagonal lattices (`cz`, `id`, `rz`, `sx`, `x` native Instruction Set Architecture), standard hop-minimizing SWAP routing frequently routes logical two-qubit gates across locally degraded couplers, causing severe multiplicative fidelity loss. This paper presents the design, mathematical formulation, and reproducible reference implementation of a **calibration-weighted Dijkstra SWAP router** operating directly on real IBM Heron R2 calibration data (`FakeMarrakesh` offline snapshots and live IBM Quantum Platform QPUs). By transforming per-coupler `CZ` error rates $\epsilon_e$ into additive log-infidelity edge weights $w(e) = -\ln(1 - \epsilon_e)$, we formulate single-gate routing as a vertex-disjoint adjacent meeting-edge optimization that explicitly accounts for the 3-`CZ` decomposition cost of each `SWAP` and the gate-specific `CZ` multiplicity $c_g \in \{1, 2\}$. We further establish two structural engineering contributions: (i) **minimum cycle basis** (`nx.minimum_cycle_basis`) extraction of high-contrast 12-qubit heavy-hex patches—eliminating a spanning-tree cycle enumeration bias that misses 58.3% of elementary 12-cycles on heavy-hex test lattices—and (ii) a strict **156-qubit ISA preflight lifter** (`lift_to_backend_isa`) mirroring `qiskit-ibm-runtime`'s `validate_isa_circuits` contract to run Hop-BFS and Noise-Dijkstra head-to-head inside a single batched `SamplerV2` hardware job. Analytically, we derive the exact detour crossover threshold $\epsilon_{\text{short}}^* = 1 - (1 - \epsilon_{\text{detour}})^{(3k_2 + c_g)/(3k_1 + c_g)}$ and prove on a 5-qubit degraded-bridge topology ($\epsilon_{\text{short}} = 18\%$, $\epsilon_{\text{detour}} = 0.2\%$) that inserting one extra clean `SWAP` ($+50\%$ native `CZ` gates) raises analytical two-qubit survival probability from $30.40\%$ to $98.21\%$ ($3.23\times$, $+67.81$ percentage points).

**Index Terms—** Quantum Circuit Transpilation, Noise-Aware Qubit Routing, IBM Heron R2, Heavy-Hex Lattice, Dijkstra's Algorithm, Minimum Cycle Basis, Qiskit 2.x, SamplerV2 ISA Compliance.

---

## 1. Introduction

Executing logical quantum algorithms on near-term superconducting hardware requires compiling arbitrary multi-qubit interactions onto a sparse physical coupling graph $G = (V, E)$ and a constrained native Instruction Set Architecture (ISA) [1, 2]. Because physical qubits on planar superconducting chips cannot sustain all-to-all connectivity without severe frequency crowding and ZZ crosstalk [6], compilers must solve two coupled combinatorial problems: **initial qubit layout** (assigning virtual circuit qubits to physical qubits) and **qubit routing** (inserting `SWAP` gates so non-adjacent interacting qubits become physically adjacent). Both problems are NP-complete in general [2].

Classical routing formulations minimize the number of inserted `SWAP` gates or circuit depth via unweighted graph distance [3]. However, calibration telemetry from production superconducting processors demonstrates that *not all qubits and couplers are created equal* [4, 5]: individual two-qubit gate errors routinely vary by an order of magnitude across a single chip due to fabrication tolerances, two-level system (TLS) defects, and calibration drift [7, 8]. On architectures where each `SWAP` decomposes into three native two-qubit gates, a minimum-hop path crossing one degraded coupler can incur dramatically higher cumulative error than a longer detour traversing high-fidelity couplers.

This work investigates, formalizes, and implements a self-contained noise-aware routing and benchmarking pipeline targeting **IBM Heron R2** processors (`FakeMarrakesh` and live `ibm_quantum_platform` backends). Specifically, this repository provides four technical contributions:

1. **Calibration-Weighted Vertex-Disjoint Meeting-Edge Routing (`src/router.py`):** A transparent Dijkstra-based SWAP router that maps multiplicative gate survival to additive log-infidelity edge weights $w(e) = -\ln(1 - \epsilon_e)$, prices each `SWAP` at $3\,w(e)$ and each routed gate at $c_g\,w(p,q)$ ($c_g \in \{1, 2\}$), and pairs with a degree-safe, noise-aware hub initial layout.
2. **Minimum Cycle Basis Heavy-Hex Patch Extraction (`src/calibration.py`):** An automated extractor using `nx.minimum_cycle_basis` [11] to enumerate every elementary 12-qubit heavy-hex ring on 156-qubit Heron R2 coupling maps, filter out non-operational couplers ($\epsilon \ge 0.5$), and select the connected patch exhibiting maximal real `CZ` error contrast alongside a matching `Target` and `qiskit_aer` `NoiseModel`.
3. **Rigorous Verification & Multi-Strategy Benchmark Harness (`src/benchmark.py`, `tests/test_router.py`):** Exact `Statevector` probability baselines, reduced-density-matrix `partial_trace` statevector equivalence assertions ($F > 1 - 10^{-10}$), Hellinger fidelity evaluation under calibrated `AerSimulator` noise, systematic ablation against Qiskit 2.x Preset Pass Managers (Optimization Levels 0–3), and cross-topology evaluation across 6-qubit Linear, 2&times;3 Grid, and Heron R2 Heavy-Hex patches.
4. **Hardware-Ready 156-Qubit ISA Preflight & Batched `SamplerV2` Runner (`src/benchmark.py`):** A target-validated circuit lifter (`lift_to_backend_isa`) that remaps patch indices back onto full 156-qubit backend coordinates, normalizes directional `cz` pairs, verifies `target.instruction_supported` compliance locally before submission, and executes both Hop-BFS and Noise-Dijkstra in a single batched `SamplerV2` hardware job to isolate temporal calibration drift.

---

## 2. Background & Related Work

### 2.1 IBM Heron R2 Architecture and the Heavy-Hex Lattice

IBM's heavy-hexagonal lattice [6] reduces qubit connectivity to maximum vertex degree 3 (alternating degree-2 bridge qubits and degree-3 vertices arranged into 12-qubit hexagonal rings) to suppress frequency collisions and spectator crosstalk while supporting low-degree topological error-correcting codes. IBM Heron R2 processors—represented offline in `qiskit-ibm-runtime` by the 156-qubit `FakeMarrakesh` backend [14]—replace earlier fixed-frequency cross-resonance (`ecr`) couplings with tunable couplers exposing a symmetric native controlled-Z (`cz`) entangling gate alongside single-qubit gates `id`, `rz` (virtual $Z$-rotation, zero duration/error), `sx`, and `x`:

$$\mathcal{B}_{\text{Heron}} = \{\text{cz},\; \text{id},\; \text{rz},\; \text{sx},\; \text{x}\}$$

Since `SWAP` is not a native hardware instruction, its standard decomposition requires three two-qubit entangling gates (three `CZ` gates interleaved with local single-qubit `SX`/`RZ` basis rotations). Furthermore, since March 2024, IBM Quantum Runtime's `SamplerV2` primitive enforces strict **ISA circuit compliance** prior to job execution via `validate_isa_circuits` [9, 14]: every instruction in a submitted Primitive Unified Bloc (PUB)—outside `barrier` and `store`—must be natively supported on its exact physical qubit tuple in `backend.target`, raising `IBMInputValueError` otherwise.

### 2.2 Qubit Mapping, SABRE, and Noise-Adaptive Compilation

Siraichi et al. [2] formally established the NP-completeness of qubit allocation on restricted coupling graphs. Subsequent NISQ compilers bifurcated along two complementary axes:

* **Heuristic Swap Minimization:** Li, Ding, and Xie [3] introduced **SABRE** (SWAP-based BidiREctional heuristic search), using a lookahead extended-set decay heuristic and reverse-traversal initial layout refinement to achieve near-linear routing scalability without exponential search.
* **Calibration- and Variability-Aware Compilation:** Murali et al. [4] and Tannu and Qureshi [5] independently demonstrated that incorporating daily device calibration data (two-qubit gate errors, readout errors, and coherence times) into layout and routing policies improves execution success rates by $2.5\times$–$2.9\times$ over topology-only mappers. Nation and Treinish [7] later introduced **Mapomatic** / `VF2PostLayout`, decoupling routing from noise awareness by scoring isomorphic subgraphs post-routing against backend error rates. More recently, workflow frameworks such as QBalance [13] formalize compilation, noise suppression, and error-mitigation policy selection as a reproducible multi-objective optimization problem over Qiskit pass managers.

In **Qiskit 2.x** [9, 14], the default `generate_preset_pass_manager` combines SABRE and VF2 across four optimization levels, which serve as the production baselines in our benchmark suite (Table 1).

**Table 1.** *Architectural breakdown of Qiskit 2.x `generate_preset_pass_manager` baseline stages compared against this work (verified against `Qiskit/qiskit` upstream transpiler definitions [9, 14]).*

| Compiler / Level | Initial Layout Strategy | Routing Policy | Post-Routing Noise Scoring (`VF2PostLayout`) | 2-Qubit / 1-Qubit Optimization |
| :--- | :--- | :--- | :--- | :--- |
| **Qiskit Preset L0** | Trivial or user-supplied layout; no search | `SabreSwap` (`basic` heuristic, up to 5 trials) | None | None |
| **Qiskit Preset L1** | Trivial $\rightarrow$ `VF2Layout` (low limits) $\rightarrow$ `SabreLayout` (5 trials, 2 iters) | `SabreSwap` (`decay` heuristic, up to 5 trials) | Target-error `VF2PostLayout` (if non-perfect initial map) | 1Q decomposition & inverse cancellation |
| **Qiskit Preset L2** | `VF2Layout` (medium limits) $\rightarrow$ `SabreLayout` (20 trials, 2 iters) | `SabreSwap` (`decay` heuristic, up to 20 trials) | Same routing-stage `VF2PostLayout` limits as L1 | `TwoQubitPeepholeOptimization` + fixed-point cancellation loop |
| **Qiskit Preset L3** | `VF2Layout` (high limits) $\rightarrow$ `SabreLayout` (20 trials, 4 iters) | `SabreSwap` (`decay` heuristic, up to 20 trials) | Expanded routing-stage `VF2PostLayout` + second post-opt `VF2PostLayout(strict_direction=True)` | Minimum-point optimization loop with 2Q peephole + commutative cancellation |
| **Hop-BFS (Ours)** | Trivial layout ($v_i \mapsto p_i$) | Unweighted shortest vertex-disjoint meeting edge | None | Target-aware `BasisTranslator` + `Optimize1qGatesDecomposition` |
| **Noise-Dijkstra (Ours)** | Trivial or Noise-Aware Hub Layout | Log-infidelity weighted Dijkstra ($3d_w + c_g w$) | Embedded directly into routing cost metric | Target-aware `BasisTranslator` + `Optimize1qGatesDecomposition` |

---

## 3. Mathematical Formulation & Theoretical Analysis

### 3.1 Multiplicative Gate Survival to Additive Log-Infidelity Reduction

Let $G = (V, E)$ be the undirected physical coupling graph extracted from an IBM Heron R2 backend after pruning non-operational couplers ($\epsilon_e \ge 0.5$). Each operational edge $e = (u, v) \in E$ carries a calibrated `CZ` error rate $\epsilon_e \in [10^{-5}, 0.49]$ (symmetrized as $\epsilon_{\{u,v\}} = \min(\epsilon_{u,v}, \epsilon_{v,u})$ when directed calibration entries exist). Under an independent local two-qubit error model, the probability that a sequence of $K$ native `CZ` gates applied along edges $(e_1, \dots, e_K)$ executes without a two-qubit fault is:

$$S = \prod_{k=1}^{K} \left(1 - \epsilon_{e_k}\right)$$

Maximizing $S$ is strictly equivalent to minimizing its negative natural logarithm, yielding strictly positive additive edge weights suitable for Dijkstra's shortest-path algorithm [10]:

$$w(e) = -\ln(1 - \epsilon_e) > 0, \qquad -\ln S = \sum_{k=1}^{K} w(e_k)$$

For small error rates ($\epsilon_e \ll 1$), $w(e) = \epsilon_e + \frac{1}{2}\epsilon_e^2 + O(\epsilon_e^3)$, preserving first-order linearity while accurately penalizing severely degraded links ($\epsilon_e \in [0.05, 0.49]$) where linear approximations underestimate cumulative infidelity.

### 3.2 Vertex-Disjoint Adjacent Meeting-Edge Formulation

Consider a two-qubit logical gate $g$ acting on virtual qubits $(v_0, v_1)$ currently mapped to physical qubits $(u, v) = (\pi(v_0), \pi(v_1))$ under active bijection $\pi: V_{\text{virt}} \to V$. Let $c_g \in \{1, 2\}$ denote the native `CZ` gate cost of $g$ after Heron basis translation (`1` for `cx`, `cz`, `cy`; `2` for controlled-phase and two-qubit Pauli rotations `cp`, `crx`, `cry`, `crz`, `rxx`, `ryy`, `rzz`).

If $(u, v) \in E$, no `SWAP` is inserted and $g$ executes directly at cost $c_g\,w(u, v)$. Otherwise, the router moves $u$ along a path $P_u = (u = x_0, \dots, x_r = p)$ and $v$ along a path $P_v = (v = y_0, \dots, y_s = q)$ to endpoints forming a physical edge $(p, q) \in E$. Because each edge traversal inserts one `SWAP` decomposing into **3 native `CZ` gates**, the total log-infidelity cost of executing $g$ via $(P_u, P_v)$ is:

$$\text{Cost}(u, v) = \min_{\substack{(p, q) \in E \\ P_u \cap P_v = \emptyset}} \Bigl[\; 3\,d_w(u, p) \;+\; 3\,d_w(v, q) \;+\; c_g\,w(p, q) \;\Bigr]$$

where $d_w(a, b)$ denotes the shortest weighted path distance in $(G, w)$ computed via `nx.single_source_dijkstra`. The **vertex-disjoint constraint** $P_u \cap P_v = \emptyset$ guarantees that executing SWAPs along $P_u$ followed by $P_v$ never collides or undoes the intermediate movement of $v_0$ while routing $v_1$, preserving the routing invariant $(\pi'(v_0), \pi'(v_1)) = (p, q) \in E$.

Setting the edge weight attribute to unweighted (`weight=None`, i.e., $w(e) \equiv 1$) reduces the exact same optimization engine to our **Hop-BFS** baseline, ensuring a controlled ablation where any behavioral divergence arises strictly from calibration weighting rather than path-finding mechanics.

### 3.3 Analytical Detour Crossover Theorem

Suppose two qubits can be brought adjacent via a short degraded route requiring $k_1$ SWAPs across edges of uniform error $\epsilon_{\text{short}}$ (executing $m$ subsequent two-qubit gates of total `CZ` count $c_{\text{tot}}$ on the meeting edge), or via a longer clean detour requiring $k_2 > k_1$ SWAPs across edges of uniform error $\epsilon_{\text{detour}} < \epsilon_{\text{short}}$.

**Proposition 1 (Noise-Aware Crossover Condition).** *The longer clean detour achieves strictly higher two-qubit survival probability than the minimum-hop path if and only if:*

$$\left(1 - \epsilon_{\text{detour}}\right)^{3k_2 + c_{\text{tot}}} \;>\; \left(1 - \epsilon_{\text{short}}\right)^{3k_1 + c_{\text{tot}}} \;\iff\; \epsilon_{\text{short}} \;>\; 1 - \left(1 - \epsilon_{\text{detour}}\right)^{\frac{3k_2 + c_{\text{tot}}}{3k_1 + c_{\text{tot}}}}$$

**Corollary.** *For a baseline Heron-class clean coupler error of $\epsilon_{\text{detour}} = 0.2\%$ ($0.002$) and a 1-extra-SWAP detour ($k_1 = 1, k_2 = 2$), the detour strictly wins whenever:*
* *Single `CX`/`CZ` ($c_{\text{tot}} = 1$):* $\epsilon_{\text{short}} > 1 - (0.998)^{7/4} \approx \mathbf{0.350\%}$.
* *Three-`CX` bridge ($c_{\text{tot}} = 3$):* $\epsilon_{\text{short}} > 1 - (0.998)^{9/6} \approx \mathbf{0.300\%}$.

Because real Heron R2 calibration snapshots routinely contain outlier couplers exceeding $1\%$–$5\%$ `CZ` error alongside $0.2\%$ median couplers, Proposition 1 explains why hop-count minimization is systematically suboptimal on real heavy-hex rings.

### 3.4 Complexity Analysis

Let $n = |V_{\text{virt}}|$ be the number of logical qubits, $M = |V|$ and $|E|$ be the extracted patch vertices and edges ($|E| \le \frac{3}{2}M$ on heavy-hex lattices), and $G_{2Q}$ be the number of two-qubit gates after `Unroll3qOrMore`.

* **Initial Layout (`select_noise_aware_layout`):** Computing virtual interaction degrees takes $O(|G_{\text{circ}}|)$; scoring physical hubs and greedily expanding a connected $n$-qubit frontier takes $O(n \cdot |E|)$.
* **Per-Gate Routing (`_best_meeting_paths`):** Two single-source Dijkstra runs take $O(|E| + M \log M)$ using binary heaps, followed by scanning all $2|E|$ directed edge orientations with $O(M)$ disjointness checks, giving $O(|E| \cdot M)$ worst-case per non-adjacent gate (trivial on $M = 12$ heavy-hex patches, typically $< 1\text{ ms}$ per circuit).
* **Total Routing Time:** $O(G_{2Q} \cdot |E| \cdot M)$ plus Qiskit's Rust-backed `BasisTranslator` and `Optimize1qGatesDecomposition`.

---

## 4. System Architecture & Implementation

Figure 1 illustrates the end-to-end compilation, verification, and hardware execution pipeline implemented across `src/`.

```mermaid
flowchart LR
    A[IBM Heron R2 Backend<br/>FakeMarrakesh / Live QPU] --> B[src/calibration.py<br/>Minimum Cycle Basis 12q Patch<br/>Target + NoiseModel]
    W[src/workloads.py<br/>Star-GHZ, QFT, EfficientSU2] --> R
    B --> R[src/router.py<br/>Unroll3qOrMore &rarr; Hub Layout<br/>Vertex-Disjoint Dijkstra SWAP<br/>Target-Aware Heron ISA]
    B --> Q[Qiskit 2.x Preset PM<br/>Opt Levels L0, L1, L2, L3]
    W --> Q
    R --> E[src/benchmark.py<br/>Exact Statevector Baseline<br/>AerSimulator Hellinger Fidelity]
    Q --> E
    E --> P[src/plots.py<br/>4x 300-DPI Figures + JSON]
    R --> L[lift_to_backend_isa<br/>156q Physical Remap +<br/>assert_isa_compliant]
    L --> H[IBM Quantum Runtime<br/>Batched SamplerV2 Job<br/>Hop-BFS vs. Noise-Dijkstra]
```
*Figure 1. End-to-end architecture of `heron-noise-aware-router`, connecting real Heron R2 calibration extraction, custom log-infidelity routing, Qiskit 2.x preset baselines, noisy simulation, and strict 156-qubit `SamplerV2` hardware execution.*

### 4.1 Minimum-Cycle Heavy-Hex Patch Extraction (`src/calibration.py`)

Evaluating noise-aware routing on a full 156-qubit processor via density-matrix or statevector `AerSimulator` noise simulation is intractable ($2^{156}$ amplitudes), whereas selecting an acyclic tree subgraph prevents alternative detours from existing at all. Consequently, `build_heron_patch(backend, patch_size=12)` extracts a connected 12-qubit patch containing a genuine **elementary 12-qubit heavy-hex cycle** with maximal `CZ` error contrast ($\max \epsilon_e - \min \epsilon_e$).

A subtle graph-theoretic pitfall arises when enumerating rings with `nx.cycle_basis`: spanning-tree fundamental cycle bases on heavy-hex lattices frequently combine adjacent faces into long 20-, 28-, or 36-node basis cycles, skipping valid 12-qubit elementary hexagons. Replacing `nx.cycle_basis` with **`nx.minimum_cycle_basis`** [11] guarantees that every elementary 12-cycle is enumerated (verified quantitatively in Section 6.2). Prior to extraction, `_extract_full_graph` filters out non-operational or faulty couplers reported with $\epsilon_e \ge 0.5$ so degenerate hardware faults do not corrupt patch selection.

From the selected patch, `_assemble_patch` constructs:
* A remapped NetworkX graph (`0..M-1`) carrying `error` and `weight = -math.log(1.0 - error)`.
* A Qiskit `Target` declaring the full Heron ISA (`rz`, `id`, `sx`, `x`, `cz`, `measure`) with realistic per-qubit/per-edge gate durations and calibrated error rates.
* A matched `qiskit_aer.noise.NoiseModel` combining 1-qubit depolarizing errors on `["sx", "x", "id"]`, 2-qubit depolarizing errors on `"cz"`, and asymmetric per-qubit `ReadoutError([[1 - 0.5r, 0.5r], [r, 1 - r]])`.

### 4.2 Degree-Safe Hub Initial Layout & Target-Aware Translation (`src/router.py`)

Before routing, `route_circuit` runs `Unroll3qOrMore(target=target)` so any 3+-qubit gates are decomposed into 1- and 2-qubit primitives. When `mode="noise_aware"` and no custom `initial_layout` is provided, `select_noise_aware_layout` ranks virtual qubits by descending two-qubit interaction degree and maps the highest-interaction hub onto the physical qubit minimizing average incident edge weight (breaking ties by higher physical degree while assigning $\infty$ score to isolated degree-0 vertices). Subsequent virtual qubits expand greedily along the minimum-weight boundary of the already-placed physical subgraph.

After routing inserts `SWAP` gates and preserves the virtual-to-physical permutation map `final_layout`, the routed circuit is lowered directly to the Heron ISA via:
```python
PassManager([
    BasisTranslator(sel, target_basis=list(HERON_ISA), target=target),
    Optimize1qGatesDecomposition(target=target),
])
```
Passing `target` explicitly ensures both passes honor hardware-specific error maps and supported physical qubit tuples.

### 4.3 Strict 156-Qubit ISA Preflight & Batched `SamplerV2` Execution (`src/benchmark.py`)

To run routed circuits on physical IBM Quantum hardware without triggering runtime rejections, `lift_to_backend_isa` translates a 12-qubit patch ISA circuit back into a full 156-qubit `QuantumCircuit`:
1. Every patch qubit index $p \in \{0,\dots,M-1\}$ is remapped to its original physical backend index $\text{original\_qubits}[p]$.
2. Directional `cz` pairs `(q0, q1)` are automatically checked against `backend.target.instruction_supported("cz", (q0, q1))` and flipped to `(q1, q0)` if the target declares the reverse orientation (preserving unitary equivalence since $\text{CZ}$ is symmetric).
3. Final measurements map each logical qubit $v$ from its final physical coordinate directly into classical bit $v$, ensuring hardware bitstrings align directly with the ideal logical statevector without classical post-permutation ambiguity.
4. `assert_isa_compliant` mirrors `qiskit_ibm_runtime.utils.utils.is_isa_circuit` [14], verifying qubit bounds and `target.instruction_supported(name, qargs)` for every instruction before network submission.

Finally, `run_ibm_hardware` connects via `connect_ibm_service()` using the non-deprecated `ibm_quantum_platform` channel (supporting `IBM_QUANTUM_TOKEN`, `QISKIT_IBM_TOKEN`, or saved local credentials, plus `least_busy(..., filters=lambda b: "cz" in b.target)`), and submits **both** Hop-BFS and Noise-Dijkstra as a single 2-PUB batch `[hw_hop, hw_na]` to `SamplerV2(mode=backend)`. Batching both circuits into one job eliminates inter-job queue latency and calibration drift between baseline and treatment measurements. A zero-credit `--dry-run-hw` mode runs the entire 156-qubit ISA lift and validation locally against `FakeMarrakesh`.

---

## 5. Experimental Design & Verification Methodology

### 5.1 Benchmark Workloads & Multi-Topology Controls

The evaluation suite in `src/workloads.py` and `src/benchmark.py` spans three structurally distinct 6-qubit benchmark families alongside three hardware coupling topologies (Table 2):

**Table 2.** *Benchmark workloads and hardware topologies implemented in `src/workloads.py` and `src/calibration.py`.*

| Dimension | Name / Identifier | Structural Characteristics & Routing Stress |
| :--- | :--- | :--- |
| **Workload 1** | `star_ghz_6q` (`build_star_ghz`) | High-fanout star entanglement ($q_0$ controlling `CX` to $q_1\dots q_5$); stresses hub degree limits (max degree 3 on heavy-hex) and initial layout placement. |
| **Workload 2** | `qft_6q` (`build_qft_no_swaps`) | All-to-all controlled-phase (`cp`) QFT (`do_swaps=False`) on input basis state $\|010101\rangle$; stresses dense long-range routing and $c_g = 2$ `CZ` multiplicity. |
| **Workload 3** | `efficient_su2_6q` (`build_efficient_su2`) | Hardware-efficient variational ansatz (`reps=2`, `reverse_linear` entanglement, deterministic seed `42`); models near-term VQE/QML compilation workloads. |
| **Topology 1** | `linear_6q` | 6-qubit linear chain ($|E| = 5$, uniform $\epsilon_{\text{CZ}} = 1.5\%$); worst-case diameter ($D = 5$). |
| **Topology 2** | `grid_2x3` | 6-qubit $2 \times 3$ planar grid ($|E| = 7$, uniform $\epsilon_{\text{CZ}} = 1.5\%$); higher average degree ($2.33$) and shorter diameter ($D = 3$). |
| **Topology 3** | Heron R2 Heavy-Hex | Extracted 12-qubit real-calibration `FakeMarrakesh` (or live QPU) heavy-hex ring; heterogeneous real `CZ` and readout errors. |

### 5.2 Exact Fidelity & Functional Equivalence Metrics

* **Ideal Baseline (`ideal_probs`):** Computed analytically via `Statevector.from_instruction(qc).probabilities_dict()` with zero Monte Carlo shot noise.
* **Noisy Output Fidelity:** Measured via **Hellinger fidelity** [9, 12] between the exact ideal distribution $P$ and the noisy `AerSimulator` (or IBM QPU) bitstring distribution $Q$:
  $$F_H(P, Q) = \bigl(1 - H^2(P, Q)\bigr)^2 = \left(\sum_{x \in \{0,1\}^n} \sqrt{P(x)\,Q(x)}\right)^2 \in [0, 1]$$
* **Exact Functional Verification (`_assert_statevector_equivalent`):** In `tests/test_router.py`, every routed ISA circuit is simulated noiselessly on all $M$ patch qubits; unused ancilla qubits are traced out via `partial_trace`, physical qubits are permuted back to logical order via `final_layout`, and quantum state fidelity against the unrouted circuit statevector is asserted to exceed $1 - 10^{-10}$.

### 5.3 Automated Verification Suite (`tests/test_router.py`)

Six automated `pytest` tests enforce correctness invariants across calibration, routing, ISA lifting, and benchmarking:

| Test Function | Verified Invariant |
| :--- | :--- |
| `test_heron_patch_has_real_cycle_and_error_contrast` | Extracted patch has 12 nodes, $\ge 12$ edges (at least one cycle), and strictly positive real `CZ` error contrast ($\max \epsilon > \min \epsilon > 0$). |
| `test_select_layout_ignores_isolated_nodes` | Disconnected degree-0 vertices are never selected as hubs or mapped qubits when connected components suffice. |
| `test_heron_patch_routing_legality_and_exact_fidelity` | Every routed 2Q gate across `star_ghz`, `qft`, and `efficient_su2` is a legal native `cz` on `patch.graph`, passes `assert_isa_compliant`, and preserves exact statevector fidelity $> 1 - 10^{-10}$. |
| `test_lift_to_backend_isa_passes_strict_156q_heron_target` | Lifted circuit matches 156-qubit `FakeMarrakesh` `num_qubits`, passes `target.instruction_supported`, and succeeds under `run_ibm_hardware(..., dry_run=True)`. |
| `test_noise_aware_beats_hop_bfs_on_degraded_bridge_hardware` | On the 5-qubit degraded diamond bridge, Noise-Dijkstra inserts strictly more SWAPs yet beats Hop-BFS by $> +0.10$ noisy `AerSimulator` Hellinger fidelity. |
| `test_benchmark_suite_runs_and_l3_beats_l0` | End-to-end benchmark harness runs cleanly and Qiskit Preset L3 achieves $\le$ `CZ` count and $\le$ depth relative to L0. |

---

## 6. Analytical Case Study & Empirical Execution Protocol

To maintain strict scientific reproducibility, Tables 3 and 4 report **exact analytical and graph-theoretic values** verified computationally in Python without fabricating unexecuted simulator or QPU measurements; Section 6.3 specifies the exact commands that populate the live empirical tables and figures locally or on IBM Quantum hardware.

### 6.1 Exact Analytical Case Study: 5-Qubit Degraded Diamond Bridge

Consider the controlled 5-qubit diamond coupling graph implemented in `tests/test_router.py`:
* **Degraded shortcut:** $(0, 1)$ and $(1, 2)$ with $\epsilon_{\text{bad}} = 0.180$ ($w_{\text{bad}} = -\ln(0.82) = 0.198451$).
* **Clean detour:** $(0, 3)$, $(3, 4)$, and $(4, 2)$ with $\epsilon_{\text{good}} = 0.002$ ($w_{\text{good}} = -\ln(0.998) = 0.002002$).
* **Circuit (`bell_bridge`):** `H(0)` followed by three alternating `CX` gates `CX(0,2); CX(2,0); CX(0,2)` under fixed initial layout $\{v_0 \mapsto 0, v_1 \mapsto 1, v_2 \mapsto 2\}$.

**Table 3.** *Exact analytical comparison of Hop-BFS vs. Noise-Dijkstra on the 5-qubit degraded diamond bridge (`bell_bridge`, 3 logical `CX` gates).*

| Metric | Hop-BFS (Unweighted) | Noise-Dijkstra (Ours) | Delta / Factor |
| :--- | :---: | :---: | :---: |
| Meeting Path ($P_{v_0}, P_{v_2}$) | $[0],\; [2, 1]$ | $[0],\; [2, 4, 3]$ | Detour avoids $(1,2),(0,1)$ |
| Inserted `SWAP`s | $1$ | $2$ | $+1$ `SWAP` ($+100\%$) |
| Total Native `CZ` Gates ($3k + 3$) | $6$ | $9$ | $+3$ `CZ` ($+50\%$) |
| Estimated Log-Fidelity ($\hat{\mathcal{L}}$) | $-1.1907$ | $-0.0180$ | $+1.1727$ |
| Analytical 2Q Survival $S = e^{\hat{\mathcal{L}}}$ | **$30.40\%$** | **$98.21\%$** | **$3.23\times$ ($+67.81\text{ pp}$)** |
| Single-`CX` Variant Survival ($3k + 1$ `CZ`) | $45.21\%$ | $98.61\%$ | $2.18\times$ ($+53.40\text{ pp}$) |

Even though Noise-Dijkstra emits **50% more native `CZ` gates** than Hop-BFS, avoiding the two $18\%$ couplers increases exact two-qubit survival probability by more than **$3.2\times$**.

### 6.2 Heavy-Hex Cycle Enumeration Verification

To verify the patch-extraction fix in `src/calibration.py`, we constructed a synthetic heavy-hex lattice ($3 \times 4$ subdivided hexagonal grid: $|V| = 87$ qubits, $|E| = 98$ couplers, cyclomatic number $\nu = |E| - |V| + 1 = 12$ elementary 12-qubit faces) and compared NetworkX cycle-basis algorithms:

**Table 4.** *Elementary 12-qubit face recovery on an 87-qubit heavy-hex lattice ($\nu = 12$ elementary rings).*

| Extraction Algorithm | Returned Basis Cycle Lengths | Elementary 12-Cycles Found | Missed Faces |
| :--- | :--- | :---: | :---: |
| `nx.cycle_basis` (Spanning-Tree Fundamental) | `[12, 12, 20, 28, 12, 20, 28, 36, 12, 20, 28, 12]` | $5 / 12$ ($41.7\%$) | $7$ ($58.3\%$) |
| `nx.minimum_cycle_basis` (Used in `src/calibration.py`) | `[12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]` | **$12 / 12$ ($100.0\%$)** | **$0$ ($0.0\%$)** |

Using `nx.minimum_cycle_basis` guarantees complete coverage of every elementary 12-qubit heavy-hex ring before ranking patches by real `CZ` error contrast.

### 6.3 Reproducible Empirical Outputs & Artifact Schema

Running the benchmark harness generates structured machine-readable logs and four 300-DPI publication figures inside `results/`:

| Output Artifact | Generator Function | Contents |
| :--- | :--- | :--- |
| `results/benchmark_summary.json` | `src/benchmark.py:main` | Backend metadata, remapped qubit IDs, `CZ` error min/max, full Heron R2 benchmark rows (7 strategies &times; 3 workloads), and 3-topology QFT L3 comparison. |
| `results/ibm_hw_dry_run.json` | `run_ibm_hardware(..., dry_run=True)` | Local 156-qubit ISA validation report (`isa_validated: true`, SWAP/CZ/depth counts for Hop-BFS vs. Noise-Dijkstra). |
| `results/ibm_hw_<job_id>.json` | `run_ibm_hardware(..., dry_run=False)` | Live IBM Quantum `SamplerV2` job ID, raw hardware bitstring counts, and exact-baseline Hellinger fidelities for both strategies. |
| `results/fig1_heron_patch_heatmap.png` | `plot_heron_patch_heatmap` | Kamada-Kawai 12-qubit heavy-hex patch heatmap annotated with physical qubit IDs and `CZ` error percentages. |
| `results/fig2_routing_ablation.png` | `plot_routing_ablation` | Grouped noisy Hellinger fidelity ablation across Hop-BFS, Noise-Dijkstra (trivial), Noise-Dijkstra + Hub Layout, and Qiskit Preset L3. |
| `results/fig3_compiler_levels.png` | `plot_compiler_levels` | Native `CZ` count, depth, and noisy fidelity trajectory across Qiskit L0–L3 vs. Noise-Dijkstra + Hub Layout on `qft_6q`. |
| `results/fig4_topology_comparison.png` | `plot_topology_comparison` | Native `CZ` and depth overhead of 6-qubit QFT across Linear (6q), 2&times;3 Grid (6q), and Heron R2 Heavy-Hex. |

> **Optional Static Artifact Publishing:** Because `results/` consists solely of static PNG figures and JSON summaries, generated benchmark bundles can optionally be published as a zero-backend static archive via Cloudflare Workers Static Assets (`wrangler.jsonc` pointing `assets.directory` to `./results` without a Worker script). No live Worker is deployed for this repository by default.

---

## 7. Threats to Validity & Limitations

1. **Independent Local Depolarizing Noise Model:** Both the router objective $w(e) = -\ln(1 - \epsilon_e)$ and the offline `AerSimulator` noise model assume independent local depolarizing gate errors and uncorrelated single-qubit readout assignment errors. Real superconducting processors additionally exhibit $T_1/T_2$ idle decoherence (proportional to scheduled circuit duration), coherent over-rotation errors, and spectator ZZ crosstalk [8]. Consequently, an excessively long detour that reduces 2Q gate infidelity at the cost of substantial idle depth may experience diminishing returns on hardware with short $T_2$ qubits.
2. **Greedy Per-Gate Routing Without Lookahead:** Unlike `SabreSwap`'s extended-set lookahead window [3], `route_circuit` routes each two-qubit gate greedily in topological order. On dense all-to-all circuits such as `qft_6q`, lookahead-enabled Qiskit Preset L3 can achieve lower total `SWAP` count and depth via `TwoQubitPeepholeOptimization` and post-routing `VF2PostLayout` [7], whereas Noise-Dijkstra provides maximal interpretability and guaranteed local coupler-noise optimality.
3. **Calibration Snapshot Staleness:** IBM Quantum backend calibration parameters (`target["cz"]`, `target["measure"]`) are updated periodically and may drift while a job waits in a public queue [5, 7]. Batching Hop-BFS and Noise-Dijkstra inside one `SamplerV2` job mitigates relative drift between the two circuits, though absolute fidelity may differ from offline `FakeMarrakesh` predictions.
4. **Subgraph Patch Scope:** Extracting a 12-qubit single-ring patch isolates routing behavior cleanly for 6-qubit benchmarks and exact statevector simulation, but does not model multi-ring routing contention or whole-chip 100+-qubit utility-scale compilation.

---

## 8. Reproducibility & Artifact Availability

### 8.1 Repository Structure

```text
heron-noise-aware-router/
├── pyproject.toml                   # Package metadata & pytest configuration
├── requirements.txt                 # Pinned minimum versions (qiskit>=2.0, qiskit-ibm-runtime>=0.40)
├── src/
│   ├── calibration.py               # Minimum-cycle 12q heavy-hex extractor & ibm_quantum_platform connector
│   ├── workloads.py                 # 6-qubit Star/GHZ, QFT (do_swaps=False), and 2-rep EfficientSU2 builders
│   ├── router.py                    # Hop-BFS vs. Calibration-Weighted Dijkstra router & Heron ISA translation
│   ├── benchmark.py                 # Exact Statevector + AerSimulator harness, 156q ISA lift, SamplerV2 runner
│   └── plots.py                     # 300-DPI Matplotlib figure generator
├── tests/
│   └── test_router.py               # 6 automated unit & integration invariant tests
└── notebooks/
    └── heron_router_demo.ipynb      # End-to-end Google Colab reproduction notebook (with Colab Secrets bridge)
```

### 8.2 Offline Verification & Local Benchmark (Zero QPU Credits)

```bash
git clone https://github.com/tejaswin-amara/heron-noise-aware-router.git
cd heron-noise-aware-router
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Verify all 6 legality, statevector (F=1.0), ISA lift, and diamond ablation invariants
pytest -v

# 2. Run full Heron R2 FakeMarrakesh benchmark + 156q ISA dry-run + 300-DPI figures
python -m src.benchmark --shots 4096 --dry-run-hw --plots
```

### 8.3 Live IBM Quantum Hardware Execution (`SamplerV2`)

Configure credentials via environment variables (or a previously saved `QiskitRuntimeService` account) and submit a single batched `SamplerV2` job comparing Hop-BFS vs. Noise-Dijkstra on the least-busy operational `cz`-native Heron backend (or pass `--backend ibm_marrakesh` / `ibm_fez` / `ibm_torino`):

```bash
export IBM_QUANTUM_TOKEN="your_ibm_cloud_api_key"       # or QISKIT_IBM_TOKEN
export IBM_QUANTUM_INSTANCE="your_ibm_cloud_crn"        # optional if default instance is set
python -m src.benchmark --live --run-hw --hw-workload star_ghz --shots 1024 --plots
```

For browser-based reproduction, open [`notebooks/heron_router_demo.ipynb`](notebooks/heron_router_demo.ipynb) in Google Colab and store `IBM_QUANTUM_TOKEN` (and optional `IBM_QUANTUM_INSTANCE`) in **Colab Secrets**.

---

## 9. Conclusion & Future Work

This work demonstrates that replacing unweighted hop-count routing with calibration-weighted log-infidelity Dijkstra routing directly addresses the dominant error mechanism on heterogeneous IBM Heron R2 heavy-hex processors. Combined with `nx.minimum_cycle_basis` patch extraction, degree-safe hub placement, and strict 156-qubit `SamplerV2` ISA preflight validation, the framework provides a transparent, mathematically grounded, and hardware-ready benchmark connecting graph-theoretic routing algorithms to real superconducting calibration telemetry.

Future extensions include: (i) augmenting the per-gate Dijkstra objective with a SABRE-style lookahead decay term weighted by edge log-infidelity; (ii) incorporating qubit-specific $T_1/T_2$ coherence times and scheduled gate durations to jointly penalize idle decoherence alongside `CZ` infidelity; (iii) supporting Heron fractional `rzz` gates within validated $[0, \pi/2]$ angle bounds; and (iv) integrating readout error mitigation (TREX / M3) and dynamical decoupling options within `SamplerV2` hardware runs.

---

## Acknowledgments

* Developed for the **1M1B Foundation &times; IBM SkillsBuild Quantum Computing Virtual Internship** (extended from Handbook Project 24: *Quantum Circuit Transpiler & Qubit Routing Optimizer*).
* Built upon the open-source **Qiskit 2.x**, **Qiskit Aer**, **Qiskit IBM Runtime**, and **NetworkX** ecosystems.
* **AI Tooling Disclosure:** AI coding and literature-verification assistants were used during architectural review, upstream API verification, test design, and manuscript structuring; all mathematical derivations, code implementations, and verification invariants were audited and confirmed against upstream source repositories and automated checks.

---

## References

[1] J. Preskill, "Quantum Computing in the NISQ era and beyond," *Quantum*, vol. 2, p. 79, Aug. 2018. doi: [10.22331/q-2018-08-06-79](https://doi.org/10.22331/q-2018-08-06-79). (`arXiv:1801.00862`)

[2] M. Y. Siraichi, V. F. dos Santos, C. Collange, and F. M. Q. Pereira, "Qubit Allocation," in *Proc. 2018 IEEE/ACM Int. Symp. Code Generation and Optimization (CGO '18)*, Vienna, Austria, Feb. 2018, pp. 113–125. doi: [10.1145/3168822](https://doi.org/10.1145/3168822).

[3] G. Li, Y. Ding, and Y. Xie, "Tackling the Qubit Mapping Problem for NISQ-Era Quantum Devices," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 1001–1014. doi: [10.1145/3297858.3304023](https://doi.org/10.1145/3297858.3304023).

[4] P. Murali, J. M. Baker, A. Javadi-Abhari, F. T. Chong, and M. Martonosi, "Noise-Adaptive Compiler Mappings for Noisy Intermediate-Scale Quantum Computers," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 1015–1029. doi: [10.1145/3297858.3304075](https://doi.org/10.1145/3297858.3304075). (`arXiv:1901.11054`)

[5] S. S. Tannu and M. K. Qureshi, "Not All Qubits Are Created Equal: A Case for Variability-Aware Policies for NISQ-Era Quantum Computers," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 987–999. doi: [10.1145/3297858.3304007](https://doi.org/10.1145/3297858.3304007). (`arXiv:1805.10224`)

[6] C. Chamberland, G. Zhu, T. J. Yoder, J. B. Hertzberg, and A. W. Cross, "Topological and Subsystem Codes on Low-Degree Graphs with Flag Qubits," *Physical Review X*, vol. 10, no. 1, p. 011022, Jan. 2020. doi: [10.1103/PhysRevX.10.011022](https://doi.org/10.1103/PhysRevX.10.011022).

[7] P. D. Nation and M. Treinish, "Suppressing Quantum Circuit Errors Due to System Variability," *PRX Quantum*, vol. 4, no. 1, p. 010327, Mar. 2023. doi: [10.1103/PRXQuantum.4.010327](https://doi.org/10.1103/PRXQuantum.4.010327). (`arXiv:2209.15512`)

[8] D. C. McKay, I. Hincks, E. J. Pritchett, M. Carroll, L. C. G. Govia, and S. T. Merkel, "Benchmarking Quantum Processor Performance at Scale," *arXiv preprint*, Nov. 2023. doi: [10.48550/arXiv.2311.05933](https://doi.org/10.48550/arXiv.2311.05933). (`arXiv:2311.05933`)

[9] A. Javadi-Abhari, M. Treinish, K. Krsulich, C. J. Wood, J. Lishman, J. Gacon, S. Martiel, P. D. Nation, L. S. Bishop, A. W. Cross, B. R. Johnson, and J. M. Gambetta, "Quantum computing with Qiskit," *arXiv preprint*, May 2024. Available: [https://arxiv.org/abs/2405.08810](https://arxiv.org/abs/2405.08810).

[10] E. W. Dijkstra, "A note on two problems in connexion with graphs," *Numerische Mathematik*, vol. 1, pp. 269–271, Dec. 1959. doi: [10.1007/BF01386390](https://doi.org/10.1007/BF01386390).

[11] T. Kavitha, C. Liebchen, K. Mehlhorn, D. Michail, R. Rizzi, T. Ueckerdt, and K. A. Zweig, "Cycle bases in graphs: Characterization, algorithms, complexity, and applications," *Computer Science Review*, vol. 3, no. 4, pp. 199–243, Nov. 2009. doi: [10.1016/j.cosrev.2009.08.001](https://doi.org/10.1016/j.cosrev.2009.08.001).

[12] M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information: 10th Anniversary Edition*. Cambridge, UK: Cambridge University Press, 2010.

[13] S. Sarkar, "QBalance: A Reproducible Multi-Objective Workflow for Quantum Compilation, Noise Suppression, and Error-Mitigation Strategy Selection," *arXiv preprint*, May 2026. Available: [https://arxiv.org/abs/2605.02966](https://arxiv.org/abs/2605.02966) (also indexed at [Hugging Face Papers](https://huggingface.co/papers/2605.02966)).

[14] IBM Quantum, *Qiskit SDK (`Qiskit/qiskit`) &amp; Qiskit IBM Runtime (`Qiskit/qiskit-ibm-runtime`) Source Documentation: Preset Pass Managers, Target ISA Model, FakeMarrakesh (156-qubit Heron R2), and SamplerV2 Validation*, 2026. Available: [https://github.com/Qiskit/qiskit](https://github.com/Qiskit/qiskit) and [https://github.com/Qiskit/qiskit-ibm-runtime](https://github.com/Qiskit/qiskit-ibm-runtime).

---

## Citation

```bibtex
@misc{amara2026heronrouter,
  author       = {Amara, Tejaswin},
  title        = {Calibration-Weighted Dijkstra SWAP Routing on IBM Heron R2 Heavy-Hex Processors: Overcoming Hop-Count Suboptimality Under Heterogeneous Coupler Noise},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/tejaswin-amara/heron-noise-aware-router}},
  note         = {1M1B Foundation x IBM SkillsBuild Quantum Computing Virtual Internship (Extended Project 24)}
}
```
