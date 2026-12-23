# Calibration-Weighted Dijkstra SWAP Routing on IBM Heron R2 Heavy-Hex Processors

**Tejaswin Amara**<br/>
Department of Computer Science and Information Technology, KL University (KLH Bachupally Campus), Hyderabad, India<br/>
`tejaswinamara@klh.edu.in` | [@tejaswin-amara](https://github.com/tejaswin-amara)<br/>
*1M1B Foundation x IBM SkillsBuild Quantum Computing Virtual Internship (Intermediate Level, Extended Project 24)*<br/>
*Manuscript & Reference Implementation v0.1.0 | December 2026 | Overleaf LaTeX sources: [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib)*

## Abstract

Superconducting quantum processors have sparse qubit connectivity and uneven two-qubit coupler error rates. On 156-qubit IBM Heron revision 2 (R2) heavy-hexagonal lattices (`cz`, `id`, `rz`, `sx`, `x` native Instruction Set Architecture), hop-minimizing SWAP routing often pushes logical two-qubit gates across noisy couplers. Those single bad couplers dominate total error. This work presents the formulation, analytical crossover bounds, and reference implementation of a calibration-weighted Dijkstra SWAP router running on real IBM Heron R2 calibration data (`FakeMarrakesh` offline snapshots and live IBM Quantum Platform QPUs). Each operational `CZ` coupler with error rate $\epsilon_e$ receives an additive log-infidelity weight $w(e) = -\ln(1 - \epsilon_e)$. Single-gate routing then solves a vertex-disjoint adjacent meeting-edge problem that prices each `SWAP` at $3w(e)$ and each routed logical gate at its basis-translated `CZ` multiplicity $c_g \in \{1, 2, 3\}$. We also resolve two practical compilation hazards on Heron hardware. First, extracting 12-qubit heavy-hex patches via `nx.minimum_cycle_basis` recovers all 12 elementary 12-cycles on an 87-qubit heavy-hex test lattice, whereas spanning-tree `nx.cycle_basis` misses 7 of 12 faces (58.3%). Second, a strict 156-qubit preflight lifter (`lift_to_backend_isa`) mirrors `qiskit-ibm-runtime` ISA validation so Hop-BFS and Noise-Dijkstra run side by side inside one batched `SamplerV2` hardware job. We derive the exact detour crossover threshold $\epsilon_{\mathrm{short}}^{\ast} = 1 - (1 - \epsilon_{\mathrm{detour}})^{(3k_2 + c_{\mathrm{tot}})/(3k_1 + c_{\mathrm{tot}})}$. On a 5-qubit degraded-bridge topology ($\epsilon_{\mathrm{short}} = 18\%$, $\epsilon_{\mathrm{detour}} = 0.2\%$), adding one extra clean `SWAP` (+50% native `CZ` gates) raises analytical two-qubit survival probability from 30.40% to 98.21% (a 3.23x gain, +67.81 percentage points) and lifts exact 5-qubit density-matrix Hellinger fidelity from 0.5380 to 0.9833 (+0.4452).

**Index Terms:** Quantum Circuit Transpilation, Noise-Aware Qubit Routing, IBM Heron R2, Heavy-Hex Lattice, Dijkstra's Algorithm, Minimum Cycle Basis, Qiskit 2.x, SamplerV2 ISA Compliance.

## 1. Introduction

Running a logical quantum circuit on a planar superconducting chip requires two compilation stages: placing virtual qubits onto physical qubits (initial layout) and inserting `SWAP` gates so interacting pairs become physically adjacent (routing) [1], [2]. Sparse hardware graphs keep frequency crowding and spectator ZZ crosstalk manageable, yet they make exact qubit allocation NP-complete [2], [6]. Most baseline mappers minimize `SWAP` count or circuit depth over an unweighted coupling graph [3].

Unweighted hop counts break down on real superconducting processors. Daily calibration telemetry shows that two-qubit gate errors vary by an order of magnitude across a single device due to fabrication spread, two-level system defects, and calibration drift [4], [5], [7], [8]. On IBM Heron R2 processors, every inserted `SWAP` decomposes into three native `CZ` gates. Crossing one degraded coupler during routing can cost more fidelity than taking a longer detour across clean couplers.

This repository provides a self-contained routing and benchmarking stack targeting IBM Heron R2 calibration data (`FakeMarrakesh` and live `ibm_quantum_platform` backends). First, `src/router.py` implements a calibration-weighted vertex-disjoint Dijkstra router with log-infidelity weights $w(e) = -\ln(1 - \epsilon_e)$, 3-`CZ` swap pricing, gate-specific multiplicity $c_g \in \{1, 2, 3\}$, deterministic hub initial layout, and global-phase preservation. Second, `src/calibration.py` extracts connected 12-qubit heavy-hex patches using `nx.minimum_cycle_basis` [11], prunes non-operational couplers ($\epsilon_e \ge 0.5$), and builds matched Qiskit `Target`, `qiskit_aer` `NoiseModel`, and uniform-error Heavy-Hex control instances. Third, `src/benchmark.py` and `tests/test_router.py` combine pre-transpilation baselines, Qiskit 2.x `StagedPassManager` stage-by-stage inspection (`init` through `optimization`), exact `Statevector` baselines, reduced-density-matrix statevector equivalence checks ($F > 1 - 10^{-10}$), noisy `AerSimulator` Hellinger fidelity ablations against Qiskit Preset Pass Managers (Levels 0 to 3) with `total_gates` and `final_layout` logging, and noise-controlled multi-topology comparisons. Fourth, `lift_to_backend_isa` lifts patch circuits back onto full 156-qubit Heron coordinates and verifies target support before submitting Hop-BFS and Noise-Dijkstra together in one batched `SamplerV2` hardware job.

Section 2 reviews IBM Heron R2 hardware constraints and related compilers. Section 3 derives the log-infidelity routing objective, the analytical detour crossover condition, and asymptotic runtime bounds. Section 4 details patch extraction, hub placement, stage inspection, and 156-qubit ISA lifting. Section 5 documents workloads, metrics, and automated test invariants. Section 6 reports exact analytical, density-matrix, and graph-theoretic verification results alongside the artifact schema. Sections 7 and 8 cover threats to validity and reproduction steps, and Section 9 concludes.

## 2. Background and Related Work

### 2.1 IBM Heron R2 Architecture and ISA Enforcement

IBM's heavy-hexagonal lattice caps physical vertex degree at 3 by alternating degree-2 bridge qubits and degree-3 vertices around 12-qubit hexagonal rings [6]. That sparse layout suppresses frequency collisions while supporting low-degree error-correcting codes. IBM Heron R2 processors, modeled offline in `qiskit-ibm-runtime` by the 156-qubit `FakeMarrakesh` backend [14], use tunable couplers with a symmetric native controlled-Z (`cz`) gate. Four single-qubit gates (`id`, virtual `rz` with zero error and zero duration, `sx`, and `x`) complete the native basis:

$$
\mathcal{B}_{\mathrm{Heron}} = \{\mathrm{cz},\; \mathrm{id},\; \mathrm{rz},\; \mathrm{sx},\; \mathrm{x}\}
$$

Because `SWAP` is outside $\mathcal{B}_{\mathrm{Heron}}$, lowering each `SWAP` requires three `CZ` gates interleaved with local `SX` and `RZ` rotations. IBM Quantum Runtime's `SamplerV2` primitive also enforces strict Instruction Set Architecture (ISA) compliance via `validate_isa_circuits` before running a job [9], [14]. Every instruction in a submitted Primitive Unified Bloc (PUB), excluding `barrier` and `store`, must match a supported physical qubit tuple in `backend.target`. Non-compliant circuits fail immediately with `IBMInputValueError`.

### 2.2 Qubit Allocation, SABRE, and Noise-Adaptive Compilers

Siraichi et al. [2] proved the NP-completeness of qubit allocation on restricted coupling graphs and framed exact versus heuristic mappers. Li, Ding, and Xie [3] introduced SABRE, which uses a lookahead extended set with a decay weight and bidirectional layout passes to cut `SWAP` overhead in near-linear time. That algorithm stays topology-only during swap search.

Murali et al. [4] and Tannu and Qureshi [5] took the complementary route by feeding daily backend calibration records directly into layout and routing. On early superconducting devices, their policies improved execution success rates by 2.5x to 2.9x over unweighted mappers. Nation and Treinish [7] later introduced Mapomatic (`VF2PostLayout`), which separates routing from noise awareness by scoring isomorphic physical subgraphs against backend error rates after routing finishes. More recent orchestration stacks such as QBalance [13] cast compilation, noise suppression, and error-mitigation choice as a finite multi-objective selection workflow over Qiskit pass managers.

In Qiskit 2.x [9], [14], `generate_preset_pass_manager` blends SABRE and VF2 across four optimization levels. Table 1 compares those four production baselines against our unweighted Hop-BFS and calibration-weighted Noise-Dijkstra routers.

**Table 1.** Comparison of Qiskit 2.x `generate_preset_pass_manager` stages (verified from `Qiskit/qiskit` upstream sources [9], [14]) with Hop-BFS and Noise-Dijkstra.

| Compiler / Level | Initial Layout Strategy | Routing Policy | Post-Routing Noise Scoring (`VF2PostLayout`) | 1Q / 2Q Optimization |
| :--- | :--- | :--- | :--- | :--- |
| Qiskit Preset L0 | Trivial or user-supplied layout; no search | `SabreSwap` (`basic`, up to 5 trials) | None | None |
| Qiskit Preset L1 | Trivial, then `VF2Layout` (low limits), fallback `SabreLayout` (5 trials, 2 iters) | `SabreSwap` (`decay`, up to 5 trials) | Target-error `VF2PostLayout` (if initial map imperfect) | 1Q decomposition and inverse cancellation |
| Qiskit Preset L2 | `VF2Layout` (medium limits), fallback `SabreLayout` (20 trials, 2 iters) | `SabreSwap` (`decay`, up to 20 trials) | Same routing-stage `VF2PostLayout` limits as L1 | `TwoQubitPeepholeOptimization` + fixed-point cancellation loop |
| Qiskit Preset L3 | `VF2Layout` (high limits), fallback `SabreLayout` (20 trials, 4 iters) | `SabreSwap` (`decay`, up to 20 trials) | Larger routing-stage limits + second post-opt `VF2PostLayout(strict_direction=True)` | Minimum-point loop with 2Q peephole and commutative cancellation |
| Hop-BFS (Ours) | Trivial layout ($v_i \mapsto p_i$) | Unweighted vertex-disjoint meeting edge | None | Target-aware `BasisTranslator` + `Optimize1qGatesDecomposition` |
| Noise-Dijkstra (Ours) | Trivial or Noise-Aware Hub Layout | Log-infidelity Dijkstra ($3d_w + c_g w$) | Embedded directly in routing edge weights | Target-aware `BasisTranslator` + `Optimize1qGatesDecomposition` |

## 3. Mathematical Formulation and Analysis

### 3.1 Multiplicative Survival to Additive Log-Infidelity

Let $G = (V, E)$ be the undirected physical coupling graph extracted from an IBM Heron R2 backend after removing non-operational couplers ($\epsilon_e \ge 0.5$). Each operational edge $e = (u, v) \in E$ carries a calibrated `CZ` error rate $\epsilon_e \in [10^{-5}, 0.49]$, symmetrized as $\epsilon_{\{u,v\}} = \min(\epsilon_{u,v}, \epsilon_{v,u})$ when both directions appear in the backend target. Under an independent local two-qubit error model, the survival probability of executing $K$ native `CZ` gates along edges $(e_1, \dots, e_K)$ is:

$$
S = \prod_{k=1}^{K} (1 - \epsilon_{e_k})
$$

Maximizing $S$ is equivalent to minimizing $-\ln S$. Defining strictly positive additive edge weights converts multiplicative fidelity optimization into a standard shortest-path problem solvable by Dijkstra's algorithm [10]:

$$
w(e) = -\ln(1 - \epsilon_e) > 0, \qquad -\ln S = \sum_{k=1}^{K} w(e_k)
$$

Near zero error ($\epsilon_e \ll 1$), $w(e) = \epsilon_e + \frac{1}{2}\epsilon_e^2 + O(\epsilon_e^3)$. The logarithmic form stays linear for clean couplers while penalizing severely degraded links ($\epsilon_e \in [0.05, 0.49]$) far more steeply than raw additive error rates.

### 3.2 Vertex-Disjoint Adjacent Meeting-Edge Optimization

Consider a two-qubit logical gate $g$ acting on virtual qubits $(v_0, v_1)$ currently mapped to physical qubits $(u, v) = (\pi(v_0), \pi(v_1))$ under active bijection $\pi: V_{\mathrm{virt}} \to V$. Let $c_g \in \{1, 2, 3\}$ denote the native `CZ` count of $g$ in $\mathcal{B}_{\mathrm{Heron}}$. Single-`CZ` gates (`cx`, `cz`, `cy`) take $c_g = 1$, controlled-phase and two-qubit Pauli rotations (`cp`, `crx`, `cry`, `crz`, `rxx`, `ryy`, `rzz`) take $c_g = 2$, and explicit `swap` gates take $c_g = 3$.

If $(u, v) \in E$, the gate executes in place at cost $c_g w(u, v)$ with zero swaps. Otherwise, the router moves $u$ along a path $P_u = (u = x_0, \dots, x_r = p)$ and $v$ along a path $P_v = (v = y_0, \dots, y_s = q)$ until their endpoints span a physical edge $(p, q) \in E$. Because each `SWAP` costs three native `CZ` gates, the cumulative log-infidelity objective is:

$$
\mathrm{Cost}(u, v) = \min_{\substack{(p, q) \in E \\ P_u \cap P_v = \emptyset}} \Bigl[ 3 d_w(u, p) + 3 d_w(v, q) + c_g w(p, q) \Bigr]
$$

where $d_w(a, b)$ is the weighted shortest-path distance in $(G, w)$ from `nx.single_source_dijkstra`. Enforcing $P_u \cap P_v = \emptyset$ prevents the swaps along $P_v$ from displacing $v_0$ off $p$ after $P_u$ finishes. That constraint keeps the post-swap invariant $(\pi'(v_0), \pi'(v_1)) = (p, q) \in E$ intact on every gate. Setting `weight_key=None` ($w(e) \equiv 1$) inside the exact same routine yields the Hop-BFS control baseline, isolating calibration weighting as the single variable changed between modes.

### 3.3 Analytical Detour Crossover Condition

Suppose two logical qubits can meet via two candidate routes. The short degraded path needs $k_1$ swaps across couplers of uniform error $\epsilon_{\mathrm{short}}$, while the longer clean detour needs $k_2 > k_1$ swaps across couplers of error $\epsilon_{\mathrm{detour}} < \epsilon_{\mathrm{short}}$. Let $c_{\mathrm{tot}}$ be the total `CZ` count of the logical gates subsequently executed on that meeting edge.

**Proposition 1 (Detour Crossover Threshold).** The longer clean detour yields strictly higher two-qubit survival probability than the minimum-hop path if and only if:

$$
(1 - \epsilon_{\mathrm{detour}})^{3k_2 + c_{\mathrm{tot}}} > (1 - \epsilon_{\mathrm{short}})^{3k_1 + c_{\mathrm{tot}}} \iff \epsilon_{\mathrm{short}} > 1 - (1 - \epsilon_{\mathrm{detour}})^{\frac{3k_2 + c_{\mathrm{tot}}}{3k_1 + c_{\mathrm{tot}}}}
$$

*Proof.* Taking natural logarithms of both sides preserves inequality direction because $\ln(\cdot)$ is strictly increasing on $(0, 1]$. Dividing by $3k_1 + c_{\mathrm{tot}} > 0$, exponentiating, and rearranging for $\epsilon_{\mathrm{short}}$ yields the exact threshold. $\square$

For a clean Heron-class coupler error $\epsilon_{\mathrm{detour}} = 0.002$ (0.2%) and one extra swap ($k_1 = 1$, $k_2 = 2$), Proposition 1 sets a sharp boundary. On a single `CX` or `CZ` gate ($c_{\mathrm{tot}} = 1$), the detour wins once $\epsilon_{\mathrm{short}} > 1 - 0.998^{7/4} \approx 0.350\%$. On a three-`CX` bridge ($c_{\mathrm{tot}} = 3$), it wins once $\epsilon_{\mathrm{short}} > 1 - 0.998^{9/6} \approx 0.300\%$. Because real Heron R2 chips carry outlier couplers above 1% to 5% beside 0.2% median couplers, unweighted hop minimization crosses this threshold routinely.

### 3.4 Time Complexity

Let $n = \lvert V_{\mathrm{virt}} \rvert$ be the logical qubit count, $M = \lvert V \rvert$ and $\lvert E \rvert$ be the patch vertices and edges ($\lvert E \rvert \le \frac{3}{2}M$ on heavy-hex graphs), and $G_{2Q}$ be the two-qubit gate count after `Unroll3qOrMore`. Initial hub placement (`select_noise_aware_layout`) counts virtual degrees in $O(\lvert G_{\mathrm{circ}} \rvert)$ and expands a connected $n$-qubit frontier in $O(n \lvert E \rvert)$. Each non-adjacent gate runs two binary-heap Dijkstra searches in $O(\lvert E \rvert + M \log M)$ and scans $2\lvert E \rvert$ directed edge orientations with $O(M)$ disjointness checks, costing $O(\lvert E \rvert M)$ worst case per gate. Total custom routing time scales as $O(G_{2Q} \lvert E \rvert M)$ before Qiskit's `BasisTranslator` and `Optimize1qGatesDecomposition` passes. On $M = 12$ patches, routing finishes in milliseconds.

## 4. System Architecture and Implementation

Figure 1 shows the complete pipeline across `src/calibration.py`, `src/workloads.py`, `src/router.py`, `src/benchmark.py`, and `src/plots.py`.

```mermaid
flowchart LR
    A["IBM Heron R2 Backend<br/>FakeMarrakesh / Live QPU"] --> B["src/calibration.py<br/>Minimum Cycle Basis 12q Patch<br/>Target + NoiseModel + Control"]
    W["src/workloads.py<br/>Star-GHZ, QFT, EfficientSU2"] --> R["src/router.py<br/>Unroll3qOrMore → Hub Layout<br/>Vertex-Disjoint Dijkstra SWAP<br/>Target-Aware Heron ISA"]
    B --> R
    B --> Q["Qiskit 2.x StagedPM<br/>Opt Levels L0-L3 +<br/>Stage-by-Stage Hooks"]
    W --> Q
    R --> E["src/benchmark.py<br/>Exact Statevector Baseline<br/>AerSimulator Hellinger Fidelity"]
    Q --> E
    E --> P["src/plots.py<br/>6x 300-DPI Figures + JSON"]
    R --> L["lift_to_backend_isa<br/>156q Physical Remap +<br/>assert_isa_compliant"]
    L --> H["IBM Quantum Runtime<br/>Batched SamplerV2 Job<br/>Hop-BFS vs. Noise-Dijkstra"]
```

*Figure 1. End-to-end architecture of `heron-noise-aware-router`, from real Heron R2 calibration extraction through routing, stage-by-stage pass inspection, noisy simulation, and batched 156-qubit `SamplerV2` execution.*

### 4.1 Minimum-Cycle Heavy-Hex Patch Extraction (`src/calibration.py`)

Full 156-qubit noisy statevector simulation is intractable ($2^{156}$ amplitudes). Yet slicing an acyclic tree out of a heavy-hex chip destroys all detour paths, leaving Hop-BFS and Noise-Dijkstra with identical routes. To keep alternative paths alive while staying simulatable, `build_heron_patch(backend, patch_size=12)` extracts a connected 12-qubit patch containing a real elementary 12-qubit heavy-hex ring with maximal `CZ` error contrast ($\max \epsilon_e - \min \epsilon_e$).

Graph cycle-basis selection matters here. Calling `nx.cycle_basis` returns a spanning-tree fundamental basis that frequently merges adjacent hexagons into 20-, 28-, or 36-node compound cycles and drops elementary 12-cycles from consideration. Switching to `nx.minimum_cycle_basis` [11] guarantees every shortest 12-qubit ring is inspected (verified in Section 6.2). Before cycle extraction, `_extract_full_graph` removes non-operational couplers reporting $\epsilon_e \ge 0.5$ so broken hardware links never skew patch selection.

From the chosen 12-qubit patch, `_assemble_patch` builds three synchronized artifacts. It produces a remapped NetworkX graph (`0..M-1`) carrying edge `error` and `weight = -math.log(1.0 - error)`. It builds a Qiskit `Target` declaring `rz` (0.0 s, 0.0 error), `id`/`sx`/`x` (32 ns, calibrated `sx` error), `cz` (68 ns, calibrated `cz` error), and `measure} (1.2 $\mu\mathrm{s}$, calibrated readout error). It also builds a matched `qiskit_aer` `NoiseModel` combining 1-qubit depolarizing errors on `["sx", "x", "id"]`, 2-qubit depolarizing errors on `"cz"`, and asymmetric per-qubit readout matrices `[[1 - 0.5r, 0.5r], [r, 1 - r]]`. To separate connectivity overhead from coupler quality during multi-topology comparisons, `build_uniform_control_patch` clones the exact Heavy-Hex patch geometry under uniform 1.5% `CZ`, 0.1% `SX`, and 3.0% readout error rates.

### 4.2 Degree-Safe Hub Placement and Heron ISA Lowering (`src/router.py`)

`route_circuit` first runs `Unroll3qOrMore(target=target)` so any gate spanning three or more qubits decomposes into 1- and 2-qubit primitives, preserving `global_phase`. When `mode="noise_aware"` runs without an explicit `initial_layout`, `select_noise_aware_layout` ranks virtual qubits by descending two-qubit interaction count (breaking ties deterministically by qubit index). The busiest virtual qubit maps onto the physical node minimizing average incident edge weight, with ties broken by higher degree and lower node index. Isolated degree-0 vertices receive score $\infty$ so disconnected qubits never trap a circuit hub. Remaining virtual qubits expand greedily along the lowest-weight boundary edge adjacent to the placed set with deterministic `(weight, node_id)` tie-breaking.

Once `SWAP` insertion finishes and `final_layout` records the post-routing virtual-to-physical permutation, `route_circuit` translates the circuit to $\mathcal{B}_{\mathrm{Heron}}$ via `PassManager([BasisTranslator(sel, target_basis=list(HERON_ISA), target=target), Optimize1qGatesDecomposition(target=target)])`. Passing `target` explicitly keeps single-qubit synthesis aligned with hardware error properties.

### 4.3 Stage Inspection, 156-Qubit ISA Lifting, and Batched `SamplerV2` (`src/benchmark.py`)

To inspect how Qiskit 2.x's `StagedPassManager` transforms a circuit across its internal phases (`init`, `layout`, `routing`, `translation`, `optimization`), `inspect_staged_pipeline` hooks a non-mutating `_StageSnapshot(AnalysisPass)` into each `post_<stage>` slot of `generate_preset_pass_manager`. This preserves the full `property_set` across stages while recording `total_gates`, `two_q_gates`, `cz_count`, `swap_count`, and depth after every phase.

Patch-level circuits use remapped indices `0..11`, which cannot run directly on a 156-qubit Heron processor. `lift_to_backend_isa` lifts a routed patch circuit back onto full hardware coordinates in four steps. First, each patch index $p$ maps to its original physical qubit `patch.original_qubits[p]`. Second, any `cz` on `(q0, q1)` not listed in `backend.target` is flipped to `(q1, q0)` if the reverse direction is supported, preserving exact unitary action because `CZ` is symmetric. Third, final measurements map each logical qubit $v$ from its final physical coordinate directly into classical bit $v$, so hardware bitstrings match exact logical statevector bit order without classical post-permutation. Fourth, `assert_isa_compliant` checks qubit count bounds and `target.instruction_supported(name, qargs)` for every instruction before submission.

`run_ibm_hardware` connects through `connect_ibm_service()` on the `ibm_quantum_platform` channel (reading `IBM_QUANTUM_TOKEN` or `QISKIT_IBM_TOKEN`, optional `IBM_QUANTUM_INSTANCE`, or a saved local account) and selects the least busy operational `cz`-native processor via `filters=lambda b: "cz" in b.target`. Both Hop-BFS and Noise-Dijkstra submit inside a single two-PUB batch `[hw_hop, hw_na]` to `SamplerV2(mode=backend)`. Running both circuits inside one job prevents queue wait gaps and temporal drift from biasing the head-to-head comparison. Passing `--dry-run-hw` executes the entire 156-qubit lift and validation locally on `FakeMarrakesh` at zero QPU cost.

## 5. Experimental Design and Verification

### 5.1 Benchmark Workloads and Hardware Topologies

`src/workloads.py` and `src/calibration.py` define three 6-qubit circuit families and four topology configurations (Table 2). Each workload targets a distinct routing pressure: hub fanout (`star_ghz_6q`), dense controlled-phase routing with $c_g = 2$ (`qft_6q`), and dense variational entanglement (`efficient_su2_6q`). `summarize_workloads` records pre-transpilation gate counts and depths before routing begins. For live hardware runs (`--hw-workload efficient_su2`), `_select_hw_workload` uses `reps=1` to keep circuit depth practical on public queues.

**Table 2.** Benchmark workloads (`src/workloads.py`) and hardware topologies (`src/calibration.py`).

| Category | Identifier | Construction and Routing Stress |
| :--- | :--- | :--- |
| Workload | `star_ghz_6q` | `H(0)` followed by five `CX(0, t)` gates ($t = 1, \dots, 5$); 6 initial gates, 5 2Q gates; exceeds heavy-hex max degree 3. |
| Workload | `qft_6q` | All-to-all controlled-phase QFT (`do_swaps=False`) on $\lvert 010101 \rangle$; 15 `cp` gates with $c_g = 2$ native `CZ` each. |
| Workload | `efficient_su2_6q` | `efficient_su2(6, entanglement="full", reps=2)` bound with deterministic `seed=42` uniform angles in $[-\pi, \pi]$ (`reps=1` on live QPU). |
| Topology | `linear_6q` | 6-qubit line ($\lvert E \rvert = 5$, diameter $D = 5$, uniform $\epsilon_{\mathrm{CZ}} = 1.5\%$, $\epsilon_{\mathrm{SX}} = 0.1\%$, readout $r = 3.0\%$). |
| Topology | `grid_2x3` | 6-qubit $2 \times 3$ planar grid ($\lvert E \rvert = 7$, diameter $D = 3$, uniform $\epsilon_{\mathrm{CZ}} = 1.5\%$, $\epsilon_{\mathrm{SX}} = 0.1\%$, readout $r = 3.0\%$). |
| Topology | Heavy-Hex (Uniform Control) | 12-qubit Heron ring geometry under uniform $\epsilon_{\mathrm{CZ}} = 1.5\%$, $\epsilon_{\mathrm{SX}} = 0.1\%$, $r = 3.0\%$ for apples-to-apples topology control. |
| Topology | Heron R2 Heavy-Hex (Real) | 12-qubit real-calibration ring extracted from `FakeMarrakesh` or live IBM Heron backend; heterogeneous `CZ` and readout errors. |

### 5.2 Fidelity Metrics and Exact Equivalence Checks

Ideal bitstring distributions `ideal_probs` come directly from `Statevector.from_instruction(qc).probabilities_dict()`, eliminating Monte Carlo shot variance from the ground truth. Noisy outputs from `AerSimulator(noise_model=patch.noise_model, seed_simulator=42)` or IBM QPU hardware are scored against the ideal distribution $P$ via Hellinger fidelity [9], [12]:

$$
F_H(P, Q) = \left(\sum_{x \in \{0,1\}^n} \sqrt{P(x)\,Q(x)}\right)^2 \in [0, 1]
$$

Functional correctness is enforced noiselessly in `_assert_statevector_equivalent` (`tests/test_router.py`). Each routed ISA circuit is simulated as a full $M$-qubit statevector, and unused patch qubits are traced out via `partial_trace`. The remaining qubits are then permuted back to logical order via `final_layout`, where state fidelity against the original circuit must exceed $1 - 10^{-10}$.

### 5.3 Automated Verification Invariants (`tests/test_router.py`)

Nine automated `pytest` checks verify calibration extraction, layout determinism, routing legality, exact unitary preservation, 156-qubit ISA lifting, degraded-bridge noise avoidance, workload baselines, uniform Heavy-Hex controls, `StagedPassManager` stage tracking, and preset pass manager monotonicity (Table 3).

**Table 3.** Automated verification suite in `tests/test_router.py` (9 tests).

| Test Function | Checked Invariant |
| :--- | :--- |
| `test_heron_patch_has_real_cycle_and_error_contrast` | Extracted patch has 12 nodes, $\ge 12$ edges (at least one cycle), and real `CZ` contrast ($\max \epsilon > \min \epsilon > 0$). |
| `test_select_layout_ignores_isolated_nodes` | Degree-0 isolated physical qubits are excluded from hub selection and initial mapping. |
| `test_select_layout_deterministic_and_preserves_global_phase` | Equal-weight tie-breaking is deterministic, `global_phase` is preserved across routing, and `total_gates >= cz_count > 0`. |
| `test_heron_patch_routing_legality_and_exact_fidelity` | Every routed 2Q gate across `star_ghz`, `qft`, and `efficient_su2` (`reps=1`) is a legal native `cz`, passes `assert_isa_compliant`, and preserves statevector fidelity $> 1 - 10^{-10}$. |
| `test_lift_to_backend_isa_passes_strict_156q_heron_target` | Lifted circuit matches 156-qubit `FakeMarrakesh` width, passes `target.instruction_supported`, and passes `run_ibm_hardware(..., dry_run=True)`. |
| `test_noise_aware_beats_hop_bfs_on_degraded_bridge_hardware` | On the 5-qubit degraded diamond bridge, Noise-Dijkstra uses more SWAPs than Hop-BFS yet beats Hop-BFS by $> +0.10$ `AerSimulator` Hellinger fidelity. |
| `test_benchmark_suite_runs_and_l3_beats_l0` | Full `run_suite` logs `total_gates` and 6-qubit `final_layout`, and Qiskit Preset L3 achieves $\le$ `CZ` count and $\le$ depth relative to L0. |
| `test_workload_baselines_and_uniform_heavy_hex_control` | `summarize_workloads` records exact pre-transpilation 2Q counts (5 for Star-GHZ, 15 for QFT), `build_uniform_control_patch` enforces uniform 1.5% CZ error, and topology comparison emits all 4 rows. |
| `test_staged_pass_manager_inspection_records_all_stages` | `inspect_staged_pipeline` captures `init`, `layout`, `routing`, `translation`, and `optimization` for L0 and L3 with 0 remaining `swap` gates after L3 optimization. |

## 6. Analytical Verification and Reproducible Output Schema

Tables 4 and 5 report exact analytical, density-matrix, and graph-theoretic values verified in Python. We intentionally omit unexecuted 12-qubit `AerSimulator` or live QPU tables from the static manuscript; Section 6.3 defines the exact commands and JSON schema that record live empirical outputs on a local machine or IBM Quantum backend.

### 6.1 Exact Analytical and Density-Matrix Case Study: 5-Qubit Degraded Diamond Bridge

`test_noise_aware_beats_hop_bfs_on_degraded_bridge_hardware` evaluates a controlled 5-qubit diamond graph with two paths between qubits 0 and 2. The short path crosses edges $(0,1)$ and $(1,2)$ at $\epsilon_{\mathrm{bad}} = 0.180$ ($w_{\mathrm{bad}} = -\ln(0.82) = 0.198451$). The longer detour crosses $(0,3)$, $(3,4)$, and $(4,2)$ at $\epsilon_{\mathrm{good}} = 0.002$ ($w_{\mathrm{good}} = -\ln(0.998) = 0.002002$). Single-qubit depolarizing error is $\epsilon_{\mathrm{SX}} = 0.05\%$ and readout error is $r = 0.5\%$. The 3-qubit circuit `bell_bridge` applies `H(0)` followed by three alternating gates `CX(0,2); CX(2,0); CX(0,2)` under fixed initial layout $\{v_0 \mapsto 0, v_1 \mapsto 1, v_2 \mapsto 2\}$, preparing the ideal state $(\lvert 000 \rangle + \lvert 100 \rangle)/\sqrt{2}$. Table 4 pairs the closed-form two-qubit survival bound with an exact $32 \times 32$ five-qubit Kraus-operator density-matrix simulation matching Qiskit Aer's depolarizing and asymmetric readout channels.

**Table 4.** Exact analytical and 5-qubit density-matrix comparison on the degraded diamond bridge (`bell_bridge`, 3 logical `CX` gates).

| Metric | Hop-BFS (Unweighted) | Noise-Dijkstra (Ours) | Difference |
| :--- | :---: | :---: | :--- |
| Meeting paths $(P_{v_0}, P_{v_2})$ | $[0],\; [2, 1]$ | $[0],\; [2, 4, 3]$ | Detour avoids $(1,2)$ and $(0,1)$ |
| Inserted `SWAP` gates ($k$) | 1 | 2 | +1 `SWAP` (+100%) |
| Native `CZ` gates ($3k + 3$) | 6 | 9 | +3 `CZ` (+50%) |
| Log-fidelity estimate ($\hat{\mathcal{L}}$) | $-1.1907$ | $-0.0180$ | $+1.1727$ |
| Analytical 2Q survival ($S = e^{\hat{\mathcal{L}}}$) | 30.40% | 98.21% | 3.23x (+67.81 pp) |
| Exact 5q density-matrix $P(\lvert 000 \rangle) + P(\lvert 100 \rangle)$ | 53.80% (46.20% leakage) | 98.33% (1.67% leakage) | +44.53 pp target mass |
| Exact 5q density-matrix Hellinger fidelity ($F_H$) | 0.5380 | 0.9833 | +0.4452 (+44.52 pp) |
| Single-`CX` variant survival ($3k + 1$ `CZ`) | 45.21% | 98.61% | 2.18x (+53.40 pp) |

Noise-Dijkstra emits 50% more native `CZ` gates than Hop-BFS. Yet by bypassing the two 18% couplers, exact analytical two-qubit survival rises from 30.40% to 98.21%, and exact five-qubit density-matrix Hellinger fidelity rises from 0.5380 to 0.9833 (+0.4452).

### 6.2 Heavy-Hex Cycle Basis Recovery Verification

To verify the patch-extraction choice in `src/calibration.py`, we built a $3 \times 4$ subdivided heavy-hex lattice ($\lvert V \rvert = 87$ qubits, $\lvert E \rvert = 98$ couplers, cyclomatic number $\nu = \lvert E \rvert - \lvert V \rvert + 1 = 12$ elementary 12-qubit faces) and compared NetworkX's two undirected cycle-basis algorithms (Table 5).

**Table 5.** Recovery of elementary 12-qubit rings on an 87-qubit test lattice ($\nu = 12$).

| Cycle Basis Routine | Returned Cycle Lengths | Elementary 12-Cycles Found | Missed Faces |
| :--- | :--- | :---: | :---: |
| `nx.cycle_basis` (Spanning-Tree) | `5x12, 3x20, 3x28, 1x36` | 5 / 12 (41.7%) | 7 (58.3%) |
| `nx.minimum_cycle_basis` (`src/calibration.py`) | `12x12` | 12 / 12 (100.0%) | 0 (0.0%) |

Spanning-tree fundamental cycles return basis lengths `[12, 12, 20, 28, 12, 20, 28, 36, 12, 20, 28, 12]`, missing over half of the elementary rings on a planar heavy-hex grid. `nx.minimum_cycle_basis` recovers all 12 rings before `build_heron_patch` ranks them by real `CZ` error contrast.

### 6.3 Empirical Artifacts and Publication Figures

Running `src/benchmark.py` populates `results/` with machine-readable JSON summaries (including pre-transpilation baselines, `StagedPassManager` stage-by-stage tables, `total_gates`, and `final_layout` tuples) and six 300-DPI figures (Table 6).

**Table 6.** Output artifacts generated by `src/benchmark.py` and `src/plots.py`.

| Artifact Path | Generator | Contents |
| :--- | :--- | :--- |
| `results/benchmark_summary.json` | `src/benchmark.py:main` | Backend metadata, original qubit IDs, `CZ` error min/max, 3 pre-transpilation baselines, 10 `StagedPassManager` stage rows (L0 & L3), 21 Heron benchmark rows (`total_gates`, `final_layout`), and 4-topology QFT L3 comparison. |
| `results/ibm_hw_dry_run.json` | `run_ibm_hardware(..., dry_run=True)` | Local 156-qubit ISA validation report (`isa_validated: true`, `SWAP`, `CZ`, and depth counts). |
| `results/ibm_hw_<job_id>.json` | `run_ibm_hardware(..., dry_run=False)` | Live `SamplerV2` job ID, raw hardware counts, and Hellinger fidelities for Hop-BFS and Noise-Dijkstra. |
| `results/fig1_heron_patch_heatmap.png` | `plot_heron_patch_heatmap` | Kamada-Kawai 12-qubit patch graph annotated with physical qubit IDs and `CZ` error percentages. |
| `results/fig2_routing_ablation.png` | `plot_routing_ablation` | Grouped noisy Hellinger fidelity across Hop-BFS, Noise-Dijkstra (trivial), Noise-Dijkstra + Hub Layout, and Qiskit Preset L3. |
| `results/fig3_compiler_levels.png` | `plot_compiler_levels` | Native `CZ` count, depth, and noisy fidelity across Qiskit L0 to L3 versus Noise-Dijkstra + Hub Layout on `qft_6q`. |
| `results/fig4_topology_comparison.png` | `plot_topology_comparison` | Native `CZ` and depth overhead of 6-qubit QFT across Linear (6q), 2x3 Grid (6q), Uniform Heavy-Hex (1.5% control), and real Heron R2. |
| `results/fig5_circuit_diagrams.png` | `plot_circuit_diagrams` | Qiskit `mpl` circuit diagrams of unrouted `star_ghz_6q` beside its Noise-Dijkstra routed SWAP circuit. |
| `results/fig6_measurement_histograms.png` | `plot_measurement_histograms` | Ideal `Statevector` vs. Hop-BFS vs. Noise-Dijkstra + Hub Layout measurement probability histograms on `star_ghz_6q`. |

Because `results/` holds only static PNG figures and JSON files, a completed bundle can be hosted on Cloudflare Workers Static Assets (`wrangler.jsonc` with `assets.directory` set to `./results`). No live Worker is deployed for this repository by default.

## 7. Threats to Validity and Limitations

Four modeling and scope assumptions bound these results.

First, both the edge weight $w(e) = -\ln(1 - \epsilon_e)$ and the offline `AerSimulator` noise model assume independent local depolarizing gate errors and uncorrelated single-qubit readout assignment errors. Real superconducting hardware also suffers $T_1/T_2$ idle decoherence proportional to scheduled circuit duration, coherent over-rotation drift, and spectator ZZ crosstalk [8]. On chips with short $T_2$ coherence times, a long detour that cuts two-qubit gate error while extending idle duration can lose its net advantage.

Second, `route_circuit` routes two-qubit gates greedily in topological order with zero lookahead. On dense all-to-all circuits like `qft_6q`, Qiskit Preset L3 can achieve lower total `CZ` count and depth than greedy routing. `SabreSwap` looks ahead into upcoming layers, while `TwoQubitPeepholeOptimization` and `VF2PostLayout` compress and relocate the compiled circuit [3], [7]. Noise-Dijkstra trades global lookahead compression for local coupler-noise optimality and simple analytical interpretability.

Third, IBM backend calibration tables update periodically, so error rates can drift while a job waits in a public queue [5], [7]. Submitting Hop-BFS and Noise-Dijkstra inside a single batched `SamplerV2` job keeps relative drift small between the two circuits, though absolute hardware fidelity can still diverge from offline `FakeMarrakesh` estimates.

Fourth, extracting one 12-qubit heavy-hex ring isolates routing mechanics cleanly for 6-qubit workloads and exact statevector checks. It does not capture whole-chip 100-qubit-scale routing congestion across multiple adjacent rings.

## 8. Reproducibility and Artifact Availability

The repository contains the Python package, nine automated tests, Google Colab notebook, and Overleaf-ready IEEE LaTeX sources.

```text
heron-noise-aware-router/
├── pyproject.toml                   # Package metadata & pytest configuration
├── requirements.txt                 # Minimum dependencies (qiskit>=2.0, qiskit-ibm-runtime>=0.40)
├── paper/
│   ├── main.tex                     # Overleaf-ready IEEEtran conference manuscript
│   └── references.bib               # Verified 14-entry BibTeX bibliography
├── src/
│   ├── calibration.py               # Minimum-cycle 12q heavy-hex extractor, uniform control & IBM connector
│   ├── workloads.py                 # 6-qubit Star/GHZ, QFT (do_swaps=False), EfficientSU2 builders
│   ├── router.py                    # Hop-BFS vs. Noise-Dijkstra router, hub layout & Heron ISA translation
│   ├── benchmark.py                 # Baselines, StagedPM inspection, Aer harness, 156q ISA lift, SamplerV2
│   └── plots.py                     # 6x 300-DPI Matplotlib figure, circuit-diagram & histogram generator
├── tests/
│   └── test_router.py               # 9 automated legality, statevector, stage, ISA, and ablation tests
└── notebooks/
    └── heron_router_demo.ipynb      # End-to-end Google Colab reproduction notebook
```

### 8.1 Offline Verification and Local Benchmark

No IBM Quantum credentials or QPU credits are needed to verify all nine test invariants and run the full `FakeMarrakesh` benchmark suite.

```bash
git clone https://github.com/tejaswin-amara/heron-noise-aware-router.git
cd heron-noise-aware-router
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -v
python -m src.benchmark --shots 4096 --dry-run-hw --plots
```

### 8.2 Live IBM Quantum Hardware Execution (`SamplerV2`)

Set your IBM Cloud API key (and optional instance CRN) via environment variables, or rely on a saved `QiskitRuntimeService` profile. The CLI then submits one batched `SamplerV2` job comparing Hop-BFS and Noise-Dijkstra on the least busy operational `cz`-native Heron backend (or pass `--backend ibm_marrakesh`, `ibm_fez`, or `ibm_torino`).

```bash
export IBM_QUANTUM_TOKEN="your_ibm_cloud_api_key"
export IBM_QUANTUM_INSTANCE="your_ibm_cloud_crn"
python -m src.benchmark --live --run-hw --hw-workload star_ghz --shots 1024 --plots
```

Browser users can open [`notebooks/heron_router_demo.ipynb`](notebooks/heron_router_demo.ipynb) in Google Colab and store `IBM_QUANTUM_TOKEN` (and optional `IBM_QUANTUM_INSTANCE`) in Colab Secrets. To compile the formal IEEEtran PDF, upload `paper/main.tex` and `paper/references.bib` to Overleaf and build with `pdfLaTeX` and `BibTeX`.

## 9. Conclusion and Future Work

Replacing unweighted hop distance with calibration-weighted log-infidelity edge weights addresses the primary failure mode of naive SWAP routing on heterogeneous IBM Heron R2 couplers. Paired with `nx.minimum_cycle_basis` patch extraction, degree-safe hub placement, stage-by-stage `StagedPassManager` inspection, and strict 156-qubit `SamplerV2` ISA lifting, the codebase provides an auditable link between graph-theoretic routing objectives and real superconducting hardware calibration.

Four extensions follow directly from Section 7. First, edge log-infidelity weights can be combined with a SABRE-style lookahead decay term. Second, qubit-specific $T_1/T_2$ idle decoherence penalties can weight scheduled gate durations alongside two-qubit infidelity. Third, the native basis can extend to Heron fractional `rzz` gates inside hardware-validated $[0, \pi/2]$ angle bounds. Fourth, `SamplerV2` hardware runs can enable dynamical decoupling and readout error mitigation (TREX or M3).

## Acknowledgments

This work was completed for the 1M1B Foundation x IBM SkillsBuild Quantum Computing Virtual Internship (Intermediate Level, Extended Project 24: *Quantum Circuit Transpiler & Qubit Routing Optimizer*). It builds on open-source Qiskit 2.x, Qiskit Aer, Qiskit IBM Runtime, and NetworkX. AI coding and editing assistants assisted with architectural review, upstream API verification, test design, and prose editing. All mathematical derivations, code logic, citations, and verification checks were audited against upstream source repositories and automated tests.

## References

[1] J. Preskill, "Quantum Computing in the NISQ era and beyond," *Quantum*, vol. 2, p. 79, Aug. 2018. doi: [10.22331/q-2018-08-06-79](https://doi.org/10.22331/q-2018-08-06-79). (`arXiv:1801.00862`)

[2] M. Y. Siraichi, V. F. dos Santos, C. Collange, and F. M. Q. Pereira, "Qubit Allocation," in *Proc. 2018 IEEE/ACM Int. Symp. Code Generation and Optimization (CGO '18)*, Vienna, Austria, Feb. 2018, pp. 113-125. doi: [10.1145/3168822](https://doi.org/10.1145/3168822).

[3] G. Li, Y. Ding, and Y. Xie, "Tackling the Qubit Mapping Problem for NISQ-Era Quantum Devices," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 1001-1014. doi: [10.1145/3297858.3304023](https://doi.org/10.1145/3297858.3304023).

[4] P. Murali, J. M. Baker, A. Javadi-Abhari, F. T. Chong, and M. Martonosi, "Noise-Adaptive Compiler Mappings for Noisy Intermediate-Scale Quantum Computers," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 1015-1029. doi: [10.1145/3297858.3304075](https://doi.org/10.1145/3297858.3304075). (`arXiv:1901.11054`)

[5] S. S. Tannu and M. K. Qureshi, "Not All Qubits Are Created Equal: A Case for Variability-Aware Policies for NISQ-Era Quantum Computers," in *Proc. 24th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS '19)*, Providence, RI, USA, Apr. 2019, pp. 987-999. doi: [10.1145/3297858.3304007](https://doi.org/10.1145/3297858.3304007). (`arXiv:1805.10224`)

[6] C. Chamberland, G. Zhu, T. J. Yoder, J. B. Hertzberg, and A. W. Cross, "Topological and Subsystem Codes on Low-Degree Graphs with Flag Qubits," *Physical Review X*, vol. 10, no. 1, p. 011022, Jan. 2020. doi: [10.1103/PhysRevX.10.011022](https://doi.org/10.1103/PhysRevX.10.011022).

[7] P. D. Nation and M. Treinish, "Suppressing Quantum Circuit Errors Due to System Variability," *PRX Quantum*, vol. 4, no. 1, p. 010327, Mar. 2023. doi: [10.1103/PRXQuantum.4.010327](https://doi.org/10.1103/PRXQuantum.4.010327). (`arXiv:2209.15512`)

[8] D. C. McKay, I. Hincks, E. J. Pritchett, M. Carroll, L. C. G. Govia, and S. T. Merkel, "Benchmarking Quantum Processor Performance at Scale," *arXiv preprint*, Nov. 2023. doi: [10.48550/arXiv.2311.05933](https://doi.org/10.48550/arXiv.2311.05933). (`arXiv:2311.05933`)

[9] A. Javadi-Abhari, M. Treinish, K. Krsulich, C. J. Wood, J. Lishman, J. Gacon, S. Martiel, P. D. Nation, L. S. Bishop, A. W. Cross, B. R. Johnson, and J. M. Gambetta, "Quantum computing with Qiskit," *arXiv preprint*, May 2024. Available: [https://arxiv.org/abs/2405.08810](https://arxiv.org/abs/2405.08810).

[10] E. W. Dijkstra, "A note on two problems in connexion with graphs," *Numerische Mathematik*, vol. 1, pp. 269-271, Dec. 1959. doi: [10.1007/BF01386390](https://doi.org/10.1007/BF01386390).

[11] T. Kavitha, C. Liebchen, K. Mehlhorn, D. Michail, R. Rizzi, T. Ueckerdt, and K. A. Zweig, "Cycle bases in graphs: Characterization, algorithms, complexity, and applications," *Computer Science Review*, vol. 3, no. 4, pp. 199-243, Nov. 2009. doi: [10.1016/j.cosrev.2009.08.001](https://doi.org/10.1016/j.cosrev.2009.08.001).

[12] M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information: 10th Anniversary Edition*. Cambridge, UK: Cambridge University Press, 2010.

[13] S. Sarkar, "QBalance: A Reproducible Multi-Objective Workflow for Quantum Compilation, Noise Suppression, and Error-Mitigation Strategy Selection," *arXiv preprint*, May 2026. Available: [https://arxiv.org/abs/2605.02966](https://arxiv.org/abs/2605.02966) (also indexed at [Hugging Face Papers](https://huggingface.co/papers/2605.02966)).

[14] IBM Quantum, *Qiskit SDK (`Qiskit/qiskit`) and Qiskit IBM Runtime (`Qiskit/qiskit-ibm-runtime`) Source Documentation: Preset Pass Managers, Target ISA Model, FakeMarrakesh (156-qubit Heron R2), and SamplerV2 Validation*, 2026. Available: [https://github.com/Qiskit/qiskit](https://github.com/Qiskit/qiskit) and [https://github.com/Qiskit/qiskit-ibm-runtime](https://github.com/Qiskit/qiskit-ibm-runtime).

## Citation

```bibtex
@misc{amara2026heronrouter,
  author       = {Amara, Tejaswin},
  title        = {Calibration-Weighted Dijkstra SWAP Routing on IBM Heron R2 Heavy-Hex Processors},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/tejaswin-amara/heron-noise-aware-router}},
  note         = {1M1B Foundation x IBM SkillsBuild Quantum Computing Virtual Internship (Extended Project 24)}
}
```
