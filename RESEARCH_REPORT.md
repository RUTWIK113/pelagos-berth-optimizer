# Research Progress & Comparative Optimization Report
## Turning the Tide at Pelagos Autonomous Marine Terminal (Round 1 — Berth Reassignment Optimization)

**Objective:** Document the end-to-end research progression—from evaluating **20 optimization paradigms** across heuristics, metaheuristics, exact solvers, decomposition methods, and uncertainty/ML frameworks, to formulating, benchmarking, and stress-testing the final **Exact MILP (HiGHS)** production engine on **Dataset 101**.

---

## 1. Executive Summary & Research Progression

Our research progressed through **five structured phases**:

```mermaid
flowchart LR
    P1["Phase 1: Problem & Data Audit\n(9 CSVs, 9 Rules, Legacy Waivers)"] --> P2["Phase 2: 20-Model Landscape\n(Heuristics, Exact, Decomp, ML)"]
    P2 --> P3["Phase 3: Mathematical Formulation\n(0-1 MILP + Asymmetric Waiver Cuts)"]
    P3 --> P4["Phase 4: Empirical Benchmarking\n(MILP vs Greedy vs GA+LS on Dataset 101)"]
    P4 --> P5["Phase 5: Fail-Proof Validation\n(14 Edge/Scale Tests + Live UI)"]
```

### Key Research Milestones Achieved
1. **Resolved Critical Domain Nuances:** Identified and verified the exact semantics of **Legacy Waivers** (untouched pairs exempt from unary & $\Delta t$ conflict checks, while reassigned vessels face strict compliance even against untouched neighbours) and **`designated_corridors = NONE`** (unrestricted general-purpose berths, saving **9 extra minutes**: `73 min` vs `82 min`).
2. **Evaluated 20 Optimization Approaches:** Ranked every heuristic, metaheuristic, exact mathematical solver, network model, and ML/RL candidate against Pelagos's discrete, tightly constrained conflict structure.
3. **Implemented & Benchmarked Top Candidates:** Built clean, zero-dependency Python implementations of **Exact MILP (HiGHS)**, **Greedy (1-Move Best Improvement)**, and **Genetic Algorithm + Local Search**, validated by an **independent 9-rule verifier**.
4. **Proved Global Optimality on Dataset 101:** Reduced cumulative harbour transit time from **`114 min → 73 min`** (**`-41 min` / `-35.96%`**) using all $K = 4$ reassignments in **`~5 ms`**, resolving **3 of 4** baseline legacy waivers (`0.0%` optimality gap).
5. **Stress-Tested & Hardened:** Passed **14 / 14** automated edge-case and adversarial tests, including a **60-voyage × 72-berth** large-scale stress test.

---

## 2. The 20-Model Research Evaluation Landscape

Before committing to a production architecture, we systematically assessed **20 algorithmic families** across four criteria: **solution quality**, **optimality proof**, **constraint-handling elegance**, and **deployment self-containment**.

![20-Model Evaluation Landscape](research_docs/chart_1_model_landscape.png)

### Complete 20-Model Comparative Reference

| Rank | Model / Approach | Category | Proves Optimal? | Pelagos Fit | Verdict & Key Reason |
| :---: | --- | --- | :---: | :---: | --- |
| **1** | **Exact MILP (HiGHS)** | Exact | **Yes** | **98/100** | **Chosen Primary Engine.** Fixed departure times turn $\Delta t$ conflicts into static linear cuts; native SciPy/HiGHS execution; continuous Round-2 ready. |
| **2** | **CP-SAT (OR-Tools)** | Exact | **Yes** | **94/100** | Co-equal #1 exact engine if `ortools` is installed and variable start-times are added later; requires integer cost scaling. |
| **3** | **Hybrid (ALNS + Exact Repair)** | Hybrid | Conditional | **90/100** | Best scalability escalation if future shifts scale to 500+ voyages and exact full-model solve exceeds time limits. |
| **4** | **Constraint Programming (CP)** | Exact | Solver-dep. | **84/100** | Expressive logical modeling; superseded in practice by CP-SAT and MILP for pure binary assignment. |
| **5** | **Branch and Cut** | Exact Core | **Yes** | **82/100** | Core mathematical engine running automatically inside HiGHS MILP (cutting planes tighten LP bounds). |
| **6** | **Branch and Bound** | Exact Core | **Yes** | **78/100** | Foundational tree-pruning backbone behind MILP; no need to hand-roll when HiGHS provides it. |
| **7** | **LNS / ALNS** | Metaheuristic | No | **76/100** | Best standalone metaheuristic concept because destroy-and-repair moves interacting voyage clusters together. |
| **8** | **Greedy (1-Move Baseline)** | Heuristic | No | **70/100** | **Implemented (#2).** Fast reference baseline (`12.5 ms`), matches 73m on Dataset 101 only because `B12` starts idle; stalls on cycles. |
| **9** | **Tabu Search** | Metaheuristic | No | **68/100** | Strongest single-trajectory metaheuristic; tabu tenure prevents cycling between swaps, but cannot prove optimality. |
| **10** | **Genetic Algorithm + Local Search** | Metaheuristic | No | **64/100** | **Implemented (#3).** Population search + 1-opt/2-swap; heavy repair overhead caused it to stall at `81 min` (`294 ms`). |
| **11** | **Simulated Annealing** | Metaheuristic | No | **58/100** | Escapes local minima via cooling schedule $e^{-\Delta E/T}$, but sensitive to tuning and slow under strict feasibility checks. |
| **12** | **Hill Climbing** | Heuristic | No | **48/100** | Simple greedy neighborhood ascent/descent; trapped immediately when multi-step berth handovers are required. |
| **13** | **Column Generation** | Exact Decomp. | With B&P | **44/100** | Useful for multi-slot temporal berth schedules; unnecessary overhead when each berth hosts $\le 1$ voyage per tidal wave. |
| **14** | **Lagrangian Relaxation** | Relaxation | Bounds only | **42/100** | Relaxes conflict/capacity constraints via dual multipliers; generates lower bounds but struggles to recover feasible plans. |
| **15** | **Robust Optimization** | Uncertainty | Model-dep. | **40/100** | Valuable future layer when transit times vary within intervals $[\underline{t}, \overline{t}]$, not needed for deterministic Round 1 CSVs. |
| **16** | **Stochastic Programming** | Uncertainty | Model-dep. | **38/100** | Optimizes expected transit across weather/congestion scenarios; future operational extension. |
| **17** | **Ant Colony Optimization (ACO)** | Metaheuristic | No | **34/100** | Sequential pheromone construction struggles when early berth choices invalidate feasibility for later overlapping voyages. |
| **18** | **Minimum Cost Flow** | Network Exact | Subset only | **30/100** | Solves simple 1-to-1 assignment efficiently, but cannot express pairwise $\Delta t$ turning-basin conflict edges natively. |
| **19** | **Discrete PSO** | Metaheuristic | No | **26/100** | Continuous velocity equations map poorly to discrete berth IDs and hard exclusivity/conflict constraints. |
| **20** | **ML / Reinforcement Learning** | Learning | No | **22/100** | Cannot guarantee hard constraint feasibility; ML belongs upstream forecasting transit times as inputs to MILP. |

---

## 3. Deep Dive: Model Behavior on Pelagos

### Part A — Heuristic & Metaheuristic Insights
1. **Hill Climbing & Greedy (1-Move):** Evaluate single berth changes or 2-swaps and accept only strictly improving moves. While fast (`12.5 ms` on Dataset 101), they stall whenever unlocking a faster berth requires a **3- or 4-step directed chain** or temporary worsening move.
2. **Simulated Annealing (SA) & Tabu Search:** SA accepts worse moves probabilistically ($P = e^{-\Delta E/T}$), while Tabu Search uses short-term forbidden-move memory + aspiration criteria. Both escape shallow local traps better than Hill Climbing, yet still spend most runtime checking/repairing feasibility without proving optimality.
3. **Genetic Algorithm (GA) + Local Search:** Encodes full rosters as chromosomes. Because random crossover frequently violates berth exclusivity, mandatory occupancy, locks, and $K$-budget, repair operators dominate runtime (`294.3 ms`), and Dataset 101's 4-step cascade remained elusive (`81 min` vs `73 min` optimal).
4. **PSO & ACO:** Standard PSO is continuous and ACO constructs paths sequentially; neither handles tightly coupled pairwise turning-basin conflicts naturally.
5. **LNS / ALNS:** Removes a cluster of overlapping/conflicting voyages and re-optimizes them jointly—the strongest metaheuristic paradigm when paired with an exact MILP/CP-SAT repair operator.

### Part B — Exact Optimization & Why MILP Wins
Because scheduled departure times (`depart_min_from_00`) are fixed inputs rather than continuous decision variables, Pelagos reduces cleanly to a **0-1 Binary Integer Linear Program (BILP)**:

- **Variables:** $x_{v,b} \in \{0,1\}$ (1 if voyage $v$ uses berth $b$).
- **Objective:** $\min \sum_{v \in V} \sum_{b \in B} T(v,b)\, x_{v,b}$.
- **Exact Constraints & Legacy Waiver Encoding:**
  - **Assignment & Exclusivity:** $\sum_b x_{v,b} = 1$, and $\sum_v x_{v,b} \le 1$ (relaxed cleanly if a messy baseline double-booked untouched voyages).
  - **Mandatory Occupancy & Locks:** $\sum_v x_{v,b} \ge 1$ for flagship berths; $x_{v, b^*} = 1$ for Harbour Master locks.
  - **Budget ($K$):** $\sum_{v} (1 - x_{v, b_0(v)}) \le K \iff \sum_v x_{v, b_0(v)} \ge |V| - K$.
  - **Unary Legacy Waivers (Variable Pruning):** Fix $x_{v,b} = 0$ for any $b \ne b_0(v)$ violating `vessel_class`, `transit_time != -1`, or `designated_corridors`, while keeping $x_{v, b_0(v)}$ free.
  - **Pairwise $\Delta t$ Conflict Cuts:** For every pair $(u,v)$ with $|t_u - t_v| < \Delta t$ and conflicting berths $(b_1, b_2)$, emit $x_{u,b_1} + x_{v,b_2} \le 1$ **unless** $b_1 = b_0(u)$ and $b_2 = b_0(v)$ (untouched baseline waiver).

---

## 4. Empirical Results on Dataset 101

### Benchmark Comparison (Baseline = `114 min`)

![Dataset 101 Empirical Benchmark](research_docs/chart_2_empirical_benchmark.png)

| Priority | Algorithm | Status | Feasibility | Transit Time | Savings | Moves Used | Optimality Gap | Runtime |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Exact MILP (HiGHS)** | `OPTIMAL` | **PASS (9/9)** | **73 min** | **-41 min (-35.96%)** | 4 / 4 | **0.0%** | **5.00 ms** |
| **#2** | **Greedy (1-Move)** | `FEASIBLE` | **PASS (9/9)** | **73 min** | **-41 min (-35.96%)** | 4 / 4 | Unproven | 12.54 ms |
| **#3** | **GA + Local Search** | `FEASIBLE` | **PASS (9/9)** | 81 min | -33 min (-28.95%) | 2 / 4 | +10.96% | 294.30 ms |

### How the 4-Move Cascade Unlocks the Optimum

![4-Move Cascade Architecture](research_docs/chart_4_cascade_architecture.png)

1. **`V101_04` (`VALENCIA`, `MED`):** Moves `B03 → B12` (`24m → 8m`, **-16m**) — fixes `MED` corridor mismatch at `B03`, clears the `10m` baseline conflict with `V101_03` (`B02`), and vacates `B03`.
2. **`V101_02` (`BERGEN`, `NORDIC`):** Moves `B11 → B03` (`24m → 8m`, **-16m**) — occupies newly freed `B03` (`NORDIC|ATLANTIC`) and vacates `B11`.
3. **`V101_06` (`HALIFAX`, `ATLANTIC`, `ULCV`):** Moves `B06 → B11` (`15m → 7m`, **-8m**) — fixes `BALTIC|IBERIAN` mismatch at `B06`, moves onto newly freed general-purpose `B11`, and vacates `B06`.
4. **`V101_07` (`LISBON`, `IBERIAN`):** Moves `B07 → B06` (`8m → 7m`, **-1m**) — aligns `IBERIAN` cargo onto newly freed `B06` (`BALTIC|IBERIAN`).

---

## 5. Sensitivity Analysis & Scalability Findings

![Budget Sensitivity and Per-Voyage Transit](research_docs/chart_3_k_sensitivity_and_voyages.png)

### Key Analytical Takeaways from the $K = 0 \dots 6$ Sweep
- **High marginal ROI on early moves:** Just $K = 2$ captures `80.5%` of total possible savings (`114m → 81m`, `-33m`).
- **Diminishing returns at $K = 3, 4$:** $K = 3$ drops to `74m` (`-7m`), and $K = 4$ reaches the global transit minimum of **`73m`** (`-1m`).
- **Zero-cost legacy waiver cleanup at $K = 5$:** At $K = 5$, total transit time stays at `73m`, while the 5th move resolves the final baseline turning-basin waiver (`V101_09 / V101_10` at `7m` gap), reducing active legacy waivers from **`1 → 0`**!
- **Corridor Rule Sensitivity:** Under Option A (`NONE` = general-purpose berth per `PS.pdf` Page 4), optimal transit is **`73 min`**; under Option B (`NONE` = uncertified pier), optimal transit rises to **`82 min`** (a `+9 min` penalty because 5 of 12 berths become unusable for 9 of 10 voyages).
- **Large-Scale Stress Test:** On a synthetic **60-voyage × 72-berth** terminal ($K = 15$, locks, mandatory berths), sparse `solve_milp` converged to `OPTIMAL` and passed all 9 verification rules in under 1 second.

---

## 6. Verification & Round 2 Readiness

- **Test Coverage:** `14 / 14` automated tests pass (`tests/test_pelagos.py`), verifying all 9 rule-violation detectors, `K` and $\Delta t$ sweeps, corridor modes, double-booked baseline legacy waivers, empty mandatory berth repair, impossible-voyage fail-safes, and API validation.
- **Round 2 Extensibility:** Dataset 101 includes `101_berth_transfer_links.csv` and `101_transfer_houses.csv` (conveyor distances & UPH consumption rates). Because Exact MILP handles continuous linear coefficients natively, Round-2 multi-KPI objectives (energy/conveyor work, fuel burn, payload-weighted delays) can be added directly into the existing linear objective without changing the solver architecture.
