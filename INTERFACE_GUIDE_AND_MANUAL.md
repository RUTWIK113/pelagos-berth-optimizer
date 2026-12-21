# Pelagos Berth Reassignment Console — Evaluator Guide & Interpretation Manual

**URL:** `http://127.0.0.1:8765/` &nbsp;|&nbsp; **Launcher:** `launch_ui.bat` or `python app.py`

---

## 1. Quick Start (Evaluator-First Layout)

1. **Launch:** Double-click `launch_ui.bat` (or run `python app.py` in `fedex case 2026`).
2. **Immediate Results on Load:** Opening `http://127.0.0.1:8765/` automatically runs the 6-stage pipeline on **Dataset 101** (`K = 4`, `Δt = 15 min`, Exact MILP).
3. **Top Command Bar & Case Summary:**
   - **Primary Actions:** `Run & Verify Optimal`, `Download Submission CSV`, `Download Report (.txt)`.
   - **Case Specification Strip:** Shows active rules (`DATASET: 101`, `BUDGET: K = 4`, `CONFLICT WINDOW: Δt = 15 min`, `ENGINE: Exact MILP (HiGHS)`). Advanced controls stay hidden behind **`Adjust Rules / Parameters`** unless you want to test custom rules.
   - **4 Core KPI Cards:** `Feasibility & Rule Check` (`PASS (VALID)`), `Total Harbour Transit` (`114m → 73m`), `Cumulative Savings` (`-41 min / -35.96%`), and `Berth Reassignments` (`4 / 4`).
   - **Compact 6-Stage Pipeline:** Shows live status icons (spinner → checked green circle) with an optional **`Show Runtime Logs`** toggle.

---

## 2. How to Interpret Visual Indicators

| Icon / Color | Meaning | Interpretation |
| --- | --- | --- |
| **Checked Green Circle (`✓`)** | `PASS / COMPLETED` | Stage finished cleanly or operational rule satisfied (`9/9 PASS`). |
| **Spinning Blue Ring** | `RUNNING` | Python solver or verifier is actively executing. |
| **Red `✕` Circle / Border** | `FAIL / VIOLATION` | Rule violation detected (e.g., lock breach, budget $> K$, or $\Delta t$ conflict). |
| **Amber Frame (`MANDATORY`)** | `LOCKED / WAIVED` | Immovable Harbour Master lock, mandatory flagship berth (`B01, B05, B09`), or waived untouched pair. |
| **Ocean Blue Box** | `REASSIGNED` | Voyage moved from its baseline berth to save harbour transit minutes. |
| **Slate Grey Box** | `UNCHANGED` | Voyage kept in its baseline berth (`V101_03`, `V101_08`, `V101_10`). |
| **Dashed Red Line (`---`)** | `CONFLICT PAIR` | Adjacent berths sharing a turning basin (`conflicting_berths`). |

---

## 3. Guide to the 3 Workspace Tabs

### Tab 1 — `1. Round 1 Solution & Harbour Map` *(Everything Needed to Grade Round 1)*
1. **Round 1 Final Deliverable — Revised Berthing Roster:** Displays every voyage's Original Berth, Revised Berth, Reassigned flag, Transit Before, Transit After, Savings, and the `TOTAL` summary footer row (`114 min → 73 min`, `4 / 4` reassignments, `-41 min`), plus CSV/TXT download buttons and the CLI command (`python main.py`).
2. **Why These Reassignments Work (4-Step Cascade):** Plain-English explanation of `V101_04 → V101_02 → V101_06 → V101_07` (how each move fixes corridor/conflict issues and unlocks the next berth).
3. **Illustrative Harbour Waterfront Map:** Visualizes all 3 piers (`B01–B12`) and deep-water channel totals (`Revised Roster` vs `Baseline Roster` toggle). Clicking any berth jumps straight to its 12-berth eligibility breakdown in Tab 2.

### Tab 2 — `2. Rule Audit & What-If Verifier` *(Verify & Stress-Test Constraints)*
1. **What-If Roster Tester:** Change any voyage's **Revised Berth** dropdown to test breaking a lock, budget, vessel class, corridor, or turning-basin conflict. Click **`Reset to Optimal`** anytime to restore `73 min`.
2. **Independent 9-Rule Compliance Audit + Legacy Waivers:** Audits all 9 rules from `PS.pdf` independently of the solver and compares baseline exceptions (`3 RESOLVED`, `1 RETAINED`: untouched `V101_09`/`V101_10` at `7m` gap).
3. **Outbound Departure Timeline & $\Delta t$ Arcs:** Shows `RESOLVED (10m)` green arcs, `WAIVED (7m)` amber arcs, and `CONFLICT` red arcs.
4. **Voyage Berth Eligibility Inspector:** Shows exact transit time and why each of the 12 berths is `ACTIVE BERTH`, `ELIGIBLE`, or blocked.

### Tab 3 — `3. 10-Model Simulation & Port Data` *(Compare Models & Raw Matrices)*
1. **10-Model Simulation Controls:** Simplified to 3 core variables (`Budget K`, `Conflict Window Δt`, `Weather Uncertainty ±%`), with optional hyperparameters tucked behind **`Solver Tuning`**.
2. **Select Models (`0–100` Fit Scores & Tags):** Choose any subset of the 10 curated models (`Exact MILP 98`, `CP-SAT 94`, `Hybrid ALNS 90`, `LNS/ALNS 76`, `Greedy 70`, `Tabu Search 68`, `GA+LS 64`, `Simulated Annealing 58`, `Hill Climbing 48`, `Robust Optimization 40`) and click **`Simulate All 10`**.
3. **Comparison Chart & Leaderboard:** Colored left bar = deterministic transit (`BLUE` Optimal, `GREEN` Feasible, `RED` Fail); grey right bar = Monte Carlo simulated mean under `Weather Uncertainty ±%`. Click **`Inspect`** on any row to load that model's roster onto Tab 1.
4. **Reference Tables:** Full 12-Berth Directory and 12×3 Berth-to-Channel Transit Matrix.
