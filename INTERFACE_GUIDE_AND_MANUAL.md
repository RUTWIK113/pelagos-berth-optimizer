# Pelagos Berth Reassignment Console — Evaluator User Manual

- **Live Hosted Interface:** https://pelagos-berth-optimizer.onrender.com/
- **GitHub Repository:** https://github.com/RUTWIK113/pelagos-berth-optimizer
- **Local Launcher (Optional):** `launch_ui.bat` or `python app.py` (`http://127.0.0.1:8765/`)

> **Note on First Load (Hosted Free Tier):** If the live link has been idle for ~15 minutes, the server wakes up automatically on the first visit (~30–50 seconds). Once awake, all optimization, rule checking, and simulations stream in real time.

---

## 1. Quick Start: What Happens When You Open the Interface

1. **Automatic Live Optimization:** As soon as you open https://pelagos-berth-optimizer.onrender.com/, the backend streams a 6-stage pipeline (`Load CSVs` → `Baseline Audit` → `Greedy` → `GA + LS` → `Exact MILP` → `9-Rule Check`) on **Dataset 101** (`10 voyages`, `12 berths`, `K = 4`, `Δt = 15 min`).
2. **Wait for All 6 Checked Green Circles (`✓`):** Within a second, all 6 stages turn green, **STATUS** shows **`VERIFIED`**, and the 4 KPI cards display:
   - **Feasibility & Rule Check:** `PASS (VALID)` — `9 of 9 operational rules satisfied`
   - **Total Harbour Transit:** `114m → 73m` (`Before: 114 min | After: 73 min`)
   - **Cumulative Savings:** `-41 min` (`35.96% harbour transit reduction`)
   - **Berth Reassignments:** `4 / 4` (`Compliant with shift budget K`)
3. **Top Command Bar Buttons:**
   - **`Run & Verify Optimal`** — Re-runs the full 6-stage Exact MILP + 9-Rule Verification pipeline.
   - **`Download Submission CSV`** — Downloads `101_revised_berthing_roster.csv`.
   - **`Download Report (.txt)`** — Downloads `101_round1_submission_report.txt`.
4. **Optional Drawers (Hidden by Default for Clean Evaluation):**
   - Click **`Adjust Rules / Parameters`** to switch Solver View (`Exact MILP`, `Greedy`, `GA + LS`), edit `Budget K`, `Conflict Window Δt`, `NONE Berth Corridor Rule` (`Option A` vs `Option B`), or `Separation Boundary` (`< Δt` vs `<= Δt`), then click **`Apply & Re-Run`**.
   - Click **`Show Runtime Logs`** to inspect timestamped `[INFO]` / `[OK]` / `[ERR]` backend execution logs.

---

## 2. How to Read Colors, Status Icons & Map Symbols

| Visual Cue | Meaning | How to Interpret |
| --- | --- | --- |
| **Checked Green Circle (`✓`)** | `PASS / COMPLETED` | Pipeline stage succeeded or operational rule passed (`9/9 PASS`). |
| **Spinning Blue Ring** | `RUNNING` | Python backend is actively solving or auditing. |
| **Red `✕` Circle / Red Border** | `FAIL / VIOLATION` | Hard constraint failure (lock breach, budget $> K$, barred `-1` route, or $\Delta t$ conflict). |
| **Amber Frame (`MANDATORY`)** | `LOCKED / WAIVED` | Immovable Harbour Master lock (`V101_01`, `V101_05`, `V101_09`), mandatory flagship berth (`B01`, `B05`, `B09`), or waived untouched baseline conflict. |
| **Ocean Blue Box (`YES`)** | `REASSIGNED` | Voyage moved from its baseline berth (`V101_02`, `V101_04`, `V101_06`, `V101_07`). |
| **Slate Grey Box (`NO`)** | `UNCHANGED` | Voyage retained in its baseline berth (`V101_03`, `V101_08`, `V101_10`). |
| **Dashed Red Line (`---`)** | `CONFLICT PAIR` | Adjacent berths sharing a turning basin (`conflicting_berths`). |

---

## 3. Step-by-Step Guide to the 3 Workspace Tabs

### Tab 1 — `1. Round 1 Solution & Harbour Map` *(Default Grading View)*
Everything needed to evaluate Round 1 is immediately visible here:
1. **Round 1 Final Deliverable — Revised Berthing Roster:**
   - Shows all 10 voyages with `Route & Hull`, `Class`, `Channel`, `Original Berth`, `Revised Berth`, `Reassigned?`, `Transit Before`, `Transit After`, `Savings`, and the **`TOTAL / ROUND 1 SUMMARY`** footer row (`4 / 4 Reassignments`, `114 min → 73 min`, `-41 min / 35.96%`).
   - Use **`Download Roster (.csv)`** or **`Download Report (.txt)`** to save deliverables locally.
2. **Why These Reassignments Work (4-Step Cascade):**
   - Plain-English cards explaining how `V101_04 (B03→B12)` → `V101_02 (B11→B03)` → `V101_06 (B06→B11)` → `V101_07 (B07→B06)` forms an interlocking 4-move handover chain that resolves corridor mismatches and turning-basin conflicts.
3. **Illustrative Harbour Waterfront Map:**
   - Visualizes all 3 piers (`NORTH_PIER`, `CENTRAL_PIER`, `SOUTH_PIER`), 12 berths (`B01–B12`), and live channel transit totals (`CH_NORTH`, `CH_EAST`, `CH_SOUTH`).
   - Toggle **`Revised Roster`** vs **`Baseline Roster`** to compare placements visually, or **click any berth** to jump straight to its 12-berth eligibility breakdown in Tab 2.

### Tab 2 — `2. Rule Audit & What-If Verifier` *(Verify & Test Edge Cases)*
1. **What-If Roster Tester:**
   - Change any voyage's **Revised Berth** dropdown (each option shows resulting transit time or `BARRED`). Every edit automatically triggers the independent verifier (`/api/verify`).
   - *Try it:* Change `V101_01` from `B01` to `B04` to watch the verifier flag 5 simultaneous violations (`Budget > 4`, `Harbour Master Lock`, `Berth Exclusivity`, `Mandatory Occupancy`, and `Turning-Basin Conflict`).
   - Click **`Reset to Optimal`** to restore the `73 min` optimal roster.
2. **Independent 9-Rule Compliance Audit & Baseline Legacy Waivers:**
   - Lists all 9 rules (`Completeness`, `Budget K`, `Harbour Master Locks`, `Berth Exclusivity`, `Mandatory Occupancy`, `Channel Clearance != -1`, `Vessel Class`, `Trade Corridor`, `Turning-Basin Safety Δt`).
   - Compares all 4 baseline exceptions: **3 are `RESOLVED`** by optimization, and **1 is `RETAINED`** safely under legacy waiver (`V101_09` at `B09` and `V101_10` at `B10`, `7m < 15m`, both untouched).
3. **Outbound Departure Timeline & $\Delta t$ Turning-Basin Arcs:**
   - Shows scheduled cast-off times with $\pm \Delta t$ envelopes and overlap arcs: **`RESOLVED (10m)`** (green), **`WAIVED (7m)`** (amber), or **`CONFLICT`** (red).
4. **Voyage Berth Eligibility Inspector (All 12 Berths Explained):**
   - Select any voyage to inspect all 12 berths (`ACTIVE BERTH`, `ELIGIBLE (+/- min)`, or exact blocking reason).

### Tab 3 — `3. 10-Model Simulation & Port Data` *(Benchmark & Sensitivity)*
1. **Simulation Controls:**
   - Adjust **`Budget (K Moves)`**, **`Conflict Window (Δt min)`**, and **`Weather Uncertainty (±%)`** (`0%–50%` cross-current delay variance on non-primary channels). Click **`Solver Tuning`** for optional hyperparameters (`Random Seed`, `Iterations`, `GA Pop Size`, `SA Temp T0`, `Tabu Tenure`).
2. **Select Models (`0–100` Fit Scores & Tags) & Run:**
   - Top 3 models appear first in priority order:
     1. **`Exact MILP (HiGHS / B&C)`** (`98/100` · `EXACT` · `OPT-PROOF` · `PRIMARY`)
     2. **`CP-SAT (Constraint-Guided Exact)`** (`94/100` · `EXACT` · `OPT-PROOF` · `LOGIC`)
     3. **`Hybrid (ALNS + Exact MILP Repair)`** (`90/100` · `HYBRID` · `EXACT-REPAIR` · `SCALABLE`)
     followed by `LNS / ALNS (76)`, `Greedy (70)`, `Tabu Search (68)`, `GA + Local Search (64)`, `Simulated Annealing (58)`, `Hill Climbing (48)`, and `Robust Optimization (40)`.
   - Click presets (**All 10**, **Top 5**, **Exact**, **Heuristics**, **Robust**, **Clear**) and hit **`Simulate All 10`** (or **`Simulate Selected`**).
3. **Read the Comparison Chart & Leaderboard:**
   - Left bar = deterministic transit (`BLUE` Optimal, `GREEN` Feasible, `RED` Fail); right grey bar = Monte Carlo mean across 40 uncertainty trials (`Sim Mean / Worst` in the table).
   - Click **`Inspect`** on any row to load that model's roster onto Tab 1.
4. **Reference Port Data:** Full **12-Berth Directory** and **12×3 Berth-to-Channel Transit Matrix** at the bottom.
