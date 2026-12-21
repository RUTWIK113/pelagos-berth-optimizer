# Pelagos Autonomous Marine Terminal — Berth Reassignment Optimization Console
## Complete User, Dispatcher & Engineering Operations Manual

---

## 1. System Overview

This system solves **Round 1 — Berth Reassignment Optimization** (*Turning the Tide at Pelagos Autonomous Marine Terminal*). Given a shift manifest of outbound voyages, mooring berths, hull classifications, deep-water channel transit times, Harbour Master locks, and a manual **Baseline Berthing Roster**, the optimizer prescribes up to $K$ feasible berth reassignments that minimize **cumulative harbour transit time** while strictly enforcing all operational, safety, and legacy-waiver rules.

### Repository Layout
```text
fedex case 2026/
├── app.py                        # Local web server & SSE streaming API (http://127.0.0.1:8765)
├── main.py                       # Self-contained CLI runner & Round 1 deliverable exporter
├── launch_ui.bat                 # Windows one-click launcher for the Web Console
├── pelagos_optimizer/
│   ├── __init__.py               # Package exports
│   ├── models.py                 # Typed dataclasses (Dataset, Berth, Voyage, VerificationReport, SolverResult)
│   ├── data_loader.py            # CSV ingestion, schema normalization, conflict symmetrization
│   ├── rules.py                  # Shared unary, corridor, and legacy-waiver conflict predicates
│   ├── solvers.py                # Exact MILP (HiGHS), Greedy (1-Move), and GA + Local Search
│   └── verifier.py               # Independent 9-rule compliance & baseline audit engine
├── static/
│   └── index.html                # Interactive Light-Theme Run & Check Web Console
├── dataset_101/                  # Dataset 101 telemetry CSV files (9 tables)
├── outputs/                      # Generated Round 1 submission CSV & JSON benchmark report
└── tests/
    └── test_pelagos.py           # Automated unit & rule-violation test suite (8 tests)
```

---

## 2. Quick Start

### Prerequisites
- **Python 3.10+** (verified on Python 3.12.6)
- Standard scientific Python packages: `scipy`, `numpy`, `pandas` (no `ortools`, `pulp`, or external C++ solver binaries required; `scipy.optimize.milp` embeds the HiGHS MILP engine natively).

### Option A — Launch the Interactive Web Console (Recommended)
- **Windows:** Double-click `launch_ui.bat`.
- **Terminal / PowerShell:**
  ```powershell
  cd "c:\Users\HP\Desktop\fedex case 2026"
  python app.py
  ```
  This starts the local server at `http://127.0.0.1:8765/` and opens it in your default browser.
  - Use `--no-browser` if you want to start the server without opening a new tab.
  - Use `--port 9000` to bind a different port.

### Option B — Run the Command-Line Pipeline (Headless / Submission Run)
```powershell
cd "c:\Users\HP\Desktop\fedex case 2026"
python main.py
```
This prints the Baseline Audit, Algorithm Benchmark (`Greedy`, `GA + Local Search`, `Exact MILP`), and the Optimal Revised Berthing Roster, and writes:
- `outputs/101_revised_berthing_roster.csv`
- `outputs/101_benchmark_summary.json`

### Option C — Run the Automated Verification Tests
```powershell
cd "c:\Users\HP\Desktop\fedex case 2026"
python -m unittest discover -s tests -v
```

---

## 3. Input Data Specification

The loader (`pelagos_optimizer/data_loader.py`) automatically detects the numeric dataset prefix (e.g., `101_`) from `<id>_shift_parameters.csv`.

### Required Round 1 Telemetry Files
| File Pattern | Key Columns | Role in Optimization |
|---|---|---|
| `<id>_shift_parameters.csv` | `parameter_name`, `parameter_value` | Defines `reassignment_budget_K` (default `4`) and `conflict_window_delta_t` (default `15` min). |
| `<id>_hull_registry.csv` | `hull_id`, `vessel_class` | Maps each physical hull to `FEEDER`, `PANAMAX`, `NEOPANAMAX`, or `ULCV`. |
| `<id>_berths.csv` | `berth_id`, `pier_sector`, `conflicting_berths`, `allowed_vessel_classes`, `primary_channel`, `designated_corridors`, `mandatory_occupancy` | Defines pier layout, turning-basin conflict neighbors, certified hull classes, corridor certifications, and flagship `mandatory_occupancy` (`1` or `0`). |
| `<id>_channel_transit_times.csv` | `berth_id`, `channel_id`, `transit_time_min` | Harbour escort transit duration from each berth to each channel (`-1` means strictly prohibited). |
| `<id>_voyages.csv` | `voyage_id`, `origin_port`, `destination_port`, `trade_corridor`, `hull_id`, `assigned_channel`, `scheduled_departure`, `depart_min_from_00`, `cargo_units` | Outbound dispatch wave manifest. |
| `<id>_baseline_berthing_roster.csv` | `voyage_id`, `baseline_berth_id` | Manual pre-shift berth assignment compiled by watch planners. |
| `<id>_harbour_master_locks.csv` | `voyage_id`, `locked_berth_id`, `lock_reason` | Immovable directives locking specific voyages to mandatory berths. |

### Optional Round 2 Telemetry Files (Informational Preview)
| File Pattern | Key Columns | Role |
|---|---|---|
| `<id>_berth_transfer_links.csv` | `berth_id`, `transfer_house_id`, `conveyor_distance_m` | Subterranean conveyor distance between berths and quay transfer houses. |
| `<id>_transfer_houses.csv` | `transfer_house_id`, `pier_zone`, `consumption_rate_uph` | Transfer house throughput rates (units/hour). |

### Special Value Conventions
- **Pipe delimiter (`|`):** Multi-value cells (e.g., `FEEDER|PANAMAX|NEOPANAMAX` or `B02|B04`).
- **`NONE`:** In `conflicting_berths` or voyage `trade_corridor`, indicates an empty/unregulated set. In `designated_corridors`, `NONE` indicates a general-purpose berth (configurable via Option A vs. Option B in the UI/CLI).
- **`-1` transit time:** Strictly prohibited berth-to-channel routing; never permitted for any voyage.

---

## 4. Operational Rules & Legacy Waiver Logic

Every candidate roster—whether produced by a solver or edited manually—is checked by the **independent 9-rule verifier** (`pelagos_optimizer/verifier.py`):

1. **Roster Completeness:** Every voyage in the manifest must map to a valid berth.
2. **Reassignment Budget ($K$):** At most $K$ voyages may differ from `baseline_berth_id`.
3. **Harbour Master Locks:** Locked voyages (`V101_01 → B01`, `V101_05 → B05`, `V101_09 → B09`) cannot move.
4. **Berth Exclusivity:** No berth may host more than 1 vessel during the tidal cycle.
5. **Mandatory Berth Occupancy:** Every berth with `mandatory_occupancy = 1` (`B01`, `B05`, `B09`) must have an outbound voyage assigned.
6. **Channel Routing Clearance:** `transit_time_min` from the assigned berth to the voyage's `assigned_channel` must never be `-1`.
7. **Vessel Class Compatibility:** Reassigned voyages must match `allowed_vessel_classes`. *(Untouched baseline placements are eligible for a legacy waiver.)*
8. **Trade Corridor Eligibility:** Reassigned voyages bound for a regulated trade zone cannot dock at berths certified only for other corridors. *(Untouched baseline placements are eligible for a legacy waiver.)*
9. **Turning-Basin Safety ($\Delta t$):** If two voyages depart within $\Delta t$ minutes ($|t_u - t_v| < \Delta t$), they cannot occupy mutually conflicting berths—**unless both voyages remain untouched in their baseline berths** (in which case the **Legacy Waiver** applies). If *either* voyage is reassigned, it must avoid conflicting with both reassigned and untouched voyages.

### Dataset 101 Optimal Result Summary
- **Baseline:** `114 min` total transit time (`4` active baseline legacy waivers).
- **Exact MILP Optimal:** `73 min` total transit time (`0.0%` optimality gap), saving **`41 min` (`35.96%`)** using all $K = 4$ moves:
  1. **`V101_04` (`VALENCIA`, `MED`):** `B03 → B12` (`24m → 8m`, saves `16m`) — fixes `MED` corridor mismatch at `B03`, clears the `10m` baseline conflict with `V101_03` (`B02`), and vacates `B03`.
  2. **`V101_02` (`BERGEN`, `NORDIC`):** `B11 → B03` (`24m → 8m`, saves `16m`) — moves into newly vacated `B03` (`NORDIC|ATLANTIC`) and vacates `B11`.
  3. **`V101_06` (`HALIFAX`, `ATLANTIC`, `ULCV`):** `B06 → B11` (`15m → 7m`, saves `8m`) — fixes `BALTIC|IBERIAN` corridor mismatch at `B06`, moves onto newly vacated general-purpose `B11`, and vacates `B06`.
  4. **`V101_07` (`LISBON`, `IBERIAN`):** `B07 → B06` (`8m → 7m`, saves `1m`) — moves onto newly vacated `B06` (`BALTIC|IBERIAN`).
- **Legacy Waivers Resolved:** `3 of 4` baseline waivers are automatically eliminated; only the untouched pair `V101_09 (B09, 02:45)` & `V101_10 (B10, 02:52)` (`7m < 15m`) remains safely under legacy waiver.

---

## 5. Web Console Detailed Guide (`http://127.0.0.1:8765/`)

### A. Sticky Top Command Bar
| Button | Action |
|---|---|
| **Run Pipeline** | Streams a live 6-stage backend run (`/api/run_stream`) using the current shift parameters and updates all charts, tables, and logs. |
| **Check Active Roster** | Runs `verify_roster` (`/api/verify`) against whatever roster is currently in the editor—used to validate manual what-if edits. |
| **Reset to Optimal** | Restores the Exact MILP solution (`73 min` on Dataset 101), clears any manual edits, and re-marks verification as `PASS`. |
| **Export Revised CSV** | Downloads `<dataset_id>_revised_berthing_roster.csv` directly from the browser reflecting the active roster. |

### B. Shift Parameters & Governance Rules
- **Active Solver View:** Switch which solver's assignments are displayed across the map, timeline, and editor (`Exact MILP (HiGHS Optimal)`, `Greedy (1-Move Heuristic)`, or `GA + Local Search`).
- **Budget (K Moves):** Override the maximum allowed reassignments (e.g., test $K = 1, 2, 3, 4, 6$ and click **Run All Solvers** to observe sensitivity).
- **Conflict Window ($\Delta t$):** Override the turning-basin overlap threshold in minutes (default `15`).
- **NONE Berth Corridor Rule:**
  - `Option A: General-Purpose` *(default, matches Page 4 of `PS.pdf`)* — berths with `designated_corridors = NONE` accept any corridor, while specialized berths accept only their listed corridors.
  - `Option B: Uncertified (Strict)` — berths with `NONE` only accept unregulated (`NONE`) voyages.
- **Separation Boundary:** Choose `Strict < Δt` (per `PS.pdf`: *"separated by less than a critical safety threshold of Δt"*) or `Inclusive <= Δt` for sensitivity checks.

### C. Live Execution Pipeline & Runtime Logs
Displays the 6 sequential execution stages in real time via Server-Sent Events (SSE):
1. **Load Telemetry CSVs**
2. **Baseline & Waiver Audit**
3. **Greedy Heuristic**
4. **GA + Local Search**
5. **Exact MILP (HiGHS)**
6. **Independent 9-Rule Check**

**Status Icons:**
- **Hollow grey circle:** Pending / Queued
- **Animated blue spinner:** Currently executing on the Python backend
- **Checked green circle:** Completed successfully (or rule `PASS`)
- **Red `✕` circle:** Failed / Rule violation detected

The adjacent **Runtime Log Console** records timestamped `[INFO]`, `[OK]`, and `[ERR]` messages for every backend run, dropdown edit, check, and export. Click **Hide Details / Show Pipeline & Logs** to collapse or expand this panel anytime.

### D. KPI Summary Strip
- **Compliance Verdict:** Overall `PASS (VALID)` or `FAIL (INVALID)` plus count of rules passed (`9 of 9`).
- **Total Harbour Transit:** Cumulative transit minutes vs. Baseline (`73 min` vs. `114 min`).
- **Net Time Reduction:** Absolute and percentage savings (`-41 min`, `35.96%`).
- **Budget Utilization:** Moves used vs. limit (`4 / 4`).
- **Legacy Waivers:** Active retained waivers and how many baseline waivers were resolved (`1 active`, `3 of 4 baseline waivers resolved`).

### E. Navigating the 4 Workspace Tabs

#### Tab 1 — Executive Overview & Harbour Map
1. **Why These Reassignments Work:** Plain-English cards (`MOVE 1`..`MOVE 4`) explaining origin/destination port, hull ID, vessel class, cargo volume, transit savings, and the exact operational reasons (corridor fix, conflict clearance, berth handover). Clicking any card selects that voyage in the Eligibility Inspector below.
2. **Illustrative Harbour Waterfront & Berth Assignment Map:**
   - Displays all 3 piers (`NORTH_PIER`, `CENTRAL_PIER`, `SOUTH_PIER`), all 12 berths (`B01–B12`), mandatory flagship frames (amber border + `MANDATORY` badge), adjacent turning-basin conflict links (dashed red lines), and live channel totals on the right (`CH_NORTH`, `CH_EAST`, `CH_SOUTH`).
   - Toggle views using **Revised + Move Links**, **Baseline Roster**, or **Revised Only**.
   - **Click any berth/vessel** in the diagram to inspect its compatibility in Section 3 below.
3. **Voyage Berth Eligibility Inspector:**
   - Displays full metadata for the selected voyage and evaluates **all 12 berths**, showing exact transit time and whether each berth is `ACTIVE BERTH`, `ELIGIBLE (+/- min vs active)`, or blocked—and **why** (e.g., `Locked to B01`, `Channel CH_NORTH barred (-1)`, `Class ULCV not certified`, `Corridor ATLANTIC not certified`, `Occupied by V101_03`, or `CONFLICT w/ V101_01 at B01`).

#### Tab 2 — What-If Editor & 9-Rule Audit
- **Left — Interactive Roster Inspector:** Change any voyage's **Revised Berth** dropdown to test manual dispatch decisions. Every dropdown option shows the resulting transit time or `(BARRED)`. Editing a dropdown automatically triggers **Check Active Roster**.
- **Right — Independent 9-Rule Compliance Audit:** Lists all 9 hard rules with checked green circles (`PASS`) or red `✕` circles (`FAIL`) plus exact violating voyage/berth details.
- **Legacy Waiver Comparison:** Compares every baseline exception against the active roster, labeling each as `RESOLVED` (green) or `RETAINED (WAIVED)` (amber).

#### Tab 3 — Departure Timeline & Port Matrices
- **Outbound Departure Timeline & $\Delta t$ Conflict Graph:** Plots all 10 scheduled departure times (`01:05`–`02:52`) with $\pm \Delta t$ undocking safety envelopes and overlap arcs labeled `RESOLVED (10m)`, `WAIVED (7m)`, or `CONFLICT`.
- **Berth Directory & Turning-Basin Conflict Matrix:** Full table of pier sectors, primary channels, certified classes, corridors, conflict neighbors, and mandatory flags.
- **Berth-to-Channel Transit Time Matrix:** Complete `12 × 3` transit table highlighting `-1` barred routes in red alongside current assigned voyages.

#### Tab 4 — Solver Benchmark & Round-2 Telemetry
- **Algorithm Benchmark Comparison:** Side-by-side comparison of `Greedy`, `GA + Local Search`, and `Exact MILP (HiGHS)` (status, feasibility, total transit time, savings, moves used, optimality gap %, and runtime in ms).
- **Per-Voyage Transit Bar Chart:** Grouped bar chart comparing Baseline (grey) vs. Revised (blue/green) minutes per voyage.
- **Subterranean Conveyor & Transfer-House Telemetry (Round-2 Preview):** Informational view of `101_berth_transfer_links.csv` and `101_transfer_houses.csv`, showing conveyor distances and cargo impact per voyage.

---

## 6. Common Workflows

### Workflow 1 — Testing a What-If Override (e.g., Moving a Locked Voyage or Triggering a Conflict)
1. Open **Tab 2 (`What-If Editor & 9-Rule Audit`)**.
2. Change `V101_01`'s Revised Berth dropdown from `B01` to `B04`.
3. Immediately observe:
   - KPI Verdict flips to **`FAIL (INVALID)`**.
   - Stage 6 in the Pipeline turns to a **red `✕` circle** and the log records `[ERR] Custom check FAILED (5 rule violations detected).`
   - The 9-Rule Audit flags the exact 5 failures: `Budget (5 > 4)`, `Harbour Master Locks (V101_01 locked to B01)`, `Berth Exclusivity (B04 double-booked)`, `Mandatory Occupancy (B01 idle)`, and `Turning-Basin Safety (V101_01 at B04 conflicts with V101_02 at B03, gap=3 min)`.
4. Click **Reset to Optimal** in the top bar to restore the `73 min` optimal roster.

### Workflow 2 — Sensitivity Analysis on Budget $K$ or Conflict Window $\Delta t$
1. In **Shift Parameters**, change `Budget (K Moves)` from `4` to `2` (or `Delta t` from `15` to `20`).
2. Click **Run All Solvers**.
3. Watch the 6-stage pipeline re-solve `Greedy`, `GA`, and `Exact MILP` live and compare how the optimal transit time and move cascade adapt.

### Workflow 3 — Running on a New Dataset (e.g., Round 2)
Place the new CSV files prefixed with `<dataset_id>_` into a folder (e.g., `dataset_202/`) and run via CLI:
```powershell
python main.py --data-dir dataset_202 --out-dir outputs
```
Or point the web server API payload (`data_dir`) to that folder.

---

## 7. Troubleshooting

| Symptom | Cause & Resolution |
|---|---|
| `Port 8765 already in use` when starting `app.py` | An existing `app.py` instance is already running. Either browse to `http://127.0.0.1:8765/` directly, run `python app.py --port 8766`, or stop the old Python process first. |
| Browser shows stale UI after editing files | Hard-refresh the page (`Ctrl + F5`) so the browser fetches the latest `static/index.html`. |
| `ModuleNotFoundError: No module named 'scipy'` | Install the scientific stack in your active Python environment: `pip install scipy numpy pandas`. |
| `INFEASIBLE` solver status when lowering `K` or raising `Δt` | Under strict constraints, no roster within $K$ moves satisfies all hard rules simultaneously (for instance, if a mandatory berth is empty in baseline and `K = 0`). Increase `Budget (K)` or check `Baseline Audit` for infeasible baseline constraints. |
