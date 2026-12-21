# Pelagos Autonomous Marine Terminal — Berth Reassignment Optimizer (Round 1)

Self-contained Python optimization engine, independent 9-rule compliance verifier, Round 1 deliverables, and interactive Evaluator Console for **Dataset 101**.

## Key Results (Dataset 101)
- **Primary Solver:** Exact 0-1 MILP (`scipy.optimize.milp` / HiGHS)
- **Baseline Transit Time:** `114 min` (4 legacy waivers)
- **Optimal Revised Transit Time:** `73 min` (**`0.0%` optimality gap**, `-41 min` / `-35.96%` savings)
- **Reassignments Used:** `4 / 4` (within shift budget $K = 4$)
- **Rule Compliance:** `9 / 9 PASS` (resolves 3 of 4 baseline legacy waivers)

## Run Locally
```bash
pip install -r requirements.txt

# 1. Run CLI optimizer & export Round 1 deliverables to outputs/
python main.py

# 2. Launch Interactive Web Console (http://127.0.0.1:8765/)
python app.py

# 3. Run full 15-test verification & edge-case suite
python -m unittest discover -s tests -v
```

## Cloud Hosting (Python Backend Required)
Because the console executes live MILP optimizations, What-If rule verification, and the 10-model simulation engine on the Python backend (`app.py`), host it on any Python web host:
- **Render (1-click Blueprint):** Connect this GitHub repository on [render.com](https://render.com) — `render.yaml`, `Procfile`, and `requirements.txt` are preconfigured (`PORT` and `0.0.0.0` binding are handled automatically by `app.py`).
- **Railway / Fly.io:** Connect this GitHub repository; start command is `python app.py --no-browser`.

## Documentation
- [Pelagos_Interface_Guide_and_Manual.pdf](Pelagos_Interface_Guide_and_Manual.pdf) — Evaluator Guide & Console Manual
- [RESEARCH_REPORT.md](RESEARCH_REPORT.md) — 20-Model Research Evaluation & Benchmark Report
