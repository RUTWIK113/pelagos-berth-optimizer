"""Interactive Run & Check Web Interface server for Pelagos Berth Reassignment Optimizer."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from pelagos_optimizer import (
    MODEL_CATALOG,
    load_dataset,
    run_model,
    solve_cpsat,
    solve_ga_local_search,
    solve_greedy,
    solve_milp,
    verify_roster,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "dataset_101")


def _serialize_dataset(ds) -> Dict[str, Any]:
    return {
        "dataset_id": ds.dataset_id,
        "params": asdict(ds.params),
        "berth_order": ds.berth_order,
        "voyage_order": ds.voyage_order,
        "berths": {
            bid: {
                "berth_id": b.berth_id,
                "pier_sector": b.pier_sector,
                "conflicting_berths": sorted(b.conflicting_berths),
                "allowed_vessel_classes": sorted(b.allowed_vessel_classes),
                "primary_channel": b.primary_channel,
                "designated_corridors": sorted(b.designated_corridors),
                "mandatory_occupancy": b.mandatory_occupancy,
            }
            for bid, b in ds.berths.items()
        },
        "voyages": {
            vid: {
                "voyage_id": v.voyage_id,
                "origin_port": v.origin_port,
                "destination_port": v.destination_port,
                "trade_corridor": v.trade_corridor or "NONE",
                "hull_id": v.hull_id,
                "vessel_class": v.vessel_class,
                "assigned_channel": v.assigned_channel,
                "scheduled_departure": v.scheduled_departure,
                "depart_min_from_00": v.depart_min_from_00,
                "cargo_units": v.cargo_units,
                "baseline_berth_id": v.baseline_berth_id,
                "locked_berth_id": v.locked_berth_id,
                "lock_reason": v.lock_reason,
            }
            for vid, v in ds.voyages.items()
        },
        "transit_times": {f"{b}|{c}": t for (b, c), t in ds.transit_times.items()},
        "transfer_links": ds.transfer_links,
        "transfer_houses": ds.transfer_houses,
    }


def _parse_nonneg_int(val: Any, name: str) -> int:
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer (got {val!r})") from exc
    if iv < 0:
        raise ValueError(f"{name} must be non-negative (got {iv})")
    return iv


def _run_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = payload.get("data_dir") or DEFAULT_DATA_DIR
    ds = load_dataset(data_dir)
    budget_k = _parse_nonneg_int(payload.get("budget_k", ds.params.reassignment_budget_k), "budget_k")
    delta_t = _parse_nonneg_int(payload.get("delta_t", ds.params.conflict_window_delta_t), "delta_t")
    corridor_mode = payload.get("corridor_mode", "general_purpose_none")
    if corridor_mode not in ("general_purpose_none", "strict_certified_only"):
        raise ValueError(f"Unsupported corridor_mode: {corridor_mode!r}")
    strict_lt = bool(payload.get("strict_lt", True))
    algorithm = payload.get("algorithm", "all")

    baseline_assign = {vid: ds.voyages[vid].baseline_berth_id for vid in ds.voyage_order}
    baseline_audit = verify_roster(
        ds,
        baseline_assign,
        budget_k=budget_k,
        delta_t=delta_t,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )

    results = []
    if algorithm in ("all", "greedy"):
        results.append(solve_greedy(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt))
    if algorithm in ("all", "cpsat"):
        results.append(solve_cpsat(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt))
    elif algorithm == "ga":
        results.append(solve_ga_local_search(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt))
    if algorithm in ("all", "milp"):
        results.append(solve_milp(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt))

    return {
        "dataset": _serialize_dataset(ds),
        "baseline_audit": asdict(baseline_audit),
        "results": [asdict(r) for r in results],
    }


def _simulate_models(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = payload.get("data_dir") or DEFAULT_DATA_DIR
    ds = load_dataset(data_dir)
    budget_k = _parse_nonneg_int(payload.get("budget_k", ds.params.reassignment_budget_k), "budget_k")
    delta_t = _parse_nonneg_int(payload.get("delta_t", ds.params.conflict_window_delta_t), "delta_t")
    corridor_mode = payload.get("corridor_mode", "general_purpose_none")
    if corridor_mode not in ("general_purpose_none", "strict_certified_only"):
        raise ValueError(f"Unsupported corridor_mode: {corridor_mode!r}")
    strict_lt = bool(payload.get("strict_lt", True))
    uncertainty_pct = float(payload.get("uncertainty_pct", 0.0))
    seed = int(payload.get("seed", 42))
    iterations = max(5, min(500, int(payload.get("iterations", 60))))
    pop_size = max(10, min(200, int(payload.get("pop_size", 35))))
    sa_temp = float(payload.get("sa_temp", 25.0))
    tabu_tenure = max(1, min(50, int(payload.get("tabu_tenure", 6))))

    model_ids = payload.get("models") or [m.model_id for m in MODEL_CATALOG]
    if isinstance(model_ids, str):
        model_ids = [x.strip() for x in model_ids.split(",") if x.strip()]

    baseline_assign = {vid: ds.voyages[vid].baseline_berth_id for vid in ds.voyage_order}
    baseline_audit = verify_roster(
        ds, baseline_assign, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt
    )
    sim_results = []
    for mid in model_ids:
        res = run_model(
            mid,
            ds,
            budget_k=budget_k,
            delta_t=delta_t,
            corridor_mode=corridor_mode,
            strict_lt=strict_lt,
            uncertainty_pct=uncertainty_pct,
            seed=seed,
            iterations=iterations,
            pop_size=pop_size,
            sa_temp=sa_temp,
            tabu_tenure=tabu_tenure,
        )
        res["verification"] = asdict(res["verification"])
        sim_results.append(res)

    return {
        "dataset": _serialize_dataset(ds),
        "baseline_audit": asdict(baseline_audit),
        "catalog": [asdict(m) for m in MODEL_CATALOG],
        "results": sim_results,
    }


def _verify_custom(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = payload.get("data_dir") or DEFAULT_DATA_DIR
    ds = load_dataset(data_dir)
    assignments = payload.get("assignments")
    if not isinstance(assignments, dict):
        raise ValueError("'assignments' must be a JSON object mapping voyage_id -> berth_id")
    budget_k = _parse_nonneg_int(payload.get("budget_k", ds.params.reassignment_budget_k), "budget_k")
    delta_t = _parse_nonneg_int(payload.get("delta_t", ds.params.conflict_window_delta_t), "delta_t")
    corridor_mode = payload.get("corridor_mode", "general_purpose_none")
    if corridor_mode not in ("general_purpose_none", "strict_certified_only"):
        raise ValueError(f"Unsupported corridor_mode: {corridor_mode!r}")
    strict_lt = bool(payload.get("strict_lt", True))

    rep = verify_roster(
        ds,
        assignments,
        budget_k=budget_k,
        delta_t=delta_t,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )
    return {
        "verification": asdict(rep),
        "assignments": assignments,
    }


class PelagosHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            index_path = os.path.join(STATIC_DIR, "index.html")
            with open(index_path, "rb") as f:
                body = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path.startswith("/assets/"):
            rel_name = os.path.basename(urllib.parse.unquote(parsed.path[len("/assets/"):]))
            assets_dir = os.path.join(STATIC_DIR, "assets")
            asset_path = os.path.abspath(os.path.join(assets_dir, rel_name))
            if rel_name and os.path.commonpath([os.path.abspath(assets_dir), asset_path]) == os.path.abspath(assets_dir) and os.path.isfile(asset_path):
                with open(asset_path, "rb") as f:
                    body = f.read()
                ctype = "image/png" if rel_name.lower().endswith(".png") else "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Asset Not Found")
            return

        if parsed.path == "/api/init":
            try:
                self._send_json(HTTPStatus.OK, _run_pipeline({"algorithm": "all"}))
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if parsed.path == "/api/catalog":
            self._send_json(HTTPStatus.OK, {"catalog": [asdict(m) for m in MODEL_CATALOG]})
            return

        if parsed.path == "/api/run_stream":
            self._handle_run_stream(parsed.query)
            return

        if parsed.path == "/api/simulate_stream":
            self._handle_simulate_stream(parsed.query)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def _emit_sse(self, event: str, data: Any) -> None:
        msg = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    def _handle_run_stream(self, query_str: str) -> None:
        qs = urllib.parse.parse_qs(query_str)
        data_dir = qs.get("data_dir", [DEFAULT_DATA_DIR])[0] or DEFAULT_DATA_DIR
        corridor_mode = qs.get("corridor_mode", ["general_purpose_none"])[0]
        strict_lt = qs.get("strict_lt", ["true"])[0].lower() == "true"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def log(msg: str, level: str = "INFO") -> None:
            self._emit_sse("log", {"ts": time.strftime("%H:%M:%S"), "level": level, "message": msg})

        try:
            # Stage 1: Load telemetry
            self._emit_sse("stage", {"id": "load", "status": "running", "detail": "Reading telemetry CSV tables..."})
            log(f"Loading telemetry CSVs from {os.path.basename(data_dir)}...")
            t0 = time.perf_counter()
            ds = load_dataset(data_dir)
            budget_k = _parse_nonneg_int(qs.get("budget_k", [str(ds.params.reassignment_budget_k)])[0], "budget_k")
            delta_t = _parse_nonneg_int(qs.get("delta_t", [str(ds.params.conflict_window_delta_t)])[0], "delta_t")
            if corridor_mode not in ("general_purpose_none", "strict_certified_only"):
                raise ValueError(f"Unsupported corridor_mode: {corridor_mode!r}")
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log(f"Loaded Dataset {ds.dataset_id}: {len(ds.voyage_order)} voyages, {len(ds.berth_order)} berths (K={budget_k}, dt={delta_t}m).", "OK")
            self._emit_sse("stage", {"id": "load", "status": "done", "detail": f"{len(ds.voyage_order)} voyages, {len(ds.berth_order)} berths ({dt_ms} ms)"})

            # Stage 2: Baseline Audit
            self._emit_sse("stage", {"id": "audit", "status": "running", "detail": "Auditing baseline roster & legacy waivers..."})
            log("Running baseline audit against PS.pdf rules...")
            t0 = time.perf_counter()
            baseline_assign = {vid: ds.voyages[vid].baseline_berth_id for vid in ds.voyage_order}
            baseline_audit = verify_roster(ds, baseline_assign, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log(f"Baseline total transit = {baseline_audit.baseline_transit_time} min; {len(baseline_audit.legacy_waivers)} active legacy waivers.", "OK")
            self._emit_sse("stage", {"id": "audit", "status": "done", "detail": f"Baseline {baseline_audit.baseline_transit_time} min, {len(baseline_audit.legacy_waivers)} waivers ({dt_ms} ms)"})

            results = []

            # Stage 3: Greedy
            self._emit_sse("stage", {"id": "greedy", "status": "running", "detail": "Running Greedy (1-move) heuristic..."})
            log("Running Greedy (1-Move Best Improvement) solver...")
            r_greedy = solve_greedy(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt)
            results.append(r_greedy)
            log(f"Greedy finished in {r_greedy.runtime_ms} ms -> {r_greedy.total_transit_time} min ({r_greedy.reassignments_used} moves).", "OK")
            self._emit_sse("stage", {"id": "greedy", "status": "done", "detail": f"{r_greedy.total_transit_time} min, {r_greedy.reassignments_used} moves ({r_greedy.runtime_ms} ms)"})

            # Stage 4: CP-SAT (OR-Tools)
            self._emit_sse("stage", {"id": "cpsat", "status": "running", "detail": "Solving boolean SAT clauses with OR-Tools CP-SAT..."})
            log("Formulating CP-SAT model & solving with Google OR-Tools...")
            r_cpsat = solve_cpsat(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt)
            results.append(r_cpsat)
            log(f"CP-SAT {r_cpsat.status} in {r_cpsat.runtime_ms} ms -> {r_cpsat.total_transit_time} min (gap={r_cpsat.optimality_gap_pct}%, {r_cpsat.reassignments_used} moves).", "OK")
            self._emit_sse("stage", {"id": "cpsat", "status": "done", "detail": f"{r_cpsat.status} {r_cpsat.total_transit_time} min, gap {r_cpsat.optimality_gap_pct}% ({r_cpsat.runtime_ms} ms)"})

            # Stage 5: Exact MILP
            self._emit_sse("stage", {"id": "milp", "status": "running", "detail": "Solving 0-1 MILP via HiGHS Branch-and-Cut..."})
            log("Formulating sparse 0-1 MILP & solving with HiGHS...")
            r_milp = solve_milp(ds, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt)
            results.append(r_milp)
            log(f"MILP {r_milp.status} in {r_milp.runtime_ms} ms -> {r_milp.total_transit_time} min (gap={r_milp.optimality_gap_pct}%, {r_milp.notes}).", "OK")
            self._emit_sse("stage", {"id": "milp", "status": "done", "detail": f"{r_milp.status} {r_milp.total_transit_time} min, gap {r_milp.optimality_gap_pct}% ({r_milp.runtime_ms} ms)"})

            # Stage 6: Independent Verifier
            self._emit_sse("stage", {"id": "verify", "status": "running", "detail": "Validating all 9 operational rules independently..."})
            log("Running independent 9-rule compliance audit on MILP roster...")
            ver = r_milp.verification
            passed_cnt = sum(1 for c in ver.checks if c.passed) if ver else 0
            total_cnt = len(ver.checks) if ver else 0
            if ver and ver.is_feasible:
                log(f"Verification PASSED ({passed_cnt}/{total_cnt} rules). Savings: {ver.savings_min} min ({ver.savings_pct}%).", "OK")
                self._emit_sse("stage", {"id": "verify", "status": "done", "detail": f"PASS ({passed_cnt}/{total_cnt} rules verified)"})
            else:
                log(f"Verification FAILED ({passed_cnt}/{total_cnt} rules passed).", "ERR")
                self._emit_sse("stage", {"id": "verify", "status": "fail", "detail": f"FAIL ({passed_cnt}/{total_cnt} rules)"})

            self._emit_sse("complete", {
                "dataset": _serialize_dataset(ds),
                "baseline_audit": asdict(baseline_audit),
                "results": [asdict(r) for r in results],
            })
        except Exception as exc:
            log(f"Pipeline error: {exc}", "ERR")
            self._emit_sse("error", {"error": str(exc)})

    def _handle_simulate_stream(self, query_str: str) -> None:
        qs = urllib.parse.parse_qs(query_str)
        data_dir = qs.get("data_dir", [DEFAULT_DATA_DIR])[0] or DEFAULT_DATA_DIR
        corridor_mode = qs.get("corridor_mode", ["general_purpose_none"])[0]
        strict_lt = qs.get("strict_lt", ["true"])[0].lower() == "true"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def log(msg: str, level: str = "INFO") -> None:
            self._emit_sse("log", {"ts": time.strftime("%H:%M:%S"), "level": level, "message": msg})

        try:
            ds = load_dataset(data_dir)
            budget_k = _parse_nonneg_int(qs.get("budget_k", [str(ds.params.reassignment_budget_k)])[0], "budget_k")
            delta_t = _parse_nonneg_int(qs.get("delta_t", [str(ds.params.conflict_window_delta_t)])[0], "delta_t")
            uncertainty_pct = float(qs.get("uncertainty_pct", ["0"])[0])
            seed = int(qs.get("seed", ["42"])[0])
            iterations = max(5, min(500, int(qs.get("iterations", ["60"])[0])))
            pop_size = max(10, min(200, int(qs.get("pop_size", ["35"])[0])))
            sa_temp = float(qs.get("sa_temp", ["25"])[0])
            tabu_tenure = max(1, min(50, int(qs.get("tabu_tenure", ["6"])[0])))
            raw_models = qs.get("models", [""])[0]
            model_ids = [x.strip() for x in raw_models.split(",") if x.strip()] or [m.model_id for m in MODEL_CATALOG]

            baseline_assign = {vid: ds.voyages[vid].baseline_berth_id for vid in ds.voyage_order}
            baseline_audit = verify_roster(
                ds, baseline_assign, budget_k=budget_k, delta_t=delta_t, corridor_mode=corridor_mode, strict_lt=strict_lt
            )
            log(f"Simulation started: {len(model_ids)} models | K={budget_k}, dt={delta_t}m, uncertainty={uncertainty_pct}%, seed={seed}.")

            sim_results = []
            for idx_m, mid in enumerate(model_ids, start=1):
                self._emit_sse("sim_progress", {"model_id": mid, "status": "running", "index": idx_m, "total": len(model_ids)})
                res = run_model(
                    mid,
                    ds,
                    budget_k=budget_k,
                    delta_t=delta_t,
                    corridor_mode=corridor_mode,
                    strict_lt=strict_lt,
                    uncertainty_pct=uncertainty_pct,
                    seed=seed,
                    iterations=iterations,
                    pop_size=pop_size,
                    sa_temp=sa_temp,
                    tabu_tenure=tabu_tenure,
                )
                ver = res["verification"]
                res["verification"] = asdict(ver)
                sim_results.append(res)
                lvl = "OK" if ver.is_feasible else "ERR"
                log(
                    f"[{idx_m}/{len(model_ids)}] {res['algorithm']} (Score {res['score']}) -> "
                    f"{res['status']} {res['total_transit_time']}m (sim mean={res['sim_mean_transit']}m, {res['runtime_ms']}ms).",
                    lvl,
                )
                self._emit_sse("sim_progress", {"model_id": mid, "status": "done" if ver.is_feasible else "fail", "result": res, "index": idx_m, "total": len(model_ids)})

            self._emit_sse("complete", {
                "dataset": _serialize_dataset(ds),
                "baseline_audit": asdict(baseline_audit),
                "catalog": [asdict(m) for m in MODEL_CATALOG],
                "results": sim_results,
            })
        except Exception as exc:
            log(f"Simulation error: {exc}", "ERR")
            self._emit_sse("error", {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlparse(self.path)
            payload = self._read_json()
            if parsed.path == "/api/run":
                self._send_json(HTTPStatus.OK, _run_pipeline(payload))
                return
            if parsed.path == "/api/simulate":
                self._send_json(HTTPStatus.OK, _simulate_models(payload))
                return
            if parsed.path == "/api/verify":
                self._send_json(HTTPStatus.OK, _verify_custom(payload))
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    env_port = os.environ.get("PORT")
    default_host = "0.0.0.0" if env_port else "127.0.0.1"
    default_port = int(env_port) if env_port else 8765

    parser = argparse.ArgumentParser(description="Pelagos Optimizer — Interactive Run & Check Interface")
    parser.add_argument("--host", default=os.environ.get("HOST", default_host))
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-browser", action="store_true", default=bool(env_port))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), PelagosHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Pelagos Control Tower UI running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
