"""Self-contained CLI entry point for Pelagos Berth Reassignment Optimization (Round 1)."""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict
from typing import Dict

from pelagos_optimizer import (
    load_dataset,
    solve_ga_local_search,
    solve_greedy,
    solve_milp,
    verify_roster,
)


def export_revised_roster_csv(dataset, assignments: Dict[str, str], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_id",
            "voyage_id",
            "hull_id",
            "vessel_class",
            "trade_corridor",
            "assigned_channel",
            "scheduled_departure",
            "depart_min_from_00",
            "baseline_berth_id",
            "revised_berth_id",
            "reassigned",
            "locked",
            "baseline_transit_min",
            "revised_transit_min",
            "transit_savings_min",
        ])
        for vid in dataset.voyage_order:
            v = dataset.voyages[vid]
            rev_b = assignments[vid]
            t_base = dataset.transit_times[(v.baseline_berth_id, v.assigned_channel)]
            t_rev = dataset.transit_times[(rev_b, v.assigned_channel)]
            writer.writerow([
                dataset.dataset_id,
                vid,
                v.hull_id,
                v.vessel_class,
                v.trade_corridor or "NONE",
                v.assigned_channel,
                v.scheduled_departure,
                v.depart_min_from_00,
                v.baseline_berth_id,
                rev_b,
                "YES" if rev_b != v.baseline_berth_id else "NO",
                "YES" if v.locked_berth_id else "NO",
                t_base,
                t_rev,
                t_base - t_rev,
            ])


def export_round1_report(dataset, result, base_audit, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ver = result.verification
    lines = [
        "=" * 88,
        "PELAGOS AUTONOMOUS MARINE TERMINAL — ROUND 1 SUBMISSION REPORT",
        f"Dataset ID                  : {dataset.dataset_id}",
        f"Optimization Engine         : {result.algorithm} ({result.status}, gap={result.optimality_gap_pct}%)",
        f"Rule Verification           : {'PASS (FEASIBLE)' if ver and ver.is_feasible else 'FAIL'}",
        f"Reassignment Budget (K)     : {ver.budget_k if ver else dataset.params.reassignment_budget_k}",
        f"Number of Reassignments     : {result.reassignments_used}",
        f"Total Transit Time (Before) : {base_audit.baseline_transit_time} min",
        f"Total Transit Time (After)  : {result.total_transit_time} min",
        f"Cumulative Transit Savings  : {base_audit.baseline_transit_time - result.total_transit_time} min ({ver.savings_pct if ver else 0.0}%)",
        "=" * 88,
        "",
        "REVISED BERTHING ROSTER (ALL VOYAGES):",
        f"{'Voyage':8s} | {'Hull':8s} | {'Class':10s} | {'Orig Berth':10s} | {'Rev Berth':9s} | {'Reassigned':10s} | {'T_Before':8s} | {'T_After':7s} | {'Saved':6s}",
        "-" * 88,
    ]
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        rev_b = result.assignments[vid]
        t_old = dataset.transit_times[(v.baseline_berth_id, v.assigned_channel)]
        t_new = dataset.transit_times[(rev_b, v.assigned_channel)]
        lines.append(
            f"{vid:8s} | {v.hull_id:8s} | {v.vessel_class:10s} | {v.baseline_berth_id:10s} | "
            f"{rev_b:9s} | {('YES' if rev_b != v.baseline_berth_id else 'NO'):10s} | "
            f"{t_old:6d} m | {t_new:5d} m | {t_old - t_new:+5d}m"
        )
    lines.extend([
        "-" * 88,
        f"{'TOTAL':8s} | {'10 ships':8s} | {'':10s} | {'':10s} | {'':9s} | {f'{result.reassignments_used} moves':10s} | "
        f"{base_audit.baseline_transit_time:6d} m | {result.total_transit_time:5d} m | {base_audit.baseline_transit_time - result.total_transit_time:+5d}m",
        "=" * 88,
    ])
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Pelagos Autonomous Marine Terminal — Berth Reassignment Optimizer")
    parser.add_argument("--data-dir", default=os.path.join(base_dir, "dataset_101"), help="Folder containing telemetry CSVs")
    parser.add_argument("--out-dir", default=os.path.join(base_dir, "outputs"), help="Folder for revised roster outputs")
    parser.add_argument("--corridor-mode", default="general_purpose_none", choices=["general_purpose_none", "strict_certified_only"])
    parser.add_argument("--budget-k", type=int, default=None, help="Override reassignment budget K")
    parser.add_argument("--delta-t", type=int, default=None, help="Override conflict window delta_t (minutes)")
    args = parser.parse_args()

    ds = load_dataset(args.data_dir)
    baseline_assign = {vid: ds.voyages[vid].baseline_berth_id for vid in ds.voyage_order}
    base_audit = verify_roster(
        ds,
        baseline_assign,
        budget_k=args.budget_k,
        delta_t=args.delta_t,
        corridor_mode=args.corridor_mode,
    )

    print("=" * 78)
    print(f"PELAGOS AUTONOMOUS MARINE TERMINAL — DATASET {ds.dataset_id}")
    print(f"Budget K={base_audit.budget_k} | Conflict Window delta_t={args.delta_t or ds.params.conflict_window_delta_t} min | Corridor={args.corridor_mode}")
    print("=" * 78)
    print(f"Baseline Total Transit Time : {base_audit.baseline_transit_time} min")
    print(f"Baseline Active Legacy Waivers ({len(base_audit.legacy_waivers)}):")
    for w in base_audit.legacy_waivers:
        print(f"  - [{w.category}] {w.description}")

    results = [
        solve_greedy(ds, budget_k=args.budget_k, delta_t=args.delta_t, corridor_mode=args.corridor_mode),
        solve_ga_local_search(ds, budget_k=args.budget_k, delta_t=args.delta_t, corridor_mode=args.corridor_mode),
        solve_milp(ds, budget_k=args.budget_k, delta_t=args.delta_t, corridor_mode=args.corridor_mode),
    ]

    print("\n--- Algorithm Benchmark ---")
    print(f"{'Algorithm':36s} | {'Status':8s} | {'Feas':4s} | {'Time(m)':7s} | {'Save':5s} | {'Moves':5s} | {'Runtime':8s}")
    print("-" * 86)
    for r in results:
        feas = "PASS" if (r.verification and r.verification.is_feasible) else "FAIL"
        save = base_audit.baseline_transit_time - r.total_transit_time if r.total_transit_time >= 0 else 0
        print(f"{r.algorithm:36s} | {r.status:8s} | {feas:4s} | {r.total_transit_time:7d} | {save:5d} | {r.reassignments_used:5d} | {r.runtime_ms:6.2f}ms")

    milp_res = results[-1]
    print("\n--- Revised Berthing Roster (Exact MILP Optimal) ---")
    print(f"{'Voyage':8s} | {'Dep':5s} | {'Class':10s} | {'Corr':8s} | {'Chan':8s} | {'Base':4s} | {'Rev':4s} | {'T_old':5s} | {'T_new':5s} | {'Action':10s}")
    print("-" * 92)
    for vid in ds.voyage_order:
        v = ds.voyages[vid]
        rev = milp_res.assignments[vid]
        t_old = ds.transit_times[(v.baseline_berth_id, v.assigned_channel)]
        t_new = ds.transit_times[(rev, v.assigned_channel)]
        action = "LOCKED" if v.locked_berth_id else ("REASSIGNED" if rev != v.baseline_berth_id else "UNCHANGED")
        print(
            f"{vid:8s} | {v.scheduled_departure:5s} | {v.vessel_class:10s} | "
            f"{(v.trade_corridor or 'NONE'):8s} | {v.assigned_channel:8s} | "
            f"{v.baseline_berth_id:4s} | {rev:4s} | {t_old:5d} | {t_new:5d} | {action:10s}"
        )

    csv_out = os.path.join(args.out_dir, f"{ds.dataset_id}_revised_berthing_roster.csv")
    export_revised_roster_csv(ds, milp_res.assignments, csv_out)

    report_out = os.path.join(args.out_dir, f"{ds.dataset_id}_round1_submission_report.txt")
    export_round1_report(ds, milp_res, base_audit, report_out)

    json_out = os.path.join(args.out_dir, f"{ds.dataset_id}_benchmark_summary.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "dataset_id": ds.dataset_id,
                "baseline_audit": asdict(base_audit),
                "results": [asdict(r) for r in results],
            },
            jf,
            indent=2,
        )

    print(f"\nSaved Revised Berthing Roster  : {csv_out}")
    print(f"Saved Round 1 Submission Sheet : {report_out}")
    print(f"Saved Benchmark & Audit JSON   : {json_out}")


if __name__ == "__main__":
    main()
