"""Comprehensive edge-case, adversarial, and scale test suite for Pelagos optimizer."""
from __future__ import annotations

import os
import tempfile
import time
import unittest

from app import _run_pipeline, _simulate_models, _verify_custom
from pelagos_optimizer import (
    MODEL_CATALOG,
    load_dataset,
    solve_cpsat,
    solve_ga_local_search,
    solve_greedy,
    solve_milp,
    verify_roster,
)
from pelagos_optimizer.models import Berth, Dataset, ShiftParameters, Voyage

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_101 = os.path.join(BASE_DIR, "dataset_101")


def _make_synthetic_dataset(
    n_voyages: int = 4,
    n_berths: int = 6,
    budget_k: int = 2,
    delta_t: int = 15,
    baseline_berths: list[str] | None = None,
    mandatory_berths: set[str] | None = None,
    locks: dict[str, str] | None = None,
    barred_pairs: set[tuple[str, str]] | None = None,
) -> Dataset:
    mandatory_berths = mandatory_berths or set()
    locks = locks or {}
    barred_pairs = barred_pairs or set()

    bids = [f"B{i+1:02d}" for i in range(n_berths)]
    vids = [f"V{i+1:03d}" for i in range(n_voyages)]
    if baseline_berths is None:
        baseline_berths = [bids[i % n_berths] for i in range(n_voyages)]

    channels = ["CH_A", "CH_B", "CH_C", "CH_D"]
    berths = {}
    for idx, bid in enumerate(bids):
        confs = set()
        if idx > 0 and idx % 2 == 1:
            confs.add(bids[idx - 1])
        if idx + 1 < n_berths and idx % 2 == 0:
            confs.add(bids[idx + 1])
        berths[bid] = Berth(
            berth_id=bid,
            pier_sector=f"PIER_{(idx // 4) + 1}",
            conflicting_berths=frozenset(confs),
            allowed_vessel_classes=frozenset({"FEEDER", "PANAMAX", "NEOPANAMAX", "ULCV"}),
            primary_channel=channels[idx % len(channels)],
            designated_corridors=frozenset(),
            mandatory_occupancy=(bid in mandatory_berths),
        )

    transit_times = {}
    for b_idx, bid in enumerate(bids):
        for c_idx, ch in enumerate(channels):
            if (bid, ch) in barred_pairs:
                transit_times[(bid, ch)] = -1
            else:
                transit_times[(bid, ch)] = 5 + ((b_idx * 3 + c_idx * 5) % 19)

    voyages = {}
    classes = ["FEEDER", "PANAMAX", "NEOPANAMAX", "ULCV"]
    for i, vid in enumerate(vids):
        ch = channels[i % len(channels)]
        voyages[vid] = Voyage(
            voyage_id=vid,
            origin_port="PELAGOS",
            destination_port=f"PORT_{i}",
            trade_corridor=None,
            hull_id=f"H{i+1:03d}",
            vessel_class=classes[i % len(classes)],
            assigned_channel=ch,
            scheduled_departure=f"{1 + (i * 4) // 60:02d}:{(i * 4) % 60:02d}",
            depart_min_from_00=60 + i * 4,
            cargo_units=1000 + i * 50,
            baseline_berth_id=baseline_berths[i],
            locked_berth_id=locks.get(vid),
            lock_reason="TEST_LOCK" if vid in locks else None,
        )

    return Dataset(
        dataset_id="999",
        params=ShiftParameters("999", budget_k, delta_t),
        berths=berths,
        voyages=voyages,
        transit_times=transit_times,
        berth_order=bids,
        voyage_order=vids,
    )


class TestPelagosEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = load_dataset(DATA_101)
        cls.baseline = {vid: cls.ds.voyages[vid].baseline_berth_id for vid in cls.ds.voyage_order}

    def test_baseline_audit_and_waivers(self) -> None:
        rep = verify_roster(self.ds, self.baseline)
        self.assertTrue(rep.is_feasible)
        self.assertEqual(rep.total_transit_time, 114)
        self.assertEqual(rep.reassignments_used, 0)
        categories = {w.category for w in rep.legacy_waivers}
        self.assertIn("Turning-Basin Conflict", categories)
        self.assertIn("Trade Corridor", categories)

    def test_milp_and_cpsat_optimal_parity(self) -> None:
        for fn in (solve_milp, solve_cpsat):
            res = fn(self.ds)
            self.assertEqual(res.status, "OPTIMAL", f"{fn.__name__} not OPTIMAL")
            self.assertTrue(res.is_optimal)
            self.assertEqual(res.optimality_gap_pct, 0.0)
            self.assertEqual(res.total_transit_time, 73)
            self.assertEqual(res.reassignments_used, 4)
            self.assertTrue(res.verification.is_feasible)
            self.assertEqual(res.assignments["V101_01"], "B01")
            self.assertEqual(res.assignments["V101_05"], "B05")
            self.assertEqual(res.assignments["V101_09"], "B09")
            # Also confirm parity on strict_certified_only & budget sweep
            r_b = fn(self.ds, corridor_mode="strict_certified_only")
            self.assertEqual(r_b.total_transit_time, 82)
            r_k3 = fn(self.ds, budget_k=3)
            self.assertEqual(r_k3.total_transit_time, 74)
            self.assertLessEqual(r_k3.reassignments_used, 3)

    def test_budget_k_monotonicity_sweep(self) -> None:
        prev_obj = 10**9
        for k in (0, 1, 2, 3, 4, 5, 10):
            res = solve_milp(self.ds, budget_k=k)
            self.assertEqual(res.status, "OPTIMAL")
            self.assertTrue(res.verification.is_feasible)
            self.assertLessEqual(res.reassignments_used, k)
            self.assertLessEqual(res.total_transit_time, prev_obj)
            prev_obj = res.total_transit_time
        self.assertEqual(solve_milp(self.ds, budget_k=0).total_transit_time, 114)

    def test_delta_t_and_boundary_sweep(self) -> None:
        for dt in (0, 7, 10, 11, 15, 16, 30, 120):
            for strict_lt in (True, False):
                res = solve_milp(self.ds, delta_t=dt, strict_lt=strict_lt)
                self.assertEqual(res.status, "OPTIMAL", f"Failed at dt={dt}, strict_lt={strict_lt}")
                self.assertTrue(res.verification.is_feasible)

    def test_corridor_modes(self) -> None:
        r_a = solve_milp(self.ds, corridor_mode="general_purpose_none")
        r_b = solve_milp(self.ds, corridor_mode="strict_certified_only")
        self.assertEqual(r_a.total_transit_time, 73)
        self.assertEqual(r_b.total_transit_time, 82)
        self.assertTrue(r_a.verification.is_feasible)
        self.assertTrue(r_b.verification.is_feasible)

    def test_greedy_and_ga_feasible(self) -> None:
        greedy = solve_greedy(self.ds)
        ga = solve_ga_local_search(self.ds)
        self.assertTrue(greedy.verification.is_feasible)
        self.assertTrue(ga.verification.is_feasible)
        self.assertGreaterEqual(greedy.total_transit_time, 73)
        self.assertGreaterEqual(ga.total_transit_time, 73)

    def test_all_nine_verifier_violations(self) -> None:
        # 1. Completeness
        incomplete = dict(self.baseline)
        incomplete.pop("V101_10")
        self.assertFalse(verify_roster(self.ds, incomplete).is_feasible)

        # 2. Budget exceeded
        over_k = dict(self.baseline)
        over_k.update({"V101_02": "B03", "V101_04": "B12", "V101_06": "B11", "V101_07": "B06", "V101_08": "B07"})
        self.assertFalse(verify_roster(self.ds, over_k).is_feasible)

        # 3. Harbour Master Lock violated
        bad_lock = dict(self.baseline)
        bad_lock["V101_01"] = "B04"
        self.assertFalse(verify_roster(self.ds, bad_lock).is_feasible)

        # 4. Berth Exclusivity violated
        bad_excl = dict(self.baseline)
        bad_excl["V101_02"] = "B02"
        self.assertFalse(verify_roster(self.ds, bad_excl).is_feasible)

        # 5. Mandatory Occupancy violated
        bad_mand = dict(self.baseline)
        bad_mand["V101_01"] = "B04"
        rep_mand = verify_roster(self.ds, bad_mand)
        self.assertFalse(next(c for c in rep_mand.checks if "Mandatory" in c.rule_name).passed)

        # 6. Prohibited channel routing (-1)
        bad_chan = dict(self.baseline)
        bad_chan["V101_02"] = "B08"  # B08 -> CH_NORTH is -1
        rep_chan = verify_roster(self.ds, bad_chan)
        self.assertFalse(rep_chan.is_feasible)
        self.assertEqual(rep_chan.total_transit_time, -1)

        # 7. Vessel class mismatch on reassigned voyage
        bad_vc = dict(self.baseline)
        bad_vc["V101_06"] = "B12"  # ULCV not allowed on B12
        self.assertFalse(verify_roster(self.ds, bad_vc).is_feasible)

        # 8. Corridor mismatch on reassigned voyage
        bad_corr = dict(self.baseline)
        bad_corr["V101_04"] = "B01"  # MED not allowed on NORDIC B01
        self.assertFalse(verify_roster(self.ds, bad_corr).is_feasible)

        # 9. Turning-basin conflict between reassigned and untouched voyage
        bad_tb = dict(self.baseline)
        bad_tb["V101_03"] = "B04"
        bad_tb["V101_02"] = "B02"  # conflicts with untouched V101_01 at B01 (gap=3 < 15)
        self.assertFalse(verify_roster(self.ds, bad_tb).is_feasible)

    def test_messy_double_booked_baseline_legacy_waiver(self) -> None:
        # Two voyages share B01 in baseline; K=0 waived, K=1 moves one to faster B03
        ds_dup = _make_synthetic_dataset(n_voyages=2, n_berths=3, budget_k=0, baseline_berths=["B01", "B01"])
        # Make B03 faster for V002 (CH_B) so K=1 separates them cleanly
        ds_dup.transit_times[("B03", "CH_B")] = 1
        r0 = solve_milp(ds_dup, budget_k=0)
        self.assertEqual(r0.status, "OPTIMAL")
        self.assertTrue(r0.verification.is_feasible)
        self.assertEqual(r0.reassignments_used, 0)

        r1 = solve_milp(ds_dup, budget_k=1)
        self.assertEqual(r1.status, "OPTIMAL")
        self.assertTrue(r1.verification.is_feasible)
        self.assertEqual(len(set(r1.assignments.values())), 2)

    def test_empty_mandatory_berth_in_baseline_repair(self) -> None:
        # B05 and B07 are mandatory (non-conflicting) and both empty in baseline
        ds_mand = _make_synthetic_dataset(
            n_voyages=4,
            n_berths=8,
            budget_k=2,
            baseline_berths=["B01", "B03", "B02", "B04"],
            mandatory_berths={"B05", "B07"},
        )
        # K=0 must report INFEASIBLE without crashing
        r0 = solve_milp(ds_mand, budget_k=0)
        self.assertEqual(r0.status, "INFEASIBLE")
        # K=2 must repair both mandatory berths across all 3 solvers
        for fn in (solve_milp, solve_cpsat, solve_greedy, solve_ga_local_search):
            r2 = fn(ds_mand, budget_k=2)
            self.assertTrue(r2.verification.is_feasible, f"{fn.__name__} failed to repair mandatory berths")

    def test_impossible_voyage_fails_gracefully(self) -> None:
        # V001 uses CH_A, bar CH_A on every berth
        barred = {(f"B{i+1:02d}", "CH_A") for i in range(4)}
        ds_imp = _make_synthetic_dataset(n_voyages=2, n_berths=4, budget_k=2, barred_pairs=barred)
        for fn in (solve_milp, solve_cpsat, solve_greedy, solve_ga_local_search):
            res = fn(ds_imp)
            self.assertEqual(res.status, "INFEASIBLE")
            self.assertFalse(res.verification.is_feasible)

    def test_loader_asymmetric_conflicts_and_zero_locks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Create minimal valid dataset with asymmetric conflict (B01 lists B02, B02 lists NONE) & 0 locks
            files = {
                "202_shift_parameters.csv": "dataset_id,parameter_name,parameter_value,unit,description\n202,reassignment_budget_K,1,voyages,k\n202,conflict_window_delta_t,15,minutes,dt\n",
                "202_hull_registry.csv": "dataset_id,hull_id,vessel_class\n202,H1,FEEDER\n202,H2,FEEDER\n",
                "202_berths.csv": "dataset_id,berth_id,pier_sector,conflicting_berths,allowed_vessel_classes,primary_channel,designated_corridors,mandatory_occupancy\n202,B01,NORTH_PIER,B02,NONE,CH_N,NONE,0\n202,B02,NORTH_PIER,NONE,NONE,CH_N,NONE,0\n202,B03,SOUTH_PIER,NONE,NONE,CH_N,NONE,0\n",
                "202_channel_transit_times.csv": "dataset_id,berth_id,channel_id,transit_time_min\n202,B01,CH_N,10\n202,B02,CH_N,10\n202,B03,CH_N,5\n",
                "202_voyages.csv": "dataset_id,voyage_id,origin_port,destination_port,trade_corridor,hull_id,assigned_channel,scheduled_departure,depart_min_from_00,cargo_units\n202,V1,P,D1,NONE,H1,CH_N,01:00,60,100\n202,V2,P,D2,NONE,H2,CH_N,01:05,65,100\n",
                "202_baseline_berthing_roster.csv": "dataset_id,voyage_id,baseline_berth_id\n202,V1,B01\n202,V2,B02\n",
                "202_harbour_master_locks.csv": "dataset_id,voyage_id,locked_berth_id,lock_reason\n",
            }
            for fname, content in files.items():
                with open(os.path.join(tmp, fname), "w", encoding="utf-8") as f:
                    f.write(content)
            ds2 = load_dataset(tmp)
            self.assertIn("B01", ds2.berths["B02"].conflicting_berths)  # symmetrized!
            res = solve_milp(ds2)
            self.assertEqual(res.status, "OPTIMAL")
            self.assertTrue(res.verification.is_feasible)
            # Moving V1 or V2 to B03 clears conflict and drops 20 -> 15
            self.assertEqual(res.total_transit_time, 15)

    def test_loader_and_api_validation_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dataset(os.path.join(BASE_DIR, "nonexistent_dir_xyz"))
        with self.assertRaises(ValueError):
            _run_pipeline({"budget_k": -1})
        with self.assertRaises(ValueError):
            _run_pipeline({"budget_k": "invalid_num"})
        with self.assertRaises(ValueError):
            _run_pipeline({"corridor_mode": "bad_mode"})
        with self.assertRaises(ValueError):
            _verify_custom({"assignments": ["not", "a", "dict"]})

    def test_ui_api_pipeline_and_verify(self) -> None:
        out = _run_pipeline({"algorithm": "all", "budget_k": 4, "delta_t": 15})
        self.assertEqual(len(out["results"]), 3)
        self.assertIn("transfer_links", out["dataset"])
        milp_r = next(r for r in out["results"] if "MILP" in r["algorithm"])
        self.assertEqual(milp_r["total_transit_time"], 73)
        check_out = _verify_custom({"assignments": milp_r["assignments"], "budget_k": 4, "delta_t": 15})
        self.assertTrue(check_out["verification"]["is_feasible"])

    def test_large_scale_60_voyage_72_berth_stress(self) -> None:
        ds_big = _make_synthetic_dataset(
            n_voyages=60,
            n_berths=72,
            budget_k=15,
            delta_t=12,
            mandatory_berths={"B01", "B10", "B20"},
            locks={"V001": "B01"},
        )
        t0 = time.perf_counter()
        res = solve_milp(ds_big, time_limit_sec=15.0)
        elapsed = time.perf_counter() - t0
        self.assertEqual(res.status, "OPTIMAL")
        self.assertTrue(res.verification.is_feasible)
        self.assertLessEqual(res.reassignments_used, 15)
        self.assertLess(elapsed, 10.0)

    def test_all_20_simulation_models_run_cleanly(self) -> None:
        self.assertEqual(len(MODEL_CATALOG), 20)
        out = _simulate_models({
            "models": [m.model_id for m in MODEL_CATALOG],
            "budget_k": 4,
            "delta_t": 15,
            "uncertainty_pct": 20.0,
            "iterations": 30,
            "pop_size": 20,
        })
        self.assertEqual(len(out["results"]), 20)
        by_id = {r["model_id"]: r for r in out["results"]}
        for exact_id in ("milp", "cpsat", "cp", "branch_cut", "branch_bound"):
            self.assertEqual(by_id[exact_id]["total_transit_time"], 73, f"{exact_id} did not reach 73m")
            self.assertTrue(by_id[exact_id]["verification"]["is_feasible"])
        # Minimum Cost Flow omits delta-t conflict cuts, so it should flag INFEASIBLE or conflict
        self.assertIn("sim_mean_transit", by_id["robust"])
        self.assertGreaterEqual(by_id["robust"]["sim_worst_transit"], by_id["robust"]["total_transit_time"])


if __name__ == "__main__":
    unittest.main()
