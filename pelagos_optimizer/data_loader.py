"""CSV ingestion, schema normalization, and referential validation for Pelagos datasets."""
from __future__ import annotations

import csv
import os
import re
from typing import Dict, FrozenSet, List, Optional, Tuple

from .models import Berth, Dataset, ShiftParameters, Voyage


def _parse_pipe_set(raw: str) -> FrozenSet[str]:
    val = (raw or "").strip()
    if not val or val.upper() == "NONE":
        return frozenset()
    return frozenset(part.strip() for part in val.split("|") if part.strip() and part.strip().upper() != "NONE")


def _detect_dataset_id(data_dir: str, dataset_id: Optional[str] = None) -> str:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    if dataset_id:
        return str(dataset_id)
    for fname in sorted(os.listdir(data_dir)):
        m = re.match(r"^(\d+)_shift_parameters\.csv$", fname)
        if m:
            return m.group(1)
    raise FileNotFoundError(f"Could not find '<id>_shift_parameters.csv' in {data_dir}")


def _read_csv(path: str, required: bool = True) -> List[dict]:
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"Required telemetry file missing: {path}")
        return []
    with open(path, mode="r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_dataset(data_dir: str, dataset_id: Optional[str] = None) -> Dataset:
    """Load and validate all Pelagos telemetry CSV files from a directory."""
    ds_id = _detect_dataset_id(data_dir, dataset_id)

    def fp(suffix: str) -> str:
        return os.path.join(data_dir, f"{ds_id}_{suffix}.csv")

    # 1. Shift parameters
    param_rows = _read_csv(fp("shift_parameters"))
    param_map = {r["parameter_name"].strip(): r["parameter_value"].strip() for r in param_rows}
    for req_param in ("reassignment_budget_K", "conflict_window_delta_t"):
        if req_param not in param_map:
            raise ValueError(f"Missing shift parameter '{req_param}' in {fp('shift_parameters')}")
    k_val = int(param_map["reassignment_budget_K"])
    dt_val = int(param_map["conflict_window_delta_t"])
    if k_val < 0 or dt_val < 0:
        raise ValueError(f"Shift parameters must be non-negative (got K={k_val}, delta_t={dt_val})")
    params = ShiftParameters(
        dataset_id=ds_id,
        reassignment_budget_k=k_val,
        conflict_window_delta_t=dt_val,
    )

    # 2. Hull registry
    hull_rows = _read_csv(fp("hull_registry"))
    hull_classes: Dict[str, str] = {
        r["hull_id"].strip(): r["vessel_class"].strip() for r in hull_rows
    }

    # 3. Berths (symmetrize conflicting_berths defensively)
    berth_rows = _read_csv(fp("berths"))
    if not berth_rows:
        raise ValueError(f"No berths found in {fp('berths')}")
    known_berth_ids = {r["berth_id"].strip() for r in berth_rows}
    raw_conflicts: Dict[str, set] = {}
    berth_order: List[str] = []
    for r in berth_rows:
        bid = r["berth_id"].strip()
        if bid in raw_conflicts:
            raise ValueError(f"Duplicate berth_id '{bid}' in {fp('berths')}")
        berth_order.append(bid)
        raw_conflicts[bid] = set()

    for r in berth_rows:
        bid = r["berth_id"].strip()
        for c_bid in _parse_pipe_set(r["conflicting_berths"]):
            if c_bid == bid:
                continue
            if c_bid not in known_berth_ids:
                raise ValueError(f"Berth '{bid}' references unknown conflicting berth '{c_bid}'")
            raw_conflicts[bid].add(c_bid)
            raw_conflicts[c_bid].add(bid)

    berths: Dict[str, Berth] = {}
    for r in berth_rows:
        bid = r["berth_id"].strip()
        berths[bid] = Berth(
            berth_id=bid,
            pier_sector=r["pier_sector"].strip(),
            conflicting_berths=frozenset(raw_conflicts[bid]),
            allowed_vessel_classes=_parse_pipe_set(r["allowed_vessel_classes"]),
            primary_channel=r["primary_channel"].strip(),
            designated_corridors=_parse_pipe_set(r["designated_corridors"]),
            mandatory_occupancy=r["mandatory_occupancy"].strip() in {"1", "true", "True", "YES"},
        )

    # 4. Channel transit times
    tt_rows = _read_csv(fp("channel_transit_times"))
    transit_times: Dict[Tuple[str, str], int] = {}
    for r in tt_rows:
        bid = r["berth_id"].strip()
        cid = r["channel_id"].strip()
        if bid not in berths:
            raise ValueError(f"Transit matrix references unknown berth '{bid}'")
        transit_times[(bid, cid)] = int(r["transit_time_min"])

    # 5. Baseline roster & locks
    base_rows = _read_csv(fp("baseline_berthing_roster"))
    baseline_map: Dict[str, str] = {}
    for r in base_rows:
        vid = r["voyage_id"].strip()
        bid = r["baseline_berth_id"].strip()
        if bid not in berths:
            raise ValueError(f"Baseline roster assigns '{vid}' to unknown berth '{bid}'")
        baseline_map[vid] = bid

    lock_rows = _read_csv(fp("harbour_master_locks"))
    lock_map: Dict[str, Tuple[str, str]] = {}
    for r in lock_rows:
        vid = r["voyage_id"].strip()
        bid = r["locked_berth_id"].strip()
        if bid not in berths:
            raise ValueError(f"Harbour Master lock assigns '{vid}' to unknown berth '{bid}'")
        lock_map[vid] = (bid, r.get("lock_reason", "").strip())

    # 6. Voyages
    voyage_rows = _read_csv(fp("voyages"))
    if not voyage_rows:
        raise ValueError(f"No voyages found in {fp('voyages')}")
    voyages: Dict[str, Voyage] = {}
    voyage_order: List[str] = []
    for r in voyage_rows:
        vid = r["voyage_id"].strip()
        if vid in voyages:
            raise ValueError(f"Duplicate voyage_id '{vid}' in {fp('voyages')}")
        voyage_order.append(vid)
        hull_id = r["hull_id"].strip()
        if hull_id not in hull_classes:
            raise ValueError(f"Voyage '{vid}' references unknown hull_id '{hull_id}'")
        if vid not in baseline_map:
            raise ValueError(f"Voyage '{vid}' missing from {fp('baseline_berthing_roster')}")
        ch = r["assigned_channel"].strip()
        for bid in berth_order:
            if (bid, ch) not in transit_times:
                raise ValueError(f"Missing transit time entry for ({bid}, {ch}) in {fp('channel_transit_times')}")
        corr_raw = r["trade_corridor"].strip()
        trade_corr = None if (not corr_raw or corr_raw.upper() == "NONE") else corr_raw
        locked_berth_id, lock_reason = lock_map.get(vid, (None, None))
        voyages[vid] = Voyage(
            voyage_id=vid,
            origin_port=r["origin_port"].strip(),
            destination_port=r["destination_port"].strip(),
            trade_corridor=trade_corr,
            hull_id=hull_id,
            vessel_class=hull_classes[hull_id],
            assigned_channel=ch,
            scheduled_departure=r["scheduled_departure"].strip(),
            depart_min_from_00=int(r["depart_min_from_00"]),
            cargo_units=int(r["cargo_units"]),
            baseline_berth_id=baseline_map[vid],
            locked_berth_id=locked_berth_id,
            lock_reason=lock_reason,
        )

    for locked_vid in lock_map:
        if locked_vid not in voyages:
            raise ValueError(f"Harbour Master lock references unknown voyage_id '{locked_vid}'")

    # 7. Optional Round-2 telemetry tables
    transfer_links = _read_csv(fp("berth_transfer_links"), required=False)
    transfer_houses = _read_csv(fp("transfer_houses"), required=False)

    return Dataset(
        dataset_id=ds_id,
        params=params,
        berths=berths,
        voyages=voyages,
        transit_times=transit_times,
        berth_order=berth_order,
        voyage_order=voyage_order,
        transfer_links=transfer_links,
        transfer_houses=transfer_houses,
    )
