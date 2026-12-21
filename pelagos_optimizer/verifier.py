"""Independent rule verification and baseline audit engine."""
from __future__ import annotations

from typing import Dict, List, Optional

from .models import Dataset, LegacyWaiverItem, RuleCheckItem, VerificationReport


def verify_roster(
    dataset: Dataset,
    assignments: Dict[str, str],
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
) -> VerificationReport:
    """Independently verify a proposed berthing roster against every rule in PS.pdf."""
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t

    if k_limit < 0:
        raise ValueError(f"budget_k must be non-negative (got {k_limit})")
    if dt_limit < 0:
        raise ValueError(f"delta_t must be non-negative (got {dt_limit})")
    if corridor_mode not in ("general_purpose_none", "strict_certified_only"):
        raise ValueError(f"Unknown corridor_mode: {corridor_mode}")

    checks: List[RuleCheckItem] = []
    waivers: List[LegacyWaiverItem] = []
    pref_mismatches: List[str] = []

    # 1. Completeness
    missing = [vid for vid in dataset.voyage_order if vid not in assignments]
    unknown_berths = [
        f"{vid}->{bid}" for vid, bid in assignments.items() if bid not in dataset.berths
    ]
    extra_voyages = [vid for vid in assignments if vid not in dataset.voyages]
    comp_ok = (not missing) and (not unknown_berths) and (not extra_voyages)
    checks.append(
        RuleCheckItem(
            rule_name="Roster Completeness",
            passed=comp_ok,
            details=f"{len(assignments)}/{len(dataset.voyage_order)} voyages mapped to valid berths",
            violations=missing + unknown_berths + extra_voyages,
        )
    )

    if not comp_ok:
        return VerificationReport(
            is_feasible=False,
            total_transit_time=-1,
            baseline_transit_time=-1,
            savings_min=0,
            savings_pct=0.0,
            reassignments_used=0,
            budget_k=k_limit,
            corridor_mode=corridor_mode,
            strict_lt=strict_lt,
            checks=checks,
            legacy_waivers=waivers,
            corridor_preference_mismatches=pref_mismatches,
        )

    # 2. Reassignment Budget K
    reassigned = [
        vid for vid in dataset.voyage_order if assignments[vid] != dataset.voyages[vid].baseline_berth_id
    ]
    budget_ok = len(reassigned) <= k_limit
    checks.append(
        RuleCheckItem(
            rule_name="Reassignment Budget (K)",
            passed=budget_ok,
            details=f"{len(reassigned)} of {k_limit} permitted reassignments used",
            violations=[] if budget_ok else [f"Used {len(reassigned)} > K={k_limit}: {', '.join(reassigned)}"],
        )
    )

    # 3. Harbour Master Locks
    lock_violations = []
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        if v.locked_berth_id is not None and assignments[vid] != v.locked_berth_id:
            lock_violations.append(f"{vid} locked to {v.locked_berth_id} ({v.lock_reason}), got {assignments[vid]}")
    checks.append(
        RuleCheckItem(
            rule_name="Harbour Master Locks",
            passed=len(lock_violations) == 0,
            details="All locked voyages remain on mandatory locked berths" if not lock_violations else "Lock violation",
            violations=lock_violations,
        )
    )

    # 4. Berth Exclusivity
    berth_occupants: Dict[str, List[str]] = {bid: [] for bid in dataset.berth_order}
    for vid in dataset.voyage_order:
        berth_occupants[assignments[vid]].append(vid)

    excl_violations = []
    for bid, occ_vids in berth_occupants.items():
        if len(occ_vids) > 1:
            all_untouched = all(assignments[v] == dataset.voyages[v].baseline_berth_id for v in occ_vids)
            if all_untouched:
                waivers.append(
                    LegacyWaiverItem(
                        category="Berth Exclusivity",
                        voyages=occ_vids,
                        description=f"Untouched voyages {', '.join(occ_vids)} share baseline berth {bid}",
                    )
                )
            else:
                excl_violations.append(f"Berth {bid} double-booked by {', '.join(occ_vids)}")
    checks.append(
        RuleCheckItem(
            rule_name="Berth Exclusivity",
            passed=len(excl_violations) == 0,
            details="At most 1 vessel per berth" if not excl_violations else "Multiple vessels share a berth",
            violations=excl_violations,
        )
    )

    # 5. Mandatory Berth Occupancy
    mand_violations = []
    for bid in dataset.berth_order:
        b = dataset.berths[bid]
        if b.mandatory_occupancy and len(berth_occupants[bid]) == 0:
            mand_violations.append(f"Mandatory berth {bid} ({b.pier_sector}) is idle")
    checks.append(
        RuleCheckItem(
            rule_name="Mandatory Berth Occupancy",
            passed=len(mand_violations) == 0,
            details="All mandatory flagship berths occupied" if not mand_violations else "Idle mandatory berth",
            violations=mand_violations,
        )
    )

    # 6. Channel Routing (no -1 transit times)
    chan_violations = []
    total_tt = 0
    base_tt = 0
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        bid = assignments[vid]
        t_new = dataset.transit_times.get((bid, v.assigned_channel), -1)
        t_old = dataset.transit_times.get((v.baseline_berth_id, v.assigned_channel), -1)
        if t_new < 0:
            chan_violations.append(f"{vid} at {bid} cannot route to {v.assigned_channel} (transit=-1)")
        else:
            total_tt += t_new
        if t_old >= 0:
            base_tt += t_old
    checks.append(
        RuleCheckItem(
            rule_name="Channel Routing Clearance",
            passed=len(chan_violations) == 0,
            details="All voyages have cleared channel routes (transit != -1)" if not chan_violations else "Prohibited channel route",
            violations=chan_violations,
        )
    )

    # 7. Vessel Class Compatibility
    vc_violations = []
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        bid = assignments[vid]
        b = dataset.berths[bid]
        ok = (not b.allowed_vessel_classes) or (v.vessel_class in b.allowed_vessel_classes)
        if not ok:
            if bid == v.baseline_berth_id:
                waivers.append(
                    LegacyWaiverItem(
                        category="Vessel Class",
                        voyages=[vid],
                        description=f"{vid} ({v.vessel_class}) untouched at incompatible berth {bid}",
                    )
                )
            else:
                vc_violations.append(f"{vid} ({v.vessel_class}) reassigned to {bid} (allows {'|'.join(sorted(b.allowed_vessel_classes))})")
    checks.append(
        RuleCheckItem(
            rule_name="Vessel Class Compatibility",
            passed=len(vc_violations) == 0,
            details="All reassigned vessels match berth fender/draft certifications" if not vc_violations else "Vessel class mismatch",
            violations=vc_violations,
        )
    )

    # 8. Trade Corridor Eligibility (+ Soft Preference tracking)
    corr_violations = []
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        bid = assignments[vid]
        b = dataset.berths[bid]
        if v.trade_corridor is None:
            if b.designated_corridors:
                pref_mismatches.append(
                    f"{vid} (general NONE) occupies specialized berth {bid} ({'|'.join(sorted(b.designated_corridors))})"
                )
            continue
        if corridor_mode == "general_purpose_none":
            eligible = (not b.designated_corridors) or (v.trade_corridor in b.designated_corridors)
        else:
            eligible = v.trade_corridor in b.designated_corridors

        if not eligible:
            b_label = "|".join(sorted(b.designated_corridors)) if b.designated_corridors else "NONE"
            if bid == v.baseline_berth_id:
                waivers.append(
                    LegacyWaiverItem(
                        category="Trade Corridor",
                        voyages=[vid],
                        description=f"{vid} ({v.trade_corridor}) untouched at uncertified berth {bid} ({b_label})",
                    )
                )
            else:
                corr_violations.append(f"{vid} ({v.trade_corridor}) reassigned to {bid} ({b_label})")
    checks.append(
        RuleCheckItem(
            rule_name=f"Trade Corridor Eligibility ({corridor_mode})",
            passed=len(corr_violations) == 0,
            details="All reassigned voyages satisfy regulated corridor rules" if not corr_violations else "Corridor eligibility violation",
            violations=corr_violations,
        )
    )

    # 9. Turning-Basin Non-Conflict
    tb_violations = []
    n_v = len(dataset.voyage_order)
    for i in range(n_v):
        for j in range(i + 1, n_v):
            uid = dataset.voyage_order[i]
            vid = dataset.voyage_order[j]
            u = dataset.voyages[uid]
            v = dataset.voyages[vid]
            diff = abs(u.depart_min_from_00 - v.depart_min_from_00)
            overlaps = (diff < dt_limit) if strict_lt else (diff <= dt_limit)
            if not overlaps:
                continue
            bu_id = assignments[uid]
            bv_id = assignments[vid]
            bu = dataset.berths[bu_id]
            bv = dataset.berths[bv_id]
            if bv_id in bu.conflicting_berths or bu_id in bv.conflicting_berths:
                both_untouched = (bu_id == u.baseline_berth_id) and (bv_id == v.baseline_berth_id)
                if both_untouched:
                    waivers.append(
                        LegacyWaiverItem(
                            category="Turning-Basin Conflict",
                            voyages=[uid, vid],
                            description=(
                                f"Untouched pair {uid} ({bu_id}, {u.scheduled_departure}) & "
                                f"{vid} ({bv_id}, {v.scheduled_departure}) within {diff} min < {dt_limit} min"
                            ),
                        )
                    )
                else:
                    tb_violations.append(
                        f"{uid} ({bu_id}, t={u.depart_min_from_00}) conflicts with "
                        f"{vid} ({bv_id}, t={v.depart_min_from_00}), gap={diff} min (< {dt_limit})"
                    )
    checks.append(
        RuleCheckItem(
            rule_name=f"Turning-Basin Safety (dt={dt_limit} min)",
            passed=len(tb_violations) == 0,
            details="No non-waived overlapping departures on conflicting berths" if not tb_violations else "Turning-basin conflict",
            violations=tb_violations,
        )
    )

    is_feasible = all(c.passed for c in checks)
    if chan_violations:
        total_tt = -1
        savings = 0
        savings_pct = 0.0
    else:
        savings = base_tt - total_tt
        savings_pct = (savings / base_tt * 100.0) if base_tt > 0 else 0.0

    return VerificationReport(
        is_feasible=is_feasible,
        total_transit_time=total_tt,
        baseline_transit_time=base_tt,
        savings_min=savings,
        savings_pct=round(savings_pct, 2),
        reassignments_used=len(reassigned),
        budget_k=k_limit,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
        checks=checks,
        legacy_waivers=waivers,
        corridor_preference_mismatches=pref_mismatches,
    )
