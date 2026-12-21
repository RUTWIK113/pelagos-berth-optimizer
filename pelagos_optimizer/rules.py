"""Shared domain rule predicates for solver construction."""
from __future__ import annotations

from typing import Optional

from .models import Berth, Dataset, Voyage


def is_corridor_eligible(
    voyage: Voyage,
    berth: Berth,
    corridor_mode: str = "general_purpose_none",
) -> bool:
    """Check hard trade-corridor eligibility for a voyage-berth pair."""
    if voyage.trade_corridor is None:
        return True
    if corridor_mode == "general_purpose_none":
        if not berth.designated_corridors:
            return True
        return voyage.trade_corridor in berth.designated_corridors
    if corridor_mode == "strict_certified_only":
        return voyage.trade_corridor in berth.designated_corridors
    raise ValueError(f"Unknown corridor_mode: {corridor_mode}")


def is_unary_feasible(
    dataset: Dataset,
    voyage: Voyage,
    berth: Berth,
    corridor_mode: str = "general_purpose_none",
) -> bool:
    """Check whether assigning a voyage to a berth satisfies all strict unary rules."""
    if voyage.locked_berth_id is not None and berth.berth_id != voyage.locked_berth_id:
        return False
    t = dataset.transit_times.get((berth.berth_id, voyage.assigned_channel), -1)
    if t < 0:
        return False
    if berth.allowed_vessel_classes and voyage.vessel_class not in berth.allowed_vessel_classes:
        return False
    if not is_corridor_eligible(voyage, berth, corridor_mode=corridor_mode):
        return False
    return True


def is_assignment_allowed(
    dataset: Dataset,
    voyage: Voyage,
    berth: Berth,
    corridor_mode: str = "general_purpose_none",
) -> bool:
    """Check whether (voyage -> berth) is allowed, accounting for legacy waivers on baseline."""
    if voyage.locked_berth_id is not None:
        return berth.berth_id == voyage.locked_berth_id
    t = dataset.transit_times.get((berth.berth_id, voyage.assigned_channel), -1)
    if t < 0:
        return False
    if berth.berth_id == voyage.baseline_berth_id:
        return True  # Untouched legacy assignment waived from unary class/corridor rules
    return is_unary_feasible(dataset, voyage, berth, corridor_mode=corridor_mode)


def voyages_overlap(u: Voyage, v: Voyage, delta_t: int, strict_lt: bool = True) -> bool:
    diff = abs(u.depart_min_from_00 - v.depart_min_from_00)
    return diff < delta_t if strict_lt else diff <= delta_t


def pair_conflicts(
    u: Voyage,
    b_u: Berth,
    v: Voyage,
    b_v: Berth,
    delta_t: int,
    strict_lt: bool = True,
) -> bool:
    """Check if placing (u at b_u) and (v at b_v) violates turning-basin or exclusivity rules, respecting legacy waivers."""
    if u.voyage_id == v.voyage_id:
        return False
    both_untouched = (b_u.berth_id == u.baseline_berth_id) and (b_v.berth_id == v.baseline_berth_id)
    if both_untouched:
        return False
    if b_u.berth_id == b_v.berth_id:
        return True
    if b_v.berth_id in b_u.conflicting_berths or b_u.berth_id in b_v.conflicting_berths:
        if voyages_overlap(u, v, delta_t, strict_lt=strict_lt):
            return True
    return False
