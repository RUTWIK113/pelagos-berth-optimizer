"""Core data structures for the Pelagos Berth Reassignment Optimizer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple


@dataclass(frozen=True)
class ShiftParameters:
    dataset_id: str
    reassignment_budget_k: int
    conflict_window_delta_t: int


@dataclass(frozen=True)
class Berth:
    berth_id: str
    pier_sector: str
    conflicting_berths: FrozenSet[str]
    allowed_vessel_classes: FrozenSet[str]
    primary_channel: str
    designated_corridors: FrozenSet[str]  # Empty frozenset represents 'NONE' (general-purpose)
    mandatory_occupancy: bool


@dataclass(frozen=True)
class Voyage:
    voyage_id: str
    origin_port: str
    destination_port: str
    trade_corridor: Optional[str]  # None represents 'NONE' (unregulated)
    hull_id: str
    vessel_class: str
    assigned_channel: str
    scheduled_departure: str
    depart_min_from_00: int
    cargo_units: int
    baseline_berth_id: str
    locked_berth_id: Optional[str] = None
    lock_reason: Optional[str] = None


@dataclass
class Dataset:
    dataset_id: str
    params: ShiftParameters
    berths: Dict[str, Berth]
    voyages: Dict[str, Voyage]
    transit_times: Dict[Tuple[str, str], int]  # (berth_id, channel_id) -> min (-1 if barred)
    berth_order: List[str] = field(default_factory=list)
    voyage_order: List[str] = field(default_factory=list)
    transfer_links: List[dict] = field(default_factory=list)
    transfer_houses: List[dict] = field(default_factory=list)


@dataclass
class RuleCheckItem:
    rule_name: str
    passed: bool
    details: str
    violations: List[str] = field(default_factory=list)


@dataclass
class LegacyWaiverItem:
    category: str
    voyages: List[str]
    description: str


@dataclass
class VerificationReport:
    is_feasible: bool
    total_transit_time: int
    baseline_transit_time: int
    savings_min: int
    savings_pct: float
    reassignments_used: int
    budget_k: int
    corridor_mode: str
    strict_lt: bool
    checks: List[RuleCheckItem]
    legacy_waivers: List[LegacyWaiverItem]
    corridor_preference_mismatches: List[str]


@dataclass
class SolverResult:
    algorithm: str
    status: str
    is_optimal: bool
    assignments: Dict[str, str]  # voyage_id -> berth_id
    total_transit_time: int
    lower_bound: Optional[float]
    optimality_gap_pct: Optional[float]
    reassignments_used: int
    runtime_ms: float
    verification: Optional[VerificationReport] = None
    notes: str = ""
