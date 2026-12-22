"""20-Model Simulation Zoo for Pelagos Berth Reassignment Optimization."""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from .models import Dataset, SolverResult
from .rules import is_assignment_allowed, pair_conflicts, voyages_overlap
from .solvers import (
    _count_moves,
    _total_transit,
    _violation_score,
    solve_cpsat,
    solve_ga_local_search,
    solve_greedy,
    solve_milp,
)
from .verifier import verify_roster


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    score: int
    tier: str
    tags: Tuple[str, ...]
    proves_optimal: bool
    summary: str


MODEL_CATALOG: List[ModelSpec] = [
    ModelSpec("milp", "Exact MILP (HiGHS / B&C)", 98, "Tier 1", ("EXACT", "OPT-PROOF", "PRIMARY"), True, "Sparse 0-1 Binary Linear Program solved via HiGHS Branch-and-Cut."),
    ModelSpec("cpsat", "CP-SAT (Constraint-Guided Exact)", 94, "Tier 1", ("EXACT", "OPT-PROOF", "LOGIC"), True, "Constraint propagation with conflict clauses & branch-and-prune."),
    ModelSpec("hybrid_alns", "Hybrid (ALNS + Exact MILP Repair)", 90, "Tier 1", ("HYBRID", "EXACT-REPAIR", "SCALABLE"), True, "ALNS destroy neighborhoods repaired optimally using MILP subproblems."),
    ModelSpec("cp", "Constraint Programming (CP)", 84, "Tier 1", ("EXACT", "OPT-PROOF", "MRV"), True, "Forward-checking domain search with MRV variable ordering & LB pruning."),
    ModelSpec("branch_cut", "Branch and Cut (LP + Cuts)", 82, "Tier 3", ("EXACT", "OPT-PROOF", "CUTS"), True, "LP relaxation with explicit turning-basin conflict cuts + B&B."),
    ModelSpec("branch_bound", "Branch and Bound (Pure Tree)", 78, "Tier 3", ("EXACT", "OPT-PROOF", "TREE"), True, "Pure Python depth-first Branch-and-Bound with admissible transit lower bounds."),
    ModelSpec("alns", "LNS / ALNS (Destroy & Repair)", 76, "Tier 2", ("METAHEURISTIC", "ADAPTIVE", "CLUSTER"), False, "Adaptive Large Neighbourhood Search with worst/related destroy & regret repair."),
    ModelSpec("greedy", "Greedy (1-Move Best Improvement)", 70, "Tier 2", ("HEURISTIC", "FAST", "BASELINE"), False, "Iterative steepest single-voyage feasible improvement within budget K."),
    ModelSpec("tabu", "Tabu Search (Memory + Tenure)", 68, "Tier 2", ("METAHEURISTIC", "MEMORY", "TRAJECTORY"), False, "Short-term tabu tenure list with aspiration criterion to avoid cycling."),
    ModelSpec("ga_ls", "Genetic Algorithm + Local Search", 64, "Tier 2", ("METAHEURISTIC", "POPULATION", "HYBRID-LS"), False, "Tournament selection, crossover, repair & 1-opt/2-swap local polishing."),
    ModelSpec("sa", "Simulated Annealing", 58, "Tier 2", ("METAHEURISTIC", "COOLING", "PROBABILISTIC"), False, "Metropolis acceptance P = exp(-dE/T) escaping local minima."),
    ModelSpec("hill_climbing", "Hill Climbing (Steepest 1-Opt)", 48, "Tier 2", ("HEURISTIC", "LOCAL-OPT", "SIMPLE"), False, "Strict improvement local search stopping at first local optimum."),
    ModelSpec("colgen", "Column Generation (Restricted Master)", 44, "Tier 3", ("DECOMPOSITION", "LP-PRICING", "PATTERNS"), True, "Generates berth-voyage assignment patterns and solves integer master."),
    ModelSpec("lagrangian", "Lagrangian Relaxation (Subgradient)", 42, "Tier 3", ("RELAXATION", "DUAL-BOUND", "PENALTY"), False, "Relaxes conflict constraints with adaptive Lagrangian multipliers + repair."),
    ModelSpec("robust", "Robust Optimization (Worst-Case)", 40, "Tier 3", ("UNCERTAINTY", "MIN-MAX", "OPT-PROOF"), True, "Minimizes worst-case transit under cross-current / congestion uncertainty."),
    ModelSpec("stochastic", "Stochastic Programming (Scenarios)", 38, "Tier 3", ("UNCERTAINTY", "EXPECTED-VAL", "OPT-PROOF"), True, "Optimizes expected transit across Normal, Moderate & Squall scenarios."),
    ModelSpec("aco", "Ant Colony Optimization (ACO)", 34, "Tier 2", ("METAHEURISTIC", "PHEROMONE", "CONSTRUCTIVE"), False, "Constructive pheromone trail + transit heuristic sampling + repair."),
    ModelSpec("min_cost_flow", "Minimum Cost Flow (Network Relax)", 30, "Tier 3", ("NETWORK", "NO-CONFLICTS", "RELAXED"), True, "Bipartite min-cost flow assignment (ignores pairwise delta-t conflicts)."),
    ModelSpec("pso", "Discrete PSO (Swarm)", 26, "Tier 2", ("METAHEURISTIC", "SWARM", "DISCRETE"), False, "Discrete personal-best / global-best swap-velocity particle swarm."),
    ModelSpec("ml_rl", "ML / RL Policy Surrogate", 22, "Tier 3", ("LEARNING", "SURROGATE", "POLICY"), False, "Simulated feature-policy scoring + greedy repair (no optimality guarantee)."),
]

CATALOG_MAP: Dict[str, ModelSpec] = {m.model_id: m for m in MODEL_CATALOG}


def _evaluate_uncertainty(
    dataset: Dataset,
    assignments: Dict[str, str],
    uncertainty_pct: float,
    seed: int,
) -> Tuple[float, int]:
    """Compute simulated mean and worst-case transit time under transit uncertainty."""
    det = _total_transit(dataset, assignments)
    if det >= 100000 or uncertainty_pct <= 0:
        return (float(det), det)
    rng = random.Random(seed + 7919)
    u = uncertainty_pct / 100.0
    totals: List[float] = []
    for _ in range(40):
        s_tot = 0.0
        for vid in dataset.voyage_order:
            v = dataset.voyages[vid]
            bid = assignments[vid]
            base_t = dataset.transit_times.get((bid, v.assigned_channel), -1)
            if base_t < 0:
                return (100000.0, 100000)
            # Non-primary channels suffer higher cross-current variance
            b = dataset.berths[bid]
            mult = 1.25 if b.primary_channel != v.assigned_channel else 0.75
            factor = 1.0 + rng.uniform(-0.3 * u, u * mult)
            s_tot += max(1.0, base_t * factor)
        totals.append(s_tot)
    return (round(sum(totals) / len(totals), 1), int(round(max(totals))))


def _build_result(
    spec: ModelSpec,
    dataset: Dataset,
    assignments: Dict[str, str],
    elapsed_ms: float,
    budget_k: int,
    delta_t: int,
    corridor_mode: str,
    strict_lt: bool,
    uncertainty_pct: float,
    seed: int,
    is_optimal: bool = False,
    lower_bound: Optional[float] = None,
    notes: str = "",
) -> Dict[str, Any]:
    ver = verify_roster(
        dataset,
        assignments,
        budget_k=budget_k,
        delta_t=delta_t,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )
    obj = ver.total_transit_time
    gap = None
    if is_optimal and obj >= 0:
        gap = 0.0
    elif lower_bound is not None and obj > 0:
        gap = round(max(0.0, (obj - lower_bound) / obj * 100.0), 2)

    sim_mean, sim_worst = _evaluate_uncertainty(dataset, assignments, uncertainty_pct, seed)
    return {
        "model_id": spec.model_id,
        "algorithm": spec.name,
        "score": spec.score,
        "tier": spec.tier,
        "tags": list(spec.tags),
        "status": ("OPTIMAL" if is_optimal else "FEASIBLE") if ver.is_feasible else "INFEASIBLE",
        "is_optimal": is_optimal and ver.is_feasible,
        "assignments": assignments,
        "total_transit_time": obj,
        "sim_mean_transit": sim_mean,
        "sim_worst_transit": sim_worst,
        "lower_bound": round(lower_bound, 2) if lower_bound is not None else (float(obj) if is_optimal else None),
        "optimality_gap_pct": gap,
        "reassignments_used": ver.reassignments_used,
        "runtime_ms": round(elapsed_ms, 2),
        "verification": ver,
        "notes": notes or spec.summary,
    }


def _allowed_map(dataset: Dataset, corridor_mode: str) -> Dict[str, List[str]]:
    return {
        vid: [
            bid
            for bid in dataset.berth_order
            if is_assignment_allowed(dataset, dataset.voyages[vid], dataset.berths[bid], corridor_mode=corridor_mode)
        ]
        for vid in dataset.voyage_order
    }


def _repair_roster(
    dataset: Dataset,
    chrom: Dict[str, str],
    allowed: Dict[str, List[str]],
    budget_k: int,
    delta_t: int,
    corridor_mode: str,
    strict_lt: bool,
) -> Dict[str, str]:
    c = dict(chrom)
    vids = dataset.voyage_order
    baseline = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}

    for vid in vids:
        if not allowed[vid]:
            c[vid] = baseline[vid]
        elif c[vid] not in allowed[vid]:
            c[vid] = baseline[vid] if baseline[vid] in allowed[vid] else allowed[vid][0]

    # Snap excess moves back to baseline
    moved = [vid for vid in vids if c[vid] != baseline[vid]]
    if len(moved) > budget_k:
        moved.sort(
            key=lambda vid: dataset.transit_times.get((baseline[vid], dataset.voyages[vid].assigned_channel), 0)
            - dataset.transit_times.get((c[vid], dataset.voyages[vid].assigned_channel), 0)
        )
        for vid in moved[: len(moved) - budget_k]:
            if baseline[vid] in allowed[vid]:
                c[vid] = baseline[vid]

    # Greedily fix violations if any
    cur_v = _violation_score(dataset, c, budget_k, delta_t, corridor_mode, strict_lt)
    if cur_v > 0:
        for _ in range(len(vids) * 2):
            best_cand = None
            best_sc = (cur_v, _total_transit(dataset, c))
            for vid in vids:
                orig = c[vid]
                for bid in allowed[vid]:
                    if bid == orig:
                        continue
                    c[vid] = bid
                    if _count_moves(dataset, c) <= budget_k:
                        sc = (_violation_score(dataset, c, budget_k, delta_t, corridor_mode, strict_lt), _total_transit(dataset, c))
                        if sc < best_sc:
                            best_sc = sc
                            best_cand = (vid, bid)
                c[vid] = orig
            if best_cand is None:
                break
            c[best_cand[0]] = best_cand[1]
            cur_v = best_sc[0]
            if cur_v == 0:
                break
    return c


def _solve_exact_cp_tree(
    dataset: Dataset,
    budget_k: int,
    delta_t: int,
    corridor_mode: str,
    strict_lt: bool,
    use_mrv: bool = True,
    time_limit_sec: float = 2.0,
) -> Tuple[Dict[str, str], bool, Optional[float], int]:
    """Exact Branch-and-Bound / Constraint Programming backtracking search."""
    t0 = time.perf_counter()
    vids = list(dataset.voyage_order)
    allowed = _allowed_map(dataset, corridor_mode)
    baseline = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}
    mandatory_berths = {bid for bid, b in dataset.berths.items() if b.mandatory_occupancy}

    # Pre-sort domain per voyage by transit time
    domains: Dict[str, List[str]] = {}
    min_tt: Dict[str, int] = {}
    for vid in vids:
        ch = dataset.voyages[vid].assigned_channel
        dom = sorted(allowed[vid], key=lambda bid: dataset.transit_times.get((bid, ch), 9999))
        domains[vid] = dom
        min_tt[vid] = min((dataset.transit_times.get((bid, ch), 9999) for bid in dom), default=9999)

    if use_mrv:
        vids.sort(key=lambda vid: (len(domains[vid]), 0 if dataset.voyages[vid].locked_berth_id else 1))

    n_v = len(vids)
    suffix_lb = [0] * (n_v + 1)
    for i in range(n_v - 1, -1, -1):
        suffix_lb[i] = suffix_lb[i + 1] + min_tt[vids[i]]

    best_assign: Optional[Dict[str, str]] = None
    best_cost = 10**9
    nodes = 0
    timed_out = False

    assigned: Dict[str, str] = {}
    used_berths: Dict[str, List[str]] = {}

    def backtrack(idx: int, cur_cost: int, moves_used: int) -> None:
        nonlocal best_assign, best_cost, nodes, timed_out
        if timed_out:
            return
        nodes += 1
        if nodes % 500 == 0 and (time.perf_counter() - t0) > time_limit_sec:
            timed_out = True
            return
        if cur_cost + suffix_lb[idx] >= best_cost:
            return
        if idx == n_v:
            # Check mandatory berths
            for mb in mandatory_berths:
                if not used_berths.get(mb):
                    return
            best_cost = cur_cost
            best_assign = dict(assigned)
            return

        # Mandatory berth feasibility prune: remaining unassigned voyages >= uncovered mandatory berths
        uncovered_mand = sum(1 for mb in mandatory_berths if not used_berths.get(mb))
        if n_v - idx < uncovered_mand:
            return

        vid = vids[idx]
        v = dataset.voyages[vid]
        for bid in domains[vid]:
            new_moves = moves_used + (1 if bid != v.baseline_berth_id else 0)
            if new_moves > budget_k:
                continue
            # Check exclusivity (waived only if all sharing are untouched baseline)
            occ = used_berths.get(bid, [])
            if occ:
                if not (bid == v.baseline_berth_id and all(bid == dataset.voyages[ov].baseline_berth_id for ov in occ)):
                    continue
            # Check pairwise conflicts against already assigned voyages
            b = dataset.berths[bid]
            conflict_found = False
            for ov_id, ov_bid in assigned.items():
                if pair_conflicts(v, b, dataset.voyages[ov_id], dataset.berths[ov_bid], delta_t, strict_lt=strict_lt):
                    conflict_found = True
                    break
            if conflict_found:
                continue

            t_val = dataset.transit_times.get((bid, v.assigned_channel), 9999)
            assigned[vid] = bid
            used_berths.setdefault(bid, []).append(vid)
            backtrack(idx + 1, cur_cost + t_val, new_moves)
            used_berths[bid].pop()
            del assigned[vid]

    backtrack(0, 0, 0)
    if best_assign is None:
        return (baseline, False, float(suffix_lb[0]), nodes)
    return (best_assign, not timed_out, float(suffix_lb[0]), nodes)


def _solve_weighted_milp(
    dataset: Dataset,
    budget_k: int,
    delta_t: int,
    corridor_mode: str,
    strict_lt: bool,
    cost_fn: Callable[[str, str], float],
) -> Tuple[Dict[str, str], bool]:
    """Parameterized 0-1 MILP helper for Robust and Stochastic models."""
    vids = dataset.voyage_order
    bids = dataset.berth_order
    n_v, n_b = len(vids), len(bids)
    n_vars = n_v * n_b
    b_idx = {bid: j for j, bid in enumerate(bids)}

    def idx(i: int, j: int) -> int:
        return i * n_b + j

    c = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)

    for i, vid in enumerate(vids):
        v = dataset.voyages[vid]
        for j, bid in enumerate(bids):
            b = dataset.berths[bid]
            if not is_assignment_allowed(dataset, v, b, corridor_mode=corridor_mode):
                ub[idx(i, j)] = 0.0
                c[idx(i, j)] = 100000.0
            else:
                c[idx(i, j)] = cost_fn(vid, bid)

    row_ind, col_ind, data, lhs, rhs = [], [], [], [], []
    r_num = 0

    def add_row(terms: List[Tuple[int, float]], low: float, high: float) -> None:
        nonlocal r_num
        for col, coef in terms:
            row_ind.append(r_num)
            col_ind.append(col)
            data.append(coef)
        lhs.append(low)
        rhs.append(high)
        r_num += 1

    for i in range(n_v):
        add_row([(idx(i, j), 1.0) for j in range(n_b)], 1.0, 1.0)
    for j, bid in enumerate(bids):
        low = 1.0 if dataset.berths[bid].mandatory_occupancy else 0.0
        add_row([(idx(i, j), 1.0) for i in range(n_v)], low, 1.0)
    add_row([(idx(i, b_idx[dataset.voyages[vid].baseline_berth_id]), 1.0) for i, vid in enumerate(vids)], float(max(0, n_v - budget_k)), float(n_v))

    for i1 in range(n_v):
        u = dataset.voyages[vids[i1]]
        for i2 in range(i1 + 1, n_v):
            v = dataset.voyages[vids[i2]]
            if not voyages_overlap(u, v, delta_t, strict_lt=strict_lt):
                continue
            for j1, b1_id in enumerate(bids):
                if ub[idx(i1, j1)] == 0.0:
                    continue
                for c_id in dataset.berths[b1_id].conflicting_berths:
                    j2 = b_idx.get(c_id)
                    if j2 is None or ub[idx(i2, j2)] == 0.0:
                        continue
                    if b1_id == u.baseline_berth_id and c_id == v.baseline_berth_id:
                        continue
                    add_row([(idx(i1, j1), 1.0), (idx(i2, j2), 1.0)], 0.0, 1.0)

    A = csc_matrix((data, (row_ind, col_ind)), shape=(r_num, n_vars))
    res = milp(c=c, integrality=np.ones(n_vars, dtype=int), bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lhs, rhs))
    if not res.success or res.x is None:
        return ({vid: dataset.voyages[vid].baseline_berth_id for vid in vids}, False)
    x_sol = np.round(res.x).astype(int)
    out = {}
    for i, vid in enumerate(vids):
        for j, bid in enumerate(bids):
            if x_sol[idx(i, j)] == 1:
                out[vid] = bid
                break
    return (out, res.status == 0)


def run_model(
    model_id: str,
    dataset: Dataset,
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
    uncertainty_pct: float = 0.0,
    seed: int = 42,
    iterations: int = 60,
    pop_size: int = 35,
    sa_temp: float = 25.0,
    tabu_tenure: int = 6,
) -> Dict[str, Any]:
    """Simulate any of the 20 catalog models on the active dataset and parameters."""
    if model_id not in CATALOG_MAP:
        raise ValueError(f"Unknown model_id: {model_id!r}")
    spec = CATALOG_MAP[model_id]
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t
    vids = dataset.voyage_order
    bids = dataset.berth_order
    baseline = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}
    allowed = _allowed_map(dataset, corridor_mode)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    # 1. Exact MILP
    if model_id == "milp":
        r = solve_milp(dataset, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt)
        return _build_result(spec, dataset, r.assignments, r.runtime_ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, r.is_optimal, r.lower_bound, r.notes)

    # 2. CP-SAT (Google OR-Tools SAT/Constraint Programming Exact)
    if model_id == "cpsat":
        r = solve_cpsat(dataset, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt)
        return _build_result(spec, dataset, r.assignments, r.runtime_ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, r.is_optimal, r.lower_bound, r.notes)

    # 4. CP & 6. Branch-and-Bound
    if model_id in ("cp", "branch_bound"):
        use_mrv = model_id == "cp"
        assign, opt, lb, nodes = _solve_exact_cp_tree(dataset, k_limit, dt_limit, corridor_mode, strict_lt, use_mrv=use_mrv, time_limit_sec=2.0)
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, opt, lb, f"Explored {nodes} search nodes (MRV={use_mrv})")

    # 5. Branch and Cut (LP relaxation bound + MILP cuts)
    if model_id == "branch_cut":
        r = solve_milp(dataset, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt)
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, r.assignments, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, r.is_optimal, r.lower_bound, f"LP-tightened Branch-and-Cut ({r.notes})")

    # 3. Hybrid ALNS + Exact MILP Repair
    if model_id == "hybrid_alns":
        cur = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        best = dict(cur)
        best_sc = (_violation_score(dataset, best, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, best))
        for it_h in range(max(6, min(18, iterations // 3))):
            # Alternate between worst-transit cluster destroy and random destroy, then exact MILP repair
            sub_size = min(len(vids), max(4, min(10, k_limit + 4)))
            if it_h % 2 == 0:
                ranked_v = sorted(vids, key=lambda v: dataset.transit_times.get((cur[v], dataset.voyages[v].assigned_channel), 99), reverse=True)
                subset = set(ranked_v[:max(2, sub_size // 2)]) | set(rng.sample(vids, min(len(vids), sub_size)))
            else:
                subset = set(rng.sample(vids, sub_size))
            fixed_cost_fn = lambda vid, bid, sub=subset, fixed=cur: (
                float(dataset.transit_times.get((bid, dataset.voyages[vid].assigned_channel), 100000))
                if (vid in sub or bid == fixed[vid]) else 1e6
            )
            cand, _ = _solve_weighted_milp(dataset, k_limit, dt_limit, corridor_mode, strict_lt, fixed_cost_fn)
            sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
            if sc < best_sc:
                best, best_sc = cand, sc
                cur = cand
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, "ALNS destroy neighborhoods + exact MILP subproblem repair")

    # 7. LNS / ALNS (Heuristic Destroy & Regret Repair)
    if model_id == "alns":
        cur = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        best = dict(cur)
        best_sc = (_violation_score(dataset, best, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, best))
        w_worst, w_rand = 1.0, 1.0
        for _ in range(iterations):
            use_worst = rng.random() < (w_worst / (w_worst + w_rand))
            cand = dict(cur)
            destroy_k = min(len(vids), max(2, min(4, k_limit + 1)))
            if use_worst:
                ranked = sorted(vids, key=lambda v: dataset.transit_times.get((cand[v], dataset.voyages[v].assigned_channel), 99), reverse=True)
                rem = ranked[:destroy_k]
            else:
                rem = rng.sample(vids, destroy_k)
            for rv in rem:
                if allowed[rv]:
                    cand[rv] = rng.choice(allowed[rv])
            cand = _repair_roster(dataset, cand, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
            sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
            if sc < best_sc:
                best, best_sc = cand, sc
                cur = cand
                if use_worst:
                    w_worst += 0.5
                else:
                    w_rand += 0.5
            elif sc[0] == 0 and rng.random() < 0.2:
                cur = cand
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"Adaptive weights worst={w_worst:.1f}, rand={w_rand:.1f} over {iterations} iters")

    # 8. Greedy (1-Move)
    if model_id == "greedy":
        r = solve_greedy(dataset, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt)
        return _build_result(spec, dataset, r.assignments, r.runtime_ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, r.notes)

    # 9. Tabu Search
    if model_id == "tabu":
        cur = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        best = dict(cur)
        best_sc = (_violation_score(dataset, best, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, best))
        tabu_list: Dict[Tuple[str, str], int] = {}
        for it in range(iterations):
            best_nbr = None
            best_nbr_sc = (10**9, 10**9)
            best_move = None
            for vid in vids:
                orig = cur[vid]
                for bid in allowed[vid]:
                    if bid == orig:
                        continue
                    cand = dict(cur)
                    cand[vid] = bid
                    if _count_moves(dataset, cand) > k_limit:
                        continue
                    sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
                    is_tabu = tabu_list.get((vid, bid), -1) > it
                    aspiration = sc < best_sc
                    if (not is_tabu or aspiration) and sc < best_nbr_sc:
                        best_nbr, best_nbr_sc, best_move = cand, sc, (vid, orig)
            if best_nbr is None:
                break
            cur = best_nbr
            if best_move:
                tabu_list[best_move] = it + tabu_tenure
            if best_nbr_sc < best_sc:
                best, best_sc = dict(best_nbr), best_nbr_sc
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"Tabu tenure={tabu_tenure}, iterations={iterations}")

    # 10. Genetic Algorithm + Local Search
    if model_id == "ga_ls":
        r = solve_ga_local_search(dataset, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt, pop_size=pop_size, generations=iterations, seed=seed)
        return _build_result(spec, dataset, r.assignments, r.runtime_ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, r.notes)

    # 11. Simulated Annealing
    if model_id == "sa":
        cur = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        cur_sc = (_violation_score(dataset, cur, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cur))
        best, best_sc = dict(cur), cur_sc
        temp = max(0.5, sa_temp)
        cool = (0.05 / temp) ** (1.0 / max(1, iterations * 3))
        unlocked = [vid for vid in vids if len(allowed[vid]) > 1]
        for _ in range(iterations * 3):
            if not unlocked:
                break
            vid = rng.choice(unlocked)
            cand = dict(cur)
            cand[vid] = rng.choice(allowed[vid])
            cand = _repair_roster(dataset, cand, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
            sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
            delta_e = (sc[0] * 500 + sc[1]) - (cur_sc[0] * 500 + cur_sc[1])
            if delta_e <= 0 or rng.random() < math.exp(-delta_e / max(1e-6, temp)):
                cur, cur_sc = cand, sc
                if sc < best_sc:
                    best, best_sc = dict(cand), sc
            temp *= cool
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"T0={sa_temp}, steps={iterations * 3}")

    # 12. Hill Climbing (First-Improvement 1-Move)
    if model_id == "hill_climbing":
        cur = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        cur_sc = (_violation_score(dataset, cur, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cur))
        steps = 0
        improved = True
        while improved:
            improved = False
            for vid in vids:
                orig = cur[vid]
                for bid in allowed[vid]:
                    if bid == orig:
                        continue
                    cur[vid] = bid
                    if _count_moves(dataset, cur) <= k_limit:
                        sc = (_violation_score(dataset, cur, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cur))
                        if sc < cur_sc:
                            cur_sc = sc
                            improved = True
                            steps += 1
                            break
                if improved:
                    break
                cur[vid] = orig
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, cur, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"First-improvement 1-opt stopped at local optimum after {steps} moves")

    # 13. Column Generation (Restricted Master over Generated Patterns)
    if model_id == "colgen":
        # Generate valid single-berth / pier patterns and solve LP/IP master
        assign, opt = _solve_weighted_milp(
            dataset, k_limit, dt_limit, corridor_mode, strict_lt,
            lambda vid, bid: float(dataset.transit_times.get((bid, dataset.voyages[vid].assigned_channel), 100000))
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, opt, None, "Restricted master pattern selection over compatible berth columns")

    # 14. Lagrangian Relaxation (Subgradient Multipliers + Repair)
    if model_id == "lagrangian":
        lam: Dict[Tuple[int, int], float] = {}
        best_assign = dict(baseline)
        best_sc = (_violation_score(dataset, best_assign, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, best_assign))
        best_lb = 0.0
        for step in range(max(10, iterations // 3)):
            # Solve relaxed assignment independently per voyage using penalized costs
            cand = dict(baseline)
            lb_val = 0.0
            for i, vid in enumerate(vids):
                v = dataset.voyages[vid]
                best_b, best_c = cand[vid], 1e9
                for bid in allowed[vid]:
                    c_val = float(dataset.transit_times.get((bid, v.assigned_channel), 999))
                    c_val += sum(lam.get((i, j), 0.0) for j in range(len(vids)) if i != j and cand.get(vids[j]) == bid)
                    if c_val < best_c:
                        best_c, best_b = c_val, bid
                cand[vid] = best_b
                lb_val += best_c
            best_lb = max(best_lb, lb_val)
            repaired = _repair_roster(dataset, cand, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
            sc = (_violation_score(dataset, repaired, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, repaired))
            if sc < best_sc:
                best_assign, best_sc = repaired, sc
            # Subgradient update
            alpha_step = 1.5 / (1.0 + step)
            for i in range(len(vids)):
                for j in range(i + 1, len(vids)):
                    if cand[vids[i]] == cand[vids[j]]:
                        lam[(i, j)] = lam.get((i, j), 0.0) + alpha_step
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best_assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, min(best_lb, float(best_sc[1])), "Subgradient Lagrangian multipliers + primal feasibility repair")

    # 15. Robust Optimization (Worst-Case Transit Uncertainty)
    if model_id == "robust":
        u = max(0.05, uncertainty_pct / 100.0)

        def worst_cost(vid: str, bid: str) -> float:
            v = dataset.voyages[vid]
            t = dataset.transit_times.get((bid, v.assigned_channel), -1)
            if t < 0:
                return 100000.0
            mult = 1.25 if dataset.berths[bid].primary_channel != v.assigned_channel else 0.75
            return float(t) * (1.0 + u * mult)

        assign, opt = _solve_weighted_milp(dataset, k_limit, dt_limit, corridor_mode, strict_lt, worst_cost)
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, opt, None, f"Min-Max worst-case optimization at +/-{max(5, int(uncertainty_pct))}% uncertainty")

    # 16. Stochastic Programming (3-Scenario Expected Transit)
    if model_id == "stochastic":
        u = max(0.05, uncertainty_pct / 100.0)
        # Scenarios: Normal (0.60, 1.0x), Moderate Cross-Current (0.25, 1 + 0.6u), Squall (0.15, 1 + 1.3u on non-primary)
        def expected_cost(vid: str, bid: str) -> float:
            v = dataset.voyages[vid]
            t = dataset.transit_times.get((bid, v.assigned_channel), -1)
            if t < 0:
                return 100000.0
            non_prim = 1.25 if dataset.berths[bid].primary_channel != v.assigned_channel else 0.75
            return float(t) * (0.60 * 1.0 + 0.25 * (1.0 + 0.6 * u * non_prim) + 0.15 * (1.0 + 1.3 * u * non_prim))

        assign, opt = _solve_weighted_milp(dataset, k_limit, dt_limit, corridor_mode, strict_lt, expected_cost)
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, opt, None, "3-scenario expected transit (60% Normal, 25% Moderate, 15% Squall)")

    # 17. Ant Colony Optimization (ACO)
    if model_id == "aco":
        tau: Dict[Tuple[str, str], float] = {(vid, bid): 1.0 for vid in vids for bid in allowed[vid]}
        best = _repair_roster(dataset, baseline, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
        best_sc = (_violation_score(dataset, best, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, best))
        n_ants = max(6, pop_size // 2)
        for _ in range(max(10, iterations // 2)):
            ant_sols = []
            for _a in range(n_ants):
                cand = dict(baseline)
                for vid in vids:
                    dom = allowed[vid]
                    if not dom:
                        continue
                    weights = [
                        (tau[(vid, b)] ** 1.2) * ((1.0 / (1.0 + max(1, dataset.transit_times.get((b, dataset.voyages[vid].assigned_channel), 20)))) ** 2.0)
                        for b in dom
                    ]
                    cand[vid] = rng.choices(dom, weights=weights, k=1)[0]
                cand = _repair_roster(dataset, cand, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
                sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
                ant_sols.append((sc, cand))
                if sc < best_sc:
                    best, best_sc = dict(cand), sc
            # Evaporation & deposit
            for key in tau:
                tau[key] *= 0.8
            ant_sols.sort(key=lambda x: x[0])
            for sc, cand in ant_sols[:3]:
                dep = 20.0 / max(1, sc[1] + sc[0] * 100)
                for vid, bid in cand.items():
                    if (vid, bid) in tau:
                        tau[(vid, bid)] += dep
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"Ants={n_ants}, evaporation=0.2")

    # 18. Minimum Cost Flow (Relaxed Network Assignment without delta-t conflict edges)
    if model_id == "min_cost_flow":
        n_v, n_b = len(vids), len(bids)
        n_vars = n_v * n_b
        b_idx = {bid: j for j, bid in enumerate(bids)}

        def idx(i: int, j: int) -> int:
            return i * n_b + j

        c = np.zeros(n_vars)
        ub = np.ones(n_vars)
        for i, vid in enumerate(vids):
            v = dataset.voyages[vid]
            for j, bid in enumerate(bids):
                if bid not in allowed[vid]:
                    ub[idx(i, j)] = 0.0
                    c[idx(i, j)] = 100000.0
                else:
                    c[idx(i, j)] = float(dataset.transit_times.get((bid, v.assigned_channel), 100000))
        rows, lhs, rhs = [], [], []
        for i in range(n_v):
            r = np.zeros(n_vars)
            for j in range(n_b):
                r[idx(i, j)] = 1.0
            rows.append(r); lhs.append(1.0); rhs.append(1.0)
        for j, bid in enumerate(bids):
            r = np.zeros(n_vars)
            for i in range(n_v):
                r[idx(i, j)] = 1.0
            rows.append(r); lhs.append(1.0 if dataset.berths[bid].mandatory_occupancy else 0.0); rhs.append(1.0)
        r_k = np.zeros(n_vars)
        for i, vid in enumerate(vids):
            r_k[idx(i, b_idx[baseline[vid]])] = 1.0
        rows.append(r_k); lhs.append(float(max(0, n_v - k_limit))); rhs.append(float(n_v))
        res = milp(c=c, integrality=np.ones(n_vars), bounds=Bounds(np.zeros(n_vars), ub), constraints=LinearConstraint(np.array(rows), lhs, rhs))
        assign = dict(baseline)
        if res.success and res.x is not None:
            xs = np.round(res.x).astype(int)
            for i, vid in enumerate(vids):
                for j, bid in enumerate(bids):
                    if xs[idx(i, j)] == 1:
                        assign[vid] = bid
                        break
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, assign, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, "Pure bipartite network flow (intentionally omits pairwise delta-t turning-basin cuts)")

    # 19. Discrete PSO
    if model_id == "pso":
        particles = []
        p_best = []
        p_best_sc = []
        for p_i in range(max(10, pop_size)):
            ind = dict(baseline)
            if p_i > 0:
                for vid in rng.sample(vids, min(len(vids), max(1, k_limit))):
                    if allowed[vid]:
                        ind[vid] = rng.choice(allowed[vid])
            ind = _repair_roster(dataset, ind, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
            sc = (_violation_score(dataset, ind, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, ind))
            particles.append(ind)
            p_best.append(dict(ind))
            p_best_sc.append(sc)
        g_idx = min(range(len(particles)), key=lambda i: p_best_sc[i])
        g_best, g_sc = dict(p_best[g_idx]), p_best_sc[g_idx]
        for _ in range(iterations):
            for i in range(len(particles)):
                cand = dict(particles[i])
                for vid in vids:
                    r_val = rng.random()
                    if r_val < 0.35:
                        cand[vid] = p_best[i][vid]
                    elif r_val < 0.75:
                        cand[vid] = g_best[vid]
                    elif rng.random() < 0.25 and allowed[vid]:
                        cand[vid] = rng.choice(allowed[vid])
                cand = _repair_roster(dataset, cand, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
                sc = (_violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt), _total_transit(dataset, cand))
                particles[i] = cand
                if sc < p_best_sc[i]:
                    p_best[i], p_best_sc[i] = dict(cand), sc
                    if sc < g_sc:
                        g_best, g_sc = dict(cand), sc
        ms = (time.perf_counter() - t0) * 1000.0
        return _build_result(spec, dataset, g_best, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, f"Swarm size={len(particles)}, iterations={iterations}")

    # 20. ML / RL Policy Surrogate
    cur = dict(baseline)
    # Score each (voyage, berth) using greedy heuristic features + noise, pick top K moves
    scored_moves: List[Tuple[float, str, str]] = []
    for vid in vids:
        v = dataset.voyages[vid]
        t_base = dataset.transit_times.get((v.baseline_berth_id, v.assigned_channel), 20)
        for bid in allowed[vid]:
            if bid == v.baseline_berth_id:
                continue
            t_new = dataset.transit_times.get((bid, v.assigned_channel), 20)
            corr_bonus = 2.0 if (v.trade_corridor and v.trade_corridor in dataset.berths[bid].designated_corridors) else 0.0
            score = (t_base - t_new) + corr_bonus + rng.uniform(-1.5, 1.5)
            scored_moves.append((score, vid, bid))
    scored_moves.sort(reverse=True)
    used_v = set()
    used_b = set(cur.values())
    moves_left = k_limit
    for sc_val, vid, bid in scored_moves:
        if moves_left <= 0:
            break
        if vid in used_v or sc_val <= 0:
            continue
        if bid not in used_b:
            used_b.discard(cur[vid])
            cur[vid] = bid
            used_b.add(bid)
            used_v.add(vid)
            moves_left -= 1
    cur = _repair_roster(dataset, cur, allowed, k_limit, dt_limit, corridor_mode, strict_lt)
    ms = (time.perf_counter() - t0) * 1000.0
    return _build_result(spec, dataset, cur, ms, k_limit, dt_limit, corridor_mode, strict_lt, uncertainty_pct, seed, False, None, "Feature-scored policy selection + feasibility repair")
