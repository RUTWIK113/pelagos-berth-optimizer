"""Optimization solvers for Pelagos Berth Reassignment: Exact MILP, Greedy, and GA + Local Search."""
from __future__ import annotations

import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .models import Dataset, SolverResult
from .rules import is_assignment_allowed, pair_conflicts, voyages_overlap
from .verifier import verify_roster

try:
    from ortools.sat.python import cp_model
except ImportError:  # pragma: no cover
    cp_model = None


def _count_moves(dataset: Dataset, assignments: Dict[str, str]) -> int:
    return sum(
        1 for vid in dataset.voyage_order if assignments[vid] != dataset.voyages[vid].baseline_berth_id
    )


def _total_transit(dataset: Dataset, assignments: Dict[str, str]) -> int:
    total = 0
    for vid in dataset.voyage_order:
        t = dataset.transit_times.get((assignments[vid], dataset.voyages[vid].assigned_channel), -1)
        if t < 0:
            return 100000
        total += t
    return total


def _violation_score(
    dataset: Dataset,
    assignments: Dict[str, str],
    budget_k: int,
    delta_t: int,
    corridor_mode: str,
    strict_lt: bool,
) -> int:
    """Count hard constraint violations for heuristic repair/ranking."""
    violations = 0
    moves = _count_moves(dataset, assignments)
    if moves > budget_k:
        violations += (moves - budget_k) * 5

    used_berths: Dict[str, List[str]] = {}
    for vid in dataset.voyage_order:
        v = dataset.voyages[vid]
        bid = assignments[vid]
        b = dataset.berths[bid]
        if not is_assignment_allowed(dataset, v, b, corridor_mode=corridor_mode):
            violations += 2
        used_berths.setdefault(bid, []).append(vid)

    for bid, occs in used_berths.items():
        if len(occs) > 1:
            all_untouched = all(bid == dataset.voyages[v].baseline_berth_id for v in occs)
            if not all_untouched:
                violations += len(occs) - 1

    for bid, b in dataset.berths.items():
        if b.mandatory_occupancy and bid not in used_berths:
            violations += 2

    vids = dataset.voyage_order
    for i in range(len(vids)):
        u = dataset.voyages[vids[i]]
        bu = dataset.berths[assignments[vids[i]]]
        for j in range(i + 1, len(vids)):
            v = dataset.voyages[vids[j]]
            bv = dataset.berths[assignments[vids[j]]]
            if pair_conflicts(u, bu, v, bv, delta_t, strict_lt=strict_lt):
                violations += 1
    return violations


def solve_milp(
    dataset: Dataset,
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
    time_limit_sec: float = 60.0,
) -> SolverResult:
    """Exact 0-1 MILP solver powered by HiGHS (scipy.optimize.milp)."""
    t_start = time.perf_counter()
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t
    if k_limit < 0 or dt_limit < 0:
        raise ValueError(f"budget_k and delta_t must be non-negative (got K={k_limit}, dt={dt_limit})")

    vids = dataset.voyage_order
    bids = dataset.berth_order
    n_v = len(vids)
    n_b = len(bids)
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
            t_val = dataset.transit_times.get((bid, v.assigned_channel), -1)
            c[idx(i, j)] = float(t_val if t_val >= 0 else 100000)
            if not is_assignment_allowed(dataset, v, b, corridor_mode=corridor_mode):
                ub[idx(i, j)] = 0.0

    row_ind: List[int] = []
    col_ind: List[int] = []
    data: List[float] = []
    lhs: List[float] = []
    rhs: List[float] = []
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

    # 1. Exactly one berth per voyage
    for i in range(n_v):
        add_row([(idx(i, j), 1.0) for j in range(n_b)], 1.0, 1.0)

    # 2. Berth exclusivity (supporting legacy waiver if baseline itself double-booked a berth) & mandatory occupancy
    baseline_occ_counts: Dict[str, List[int]] = {bid: [] for bid in bids}
    for i, vid in enumerate(vids):
        baseline_occ_counts[dataset.voyages[vid].baseline_berth_id].append(i)

    for j, bid in enumerate(bids):
        base_holders = baseline_occ_counts[bid]
        low = 1.0 if dataset.berths[bid].mandatory_occupancy else 0.0
        if len(base_holders) <= 1:
            add_row([(idx(i, j), 1.0) for i in range(n_v)], low, 1.0)
        else:
            # Rare messy baseline where multiple untouched voyages share a berth
            if low > 0:
                add_row([(idx(i, j), 1.0) for i in range(n_v)], low, float(n_v))
            for i1 in range(n_v):
                for i2 in range(i1 + 1, n_v):
                    if ub[idx(i1, j)] == 0.0 or ub[idx(i2, j)] == 0.0:
                        continue
                    if (i1 in base_holders) and (i2 in base_holders):
                        continue
                    add_row([(idx(i1, j), 1.0), (idx(i2, j), 1.0)], 0.0, 1.0)

    # 3. Reassignment budget: sum_{v} x_{v, b0(v)} >= n_v - K
    budget_terms = [(idx(i, b_idx[dataset.voyages[vid].baseline_berth_id]), 1.0) for i, vid in enumerate(vids)]
    add_row(budget_terms, float(max(0, n_v - k_limit)), float(n_v))

    # 4. Turning-basin non-conflict cuts (respecting legacy waiver on untouched pairs)
    for i1 in range(n_v):
        u = dataset.voyages[vids[i1]]
        for i2 in range(i1 + 1, n_v):
            v = dataset.voyages[vids[i2]]
            if not voyages_overlap(u, v, dt_limit, strict_lt=strict_lt):
                continue
            for j1, b1_id in enumerate(bids):
                if ub[idx(i1, j1)] == 0.0:
                    continue
                b1 = dataset.berths[b1_id]
                for c_id in b1.conflicting_berths:
                    j2 = b_idx.get(c_id)
                    if j2 is None or ub[idx(i2, j2)] == 0.0:
                        continue
                    if b1_id == u.baseline_berth_id and c_id == v.baseline_berth_id:
                        continue
                    add_row([(idx(i1, j1), 1.0), (idx(i2, j2), 1.0)], 0.0, 1.0)

    A = csc_matrix((data, (row_ind, col_ind)), shape=(r_num, n_vars))
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lhs, rhs),
        options={"time_limit": time_limit_sec},
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    baseline_assign = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}
    if not res.success or res.x is None:
        ver_fail = verify_roster(
            dataset,
            baseline_assign,
            budget_k=k_limit,
            delta_t=dt_limit,
            corridor_mode=corridor_mode,
            strict_lt=strict_lt,
        )
        return SolverResult(
            algorithm="Exact MILP (HiGHS)",
            status="INFEASIBLE" if res.status == 2 else f"FAILED (status={res.status})",
            is_optimal=False,
            assignments=baseline_assign,
            total_transit_time=-1,
            lower_bound=getattr(res, "mip_dual_bound", None),
            optimality_gap_pct=None,
            reassignments_used=0,
            runtime_ms=round(elapsed_ms, 2),
            verification=ver_fail if not ver_fail.is_feasible else None,
            notes=str(res.message),
        )

    x_sol = np.round(res.x).astype(int)
    assignments: Dict[str, str] = {}
    for i, vid in enumerate(vids):
        for j, bid in enumerate(bids):
            if x_sol[idx(i, j)] == 1:
                assignments[vid] = bid
                break

    ver = verify_roster(
        dataset,
        assignments,
        budget_k=k_limit,
        delta_t=dt_limit,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )
    obj = ver.total_transit_time
    lb_val = float(res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else float(obj)
    is_opt = res.status == 0
    gap = 0.0 if is_opt else (abs(obj - lb_val) / max(1.0, float(obj)) * 100.0)

    return SolverResult(
        algorithm="Exact MILP (HiGHS)",
        status="OPTIMAL" if is_opt else "FEASIBLE",
        is_optimal=is_opt,
        assignments=assignments,
        total_transit_time=obj,
        lower_bound=round(lb_val, 2),
        optimality_gap_pct=round(gap, 3),
        reassignments_used=ver.reassignments_used,
        runtime_ms=round(elapsed_ms, 2),
        verification=ver,
        notes=f"Vars={n_vars} (active={int(np.sum(ub > 0))}), Constraints={r_num}",
    )


def solve_cpsat(
    dataset: Dataset,
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
    time_limit_sec: float = 60.0,
) -> SolverResult:
    """Exact CP-SAT solver powered by Google OR-Tools (ortools.sat.python.cp_model)."""
    if cp_model is None:
        raise RuntimeError("ortools is required for solve_cpsat. Run: pip install ortools")

    t_start = time.perf_counter()
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t
    if k_limit < 0 or dt_limit < 0:
        raise ValueError(f"budget_k and delta_t must be non-negative (got K={k_limit}, dt={dt_limit})")

    vids = dataset.voyage_order
    bids = dataset.berth_order
    n_v = len(vids)
    b_idx = {bid: j for j, bid in enumerate(bids)}
    baseline_assign = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}

    model = cp_model.CpModel()
    x: Dict[Tuple[int, int], cp_model.IntVar] = {}
    allowed_per_v: List[List[int]] = [[] for _ in range(n_v)]

    for i, vid in enumerate(vids):
        v = dataset.voyages[vid]
        for j, bid in enumerate(bids):
            b = dataset.berths[bid]
            if is_assignment_allowed(dataset, v, b, corridor_mode=corridor_mode):
                var = model.NewBoolVar(f"x_{i}_{j}")
                x[(i, j)] = var
                allowed_per_v[i].append(j)

    # Check if any voyage has zero allowed berths
    if any(len(lst) == 0 for lst in allowed_per_v):
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ver_fail = verify_roster(
            dataset, baseline_assign, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt
        )
        return SolverResult(
            algorithm="CP-SAT (OR-Tools)",
            status="INFEASIBLE",
            is_optimal=False,
            assignments=baseline_assign,
            total_transit_time=-1,
            lower_bound=None,
            optimality_gap_pct=None,
            reassignments_used=0,
            runtime_ms=round(elapsed_ms, 2),
            verification=ver_fail if not ver_fail.is_feasible else None,
            notes="At least one voyage has zero feasible berths.",
        )

    # 1. Exactly one berth per voyage
    for i in range(n_v):
        model.AddExactlyOne([x[(i, j)] for j in allowed_per_v[i]])

    # 2. Berth exclusivity (with double-booked baseline waiver) & mandatory occupancy
    baseline_occ: Dict[str, List[int]] = {bid: [] for bid in bids}
    for i, vid in enumerate(vids):
        baseline_occ[dataset.voyages[vid].baseline_berth_id].append(i)

    clause_count = n_v
    for j, bid in enumerate(bids):
        occ_vars = [x[(i, j)] for i in range(n_v) if (i, j) in x]
        if dataset.berths[bid].mandatory_occupancy:
            if not occ_vars:
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return SolverResult(
                    algorithm="CP-SAT (OR-Tools)",
                    status="INFEASIBLE",
                    is_optimal=False,
                    assignments=baseline_assign,
                    total_transit_time=-1,
                    lower_bound=None,
                    optimality_gap_pct=None,
                    reassignments_used=0,
                    runtime_ms=round(elapsed_ms, 2),
                    verification=None,
                    notes=f"Mandatory berth {bid} has no eligible vessel.",
                )
            model.Add(sum(occ_vars) >= 1)
            clause_count += 1
        base_holders = baseline_occ[bid]
        if len(base_holders) <= 1:
            if len(occ_vars) > 1:
                model.AddAtMostOne(occ_vars)
                clause_count += 1
        else:
            for i1 in range(n_v):
                if (i1, j) not in x:
                    continue
                for i2 in range(i1 + 1, n_v):
                    if (i2, j) not in x:
                        continue
                    if (i1 in base_holders) and (i2 in base_holders):
                        continue
                    model.AddBoolOr([x[(i1, j)].Not(), x[(i2, j)].Not()])
                    clause_count += 1

    # 3. Reassignment budget limit K
    moved_vars = [
        var
        for (i, j), var in x.items()
        if bids[j] != dataset.voyages[vids[i]].baseline_berth_id
    ]
    model.Add(sum(moved_vars) <= k_limit)
    clause_count += 1

    # 4. Turning-basin separation clauses (with legacy waiver on untouched pairs)
    for i1 in range(n_v):
        u = dataset.voyages[vids[i1]]
        for i2 in range(i1 + 1, n_v):
            v = dataset.voyages[vids[i2]]
            if not voyages_overlap(u, v, dt_limit, strict_lt=strict_lt):
                continue
            for j1 in allowed_per_v[i1]:
                b1_id = bids[j1]
                for c_id in dataset.berths[b1_id].conflicting_berths:
                    j2 = b_idx.get(c_id)
                    if j2 is None or (i2, j2) not in x:
                        continue
                    if b1_id == u.baseline_berth_id and c_id == v.baseline_berth_id:
                        continue
                    model.AddBoolOr([x[(i1, j1)].Not(), x[(i2, j2)].Not()])
                    clause_count += 1

    # Objective: minimize cumulative harbour transit time
    obj_terms = [
        int(dataset.transit_times[(bids[j], dataset.voyages[vids[i]].assigned_channel)]) * var
        for (i, j), var in x.items()
    ]
    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    status = solver.Solve(model)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        ver_fail = verify_roster(
            dataset, baseline_assign, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt
        )
        return SolverResult(
            algorithm="CP-SAT (OR-Tools)",
            status="INFEASIBLE" if status == cp_model.INFEASIBLE else f"FAILED ({solver.StatusName(status)})",
            is_optimal=False,
            assignments=baseline_assign,
            total_transit_time=-1,
            lower_bound=None,
            optimality_gap_pct=None,
            reassignments_used=0,
            runtime_ms=round(elapsed_ms, 2),
            verification=ver_fail if not ver_fail.is_feasible else None,
            notes=f"OR-Tools status={solver.StatusName(status)}",
        )

    assignments: Dict[str, str] = {}
    for i, vid in enumerate(vids):
        for j in allowed_per_v[i]:
            if solver.BooleanValue(x[(i, j)]):
                assignments[vid] = bids[j]
                break

    ver = verify_roster(
        dataset, assignments, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt
    )
    obj = ver.total_transit_time
    lb_val = float(solver.BestObjectiveBound())
    is_opt = status == cp_model.OPTIMAL
    gap = 0.0 if is_opt else (abs(obj - lb_val) / max(1.0, float(obj)) * 100.0)

    return SolverResult(
        algorithm="CP-SAT (OR-Tools)",
        status="OPTIMAL" if is_opt else "FEASIBLE",
        is_optimal=is_opt,
        assignments=assignments,
        total_transit_time=obj,
        lower_bound=round(lb_val, 2),
        optimality_gap_pct=round(gap, 3),
        reassignments_used=ver.reassignments_used,
        runtime_ms=round(elapsed_ms, 2),
        verification=ver,
        notes=f"BoolVars={len(x)}, Clauses={clause_count}",
    )


def solve_greedy(
    dataset: Dataset,
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
) -> SolverResult:
    """Greedy iterative single-move baseline optimizer (repairs infeasibility first if needed)."""
    t_start = time.perf_counter()
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t

    current = {vid: dataset.voyages[vid].baseline_berth_id for vid in dataset.voyage_order}
    cur_score = (
        _violation_score(dataset, current, k_limit, dt_limit, corridor_mode, strict_lt),
        _total_transit(dataset, current),
    )

    while True:
        best_move: Optional[Tuple[str, str, Tuple[int, int]]] = None
        for vid in dataset.voyage_order:
            for bid in dataset.berth_order:
                if bid == current[vid]:
                    continue
                cand = dict(current)
                cand[vid] = bid
                if _count_moves(dataset, cand) > k_limit:
                    continue
                sc = (
                    _violation_score(dataset, cand, k_limit, dt_limit, corridor_mode, strict_lt),
                    _total_transit(dataset, cand),
                )
                if sc < cur_score:
                    if best_move is None or sc < best_move[2]:
                        best_move = (vid, bid, sc)
        if best_move is None:
            break
        current[best_move[0]] = best_move[1]
        cur_score = best_move[2]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    ver = verify_roster(
        dataset,
        current,
        budget_k=k_limit,
        delta_t=dt_limit,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )
    return SolverResult(
        algorithm="Greedy (1-Move Best Improvement)",
        status="FEASIBLE" if ver.is_feasible else "INFEASIBLE",
        is_optimal=False,
        assignments=current,
        total_transit_time=ver.total_transit_time,
        lower_bound=None,
        optimality_gap_pct=None,
        reassignments_used=ver.reassignments_used,
        runtime_ms=round(elapsed_ms, 2),
        verification=ver,
        notes="Iteratively selects best strictly-improving single-voyage move within budget K.",
    )


def solve_ga_local_search(
    dataset: Dataset,
    budget_k: Optional[int] = None,
    delta_t: Optional[int] = None,
    corridor_mode: str = "general_purpose_none",
    strict_lt: bool = True,
    pop_size: int = 50,
    generations: int = 80,
    seed: int = 42,
) -> SolverResult:
    """Genetic Algorithm + 1-opt/2-swap Local Search heuristic benchmark."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    k_limit = dataset.params.reassignment_budget_k if budget_k is None else budget_k
    dt_limit = dataset.params.conflict_window_delta_t if delta_t is None else delta_t

    vids = dataset.voyage_order
    bids = dataset.berth_order
    baseline = {vid: dataset.voyages[vid].baseline_berth_id for vid in vids}

    allowed_map: Dict[str, List[str]] = {
        vid: [
            bid
            for bid in bids
            if is_assignment_allowed(dataset, dataset.voyages[vid], dataset.berths[bid], corridor_mode=corridor_mode)
        ]
        for vid in vids
    }

    # Fail-safe guard if any voyage has 0 allowed berths (e.g., impossible lock)
    if any(len(allowed_map[vid]) == 0 for vid in vids):
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ver = verify_roster(
            dataset, baseline, budget_k=k_limit, delta_t=dt_limit, corridor_mode=corridor_mode, strict_lt=strict_lt
        )
        return SolverResult(
            algorithm="GA + Local Search (Benchmark)",
            status="INFEASIBLE",
            is_optimal=False,
            assignments=baseline,
            total_transit_time=ver.total_transit_time,
            lower_bound=None,
            optimality_gap_pct=None,
            reassignments_used=0,
            runtime_ms=round(elapsed_ms, 2),
            verification=ver,
            notes="At least one voyage has zero allowed berths under unary rules/locks.",
        )

    def repair(chrom: Dict[str, str]) -> Dict[str, str]:
        c = dict(chrom)
        for vid in vids:
            if c[vid] not in allowed_map[vid]:
                c[vid] = baseline[vid] if baseline[vid] in allowed_map[vid] else allowed_map[vid][0]
        moved = [vid for vid in vids if c[vid] != baseline[vid]]
        if len(moved) > k_limit:
            moved.sort(
                key=lambda vid: (
                    dataset.transit_times.get((baseline[vid], dataset.voyages[vid].assigned_channel), 0)
                    - dataset.transit_times.get((c[vid], dataset.voyages[vid].assigned_channel), 0)
                )
            )
            for vid in moved[: len(moved) - k_limit]:
                if baseline[vid] in allowed_map[vid]:
                    c[vid] = baseline[vid]
        return c

    def penalty_score(chrom: Dict[str, str]) -> Tuple[int, int]:
        return (
            _violation_score(dataset, chrom, k_limit, dt_limit, corridor_mode, strict_lt),
            _total_transit(dataset, chrom),
        )

    def local_search(chrom: Dict[str, str]) -> Dict[str, str]:
        best = dict(chrom)
        best_score = penalty_score(best)
        improved = True
        while improved:
            improved = False
            for vid in vids:
                orig = best[vid]
                for bid in allowed_map[vid]:
                    if bid == orig:
                        continue
                    best[vid] = bid
                    if _count_moves(dataset, best) <= k_limit:
                        sc = penalty_score(best)
                        if sc < best_score:
                            best_score = sc
                            improved = True
                            break
                if improved:
                    break
                best[vid] = orig
            if improved:
                continue
            for i in range(len(vids)):
                u = vids[i]
                for j in range(i + 1, len(vids)):
                    v = vids[j]
                    bu, bv = best[u], best[v]
                    if bv in allowed_map[u] and bu in allowed_map[v]:
                        best[u], best[v] = bv, bu
                        if _count_moves(dataset, best) <= k_limit:
                            sc = penalty_score(best)
                            if sc < best_score:
                                best_score = sc
                                improved = True
                                break
                        best[u], best[v] = bu, bv
                if improved:
                    break
        return best

    population: List[Dict[str, str]] = [repair(dict(baseline))]
    unlocked = [vid for vid in vids if dataset.voyages[vid].locked_berth_id is None and len(allowed_map[vid]) > 1]
    for _ in range(pop_size - 1):
        ind = dict(baseline)
        n_mut = rng.randint(1, min(k_limit, len(unlocked))) if (k_limit > 0 and unlocked) else 0
        for vid in rng.sample(unlocked, n_mut):
            ind[vid] = rng.choice(allowed_map[vid])
        population.append(repair(ind))

    best_feasible: Optional[Dict[str, str]] = dict(population[0]) if penalty_score(population[0])[0] == 0 else None
    best_feasible_tt = _total_transit(dataset, best_feasible) if best_feasible else 10**9

    for _gen in range(generations):
        scored = sorted([(penalty_score(ind), ind) for ind in population], key=lambda x: x[0])
        for sc, ind in scored:
            if sc[0] == 0 and sc[1] < best_feasible_tt:
                best_feasible = dict(ind)
                best_feasible_tt = sc[1]

        new_pop: List[Dict[str, str]] = []
        for _, elite in scored[:3]:
            polished = local_search(elite)
            p_sc = penalty_score(polished)
            if p_sc[0] == 0 and p_sc[1] < best_feasible_tt:
                best_feasible = dict(polished)
                best_feasible_tt = p_sc[1]
            new_pop.append(polished)

        while len(new_pop) < pop_size:
            p1 = min(rng.sample(scored, min(3, len(scored))), key=lambda x: x[0])[1]
            p2 = min(rng.sample(scored, min(3, len(scored))), key=lambda x: x[0])[1]
            child = {vid: (p1[vid] if rng.random() < 0.5 else p2[vid]) for vid in vids}
            if rng.random() < 0.35 and unlocked:
                vid = rng.choice(unlocked)
                child[vid] = rng.choice(allowed_map[vid])
            new_pop.append(repair(child))
        population = new_pop

    final_assign = best_feasible if best_feasible is not None else scored[0][1]
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    ver = verify_roster(
        dataset,
        final_assign,
        budget_k=k_limit,
        delta_t=dt_limit,
        corridor_mode=corridor_mode,
        strict_lt=strict_lt,
    )
    return SolverResult(
        algorithm="GA + Local Search (Benchmark)",
        status="FEASIBLE" if ver.is_feasible else "INFEASIBLE",
        is_optimal=False,
        assignments=final_assign,
        total_transit_time=ver.total_transit_time,
        lower_bound=None,
        optimality_gap_pct=None,
        reassignments_used=ver.reassignments_used,
        runtime_ms=round(elapsed_ms, 2),
        verification=ver,
        notes=f"Pop={pop_size}, Generations={generations}, 1-move & 2-swap local polishing",
    )
