"""Equal-deadline dispatch comparison with original-equation IPDSR selection."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "next_round/integration"), str(ROOT / "baseline_round/reduction"), str(HERE.parent / "coords")]
import cold_confirmation as common
from compare_reduction import VisibleBest, losses, medoid_clusters, normalize, partition
from common_panel import frozen_cases, replay, write_jobs
from cut_dispatch import CVAR_WEIGHT, EXPECTED_LOSS_WEIGHT, PEAK_WEIGHT, TAIL_MASS, Window
from native_pipeline import NATIVE_SCAN, NativeTail
from ipdsr_mip import select, weighted_objective

EXACT = common.CONDENSED_POSITIVE
EXPLICIT = "explicit_cd_compact_positive"
EXACT_ARMS = (EXACT, EXPLICIT)
INIT = "fixed_scenario_kmeans"
TAIL = "fixed_tail_medoids"
FORWARD = "romisch_fast_forward"
SCALAR = "ipdsr_eq5_single"
DUAL = "ipdsr_eq5_dual"
ARMS = (EXACT, INIT, TAIL, FORWARD, SCALAR, DUAL)
RISKS = (CVAR_WEIGHT, PEAK_WEIGHT)


class NativeWindow(Window):
    """Use identical C++ path arithmetic for original-distribution scoring."""

    def base_cost(self, plan):
        return self.native_tail.score(self.encode(plan), plan)


def scoring_window(window):
    active = NativeWindow(window.net, window.prices, window.initial, window.capacity,
                          window.limit, window.mode)
    probability = np.full(len(window.net), 1. / len(window.net))
    active.native_tail = NativeTail(active, window.net, probability, (), 0,
                                   common.SCAN, NATIVE_SCAN)
    return active


def objective_blocks(values):
    """Eq. (6) equal-probability blocks and a distinct original re-map."""
    n = len(values)
    if n < 100:
        size = 1
    elif n == 100:
        size = 2
    else:
        assert n % 100 == 0
        size = n // 100
    ordered = np.argsort(values[:, 0], kind="stable").reshape(-1, size)
    centers = values[ordered].mean(axis=1)
    deviation = (values[ordered] - centers[:, None, :]) / np.maximum(values.std(axis=0), 1e-9)
    representatives = ordered[np.arange(len(ordered)), np.argmin((deviation**2).sum(axis=2), axis=1)]
    return centers, representatives, size


def initial_sets(window, size):
    # Deterministic Lloyd passes (K-means) on raw normalized trajectories,
    # with a closest original member selected in each cluster.
    points = normalize(window.net)
    groups = medoid_clusters(points, size)
    return np.array([group[0] for group in groups]), np.array([len(group) for group in groups])


def fast_forward(data, size):
    """Heitsch–Römisch forward selection with empirical L2 ground distance."""
    distance = cdist(data, data, metric="euclidean")
    scratch = np.empty_like(distance)
    nearest = np.full(len(data), np.inf)
    representatives = []
    for _ in range(size):
        np.minimum(distance, nearest[:, None], out=scratch)
        totals = scratch.sum(axis=0)
        totals[representatives] = np.inf
        candidate = int(np.argmin(totals))
        representatives.append(candidate)
        nearest = scratch[:, candidate].copy()
    owners = distance[:, representatives].argmin(axis=1)
    owners[representatives] = np.arange(size)
    return np.asarray(representatives), np.bincount(owners, minlength=size)


def project_loss(window, plan):
    if isinstance(window, NativeWindow):
        window.native_tail.calculate(window.encode(plan), plan, with_risk=False)
        trade, energy, peak = window.native_tail.costs
        return np.column_stack((trade + EXPECTED_LOSS_WEIGHT * energy, energy, peak))
    return losses(window, plan)


def prepare_projection(window, plan, method):
    current = project_loss(window, plan)
    if method == SCALAR:
        projected = np.repeat(current[:, [0]], 2, axis=1)
        risk = (.5,)   # Zhuang et al. § IV-A.
    else:
        projected = current
        risk = RISKS
    return projected, risk


def solve_reduced(window, representatives, counts, observer, started, budget):
    if budget - (perf_counter() - started) <= .001:
        return None
    net = window.net[np.repeat(representatives, counts)]
    smaller = replace(window, net=net, mode=(net < 0).any(axis=0))
    with common.settings(EXACT):
        native_incumbent = common.exact_benders.incumbent

        def scored(window, vector, plan, upper):
            candidate, value = native_incumbent(window, vector, plan, upper)
            if candidate is not plan:
                observer.consider(candidate, "reduced candidate")
            return candidate, value

        with patch.object(common.exact_benders, "incumbent", scored):
            result = common.solve(smaller, budget=budget, start=started, method=EXACT)
    observer.consider(result.plan, "reduced return")
    return result


def score_exact(panel, case, budget, arm=EXACT):
    if arm == EXPLICIT:
        import run_coords
        manager = run_coords.settings(EXPLICIT, case[2].shape[1])
    else:
        manager = common.settings(EXACT)
    with manager:
        info = replay.measure(case, budget, arm, panel)
    return dict(info, representatives=len(case[2]), rounds=0, mip_rounds=0, mip_optimal=0,
                selection_s=0., recheck_attempts=0, trace="[]")


def score_reduction(panel, case, budget, method, rounds=3, selector_objective_tolerance=0.,
                    native_audit=True):
    site, origin, net, times, limit = case
    start = perf_counter()
    window = Window.make(net, times, replay.INITIAL, replay.CAPACITY, limit)
    idle = window.idle()
    audited = scoring_window(window) if native_audit else window
    idle_score = audited.base_cost(idle)
    observer = VisibleBest(audited, start, budget, idle_score, idle)
    count = min(len(net), max(10, len(net) // 20))
    trace = []
    spend, calls, completed, optimum = 0., 0, 0, 0
    phase = perf_counter()
    if method == TAIL:
        groups, _, _ = partition(window, project_loss(audited, idle), count)
        reps = np.array([group[0] for group in groups])
        weights = np.array([len(group) for group in groups])
    elif method == FORWARD:
        reps, weights = fast_forward(window.net, count)
    else:
        reps, weights = initial_sets(window, count)
    select_s = perf_counter() - phase
    solve_initial_start = perf_counter()
    # Use a common non-restrictive cap for initialization. Solve counts are on
    # actual available wall time and the full-plan fallback remains visible.
    initial_budget = budget - (solve_initial_start - start)
    if method not in (INIT, TAIL, FORWARD):
        initial_budget = min(initial_budget, .10 + .15 * budget)
    result = solve_reduced(window, reps, weights, observer, solve_initial_start, initial_budget)
    if result is not None:
        spend += result.solver_seconds
        calls += result.calls
        trace.append(dict(round=0, representatives=reps.tolist(), counts=weights.tolist(),
                          inner_status=result.status, available_s=perf_counter()-start))
    current = observer.plan.copy()
    tried = {tuple(sorted(zip(reps.tolist(), weights.tolist(), strict=True)))}
    if method not in (INIT, TAIL, FORWARD):
        for i in range(1, rounds + 1):
            phase = perf_counter()
            remaining = budget - (phase - start)
            if remaining <= .012:
                break
            proj, risk = prepare_projection(audited, current, method)
            grouped, original, factor = objective_blocks(proj)
            classes = medoid_clusters(normalize(grouped), count)
            seed = np.zeros(len(grouped), dtype=int)
            for group in classes:
                seed[group[0]] = len(group)
            selection = select(grouped, count, TAIL_MASS, risk, seed, start=phase,
                               budget=.50 * remaining if i == rounds else .26 * remaining,
                               objective_tolerance=selector_objective_tolerance)
            select_s += perf_counter() - phase
            completed += int(selection.ran)
            optimum += int(selection.status == "Optimal")
            selected = np.flatnonzero(selection.counts)
            reps, weights = original[selected], selection.counts[selected] * factor
            if weights.sum() != len(net) or len(reps) != count:
                raise RuntimeError("Representative probabilities are inconsistent")
            identity = tuple(sorted(zip(reps.tolist(), weights.tolist(), strict=True)))
            if identity in tried:
                break
            tried.add(identity)
            solve_start = perf_counter()
            left = budget - (solve_start - start)
            solve_budget = left if i == rounds else max(.03, .5 * left)
            result = solve_reduced(window, reps, weights, observer, solve_start, min(left, solve_budget))
            true_projection = weighted_objective(proj[reps], weights, TAIL_MASS, risk)
            true_reference = weighted_objective(proj, np.ones(len(net)), TAIL_MASS, risk)
            trace.append(dict(round=i, representatives=reps.tolist(), counts=weights.tolist(),
                              selector_status=selection.status, inner_status=result.status if result else None,
                              selection_lower=selection.lower, projected_mismatch=selection.loss,
                              remapped_mismatch=abs(true_reference-true_projection),
                              available_s=perf_counter()-start))
            if result is None:
                break
            spend += result.solver_seconds
            calls += result.calls
            replay.physical_score(window, result.plan)
            if perf_counter() - start <= budget:
                current = result.plan.copy()
    elapsed = perf_counter() - start
    independent = replay.physical_score(window, observer.plan)
    np.testing.assert_allclose(independent, observer.best, atol=8e-8, rtol=2e-13)
    return dict(panel=panel, site=site, origin=origin, paths=len(net), budget_s=budget,
                method=method, elapsed_s=elapsed, solver_s=spend, solver_calls=calls,
                end_upper=independent, end_lower=-np.inf, strict_certificate=False,
                release_s=observer.release_s, cutoff_upper=independent, cutoff_lower=-np.inf,
                finished_by_cutoff=bool(elapsed <= budget), better_than_idle=independent < idle_score - 1e-7,
                idle_score=idle_score, rows=None, columns=None, status="Approximate",
                representatives=count, rounds=len(trace), mip_rounds=completed, mip_optimal=optimum,
                selection_s=select_s, recheck_attempts=observer.verified_before,
                trace=json.dumps(trace, allow_nan=False))


def run_item(item):
    panel, case, budget, arms, selector_tolerance, native_audit = item
    return [score_exact(panel, case, budget, arm) if arm in EXACT_ARMS
            else score_reduction(panel, case, budget, arm,
                                 selector_objective_tolerance=selector_tolerance,
                                 native_audit=native_audit) for arm in arms]


def cases(mode):
    main = list(frozen_cases())
    if mode == "pilot":
        result = []
        for paths in (100, 400, 800):
            for home in "cf":
                result.append(next(row for row in main if row[1][0] == home and len(row[1][2]) == paths))
        return result
    dated, _ = common.later_dates(*common.prepare())
    hard_table = pd.read_csv(ROOT / "next_round/new_solver/native_warm_hard.csv")
    hard_keys = set(hard_table[["site", "origin", "paths"]].drop_duplicates().itertuples(index=False, name=None))
    hard = [(panel, case) for _, panel, case in dated if (case[0], case[1], len(case[2])) in hard_keys]
    if len(hard) != len(hard_keys):
        available = { (case[0],case[1],len(case[2])) for _,case in hard}
        raise RuntimeError("Lost existing hard cases: " + str(hard_keys - available))
    if mode == "hard":
        return hard
    if mode == "hard_extended":
        from run_coords import previous_hard_cases

        extra, _ = common.evaluation_set()
        full = {(case[0], case[1], len(case[2])): (panel, case) for panel, case in hard}
        full.update({(case[0], case[1], len(case[2])): (panel, case)
                     for _, panel, case in previous_hard_cases(extra)})
        return list(full.values())
    return main + hard


def paired_summary(out, reference):
    df = pd.read_csv(out)
    keys = ["panel", "site", "origin", "paths", "budget_s"]
    paired = df.pivot(index=keys, columns="method", values="cutoff_upper")
    independent = df.pivot(index=keys, columns="method", values="cutoff_lower")
    # An offline common interval can be used for analysis, but never issues a
    # certificate for a reduced solve.
    for arm in paired:
        assert np.all(independent.max(axis=1) <= paired[arm] + 2e-5)
    output = []
    for (paths,budget), block in paired.groupby(level=["paths","budget_s"]):
        exact = block[reference]
        for arm in paired:
            if arm in EXACT_ARMS:
                continue
            diff = (block[arm]-exact) / np.maximum(np.abs(exact), 1e-8) * 100.
            chosen = df[(df.method==arm)&(df.paths==paths)&(df.budget_s==budget)]
            output.append(dict(paths=paths,budget_s=budget,method=arm,reference=reference,windows=len(block),
                               ipdsr_better=int((diff < -1e-6).sum()), equal=int((abs(diff)<=1e-6).sum()),
                               exact_better=int((diff > 1e-6).sum()), median_rel_diff_pct=diff.median(),
                               p90_rel_diff_pct=diff.quantile(.9), worse_by_gt_1_pct=int((diff>1.).sum()),
                               mip_rounds=chosen.mip_rounds.sum(),mip_optimal=chosen.mip_optimal.sum(),
                               median_selection_s=chosen.selection_s.median()))
    summary = pd.DataFrame(output)
    summary.to_csv(Path(out).with_name(Path(out).stem + "_summary.csv"), index=False)
    print(summary.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=Path("/tmp/storage_path_scan.so"))
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--phase", choices=("pilot","primary","hard","hard_extended"), default="primary")
    parser.add_argument("--budget", nargs="+", type=float, default=[.125, .25, 1.25])
    parser.add_argument("--arms", nargs="+", choices=(*ARMS, EXPLICIT), default=ARMS)
    parser.add_argument("--selector-objective-tolerance", type=float, default=0.)
    parser.add_argument("--coordinate-transform", type=Path, default=Path("/tmp/reviewer_support_transform.so"))
    parser.add_argument("--python-full-score", action="store_true", help="Replay the earlier score implementation.")
    opt = parser.parse_args()
    common.SCAN = common.load_library(opt.library)
    replay.SOLVERS.update({EXACT: (common.exact_benders, common.solve)})
    arms = tuple(opt.arms)
    if EXPLICIT in arms:
        import run_coords

        run_coords.TRANSFORM = run_coords.load_transform(opt.coordinate_transform)
        replay.SOLVERS[EXPLICIT] = (common.exact_benders, common.solve)
    assert len(set(arms)) == len(arms) and EXACT in arms
    pool = cases(opt.phase)
    items = []
    for k, (panel, case) in enumerate(pool):
        for j,budget in enumerate(opt.budget):
            offset = (k+j) % len(arms)
            arms_sorted = arms[offset:] + arms[:offset]
            items.append((panel, case, budget, arms_sorted, opt.selector_objective_tolerance,
                          not opt.python_full_score))
    rng = np.random.default_rng(412625)
    write_jobs(opt.out, [items[index] for index in rng.permutation(len(items))], run_item, [opt.cpu])
    paired_summary(opt.out, EXPLICIT if EXPLICIT in arms else EXACT)


if __name__ == "__main__":
    main()
