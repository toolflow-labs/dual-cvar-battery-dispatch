"""Sensitivity of the adapted IPDSR comparison to 40 versus 80 representatives."""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from direct_cutoff import (ADAPTIVE, CONTROL, SEED, SELECTOR_TOLERANCE,
                           chain, compare_one, cpu_description, reduction, write_jobs)

import highspy
import numpy as np
import pandas as pd
from cut_dispatch import TAIL_MASS

IPDSR_METHODS = (reduction.SCALAR, reduction.DUAL)
COUNTS = (40, 80)
ARMS = ((CONTROL, None), (ADAPTIVE, None),
        *((method, n) for method in IPDSR_METHODS for n in COUNTS))
BUDGETS = (.25, 1.25)


def with_representative_count(panel, case, budget, method, *,
                              selector_objective_tolerance=SELECTOR_TOLERANCE,
                              representative_count):
    """Same three-round Eq. (5) driver with a prespecified representative count."""
    site, origin, net, times, limit = case
    count = representative_count
    start = perf_counter()
    window = reduction.Window.make(
        net, times, reduction.replay.INITIAL, reduction.replay.CAPACITY, limit
    )
    audited = reduction.scoring_window(window)
    idle = window.idle()
    idle_score = audited.base_cost(idle)
    observer = reduction.VisibleBest(audited, start, budget, idle_score, idle)
    trace = []
    spend, calls, completed, optimum = 0., 0, 0, 0

    def solve(representatives, weights, phase_start, allowance, stage):
        result = reduction.solve_reduced(
            window, representatives, weights, observer, phase_start, allowance
        )
        if result is not None:
            stage.update(inner_status=result.status, available_s=perf_counter() - start)
            trace.append(stage)
        return result

    phase = perf_counter()
    reps, weights = reduction.initial_sets(window, count)
    select_s = perf_counter() - phase
    initial_start = perf_counter()
    initial_budget = min(budget - (initial_start - start), .10 + .15 * budget)
    result = solve(reps, weights, initial_start, initial_budget,
                   dict(round=0, representatives=reps.tolist(), counts=weights.tolist()))
    if result is not None:
        spend += result.solver_seconds
        calls += result.calls
    current = observer.plan.copy()
    tried = {tuple(sorted(zip(reps.tolist(), weights.tolist(), strict=True)))}
    for i in range(1, 4):
        phase = perf_counter()
        remaining = budget - (phase - start)
        if remaining <= .012:
            break
        projected, risks = reduction.prepare_projection(audited, current, method)
        grouped, original, factor = reduction.objective_blocks(projected)
        classes = reduction.medoid_clusters(reduction.normalize(grouped), count)
        seed = np.zeros(len(grouped), dtype=int)
        for group in classes:
            seed[group[0]] = len(group)
        selection = reduction.select(
            grouped, count, TAIL_MASS, risks, seed, start=phase,
            budget=(.50 if i == 3 else .26) * remaining,
            objective_tolerance=selector_objective_tolerance,
        )
        select_s += perf_counter() - phase
        completed += int(selection.ran)
        optimum += int(selection.status == "Optimal")
        selected = np.flatnonzero(selection.counts)
        reps, weights = original[selected], selection.counts[selected] * factor
        assert weights.sum() == len(net) and len(reps) == count
        identity = tuple(sorted(zip(reps.tolist(), weights.tolist(), strict=True)))
        if identity in tried:
            break
        tried.add(identity)
        solve_start = perf_counter()
        remaining = budget - (solve_start - start)
        solve_budget = remaining if i == 3 else min(remaining, max(.03, .5 * remaining))
        result = reduction.solve_reduced(
            window, reps, weights, observer, solve_start, solve_budget
        )
        # Preserve the archived order: assess the remap after the reduced solve.
        projected_true = reduction.weighted_objective(projected[reps], weights,
                                                       TAIL_MASS, risks)
        projected_reference = reduction.weighted_objective(
            projected, np.ones(len(net)), TAIL_MASS, risks
        )
        trace.append(dict(round=i, representatives=reps.tolist(), counts=weights.tolist(),
                          selector_status=selection.status, inner_status=result.status if result else None,
                          selection_lower=selection.lower, projected_mismatch=selection.loss,
                          remapped_mismatch=abs(projected_reference - projected_true),
                          available_s=perf_counter() - start))
        if result is None:
            break
        spend += result.solver_seconds
        calls += result.calls
        reduction.replay.physical_score(window, result.plan)
        if perf_counter() - start <= budget:
            current = result.plan.copy()

    elapsed = perf_counter() - start
    independent = reduction.replay.physical_score(window, observer.plan)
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


def run_case(job):
    panel, case, budget, order = job
    rows = []
    for index, (method, count) in enumerate(order, 1):
        if count is None:
            result = compare_one(panel, case, budget, method)
        else:
            driver = partial(with_representative_count, representative_count=count)
            with patch.object(reduction, "score_reduction", driver):
                result = compare_one(panel, case, budget, method)
        rows.append(dict(result, variant=method if count is None else f"{method}_k{count}",
                         order=index))
    assert max(row["cutoff_lower"] for row in rows) <= min(row["cutoff_upper"] for row in rows) + 2e-5
    return rows


def summarize(frame):
    rows = []
    for budget, group in frame.groupby("budget_s"):
        key = ["panel", "site", "origin"]
        upper = group.pivot(index=key, columns="variant", values="cutoff_upper")
        assert len(upper) == 19
        exact = upper[ADAPTIVE]
        for variant, result in group.groupby("variant"):
            delta = upper[variant] - exact
            relative = 100 * delta / np.maximum(abs(exact), 1e-8)
            rows.append(dict(budget_s=budget, variant=variant, windows=len(upper),
                             certificates=int(result.strict_certificate.sum()),
                             median_objective_delta_percent=relative.median(),
                             p90_objective_delta_percent=relative.quantile(.9),
                             wins=int((delta < -2e-5).sum()),
                             ties=int((delta.abs() <= 2e-5).sum()),
                             losses=int((delta > 2e-5).sum()),
                             mip_rounds=int(result.mip_rounds.sum()),
                             optimal_rounds=int(result.mip_optimal.sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    args = parser.parse_args()
    assert len(set(args.cpus)) == len(args.cpus)
    assert set(args.cpus) <= os.sched_getaffinity(0)
    assert highspy.Highs().version() == "1.16.1"
    chain.coordinate.TRANSFORM = chain.coordinate.load_transform(args.transform)
    chain.coordinate.common.SCAN = chain.coordinate.common.load_library(args.scan)
    chain.CHAIN_KERNEL = chain.load_chain(args.chain)
    cases = [(panel, case) for panel, case in reduction.cases("primary") if len(case[2]) == 800]
    assert len(cases) == 19
    jobs = []
    for i, (panel, case) in enumerate(cases):
        for j, budget in enumerate(BUDGETS):
            shift = (i + j) % len(ARMS)
            jobs.append((panel, case, budget, ARMS[shift:] + ARMS[:shift]))
    order = np.random.default_rng(SEED).permutation(len(jobs))
    manifest = dict(
        solver=highspy.Highs().version(), hardware=cpu_description(), cpus=args.cpus,
        threads=1, seed=SEED, selector_relative_tolerance=SELECTOR_TOLERANCE,
        budgets_s=BUDGETS, counts=COUNTS, cutoff_groups=len(jobs), methods=ARMS,
        kernels={key: hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
                 for key in ("scan", "transform", "chain")},
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    write_jobs(args.out, [jobs[index] for index in order], run_case, args.cpus)
    data = pd.read_csv(args.out)
    assert len(data) == len(ARMS) * len(jobs)
    table = summarize(data)
    table.to_csv(args.out.with_name(f"{args.out.stem}_summary.csv"), index=False)
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
