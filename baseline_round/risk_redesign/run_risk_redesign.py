"""Frozen paired benchmarks and small-model audits for the CVaR reformulations."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from structured_cvar import (
    AGGREGATE, BUNDLED, MULTICUT, SCREENED, AGG_PREFIX, AGG_SCAN, LIFT_SCAN, PATH_SCAN,
    SCREEN_PREFIX, exact_benders, solve, synergy,
)
from common_panel import frozen_cases, replay, run_exact, write_jobs
from holdout import key, windows

ARMS = (MULTICUT, AGGREGATE, BUNDLED, SCREENED)
SYNERGY = (PATH_SCAN, AGG_SCAN, AGG_PREFIX, SCREEN_PREFIX)
KEYS = ["sample", "panel", "site", "origin", "paths"]


def run(task):
    sample, repeat, raw = task
    return [dict(row, sample=sample, repeat=repeat, order=order)
            for order, row in enumerate(run_exact(raw), 1)]


def run_scipped(task):
    from cross_engine import run as cross_run

    sample, repeat, raw = task
    return [dict(row, sample=sample, repeat=repeat, order=order)
            for order, row in enumerate(cross_run(("SCIP", raw)), 1)]


def jobs(main, holdout, schedules, arms=ARMS):
    orderings = tuple(permutations(arms))
    pending = []
    samples = [("main", main), ("holdout", holdout)]
    for sample, source in samples:
        for j, (repeat, budget) in enumerate(schedules):
            for i, (panel, case) in enumerate(source):
                order = orderings[(i + j // 2) % len(orderings)]
                if j % 2:
                    order = tuple(reversed(order))
                pending.append((sample, repeat, (panel, case, budget, order)))
    return [pending[i] for i in np.random.default_rng(513816).permutation(len(pending))]


def summarize(output, baseline=MULTICUT):
    df = pd.read_csv(output)
    bounds = df.groupby(KEYS).agg(lower=("end_lower", "max"), upper=("end_upper", "min"))
    discrepancy = np.max(bounds.lower - bounds.upper)
    print(f"Max cross-method lower minus feasible upper {discrepancy:.3g}")
    assert discrepancy <= 1e-4
    groups = ["sample", "budget_s", "repeat", "method"]
    results = df.groupby(groups).agg(
        count=("origin", "size"), certificates=("strict_certificate", "sum"),
        elapsed_s=("elapsed_s", "median"), solver_s=("solver_s", "median"),
        calls=("solver_calls", "median"), cols=("columns", "median"),
        rows=("rows", "median"),
    )
    results.to_csv(output.with_name(output.stem + "_summary.csv"))
    print(results.round(4).to_string(), flush=True)
    w = df.pivot(index=[*KEYS, "budget_s", "repeat"], columns="method",
                 values=["strict_certificate", "elapsed_s", "cutoff_upper"])
    pairs = []
    for (sample, budget, repeat), g in w.groupby(level=["sample", "budget_s", "repeat"]):
        for arm in w["elapsed_s"].columns:
            if arm == baseline:
                continue
            candidate = g["strict_certificate"][arm].astype(bool)
            control = g["strict_certificate"][baseline].astype(bool)
            paired = (g["elapsed_s"][arm] / g["elapsed_s"][baseline])[candidate & control]
            quality = (g["cutoff_upper"][arm] - g["cutoff_upper"][baseline]).median()
            pairs.append(dict(sample=sample, budget_s=budget, repeat=repeat, method=arm,
                              common=len(paired), wins=(candidate & ~control).sum(),
                              losses=(control & ~candidate).sum(), median_ratio=paired.median(),
                              median_upper_difference=quality))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(output.with_name(output.stem + "_paired.csv"), index=False)
    print(pairs.round(4).to_string(index=False), flush=True)


def independent_short_windows(frozen, include_lift=False):
    from audit_exact_benders import Window, native_milp, physical_score

    representatives = {}
    for panel, case in frozen:
        representatives.setdefault((panel, case[0], len(case[2])), case)
    count = 0
    maximum = 0.
    for _, _, paths, targets, limit in representatives.values():
        for horizon, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(paths[:size, :horizon], targets[:horizon], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            methods = ((synergy, AGG_SCAN), (synergy, LIFT_SCAN), (synergy, AGG_PREFIX)) if include_lift else (
                (solve, arm) for arm in ARMS
            )
            for solve_arm, arm in methods:
                result = solve_arm(window, budget=3., method=arm)
                physical = physical_score(window, result.plan)
                np.testing.assert_allclose(physical, result.objective, atol=3e-7, rtol=0.)
                maximum = max(maximum, result.bound - reference.fun, reference.fun - physical)
                assert result.bound <= reference.fun + 1e-5
                assert reference.fun <= physical + 1e-5
                assert result.tight
                count += 1
    print(f"{count} independent short-window bracket checks, largest discrepancy {maximum:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, nargs="+", default=[6, 7, 8])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--scip", action="store_true")
    parser.add_argument("--synergy", action="store_true")
    parser.add_argument("--lift", action="store_true")
    args = parser.parse_args()
    main_set, holdout = list(frozen_cases()), list(windows())
    assert len(main_set) == 46 and len(holdout) == 34
    assert {key(*x) for x in main_set}.isdisjoint({key(*x) for x in holdout})
    if args.short:
        independent_short_windows(main_set, include_lift=args.lift)
        return
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in ARMS})
    if args.lift:
        arms = AGG_SCAN, LIFT_SCAN, AGG_PREFIX
        replay.SOLVERS.update({arm: (exact_benders, synergy) for arm in arms})
        schedule = ((1, .25), (2, .25), (1, 1.25))
        write_jobs(args.out, jobs(main_set, holdout, schedule, arms=arms), run, args.cpus)
    elif args.synergy:
        replay.SOLVERS.update({arm: (exact_benders, synergy) for arm in SYNERGY})
        schedule = ((1, .25), (2, .25), (1, 1.25))
        write_jobs(args.out, jobs(main_set, holdout, schedule, arms=SYNERGY), run, args.cpus)
    elif args.scip:
        arms = PATH_SCAN, AGG_SCAN, AGG_PREFIX
        replay.SOLVERS.update({arm: (exact_benders, synergy) for arm in arms})
        groups = {}
        for panel, case in main_set:
            groups.setdefault((case[0], len(case[2])), []).append((panel, case))
        selected = [group[i] for group in groups.values() for i in sorted({0, len(group) - 1})]
        write_jobs(args.out, jobs(selected, [], ((1, 2.5), (2, 2.5)), arms=arms),
                   run_scipped, args.cpus)
    else:
        schedule = ((1, .25), (2, .25), (1, 1.25))
        write_jobs(args.out, jobs(main_set, holdout, schedule), run, args.cpus)
    baseline = AGG_SCAN if args.lift else PATH_SCAN if args.synergy or args.scip else MULTICUT
    summarize(args.out, baseline=baseline)


if __name__ == "__main__":
    main()
