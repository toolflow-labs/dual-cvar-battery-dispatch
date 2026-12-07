"""Paired cold-start benchmark and correctness checks for direct prefix cuts."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

import prefix_direct
from audit_exact_benders import Window, native_milp, physical_score
from audit_period_reversal import period_cut
from common_panel import frozen_cases, replay, run_exact, write_jobs
from holdout import key, windows
from cut_dispatch import ETA, POWER


def prepare():
    ordinary = ("ordinary_period", (prefix_direct.exact_benders, period_cut))
    replay.SOLVERS[ordinary[0]] = ordinary[1]
    for arm in ("sparse_scan", "prefix_direct", "prefix_split"):
        replay.SOLVERS[arm] = (prefix_direct.exact_benders, prefix_direct.solve)
    replay.SOLVERS["eager_projection"] = (prefix_direct.exact_benders, prefix_direct.exact_benders.solve)
    main, held = list(frozen_cases()), list(windows())
    assert len(main) == 46 and len(held) == 34
    assert not {key(*x) for x in main}.intersection(key(*x) for x in held)
    return main, held


def phase_jobs(cases, arms, schedules):
    orders = tuple(permutations(arms))
    work = []
    for position, (group, panel, case) in enumerate(cases):
        for slot, (repeat, budget) in enumerate(schedules):
            order = orders[(position + slot // 2) % len(orders)]
            if slot % 2:
                order = order[::-1]
            work.append((group, repeat, (panel, case, budget, order)))
    order = np.random.default_rng(20261206).permutation(len(work))
    return [work[i] for i in order]


def run(item):
    group, repeat, case = item
    return [dict(row, sample=group, repeat=repeat, arm_position=i)
            for i, row in enumerate(run_exact(case), 1)]


def grouped_data(cases):
    selected = {}
    for panel, case in cases:
        group = (case[0], len(case[2]))
        selected.setdefault(group, []).append((panel, case))
    return selected


def verify(main, held):
    random = np.random.default_rng(226127)
    max_error = check_count = 0
    for _, (_, _, net, time, limit) in main + held:
        window = Window.make(net, time, 100., limit=limit)
        h = window.h
        benchmark = prefix_direct.ScanStagePool(window, None)
        direct = prefix_direct.PrefixStagePool(window, None)
        split = prefix_direct.SplitPrefixStagePool(window, None)
        points, scans = [], []
        for idx in range(24):
            mode = random.uniform(0., 1., h) if idx else np.zeros(h)
            if idx == 1:
                mode[:] = 1.
            charge = random.uniform(0., POWER, h) * mode
            discharge = random.uniform(0., POWER, h) * (1. - mode)
            point = np.column_stack((ETA * charge - discharge / ETA, charge - discharge, mode))
            points.append(point)
            vector = benchmark.supports(point)
            scans.append(vector[:, 0] + np.einsum("ij,ij->i", vector[:, 1:], point))
        for point, expected in zip(points, scans, strict=True):
            for oracle in (direct, split):
                rows = oracle.supports(point).reshape(-1, h, 4)
                evaluate = rows[:, :, 0] + np.einsum("rhi,hi->rh", rows[:, :, 1:], point)
                max_error = max(max_error, np.max(np.abs(evaluate.sum(axis=0) - expected)))
                np.testing.assert_allclose(evaluate.sum(axis=0), expected, atol=2e-8, rtol=0.)
                for trial, bound in zip(points, scans, strict=True):
                    lower = rows[:, :, 0] + np.einsum("rhi,hi->rh", rows[:, :, 1:], trial)
                    assert np.max(lower.sum(axis=0) - bound) < 2e-8
                    check_count += 1
    n = 0
    for group in grouped_data(main).values():
        _, (_, _, net, time, limit) = group[0]
        for h, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(net[:size, :h], time[:h], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for arm in ("ordinary_period", "sparse_scan", "prefix_direct", "prefix_split"):
                _, solver = replay.SOLVERS[arm]
                trial = solver(window, budget=3., method=arm)
                actual = physical_score(window, trial.plan)
                np.testing.assert_allclose(actual, trial.objective, atol=3e-7, rtol=0.)
                assert trial.bound <= reference.fun + 1e-5 <= actual + 2e-5
                assert trial.tight
                n += 1
    print(f"{check_count} valid support checks; max pointwise objective error {max_error:.3g}; "
          f"{n} comparisons against native binary MILPs.", flush=True)


def summarize(result):
    data = pd.read_csv(result)
    matched = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    times = data.pivot(index=matched, columns="method", values=["elapsed_s", "strict_certificate"])
    balls = data.groupby(["sample", "site", "origin", "paths"]).agg(
        max_lower=("end_lower", "max"), min_upper=("end_upper", "min"))
    assert (balls.max_lower <= balls.min_upper + 1e-4).all()
    results = data.groupby(["sample", "budget_s", "repeat", "method"]).agg(
        n=("origin", "count"), timely=("strict_certificate", "sum"), median_s=("elapsed_s", "median"),
        solver_s=("solver_s", "median"), solver_calls=("solver_calls", "median"),
    )
    results.to_csv(result.with_name(result.stem + "_summary.csv"))
    print(results.round(4).to_string())
    for (panel, budget, repeat), t in times.groupby(level=["sample", "budget_s", "repeat"]):
        for arm in times["elapsed_s"].columns:
            if arm == "ordinary_period":
                continue
            ok = t["strict_certificate"]["ordinary_period"] & t["strict_certificate"][arm]
            ratio = t["elapsed_s"][arm][ok] / t["elapsed_s"]["ordinary_period"][ok]
            print(panel, budget, repeat, arm, f"common={ok.sum()}, paired ratio={ratio.median():.3f}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cpus", type=int, nargs="+", required=True)
    cli.add_argument("--methods", nargs="+", default=["ordinary_period", "sparse_scan", "prefix_direct", "prefix_split"])
    cli.add_argument("--budgets", nargs="+", type=float, default=[.25, .5, 1.25])
    cli.add_argument("--repeats", type=int, default=1)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    main, held = prepare()
    if args.verify:
        verify(main, held)
    if args.pilot:
        main = [group[i] for group in grouped_data(main).values() for i in (0, -1)]
        held = []
    cases = [("main", *x) for x in main] + [("holdout", *x) for x in held]
    schedules = [(rep + 1, budget) for budget in args.budgets for rep in range(args.repeats)]
    write_jobs(args.out, phase_jobs(cases, args.methods, schedules), run, args.cpus)
    summarize(args.out)


if __name__ == "__main__":
    main()
