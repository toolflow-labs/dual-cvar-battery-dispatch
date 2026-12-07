"""Recheck the deadline comparison with matched, reversible method order."""

from __future__ import annotations

import argparse
from itertools import permutations
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import highspy
import numpy as np
import pandas as pd

import expected_cuts
from common_panel import frozen_cases, replay, run_exact, write_jobs
from expected_cuts import exact_benders
from holdout import key, windows
from cut_dispatch import ABS_TOL, NUM_TOL, REL_TOL

FOUR = "four_period_cut"
ONE = "one_period_cut"
PROJECTED = "projected_expectation"
ARMS = (FOUR, ONE, PROJECTED)
ORDERS = tuple(permutations(ARMS))
CASE_KEYS = ["sample", "panel", "site", "origin", "paths"]


def period_cut(window, *, budget, start=None, method=ONE):
    with patch.object(expected_cuts, "BLOCK", 1):
        return expected_cuts.ordinary_cost_cuts(window, budget=budget, start=start)


def jobs_for(cases, schedules, seed, arms=ARMS):
    orders = tuple(permutations(arms))
    pending = []
    for pos, (sample, panel, case) in enumerate(cases):
        for phase, (repeat, budget) in enumerate(schedules):
            order = orders[(pos + phase // 2) % len(orders)]
            if phase % 2:
                order = tuple(reversed(order))
            pending.append((sample, repeat, (panel, case, budget, order)))
    order = np.random.default_rng(seed).permutation(len(pending))
    return [pending[i] for i in order]


def run(task):
    sample, repeat, case = task
    return [
        dict(row, sample=sample, repeat=repeat, order=order)
        for order, row in enumerate(run_exact(case), 1)
    ]


def run_scip(task):
    from cross_engine import run as cross_solver_run

    sample, repeat, case = task
    return [
        dict(row, sample=sample, repeat=repeat, order=order)
        for order, row in enumerate(cross_solver_run(("SCIP", case)), 1)
    ]


def summarize(raw, out):
    df = pd.read_csv(raw)
    df["elapsed_ms"] = 1000 * df.elapsed_s
    df["solver_ms"] = 1000 * df.solver_s
    df["other_ms"] = df.elapsed_ms - df.solver_ms
    tolerance = np.maximum(ABS_TOL, REL_TOL * np.abs(df.cutoff_upper)) + NUM_TOL
    df["callback_gap_pass"] = df.cutoff_upper - df.cutoff_lower <= tolerance
    intervals = df.groupby(CASE_KEYS).agg(highest_lb=("end_lower", "max"), lowest_ub=("end_upper", "min"))
    assert (intervals.highest_lb <= intervals.lowest_ub + 1e-4).all()

    summary = df.groupby(["sample", "budget_s", "repeat", "method"]).agg(
        windows=("origin", "size"),
        strict=("strict_certificate", "sum"),
        callback_gap_pass=("callback_gap_pass", "sum"),
        elapsed_ms=("elapsed_ms", "median"),
        solver_ms=("solver_ms", "median"),
        other_ms=("other_ms", "median"),
        solver_calls=("solver_calls", "median"),
    )
    summary.to_csv(out / f"{raw.stem}_summary.csv", float_format="%.9g")
    print(summary.to_string(float_format=lambda x: f"{x:.2f}"), flush=True)

    indices = CASE_KEYS + ["budget_s", "repeat"]
    combined = df.pivot(index=indices, columns="method",
                        values=["strict_certificate", "elapsed_s", "cutoff_upper"])
    comparison = combined.groupby(level=["sample", "budget_s", "repeat"])
    paired = []
    for (sample, budget, repeat), part in comparison:
        ordinary = part["strict_certificate"][ONE].astype(bool)
        projected = part["strict_certificate"][PROJECTED].astype(bool)
        both = ordinary & projected
        time_ratio = part["elapsed_s"][PROJECTED][both] / part["elapsed_s"][ONE][both]
        native = part["cutoff_upper"].join(intervals.lowest_ub, on=CASE_KEYS)
        difference = (native[ONE] - native[PROJECTED]) * 100 / native.lowest_ub.abs().clip(lower=1.)
        paired.append(dict(sample=sample, budget_s=budget, repeat=repeat, both=int(both.sum()),
                           projected_only=int((projected & ~ordinary).sum()),
                           ordinary_only=int((ordinary & ~projected).sum()),
                           median_projected_to_ordinary_time=time_ratio.median(),
                           mean_projected_cutoff_value_gain_pp=difference.mean(),
                           median_projected_cutoff_value_gain_pp=difference.median()))
    paired = pd.DataFrame(paired)
    paired.to_csv(out / f"{raw.stem}_paired.csv", index=False, float_format="%.9g")
    print(paired.to_string(index=False, float_format=lambda x: f"{x:.4g}"), flush=True)


def isolated_cases(cases):
    groups = {}
    for item in cases:
        sample, _, (site, _, paths, _, _) = item
        groups.setdefault((sample, site, len(paths)), []).append(item)
    return [group[i] for group in groups.values() for i in sorted({0, len(group) - 1})]


def check_short_reference(cases, out):
    from audit_exact_benders import Window, native_milp, physical_score

    groups = {}
    for panel, case in cases:
        groups.setdefault((panel, case[0], len(case[2])), case)
    rows = []
    for (panel, site, source_paths), (_, origin, paths, timestamps, limit) in groups.items():
        for horizon, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(paths[:size, :horizon], timestamps[:horizon], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for arm in ARMS:
                _, solve = replay.SOLVERS[arm]
                result = solve(window, budget=3.)
                physical = physical_score(window, result.plan)
                np.testing.assert_allclose(physical, result.objective, atol=3e-7, rtol=0.)
                assert result.bound <= reference.fun + 1e-5
                assert reference.fun <= physical + 1e-5
                assert result.tight
                rows.append(dict(panel=panel, site=site, origin=origin, source_paths=source_paths,
                                 horizon=horizon, paths=size, initial=initial, method=arm,
                                 native_optimum=reference.fun, lower=result.bound, upper=physical))
    pd.DataFrame(rows).to_csv(out / "short_reference.csv", index=False)
    print(f"{len(rows) // len(ARMS)} short independent integer models, all {len(rows)} certificates verified.")


def setup_probe(cases, out):
    records = []
    for pos, (_, (site, origin, paths, timestamps, limit)) in enumerate(cases):
        window = replay.Window.make(paths, timestamps, replay.INITIAL, replay.CAPACITY, limit)
        for repeat in range(3):
            arms = (ONE, PROJECTED)
            for arm in arms if (pos + repeat) % 2 == 0 else arms[::-1]:
                started = perf_counter()
                if arm == ONE:
                    with patch.object(expected_cuts, "BLOCK", 1):
                        lp, *_ = expected_cuts.expected_model(window)
                        compiled = perf_counter()
                        rows_before = lp.num_row_
                        pool = expected_cuts.ExpectedCostCuts(window, lp)
                else:
                    with (
                        patch.object(exact_benders.path_dispatch, "core_lp", exact_benders.add_soc_bounds),
                        patch.object(exact_benders.lazy_marginal, "core_lp", exact_benders.add_soc_bounds),
                    ):
                        lp, *_ = exact_benders.marginal_model(window, strong=True)
                        compiled = perf_counter()
                        rows_before = lp.num_row_
                        pool = exact_benders.MarginPool(window, lp)
                ended = perf_counter()
                records.append(dict(site=site, origin=origin, paths=len(paths), repeat=repeat + 1,
                                    method=arm, compile_ms=1000 * (compiled - started),
                                    index_ms=1000 * (ended - compiled), total_ms=1000 * (ended - started),
                                    rows_before=rows_before, preseed_rows=lp.num_row_, columns=lp.num_col_))
                del lp, pool
    probe = pd.DataFrame(records)
    probe.to_csv(out / "setup.csv", index=False)
    print(probe.groupby(["paths", "method"]).median(numeric_only=True).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--isolated", action="store_true")
    mode.add_argument("--scip", action="store_true")
    mode.add_argument("--short-reference", action="store_true")
    mode.add_argument("--setup-probe", action="store_true")
    args = parser.parse_args()
    assert set(args.cpus) <= os.sched_getaffinity(0)
    replay.SOLVERS[FOUR] = (exact_benders, expected_cuts.ordinary_cost_cuts)
    replay.SOLVERS[ONE] = (exact_benders, period_cut)
    replay.SOLVERS[PROJECTED] = (exact_benders, exact_benders.solve)
    main_cases, held_out_cases = list(frozen_cases()), list(windows())
    assert len(main_cases) == 46 and len(held_out_cases) == 34
    assert not {key(*x) for x in main_cases}.intersection(key(*x) for x in held_out_cases)
    cases = [("main", *x) for x in main_cases] + [("holdout", *x) for x in held_out_cases]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scip:
        import pyscipopt

        print(f"SCIP via PySCIPOpt {pyscipopt.__version__}, cores {args.cpus}", flush=True)
    else:
        print(f"HiGHS {highspy.Highs().version()}, cores {args.cpus}", flush=True)
    started = perf_counter()
    if args.short_reference:
        os.sched_setaffinity(0, {args.cpus[0]})
        check_short_reference(main_cases, args.out)
        return
    if args.setup_probe:
        os.sched_setaffinity(0, {args.cpus[0]})
        setup_probe(main_cases, args.out)
        return
    if args.isolated:
        assert len(args.cpus) == 1
        os.sched_setaffinity(0, {args.cpus[0]})
        raw = args.out / "isolated.csv"
        work = jobs_for(isolated_cases(cases), [(1, 1.25), (2, 1.25)], 2048, (ONE, PROJECTED))
        pd.DataFrame(row for task in work for row in run(task)).to_csv(raw, index=False)
    elif args.scip:
        raw = args.out / "scip.csv"
        sample = isolated_cases(cases[:len(main_cases)])
        write_jobs(raw, jobs_for(sample, [(1, 2.5), (2, 2.5)], 4480), run_scip, args.cpus)
    else:
        raw = args.out / "repeated.csv"
        schedules = [(1, .25), (2, .25), (3, .25), (1, .50), (1, 1.25)]
        write_jobs(raw, jobs_for(cases, schedules, 20261205), run, args.cpus)
    summarize(raw, args.out)
    print(f"Complete in {perf_counter() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
