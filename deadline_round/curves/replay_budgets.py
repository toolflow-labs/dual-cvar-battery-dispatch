"""Paired independent per-budget solver replays on the frozen household cases.

Incumbents only become visible once the program has reconstructed and evaluated
the native schedule. A late solver callback cannot replace an earlier plan.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import current_process
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "advance_round/robustness")]

from scenario_scale import (CAPACITY, DATES, INITIAL, ISSUE_SLOTS, LIMIT, Window,
                            choose_paths, complete_series, physical_score)
import cut_dispatch
import lazy_marginal
import path_dispatch


SOLVERS = {
    "matrix_adaptive": (cut_dispatch, cut_dispatch.extensive_solve),
    "hull_full": (path_dispatch, path_dispatch.block_solver),
    "path_hull": (path_dispatch, path_dispatch.block_solver),
    "lazy_hull": (lazy_marginal, lazy_marginal.lazy_hull),
}
REQUIRED = {name for name in SOLVERS}
COLUMNS = ("panel", "site", "origin", "paths", "budget_s", "method", "elapsed_s",
           "solver_s", "solver_calls", "end_upper", "end_lower", "strict_certificate",
           "release_s", "cutoff_upper", "cutoff_lower", "finished_by_cutoff",
           "better_than_idle", "idle_score", "rows", "columns", "status")


def assign_core(cores):
    identity = current_process()._identity[-1]
    os.sched_setaffinity(0, {cores[(identity - 1) % len(cores)]})


def cases(panel):
    if panel == "scale":
        for site in ("c", "f"):
            series = complete_series(site)
            for date in DATES[1:]:
                for slot in ISSUE_SLOTS:
                    _, _, paths, targets, now = choose_paths(series, date, slot)
                    for count in (400, 800):
                        yield (site, str(series.index[now]), paths[:count], targets, LIMIT)
    else:
        for site in ("c", "f"):
            with np.load(ROOT / f"qualify_round/bess_external/umass_{site}.npz") as saved:
                for day in range(12):
                    for slot in (10, 26, 35):
                        paths = saved["c4"][day, slot]
                        targets = saved["target"][day, slot]
                        yield (site, str(pd.Timestamp(targets[0])), paths, targets, 353.4)


def measure(case, budget, method, panel):
    site, origin, data, targets, limit = case
    module, solve = SOLVERS[method]
    audit_window = Window.make(data, targets, INITIAL, CAPACITY, limit)
    idle = audit_window.idle()
    idle_score = physical_score(audit_window, idle)
    visible_plan, visible_upper = idle, idle_score
    visible_time, visible_lower = 0., -np.inf
    source_incumbent, source_lower = module.incumbent, module.valid_lower

    def track_incumbent(window, values, old_plan, old_upper):
        nonlocal visible_time, visible_plan, visible_upper
        plan, upper = source_incumbent(window, values, old_plan, old_upper)
        arrival = perf_counter() - start
        if arrival <= budget and upper < visible_upper:
            visible_time, visible_plan, visible_upper = arrival, plan, upper
        return plan, upper

    def track_lower(info, status, is_mip):
        nonlocal visible_lower
        lower = source_lower(info, status, is_mip)
        if perf_counter() - start <= budget:
            visible_lower = max(visible_lower, lower)
        return lower

    with ExitStack() as context:
        context.enter_context(patch.object(module, "incumbent", track_incumbent))
        context.enter_context(patch.object(module, "valid_lower", track_lower))
        start = perf_counter()
        window = Window.make(data, targets, INITIAL, CAPACITY, limit)
        options = {} if method == "lazy_hull" else {"method": method}
        result = solve(window, budget=budget, start=start, **options)
        elapsed = perf_counter() - start

    if elapsed <= budget and result.objective < visible_upper:
        visible_time, visible_plan, visible_upper = elapsed, result.plan, result.objective
    if elapsed <= budget:
        visible_lower = max(visible_lower, result.bound)

    independent_upper = physical_score(audit_window, result.plan)
    independent_cutoff = physical_score(audit_window, visible_plan)
    np.testing.assert_allclose(independent_upper, result.objective, rtol=2e-13, atol=8e-8)
    np.testing.assert_allclose(independent_cutoff, visible_upper, rtol=2e-13, atol=8e-8)
    assert visible_lower <= independent_cutoff + 1e-4
    return dict(zip(COLUMNS, (
        panel, site, origin, len(data), budget, method,
        elapsed, result.solver_seconds, result.calls, independent_upper, result.bound,
        bool(elapsed <= budget and result.tight), visible_time, independent_cutoff,
        visible_lower, bool(elapsed <= budget), bool(independent_cutoff < idle_score - 1e-7),
        idle_score, result.rows, result.columns, result.status,
    ), strict=True))


def replay(task):
    panel, case, budget, arms = task
    return [measure(case, budget, arm, panel) for arm in arms]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", choices=("scale", "hundred"), required=True)
    cli.add_argument("--budget", nargs="+", type=float, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, required=True)
    cli.add_argument("--methods", nargs="+", choices=tuple(SOLVERS), default=list(SOLVERS))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    limits = args.budget
    arms = args.methods
    assert len(set(arms)) == len(arms)
    assert len(set(limits)) == len(limits) and min(limits) > 0
    cases_for_run = list(cases(args.panel))
    tasks = []
    for j, limit in enumerate(limits):
        for i, case in enumerate(cases_for_run):
            shift = (j + i) % len(arms)
            tasks.append((args.panel, case, limit, arms[shift:] + arms[:shift]))
    order = np.random.default_rng(12945).permutation(len(tasks))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with (ProcessPoolExecutor(max_workers=len(args.cpus), initializer=assign_core,
                              initargs=(args.cpus,)) as pool,
          args.out.open("w") as target):
        for count, rows in enumerate(pool.map(replay, [tasks[key] for key in order]), start=1):
            pd.DataFrame(rows, columns=COLUMNS).to_csv(target, index=False, header=(count == 1))
            target.flush()
            if count == len(tasks) or count % 20 == 0:
                print(f"{args.panel} {count}/{len(tasks)} comparisons", flush=True)


if __name__ == "__main__":
    main()
