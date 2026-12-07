"""Frozen compared benchmark of three exact cold-start cut probes."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from early_probes import AGG_PREFIX, CENTERED, COMBINED, MIDPOINT, PHYSICAL, exact_benders, solve
from audit_exact_benders import Window, native_milp, physical_score
from common_panel import replay, write_jobs
from held_dates import later_dates
from run_mirrored import scip_worker
from run_prefix_direct import grouped_data, phase_jobs, prepare, run
from run_risk_redesign import summarize


def verify(cases, methods, output):
    rows = []
    for group in grouped_data(cases).values():
        panel, (site, origin, net, time, limit) = group[0]
        for h, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(net[:size, :h], time[:h], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for arm in methods:
                _, solver = replay.SOLVERS[arm]
                result = solver(window, budget=3., method=arm)
                truth = physical_score(window, result.plan)
                np.testing.assert_allclose(truth, result.objective, atol=3e-7, rtol=0.)
                assert result.bound <= reference.fun + 1e-5
                assert truth >= reference.fun - 1e-5
                assert result.tight
                rows.append(dict(panel=panel, site=site, origin=origin, method=arm,
                                 horizon=h, paths=size, initial=initial, native=reference.fun,
                                 lower=result.bound, upper=truth))
    pd.DataFrame(rows).to_csv(output.with_name(output.stem + "_native_audit.csv"), index=False)
    print(f"{len(rows)} native MILP brackets passed.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, default=[4, 5])
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--new-dates", action="store_true")
    cli.add_argument("--scip", action="store_true")
    cli.add_argument("--scip-feasibility", type=float, default=1e-8)
    cli.add_argument("--methods", nargs="+", default=[AGG_PREFIX, CENTERED, COMBINED, MIDPOINT, PHYSICAL])
    args = cli.parse_args()
    main_cases, holdout = prepare()
    from condensed_master import METHOD as condensed_method, solve as solve_condensed

    replay.SOLVERS.update({name: (exact_benders, solve) for name in args.methods})
    replay.SOLVERS[condensed_method] = (exact_benders, solve_condensed)
    if args.verify:
        verify(main_cases, args.methods, args.out)
    schedules = [(1, .25), (2, .25), (1, 1.25)]
    if args.pilot or args.scip:
        panel = [("main", *group[i]) for group in grouped_data(main_cases).values() for i in (0, -1)]
        schedules = [(1, 2.5), (2, 2.5)] if args.scip else [(1, .25), (2, .25)]
    elif args.new_dates:
        panel, _ = later_dates(main_cases, holdout)
        assert len(panel) == 184
    else:
        panel = [("main", *case) for case in main_cases] + [("holdout", *case) for case in holdout]
    worker = partial(scip_worker, feasibility=args.scip_feasibility) if args.scip else run
    write_jobs(args.out, phase_jobs(panel, tuple(args.methods), schedules), worker, args.cpus)
    summarize(args.out, baseline=AGG_PREFIX)


if __name__ == "__main__":
    main()
