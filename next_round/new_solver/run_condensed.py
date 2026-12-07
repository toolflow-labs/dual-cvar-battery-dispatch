"""Benchmark and independent integer audit of the condensed battery master."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from condensed_master import AGG_PREFIX, METHOD, exact_benders, solve
from audit_exact_benders import Window, native_milp, physical_score
from common_panel import replay, write_jobs
from held_dates import later_dates
from run_mirrored import scip_worker
from run_prefix_direct import grouped_data, phase_jobs, prepare, run
from run_risk_redesign import summarize


def verify(main, out):
    rows = []
    for group in grouped_data(main).values():
        panel, (site, origin, net, time, limit) = group[0]
        for h, size, initial, shift in ((8, 17, 20.001, 0), (12, 29, 179.999, 0),
                                       (12, 29, 100., 70.)):
            window = Window.make(net[:size, :h] + shift, time[:h], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for method in (AGG_PREFIX, METHOD):
                result = solve(window, budget=3., method=method)
                truth = physical_score(window, result.plan)
                np.testing.assert_allclose(truth, result.objective, atol=3e-7, rtol=0.)
                assert result.bound <= reference.fun + 1e-5
                assert truth >= reference.fun - 1e-5
                assert result.tight
                rows.append(dict(panel=panel, site=site, origin=origin, method=method,
                                 horizon=h, paths=size, initial=initial, load_shift=shift,
                                 modes=int(window.mode.sum()), native=reference.fun,
                                 lower=result.bound, upper=truth))
    pd.DataFrame(rows).to_csv(out.with_name(out.stem + "_native_audit.csv"), index=False)
    print(f"{len(rows)} audited native MILP brackets.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, default=[4, 5])
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--new-dates", action="store_true")
    cli.add_argument("--scip", action="store_true")
    args = cli.parse_args()
    main, holdout = prepare()
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in (AGG_PREFIX, METHOD)})
    if args.verify:
        verify(main, args.out)
    schedules = [(1, .25), (2, .25), (1, 1.25)]
    if args.pilot or args.scip:
        panel = [("main", *group[i]) for group in grouped_data(main).values() for i in (0, -1)]
        schedules = [(1, 2.5), (2, 2.5)] if args.scip else [(1, .25), (2, .25)]
    elif args.new_dates:
        panel, _ = later_dates(main, holdout)
        assert len(panel) == 184
    else:
        panel = [("main", *case) for case in main] + [("holdout", *case) for case in holdout]
    write_jobs(args.out, phase_jobs(panel, (AGG_PREFIX, METHOD), schedules),
               scip_worker if args.scip else run, args.cpus)
    summarize(args.out, baseline=AGG_PREFIX)


if __name__ == "__main__":
    main()
