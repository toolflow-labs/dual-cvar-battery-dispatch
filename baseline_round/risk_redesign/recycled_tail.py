"""Generate additional valid CVaR cuts from feasible alternative tail weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from structured_cvar import CUT_TOL, TailEnvelope, exact_benders
import prefix_direct
from run_prefix_direct import phase_jobs, prepare, run
from common_panel import frozen_cases, replay, write_jobs


class RecycledTail(TailEnvelope):
    """Use recent or cross-metric tail weights, with exact separation retained."""

    reuse = "cross"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.previous = None

    def separate(self, solver, values, *, promote=True):
        data, tails = self.evaluate(values)
        alternatives = tails[::-1] if self.reuse == "cross" else self.previous
        candidates = []
        for metric, (selected, weights, _) in enumerate(tails):
            eta = values[self.eta[metric]]
            if data[0][metric, selected] @ weights - eta <= CUT_TOL:
                continue
            candidates.append(self.supporting_row(metric, metric, selected, weights, values, data))
            if alternatives is not None:
                extra_ids, extra_mass, _ = alternatives[metric]
                if data[0][metric, extra_ids] @ extra_mass - eta > CUT_TOL:
                    candidates.append(self.supporting_row(metric, metric, extra_ids, extra_mass, values, data))
        self.previous = tails
        return self.install(solver, candidates)


class PreviousTail(RecycledTail):
    reuse = "previous"


def solve(window, *, budget, start=None, method="aggregate_tail"):
    oracle = {"aggregate_tail": TailEnvelope, "cross_tail": RecycledTail,
              "previous_tail": PreviousTail}[method]
    with patch.object(exact_benders, "PathRecourse", oracle):
        return prefix_direct.solve(window, budget=budget, start=start, method="sparse_scan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main, held = prepare()
    arms = ("aggregate_tail", "cross_tail", "previous_tail")
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in arms})
    if args.pilot:
        categories = {}
        for panel, case in frozen_cases():
            categories.setdefault((case[0], len(case[2])), []).append((panel, case))
        main = [g[i] for g in categories.values() for i in (0, -1)]
        held = []
    cases = [("main", *x) for x in main] + [("holdout", *x) for x in held]
    write_jobs(args.out, phase_jobs(cases, arms, [(1, .15), (1, .25), (1, 1.25)]), run, args.cpus)
    raw = pd.read_csv(args.out)
    totals = raw.groupby(["sample", "budget_s", "method"]).agg(
        windows=("origin", "count"), timely=("strict_certificate", "sum"),
        median_s=("elapsed_s", "median"), calls=("solver_calls", "median"),
        median_rows=("rows", "median"),
    )
    bounds = raw.groupby(["sample", "site", "origin", "paths"]).agg(
        largest_lower=("end_lower", "max"), smallest_upper=("end_upper", "min"),
    )
    assert (bounds.largest_lower <= bounds.smallest_upper + 1e-4).all()
    totals.to_csv(args.out.with_name(args.out.stem + "_summary.csv"))
    print(totals.round(4).to_string())


if __name__ == "__main__":
    main()
