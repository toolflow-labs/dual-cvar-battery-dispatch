"""Share the active affine branches between mean and CVaR cut oracles."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from structured_cvar import TailEnvelope, exact_benders, path_losses, weighted_tail
import prefix_direct
from common_panel import replay, write_jobs
from run_prefix_direct import grouped_data, phase_jobs, prepare, run
from cut_dispatch import ETA, LOSS


class ExcursionCache:
    reference = None
    data = None
    net = None
    mass = None


class SharedRisk(TailEnvelope):
    def __init__(self, *args, cache, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = cache
        self.cache.net = self.net
        self.cache.mass = self.mass

    def evaluate(self, values):
        data = path_losses(self.window, self.net, values)
        self.cache.reference, self.cache.data = values, data
        return data, [weighted_tail(risk, self.mass) for risk in data[0]]


class SharedMean(prefix_direct.ScanStagePool):
    def __init__(self, window, lp, *, cache):
        super().__init__(window, lp)
        self.cache = cache
        self.cached = None

    def separate(self, solver, values):
        self.cached = self.cache.data if self.cache.reference is values else None
        return super().separate(solver, values)

    def supports(self, points):
        if self.cached is None:
            return super().supports(points)
        _, _, direct, perspective, excess = self.cached
        net, mass = self.cache.net, self.cache.mass
        use_mode = self.window.mode
        # Reuse the risk oracle's array positions, incl. merged duplicate paths.
        first = mass @ direct
        second = mass @ perspective
        first_moment = mass @ np.where(direct, net, 0.)
        second_moment = mass @ np.where(perspective, net, 0.)
        import_mass = mass @ excess
        import_moment = mass @ np.where(excess, net, 0.)
        return np.column_stack((
            -self.export_weight * (first_moment + second_moment)
            + self.import_weight * (import_moment - self.window.limit * import_mass),
            self.export_weight * (-ETA * first * ~use_mode - ETA / LOSS * second),
            self.export_weight * (-first * use_mode + ETA**2 / LOSS * second)
            + self.import_weight * import_mass,
            self.export_weight * second_moment,
        ))


def solve(window, *, budget, start=None, method="shared_tail_stage"):
    if method != "shared_tail_stage":
        stage = "prefix_direct" if method == "prefix_tail_stage" else "sparse_scan"
        with patch.object(exact_benders, "PathRecourse", TailEnvelope):
            return prefix_direct.solve(window, budget=budget, start=start, method=stage)
    cache = ExcursionCache()

    def new_mean(window, lp):
        return SharedMean(window, lp, cache=cache)

    def new_risk(*args, **kwargs):
        return SharedRisk(*args, **kwargs, cache=cache)

    with (patch.object(exact_benders, "marginal_model", prefix_direct.stage_model),
          patch.object(exact_benders, "MarginPool", new_mean),
          patch.object(exact_benders, "PathRecourse", new_risk)):
        return exact_benders.solve(window, budget=budget, start=start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main, held = prepare()
    arms = ("scan_tail_stage", "shared_tail_stage", "prefix_tail_stage")
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in arms})
    if args.pilot:
        main = [g[i] for g in grouped_data(main).values() for i in (0, -1)]
        held = []
    groups = [("main", *x) for x in main] + [("holdout", *x) for x in held]
    schedules = [(1, .15), (1, .25), (1, 1.25)]
    write_jobs(args.out, phase_jobs(groups, arms, schedules), run, args.cpus)
    data = pd.read_csv(args.out)
    summary = data.groupby(["sample", "budget_s", "method"]).agg(
        windows=("origin", "count"), timely=("strict_certificate", "sum"),
        median_s=("elapsed_s", "median"), calls=("solver_calls", "median"),
    )
    bounds = data.groupby(["sample", "site", "origin", "paths"]).agg(
        largest_lower=("end_lower", "max"), smallest_upper=("end_upper", "min"),
    )
    assert (bounds.largest_lower <= bounds.smallest_upper + 1e-4).all()
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.csv"))
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
