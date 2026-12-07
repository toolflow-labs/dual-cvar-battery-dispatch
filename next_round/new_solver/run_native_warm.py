"""Check complete incumbent injection on the pre-existing late-certificate set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from native_warm import AGG_PREFIX, COMBINED, CONDENSED, FULL, FULL_COMBINED, FULL_CONDENSED
from native_warm import exact_benders, full_layout, solve
from common_panel import replay, write_jobs
from cut_dispatch import CVAR_WEIGHT, DT, PEAK_WEIGHT, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, Window
from held_dates import later_dates
from run_prefix_direct import phase_jobs, prepare, run
from run_risk_redesign import summarize

HARD_SET = "baseline_round/risk_redesign/results/held_dates.csv"


def targeted_cases(panel, hard_set):
    earlier = pd.read_csv(hard_set)
    hard = earlier.loc[(earlier.method == AGG_PREFIX) & (earlier.budget_s == .25)
                        & ~earlier.strict_certificate, ["site", "origin", "paths"]]
    keys = {tuple(values) for values in hard.itertuples(index=False, name=None)}
    chosen = []
    for sample, group, case in panel:
        site, origin, net, *_ = case
        if (site, origin, len(net)) in keys:
            chosen.append((sample, group, case))
    assert len(chosen) == len(keys) == 4
    return chosen


def verify(cases):
    for _, _, (_, _, net, targets, limit) in cases:
        window = Window.make(net, targets, 100., limit=limit)
        solved = solve(window, budget=2.5, method=AGG_PREFIX)
        values = window.encode(solved.plan)
        full = full_layout(window, values)
        power = full[1:5 * window.h:5]
        through = full[3:5 * window.h:5]
        off = 5 * window.h
        direct = (window.offset + DT * (window.prices @ power + THROUGHPUT_WEIGHT * through.sum())
                  + TERMINAL_WEIGHT * full[off] + full[off + 1:-2].sum()
                  + CVAR_WEIGHT * full[-2] + PEAK_WEIGHT * full[-1])
        np.testing.assert_allclose(direct, window.base_cost(solved.plan), atol=1e-6, rtol=0.)


def own_baseline_summary(path):
    raw = pd.read_csv(path)
    keys = ["site", "origin", "paths", "budget_s", "repeat"]
    data = raw.pivot(index=keys, columns="method",
                     values=["elapsed_s", "strict_certificate", "cutoff_upper", "cutoff_lower"])
    result = []
    for budget, panel in data.groupby(level="budget_s"):
        for modifier, base in ((FULL, AGG_PREFIX), (FULL_CONDENSED, CONDENSED), (FULL_COMBINED, COMBINED)):
            if {modifier, base}.difference(panel["elapsed_s"].columns):
                continue
            cert = panel["strict_certificate"]
            common = cert[modifier].astype(bool) & cert[base].astype(bool)
            time = panel["elapsed_s"]
            ratio = float((time[modifier][common] / time[base][common]).median()) if common.any() else None
            upper, lower = panel["cutoff_upper"], panel["cutoff_lower"]
            gap_base, gap_new = upper[base] - lower[base], upper[modifier] - lower[modifier]
            result.append(dict(budget=budget, base=base, modifier=modifier, windows=len(panel),
                               base_cert=int(cert[base].sum()), new_cert=int(cert[modifier].sum()),
                               common=int(common.sum()), ratio=ratio, base_gap=gap_base.median(),
                               new_gap=gap_new.median()))
    pd.DataFrame(result).to_csv(path.with_name(path.stem + "_own_baseline.csv"), index=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, default=[4, 5])
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--methods", nargs="+", default=[AGG_PREFIX, FULL, CONDENSED, FULL_CONDENSED])
    args = cli.parse_args()
    main, holdout = prepare()
    all_dates, _ = later_dates(main, holdout)
    panel = targeted_cases(all_dates, HARD_SET)
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in args.methods})
    if args.verify:
        verify(panel)
    schedules = [(run_number, budget) for budget in (.25, .5, 1.25, 2.5) for run_number in (1, 2)]
    write_jobs(args.out, phase_jobs(panel, tuple(args.methods), schedules), run, args.cpus)
    summarize(args.out, baseline=AGG_PREFIX)
    own_baseline_summary(args.out)


if __name__ == "__main__":
    main()
