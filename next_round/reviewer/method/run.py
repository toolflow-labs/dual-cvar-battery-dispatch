"""Pair the battery-specific certificate against a fixed native exact control."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from lagrange import BASELINE, METHODS, BatterySolver, condensed_soc, exact_benders
from audit_exact_benders import native_milp
from common_panel import frozen_cases, replay, write_jobs
from cut_dispatch import Window
from held_dates import later_dates
from native_pipeline import feasible_incumbent, load_library
from paired_soc import measure
from run_prefix_direct import phase_jobs, prepare
from scenario_scale import physical_score


SCAN = None
DIAGNOSTICS = ("dual_attempts", "dual_wall", "dual_raise", "dual_vs_lp", "dual_stopped",
               "mode_fixed", "promoted")


def run(task):
    sample, repeat, (panel, case, budget, methods) = task
    records = []
    for index, arm in enumerate(methods):
        solve = BatterySolver(SCAN, arm)
        replay.SOLVERS[arm] = (exact_benders, solve)

        def evaluate(window, values, plan, upper):
            return feasible_incumbent(solve.risk, window, values, plan, upper)

        with (patch.object(exact_benders, "add_soc_bounds", condensed_soc),
              patch.object(exact_benders, "incumbent", evaluate)):
            result = measure(case, budget, arm, strengthened=True)
        records.append(dict(result, sample=sample, repeat=repeat, order=index,
                            **{key: solve.data[key] for key in DIAGNOSTICS}))
    return records


def binary_checks(cases):
    records = []
    for sample, _, case in cases:
        site, origin, paths, stamps, limit = case
        for horizon, count, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(paths[:count, :horizon], stamps[:horizon], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for arm in METHODS:
                solve = BatterySolver(SCAN, arm)

                def evaluate(window, values, plan, upper):
                    return feasible_incumbent(solve.risk, window, values, plan, upper)

                with (patch.object(exact_benders, "add_soc_bounds", condensed_soc),
                      patch.object(exact_benders, "incumbent", evaluate)):
                    result = solve(window, budget=1.25)
                score = physical_score(window, result.plan)
                np.testing.assert_allclose(result.objective, score, rtol=0., atol=8e-8)
                assert result.bound <= reference.fun + 1e-5 <= score + 2e-5 and result.tight
                records.append(dict(sample=sample, site=site, origin=origin, horizon=horizon, paths=count,
                                    arm=arm, low=result.bound, independent=reference.fun, up=score,
                                    **{key: solve.data[key] for key in DIAGNOSTICS}))
    return pd.DataFrame(records)


def summarize(raw, output):
    key = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    checked = raw.groupby(key).agg(low=("end_lower", "max"), up=("end_upper", "min"))
    assert (checked.low <= checked.up + 1e-4).all(), checked.loc[checked.low > checked.up + 1e-4]
    groups = ["sample", "budget_s", "repeat"]
    rows = []
    for group, subset in raw.groupby(groups):
        panel = subset.pivot(index=["site", "origin", "paths"], columns="method",
                             values=["strict_certificate", "elapsed_s", "cutoff_upper"])
        for arm in subset.method.unique():
            if arm == BASELINE:
                continue
            both = panel.strict_certificate[BASELINE].astype(bool) & panel.strict_certificate[arm].astype(bool)
            details = subset[subset.method == arm]
            rows.append(dict(zip(groups, group)) | dict(
                arm=arm, windows=len(both), joint=int(both.sum()),
                control_hits=int(panel.strict_certificate[BASELINE].sum()),
                hits=int(panel.strict_certificate[arm].sum()),
                paired_ratio=np.median((panel.elapsed_s[arm] / panel.elapsed_s[BASELINE])[both])
                if np.any(both) else np.nan,
                gap_difference=np.median(panel.cutoff_upper[arm]-panel.cutoff_upper[BASELINE]),
                lp_dual_attempts=int(details.dual_attempts.sum()),
                dual_bound_raises=int(np.count_nonzero(details.dual_raise > 1e-5)),
                dual_certificate_stops=int(details.dual_stopped.sum()),
                fixed_modes=int(details.mode_fixed.sum()),
                median_calls=details.solver_calls.median(),
            ))
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", nargs="+", default=(2, 3), type=int)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    global SCAN
    SCAN = load_library(args.library)
    if args.holdout:
        main_cases, held_cases = prepare()
        windows, _ = later_dates(main_cases, held_cases)
        schedule = [(1, .25), (2, .25), (1, 1.25)]
    else:
        windows = [(f"pilot_{len(case[2])}", panel, case) for panel, case in frozen_cases()]
        schedule = [(1, .25), (1, 1.25)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    for sample in sorted({item[0] for item in windows}):
        cases = [item for item in windows if item[0] == sample]
        samples.extend((cases[0], cases[-1]))
    binary_checks(samples).to_csv(args.out.with_name(args.out.stem + "_binary.csv"), index=False)
    write_jobs(args.out, phase_jobs(windows, METHODS, schedule), run, args.cpus)
    summarize(pd.read_csv(args.out), args.out.with_name(args.out.stem + "_summary.csv"))


if __name__ == "__main__":
    main()
