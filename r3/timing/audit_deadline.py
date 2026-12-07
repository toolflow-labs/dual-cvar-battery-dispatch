"""Check the three-mode timing diagnostic and summarize paired wall-clock evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("stock", "wall_interrupt", "fresh_mip")
PAIR = ["site", "origin"]
BOUND_FIELDS = ["cutoff_lower", "cutoff_upper"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    args = cli.parse_args()
    outcomes = pd.read_csv(args.results / "lp_first_outcomes.csv")
    phases = pd.read_csv(args.results / "lp_first_phases.csv")
    assert len(outcomes) == 9 and len(phases) == 18
    assert not outcomes.duplicated(PAIR + ["mode"]).any()
    assert not phases.duplicated(PAIR + ["mode", "phase"]).any()
    assert (phases.problem == np.where(phases.phase == 1, "LP", "MIP")).all()
    assert (outcomes.release_s <= outcomes.budget_s).all()
    assert (outcomes.cutoff_lower <= outcomes.cutoff_upper + 1e-4).all()
    assert (outcomes.finished_by_cutoff == (outcomes.elapsed_s <= outcomes.budget_s)).all()
    assert (outcomes.strict_certificate <= outcomes.finished_by_cutoff).all()
    assert (outcomes.elapsed_s >= outcomes.solver_s).all()
    assert set(outcomes["mode"]) == set(MODES)
    for _, case in outcomes.groupby(PAIR):
        assert len(case) == len(MODES)
        assert max(case.end_lower) <= min(case.end_upper) + 1e-4
        assert max(case.cutoff_lower) <= min(case.cutoff_upper) + 1e-4
    second = phases[phases.phase == 2].copy()
    phase_local = second[second["mode"] == "fresh_mip"]
    assert (phase_local.solver_timer_before_s == 0).all()
    assert phase_local.copied_mip_start.all()
    assert (phase_local.time_limit_option_s <= phase_local.wall_remaining_s).all()
    reused = second[second["mode"] != "fresh_mip"]
    assert (reused.time_limit_option_s > reused.wall_remaining_s).all()
    guarded = second[second["mode"] == "wall_interrupt"]
    assert (guarded.first_interrupt_request_wall_s >= guarded.budget_s).all()
    assert (guarded.first_interrupt_request_wall_s <= guarded.phase_return_wall_s).all()
    assert guarded.phase_status.eq("Interrupted by user").all()
    for bound in BOUND_FIELDS:
        np.testing.assert_allclose(outcomes[bound], outcomes["archive_" + bound], atol=1e-6, rtol=0)
    joined = outcomes.merge(second, on=PAIR + ["mode", "budget_s"], validate="one_to_one")
    grouped = joined.groupby("mode")
    summary = grouped.agg(
        windows=("origin", "size"),
        returned_by_5_s=("finished_by_cutoff", "sum"),
        certified_by_5_s=("strict_certificate", "sum"),
        wall_median_s=("elapsed_s", "median"),
        wall_min_s=("elapsed_s", "min"),
        wall_max_s=("elapsed_s", "max"),
        remaining_wall_before_mip_median_s=("wall_remaining_s", "median"),
        mip_time_limit_option_median_s=("time_limit_option_s", "median"),
        mip_call_wall_median_s=("solver_call_wall_s", "median"),
        mip_wall_interrupt_request_median_s=("first_interrupt_request_wall_s", "median"),
        archived_wall_median_s=("archive_wall_s", "median"),
    ).loc[list(MODES)]
    summary.to_csv(args.results / "summary.csv")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
