"""Summarize weighted scenario reduction with exact-policy comparisons by cutoff."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
WINDOW = ["panel", "site", "paths", "origin"]
PAIR = [*WINDOW, "budget_s"]
REDUCTION = ["tail_medoids", "iterative_moments", "expanded_moments"]


def main():
    approximate = pd.concat(
        [pd.read_csv(HERE / name) for name in ("reduction_results.csv", "expanded_results.csv")],
        ignore_index=True,
    )
    exact = pd.concat(
        [pd.read_csv(BASE / "timing/exact_common.csv"),
         pd.read_csv(BASE / "benders/paired_benders.csv").query("method == 'benders'")],
        ignore_index=True,
    )
    assert len(approximate) == 414
    assert approximate.groupby(["method", "budget_s"]).size().eq(46).all()
    assert np.isneginf(approximate["end_lower"]).all()
    assert not approximate["strict_certificate"].any()
    assert (approximate["release_s"] <= approximate["budget_s"]).all()
    common = pd.concat([exact, approximate], ignore_index=True)
    assert not common.duplicated([*PAIR, "method"]).any()
    pooled = common.groupby(WINDOW).agg(
        offline_upper=("end_upper", "min"), offline_lower=("end_lower", "max")
    ).reset_index()
    prior = pd.read_csv(ROOT / "deadline_round/curves/objective_reference.csv")
    reference = pd.concat([pooled, prior]).groupby(WINDOW).agg(
        offline_upper=("offline_upper", "min"), offline_lower=("offline_lower", "max")
    ).reset_index()
    assert (reference["offline_lower"] <= reference["offline_upper"] + 1e-4).all()
    common = common.merge(reference, on=WINDOW, validate="many_to_one")
    common["relative_to_reference_pct"] = (
        100. * (common["cutoff_upper"] - common["offline_upper"]).clip(lower=0)
        / common["offline_upper"].abs().clip(lower=1.)
    )
    strengthened = common.query("method == 'lazy_hull'")[[*PAIR, "cutoff_upper"]]
    data = common[common["method"].isin(REDUCTION)].merge(
        strengthened.rename(columns={"cutoff_upper": "dual_lazy_cutoff_objective"}),
        on=PAIR, validate="many_to_one",
    )
    delta = data["cutoff_upper"] - data["dual_lazy_cutoff_objective"]
    data["quality_relative_to_dual_lazy_pct"] = 100. * delta / data["offline_upper"].abs().clip(lower=1.)
    data["cutoff_better_than_dual_lazy"] = delta < -1e-7
    data["cutoff_worse_than_dual_lazy"] = delta > 1e-7
    outputs = [
        (["panel", "site", "paths", "budget_s", "method"], "reduction_paired_summary.csv"),
        (["budget_s", "method"], "reduction_aggregate_summary.csv"),
    ]
    for grouping, name in outputs:
        captured = data.groupby(grouping).agg(
            windows=("site", "size"),
            full_objective_better_than_idle=("better_than_idle", "sum"),
            lower_score_than_dual_lazy=("cutoff_better_than_dual_lazy", "sum"),
            higher_score_than_dual_lazy=("cutoff_worse_than_dual_lazy", "sum"),
            median_relative_pct=("relative_to_reference_pct", "median"),
            max_relative_pct=("relative_to_reference_pct", "max"),
            median_wall_s=("elapsed_s", "median"),
            median_best_release_s=("release_s", "median"),
            median_selection_s=("selection_time_s", "median"),
        )
        captured.to_csv(HERE / name)
        print(captured.round(6).to_string())
    data.drop(columns=["assignments", "phases", "releases"]).to_csv(
        HERE / "reduction_paired_by_window.csv", index=False,
    )


if __name__ == "__main__":
    main()
