"""Verify original-problem interval consistency and summarize the paired runs."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["budget_s", "site", "paths", "origin"]


def summarize(filename, arms, budgets):
    data = pd.read_csv(HERE / f"{filename}.csv")
    pairs = data.groupby(KEYS).agg(
        rows=("method", "size"), upper=("end_upper", "min"), lower=("end_lower", "max"),
    )
    assert len(pairs) == len(budgets) * 46
    assert pairs.rows.eq(len(arms)).all()
    assert set(data["method"]) == set(arms)
    assert (pairs.lower <= pairs.upper + 1e-4).all()
    assert (data.cutoff_lower <= data.cutoff_upper + 1e-4).all()
    assert (data.strict_certificate <= data.finished_by_cutoff).all()
    print(filename, "worst original common lower minus upper", (pairs.lower - pairs.upper).max())
    sections = (["budget_s", "method"], ["budget_s", "paths", "site", "method"])
    for label, group in zip(("overall", "by_site_and_size"), sections):
        table = data.groupby(group).agg(
            windows=("strict_certificate", "size"),
            certified=("strict_certificate", "sum"),
            better_than_idle=("better_than_idle", "sum"),
            elapsed_median_s=("elapsed_s", "median"),
            calls_median=("solver_calls", "median"),
            rows_median=("rows", "median"),
        )
        table.to_csv(HERE / f"{filename}_{label}.csv")
        if label == "overall":
            print(table.round(4).to_string())


if __name__ == "__main__":
    summarize("paired_benders", ["benders", "lazy_hull"], [.25, 1.25, 2.5])
    summarize("paired_hybrid", ["benders", "benders_primal_dual", "lazy_hull"], [.25, 1.25])
