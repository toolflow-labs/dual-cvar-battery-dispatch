"""Summarize the fixed 12-case hard-panel timing and avoid late certificates."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = args.directory
    outcomes = pd.concat([pd.read_csv(file) for file in sorted(root.glob("run*/outcomes.csv"))],
                         ignore_index=True)
    phases = pd.concat([pd.read_csv(file) for file in sorted(root.glob("run*/phases.csv"))],
                       ignore_index=True)
    if not args.allow_partial:
        assert len(outcomes) == 72, len(outcomes)
        assert all(len(frame) == 12 for _, frame in outcomes.groupby(["budget_s", "method"]))
    best_feasible = outcomes.groupby("window").returned_objective.min()
    best_lower = outcomes.groupby("window").returned_lower.max()
    assert np.all(best_lower <= best_feasible + 1e-4)
    outcomes["reference_feasible_objective"] = outcomes.window.map(best_feasible)
    outcomes["deadline_excess_percent"] = 100 * (
        outcomes.objective_at_deadline - outcomes.reference_feasible_objective
    ) / np.maximum(abs(outcomes.reference_feasible_objective), 0.002)
    assert outcomes.deadline_excess_percent.min() > -1e-8
    outcomes["finite_lower_at_deadline"] = np.isfinite(outcomes.lower_at_deadline)
    outcomes["within_point_one_percent_of_bound"] = outcomes.gap_percent_at_deadline <= .1
    outcomes["started_mip"] = np.isfinite(outcomes.first_mip_start_s)
    grouped = outcomes.groupby(["budget_s", "method"])
    summary = grouped.agg(
        n=("window", "size"),
        timely=("observed_timely_certificate", "sum"),
        certified_on_return=("certificate_on_return", "sum"),
        finite_lower_at_deadline=("finite_lower_at_deadline", "sum"),
        gap_at_most_0p1_percent=("within_point_one_percent_of_bound", "sum"),
        started_mip=("started_mip", "sum"),
        median_wall_s=("measured_wall_s", "median"),
        median_lp_s=("lp_solver_s", "median"),
        median_mip_s=("mip_solver_s", "median"),
        median_mip_start_s=("first_mip_start_s", "median"),
        median_modes_promoted=("modes_promoted", "median"),
        median_initial_rows=("initial_rows", "median"),
        median_final_rows=("final_rows", "median"),
        median_deadline_excess_percent=("deadline_excess_percent", "median"),
    )
    summary["median_gap_with_finite_lower_percent"] = grouped.gap_percent_at_deadline.agg(
        lambda values: values[np.isfinite(values)].median()
    )
    summary["late_returns"] = grouped.late_return_s.agg(lambda seconds: (seconds > 0.).sum())
    summary["median_late_s_if_late"] = grouped.late_return_s.agg(
        lambda seconds: seconds[seconds > 0.].median()
    )
    outcomes.sort_values(["budget_s", "window", "method"]).to_csv(root / "f800_outcomes.csv", index=False)
    phases.sort_values(["budget_s", "window", "method", "call"]).to_csv(root / "f800_phases.csv", index=False)
    summary.to_csv(root / "f800_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
