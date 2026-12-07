"""Verify cross-engine minimum-cost intervals and summarize matched deadline outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEYS = ["site", "origin", "paths", "horizon", "initial_soc"]


def combined(panel):
    return pd.concat(
        (pd.read_csv(HERE / f"{engine}_{panel}.csv") for engine in ("scip", "highs")),
        ignore_index=True,
    )


def check_exact():
    short = combined("short")
    reference = short.query("engine == 'scip' and method == 'matrix_binary'").set_index(KEYS)
    assert len(reference) == 16
    assert reference.status.eq("Optimal").all()
    assert reference.absolute_gap.max() < 1e-8
    cases = short.join(reference.best_upper.rename("scip_exact"), on=KEYS, validate="many_to_one")
    assert len(cases) == 128 and cases.scip_exact.notna().all()
    cases["distance_outside_interval"] = np.maximum.reduce([
        cases.best_lower - cases.scip_exact, cases.scip_exact - cases.best_upper, np.zeros(len(cases)),
    ])
    assert cases.distance_outside_interval.max() < 1e-7
    cases.to_csv(HERE / "short_interval_audit.csv", index=False)
    print("Max distance outside the reference interval:", cases.distance_outside_interval.max())


def summarize_long():
    panel = combined("long")
    assert len(panel) == 72 and len(panel[KEYS].drop_duplicates()) == 12
    common = panel.groupby(KEYS).agg(
        pooled_lower=("best_lower", "max"), pooled_upper=("best_upper", "min"),
        idle_or_late=("timed_certificate", lambda x: (~x).sum()),
    )
    panel = panel.join(common, on=KEYS, validate="many_to_one")
    assert (panel.pooled_lower - panel.pooled_upper).max() <= 1e-4
    panel["relative_upper_excess_pct_at_return"] = (
        100 * (panel.best_upper - panel.pooled_upper) / panel.pooled_upper.abs().clip(lower=1e-8)
    )
    panel.to_csv(HERE / "long_paired_audit.csv", index=False)
    summary = panel.groupby(["engine", "site", "paths", "method"]).agg(
        windows=("timed_certificate", "size"),
        timely=("timed_certificate", "sum"),
        tight_at_return=("certificate_at_return", "sum"),
        wall_median_s=("wall_s", "median"),
        solver_median_s=("solver_s", "median"),
        lower_bound_found=("best_lower", lambda bound: np.isfinite(bound).sum()),
        rows_median=("rows", "median"),
        objective_excess_at_return_median_pct=("relative_upper_excess_pct_at_return", "median"),
    )
    summary.to_csv(HERE / "long_summary.csv")
    for engine, rows in panel.groupby("engine"):
        print(engine, rows.groupby("method")[["timed_certificate", "certificate_at_return"]].sum())
    print(summary.round(4).to_string())


if __name__ == "__main__":
    check_exact()
    summarize_long()
