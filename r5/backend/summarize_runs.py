"""Combine issue-matched conditional SCIP results without losing misses."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conditional"))
from run_benchmark import FIXED, REFIT_ONLY, REFIT, RECENTERED


def analyze(paths):
    arms = (FIXED, REFIT_ONLY, REFIT, RECENTERED)
    rows = []
    for path in paths:
        data = pd.read_csv(path)
        for (budget, repeat), batch in data.groupby(["budget_s", "repeat"]):
            matched = ["sample", "site", "origin", "initial_kwh"]
            outputs = ["strict_certificate", "elapsed_s", "cutoff_upper", "cutoff_lower"]
            pivot = batch.pivot(index=matched, columns="method", values=outputs)
            assert len(pivot) * len(arms) == len(batch)
            baseline_cert = pivot.strict_certificate[FIXED].astype(bool)
            baseline_time = pivot.elapsed_s[FIXED].astype(float)
            baseline_cutoff = pivot.cutoff_upper[FIXED].astype(float)
            for arm in arms:
                subset = batch[batch.method.eq(arm)]
                attempted = subset.conditional_attempts.gt(0)
                candidate = pivot.strict_certificate[arm].astype(bool)
                certified = candidate & baseline_cert
                finite_lower = np.isfinite(subset.cutoff_lower)
                gap = 100. * ((subset.cutoff_upper - subset.cutoff_lower) /
                              np.maximum(1., subset.cutoff_upper.abs()))
                rows.append(dict(panel=path.stem, budget_s=budget, repeat=repeat, arm=arm,
                                 issued=len(pivot), certified=int(candidate.sum()),
                                 new=int((candidate & ~baseline_cert).sum()),
                                 lost=int((~candidate & baseline_cert).sum()),
                                 jointly_certified=int(certified.sum()),
                                 paired_time_ratio=(pivot.elapsed_s[arm][certified] /
                                                    baseline_time[certified]).median(),
                                 worst_cutoff_gap_pct=gap[finite_lower].max(),
                                 median_cutoff_gap_pct=gap[finite_lower].median(),
                                 better_cutoff_score=int((pivot.cutoff_upper[arm].astype(float)
                                                          < baseline_cutoff - 1e-7).sum()),
                                 conditional_attempts=int(subset.conditional_attempts.sum()),
                                 refit_attempts=int(subset.refit_attempts.sum()),
                                 refit_solver_calls=int(subset.refit_calls.sum()),
                                 tightened_modes=int(subset.mode_fixed.sum()),
                                 conditional_time_ms_p50=1000. * subset.conditional_wall[attempted].median()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.files).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
