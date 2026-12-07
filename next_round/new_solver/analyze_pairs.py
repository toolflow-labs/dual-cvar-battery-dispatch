"""Date-cluster uncertainty and cutoff-aware comparison for frozen solver pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CONTROL = "risk_prefix_stage_tail"
WINDOW = ["site", "origin", "paths"]
METRICS = ["strict_certificate", "elapsed_s", "cutoff_upper", "cutoff_lower", "solver_calls"]


def dates_interval(timing):
    grouped = [s.to_numpy() for _, s in timing.groupby(level="date")]
    if len(grouped) < 2:
        return np.nan, np.nan
    random = np.random.default_rng(689267)
    medians = []
    for _ in range(3000):
        sampled = random.integers(0, len(grouped), len(grouped))
        medians.append(np.median(np.concatenate([grouped[i] for i in sampled])))
    return np.quantile(medians, [.025, .975])


def paired_summary(source):
    frame = pd.read_csv(source)
    assert not frame.duplicated([*WINDOW, "repeat", "budget_s", "method"]).any()
    limits = frame.groupby(WINDOW).agg(lower=("end_lower", "max"), upper=("end_upper", "min"))
    assert (limits.lower <= limits.upper + 1e-4).all()
    expected = frame.groupby("method").size()
    assert expected.nunique() == 1
    frame["date"] = pd.to_datetime(frame.origin).dt.strftime("%Y-%m-%d")
    keys = ["sample", "budget_s", "repeat"]
    output = []
    for (sample, budget, repeat), group in frame.groupby(keys):
        pairs = group.pivot(index=["date", *WINDOW], columns="method", values=METRICS)
        baseline = pairs["strict_certificate"][CONTROL].astype(bool)
        for method in pairs["elapsed_s"]:
            if method == CONTROL:
                continue
            candidate = pairs["strict_certificate"][method].astype(bool)
            certified = baseline & candidate
            ratio = pairs["elapsed_s"][method].astype(float) / pairs["elapsed_s"][CONTROL].astype(float)
            med = ratio[certified].median()
            low, high = dates_interval(ratio[certified])
            gap0 = pairs["cutoff_upper"][CONTROL] - pairs["cutoff_lower"][CONTROL]
            gap1 = pairs["cutoff_upper"][method] - pairs["cutoff_lower"][method]
            output.append(dict(sample=sample, budget=budget, repeat=repeat, method=method,
                               windows=len(pairs), control=int(baseline.sum()), candidate=int(candidate.sum()),
                               both=int(certified.sum()), only_control=int((baseline & ~candidate).sum()),
                               only_candidate=int((~baseline & candidate).sum()),
                               ratio=med, date_ci_low=low, date_ci_high=high,
                               positive_fraction=float((ratio[certified] < 1.).mean()),
                               ratio_c=ratio[certified].xs("c", level="site").median(),
                               ratio_f=ratio[certified].xs("f", level="site").median(),
                               calls_control=pairs["solver_calls"][CONTROL].median(),
                               calls_candidate=pairs["solver_calls"][method].median(),
                               gap_control=gap0.median(), gap_candidate=gap1.median()))
    result = pd.DataFrame(output)
    result.to_csv(source.with_name(source.stem + "_clusters.csv"), index=False)
    print(result.round(4).to_string(index=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    for file in parser.parse_args().source:
        paired_summary(file)
