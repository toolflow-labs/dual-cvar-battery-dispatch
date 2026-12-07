"""Summarize held-out performance, with complete pairs and cluster resampling."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired(raw):
    rng = np.random.default_rng(20261206)
    rows = []
    groups = ["sample", "budget_s", "repeat"]
    for key, panel in raw.groupby(groups, sort=True):
        lookup = panel.pivot(index=["site","origin","paths"],columns="method",
                             values=["strict_certificate","elapsed_s","end_lower","end_upper",
                                     "cutoff_lower","cutoff_upper","solver_calls"])
        if panel["sample"].astype(str).str.startswith("ausgrid_site2_").all():
            calendar = lookup.index.get_level_values("origin").str[:7]
        else:
            calendar = lookup.index.get_level_values("origin").str[:10]
        objective = lookup.end_upper.min(axis=1)
        assert (lookup.end_lower.max(axis=1) <= objective+1e-4).all()
        for arm in lookup.elapsed_s.columns:
            if arm == "condensed_inout":
                continue
            win = lookup.strict_certificate[arm].astype(bool)
            control = lookup.strict_certificate.condensed_inout.astype(bool)
            true = win & control
            ratio = (lookup.elapsed_s[arm] / lookup.elapsed_s.condensed_inout)[true].astype(float)
            blocks = [item.to_numpy() for _,item in pd.Series(ratio.to_numpy(),
                      index=calendar[true]).groupby(level=0)]
            if len(blocks) >= 2:
                samples = [np.median(np.concatenate([blocks[j] for j in rng.integers(
                    len(blocks),size=len(blocks))])) for _ in range(3000)]
                low, high = np.quantile(samples, [.025,.975])
            else:
                low, high = np.nan, np.nan
            alternatives = panel[panel.method == arm]
            rows.append(dict(zip(groups,key))|dict(arm=arm,windows=len(win),paired=int(true.sum()),
                             control=int(control.sum()),candidate=int(win.sum()),
                             median_ratio=ratio.median(),date_low=low,date_high=high,
                             fraction_faster=(ratio<1).mean(),clusters=len(blocks),
                             chain_certificate=int(alternatives.chain_stopped.sum()),
                             median_control_gap=(lookup.cutoff_upper.condensed_inout
                                   -lookup.cutoff_lower.condensed_inout).median(),
                             median_candidate_gap=(lookup.cutoff_upper[arm]-lookup.cutoff_lower[arm]).median(),
                             iteration_control=lookup.solver_calls.condensed_inout.median(),
                             iteration_candidate=lookup.solver_calls[arm].median()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs="+",type=Path)
    args = parser.parse_args()
    for path in args.files:
        output = paired(pd.read_csv(path))
        output.to_csv(path.with_name(path.stem+"_review.csv"),index=False)
        print(output.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
