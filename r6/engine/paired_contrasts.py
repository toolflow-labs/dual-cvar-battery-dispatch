#!/usr/bin/env python3
"""Assess release coverage and timing in exact matched engine groups."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIXED = "grouped_dual_soc_chain"
R5 = "conditional_refit_recentered_tail"
GENERIC = "early_generic_refit"
EARLY = "early_conditioned_refit"
PLAIN = "deadline_preview_usual_chain"
PREVIEW = "deadline_preview_conditioned_bound"
CONTRASTS = ((R5, FIXED), (EARLY, FIXED), (EARLY, R5), (EARLY, GENERIC),
             (PREVIEW, FIXED), (PREVIEW, R5), (PREVIEW, PLAIN))


def bootstrap_percent(delta, matched):
    """Resample original issue clusters jointly over the two SOC settings."""
    index = matched.index
    site = index.get_level_values("site").str.replace(r"_soc_\d+$", "", regex=True)
    origin = index.get_level_values("origin")
    cluster = pd.DataFrame(dict(site=site, origin=origin, delta=delta.to_numpy(dtype=int)))
    count = cluster.groupby(["site", "origin"]).agg(total=("delta", "sum"), size=("delta", "size"))
    if len(count) < 4:
        return len(count), np.nan, np.nan
    selected = np.random.default_rng(20261206).integers(len(count), size=(4000, len(count)))
    diff = 100. * count.total.to_numpy()[selected].sum(axis=1) / count["size"].to_numpy()[selected].sum(axis=1)
    return len(count), *np.percentile(diff, (2.5, 97.5))


def one_panel(file):
    raw = pd.read_csv(file)
    for key, group in raw.groupby(["engine", "budget_s", "repeat"]):
        pivot = group.pivot(index=["site", "origin"], columns="method", values=[
            "strict_certificate", "elapsed_s", "cutoff_upper", "early_fire_time",
            "early_closed", "conditional_attempts",
        ])
        names = set(pivot.columns.get_level_values("method"))
        for policy, reference in CONTRASTS:
            if not {policy, reference}.issubset(names):
                continue
            a, b = pivot.strict_certificate[policy].astype(bool), pivot.strict_certificate[reference].astype(bool)
            delta = a.astype(int) - b.astype(int)
            joint = a & b
            fire = np.isfinite(pivot.early_fire_time[policy].astype(float))
            conditional = pivot.conditional_attempts[policy].astype(float).gt(0)
            issue_clusters, lo, hi = bootstrap_percent(delta, pivot)
            yield dict(file=file.stem, **dict(zip(["engine", "budget_s", "repeat"], key)),
                       policy=policy, reference=reference, issued=len(pivot), issue_clusters=issue_clusters,
                       policy_hits=int(a.sum()), reference_hits=int(b.sum()),
                       new=int((a & ~b).sum()), lost=int((~a & b).sum()),
                       gained_with_hook=int((a & ~b & (fire | conditional)).sum()),
                       coverage_delta_pp=100. * delta.mean(), bootstrap_low_pp=lo, bootstrap_high_pp=hi,
                       common_hits=int(joint.sum()),
                       paired_median=(pivot.elapsed_s[policy][joint].astype(float) /
                                      pivot.elapsed_s[reference][joint].astype(float)).median(),
                       deadline_upper_advances=int((pivot.cutoff_upper[policy].astype(float) <
                                                    pivot.cutoff_upper[reference].astype(float) - 1e-7).sum()),
                       deadline_upper_retreats=int((pivot.cutoff_upper[policy].astype(float) >
                                                    pivot.cutoff_upper[reference].astype(float) + 1e-7).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = pd.DataFrame(row for file in args.files for row in one_panel(file))
    output.to_csv(args.out, index=False)
    print(output.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
