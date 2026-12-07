"""Separate direct hook exposure from timing and closed-state differences."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BASELINE = "explicit_fixed_chain"
ISSUE = ["episode", "strip_start", "offset", "repeat"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.file)
    summary = []
    changes = []
    for (policy, warm_seed), panel in data.groupby(["policy", "warm_seed"], sort=True):
        control = panel[panel.arm.eq(BASELINE)].set_index(ISSUE)
        for arm in sorted(set(panel.arm) - {BASELINE}):
            variant = panel[panel.arm.eq(arm)].set_index(ISSUE).reindex(control.index)
            assert variant.path_sha256.eq(control.path_sha256).all()
            gain = variant.certified & ~control.certified
            loss = control.certified & ~variant.certified
            ran = variant.refit_attempts.gt(0) | variant.conditional_attempts.gt(0)
            summary.append(dict(policy=policy, warm_seed=warm_seed, arm=arm, issued=len(variant),
                                reference_timely=int(control.certified.sum()), timely=int(variant.certified.sum()),
                                attempted=int(ran.sum()), gained=int(gain.sum()), lost=int(loss.sum()),
                                gained_with_hook=int((gain & ran).sum()), lost_with_hook=int((loss & ran).sum())))
            altered = variant.loc[gain | loss, ["origin", "elapsed_s", "certified", "refit_attempts",
                                                 "conditional_attempts", "recenter_trials", "end_upper", "end_lower"]]
            for field in ("elapsed_s", "certified", "end_upper", "end_lower"):
                altered[f"reference_{field}"] = control.loc[gain | loss, field]
            altered.insert(0, "policy", policy)
            altered.insert(1, "warm_seed", warm_seed)
            altered.insert(2, "arm", arm)
            changes.append(altered.reset_index())
    assessment = pd.DataFrame(summary)
    assessment.to_csv(args.file.with_name(args.file.stem + "_paired_triggers.csv"), index=False)
    pd.concat(changes, ignore_index=True).to_csv(
        args.file.with_name(args.file.stem + "_certification_changes.csv"), index=False)
    print(assessment.to_string(index=False))


if __name__ == "__main__":
    main()
