"""Read matched R2 runs and independently compute the manuscript comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONTROL = "condensed_inout"
UNGROUPED = "early_dual_soc_chain"
FIXED = "grouped_dual_soc_chain"
ADAPTIVE = "gap_budget_dual_soc_chain"
PHYSICAL = "morales_explicit_control"
PHYSICAL_ADAPTIVE = "morales_explicit_adaptive_chain"
EXTENSIVE = ("extensive_cd_reachable", "extensive_cd_adaptive")
REDUCED = ("romisch_fast_forward", "fixed_tail_medoids", "ipdsr_eq5_single", "ipdsr_eq5_dual")
INDEX = ["site", "origin", "paths"]


def pair_stats(block, base, candidate, seed=956281):
    frame = block[block.method.isin((base, candidate))]
    assert sorted(frame.method.unique()) == sorted((base, candidate))
    data = frame.pivot(index=INDEX, columns="method",
                       values=["cutoff_upper", "strict_certificate", "elapsed_s"])
    assert data.notna().all().all()
    certified = data.strict_certificate.astype(bool)
    common = certified[base] & certified[candidate]
    timed = data.elapsed_s.astype(float)
    ratios = timed.loc[common, candidate] / timed.loc[common, base]
    dates = ratios.index.get_level_values("origin").str[:10]
    clusters = tuple(group.to_numpy() for _, group in ratios.groupby(dates))
    lower, upper = (None, None)
    if len(clusters) > 1:
        rng = np.random.default_rng(seed)
        resampled = [
            np.median(np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))]))
            for _ in range(3000)
        ]
        lower, upper = (float(x) for x in np.quantile(resampled, (.025, .975)))
    objective = data.cutoff_upper.astype(float)
    difference = objective[candidate] - objective[base]
    rel_difference = 100. * difference / np.maximum(1., objective[base].abs())
    common_tol = np.maximum(.002, 1e-4*np.abs(objective).max(axis=1)) + 3e-6
    return {
        "baseline": base,
        "candidate": candidate,
        "windows": len(data),
        "baseline_cert": int(certified[base].sum()),
        "candidate_cert": int(certified[candidate].sum()),
        "both_cert": int(common.sum()),
        "base_only": int((certified[base] & ~certified[candidate]).sum()),
        "candidate_only": int((certified[candidate] & ~certified[base]).sum()),
        "joint_ratio": float(ratios.median()) if len(ratios) else None,
        "date_clusters": len(clusters),
        "ratio_low": lower,
        "ratio_high": upper,
        "baseline_ms_common": float(timed.loc[common, base].median()) * 1000 if len(ratios) else None,
        "candidate_ms_common": float(timed.loc[common, candidate].median()) * 1000 if len(ratios) else None,
        "median_objective_change_pct": float(rel_difference.median()),
        "p90_objective_change_pct": float(rel_difference.quantile(.90)),
        "strictly_worse_than_base": int((difference > 2e-5).sum()),
        "strictly_better_than_base": int((difference < -2e-5).sum()),
        "worse_beyond_gap_tolerance": int((difference > common_tol).sum()),
        "better_beyond_gap_tolerance": int((difference < -common_tol).sum()),
    }


def audit_raw(frame, group, expected):
    assert not frame.duplicated(group + INDEX + ["method"]).any()
    assert frame.groupby(group + INDEX).method.nunique().eq(len(expected)).all()
    assert set(frame.method) == set(expected)
    assert (frame.release_s <= frame.budget_s + 1e-12).all()
    by_case = frame.groupby(group + INDEX)
    assert (by_case.cutoff_lower.max() <= by_case.cutoff_upper.min() + 1e-4).all()
    exact = frame[frame.strict_certificate]
    assert (exact.elapsed_s <= exact.budget_s + 1e-12).all()
    tolerance = np.maximum(.002, 1e-4*np.abs(exact.cutoff_upper)) + 3e-6
    assert (exact.cutoff_upper - exact.cutoff_lower <= tolerance + 1e-7).all()


def collect(frame, group, expected, pairs):
    audit_raw(frame, group, expected)
    records = []
    for key, block in frame.groupby(group, sort=True):
        for base, candidate in pairs:
            records.append(dict(zip(group, key, strict=True)) | pair_stats(block, base, candidate))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, nargs="+", required=True)
    parser.add_argument("--reduction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    factorial = pd.read_csv(args.exact)
    ablation = pd.concat((pd.read_csv(path) for path in args.ablation), ignore_index=True)
    reduction = pd.read_csv(args.reduction)
    group = ["sample", "budget_s", "repeat"]
    full = {"factorial": collect(factorial, group, (CONTROL, ADAPTIVE, PHYSICAL, PHYSICAL_ADAPTIVE),
                                ((CONTROL, ADAPTIVE), (CONTROL, PHYSICAL), (PHYSICAL, PHYSICAL_ADAPTIVE),
                                 (PHYSICAL, ADAPTIVE), (ADAPTIVE, PHYSICAL_ADAPTIVE))),
            "ablation": collect(ablation, group, (CONTROL, UNGROUPED, FIXED, ADAPTIVE, *EXTENSIVE),
                                ((CONTROL, UNGROUPED), (CONTROL, FIXED), (CONTROL, ADAPTIVE),
                                 (UNGROUPED, ADAPTIVE), (FIXED, ADAPTIVE),
                                 (ADAPTIVE, EXTENSIVE[0]), (ADAPTIVE, EXTENSIVE[1]))),
            "reduction": collect(reduction, ["cohort", "budget_s"], (CONTROL, ADAPTIVE, *REDUCED),
                                 ((ADAPTIVE, CONTROL), *((ADAPTIVE, arm) for arm in REDUCED))),
            "reduction_by_scale": collect(reduction, ["cohort", "budget_s", "paths"],
                                          (CONTROL, ADAPTIVE, *REDUCED),
                                          ((ADAPTIVE, CONTROL), *((ADAPTIVE, arm) for arm in REDUCED)))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(full, indent=2, allow_nan=False, default=lambda value: value.item()) + "\n", encoding="utf-8")
    for label, rows in full.items():
        pd.DataFrame(rows).to_csv(args.out.with_name(label + "_metrics.csv"), index=False)


if __name__ == "__main__":
    main()
