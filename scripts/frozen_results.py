"""Recompute public certification statistics from released scalar run records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "reference"


def warm_counts(path, policy):
    frame = pd.read_csv(FROZEN / path)
    seen = frame[(frame.policy == policy) & (frame.offset > 0) & (frame.budget_s == .25)]
    count = seen.groupby(["repeat", "arm"]).certified.agg(["size", "sum"])
    return [
        {"repeat": int(repeat), "arm": arm, "issued": int(row["size"]),
         "certified": int(row["sum"])}
        for (repeat, arm), row in count.iterrows()
    ]


def cutoff_counts(filename, cutoff=.25):
    frame = pd.read_csv(FROZEN / filename)
    frame = frame[frame.budget_s == cutoff]
    count = frame.groupby(["paths", "repeat", "method"]).strict_certificate.agg(["size", "sum"])
    return [
        {"paths": int(paths), "repeat": int(repeat), "arm": method,
         "issued": int(row["size"]), "certified": int(row["sum"])}
        for (paths, repeat, method), row in count.iterrows()
    ]


def reduction_stats():
    frame = pd.read_csv(FROZEN / "umass_reduction.csv")
    keys = ["panel", "site", "origin"]
    report = {}
    for (budget, repeat), block in frame.groupby(["budget_s", "repeat"]):
        widest = block.pivot(index=keys, columns="variant", values="cutoff_upper")
        baseline = widest["proposed"]
        comparison = (widest.sub(baseline, axis="index")
                      .div(baseline.abs().clip(lower=1e-8), axis="index") * 100)
        summary = {}
        for name, method in block.groupby("variant"):
            summary[name] = {
                "issues": len(method), "certified": int(method.strict_certificate.sum()),
                "median_difference_vs_proposed_percent": float(comparison[name].median()),
            }
        report[f"{budget:g}s_repeat{repeat}"] = summary
    return report


def collect():
    main = warm_counts("warm_main.csv", "matched")
    strong = warm_counts("warm_strong.csv", "matched")
    recorded = {item["arm"]: item["certified"] for item in main}
    assert recorded["explicit_fixed_chain"] == recorded["fixed_mode_refit_only"] == 157
    assert recorded["conditional_refit_recentered_tail"] == 162
    assert all(item["issued"] == 195 for item in main + strong)
    strongest = [row["certified"] for row in strong
                 if row["arm"] == "explicit_morales_fixed_chain_refit"]
    assert sorted(strongest) == [157, 158]
    assert all(row["certified"] == 162 for row in strong
               if row["arm"] == "conditional_refit_recentered_tail")
    reduction = reduction_stats()
    assert all(reduction[key]["proposed"]["certified"] == 19
               for key in ("0.25s_repeat1", "0.25s_repeat2"))
    release = {
        "kind": "frozen_public_observations",
        "matched_warm_original": main,
        "matched_warm_repeat": warm_counts("warm_repeat.csv", "matched"),
        "matched_warm_strengthened": strong,
        "closed_loop_warm_original": warm_counts("warm_main.csv", "closed"),
        "umass_reduction": reduction,
        "ausgrid_legacy_100_at_125ms": cutoff_counts("ausgrid_legacy_100.csv", cutoff=.125),
    }
    for title, file in (
        ("umass_primary", "umass_primary.csv"), ("transfer_soc", "soc_sensitivity.csv"),
        ("ausgrid_ordinary", "ausgrid_ordinary.csv"), ("ausgrid_higher_export", "ausgrid_high_export.csv"),
        ("parameter_sensitivity", "parameters.csv"), ("scip", "scip_sensitivity.csv"),
        ("pressure_comparisons", "pressure.csv"),
    ):
        release[title] = cutoff_counts(file)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(collect(), indent=2) + "\n", encoding="utf-8")
    print("Verified public warm-start and reduction counts; wrote", args.out)


if __name__ == "__main__":
    main()
