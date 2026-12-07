#!/usr/bin/env python3
"""Verify fresh household fingerprints and build one transfer comparison table."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from audit_results import check_fixture_manifest, read_benchmark, summarize


HERE = Path(__file__).resolve().parent
KEY = ["sample", "site", "origin", "paths"]
FINGERPRINTS = [*KEY, "path_digest", "time_digest", "import_reference"]


def digest(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("factorial", "conditional"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--timing-manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    files = [HERE / "fixtures/cossmic4_windows.csv", HERE / "ausgrid_fixtures/ausgrid_households_windows.csv"]
    manifests = pd.concat([pd.read_csv(file, dtype={"site": str, "origin": str}) for file in files], ignore_index=True)
    if args.arm == "factorial":
        manifests["sample"] = manifests.site + "_" + manifests.paths.astype(str)
        comparator, candidate = "explicit_fixed_chain", "signed_fixed_chain"
    else:
        comparator, candidate = "grouped_dual_soc_chain", "conditional_with_fixed_mode_refit"
    candidate = args.candidate or candidate

    manifests[FINGERPRINTS].to_csv(out / "declared_windows.csv", index=False)
    if args.timing_manifest:
        actual = pd.read_csv(args.timing_manifest, dtype={"site": str, "origin": str})
        assert len(actual) == len(manifests) == 240
        expected = manifests[FINGERPRINTS].sort_values(KEY).reset_index(drop=True)
        actual = actual[FINGERPRINTS].sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    benchmark = read_benchmark(args.input)
    check_fixture_manifest(benchmark, out / "declared_windows.csv")
    arms_per_group = benchmark.method.nunique()
    assert arms_per_group >= 4 and len(benchmark) == 240 * 4 * arms_per_group, "transfer panel or repeat omitted"
    assert benchmark.groupby(["sample", "budget_s", "repeat", "method"]).size().eq(40).all()
    arms, paired, bracket = summarize(benchmark, comparator)
    arms.to_csv(out / "deadline_summary.csv", index=False)
    paired.to_csv(out / "paired_summary.csv", index=False)
    bracket.to_csv(out / "matched_audit.csv", index=False)

    keys = ["sample", "paths", "budget_s", "repeat"]
    head = paired.loc[paired.candidate.eq(candidate)].copy()
    assert len(head) == 24, f"Candidate {candidate} has no complete 24-stratum transfer matrix"
    arm_head = arms.loc[arms.arm.eq(candidate), keys + ["cutoff_gap_in_tolerances_median", "elapsed_p90_ms"]]
    reference = arms.loc[arms.arm.eq(comparator), keys + ["cutoff_gap_in_tolerances_median", "elapsed_p90_ms"]]
    head = head.merge(arm_head, on=keys).merge(reference, on=keys, suffixes=("_candidate", "_reference"))
    if args.arm == "conditional":
        hook = benchmark.loc[benchmark.method.eq(candidate)].groupby(keys).agg(
            triggered=("conditional_attempts", lambda values: values.gt(0).sum()),
            modes_screened=("mode_fixed", "sum"),
            direct_stops=("conditional_stopped", "sum"),
            refits=("refit_attempts", "sum"),
        )
        head = head.merge(hook, on=keys)
    metrics = ["sample", "paths", "budget_s", "repeat", "issued", "reference_certified", "candidate_certified",
               "reference_only", "candidate_only", "median_paired_ratio", "block_1d_lo", "block_1d_hi",
               "elapsed_p90_ms_reference", "elapsed_p90_ms_candidate",
               "cutoff_gap_in_tolerances_median_reference", "cutoff_gap_in_tolerances_median_candidate"]
    if args.arm == "conditional":
        metrics += ["triggered", "modes_screened", "direct_stops", "refits"]
    head[metrics].to_csv(out / "transfer_comparisons.csv", index=False)
    print(f"{args.arm}: {len(benchmark)} runs, {len(head)} paired strata, zero unexpected issue keys")
    print(f"Input manifests {', '.join(digest(file) for file in files)}")
    print(head.loc[head.budget_s.eq(.25), metrics].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
