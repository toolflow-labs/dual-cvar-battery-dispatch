"""Independently validate matched original-objective timing and cutoff records.

This audit uses saved rows, never the method-specific summary. It respects the
original timed cutoff and reports how many comparisons each statistic covers.
Its "relative objective delta" is a feasible-cost comparison, not an optimum gap.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ABS_TOLERANCE = 0.002
REL_TOLERANCE = 1e-4
NUMERICAL_MARGIN = 3e-6
BOUND_MARGIN = 1e-4
VALUE_MARGIN = 2e-5
IDENTIFIERS = ("cohort", "sample", "panel", "site", "origin", "paths")
MATCH = ("budget_s", "repeat")
REQUIRED = (
    "site", "origin", "paths", "budget_s", "method", "elapsed_s", "release_s",
    "idle_score", "end_upper", "end_lower", "cutoff_upper", "cutoff_lower",
    "strict_certificate", "finished_by_cutoff",
)
METHODS_WITHOUT_BOUND = {
    "romisch_fast_forward", "fixed_tail_medoids", "fixed_scenario_kmeans",
    "ipdsr_eq5_single", "ipdsr_eq5_dual",
}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def parse_bool(column):
    values = column.astype(str).str.lower()
    ensure(values.isin(("true", "false")).all(), f"Invalid flags in {column.name}")
    return values.eq("true")


def verify_traces(frame):
    if "trace" not in frame:
        return 0, 0
    phases = 0
    selections = 0
    for record in frame.itertuples(index=False):
        trace = json.loads(record.trace)
        ensure(len(trace) == int(record.rounds), "Selection history count mismatch")
        for item in trace:
            chosen = item["representatives"]
            counts = item["counts"]
            ensure(len(chosen) == len(set(chosen)) == int(record.representatives),
                   "A reduced set has an unexpected or repeated path")
            ensure(all(0 <= path < record.paths for path in chosen),
                   "Path index is outside the original scenario set")
            ensure(len(counts) == len(chosen) and min(counts) > 0
                   and sum(counts) == record.paths, "Original probability mass not conserved")
            if "selector_status" in item:
                lower = item.get("selection_lower")
                if lower is not None:
                    ensure(lower <= item["projected_mismatch"] + VALUE_MARGIN,
                           "Selection-space bound conflict")
                selections += 1
            phases += 1
    return phases, selections


def rows_to_groups(frame):
    keys = [column for column in (*IDENTIFIERS, *MATCH) if column in frame]
    ensure(not frame.duplicated([*keys, "method"]).any(), "Duplicate arm in matched panel")
    expected_arms = set(frame.method)
    for group_id, group in frame.groupby(keys, dropna=False):
        ensure(set(group.method) == expected_arms, f"Incomplete arm set for {group_id}")
        if "order" in group:
            sequence = sorted(group.order)
            ensure(sequence in (list(range(len(group))), list(range(1, len(group) + 1))),
                   f"Order values in {group_id} are not a full permutation")
        ensure(np.ptp(group.idle_score) <= VALUE_MARGIN,
               f"Full-objective idle scores disagree for {group_id}")
        for prefix in ("end", "cutoff"):
            ensure(group[f"{prefix}_lower"].max() <= group[f"{prefix}_upper"].min() + BOUND_MARGIN,
                   f"{prefix.capitalize()} cross-arm physical objective conflict for {group_id}")
        yield group_id, group


def paired_stats(frame, control):
    keys = [column for column in (*IDENTIFIERS, *MATCH) if column in frame]
    strata = [column for column in ("cohort", "sample", "paths", "budget_s", "repeat")
              if column in frame]
    for where, records in frame.groupby(strata, dropna=False, sort=True):
        if not isinstance(where, tuple):
            where = (where,)
        lookup = records.pivot(index=keys, columns="method",
                               values=["elapsed_s", "strict_certificate",
                                       "cutoff_upper", "cutoff_lower"])
        methods = lookup["elapsed_s"].columns
        if control not in methods:
            continue
        for alternative in methods:
            if alternative == control:
                continue
            base = lookup.cutoff_upper[control].astype(float)
            alt = lookup.cutoff_upper[alternative].astype(float)
            both = (lookup.strict_certificate[control].eq(True) &
                    lookup.strict_certificate[alternative].eq(True))
            diff = alt - base
            scale = base.abs().clip(lower=1e-8)
            ratio = (lookup.elapsed_s[alternative] / lookup.elapsed_s[control])[both]
            relative = 100 * (diff / scale)
            lo = lookup.cutoff_lower[alternative].astype(float)
            yield {
                **dict(zip(strata, where)), "reference": control, "candidate": alternative,
                "windows": len(lookup),
                "certified_reference": int(lookup.strict_certificate[control].sum()),
                "certified_candidate": int(lookup.strict_certificate[alternative].sum()),
                "jointly_certified": int(both.sum()),
                "median_elapsed_candidate_over_reference": ratio.median() if both.any() else None,
                "median_relative_upper_delta_pct": relative.median(),
                "p90_relative_upper_delta_pct": relative.quantile(.90),
                "candidate_objective_better": int((diff < -VALUE_MARGIN).sum()),
                "candidate_objective_worse": int((diff > VALUE_MARGIN).sum()),
                "candidate_lower_bound_finite": int(np.isfinite(lo).sum()),
            }


def audit(path, controls, arm_column):
    frame = pd.read_csv(path, low_memory=False)
    missing = set(REQUIRED) - set(frame)
    ensure(not missing and len(frame) != 0, f"{path.name} missing {sorted(missing)} or empty")
    for column in ("strict_certificate", "finished_by_cutoff"):
        frame[column] = parse_bool(frame[column])
    for key in ("elapsed_s", "release_s", "budget_s", "idle_score", "end_upper", "cutoff_upper"):
        ensure(np.isfinite(frame[key]).all(), f"{path.name}: expected finite {key}")
    for key in ("end_lower", "cutoff_lower"):
        ensure((np.isfinite(frame[key]) | np.isneginf(frame[key])).all(),
               f"{path.name}: invalid lower-bound value in {key}")
    budget = frame.budget_s
    ensure((budget.gt(0) & frame.elapsed_s.ge(0) & frame.release_s.ge(0)).all(),
           f"{path.name}: invalid timer")
    ensure((frame.release_s <= budget + 1e-9).all(), f"{path.name}: late cutoff releases")
    ensure((frame.release_s <= frame.elapsed_s + 1e-9).all(), f"{path.name}: release after final return")
    ensure(frame.finished_by_cutoff.eq(frame.elapsed_s.le(budget)).all(),
           f"{path.name}: returned-by-cutoff status disagrees with wall time")
    ensure((frame.cutoff_upper <= frame.idle_score + VALUE_MARGIN).all(),
           f"{path.name}: invalid idle fallback")
    ensure((frame.end_upper <= frame.cutoff_upper + VALUE_MARGIN).all(),
           f"{path.name}: reported end incumbent worse than the candidate at cutoff")
    if "cutoff_chain_lower" in frame:
        chain_finite = np.isfinite(frame.cutoff_chain_lower)
        chain_delay = frame.loc[chain_finite, "cutoff_chain_lower_s"]
        ensure((chain_delay >= 0).all() and (chain_delay <= budget[chain_finite] + 1e-9).all(),
               f"{path.name}: chain certificate lower bound arrived after cutoff")
        np.testing.assert_array_equal(
            frame.cutoff_lower,
            np.maximum(frame.cutoff_master_or_returned_lower, frame.cutoff_chain_lower),
            err_msg=f"{path.name}: recorded chain and master lower bounds do not match cutoff value",
        )
    charged = frame[frame.strict_certificate]
    for prefix in ("end", "cutoff"):
        upper = charged[f"{prefix}_upper"]
        gap = upper - charged[f"{prefix}_lower"]
        tolerance = np.maximum(ABS_TOLERANCE, REL_TOLERANCE * upper.abs()) + NUMERICAL_MARGIN
        ensure((gap <= tolerance + 1e-8).all(), f"{path.name}: impossible {prefix} certificate")
    ensure(charged.finished_by_cutoff.all(), f"{path.name}: late certificate")
    approximate = frame[frame.method.isin(METHODS_WITHOUT_BOUND)]
    ensure(not approximate.strict_certificate.any(), f"{path.name}: reduced solver claimed exactness")
    ensure(np.isneginf(approximate[["cutoff_lower", "end_lower"]]).all().all(),
           f"{path.name}: a reduced-solver lower bound leaked into original scope")
    phases, selections = verify_traces(frame)
    if arm_column != "method":
        frame["method"] = frame[arm_column]
    group_count = sum(1 for _ in rows_to_groups(frame))
    counts = {method: int(count) for method, count in frame.method.value_counts().sort_index().items()}
    result = {
        "file": str(path), "rows": len(frame), "groups": group_count, "arms": counts,
        "original_certificates": int(frame.strict_certificate.sum()),
        "late_returns": int((~frame.finished_by_cutoff).sum()),
        "reduction_phases": phases, "ipdsr_selection_rounds": selections,
    }
    return result, [dict(table=path.name, **row) for control in controls
                    for row in paired_stats(frame, control)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", type=Path, nargs="+")
    parser.add_argument("--control", nargs="+", default=["condensed_inout", "explicit_cd_compact_positive"])
    parser.add_argument("--arm-column", default="method", help="Use a distinct arm label, such as variant")
    parser.add_argument("--out", type=Path, help="Optional output folder")
    args = parser.parse_args()
    summaries, rows = [], []
    for path in args.csv_files:
        result, paired = audit(path, args.control, args.arm_column)
        summaries.append(result)
        rows.extend(paired)
    print(json.dumps(summaries, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "audit_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        if rows:
            columns = list(dict.fromkeys(column for row in rows for column in row))
            with (args.out / "audit_pair_metrics.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
