"""Reconstruct the pre/post numerical gap tests on direct R5 rolling stops."""

import argparse
import csv
from datetime import date
from hashlib import sha256
from pathlib import Path


ARCHIVE = Path("r5/rolling_conditional/cossmic4_rolling_250.csv")
FIXED = "explicit_fixed_chain"
REFIT = "fixed_mode_refit_only"
CONDITIONAL = "conditional_with_fixed_mode_refit"
RECENTERED = "conditional_refit_recentered_tail"
ARMS = (FIXED, REFIT, CONDITIONAL, RECENTERED)
ISSUE = ("site", "episode", "strip_start", "offset", "origin", "repeat", "paths", "budget_s")


def qualifies(upper, lower):
    return upper - lower <= max(0.002, 1e-4 * abs(upper)) + 3e-6


def timely(row):
    eligible = float(row["elapsed_s"]) <= float(row["budget_s"])
    tested = qualifies(float(row["end_upper"]), float(row["end_lower"]))
    assert eligible == (row["returned_by_deadline"] == "True")
    assert (eligible and tested) == (row["certified"] == "True")
    return eligible and tested


def matched_warm_groups(source):
    groups = {}
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["policy"] != "matched" or row["warm_seed"] != "True":
                continue
            key = tuple(row[name] for name in ISSUE)
            group = groups.setdefault(key, {})
            assert row["arm"] not in group, key
            group[row["arm"]] = row
    for key, group in groups.items():
        assert set(group) == set(ARMS), key
        assert len({row["path_sha256"] for row in group.values()}) == 1, key
        assert len({row["state_before"] for row in group.values()}) == 1, key
        assert len({row["fallback_upper"] for row in group.values()}) == 1, key
    return groups


def decompose(row):
    assert float(row["conditional_attempts"]) == 1
    assert float(row["conditional_failures"]) == 0
    assert float(row["conditional_stopped"]) == 1
    assert float(row["refit_attempts"]) == 1
    new_upper = float(row["end_upper"])
    new_lower = float(row["conditional_lower"])
    assert new_lower == float(row["end_lower"]) < new_upper
    assert float(row["conditional_lower_arrival_s"]) <= float(row["elapsed_s"])
    upper_gain = float(row["conditional_improved_upper"])
    lower_gain = float(row["conditional_improved_lower"])
    old_upper = new_upper + upper_gain
    old_lower = new_lower - lower_gain
    before_refit = new_upper + float(row["refit_improved_upper"])
    return {
        "old_upper": old_upper,
        "old_lower": old_lower,
        "new_upper": new_upper,
        "new_lower": new_lower,
        "before_refit_upper": before_refit,
        "old_bracket_stops": qualifies(old_upper, old_lower),
        "lower_only_stops": qualifies(old_upper, new_lower),
        "upper_only_stops": qualifies(new_upper, old_lower),
        "both_stops": qualifies(new_upper, new_lower),
        "without_refit_gain_stops": qualifies(before_refit, new_lower),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=ARCHIVE, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    groups = matched_warm_groups(args.input)
    assert len(groups) == 195
    counts = dict.fromkeys(ARMS, 0)
    recoveries = {arm: set() for arm in (CONDITIONAL, RECENTERED)}
    records = []
    for key, group in sorted(groups.items()):
        flags = {arm: timely(row) for arm, row in group.items()}
        for arm in ARMS:
            counts[arm] += flags[arm]
        for arm in recoveries:
            assert not (flags[FIXED] and not flags[arm]), (key, arm)
            if not flags[arm] or flags[FIXED]:
                continue
            assert not flags[REFIT], (key, arm)
            recoveries[arm].add(key)
            row = group[arm]
            pieces = decompose(row)
            reference = group[FIXED]
            records.append({
                **{name: row[name] for name in ISSUE},
                "arm": arm,
                "path_sha256": row["path_sha256"],
                "state_before": row["state_before"],
                "elapsed_s": row["elapsed_s"],
                "fixed_elapsed_s": reference["elapsed_s"],
                "mode_fixed": row["mode_fixed"],
                **pieces,
                "recenter_lower_gain": row["recenter_lower_gain"],
            })

    assert counts == {FIXED: 157, REFIT: 157, CONDITIONAL: 162, RECENTERED: 162}
    assert recoveries[CONDITIONAL] == recoveries[RECENTERED]
    for arm in recoveries:
        panel = [row for row in records if row["arm"] == arm]
        assert len(panel) == 5
        assert len({date.fromisoformat(row["origin"][:10]) for row in panel}) == 4
        assert sum(row["upper_only_stops"] for row in panel) == 3
        assert all(not row["old_bracket_stops"] and not row["lower_only_stops"]
                   and not row["without_refit_gain_stops"] and row["both_stops"] for row in panel)

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(groups)} matched warm issues; certificates = {counts}")
    print("Each conditional arm adds five returns among four dates, with three U-only and two joint stops.")
    print(f"Raw SHA-256 {sha256(args.input.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
