#!/usr/bin/env python3
"""Check the independent clock repeat against the archived rolling session."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd


def verify(root):
    sys.path.insert(0, str(root / "r7/audit"))
    from verify_rolling_attribution import ARMS, decompose, matched_warm_groups, timely

    paths = (root / "r5/rolling_conditional/cossmic4_rolling_250.csv",
             root / "r7/reproduction/fresh_full_rolling/cossmic4_rolling_250.csv")
    old, repeat = (pd.read_csv(path) for path in paths)
    key = ["site", "origin", "episode", "offset", "repeat", "policy", "arm"]
    pd.testing.assert_series_equal(repeat.set_index(key).path_sha256.sort_index(),
                                   old.set_index(key).path_sha256.sort_index())
    assert len(repeat) == 1872 and not repeat.duplicated(key).any()

    archive, fresh = (matched_warm_groups(path) for path in paths)
    assert len(fresh) == len(archive) == 195 and fresh.keys() == archive.keys()
    summary = {}
    for arm, expected in zip(ARMS, (157, 156, 162, 162), strict=True):
        accepted = {case for case, rows in fresh.items() if timely(rows[arm])}
        assert len(accepted) == expected
        result = {"certificates": len(accepted)}
        if arm in ARMS[2:]:
            gained = {case for case in accepted if not timely(fresh[case][ARMS[0]])}
            expected_issues = {case for case, rows in archive.items()
                               if timely(rows[arm]) and not timely(rows[ARMS[0]])}
            assert len(gained) == 5 and gained == expected_issues
            pieces = [decompose(fresh[case][arm]) for case in gained]
            assert all(check["both_stops"] and not check["lower_only_stops"]
                       and not check["old_bracket_stops"] for check in pieces)
            upper_only = sum(check["upper_only_stops"] for check in pieces)
            assert upper_only == 3
            result.update(rescues=len(gained), same_rescue_issues_as_archived=True,
                          upper_only=upper_only, both_updates_required=len(pieces) - upper_only)
        summary[arm] = result
    closed = repeat[repeat.policy.eq("closed") & repeat.warm_seed].groupby("arm").certified.sum()
    return {"rows": len(repeat), "all_path_digests_match_original": True,
            "raw_csv_sha256": sha256(paths[1].read_bytes()).hexdigest(),
            "matched_warm": summary, "closed_loop_warm": {arm: int(closed[arm]) for arm in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(verify(args.archive_root.resolve()), indent=2) + "\n"
    args.out.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
