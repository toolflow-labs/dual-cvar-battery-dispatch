#!/usr/bin/env python3
"""Regenerate historical analog fixtures and check the archived nested window keys."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


REVIEWER = Path("next_round/reviewer")
AB = Path("r2/experiments/ablation")


def key_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return set(frame[["site", "origin"]].itertuples(index=False, name=None))


def matrices(cases):
    sized = {}
    for _, _, (site, origin, scenarios, timestamps, reference) in cases:
        if len(scenarios) in (400, 800):
            key = site, origin
            arm = sized.setdefault(len(scenarios), {})
            assert key not in arm, key
            arm[key] = scenarios, timestamps, reference
    assert set(sized) == {400, 800}
    assert sized[400].keys() == sized[800].keys()
    return sized


def count_prefixes(sized):
    for key, (small, times, reference) in sized[400].items():
        big, other_times, other_reference = sized[800][key]
        assert np.array_equal(small, big[:400]), key
        assert np.array_equal(times, other_times), key
        assert reference == other_reference == 85., key
    return len(sized[400])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.archive_root.resolve()
    for site in "cf":
        path = root / "qualify_round/bess_external" / f"umass_{site}.npz"
        if not path.is_file():
            parser.error(f"Prepared input missing: {path}. Run reproduce.prepare('umass') in a disposable copy.")
    sys.path.insert(0, str(root / "next_round/integration"))
    import cold_confirmation

    prior = matrices(cold_confirmation.evaluation_set()[0])
    primary = matrices(cold_confirmation.later_dates(*cold_confirmation.prepare())[0])
    assert count_prefixes(prior) == 108
    assert count_prefixes(primary) == 92

    for details in (
        ("fixed_chain", REVIEWER / "method/grouped_holdout.csv", 108),
        ("extensive", REVIEWER / "extensive/fresh.csv", 108),
        ("extensive_long", REVIEWER / "extensive/long.csv", 4),
    ):
        name, path, expected = details
        archive = pd.read_csv(root / path)
        four = key_set(archive[archive.paths.eq(400)])
        eight = key_set(archive[archive.paths.eq(800)])
        assert four == eight and len(four) == expected, name
        assert four.issubset(prior[400].keys()), name
        if expected == 108:
            assert four == set(prior[400]), name

    primary_archive = pd.read_csv(root / AB / "primary_windows.csv")
    assert key_set(primary_archive) == set(primary[800])
    assert key_set(primary_archive).isdisjoint(prior[800].keys())
    for row in primary_archive.itertuples(index=False):
        scenarios, times, ref = primary[800][row.site, row.origin]
        assert sha256(np.ascontiguousarray(scenarios).tobytes()).hexdigest() == row.path_digest
        assert sha256(np.ascontiguousarray(times, dtype="datetime64[ns]").tobytes()).hexdigest() == row.time_digest
        assert ref == row.import_reference

    report = {
        "old_nested_fixture_prefixes_verified": len(prior[400]),
        "primary_800_paths_and_timestamps_hashed": len(primary[800]),
        "primary_400_prefixes_rebuilt_without_solver_timing": len(primary[400]),
        "historical_and_primary_site_issue_keys_disjoint": True,
        "old_fixture_identity": "Rebuilt matrix prefixes and matched keys to historical records.",
        "no_historical_100_in_nested_fixture": True,
        "solve_calls": 0,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "primary_windows_sha256": sha256((root / AB / "primary_windows.csv").read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
