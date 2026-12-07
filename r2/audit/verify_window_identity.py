"""Verify exact-vs-ablation window hashes and original objective units."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REVIEWER = ROOT / "next_round/reviewer"
sys.path[:0] = [str(REVIEWER / "coords"), str(ROOT / "next_round/integration")]
import cold_confirmation as common  # noqa: E402
from run_coords import previous_hard_cases  # noqa: E402


def hashes(net, stamps, cap):
    matrix = np.ascontiguousarray(net, dtype="<f8").tobytes()
    timeline = np.asarray(stamps, dtype="datetime64[ns]").astype("<i8").tobytes()
    limit = np.array([cap], dtype="<f8").tobytes()
    return sha256(matrix).hexdigest(), sha256(timeline).hexdigest(), sha256(matrix + timeline + limit).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factorial-windows", type=Path,
                        default=ROOT / "r2/experiments/exact/factorial_windows.csv")
    parser.add_argument("--ablation-primary-windows", type=Path,
                        default=ROOT / "r2/experiments/ablation/primary_windows.csv")
    parser.add_argument("--ablation-stress-windows", type=Path,
                        default=ROOT / "r2/experiments/ablation/stress_windows.csv")
    parser.add_argument("--ablation-aggregate-windows", type=Path,
                        default=ROOT / "r2/experiments/ablation/ausgrid_windows.csv")
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    earlier, _ = common.evaluation_set()
    primary, _ = common.later_dates(*common.prepare())
    primary = [case for case in primary if case[0] == "new_800"]
    stress = previous_hard_cases(earlier)
    aggregate = [case for case in earlier if case[0] == "ausgrid_100"]
    assert (len(primary), len(stress), len(aggregate)) == (92, 3, 48)
    sources = {}
    for cohort in (primary, stress, aggregate):
        for sample, panel, (site, origin, net, stamps, cap) in cohort:
            key = sample, site, origin, len(net)
            assert key not in sources
            sources[key] = (panel, net.shape[1], cap, *hashes(net, stamps, cap))

    def check(path, factorial, expected):
        seen = set()
        rows = pd.read_csv(path)
        for row in rows.itertuples(index=False):
            key = row.sample, row.site, row.origin, row.paths
            assert key not in seen, key
            group, horizon, cap, matrix, time, both = sources[key]
            assert horizon == row.horizon
            if factorial:
                assert cap == row.import_limit and both == row.sha256, key
            else:
                assert group == row.panel and cap == row.import_reference, key
                assert (matrix, time) == (row.path_digest, row.time_digest), key
            seen.add(key)
        assert len(seen) == expected
        return seen

    all_factorial = check(opt.factorial_windows, True, 95)
    primary_ablation = check(opt.ablation_primary_windows, False, 92)
    stress_ablation = check(opt.ablation_stress_windows, False, 3)
    ausgrid = check(opt.ablation_aggregate_windows, False, 48)
    assert primary_ablation.isdisjoint(stress_ablation)
    assert all_factorial == primary_ablation | stress_ablation
    assert ausgrid.isdisjoint(all_factorial)

    primary_physical = {identity[1:] for identity in primary_ablation}
    stress_physical = {identity[1:] for identity in stress_ablation}
    overlap = primary_physical & stress_physical
    # The selected stress cases are reported separately. Shared windows are
    # not additional draws from the residential population.
    assert overlap == {("f", "2016-11-10 08:30:00", 800)}
    result = {
        "identical_800_path_primary_windows": len(primary_ablation),
        "identical_800_path_stress_windows": len(stress_ablation),
        "independently_rebuilt_100_path_aggregate_windows": len(ausgrid),
        "primary_stress_shared_window_keys": sorted(overlap),
        "distinct_800_path_window_keys": len(primary_physical | stress_physical),
        "archives_matched": 4,
    }
    print(json.dumps(result, indent=2))
    if opt.out:
        opt.out.parent.mkdir(parents=True, exist_ok=True)
        opt.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
