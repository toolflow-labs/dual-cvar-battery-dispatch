"""Independently check and report the archived chain/compute ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {
    "condensed_inout",
    "early_dual_soc_chain",
    "grouped_dual_soc_chain",
    "gap_budget_dual_soc_chain",
    "extensive_cd_reachable",
    "extensive_cd_adaptive",
}
OUT = "gap_budget_dual_soc_chain"
KEY = ["sample", "site", "origin", "paths"]
REFERENCE_CASES = {"primary": 92, "ausgrid": 48, "stress": 3}


def cluster_interval(ratios, cluster, rng):
    grouped = [g.to_numpy() for _, g in pd.Series(ratios, index=cluster).groupby(level=0)]
    if len(grouped) < 2:
        return float("nan"), float("nan")
    draws = rng.integers(len(grouped), size=(3000, len(grouped)))
    medians = np.array([np.median(np.concatenate([grouped[i] for i in row])) for row in draws])
    return tuple(np.quantile(medians, [.025, .975]))


def inspect_directory(directory):
    checks = []
    paired = []
    mechanisms = []
    rng = np.random.default_rng(261206)
    for panel, expected in REFERENCE_CASES.items():
        frames = pd.read_csv(directory / f"{panel}.csv")
        declared = pd.read_csv(directory / f"{panel}_windows.csv")
        assert len(declared) == expected and declared.path_digest.str.len().eq(64).all()
        assert len(frames) == expected * (3 if panel == "stress" else 4) * len(ARMS)
        expected_cores = json.loads((directory / f"{panel}_run.json").read_text())["timing_cores"]
        assert set(frames.method) == ARMS and set(frames.cpu).issubset(expected_cores)
        assert not frames.duplicated(KEY + ["budget_s", "repeat", "method"]).any()
        assert set(declared[KEY].itertuples(index=False, name=None)) == set(
            frames[KEY].itertuples(index=False, name=None))
        assert (frames.release_s >= 0).all() and (frames.release_s <= frames.budget_s).all()
        computed_gap = frames.end_upper - frames.end_lower
        stopping = np.maximum(.002, 1e-4 * np.abs(frames.end_upper)) + 3e-6
        assert np.array_equal(frames.strict_certificate, frames.elapsed_s.le(frames.budget_s) & computed_gap.le(stopping))
        for (sample, budget, repeat), rows in frames.groupby(["sample", "budget_s", "repeat"]):
            by_arm = rows.pivot(index=["site", "origin", "paths"], columns="method",
                                values=["strict_certificate", "elapsed_s", "end_lower", "end_upper",
                                        "cutoff_lower", "cutoff_upper"])
            assert len(by_arm) == expected
            end_defect = (by_arm.end_lower.max(axis=1) - by_arm.end_upper.min(axis=1)).max()
            cutoff_defect = (by_arm.cutoff_lower.max(axis=1) - by_arm.cutoff_upper.min(axis=1)).max()
            assert end_defect <= 1e-4 and cutoff_defect <= 1e-4
            checks.append(dict(panel=panel, sample=sample, budget=budget, repeat=repeat, windows=expected,
                               maximum_end_defect=end_defect, maximum_cutoff_defect=cutoff_defect))
            for arm in sorted(ARMS - {OUT}):
                joint = (by_arm.strict_certificate[arm] & by_arm.strict_certificate[OUT]).astype(bool)
                ratio = (by_arm.elapsed_s[OUT] / by_arm.elapsed_s[arm])[joint].astype(float)
                date = ratio.index.get_level_values("origin").str.slice(0, 7 if panel == "ausgrid" else 10)
                lo, hi = cluster_interval(ratio.to_numpy(), date, rng)
                paired.append(dict(panel=panel, sample=sample, budget=budget, repeat=repeat, comparator=arm,
                                   windows=expected, jointly_certified=int(joint.sum()), ratio=ratio.median(),
                                   low=lo, high=hi))
            for arm, branch in rows[rows.chain_attempts.notna()].groupby("method"):
                mechanisms.append(dict(panel=panel, sample=sample, budget=budget, repeat=repeat, method=arm,
                                       windows=len(branch), certified=int(branch.strict_certificate.sum()),
                                       certified_from_chain=int((branch.strict_certificate & branch.chain_stopped.gt(0)).sum()),
                                       attempted_windows=int(branch.chain_attempts.gt(0).sum()),
                                       attempted_calls=int(branch.chain_attempts.sum()),
                                       total_chain_ms=branch.chain_wall.sum() * 1000,
                                       median_calls=branch.solver_calls.median(),
                                       median_active_chain_ms=branch.loc[branch.chain_attempts.gt(0),"chain_wall"].median() * 1000))
    return pd.DataFrame(checks), pd.DataFrame(paired), pd.DataFrame(mechanisms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    for data, name in zip(inspect_directory(args.directory),
                          ("independent_checks", "adaptive_vs_all", "mechanism"), strict=True):
        data.to_csv(args.directory / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
