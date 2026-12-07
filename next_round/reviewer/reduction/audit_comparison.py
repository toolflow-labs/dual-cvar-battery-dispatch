"""Verify paired cutoff records and summarize sampling uncertainty by date."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXACT = "compact_native_condensed_positive"
EXACT_ARMS = (EXACT, "explicit_cd_compact_positive")
MATCH = ["panel", "site", "origin", "paths", "budget_s"]


def audit(path):
    data = pd.read_csv(path)
    co = data.pivot(index=MATCH, columns="method", values="cutoff_upper")
    lo = data.pivot(index=MATCH, columns="method", values="cutoff_lower")
    if not co.notna().all().all() or data.duplicated(MATCH + ["method"]).any():
        raise ValueError("Unexpected unmatched or duplicate comparison")
    assert data.release_s.ge(0.).all() and data.release_s.le(data.budget_s + 1e-10).all()
    assert np.all(lo.max(axis=1) <= co.min(axis=1) + 2e-5)
    assert np.allclose(data[~data.method.isin(EXACT_ARMS)].cutoff_lower, -np.inf)
    logs = 0
    counts = 0
    for row in data.itertuples(index=False):
        payload = json.loads(row.trace)
        assert len(payload) == row.rounds
        for phase in payload:
            chosen = phase["representatives"]
            assert len(chosen) == len(set(chosen)) == row.representatives
            assert min(chosen) >= 0 and max(chosen) < row.paths
            weights = phase["counts"]
            assert len(weights) == len(chosen) and min(weights) > 0 and sum(weights) == row.paths
            if "selector_status" in phase:
                assert phase["projected_mismatch"] + 2e-5 >= phase["selection_lower"]
            logs += int("selector_status" in phase)
        counts += len(payload)
    print(f"{len(data)} timing rows, {len(co)} complete window/budget pairs, "
          f"{counts} reduced phases and {logs} equation-(5) selections", flush=True)
    source = pd.DataFrame(co).reset_index()
    source["date"] = source["origin"].str[:10]
    order = np.random.default_rng(63902)
    reference = next(arm for arm in reversed(EXACT_ARMS) if arm in co.columns)
    results = []
    for (n, t), sample in source.groupby(["paths", "budget_s"]):
        dates = sample["date"].unique().tolist()
        exact = sample[reference]
        for method in co.columns:
            if method in EXACT_ARMS:
                continue
            objective_diff = (sample[method] - exact) / np.maximum(1e-8, abs(exact)) * 100
            grouped = [objective_diff[sample.date.eq(day)].to_numpy() for day in dates]
            draws = np.array([
                np.median(np.concatenate([grouped[index] for index in indices]))
                for indices in order.integers(len(dates), size=(2500, len(dates)))
            ])
            results.append(dict(paths=n, budget_s=t, method=method, reference=reference, windows=len(exact), dates=len(dates),
                                median_quality_gap_pct=objective_diff.median(),
                                ci_low=np.quantile(draws, .025), ci_high=np.quantile(draws,.975),
                                quartile_90=objective_diff.quantile(.9)))
    pd.DataFrame(results).to_csv(path.with_name(path.stem + "_cluster_quality.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+")
    for table in parser.parse_args().tables:
        audit(table)
