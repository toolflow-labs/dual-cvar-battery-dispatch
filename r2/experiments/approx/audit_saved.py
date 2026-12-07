"""Recompute every saved cutoff schedule outside the timing harness."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from direct_cutoff import ADAPTIVE, ARMS, BUDGETS, REDUCTIONS, reduction
from cut_dispatch import Window
from scenario_scale import cvar_premium, physical_score


def fixture_cases(cohorts):
    fixtures = {}
    for cohort in cohorts:
        for panel, case in reduction.cases(cohort):
            site, origin, net, targets, limit = case
            key = cohort, panel, site, origin, len(net)
            assert key not in fixtures
            fixtures[key] = Window.make(net, targets, reduction.replay.INITIAL,
                                        reduction.replay.CAPACITY, limit)
    return fixtures


def audit(path):
    rows = pd.read_csv(path, dtype={"origin": str})
    if "variant" in rows:
        rows["cohort"] = "primary"
        fixtures = {key: case for key, case in fixture_cases(("primary",)).items()
                    if key[-1] == 800}
        assert set(rows.budget_s) == {.25, 1.25}
        expected_rows = 6 * 2 * len(fixtures)
        method_column = "variant"
    else:
        fixtures = fixture_cases(rows.cohort.unique())
        expected_rows = sum(len(BUDGETS[key[0]]) * len(ARMS) for key in fixtures)
        method_column = "method"
    keys = ["cohort", "panel", "site", "origin", "paths", "budget_s"]
    assert len(rows) == expected_rows
    assert (rows.groupby(keys)[method_column].nunique() == len(ARMS)).all()
    observed, expected, energy_resids, peak_resids = [], [], [], []
    representative_counts = 0
    for row in rows.itertuples(index=False):
        window = fixtures[row.cohort, row.panel, row.site, row.origin, row.paths]
        plan = np.asarray(json.loads(row.cutoff_plan), dtype=float)
        assert row.release_s <= row.budget_s
        _, energy, peak = reduction.losses(window, plan).T
        observed.append(physical_score(window, plan))
        expected.append(row.cutoff_upper)
        energy_resids.append(cvar_premium(energy) - row.cutoff_energy_cvar)
        peak_resids.append(cvar_premium(peak) - row.cutoff_peak_cvar)
        if row.method in REDUCTIONS:
            assert not row.strict_certificate and np.isneginf(row.cutoff_lower)
            for stage in json.loads(row.trace):
                reps, weights = stage["representatives"], stage["counts"]
                assert min(weights) > 0 and sum(weights) == row.paths
                assert len(set(reps)) == len(weights) == row.representatives
                assert min(reps) >= 0 and max(reps) < row.paths
                representative_counts += 1

    np.testing.assert_allclose(observed, expected, rtol=2e-13, atol=8e-8)
    assert max(abs(np.asarray(energy_resids))) <= 8e-8
    assert max(abs(np.asarray(peak_resids))) <= 8e-8
    gaps = rows.groupby(keys).cutoff_lower.max() - rows.groupby(keys).cutoff_upper.min()
    assert gaps.max() < 2e-5
    new = rows.loc[rows.method == ADAPTIVE]
    print(json.dumps(dict(
        rows=int(len(rows)), matched_cutoff_groups=len(gaps),
        validated_representative_sets=representative_counts,
        max_objective_difference=float(max(abs(np.asarray(observed) - np.asarray(expected)))),
        max_energy_cvar_difference=float(max(abs(np.asarray(energy_resids)))),
        max_peak_cvar_difference=float(max(abs(np.asarray(peak_resids)))),
        maximum_cross_method_lower_minus_upper=float(gaps.max()),
        certificates_adaptive=int(new.strict_certificate.sum()),
    ), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    audit(parser.parse_args().raw)
