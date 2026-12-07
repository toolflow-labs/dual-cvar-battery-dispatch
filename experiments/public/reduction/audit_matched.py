"""Independently score all saved full-path cutoff plans and verify the case ledger."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_matched import KEY, METHODS, STUDY, archived, fixture
from scenario_scale import cvar_premium, physical_score


def verify(folder):
    cases = {}
    for panel, case in fixture():
        site, origin, net, stamps, reference = case
        cases[panel, site, origin] = archived.Window.make(
            net, stamps, archived.reduction.replay.INITIAL,
            archived.reduction.replay.CAPACITY, reference)
    ledger = pd.read_csv(folder / "fixtures.csv").set_index(KEY)
    for key, item in cases.items():
        assert sha256(np.ascontiguousarray(item.net).tobytes()).hexdigest() == ledger.loc[key, "path_sha256"]
        assert item.limit == ledger.loc[key, "soft_import_reference"]
    manifest = json.loads((folder / "run.json").read_text())
    results = pd.read_csv(folder / "matched.csv")
    assert len(results) == manifest["rows"]
    assert set(results.variant) == set(manifest["arms"])
    assert set(results.budget_s) == {budget for budget, _ in STUDY}
    assert not results.duplicated(KEY + ["budget_s", "repeat", "variant"]).any()
    max_objective = max_cvar = 0.
    representative_sets = 0
    last_deadline_certificates = 0
    exact = set(METHODS.values())
    for row in results.itertuples(index=False):
        key = (row.panel, row.site, row.origin)
        case = cases[key]
        schedule = np.asarray(json.loads(row.cutoff_plan), dtype=float)
        certificate_tolerance = (max(archived.ABS_TOL, archived.REL_TOL * abs(row.end_upper))
                                 + archived.NUM_TOL)
        if row.variant in exact:
            assert bool(row.strict_certificate) == (
                row.elapsed_s <= row.budget_s and row.end_upper - row.end_lower <= certificate_tolerance + 2e-9)
            if row.budget_s == 1.25 and row.strict_certificate:
                last_deadline_certificates += 1
        else:
            assert not row.strict_certificate and np.isneginf(row.cutoff_lower)
            for phase in json.loads(row.trace):
                reps, counts = phase["representatives"], phase["counts"]
                assert len(set(reps)) == len(counts) == row.representatives
                assert all(0 <= i < row.paths for i in reps)
                assert min(counts) > 0 and sum(counts) == row.paths
                representative_sets += 1
        assert 0. <= row.release_s <= row.budget_s
        score = physical_score(case, schedule)
        max_objective = max(max_objective, abs(score - row.cutoff_upper))
        _, energy, peak = archived.reduction.losses(case, schedule).T
        max_cvar = max(max_cvar, abs(cvar_premium(energy)-row.cutoff_energy_cvar),
                       abs(cvar_premium(peak)-row.cutoff_peak_cvar))
    summary = results.groupby(KEY+["budget_s","repeat"]).agg(
        lower=("cutoff_lower", "max"), upper=("cutoff_upper","min"))
    bracket = pd.read_csv(folder / "original_objective_brackets.csv").set_index(KEY)
    assert len(bracket) == len(cases) and bracket.reference_lower.le(bracket.reference_upper + 1e-4).all()
    assert max_objective <= 8e-8 and max_cvar <= 8e-8
    assert (summary.lower-summary.upper).max() <= 1e-4
    result = dict(rows=len(results), windows=len(cases), paired_groups=len(summary),
                  validated_representative_sets=representative_sets, max_objective_difference=max_objective,
                  max_cvar_difference=max_cvar, wider_budget_certificates=last_deadline_certificates,
                  maximum_paired_lower_minus_upper=float((summary.lower-summary.upper).max()),
                  maximum_reference_bracket_width=float((bracket.reference_upper-bracket.reference_lower).max()))
    (folder / "audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    verify(cli.parse_args().folder)
