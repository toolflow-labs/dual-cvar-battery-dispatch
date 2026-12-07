#!/usr/bin/env python3
"""Benchmark the frozen R5 conditional arms on the three untouched households."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

from freeze_external import ROOT, hash_array

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "r5/conditional"))
import run_benchmark as benchmark

BASE_MEASURE = benchmark.measure


def case_sources():
    return (
        (HERE / "fixtures/cossmic4_windows.csv", HERE / "fixtures"),
        (HERE / "ausgrid_fixtures/ausgrid_households_windows.csv", HERE / "ausgrid_fixtures"),
    )


def external_cases(path_counts):
    cases = []
    for manifest, directory in case_sources():
        rows = pd.read_csv(manifest)
        for (sample, panel, site, count), group in rows.groupby(["sample", "panel", "site", "paths"]):
            if count not in path_counts:
                continue
            with np.load(directory / f"{site}_{count}.npz", allow_pickle=False) as fixture:
                assert len(group) == len(fixture["origins"]) == 40
                paths, targets, reference = (fixture[key] for key in ("panel", "target", "limit"))
                for i, row in enumerate(group.itertuples(index=False)):
                    assert str(fixture["origins"][i]) == row.origin
                    assert paths.shape[1:] == (count, row.horizon)
                    assert hash_array(paths[i]) == row.path_digest
                    assert hash_array(np.ascontiguousarray(targets[i], dtype="datetime64[ns]")) == row.time_digest
                    assert float(reference[i]) == row.import_reference
                    case = (site, row.origin, paths[i], targets[i], float(reference[i]))
                    cases.append((sample, panel, case))
    return cases


def guarded_measure(case, budget, arm, external):
    # The same low-coefficient outward cut safeguard applies to every arm.
    return BASE_MEASURE(case, budget, arm, external=True)


if __name__ == "__main__":
    benchmark.external_cases = external_cases
    benchmark.measure = guarded_measure
    # Instrumentation captures the archived function's global dictionary at
    # compile time. Build the transfer copy with the same outward cut guard
    # already selected for every fresh cohort and all five compared methods.
    with patch.object(benchmark.cfg, "PrefixStagePool", benchmark.SafeStagePool):
        benchmark.INSTRUMENTED = benchmark.screening.instrument(benchmark.cfg.BatterySolver.__call__)
    benchmark.main()
