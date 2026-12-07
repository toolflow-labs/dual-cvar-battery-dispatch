#!/usr/bin/env python3
"""Run only memory-bounded four-arm transfer fixtures on dedicated cores."""

from __future__ import annotations

from pathlib import Path
import sys

from freeze_external import ROOT, hash_array

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "r5/factorial"))
import run_factorial as factorial


def fixture_panels(paths, panels=("transfer",)):
    assert tuple(panels) == ("transfer",)
    manifests = [HERE / "fixtures/cossmic4_windows.csv",
                 HERE / "ausgrid_fixtures/ausgrid_households_windows.csv"]
    catalog = pd.concat([pd.read_csv(path) for path in manifests], ignore_index=True)
    cases = []
    for path in paths:
        site, count = path.stem.rsplit("_", maxsplit=1)
        declared = catalog.loc[catalog.site.eq(site) & catalog.paths.eq(int(count))]
        with np.load(path, allow_pickle=False) as fixture:
            origins, net, dates, limits = (fixture[key] for key in ("origins", "panel", "target", "limit"))
            assert len(declared) == len(origins) == 40
            for i, info in enumerate(declared.itertuples(index=False)):
                assert str(origins[i]) == info.origin
                assert hash_array(net[i]) == info.path_digest
                assert hash_array(np.ascontiguousarray(dates[i], dtype="datetime64[ns]")) == info.time_digest
                assert float(limits[i]) == info.import_reference
                # Use the original factorial driver labels so its resume IDs
                # remain stable across partial, independently audited batches.
                case = (site, info.origin, net[i], dates[i], float(limits[i]))
                cases.append((path.stem, "transfer", case))
    return {"transfer": (cases, factorial.SHORT, True, factorial.ARMS)}


if __name__ == "__main__":
    factorial.fixture_panels = fixture_panels
    factorial.main()
