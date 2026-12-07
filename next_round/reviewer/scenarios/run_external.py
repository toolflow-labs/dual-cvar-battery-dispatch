"""Independent two-house German validation of both exact master coordinates."""

from __future__ import annotations

import argparse
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/coords"))
from run_coords import (
    ARMS, cluster_summary, common, load_transform, native_optimum_audit, pair_case, support_audit,
)
import run_coords
from panel import POWER_SCALE, SOFT_IMPORT
from numerical import SafeStagePool
import prefix_direct


def cases(subset):
    for path in sorted((HERE / "panel").glob("*.npz")):
        site, amount = path.stem.rsplit("_", maxsplit=1)
        category = ("ausgrid" if site.startswith("ausgrid") else
                    "strict" if site.startswith("raw_") else "derived")
        if category != subset:
            continue
        with np.load(path, allow_pickle=False) as src:
            origins = src["origins"]
            paths = src["panel"]
            targets = src["target"]
            limits = src["limit"] if "limit" in src.files else np.full(len(paths), SOFT_IMPORT * POWER_SCALE)
        for index, origin in enumerate(origins):
            yield (path.stem, "external", (
                site, str(origin), paths[index], targets[index], float(limits[index]),
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subset", choices=("derived", "strict", "ausgrid"), default="derived")
    args = parser.parse_args()
    common.SCAN = common.load_library(args.library)
    run_coords.TRANSFORM = load_transform(args.transform)
    common.replay.SOLVERS.update({arm: (common.exact_benders, common.solve) for arm in ARMS})
    panel = list(cases(args.subset))
    assert panel
    args.out.parent.mkdir(parents=True, exist_ok=True)
    support_audit()
    with patch.object(prefix_direct, "PrefixStagePool", SafeStagePool):
        audit = native_optimum_audit(panel)
        audit.to_csv(args.out.with_name(args.out.stem + "_native_binaries.csv"), index=False)
        stages = ((1, .25), (2, .25), (1, 1.25))
        common.write_jobs(args.out, common.phase_jobs(panel, ARMS, stages), pair_case, args.cpus)
    common.summarize(args.out, baseline=common.CLOSEST)
    raw = pd.read_csv(args.out)
    cluster_summary(raw, args.out.with_name(args.out.stem + "_clusters.csv"))


if __name__ == "__main__":
    main()
