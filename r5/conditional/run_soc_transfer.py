"""Fresh-household sensitivity at two predeclared allowed initial SOCs."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_benchmark as bench

ROOT = bench.ROOT
INITIAL_SOC = (.15, .85)
COUNT_PER_HOME = 12
SCHEDULE = ((1, .125), (1, .25), (2, .25), (1, 1.25))
SOURCES = (
    ROOT / "r5/validation/fixtures/raw_residential4_800.npz",
    ROOT / "r5/validation/ausgrid_fixtures/residential_au_001_800.npz",
    ROOT / "r5/validation/ausgrid_fixtures/residential_au_003_800.npz",
)
ARMS = (bench.BASE, bench.FIXED, bench.REFIT_ONLY, bench.REFIT, bench.RECENTERED)
STRONG_ARMS = (bench.FIXED, bench.MORALES, bench.MORALES_FIXED, bench.MORALES_REFIT,
               bench.REFIT, bench.RECENTERED)
ORIGINAL_MEASURE = bench.measure


def state_measure(case, budget, arm, external):
    state = int(case[0].rsplit("_", 1)[1]) / 100.
    with patch.object(bench.chain.replay, "INITIAL", state * bench.chain.replay.CAPACITY):
        result = ORIGINAL_MEASURE(case, budget, arm, external)
    return dict(result, initial_soc=state)


def panel():
    inputs, records = [], []
    for path in SOURCES:
        site = path.stem.rsplit("_", 1)[0]
        with np.load(path) as data:
            origin = pd.DatetimeIndex(data["origins"])
            assert origin.is_monotonic_increasing and origin.is_unique and len(origin) == 40
            # Pick evenly spaced chronological ordinals, before seeing any
            # outcomes for these two initial-state settings.
            indices = np.linspace(0, len(origin) - 1, COUNT_PER_HOME, dtype=int)
            for i in indices:
                for state in INITIAL_SOC:
                    tag = f"{site}_soc_{int(state * 100)}"
                    paths = data["panel"][i]
                    targets = data["target"][i]
                    limit = float(data["limit"][i])
                    inputs.append((tag, "fresh_cossmic4", (tag, str(origin[i]), paths, targets, limit)))
                    records.append(dict(sample=tag, source=str(path.relative_to(ROOT)),
                                        origin=str(origin[i]), ordinal=i, initial_soc=state,
                                        capacity=bench.chain.replay.CAPACITY, import_limit=limit,
                                        path_digest=sha256(np.ascontiguousarray(paths).tobytes()).hexdigest(),
                                        time_digest=sha256(np.ascontiguousarray(targets).tobytes()).hexdigest()))
    return inputs, pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", default=(1, 2))
    parser.add_argument("--kernel-dir", type=Path, default=ROOT / "r4/verify/repro_new_final/derived/new_trace")
    parser.add_argument("--extension", type=Path, default=Path(__file__).with_name("conditional_soc.so"))
    parser.add_argument("--strong", action="store_true")
    parser.add_argument("--morales-selector", type=Path,
                        default=ROOT / "r4/verify/repro_legacy/derived/smoke/lib_morales.so")
    args = parser.parse_args()
    inputs, manifest = panel()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out.with_name(args.out.stem + "_windows.csv"), index=False)
    schedule = tuple((rep, limit) for rep, limit in SCHEDULE if limit == .25) if args.strong else SCHEDULE
    arms = STRONG_ARMS if args.strong else ARMS
    with (patch.object(bench, "fixtures", lambda *unused: (inputs, schedule)),
          patch.object(bench, "measure", state_measure),
          patch.object(sys, "argv", ["run_benchmark", "--panel", "external", "--out", str(args.out),
                                    "--kernel-dir", str(args.kernel_dir), "--extension", str(args.extension),
                                    "--morales-selector", str(args.morales_selector),
                                    "--cpus", *map(str, args.cpus), "--arms", *arms])):
        bench.main()


if __name__ == "__main__":
    main()
