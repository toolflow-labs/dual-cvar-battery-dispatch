"""Compare the public compact/chain solvers against an independent physical MILP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / path) for path in ("r6/households", "r5/conditional/independent")]

from check_original import Window, independent_score, original
from run_panel import bench, setup


def run(kernel_dir):
    setup(kernel_dir)
    sample = np.random.default_rng(6281)
    paths, horizon = 24, 8
    seasonal = np.array([55, -120, -165, 65, 130, -140, -110, 115])
    net = seasonal + sample.normal(0, 15, (paths, horizon))
    target = np.datetime64("2024-01-01T08:00") + np.arange(horizon) * np.timedelta64(30, "m")
    reference = 85.0
    window = Window.make(net, target, 100.0, 200.0, reference)
    objective, plan = original(window, {})
    score = independent_score(window, plan)
    np.testing.assert_allclose(objective, score, rtol=0.0, atol=2e-6)
    fixture = ("synthetic", "2024-01-01 08:00:00", net, target, reference)
    report = {}
    for arm in (bench.BASE, bench.FIXED, bench.REFIT_ONLY, bench.RECENTERED):
        outcome = bench.measure(fixture, 3.0, arm, external=True)
        lower, upper = outcome["end_lower"], outcome["end_upper"]
        assert lower <= objective + 1e-4 <= upper + 2e-4, (arm, lower, objective, upper)
        tolerance = max(.002, 1e-4*abs(upper)) + 3e-6
        assert upper - lower <= tolerance
        report[arm] = {"lower": lower, "upper": upper,
                       "certificate_by_3s": bool(outcome["strict_certificate"])}
    return {"synthetic_paths": paths, "steps": horizon, "independent_milp": objective,
            "independent_score": score, "methods": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.kernel_dir), indent=2) + "\n", encoding="utf-8")
    print("Four study arms agree with the independent synthetic full-risk MILP")


if __name__ == "__main__":
    main()
