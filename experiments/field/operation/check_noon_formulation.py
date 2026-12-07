"""Check the independent explicit formulation on daytime export-risk cases."""

from argparse import ArgumentParser
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import replay_control
from replay_control import (
    CONFIGS, POLICIES, ROOT, patch_parameters, risk_components, rs, select_cases,
)

sys.path.insert(0, str(ROOT / "r5/conditional/independent"))
from check_original import original


def representative_cases(cases, scenario_rows, horizon):
    """Select an observed midday export case with a high forecast export peak."""
    picked = {}
    months = sorted({(c.timestamp.year, c.timestamp.month) for c in cases})
    for month in months:
        candidates = [c for c in cases if (c.timestamp.year, c.timestamp.month) == month
                      and 10 <= c.timestamp.hour < 15 and c.actual < 0
                      and c.forecasts is not None]
        peak_steps = min(horizon, rs.cut_dispatch.PEAK_STEPS)
        picked[month] = max(
            candidates, key=lambda c: -float(c.forecasts[scenario_rows, :peak_steps].min()),
        )
    return picked


def main(input_path, output_path, test_start, test_stop):
    allowed = os.sched_getaffinity(0)
    if 0 in allowed:
        os.sched_setaffinity(0, {0})
    elif 1 in allowed:
        os.sched_setaffinity(0, {1})

    output_path = replay_control.private_path(output_path)
    replay_control.prepare_kernels(output_path.parent / "independent_build")
    cases, _ = select_cases(input_path, 140, test_start, test_stop)
    scenario_rows = np.linspace(0, 139, num=20, dtype=int)
    horizon = 16
    picked = representative_cases(cases, scenario_rows, horizon)
    rs.common.SCAN = rs.common.load_library(replay_control.BUILD / "scan.so")
    rs.run_coords.TRANSFORM = rs.load_transform(replay_control.BUILD / "transform.so")
    rows = []
    for power, capacity in CONFIGS:
        for name, (energy_weight, peak_weight) in POLICIES.items():
            with ExitStack() as scope:
                patch_parameters(scope, power, energy_weight, peak_weight)
                scope.enter_context(patch.object(rs.prefix_direct, "PrefixStagePool", rs.SafeStagePool))
                for case in picked.values():
                    window = rs.Window.make(case.forecasts[scenario_rows, :horizon],
                                            case.dates[:horizon], capacity / 2.,
                                            capacity=capacity, limit=case.threshold)
                    optimum, reference_plan = original(window, fixed={})
                    assert np.max(reference_plan[:, :2]) <= power + 2e-5
                    base, positive_energy, positive_peak = risk_components(window, reference_plan)
                    assert positive_energy > 0 and positive_peak > 0
                    recomputed = base + energy_weight * positive_energy + peak_weight * positive_peak
                    np.testing.assert_allclose(optimum, recomputed, rtol=2e-12, atol=3e-8)
                    with rs.settings(rs.EXPLICIT, window.h):
                        compact = rs.common.solve(window, budget=3., method=rs.EXPLICIT)
                    tolerance = max(.002, 1e-4 * abs(compact.objective)) + 3e-6
                    assert compact.tight and compact.bound <= optimum + 3e-6
                    assert -3e-6 <= compact.objective - optimum <= tolerance
                    rows.append({"power_kw": power, "capacity_kwh": capacity, "policy": name,
                                 "matched_scenarios": len(scenario_rows), "horizon_steps": horizon,
                                 "upper_minus_optimum": compact.objective - optimum,
                                 "optimum_minus_lower": optimum - compact.bound,
                                 "certificate_gap_fraction": (compact.objective - compact.bound) / tolerance,
                                 "reference_score_absolute_error": abs(optimum - recomputed)})

    trials = pd.DataFrame(rows)
    aggregate = trials.groupby(["power_kw", "capacity_kwh", "policy", "matched_scenarios", "horizon_steps"])
    aggregate = aggregate.agg(
        midday_checks=("upper_minus_optimum", "size"),
        largest_upper_minus_optimum=("upper_minus_optimum", "max"),
        largest_optimum_minus_lower=("optimum_minus_lower", "max"),
        largest_certificate_gap_fraction=("certificate_gap_fraction", "max"),
        largest_reference_score_absolute_error=("reference_score_absolute_error", "max"),
    ).reset_index()
    aggregate.to_csv(output_path, index=False)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    replay_control.add_holdout_options(parser)
    args = parser.parse_args()
    main(args.input, args.out, args.test_start, args.test_stop)
