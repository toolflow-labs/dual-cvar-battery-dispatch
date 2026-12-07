"""Cross-check the one open compact result with a full-path extensive model."""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import milp

import matched_risk as matched


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", type=int, required=True)
    import replay_control as runtime

    runtime.add_holdout_options(parser)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.core})
    sys.path.insert(0, str(runtime.ROOT / "r5/conditional/independent"))
    import check_original as direct

    args.out = runtime.private_path(args.out)
    pairs = pd.read_csv(runtime.private_path(args.pairs))
    open_pairs = pairs.loc[~pairs.both_tight]
    if len(open_pairs) != 1 or not open_pairs.peak_tight.all():
        raise ValueError("The independent check expects exactly one open dual-risk solve.")
    row = open_pairs.iloc[0]
    cases, _ = runtime.select_cases(args.input, matched.PATHS, args.test_start, args.test_stop)
    case = next(c for c in cases if c.timestamp == pd.Timestamp(row.issue))
    assert case.path_hash == row.path_sha256
    power, capacity = float(row.power_kw), float(row.capacity_kwh)
    window = runtime.rs.Window.make(case.forecasts, case.dates, row.soc_fraction * capacity,
                                    capacity=capacity, limit=case.threshold)
    energy_weight, peak_weight = runtime.POLICIES["dual"]
    backend = None

    def bounded(*positional, options, **keywords):
        nonlocal backend
        backend = milp(*positional, options={**options, "mip_rel_gap": 1e-5,
                                            "time_limit": 45., "threads": 1}, **keywords)
        return backend

    start = perf_counter()
    with ExitStack() as stack:
        runtime.patch_parameters(stack, power, energy_weight, peak_weight)
        stack.enter_context(patch.object(direct, "milp", bounded))
        upper, plan = direct.original(window, {})
        lower = backend.mip_dual_bound + window.offset
        base, energy, peak = runtime.risk_components(window, plan)
        objective = base + energy_weight * energy + peak_weight * peak
        np.testing.assert_allclose(upper, objective, atol=3e-8, rtol=2e-12)
        bound_tolerance = matched.AUDIT_TOL
        model_tolerance = max(runtime.rs.cut_dispatch.ABS_TOL, abs(upper) * runtime.rs.cut_dispatch.REL_TOL)
        assert -bound_tolerance <= upper - lower <= model_tolerance + bound_tolerance
        assert lower <= row.dual_policy_upper + bound_tolerance
        assert row.dual_policy_lower <= upper + bound_tolerance
        common = base + peak_weight * peak

    result = {
        "method": "separate full-path SciPy/HiGHS extensive model",
        "power_kw": power, "capacity_kwh": capacity, "month": int(row.month),
        "soc_fraction": float(row.soc_fraction), "status": "numerically_certified",
        "gap": float(upper - lower), "upper": float(upper), "lower": float(lower),
        "original_compact_upper": float(row.dual_policy_upper),
        "original_compact_lower": float(row.dual_policy_lower),
        "new_forecast_energy_cvar_kwh": float(energy), "new_forecast_peak_cvar_kw": float(peak),
        "new_common_objective": float(common), "new_tail_change_kwh": float(energy - row.peak_energy_cvar_kwh),
        "new_common_objective_change": float(common - row.peak_common_objective), "elapsed_s": perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
