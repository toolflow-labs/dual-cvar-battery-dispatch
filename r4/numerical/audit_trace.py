"""Independently verify the new untimed trace against the frozen comparison."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

from audit_certificates import (
    BRACKET_TOL, COMPACT, TOL, exact_soc_violation, gap_tolerance, plan_residuals, read_csv,
)


def audit_score(plan, paths, stamps, reference, capacity):
    """Re-implement the equal-weight original objective directly in NumPy."""
    charge, discharge, energy = plan.T
    total = paths + charge - discharge
    reverse = np.maximum(-total, 0.)
    excursion = .5 * (reverse + np.maximum(total - reference, 0.)).sum(axis=1)
    peak = reverse[:, :8].max(axis=1)
    hours = pd.DatetimeIndex(stamps).hour.to_numpy()
    prices = np.where((hours >= 17) & (hours < 21), 1.5, 1.)
    tail = len(paths) // 20
    assert tail * 20 == len(paths)
    trade_cost = .5 * (np.maximum(total, 0.) * prices - .2 * reverse).sum(axis=1).mean()
    wear = .5 * .02 * (charge + discharge).sum()
    target = .05 * abs(energy[-1] - capacity / 2)
    return float(trade_cost + wear + target + 4. * excursion.mean()
                 + 3. * np.sort(excursion)[-tail:].mean() + 1.5 * np.sort(peak)[-tail:].mean())


def closure(row):
    u0, l0, u1, l1 = map(
        lambda name: float(row[name]), ("upper_pre", "lower_pre", "upper_post", "lower_post")
    )
    if u0 - l0 <= gap_tolerance(u0) or u1 > u0 + 1e-10 or l1 < l0 - 1e-10:
        raise AssertionError(("Inconsistent chain trace", row))
    if u1 - l1 > gap_tolerance(u1):
        return "open"
    lower_only = u0 - l1 <= gap_tolerance(u0)
    upper_only = u1 - l0 <= gap_tolerance(u1)
    return {
        (True, True): "either",
        (True, False): "lower_only",
        (False, True): "upper_only",
        (False, False): "joint_only",
    }[lower_only, upper_only]


def audit(archive, trace):
    sys.path.insert(0, str(archive / "advance_round" / "robustness"))
    scale = importlib.import_module("scenario_scale")
    windows = read_csv(trace / "trace_windows.csv")
    solves = read_csv(trace / "trace_solves.csv")
    calls = read_csv(trace / "trace_calls.csv")
    with np.load(trace / "trace_plans.npz") as stored:
        plans = stored["plans"]
    frozen_root = archive / "r2/experiments/ablation"
    frozen_windows = read_csv(frozen_root / "primary_windows.csv")
    assert windows == frozen_windows[:len(windows)]
    assert plans.shape == (len(windows) * len(COMPACT), 48, 3)
    assert len(solves) == len(plans)
    scores = {}
    dates = {site: scale.complete_series(site) for site in sorted({row["site"] for row in windows})}
    for spec in windows:
        origin = pd.Timestamp(spec["origin"])
        _, _, paths, times, _ = scale.choose_paths(
            dates[spec["site"]], origin.strftime("%Y-%m-%d"), origin.hour * 2 + origin.minute // 30,
        )
        assert sha256(np.ascontiguousarray(paths).tobytes()).hexdigest() == spec["path_digest"]
        assert sha256(np.ascontiguousarray(times, dtype="datetime64[ns]").tobytes()).hexdigest() == spec["time_digest"]
        scores[spec["site"], spec["origin"]] = (paths, times, float(spec["import_reference"]))

    raw_reversal = 0
    raw_max = 0.
    audit_result = {}
    maxima = Counter()
    for solve, plan in zip(solves, plans, strict=True):
        identity = solve["site"], solve["origin"], solve["method"]
        assert identity not in audit_result and identity[-1] in COMPACT
        initial, capacity = float(solve["initial_kwh"]), float(solve["capacity_kwh"])
        bounds = (float(solve["raw_upper"]), float(solve["raw_lower"]))
        upper, lower = float(solve["end_upper"]), float(solve["end_lower"])
        assert np.isclose(upper, bounds[0], atol=1e-12, rtol=0)
        assert np.isclose(lower, min(bounds), atol=1e-12, rtol=0)
        assert bounds[1] <= bounds[0] + BRACKET_TOL
        raw_reversal += bounds[1] > bounds[0]
        raw_max = max(raw_max, bounds[1] - bounds[0])

        actual = plan_residuals(plan, initial, capacity)
        for name, value in actual.items():
            np.testing.assert_allclose(float(solve[name]), value, rtol=0., atol=1e-14)
        assert all(value <= TOL for value in actual.values())
        assert actual["simultaneous_power_kw"] == 0.
        paths, times, reference = scores[identity[:2]]
        score = audit_score(plan, paths, times, reference, capacity)
        actual["exact_action_soc_bound_violation_kwh"] = exact_soc_violation(plan, initial, capacity)
        actual["independent_original_score_absolute_error"] = abs(score - upper)
        np.testing.assert_allclose(score, upper, rtol=0., atol=8e-8)
        for name, value in actual.items():
            maxima[name] = max(maxima[name], value)
        assert (solve["audited_gap_pass_at_return"] == "True") == (upper - lower <= gap_tolerance(upper))
        audit_result[identity] = solve

    # This comparison audits numerical agreement for archived timely successes.
    # It does not assign wall times to a diagnostic replay.
    comparable = 0
    repeat_max = Counter()
    for row in read_csv(frozen_root / "primary.csv"):
        identity = row["site"], row["origin"], row["method"]
        if identity not in audit_result or float(row["budget_s"]) != .25 or row["strict_certificate"] != "True":
            continue
        comparable += 1
        fresh = audit_result[identity]
        for name in ("solver_calls", "chain_attempts", "chain_stopped"):
            assert float(row[name]) == float(fresh[name]), (identity, name)
        for name in ("end_upper", "end_lower"):
            diff = abs(float(row[name]) - float(fresh[name]))
            assert diff <= 1e-7, (identity, name, diff)
            repeat_max[name] = max(repeat_max[name], diff)

    closure_counts = {}
    raw_chain_reversal = Counter()
    for row in calls:
        name = closure(row)
        assert name == row["closure"], row
        closure_counts.setdefault(row["method"], Counter())[name] += 1
        for when in ("pre", "post"):
            raw_chain_reversal.setdefault(when, 0)
            raw_chain_reversal[when] += float(row[f"lower_{when}"]) > float(row[f"upper_{when}"])
    return {
        "input_trace_sha256": {
            name: sha256((trace / name).read_bytes()).hexdigest()
            for name in ("trace_windows.csv", "trace_solves.csv", "trace_plans.npz", "trace_calls.csv")
        },
        "path_hashes_reproduced": len(windows),
        "independently_rescored_returned_plans": len(solves),
        "archive_250ms_certified_arm_rows_verified": comparable,
        "archive_return_objective_difference_max": dict(repeat_max),
        "max_residuals": dict(maxima),
        "raw_return_L_gt_U": raw_reversal,
        "max_raw_return_positive_L_minus_U": raw_max,
        "raw_chain_callback_L_gt_U": dict(raw_chain_reversal),
        "closure_counterfactuals": {name: dict(count) for name, count in closure_counts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Extracted R3 reproduction package root")
    parser.add_argument("trace", type=Path, help="Untimed diagnostic traces")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.archive, args.trace), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
