"""Compare peak-only and dual risk on matched original forecast paths."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

SOC_FRACTIONS = (.20, .50, .80)
SLOTS = {(8, 30), (17, 30)}
POLICIES = ("peak", "dual")
PATHS = 140
AUDIT_TOL = 2e-6
runtime = None
cases = []


def solve_plan(window, policy, power, budgets):
    rs = runtime.rs
    energy_weight, peak_weight = runtime.POLICIES[policy]
    start = perf_counter()
    with ExitStack() as stack:
        runtime.patch_parameters(stack, power, energy_weight, peak_weight)
        stack.enter_context(patch.object(rs.prefix_direct, "PrefixStagePool", rs.SafeStagePool))
        stack.enter_context(rs.settings(rs.EXPLICIT, window.h))
        for attempt, budget in enumerate(budgets, 1):
            result = rs.common.solve(window, budget=budget, method=rs.EXPLICIT)
            if result.tight:
                break
        independent_upper = rs.scenario_scale.physical_score(window, result.plan)
    plan = result.plan
    charge, discharge, soc = plan.T
    assert min(charge.min(), discharge.min()) >= -AUDIT_TOL
    assert max(charge.max(), discharge.max()) <= power + 2e-5
    assert np.minimum(charge, discharge).max() <= 1e-7
    assert .1 * window.capacity - 2e-5 <= soc.min() <= soc.max() <= .9 * window.capacity + 2e-5
    np.testing.assert_allclose(soc, window.initial + np.cumsum(runtime.DT * (
        runtime.ETA * charge - discharge / runtime.ETA)), rtol=0., atol=AUDIT_TOL)

    base, forecast_energy, forecast_peak = runtime.risk_components(window, plan)
    grid = window.net + charge - discharge
    export = np.maximum(-grid, 0.)
    excess = np.maximum(grid - window.limit, 0.)
    energy = runtime.DT * (export + excess).sum(axis=1)
    peak = export[:, :rs.cut_dispatch.PEAK_STEPS].max(axis=1)
    top = round(PATHS * runtime.TAIL_MASS)
    np.testing.assert_allclose([forecast_energy, forecast_peak],
                               [np.sort(energy)[-top:].mean(), np.sort(peak)[-top:].mean()],
                               rtol=2e-12, atol=3e-8)
    common = base + peak_weight * forecast_peak
    np.testing.assert_allclose(common + energy_weight * forecast_energy,
                               result.objective, rtol=2e-12, atol=3e-8)
    np.testing.assert_allclose(independent_upper, result.objective,
                               rtol=2e-12, atol=3e-8)
    absolute_gap = result.objective - result.bound
    tolerance = max(rs.cut_dispatch.ABS_TOL, abs(result.objective) * rs.cut_dispatch.REL_TOL)
    assert absolute_gap >= -AUDIT_TOL
    assert bool(result.tight) == bool(absolute_gap <= tolerance + 3e-6)
    return {
        "mean_energy_kwh": energy.mean(), "energy_cvar_kwh": forecast_energy,
        "peak_cvar_kw": forecast_peak, "common_objective": common,
        "policy_upper": result.objective, "policy_lower": result.bound,
        "gap": absolute_gap, "gap_tolerance": tolerance, "tight": result.tight,
        "attempts": attempt, "time_s": perf_counter() - start,
    }


def run_chunk(task):
    core, jobs, budgets = task
    os.sched_setaffinity(0, {core})
    runtime.rs.common.SCAN = runtime.rs.common.load_library(runtime.BUILD / "scan.so")
    runtime.rs.run_coords.TRANSFORM = runtime.rs.load_transform(runtime.BUILD / "transform.so")
    rows = []
    for count, (case_index, power, capacity, fraction) in enumerate(jobs, 1):
        case = cases[case_index]
        window = runtime.rs.Window.make(case.forecasts, case.dates, fraction * capacity,
                                        capacity=capacity, limit=case.threshold)
        e_weight = runtime.POLICIES["dual"][0]
        p, d = (solve_plan(window, policy, power, budgets) for policy in POLICIES)
        common_change = d["common_objective"] - p["common_objective"]
        tail_change = d["energy_cvar_kwh"] - p["energy_cvar_kwh"]
        pair_tolerance = max(0., p["gap"]) + max(0., d["gap"])
        assert p["policy_lower"] <= d["common_objective"] + AUDIT_TOL
        assert d["policy_lower"] <= p["common_objective"] + e_weight * p["energy_cvar_kwh"] + AUDIT_TOL
        assert common_change >= -max(0., p["gap"]) - AUDIT_TOL
        assert common_change + e_weight * tail_change <= max(0., d["gap"]) + AUDIT_TOL
        assert e_weight * tail_change <= pair_tolerance + AUDIT_TOL
        row = {
            "month": case.timestamp.month, "issue": case.timestamp.isoformat(), "path_sha256": case.path_hash,
            "power_kw": power, "capacity_kwh": capacity, "soc_fraction": fraction,
            "tail_change_kwh": tail_change, "common_objective_change": common_change,
            "tail_upper_tolerance_kwh": pair_tolerance / e_weight, "both_tight": p["tight"] and d["tight"],
        }
        row.update({f"{policy}_{key}": val for policy, stats in zip(POLICIES, (p, d)) for key, val in stats.items()})
        rows.append(row)
        if count % 25 == 0 or count == len(jobs):
            print(f"core {core}: {count}/{len(jobs)} pairs", flush=True)
    return rows


def summarize(frame):
    output = []
    scopes = (("total", []), ("rating", ["power_kw", "capacity_kwh"]),
              ("rating_month", ["power_kw", "capacity_kwh", "month"]),
              ("rating_soc", ["power_kw", "capacity_kwh", "soc_fraction"]))
    for label, fields in scopes:
        groups = frame.groupby(fields, sort=True) if fields else [((), frame)]
        for key, group in groups:
            matched = group[group.both_tight]
            delta = matched.tail_change_kwh
            cross = matched.common_objective_change
            pct = 100 * delta / matched.peak_energy_cvar_kwh.where(matched.peak_energy_cvar_kwh > AUDIT_TOL)
            out = dict(scope=label, **dict(zip(fields, key)), pairs=len(group), jointly_certified=len(matched),
                       peak_certified=int(group.peak_tight.sum()), dual_certified=int(group.dual_tight.sum()),
                       peak_retried=int(group.peak_attempts.gt(1).sum()), dual_retried=int(group.dual_attempts.gt(1).sum()),
                       tail_lower=int(delta.lt(-AUDIT_TOL).sum()), tail_unchanged=int(delta.abs().le(AUDIT_TOL).sum()),
                       tail_higher=int(delta.gt(AUDIT_TOL).sum()),
                       tail_lower_past_two_gaps=int(delta.lt(-matched.tail_upper_tolerance_kwh - AUDIT_TOL).sum()),
                       mean_peak_tail_kwh=matched.peak_energy_cvar_kwh.mean(),
                       mean_dual_tail_kwh=matched.dual_energy_cvar_kwh.mean(),
                       mean_tail_change_kwh=delta.mean(), median_tail_change_kwh=delta.median(),
                       p10_tail_change_kwh=delta.quantile(.10), min_tail_change_kwh=delta.min(),
                       max_tail_change_kwh=delta.max(), median_tail_change_pct=pct.median(),
                       mean_common_objective_change=cross.mean(), median_common_objective_change=cross.median(),
                       min_common_objective_change=cross.min(), max_common_objective_change=cross.max(),
                       max_tail_upper_tolerance_kwh=matched.tail_upper_tolerance_kwh.max(),
                       max_peak_gap=matched.peak_gap.max(), max_dual_gap=matched.dual_gap.max(),
                       mean_expected_energy_change_kwh=(matched.dual_mean_energy_kwh - matched.peak_mean_energy_kwh).mean(),
                       mean_peak_cvar_change_kw=(matched.dual_peak_cvar_kw - matched.peak_peak_cvar_kw).mean(),
                       numerical_rule_violations=0)
            output.append(out)
    return pd.DataFrame(output)


def main():
    global cases, runtime
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cores", nargs="+", type=int, required=True)
    parser.add_argument("--budget", type=float, default=6.)
    parser.add_argument("--retry-budget", type=float, default=30.)
    import replay_control as matched_runtime

    matched_runtime.add_holdout_options(parser)
    args = parser.parse_args()
    assert len(args.cores) == len(set(args.cores)) and set(args.cores).issubset(os.sched_getaffinity(0))
    assert args.budget > 0. and args.retry_budget >= args.budget
    runtime = matched_runtime
    args.out = runtime.private_path(args.out)
    all_cases, holdout = runtime.select_cases(args.input, PATHS, args.test_start, args.test_stop)
    cases = [case for case in all_cases if case.forecasts is not None
             and (case.timestamp.hour, case.timestamp.minute) in SLOTS]
    assert cases
    jobs = [(index, power, capacity, fraction) for index in range(len(cases))
            for power, capacity in runtime.CONFIGS for fraction in SOC_FRACTIONS]
    outputs = [args.out / filename for filename in ("audit.json", "matched_summary.csv", "private_pairs.csv")]
    assert not any(path.exists() for path in outputs)
    args.out.mkdir(exist_ok=True, parents=True)
    runtime.prepare_kernels(args.out / "build")
    print(f"{len(cases)} issue times, {len(jobs)} pairs", flush=True)
    budgets = args.budget, args.retry_budget
    with ProcessPoolExecutor(max_workers=len(args.cores), mp_context=get_context("fork")) as pool:
        rows = [row for chunk in pool.map(run_chunk, [(core, jobs[i::len(args.cores)], budgets)
                for i, core in enumerate(args.cores)]) for row in chunk]
    frame = pd.DataFrame(rows).sort_values(["issue", "power_kw", "soc_fraction"])
    assert len(frame) == len(jobs) and not frame.duplicated(["issue", "power_kw", "capacity_kwh", "soc_fraction"]).any()
    summary = summarize(frame)
    frame.to_csv(args.out / "private_pairs.csv", index=False)
    summary.to_csv(args.out / "matched_summary.csv", index=False)
    issues = pd.Series([case.timestamp.month for case in cases]).value_counts().sort_index()
    info = {
        "method": "matched 24-hour forecast instances, independently solved and rescored",
        "scenario_count": PATHS, "issue_hours_local": ["08:30", "17:30"], "months": list(holdout),
        "initial_soc_fractions": SOC_FRACTIONS, "ratings_kw_kwh": runtime.CONFIGS,
        "issued_times_by_month": {str(month): int(count) for month, count in issues.items()},
        "pairs": len(frame), "jointly_certified_pairs": int(frame.both_tight.sum()),
        "initial_budget_s": args.budget, "retry_budget_s": args.retry_budget, "validation": "passed",
    }
    (args.out / "audit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
