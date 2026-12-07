"""Check frozen 140-path forecasts and fixed plans against observed 24-hour continuations."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import importlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

POWER = 50.0
CAPACITY = 100.0
TOL = 2e-6
runtime = None
matched = None
qualified = []


def energy_components(grid, reference):
    return (runtime.DT * np.maximum(-grid, 0.0).sum(axis=-1),
            runtime.DT * np.maximum(grid - reference, 0.0).sum(axis=-1))


def distribution(forecast, realized):
    return {
        "forecast_mean_kwh": float(forecast.mean()),
        "forecast_q95_kwh": float(np.quantile(forecast, 0.95, method="inverted_cdf")),
        "forecast_cvar95_kwh": float(np.sort(forecast)[-7:].mean()),
        "realized_kwh": float(realized),
    }


def load_cases(outlet_path, frozen_path, test_start, test_stop):
    all_cases, _ = runtime.select_cases(outlet_path, matched.PATHS, test_start, test_stop)
    candidates = [case for case in all_cases if case.forecasts is not None
                  and (case.timestamp.hour, case.timestamp.minute) in matched.SLOTS]
    if frozen_path is not None:
        frozen = pd.read_csv(runtime.private_path(frozen_path))
        frozen = frozen.loc[frozen.power_kw.eq(POWER) & frozen.capacity_kwh.eq(CAPACITY)]
        reference = {pd.Timestamp(issue): keys for issue, keys in frozen.groupby("issue", sort=False)}
        assert len(reference) == len(candidates)
        for case in candidates:
            keys = reference[case.timestamp]
            assert set(keys.soc_fraction) == set(matched.SOC_FRACTIONS)
            assert keys.path_sha256.eq(case.path_hash).all()

    readings = runtime.read_series(outlet_path)
    readings.index = readings.index.tz_localize(None)
    assert readings.index.is_unique and readings.index.is_monotonic_increasing
    selected = []
    for case in candidates:
        net = readings.reindex(pd.DatetimeIndex(case.dates)).to_numpy()
        if np.isfinite(net).all():
            assert len(net) == 48
            assert abs(net[0] - case.actual) <= TOL
            selected.append((case, net))
    return candidates, selected


def no_storage_summary(candidates, selected):
    rows = []
    for case, net in selected:
        fc_export, fc_import = energy_components(case.forecasts, case.threshold)
        export, import_excess = energy_components(net, case.threshold)
        d = distribution(fc_export + fc_import, export + import_excess)
        rows.append({"month": case.timestamp.month, **d,
                     "forecast_export_mean_kwh": fc_export.mean(), "realized_export_kwh": export,
                     "forecast_import_excess_mean_kwh": fc_import.mean(),
                     "realized_import_excess_kwh": import_excess})
    rows = pd.DataFrame(rows)
    candidates_month = [p.timestamp.month for p in candidates]
    summary = []
    for month in ("all", *sorted(set(candidates_month))):
        group = rows if month == "all" else rows.loc[rows.month.eq(month)]
        record = {
            "month": month,
            "eligible_issues": len(candidates) if month == "all" else candidates_month.count(month),
            "scored_complete_issues": len(group),
            "above_forecast_q95": int((group.realized_kwh > group.forecast_q95_kwh + TOL).sum()),
            "median_paired_realized_minus_forecast_q95_kwh":
                (group.realized_kwh - group.forecast_q95_kwh).median(),
            "mean_forecast_kwh": group.forecast_mean_kwh.mean(),
            "mean_realized_kwh": group.realized_kwh.mean(),
            "mean_forecast_export_kwh": group.forecast_export_mean_kwh.mean(),
            "mean_realized_export_kwh": group.realized_export_kwh.mean(),
            "mean_forecast_import_excess_kwh": group.forecast_import_excess_mean_kwh.mean(),
            "mean_realized_import_excess_kwh": group.realized_import_excess_kwh.mean(),
        }
        summary.append(record)
    return pd.DataFrame(summary)


def extensive_solution(window, policy):
    """Independent full-path fallback on any compact result with an open gap."""
    from scipy.optimize import milp
    module_path = str(runtime.ROOT / "r5/conditional/independent")
    if module_path not in sys.path:
        sys.path.insert(0, module_path)
    import check_original

    backend = None

    def bounded(*args, options, **kwargs):
        nonlocal backend
        backend = milp(*args, options={**options, "mip_rel_gap": 1e-5, "time_limit": 45., "threads": 1},
                       **kwargs)
        return backend

    energy_weight, peak_weight = runtime.POLICIES[policy]
    with ExitStack() as stack:
        runtime.patch_parameters(stack, POWER, energy_weight, peak_weight)
        stack.enter_context(patch.object(check_original, "milp", bounded))
        upper, plan = check_original.original(window, {})
        lower = backend.mip_dual_bound + window.offset
        base, energy, peak = runtime.risk_components(window, plan)
        np.testing.assert_allclose(upper, base + energy_weight * energy + peak_weight * peak,
                                   atol=3e-8, rtol=2e-12)
        tolerance = max(runtime.rs.cut_dispatch.ABS_TOL, abs(upper) * runtime.rs.cut_dispatch.REL_TOL)
        assert -TOL <= upper - lower <= tolerance + TOL
    return plan, {"policy_upper": upper, "policy_lower": lower, "tight": True}


def fixed_plan(window, policy, actual, budgets):
    recorded_plan = []
    rescoring = runtime.risk_components

    def capture(scored_window, plan):
        recorded_plan.append(plan)
        return rescoring(scored_window, plan)

    with patch.object(runtime, "risk_components", capture):
        result = matched.solve_plan(window, policy, POWER, budgets)
    assert len(recorded_plan) == 1
    plan = recorded_plan[0]
    used_extensive = not result["tight"]
    if used_extensive:
        fallback_plan, new = extensive_solution(window, policy)
        assert new["policy_lower"] <= result["policy_upper"] + TOL
        assert result["policy_lower"] <= new["policy_upper"] + TOL
        plan, result = fallback_plan, new

    g = plan[:, 0] - plan[:, 1]
    export, excess = energy_components(window.net + g, window.limit)
    real_export, real_excess = energy_components(actual + g, window.limit)
    d = distribution(export + excess, real_export + real_excess)
    d.update({"realized_export_kwh": float(real_export), "realized_import_excess_kwh": float(real_excess),
              "original_upper": result["policy_upper"], "original_lower": result["policy_lower"],
              "used_extensive": used_extensive})
    assert result["tight"]
    return d


def worker(task):
    core, jobs, budgets = task
    os.sched_setaffinity(0, {core})
    runtime.rs.common.SCAN = runtime.rs.common.load_library(runtime.BUILD / "scan.so")
    runtime.rs.run_coords.TRANSFORM = runtime.rs.load_transform(runtime.BUILD / "transform.so")
    rows = []
    for count, (index, soc) in enumerate(jobs, 1):
        case, actual = qualified[index]
        window = runtime.rs.Window.make(case.forecasts, case.dates, CAPACITY * soc, capacity=CAPACITY,
                                        limit=case.threshold)
        peak = fixed_plan(window, "peak", actual, budgets)
        dual = fixed_plan(window, "dual", actual, budgets)
        tolerance = max(0., peak["original_upper"] - peak["original_lower"])
        tolerance += max(0., dual["original_upper"] - dual["original_lower"])
        assert dual["forecast_cvar95_kwh"] - peak["forecast_cvar95_kwh"] <= tolerance / 3. + TOL
        row = {"month": case.timestamp.month, "issue": index, "soc_fraction": soc}
        row.update({f"{policy}_{key}": val for policy, result in (("peak", peak), ("dual", dual))
                    for key, val in result.items()})
        rows.append(row)
        if count % 25 == 0 or count == len(jobs):
            print(f"Core {core}: {count}/{len(jobs)} pairs", flush=True)
    return rows


def policy_summary(frame):
    summary = []
    for month in ("all", *sorted(frame.month.unique())):
        group = frame if month == "all" else frame.loc[frame.month.eq(month)]
        paired_observed = group.dual_realized_kwh - group.peak_realized_kwh
        paired_forecast = group.dual_forecast_cvar95_kwh - group.peak_forecast_cvar95_kwh
        item = {
            "month": month,
            "complete_issues": group.issue.nunique(),
            "matched_pairs": len(group),
            "independent_extent_checks": int(group.peak_used_extensive.sum() + group.dual_used_extensive.sum()),
            "median_forecast_cvar95_dual_minus_peak_kwh": paired_forecast.median(),
            "median_realized_dual_minus_peak_kwh": paired_observed.median(),
            "mean_realized_dual_minus_peak_kwh": paired_observed.mean(),
            "realized_lower_dual": int(paired_observed.lt(-TOL).sum()),
            "realized_equal": int(paired_observed.abs().le(TOL).sum()),
            "realized_lower_peak": int(paired_observed.gt(TOL).sum()),
        }
        for policy in ("peak", "dual"):
            forecast = group[f"{policy}_forecast_q95_kwh"]
            actual = group[f"{policy}_realized_kwh"]
            item[f"{policy}_observed_above_forecast_q95"] = int((actual > forecast + TOL).sum())
            item[f"{policy}_mean_forecast_cvar95_kwh"] = group[f"{policy}_forecast_cvar95_kwh"].mean()
            item[f"{policy}_mean_realized_kwh"] = actual.mean()
        summary.append(item)
    return pd.DataFrame(summary)


def main():
    global runtime, matched, qualified
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-pairs", type=Path)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=float, default=6.)
    parser.add_argument("--retry-budget", type=float, default=30.)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operation"))
    runtime = importlib.import_module("replay_control")
    runtime.add_holdout_options(parser)
    args = parser.parse_args()
    assert len(args.cores) == len(set(args.cores)) and set(args.cores).issubset(os.sched_getaffinity(0))
    assert args.budget > 0. and args.retry_budget >= args.budget
    matched = importlib.import_module("matched_risk")
    matched.runtime = runtime
    args.out = runtime.private_path(args.out)
    candidates, qualified = load_cases(args.input, args.frozen_pairs, args.test_start, args.test_stop)
    args.out.mkdir(exist_ok=False, parents=True)
    runtime.prepare_kernels(args.out / "build")

    no_storage = no_storage_summary(candidates, qualified)
    no_storage.to_csv(args.out / "forecast_realized_no_storage.csv", index=False)
    print(no_storage.to_string(index=False), flush=True)

    jobs = [(index, frac) for index in range(len(qualified)) for frac in matched.SOC_FRACTIONS]
    budgets = args.budget, args.retry_budget
    tasks = [(core, jobs[i::len(args.cores)], budgets) for i, core in enumerate(args.cores)]
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=get_context("fork")) as pool:
        rows = [row for batch in pool.map(worker, tasks) for row in batch]
    data = pd.DataFrame(rows)
    assert len(data) == len(jobs) and not data.duplicated(["issue", "soc_fraction"]).any()
    summary = policy_summary(data)
    summary.to_csv(args.out / "forecast_realized_fixed_plans.csv", index=False)
    info = {
        "power_kw": POWER, "capacity_kwh": CAPACITY, "paths": matched.PATHS,
        "soc_fractions": matched.SOC_FRACTIONS, "slots_local": sorted(matched.SLOTS),
        "frozen_replay_issues": len(candidates),
        "complete_realized_horizons": len(qualified), "matched_pairs": len(data),
        "fallbacks_independently_certified": int(data.peak_used_extensive.sum() + data.dual_used_extensive.sum()),
        "audit": "all compared plans met numerical tolerance",
    }
    (args.out / "forecast_realized_audit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
