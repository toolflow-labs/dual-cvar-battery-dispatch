"""Closed-loop field comparison with an extended solve budget and same-state retries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "next_round/reviewer/scenarios").is_dir())
sys.path.insert(0, str(ROOT / "next_round/reviewer/scenarios"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panel import AnalogHistory, HORIZON, LOOKBACK
import risk_scope as rs
from cut_dispatch import DT, ETA, EXPORT_PRICE, TAIL_MASS, THROUGHPUT_WEIGHT, TERMINAL_WEIGHT
import highspy
import numpy as np
import pandas as pd
from restricted_io import ZONE, add_holdout_options, holdout_months, private_path, read_series

POLICIES = {"cumulative": (3., 0.), "peak": (0., 1.5), "dual": (3., 1.5)}
CONFIGS = ((50., 100.),)
LP_ATOL = 2e-6
BUDGET = 6.0
RETRY_BUDGET = 30.0
BUILD = None
CASES = None


def prepare_kernels(build):
    global BUILD
    BUILD = private_path(build)
    BUILD.mkdir(parents=True, exist_ok=True)
    for target, source in {
        "scan.so": "next_round/kernel/path_scan.cpp",
        "transform.so": "next_round/reviewer/coords/support_rows.cpp",
    }.items():
        if not (BUILD / target).exists():
            subprocess.run([
                "g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                str(ROOT / source), "-o", str(BUILD / target),
            ], check=True)


class FrozenHistory(AnalogHistory):
    def __init__(self, net, stop):
        super().__init__(net, timezone=ZONE)
        self.stop = stop

    def eligible(self, now):
        prior = super().eligible(now)
        return prior[prior + HORIZON <= self.stop]


@dataclass(frozen=True)
class Case:
    timestamp: pd.Timestamp
    actual: float
    threshold: float
    price: float
    forecasts: np.ndarray | None
    dates: np.ndarray
    path_hash: str
    context_reason: str


def select_cases(path, scenario_count, test_start=None, test_stop=None):
    """Fit each monthly bank before the first held-out issue; keep measured holes."""
    net = read_series(path)
    months = holdout_months(net, test_start, test_stop)
    # Give the scenario accessor index space at the last issued step. Padded
    # values are never issued or used in the historical pool.
    padded = pd.date_range(net.index[0], net.index[-1] + pd.Timedelta(minutes=30 * (HORIZON - 1)), freq="30min")
    net = net.reindex(padded)
    cases, provenance = [], {}
    for fit_end in months:
        stop = net.index.get_loc(fit_end)
        history = FrozenHistory(net, stop)
        threshold = float(net.iloc[:stop].quantile(.95))
        assert np.isfinite(threshold)
        month_cases = []
        source_last_max = None
        candidates = []
        final = net.index.searchsorted(fit_end + pd.offsets.MonthBegin())
        for now in range(stop, final):
            stamp = net.index[now]
            actual = float(net.iloc[now])
            if not np.isfinite(actual):
                continue
            # Tariffs over the future slots are predetermined, including beyond an observed block.
            target = pd.date_range(stamp.tz_localize(None), periods=HORIZON, freq="30min").to_numpy()
            if not np.isfinite(net.iloc[now - LOOKBACK:now]).all():
                fit = None
                why = "missing_recent_context"
            else:
                fit = history.forecast(now, scenario_count)
                why = "thin_historical_bank" if fit is None else ""
            if fit is None:
                net_paths = None
                fingerprint = ""
            else:
                net_paths, source_idx, eligible = fit
                source_last = net.index[source_idx.max() + HORIZON - 1]
                assert source_last < fit_end and source_last < stamp
                source_last_max = source_last if source_last_max is None else max(source_last, source_last_max)
                candidates.append(eligible)
                fingerprint = sha256(np.ascontiguousarray(net_paths).tobytes()).hexdigest()
                assert np.unique(net_paths, axis=0).shape == (scenario_count, HORIZON)
            month_cases.append(Case(stamp, actual, threshold, float(rs.cut_dispatch.buy_tariff(target)[0]),
                                    net_paths, target, fingerprint, why))
        assert month_cases and candidates
        cases.extend(month_cases)
        provenance[fit_end.strftime("%Y-%m")] = {
            "history_start": net.index[0].isoformat(), "history_end_exclusive": fit_end.isoformat(),
            "latest_selected_source_sample": source_last_max.isoformat(),
            "available_distinct_paths_range": [min(candidates), max(candidates)],
            "soft_purchase_reference_reported_kw": threshold,
            "metered_half_hours": len(month_cases),
            "optimized_half_hours": sum(c.forecasts is not None for c in month_cases),
            "fallback_missing_context": sum(c.context_reason == "missing_recent_context" for c in month_cases),
            "fallback_thin_bank": sum(c.context_reason == "thin_historical_bank" for c in month_cases),
        }
    return cases, provenance


def patch_parameters(stack, power, energy_risk, peak_risk):
    """Propagate constants imported by value by pre-loaded repository modules."""
    updates = {"POWER": power, "CVAR_WEIGHT": energy_risk, "PEAK_WEIGHT": peak_risk}
    labels = {}
    for label, module in list(sys.modules.items()):
        source = getattr(module, "__file__", None)
        if module is None or not source or not Path(source).resolve().is_relative_to(ROOT):
            continue
        entries = {key: value for key, value in updates.items() if key in vars(module)}
        if entries:
            stack.enter_context(patch.dict(vars(module), entries))
            labels[label] = sorted(entries)
    for module in ("cut_dispatch", "coordinates", "native_pipeline", "prefix_direct", "scenario_scale"):
        assert module in labels, (module, labels)
    assert rs.cut_dispatch.POWER == power and rs.scenario_scale.POWER == power
    return labels


def risk_components(window, plan):
    """Independent unpacked physical evaluation against all issued paths."""
    grid = window.net + plan[:, 0] - plan[:, 1]
    export = np.maximum(-grid, 0.)
    excess = np.maximum(grid - window.limit, 0.)
    energy_loss = DT * (export + excess).sum(axis=1)
    peak_loss = export[:, :rs.cut_dispatch.PEAK_STEPS].max(axis=1)

    def empirical_tail(loss):
        rank = np.sort(loss)[::-1]
        mass = len(rank) * TAIL_MASS
        outer = int(mass)
        partial = (mass - outer) * rank[outer] if outer < len(rank) else 0.
        return (rank[:outer].sum() + partial) / mass

    bill = DT * (np.maximum(grid, 0.) @ window.prices - EXPORT_PRICE * export.sum(axis=1)).mean()
    base = (bill + DT * THROUGHPUT_WEIGHT * plan[:, :2].sum()
            + TERMINAL_WEIGHT * abs(plan[-1, 2] - window.capacity / 2)
            + rs.cut_dispatch.EXPECTED_LOSS_WEIGHT * energy_loss.mean())
    return base, empirical_tail(energy_loss), empirical_tail(peak_loss)


def physical_row(case, charge, discharge, initial, after, capacity, reset, status, latency, cert,
                 horizon_energy=np.nan, horizon_peak=np.nan, gap=np.nan, *, initial_s=0.,
                 retry_s=0., retried=False, initial_gap=np.nan, retry_gap=np.nan, initial_certified=False,
                 objective_upper=np.nan, objective_lower=np.nan):
    grid = case.actual + charge - discharge
    received = max(grid, 0.)
    exported = max(-grid, 0.)
    return {
        "timestamp": case.timestamp.isoformat(), "month": int(case.timestamp.month),
        "pre_dispatch_kw": case.actual, "post_dispatch_kw": grid, "charge_kw": charge, "discharge_kw": discharge,
        "soc_before_kwh": initial, "soc_after_kwh": after, "soc_after_pct": 100. * after / capacity,
        "dispatch_reset": reset, "import_kwh": DT * received, "export_kwh": DT * exported,
        "import_excess_kwh": DT * max(grid - case.threshold, 0.), "export_kw": exported,
        "simulated_bill": DT * (case.price * received - EXPORT_PRICE * exported),
        "charge_kwh": DT * charge, "discharge_kwh": DT * discharge,
        "threshold_kw": case.threshold, "solver_s": latency, "certificate": cert, "status": status,
        "scenario_fingerprint": case.path_hash, "objective_gap": gap,
        "forecast_energy_cvar_kwh": horizon_energy, "forecast_peak_cvar_kw": horizon_peak,
        "initial_solver_s": initial_s, "retry_solver_s": retry_s, "retried": retried,
        "initial_objective_gap": initial_gap, "retry_objective_gap": retry_gap,
        "initial_certified": initial_certified, "objective_upper": objective_upper,
        "objective_lower": objective_lower,
    }


def worker(task):
    kind, core, output, configs, *options = task
    seeding = options[0] if options else None
    os.sched_setaffinity(0, {core})
    rs.common.SCAN = rs.common.load_library(BUILD / "scan.so")
    rs.run_coords.TRANSFORM = rs.load_transform(BUILD / "transform.so")
    energy, peak = POLICIES[kind]
    for power, capacity in configs:
        run_begin = perf_counter()
        saved, last_stamp, state = [], None, capacity / 2.
        if seeding is not None:
            last_stamp, state = seeding[(power, capacity, kind)]
        with ExitStack() as patch_scope:
            patched = patch_parameters(patch_scope, power, energy, peak)
            patch_scope.enter_context(patch.object(rs.prefix_direct, "PrefixStagePool", rs.SafeStagePool))
            for case in CASES:
                reset = last_stamp is None or case.timestamp - last_stamp != pd.Timedelta(minutes=30)
                if reset:
                    state = capacity / 2.
                initial = state
                if case.forecasts is None:
                    row = physical_row(case, 0., 0., state, state, capacity, reset, case.context_reason, 0., False)
                else:
                    w = rs.Window.make(case.forecasts, case.dates, state, capacity=capacity, limit=case.threshold)
                    retry, retry_s = None, 0.
                    with rs.settings(rs.EXPLICIT, w.h):
                        before = perf_counter()
                        initial_result = rs.common.solve(w, budget=BUDGET, method=rs.EXPLICIT)
                        initial_s = perf_counter() - before
                        if not initial_result.tight and RETRY_BUDGET > 0.:
                            before = perf_counter()
                            retry = rs.common.solve(w, budget=RETRY_BUDGET, method=rs.EXPLICIT)
                            retry_s = perf_counter() - before
                    result = initial_result
                    if retry is not None and (retry.tight or retry.objective < initial_result.objective):
                        result = retry
                    latency = initial_s + retry_s
                    plan = result.plan
                    assert min(plan[:, :2].ravel()) >= -LP_ATOL and max(plan[:, :2].ravel()) <= power + 2e-5
                    assert np.minimum(plan[:, 0], plan[:, 1]).max() <= 1e-7
                    np.testing.assert_allclose(plan[:, 2], initial + np.cumsum(DT * (ETA * plan[:, 0]
                                                         - plan[:, 1] / ETA)), atol=LP_ATOL, rtol=0.)
                    assert plan[:, 2].min() >= .1 * capacity - 2e-5 and plan[:, 2].max() <= .9 * capacity + 2e-5
                    base, e_risk, h_risk = risk_components(w, plan)
                    np.testing.assert_allclose(base + energy * e_risk + peak * h_risk,
                                               result.objective, rtol=2e-12, atol=3e-8)
                    if not result.tight:
                        # Preserve this record for audit, solver incumbent is physically admissible.
                        status = "feasible_incumbent_gap"
                    else:
                        status = "numerically_certified"
                    charge, discharge, state = plan[0]
                    row = physical_row(case, charge, discharge, initial, state, capacity, reset, status,
                                       latency, bool(result.tight), e_risk, h_risk, result.objective - result.bound,
                                       initial_s=initial_s, retry_s=retry_s, retried=retry is not None,
                                       initial_gap=initial_result.objective - initial_result.bound,
                                       retry_gap=np.nan if retry is None else retry.objective - retry.bound,
                                       initial_certified=bool(initial_result.tight), objective_upper=result.objective,
                                       objective_lower=result.bound)
                if last_stamp is not None and case.timestamp.month != last_stamp.month and saved:
                    pd.DataFrame(saved).assign(policy=kind, power_kw=power, capacity_kwh=capacity).to_csv(
                        output / f"checkpoint_{power:g}_{capacity:g}_{kind}_{last_stamp.month}.csv", index=False)
                    print(f"{power:g}/{capacity:g} {kind} finished month {last_stamp.month}: "
                          f"{len(saved)} rows after {perf_counter()-run_begin:.1f}s", flush=True)
                saved.append(row)
                last_stamp = case.timestamp
        frame = pd.DataFrame(saved)
        frame.assign(policy=kind, power_kw=power, capacity_kwh=capacity).to_csv(
            output / f"steps_{power:g}_{capacity:g}_{kind}.csv", index=False)
        (output / f"manifest_{power:g}_{capacity:g}_{kind}.json").write_text(json.dumps(
            {"months": sorted(frame.month.unique().tolist()), "policy": kind, "rated_power_kw": power, "capacity_kwh": capacity, "weights": [energy, peak],
             "per_solve_budget_s": BUDGET, "retry_budget_s": RETRY_BUDGET, "backend": highspy.Highs().version(), "patched_constants": patched,
             "timed_worker_core": core, "elapsed_s": perf_counter() - run_begin}, indent=2) + "\n")
        print(f"{power:g}/{capacity:g} {kind} complete after {perf_counter()-run_begin:.1f}s, "
              f"{int(frame.certificate.sum())} certified of {len(frame)}", flush=True)


def run(path, limit, cores, output, budget, retry_budget, test_start=None, test_stop=None):
    global CASES, BUDGET, RETRY_BUDGET
    BUDGET, RETRY_BUDGET = budget, retry_budget
    jobs = [(kind, config) for config in CONFIGS for kind in POLICIES]
    assert len(cores) == len(set(cores)) == len(jobs)
    assert set(cores).issubset(os.sched_getaffinity(0))
    output = private_path(output)
    CASES, audit = select_cases(path, limit, test_start, test_stop)
    output.mkdir(parents=True, exist_ok=False)
    prepare_kernels(output / "build")
    (output / "holdout_provenance.json").write_text(json.dumps(
        {"selector_paths": limit, "physical_issues": len(CASES), "months": audit,
         "input_sha256": sha256(path.read_bytes()).hexdigest(),
         "raw_units": "transformer-outlet active power in kW after verification of the metering convention"}, indent=2) + "\n")
    entries = [(kind, core, output, (config,)) for (kind, config), core in zip(jobs, cores, strict=True)]
    print(f"Frozen selection: {len(CASES)} metered steps, 140-case design={limit == 140}; {audit}", flush=True)
    with ProcessPoolExecutor(max_workers=len(entries), mp_context=get_context("fork")) as pool:
        list(pool.map(worker, entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--paths", type=int, default=140)
    p.add_argument("--cores", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=BUDGET, help="initial solver budget in seconds")
    p.add_argument("--retry-budget", type=float, default=RETRY_BUDGET,
                   help="same-state retry budget in seconds; use zero to disable retries")
    add_holdout_options(p)
    a = p.parse_args()
    if a.paths < 1:
        p.error("--paths must be positive")
    if not np.isfinite([a.budget, a.retry_budget]).all() or a.budget <= 0. or a.retry_budget < 0.:
        p.error("the initial budget must be positive and the retry budget nonnegative")
    run(a.input, a.paths, a.cores, a.out, a.budget, a.retry_budget, a.test_start, a.test_stop)
