"""Frozen-bank field reproduction using the existing R7 warm driver.

The input is the locally audited Shanghai-time half-hour series. Do not use
this runner on the original spreadsheets without their audited date linkage.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "r7/edits/results/warm_strong"))
import replay as comparison

import numpy as np
import pandas as pd
from panel import AnalogHistory, HORIZON, LOOKBACK
from battery_power import configure_power, verify_power_guards
from restricted_io import ZONE, month_start, private_path, read_series

SLOTS = ("08:30", "17:30")
SITE = "field"
rolling = comparison.existing.rolling
COMPACT = comparison.existing.factorial.EXPLICIT
ARMS = (*comparison.ARMS, COMPACT)
BASE_FACTORIAL_SOLVE = comparison.existing.factorial.solve
BASE_COMPARISON_SOLVE = comparison.solve


class FrozenHistory(AnalogHistory):
    def __init__(self, net, limit_index):
        super().__init__(net, timezone=ZONE)
        self.limit_index = limit_index

    def eligible(self, now):
        past = super().eligible(now)
        return past[past + HORIZON <= self.limit_index]


def preselect(net, history, paths, n, test_start, test_stop):
    eligible = {}
    available = []
    first = net.index.searchsorted(test_start)
    limit = net.index.searchsorted(test_stop) - HORIZON - rolling.RELEASES + 2
    for now in range(first, limit):
        stamp = net.index[now]
        slot = stamp.strftime("%H:%M")
        if slot not in SLOTS or not np.isfinite(net.iloc[now:now + rolling.RELEASES]).all():
            continue
        counts = [history.forecast(now + offset, 1) for offset in range(rolling.RELEASES)]
        if any(scenario is None for scenario in counts):
            continue
        minimum = min(scenario[2] for scenario in counts)
        available.append(minimum)
        if minimum >= paths:
            eligible.setdefault(stamp.normalize(), {})[slot] = now
    complete = [day for day, slots in sorted(eligible.items()) if set(slots) == set(SLOTS)]
    if not complete:
        raise ValueError(f"No complete eligible dates for {paths} paths")
    if n is None:
        chosen = complete
    elif len(complete) < n:
        raise ValueError(f"Only {len(complete)} complete eligible dates for {paths} paths")
    else:
        positions = np.linspace(0, len(complete) - 1, n).round().astype(int)
        chosen = [complete[i] for i in positions]
    issues = [eligible[day][slot] for day in chosen for slot in SLOTS]
    return issues, len(complete), (min(available), max(available))


def provenance(history, issues, paths, fit_stop):
    rows = []
    for now in issues:
        for issue in range(now, now + rolling.RELEASES):
            matrix, past, eligible = history.forecast(issue, paths)
            latest = history.net.index[past.max() + HORIZON - 1]
            earliest = history.net.index[past.min() - LOOKBACK]
            assert earliest >= history.net.index[0] and latest < fit_stop
            assert latest < history.net.index[issue]
            origin_days, counts = np.unique(history.net.index[past].normalize(), return_counts=True)
            rows.append(dict(
                episode=history.net.index[now].isoformat(),
                origin=str(history.local[issue].tz_localize(None)), offset=issue - now,
                eligible=eligible, latest_path_sample=latest.isoformat(), earliest_input=earliest.isoformat(),
                source_days=len(origin_days), source_day_kish_ess=float(paths ** 2 / (counts @ counts)),
                possible_export_periods=int(np.any(matrix < 0., axis=0).sum()),
                scenario_export_fraction=float(np.mean(matrix < 0.)),
                path_sha256=sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest(),
                origin_sha256=sha256(history.net.index[past].asi8.tobytes()).hexdigest(),
                actual_net_kw=float(history.net.iloc[issue]),
            ))
    return pd.DataFrame(rows)


def solve_extended(window, budget, *, arm, warm_plan, start):
    if arm != COMPACT:
        return BASE_COMPARISON_SOLVE(window, budget, arm=arm, warm_plan=warm_plan, start=start)
    result, info = BASE_FACTORIAL_SOLVE(window, budget, arm=arm, warm_plan=warm_plan,
                                       start=start, guarded=True)
    existing = comparison.existing
    existing.DIAGNOSTICS.append(dict(
        arm=arm, warm_seed=warm_plan is not None,
        conditional_lower_arrival_s=np.nan, conditional_lower=np.nan,
        **{key: info.get(key, 0.) for key in existing.EXTRA_FIELDS}))
    return result, info


def validate(raw, ledger, budget, power, capacity):
    keys = ["repeat", "episode", "offset"]
    assert not raw.duplicated(keys + ["arm"]).any()
    grouped = raw.groupby(keys)
    assert grouped.arm.nunique().eq(len(ARMS)).all()
    for field in ("path_sha256", "state_before", "fallback_upper", "scenario_issuance_s", "core"):
        assert grouped[field].nunique().eq(1).all(), field
    for part in ("cutoff", "end"):
        assert (grouped[part + "_lower"].max() <= grouped[part + "_upper"].min() + 1e-4).all()
    actual_paths = raw.merge(ledger, on=["episode", "offset", "path_sha256"], validate="many_to_one")
    assert len(actual_paths) == len(raw)
    assert raw.loc[raw.offset.eq(0), "state_before"].eq(capacity / 2.).all()
    current = raw.state_before + .5 * (.95 * raw.charge - raw.discharge / .95)
    np.testing.assert_allclose(raw.state_after, current, rtol=0, atol=2e-6)
    assert raw.state_after.between(.1 * capacity - 2e-5, .9 * capacity + 2e-5).all()
    assert raw[["charge", "discharge"]].max().max() <= power + 2e-5
    fixed = raw[raw.arm.eq(comparison.FIXED)].sort_values(keys)
    previous = fixed.groupby(["repeat", "episode"]).state_after.shift().dropna()
    np.testing.assert_allclose(fixed.loc[previous.index, "state_before"], previous, rtol=0, atol=2e-6)
    limit = np.maximum(.002, 1e-4 * raw.end_upper.abs()) + 3e-6
    certificate = raw.elapsed_s.le(budget) & (raw.end_upper - raw.end_lower).le(limit + 2e-8)
    assert certificate.eq(raw.certified).all()


def date_cluster_interval(dates, delta):
    run = pd.DataFrame({"date": dates, "delta": delta.to_numpy()})
    groups = run.groupby("date").delta.agg(["size", "sum"]).to_numpy()
    rng = np.random.default_rng(20261206)
    selection = rng.integers(0, len(groups), (5000, len(groups)))
    totals = groups[selection].sum(axis=1)
    return np.quantile(100. * totals[:, 1] / totals[:, 0], [.025, .975])


def reports(raw, output):
    summary = raw.groupby(["repeat", "warm_seed", "arm"]).agg(
        issues=("certified", "size"), certificates=("certified", "sum"),
        median_wall_s=("elapsed_s", "median"), p90_wall_s=("elapsed_s", lambda x: x.quantile(.9)),
        conditional_attempts=("conditional_attempts", "sum"),
        mode_promotions=("promoted", "sum"), conditional_stops=("conditional_stopped", "sum"),
        modes_fixed=("mode_fixed", "sum"), physical_cuts=("physical_cuts", "sum"),
        refit_calls=("refit_calls", "sum"),
    ).reset_index()
    summary.to_csv(output / "arm_counts.csv", index=False)
    contrasts = [(comparison.PROPOSED, arm) for arm in ARMS if arm != comparison.PROPOSED]
    contrasts.append((comparison.FIXED, COMPACT))
    rows = []
    for (repeat, warm_seed), block in raw.groupby(["repeat", "warm_seed"]):
        cases = ["episode", "offset", "origin"]
        timely = block.pivot(index=cases, columns="arm", values="certified")
        times = block.pivot(index=cases, columns="arm", values="elapsed_s")
        dates = timely.index.get_level_values("origin").str[:10]
        controls = [arm for arm in ARMS if arm != comparison.PROPOSED]
        union = timely[controls].any(axis=1)
        print(f"Repeat {repeat} warm={warm_seed}: any control {union.sum()} / {len(timely)}", flush=True)
        for candidate, control in contrasts:
            shared = timely[control] & timely[candidate]
            delta = timely[candidate].astype(int) - timely[control].astype(int)
            low, high = date_cluster_interval(dates, delta)
            rows.append(dict(
                repeat=repeat, warm_seed=warm_seed, candidate=candidate, control=control,
                issued=len(timely), control_certificates=int(timely[control].sum()),
                candidate_certificates=int(timely[candidate].sum()), newly_timely=int(delta.gt(0).sum()),
                newly_late=int(delta.lt(0).sum()), common_timely=int(shared.sum()),
                median_common_ratio=float((times.loc[shared, candidate] / times.loc[shared, control]).median()),
                median_all_ratio=float((times[candidate] / times[control]).median()),
                coverage_difference_pp=100 * delta.mean(), date_bootstrap_low_pp=low, date_bootstrap_high_pp=high,
            ))
    paired = pd.DataFrame(rows)
    paired.to_csv(output / "paired.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(paired.round(5).to_string(index=False), flush=True)


def run(args):
    assert len(set(args.cores)) == len(args.cores) and set(args.cores).issubset(os.sched_getaffinity(0))
    args.input, args.out = private_path(args.input), private_path(args.out)
    net = read_series(args.input)
    test_start = month_start(args.test_month)
    test_stop = test_start + pd.offsets.MonthBegin()
    if test_start not in net.index or test_start <= net.index[0]:
        raise ValueError("The selected test month must follow the initial training bank")
    fit_stop = test_start
    pool_end = net.index.get_loc(fit_stop)
    bank = net.iloc[:pool_end]
    reference = float(bank.quantile(.95))
    assert reference > 0.
    history = FrozenHistory(net, pool_end)
    issues, available_dates, path_extremes = preselect(net, history, args.paths, args.dates, test_start, test_stop)
    ledger = provenance(history, issues, args.paths, fit_stop)
    strips = [rolling.Strip("field", SITE, net.index[now].isoformat(), now, index)
              for index, now in enumerate(issues)]
    jobs = [(strip, args.paths, args.budget, rep, "matched", ARMS)
            for strip in strips for rep in range(1, args.repeats + 1)]
    order = np.random.default_rng(20261206).permutation(len(jobs))

    args.out.mkdir(parents=True, exist_ok=False)
    ledger.to_csv(args.out / "scenario_audit.csv", index=False)
    configure_power(args.power)
    kernel = comparison.existing.driver_setup(args.out / "build")
    bindings = configure_power(args.power)
    power_audit = verify_power_guards(args.power, args.capacity, comparison.existing, bindings)
    (args.out / "power_audit.json").write_text(json.dumps(power_audit, indent=2) + "\n")
    rolling.external.HISTORIES[SITE] = (history, reference, 1.)
    began = perf_counter()
    rows = []
    with (patch.multiple(rolling.replay, INITIAL=args.capacity / 2, CAPACITY=args.capacity),
          patch.object(comparison, "solve", solve_extended),
          ProcessPoolExecutor(max_workers=len(args.cores), mp_context=get_context("fork"),
                              initializer=rolling.replay.assign_core, initargs=(args.cores,)) as executor):
        for i, group in enumerate(executor.map(comparison.measures, [jobs[j] for j in order]), 1):
            rows.extend(group)
            if i % 4 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} episodes", flush=True)
    raw = pd.DataFrame(rows)
    validate(raw, ledger, args.budget, args.power, args.capacity)
    assert len(raw) == len(jobs) * 6 * len(ARMS)
    raw.to_csv(args.out / "matched_arms.csv", index=False)
    reports(raw, args.out)
    metadata = dict(input_series_sha256=sha256(args.input.read_bytes()).hexdigest(),
                    script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    conditional_kernel_sha256=sha256(kernel.read_bytes()).hexdigest(),
                    scale=1., units="outlet active power in kW with verified meter scaling",
                    source_bank_start=net.index[0].isoformat(), source_bank_stop_exclusive=fit_stop.isoformat(),
                    test_month=test_start.strftime("%Y-%m") + " Asia/Shanghai", training_finite_samples=int(bank.notna().sum()),
                    soft_import_quantile=.95, soft_import_reference_kw=reference,
                    eligible_dates_by_both_slots=available_dates, paths=args.paths,
                    inter_episode_path_pool_min_max=path_extremes, horizon_steps=HORIZON, lookback=LOOKBACK,
                    episode_starts=[strip.episode for strip in strips], episodes=len(strips),
                    issues_per_episode=6, arms=ARMS, repetitions=args.repeats,
                    budget_s=args.budget, cores=args.cores, rated_battery_kw=args.power, nameplate_battery_kwh=args.capacity,
                    initial_soc=.5, soc_bounds=[.1, .9], efficiency=.95,
                    tariffs="R7 modeled tariff (17–21h: 1.5; other: 1.0; export: 0.2), not measured tariff",
                    solver=comparison.existing.factorial.highspy.Highs().version(),
                    cpu=next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                             if line.startswith("model name")), numpy=np.__version__, pandas=pd.__version__,
                    elapsed_wall_s=perf_counter() - began)
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--paths", type=int, choices=[140, 400], default=140)
    parser.add_argument("--dates", type=int, help="if unset, use all paired eligible dates")
    parser.add_argument("--test-month", required=True, help="Held-out month in YYYY-MM format")
    parser.add_argument("--repeats", type=int, choices=[1, 2], default=1)
    parser.add_argument("--budget", type=float, default=.25)
    parser.add_argument("--power", type=float, choices=[50.], default=50.)
    parser.add_argument("--capacity", type=float, choices=[100.], default=100.)
    args = parser.parse_args()
    if (args.dates is not None and args.dates < 1) or not np.isfinite(args.budget) or args.budget <= 0:
        parser.error("--dates and --budget must be positive")
    run(args)
