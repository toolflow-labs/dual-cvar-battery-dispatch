"""Replay both exact solvers in contiguous episodes on independently audited meters."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/method"))
import run_chain
import lagrange
from run_chain import BASELINE, CHAIN_GROUPED, CHAIN_ADAPTIVE, CHAIN_DIAGNOSTICS, coordinate, load_chain, settings
from common_panel import write_jobs
from cut_dispatch import DT, ETA, POWER, Window
from scenario_scale import physical_score
from panel import AnalogHistory, HORIZON, POWER_SCALE, SOFT_IMPORT
from strict_cossmic import load as load_meters, power as net_power
from numerical import SafeStagePool

HISTORIES = {}
SUBJECT = CHAIN_GROUPED
DAYS = 12
RELEASES = 6


def shift(window, prior):
    actions = np.r_[prior[1:, 0] - prior[1:, 1], 0.] if prior is not None else np.zeros(window.h)
    plan = np.empty((window.h, 3))
    charge, discharge, states = plan.T
    energy = window.initial
    for t, active in enumerate(actions):
        change = ETA * active if active >= 0. else active / ETA
        next_state = np.clip(energy + DT * change, .1 * window.capacity, .9 * window.capacity)
        rate = (next_state - energy) / DT
        charge[t] = max(0., rate / ETA)
        discharge[t] = max(0., -ETA * rate)
        states[t] = next_state
        energy = next_state
    return plan


def episode_rows(item):
    site, date, start_index, count, budget, first = item
    history, limit, scale = HISTORIES[site]
    methods = (BASELINE, SUBJECT)
    state = dict.fromkeys(methods, 100.)
    previous = dict.fromkeys(methods)
    out = []
    for index in range(RELEASES):
        now = start_index + index
        targets = history.local[now:now+HORIZON].tz_localize(None).to_numpy()
        observed = float(history.net.iloc[now])
        order = methods if (first + index) % 2 else methods[::-1]
        inputs = ()
        for arm in order:
            began = perf_counter()
            forecast, origins, _ = history.forecast(now, count)
            arrived = perf_counter()
            if len(inputs):
                np.testing.assert_array_equal(inputs[0], origins)
            inputs = (origins,)
            window = Window.make(forecast * scale, targets, state[arm], limit=limit * scale)
            fallback = shift(window, previous[arm])
            with settings(arm, window.h) as optimize:
                result = optimize(window, budget=budget, start=began)
            elapsed = perf_counter() - began
            accepted = result.tight and elapsed <= budget
            use = result.plan if accepted else fallback
            score = physical_score(window, result.plan)
            np.testing.assert_allclose(score, result.objective, atol=8e-8, rtol=0.)
            physical_score(window, use)
            charge, discharge, after = use[0]
            actual_grid = observed + (charge - discharge) / scale
            out.append(dict(
                site=site, episode=date, scenarios=count, offset=index, origin=str(history.local[now]),
                budget=budget, arm=arm, elapsed=elapsed, forecast_time=arrived-began, certificate=accepted,
                state_before=state[arm], state_after=after, charge=charge, discharge=discharge,
                measured_net=observed, measured_grid=actual_grid,
                realized_export_kwh=DT*max(-actual_grid, 0.),
                realized_import_excess_kwh=DT*max(actual_grid-limit, 0.),
                **{key: optimize.data[key] for key in CHAIN_DIAGNOSTICS},
            ))
            state[arm] = after
            previous[arm] = use
    return out


def ausgrid_strips():
    data = pd.read_csv(HERE / "inputs" / "ausgrid_site2.csv.gz", parse_dates=["timestamp"]).set_index("timestamp")
    keep = (data.index >= "2011-07-01") & data.include_quality_sensitivity.eq(1)
    net = data.net_kw.where(keep).loc["2011-07-01":]
    limit = float(net[data.split.eq("Calibration")].dropna().quantile(.95))
    history = AnalogHistory(net, timezone=None)
    HISTORIES["ausgrid"] = (history, limit, 1.)
    strips = []
    for month in pd.period_range("2012-07", "2013-06", freq="M"):
        choices = sorted(pd.date_range(month.start_time.normalize(), month.end_time.normalize()),
                         key=lambda date: (abs(date.day-14), date))
        for hour in (11, 17):
            for day in choices:
                start = net.index.get_loc(day + pd.Timedelta(hours=hour, minutes=30))
                if (start + RELEASES + HORIZON > len(net)
                        or not history.ready[start-4:start-4+RELEASES].all()):
                    continue
                if all(history.forecast(start+j,800) is not None for j in range(RELEASES)):
                    strips.append(("ausgrid", f"{day.date()} {hour}:30", start))
                    break
    assert len(strips) == 2 * DAYS
    return strips



def cossmic_strips():
    source = load_meters(HERE / "inputs" / "opsd_select_15min.csv.gz")
    strips = []
    for site in ("residential3", "residential6"):
        net, _, _, _ = net_power(source, site)
        history = AnalogHistory(net)
        HISTORIES[site] = (history, SOFT_IMPORT, POWER_SCALE)
        for slot in (23, 35):
            candidates = []
            for now in history.origin:
                if history.slot[now] != slot or now+RELEASES+HORIZON > len(net):
                    continue
                if not history.ready[now-4:now-4+RELEASES].all():
                    continue
                if min(len(history.eligible(now+j)) for j in range(RELEASES)) < 800:
                    continue
                if all(history.forecast(now+j,800) is not None for j in range(RELEASES)):
                    candidates.append(now)
            assert len(candidates) >= 12, (site, slot, len(candidates))
            for index in np.linspace(0,len(candidates)-1,12).round().astype(int):
                now = candidates[index]
                strips.append((site, str(history.local[now]), now))
    return strips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--transform", required=True, type=Path)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", required=True, nargs="+", type=int)
    parser.add_argument("--dataset", choices=("ausgrid", "cossmic"), default="ausgrid")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--paths", type=int, nargs="+", default=(400, 800))
    args = parser.parse_args()
    global SUBJECT
    SUBJECT = CHAIN_ADAPTIVE if args.adaptive else CHAIN_GROUPED
    coordinate.TRANSFORM = coordinate.load_transform(args.transform)
    coordinate.common.SCAN = coordinate.common.load_library(args.library)
    run_chain.CHAIN_KERNEL = load_chain(args.chain)
    lagrange.PrefixStagePool = SafeStagePool
    strips = ausgrid_strips() if args.dataset == "ausgrid" else cossmic_strips()
    jobs = [(site, date, start, count, budget, i) for i, (site, date, start) in enumerate(strips)
            for count in args.paths for budget in (.125, .25)]
    write_jobs(args.out, jobs, episode_rows, args.cpus)
    data = pd.read_csv(args.out).sort_values("offset")
    assert data[["state_before", "state_after"]].ge(20.-2e-5).all().all()
    assert data[["state_before", "state_after"]].le(180.+2e-5).all().all()
    assert data[["charge", "discharge"]].ge(-2e-5).all().all()
    assert data[["charge", "discharge"]].le(POWER+2e-5).all().all()
    assert data[["charge", "discharge"]].min(axis=1).max() <= 1e-8
    np.testing.assert_allclose(data.state_after, data.state_before + DT*(ETA*data.charge-data.discharge/ETA),
                               atol=2e-6, rtol=0.)
    episode_key = ["site", "episode", "scenarios", "budget", "arm"]
    previous = data.groupby(episode_key).state_after.shift()
    np.testing.assert_allclose(previous.dropna(), data.state_before[previous.notna()], atol=2e-6, rtol=0.)
    roll = data.groupby(episode_key).agg(total=("elapsed","sum"), certificates=("certificate","sum"),
                                        measured_export=("realized_export_kwh","sum"),
                                        measured_import_excess=("realized_import_excess_kwh","sum"))
    wide = roll.unstack("arm")
    wide[("pair_ratio", "")] = wide["total"][SUBJECT] / wide["total"][BASELINE]
    wide.to_csv(args.out.with_name(args.out.stem+"_paired.csv"))
    print(wide.groupby(["site", "scenarios", "budget"]).agg("median").round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
