"""Run the R5 formulation-by-chain experiment with a causal warm incumbent.

Each strip is six half-hour issues. Matched replays share the past reference
arm's executed trajectory; closed replays keep each arm's own trajectory.
Identical scenario issuance is measured once per issue and charged to every arm.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / part) for part in (
    "r5/factorial", "next_round/reviewer/scenarios", "next_round/rolling_chain",
    "r4/numerical",
)]

import run_factorial as factorial
import closed_meter_replay as external
from audit_certificates import plan_residuals
from rolling import HELD_DATES, History, shift_plan
from common_panel import replay
from cut_dispatch import DT, Window
from panel import AnalogHistory
from scenario_scale import SCALE, physical_score
from strict_cossmic import power as strict_household_power


@dataclass(frozen=True)
class Strip:
    dataset: str
    site: str
    episode: str
    issue: int
    ordinal: int


HOMES: dict = {}
RELEASES = 6


def fresh_strips():
    directory = ROOT / "r5/validation/fixtures"
    source = pd.read_csv(directory / "opsd_2020-04-15_residential4_15min.csv.gz",
                         float_precision="round_trip")
    source.utc_timestamp = pd.to_datetime(source.utc_timestamp, utc=True)
    net, *_ = strict_household_power(source, "residential4")
    analog = AnalogHistory(net)
    external.HISTORIES["residential4"] = (analog, external.SOFT_IMPORT, external.POWER_SCALE)
    manifest = pd.read_csv(directory / "cossmic4_windows.csv")
    selected = []
    for row in manifest[manifest.paths.eq(800)].itertuples(index=False):
        now = net.index.get_loc(pd.Timestamp(row.origin))
        if not np.isfinite(net.iloc[now:now + RELEASES]).all():
            continue
        if all(analog.forecast(now + j, 800) is not None for j in range(RELEASES)):
            selected.append(("residential4", row.origin_local, now))
    assert selected
    return selected


def strips(datasets):
    selected = []
    if "umass" in datasets:
        for site in ("c", "f"):
            HOMES[site] = replay.complete_series(site)
            for date in HELD_DATES:
                for slot in (17, 35):
                    selected.append(("umass", site, date, slot))
    if "cossmic" in datasets:
        selected.extend(("cossmic", *item) for item in external.cossmic_strips())
    if "ausgrid" in datasets:
        selected.extend(("ausgrid", *item) for item in external.ausgrid_strips())
    if "cossmic4" in datasets:
        selected.extend(("cossmic4", *item) for item in fresh_strips())
    return [Strip(*item, i) for i, item in enumerate(selected)]


def issue_input(strip, offset, paths, history):
    if strip.dataset == "umass":
        matrix, timestamps, origins, now = history.issue(strip.episode, strip.issue + offset, paths)
        return matrix, timestamps, origins, now, replay.LIMIT, SCALE, float(HOMES[strip.site].iloc[now])
    analog, limit, scale = external.HISTORIES[strip.site]
    now = strip.issue + offset
    matrix, origins, _ = analog.forecast(now, paths)
    timestamps = analog.local[now:now + external.HORIZON].tz_localize(None).to_numpy()
    return matrix * scale, timestamps, origins, now, limit * scale, scale, float(analog.net.iloc[now])


def verify_plan(window, plan):
    checks = plan_residuals(plan, window.initial, window.capacity)
    assert checks["energy_balance_residual_kwh"] <= 2e-6, checks
    assert checks["simultaneous_power_kw"] <= 1e-7, checks
    assert max(checks["power_upper_violation_kw"], checks["power_lower_violation_kw"],
               checks["soc_bound_violation_kwh"]) <= 2e-5, checks
    return float(physical_score(window, plan))


def episode_rows(job):
    strip, count, budget, repeat, policy, arms = job
    history = History(HOMES[strip.site], "memo") if strip.dataset == "umass" else None
    prior_plan = dict.fromkeys(arms)
    initial = dict.fromkeys(arms, replay.INITIAL)
    ref_arm = arms[0]
    rows = []

    for offset in range(RELEASES):
        before_forecast = perf_counter()
        matrix, stamps, origins, now, limit, scale, observed = issue_input(strip, offset, count, history)
        issuance_s = perf_counter() - before_forecast
        assert matrix.shape == (count, len(stamps)) and np.max(origins) + len(stamps) <= now
        assert np.isfinite(observed)
        digest = sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
        order_pos = (strip.ordinal + offset + repeat) % len(arms)
        order = arms[order_pos:] + arms[:order_pos]
        if repeat % 2 == 0:
            order = order[::-1]
        next_plan = {}
        next_state = {}
        bounds = []

        for position, arm in enumerate(order):
            baseline = ref_arm if policy == "matched" else arm
            start = perf_counter() - issuance_s
            window = Window.make(matrix, stamps, initial[baseline], replay.CAPACITY, limit)
            fallback = shift_plan(window, prior_plan[baseline])
            warm = None if prior_plan[baseline] is None else fallback
            result, diag = factorial.solve(window, budget, arm=arm, warm_plan=warm, start=start)
            elapsed = perf_counter() - start
            certified = bool(result.tight and elapsed <= budget)
            executed = result.plan if certified else fallback

            final_upper = verify_plan(window, result.plan)
            fallback_upper = verify_plan(window, fallback)
            np.testing.assert_allclose(result.objective, final_upper, atol=1e-7, rtol=2e-13)
            end_bound = float(result.bound)
            assert end_bound <= final_upper + 1e-4
            # The service accepts a publication at return; misses use a fully
            # scored warm fallback. Internal saved cutoffs are recorded separately.
            publication_upper = final_upper if certified else fallback_upper
            cutoff_upper = diag.get("cutoff_upper", publication_upper)
            cutoff_lower = diag.get("cutoff_lower", end_bound if elapsed <= budget else -np.inf)
            assert cutoff_lower <= cutoff_upper + 1e-4
            bounds.append((end_bound, final_upper, cutoff_lower, cutoff_upper))

            charge, discharge, after = map(float, executed[0])
            assert abs(after - (window.initial + DT * (.95 * charge - discharge / .95))) <= 2e-6
            actual_grid = observed + (charge - discharge) / scale
            next_plan[arm] = executed.copy()
            next_state[arm] = after
            rows.append(dict(
                dataset=strip.dataset, site=strip.site, episode=strip.episode,
                strip_start=strip.issue, offset=offset, origin=str(stamps[0]), policy=policy,
                paths=count, budget_s=budget, repeat=repeat, arm=arm, arm_position=position,
                path_sha256=digest, scenario_issuance_s=issuance_s, elapsed_s=elapsed,
                calls=result.calls, solver_s=result.solver_seconds, certified=certified,
                returned_by_deadline=elapsed <= budget, cutoff_upper=cutoff_upper,
                cutoff_lower=cutoff_lower, end_upper=final_upper, end_lower=end_bound,
                publication_upper=publication_upper, fallback_upper=fallback_upper,
                state_before=window.initial, state_after=after, charge=charge, discharge=discharge,
                first_action_kw=(charge - discharge) / scale, measured_grid_kw=actual_grid,
                measured_export_kwh=DT * max(0., -actual_grid),
                measured_import_excess_kwh=DT * max(0., actual_grid - limit / scale),
            ))

        if policy == "matched":
            for lower_idx, upper_idx in ((0, 1), (2, 3)):
                assert max(x[lower_idx] for x in bounds) <= min(x[upper_idx] for x in bounds) + 1e-4
        prior_plan = next_plan
        initial = next_state
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=("umass", "cossmic", "ausgrid", "cossmic4"),
                        nargs="+", required=True)
    parser.add_argument("--paths", type=int, nargs="+", default=(400, 800))
    parser.add_argument("--budgets", type=float, nargs="+", default=(.125, .25))
    parser.add_argument("--policies", choices=("matched", "closed"), nargs="+", default=("matched", "closed"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cpus", type=int, nargs="+", default=(1, 2))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(set(args.cpus)) != len(args.cpus) or not set(args.cpus).issubset(os.sched_getaffinity(0)):
        parser.error("Choose distinct available cores")
    factorial.setup()
    cases = strips(args.datasets)
    if args.smoke:
        cases = list({strip.dataset: strip for strip in cases}.values())
    jobs = [(strip, count, budget, rep, policy, tuple(factorial.ARMS))
            for strip in cases for count in args.paths for budget in args.budgets
            for rep in range(1, args.repeats + 1) for policy in args.policies]
    order = np.random.default_rng(20261206).permutation(len(jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (ProcessPoolExecutor(max_workers=len(args.cpus), initializer=replay.assign_core,
                              initargs=(args.cpus,)) as pool,
          args.out.open("x", newline="", encoding="utf-8") as handle):
        writer = None
        for i, rows in enumerate(pool.map(episode_rows, [jobs[index] for index in order]), 1):
            if writer is None:
                writer = DictWriter(handle, fieldnames=tuple(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            if i % 16 == 0 or i == len(jobs):
                print(f"{args.out.stem}: {i}/{len(jobs)} complete episodes", flush=True)


if __name__ == "__main__":
    main()
