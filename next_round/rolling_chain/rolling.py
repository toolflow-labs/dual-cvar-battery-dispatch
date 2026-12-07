"""Causal history reuse and probe transport for rolling exact battery dispatch."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
from pathlib import Path
import argparse
import sys
from time import perf_counter

import highspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "baseline_round/risk_redesign"), str(ROOT / "baseline_round/marginal"),
                str(ROOT / "baseline_round"), str(ROOT / "deadline_round/strengthened")]

from common_panel import replay
from cut_dispatch import (
    ABS_TOL, CVAR_WEIGHT, DT, ETA, NUM_TOL, PEAK_WEIGHT, REL_TOL, Result, SparseRows, Window,
    elapsed_run, highs_model, incumbent, valid_lower, verify_interval,
)
from paired_soc import add_soc_bounds
from prefix_direct import PrefixStagePool, stage_model
from scenario_scale import CAPACITY, HORIZON, INITIAL, LIMIT, LOOKBACK, SCALE, physical_score
from structured_cvar import TailEnvelope


class History:
    """Immutable historical windows with optional lazy exact-identity cache."""

    def __init__(self, series, policy):
        self.series = series
        self.policy = policy
        values = series.to_numpy(copy=True)
        values[values == 0.] = 0.
        self.windows = np.lib.stride_tricks.sliding_window_view(values, LOOKBACK + HORIZON)
        starts = np.arange(LOOKBACK, len(series) - HORIZON + 1)
        complete = np.isfinite(self.windows).all(axis=1)
        past = starts[complete]
        self.eligible = [past[np.abs((past % 48) - slot) <= 2] for slot in range(48)]
        self.weekend = series.index.dayofweek.to_numpy() >= 5
        self.cache = {} if policy == "memo" else None

    def issue(self, date, slot, count):
        stamp = pd.Timestamp(date) + pd.Timedelta(minutes=30 * slot)
        now = self.series.index.get_loc(stamp)
        current = self.windows[now - LOOKBACK, :LOOKBACK]
        assert np.isfinite(current).all()
        eligible = self.eligible[slot]
        past = eligible[:np.searchsorted(eligible, now - HORIZON, side="right")]
        histories = self.windows[past - LOOKBACK, :LOOKBACK]
        scale = max(.2, np.quantile(np.abs(histories), .75))
        distance = (np.abs(histories - current) @ np.array([.15, .20, .25, .40]) / scale
                    + .07 * (self.weekend[past] != self.weekend[now]))
        ranked = past[np.argsort(distance, kind="stable")]
        if self.policy == "full":
            _, first = np.unique(self.windows[ranked - LOOKBACK, LOOKBACK:], axis=0, return_index=True)
            ids = ranked[np.sort(first)[:count]]
        else:
            seen = set()
            selected = []
            for origin in ranked:
                identity = self.cache.get(origin) if self.cache is not None else None
                if identity is None:
                    identity = self.windows[origin - LOOKBACK, LOOKBACK:].tobytes()
                    if self.cache is not None:
                        self.cache[origin] = identity
                if identity not in seen:
                    seen.add(identity)
                    selected.append(origin)
                    if len(selected) == count:
                        break
            ids = np.asarray(selected)
        assert len(ids) == count and (ids + HORIZON <= now).all()
        targets = self.series.index[now:now + HORIZON].to_numpy()
        return self.windows[ids - LOOKBACK, LOOKBACK:] * SCALE, targets, ids, now


def shift_plan(window, previous):
    """Shift feasible actions and project only what the measured state invalidates."""
    if previous is None:
        return window.idle()
    charge = np.r_[previous[1:, 0], 0.]
    discharge = np.r_[previous[1:, 1], 0.]
    rate = ETA * charge - discharge / ETA
    states = window.initial + DT * np.cumsum(rate)
    lower = .1 * window.capacity
    upper = .9 * window.capacity
    if states.min() >= lower - 1e-8 and states.max() <= upper + 1e-8:
        return np.column_stack((charge, discharge, states))
    corrected = np.empty((window.h, 3))
    state = window.initial
    for t, change in enumerate(rate):
        next_state = np.clip(state + DT * change, lower, upper)
        actual = (next_state - state) / DT
        corrected[t] = max(actual, 0.) / ETA, max(-actual, 0.) * ETA, next_state
        state = next_state
    return corrected


def shift_probe(window, previous, previous_mode):
    """Use old decisions solely as queries of current-data supporting planes."""
    core = np.empty((window.h, 5))
    core[:-1] = previous.reshape(window.h, 5)[1:]
    core[-1] = [0., 0., window.initial, 0., 0.]
    changed = np.flatnonzero(previous_mode[1:] != window.mode[:-1])
    rate = core[changed, 0]
    core[changed, 1] = np.where(rate >= 0., rate / ETA, ETA * rate)
    core[changed, 4] = (rate > 0.) & window.mode[changed]
    core[:, 4] = np.clip(core[:, 4], 0., 1.)
    return core.ravel()


def empirical_stage_model(window, core_model=add_soc_bounds):
    """Passing every empirical row preserves its mass even if two rows coincide."""
    model = SparseRows(core_model(window, integral=False, epigraphs=window.h))
    energy = model.variables(CVAR_WEIGHT)[0]
    peak = model.variables(PEAK_WEIGHT)[0]
    return model.build(), energy, peak, window.net, np.full(len(window.net), 1. / len(window.net))


def solve(window, budget, start, fallback, probes, previous_mode, seed_style, raw_paths, native,
          core_model=add_soc_bounds, interior=False, center_style=None):
    """Common compact-tail + prefix solver, permitting a causal warm start."""
    lp, energy, peak, net, mass = (
        empirical_stage_model(window, core_model) if raw_paths else stage_model(window)
    )
    margins = PrefixStagePool(window, lp)
    if native:
        oracle = NativeTail
        if interior == "positive":
            oracle = NativeViolationOnly
        elif interior:
            oracle = NativeInteriorReplacement
        risk = oracle(window, net, mass, [energy, peak], lp.num_col_, KERNEL_SCAN, FUSED_SCAN)
    else:
        risk = TailEnvelope(window, net, mass, [energy, peak], lp.num_col_)
    solver = highs_model()
    solver.setOptionValue("solver", "simplex")
    solver.setOptionValue("simplex_strategy", 1)
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to load the common exact master")

    idle = window.idle()
    best = fallback
    upper = window.base_cost(best)
    if np.any(fallback[:, :2]):
        idle_upper = window.base_cost(idle)
        if idle_upper < upper:
            best, upper = idle, idle_upper
    lower = -np.inf
    calls = 0
    cuts = 0
    spent = 0.
    promoted = np.empty(0, dtype=np.int32)
    status = "No solve"
    future_probes = []
    zeros = np.zeros(solver.getNumCol() - 5 * window.h)
    current_shift = window.encode(fallback)
    seeds = [window.encode(idle)]
    if seed_style in ("shift", "probe") and np.any(fallback[:, :2]):
        seeds.append(current_shift)
    if seed_style == "shift_only":
        seeds = [current_shift]
    if seed_style == "probe":
        seeds.extend(shift_probe(window, probe, previous_mode) for probe in probes)
    for core in seeds:
        seed = np.r_[core, zeros]
        margins.separate(solver, seed)
        cuts += risk.separate(solver, seed, promote=False)
    initial_cuts = solver.getNumRow() - lp.num_row_
    if center_style == "relaxed" and probes:
        risk.reference = shift_probe(window, probes[0], previous_mode)
    if center_style == "incumbent" and np.any(fallback[:, :2]):
        risk.reference = current_shift.copy()

    while perf_counter() - start < budget:
        if len(promoted):
            warm = window.encode(best)
            solver.setSolution(len(warm), np.arange(len(warm), dtype=np.int32), warm)
        values, info, seconds, status = elapsed_run(solver, start, budget)
        calls += int(seconds > 0)
        spent += seconds
        lower = max(lower, valid_lower(info, status, bool(len(promoted))))
        if native:
            best, upper = feasible_incumbent(risk, window, values, best, upper)
        else:
            best, upper = incumbent(window, values, best, upper)
        if values is not None and perf_counter() - start < budget:
            future_probes.append(values[:5 * window.h].copy())
        if (values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                or perf_counter() - start >= budget):
            break
        added = risk.separate(solver, values)
        cuts += added
        if margins.separate(solver, values) or added:
            solver.setOptionValue("presolve", "on" if len(promoted) else "off")
            continue
        points = values[:5 * window.h].reshape(window.h, 5)
        defect = points[:, 1] - np.maximum(ETA * points[:, 0], points[:, 0] / ETA)
        violated = np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4
        modes = np.setdiff1d(violated, promoted).astype(np.int32)
        if not len(modes):
            break
        solver.setOptionValue("presolve", "on")
        solver.setOptionValue("solver", "choose")
        solver.changeColsIntegrality(
            len(modes), modes, np.full(len(modes), int(highspy.HighsVarType.kInteger), dtype=np.uint8),
        )
        promoted = np.union1d(promoted, modes)
    verify_interval(lower, upper)
    result = Result(upper, min(lower, upper), best, perf_counter() - start, spent, calls,
                    solver.getNumCol(), solver.getNumRow(), status, cuts, True)
    # One last query plus the first genuinely different support direction.
    retained = future_probes[-1:]
    if len(future_probes) > 2 and not np.allclose(future_probes[-2], retained[0], atol=1e-8, rtol=0):
        retained.append(future_probes[-2])
    return result, retained, initial_cuts


ARMS = {
    "current": ("full", "idle", False),
    "dedup": ("early", "idle", False),
    "cache": ("memo", "idle", False),
    "shift": ("early", "shift", False),
    "shift_only": ("early", "shift_only", False),
    "probe": ("early", "probe", False),
    "combined": ("memo", "probe", False),
    "fast_input": ("memo", "idle", True),
    "fast_shift": ("memo", "shift", True),
    "fast_probe": ("memo", "probe", True),
}
NATIVE_ARMS = {
    "native_shift": "fast_shift",
    "native_probe": "fast_probe",
    "full_shift": "fast_shift",
    "full_probe": "fast_probe",
    "interior_shift": "fast_shift",
    "interior_probe": "fast_probe",
    "interior_relaxed_center": "fast_shift",
    "interior_incumbent_center": "fast_shift",
    "positive_shift": "fast_shift",
    "positive_condensed_shift": "fast_shift",
}
CENTER_ARMS = {"interior_relaxed_center": "relaxed", "interior_incumbent_center": "incumbent"}
INTERIOR_ARMS = {"interior_shift", "interior_probe", *CENTER_ARMS}
POSITIVE_ARMS = {"positive_shift", "positive_condensed_shift"}
CONDENSED_ARMS = {"full_shift", "full_probe", "positive_condensed_shift"} | INTERIOR_ARMS
PILOT_DATES = ("2016-08-01", "2016-08-22", "2016-10-24")
HELD_DATES = (
    "2016-09-01", "2016-09-19", "2016-10-06", "2016-10-20",
    "2016-11-03", "2016-11-21", "2016-12-01", "2016-12-12",
)


def run_strip(job):
    site, date, start_slot, count, budget, repeat, arms, length, closed = job
    series = replay.complete_series(site)
    initial = dict.fromkeys(arms, INITIAL)
    previous = dict.fromkeys(arms, None)
    probes = {arm: [] for arm in arms}
    modes = dict.fromkeys(arms, None)
    histories = {}
    common_initial = INITIAL
    rows = []
    for offset in range(length):
        position = (offset + repeat) % len(arms)
        slot = start_slot + offset
        results = {}
        candidates = []
        for arm_position, arm in enumerate(arms[position:] + arms[:position]):
            policy, seed_style, raw_paths = ARMS[NATIVE_ARMS.get(arm, arm)]
            start = perf_counter()
            if arm not in histories:
                histories[arm] = History(series, policy)
            paths, targets, ids, now = histories[arm].issue(date, slot, count)
            prepared = perf_counter()
            window = Window.make(paths, targets, initial[arm] if closed else common_initial,
                                 CAPACITY, LIMIT)
            fallback = shift_plan(window, previous[arm])
            result, query, seed_rows = solve(
                window, budget, start, fallback, probes[arm], modes[arm], seed_style, raw_paths,
                arm in NATIVE_ARMS, condensed_soc if arm in CONDENSED_ARMS else add_soc_bounds,
                interior="positive" if arm in POSITIVE_ARMS else arm in INTERIOR_ARMS,
                center_style=CENTER_ARMS.get(arm),
            )
            elapsed = perf_counter() - start
            tight = elapsed <= budget and result.tight
            chosen = result.plan if tight else fallback
            upper = physical_score(window, result.plan)
            fallback_upper = physical_score(window, fallback)
            np.testing.assert_allclose(result.objective, upper, atol=1e-7, rtol=2e-13)
            previous[arm] = chosen
            probes[arm] = query if elapsed <= budget else []
            modes[arm] = window.mode
            initial[arm] = chosen[0, 2]
            if candidates:
                np.testing.assert_array_equal(candidates[0], ids)
            candidates.append(ids)
            results[arm] = (result.bound, upper)
            actual = float(series.iloc[now]) * SCALE
            rows.append(dict(site=site, origin=str(targets[0]), strip=date, strip_start=start_slot,
                             offset=offset, scenarios=count, budget=budget, repeat=repeat, arm=arm,
                             arm_position=arm_position, elapsed=elapsed, forecast=prepared-start,
                             solver=result.solver_seconds, calls=result.calls, cuts=result.cuts,
                             seed_rows=seed_rows, certified=tight, lower=result.bound, upper=upper,
                             fallback_upper=fallback_upper, state_start=window.initial,
                             state_end=chosen[0, 2], executed_charge=chosen[0, 0],
                             executed_discharge=chosen[0, 1], actual_net=actual,
                             grid=actual + chosen[0, 0] - chosen[0, 1], status=result.status))
        if not closed:
            assert max(pair[0] for pair in results.values()) <= min(pair[1] for pair in results.values()) + 1e-4
            common_initial = initial[arms[0]]
    return rows


def main():
    global KERNEL_SCAN, FUSED_SCAN, NativeTail, feasible_incumbent, condensed_soc, NativeInteriorReplacement, NativeViolationOnly
    methods = tuple(ARMS) + tuple(NATIVE_ARMS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", default=[8])
    parser.add_argument("--arms", choices=methods, nargs="+", required=True)
    parser.add_argument("--paths", type=int, nargs="+", default=[800])
    parser.add_argument("--budget", type=float, nargs="+", default=[.25])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--kernel", type=Path)
    args = parser.parse_args()
    dates = PILOT_DATES if args.pilot else HELD_DATES
    slots = (17,) if args.pilot else (17, 35)
    arms = tuple(args.arms)
    assert len(set(arms)) == len(arms)
    if set(arms) & NATIVE_ARMS.keys():
        if args.kernel is None:
            parser.error("--kernel is required with a native arm")
        sys.path.insert(0, str(ROOT / "next_round/kernel"))
        from native_pipeline import FUSED_SCAN, NativeTail, feasible_incumbent, load_library
        KERNEL_SCAN = load_library(args.kernel)
    if set(arms) & CONDENSED_ARMS:
        sys.path.insert(0, str(ROOT / "next_round/new_solver"))
        from condensed_master import condensed_soc
    if set(arms) & (INTERIOR_ARMS | POSITIVE_ARMS):
        sys.path.insert(0, str(ROOT / "next_round/risk_method"))
        from interior_native import NativeInteriorReplacement, NativeViolationOnly
    jobs = [(site, date, slot, count, budget, repeat, arms, args.length, args.closed)
            for site in ("c", "f") for date in dates for slot in slots for count in args.paths
            for budget in args.budget for repeat in range(args.repeats)]
    order = np.random.default_rng(20261206).permutation(len(jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (ProcessPoolExecutor(max_workers=len(args.cpus), initializer=replay.assign_core,
                              initargs=(args.cpus,)) as pool, args.out.open("w", newline="") as out):
        writer = None
        for index, rows in enumerate(pool.map(run_strip, [jobs[i] for i in order]), 1):
            if writer is None:
                writer = DictWriter(out, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            if index % 8 == 0 or index == len(jobs):
                print(f"{args.out.stem} {index}/{len(jobs)} complete", flush=True)


if __name__ == "__main__":
    main()
