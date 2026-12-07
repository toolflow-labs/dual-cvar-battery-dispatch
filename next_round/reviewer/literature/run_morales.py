"""Paired timing and independent physical-cut validation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "next_round/integration"), str(ROOT / "next_round/kernel"),
                str(ROOT / "next_round/reviewer/coords")]
import cold_confirmation as cold
from morales_current import PhysicalTail, configure_selector, greedy_value, static_rows, strengthen_window, two_pass
from interior_native import NativeViolationOnly
import run_coords as coordinates
from cut_dispatch import DT, ETA, POWER, Window, highs_model

STATIC = "morales_reachable"
DYNAMIC = "morales_polyhedral"
TIGHT = "morales_polyhedral_condensed"
ARMS = (cold.CLOSEST, cold.CONDENSED_POSITIVE, STATIC, DYNAMIC, TIGHT)
EXPLICIT_DYNAMIC = "morales_polyhedral_explicit"
STATS = {}


def configure(method, horizon):
    controls = (cold.CONDENSED_POSITIVE if method in (TIGHT, cold.CONDENSED_POSITIVE) else cold.CLOSEST)
    scope = ExitStack()
    use_explicit = method in (coordinates.EXPLICIT, EXPLICIT_DYNAMIC)
    scope.enter_context(coordinates.settings(coordinates.EXPLICIT, horizon)
                        if use_explicit else cold.settings(controls))
    if method in (cold.CLOSEST, cold.CONDENSED_POSITIVE, coordinates.EXPLICIT):
        return scope
    build = cold.exact_benders.add_soc_bounds

    def make_master(window, *, integral, epigraphs=0):
        return strengthen_window(build, window, integral=integral, epigraphs=epigraphs, explicit=use_explicit)

    scope.enter_context(patch.object(cold.exact_benders, "add_soc_bounds", make_master))
    if method == STATIC:
        return scope
    routine = NativeViolationOnly.separate

    def add_physical(self, solver, values, promote=True):
        count = routine(self, solver, values, promote=promote)
        if not promote:
            return count
        if not hasattr(self, "physical_cuts"):
            self.physical_cuts = PhysicalTail(self.window)
        rows = self.physical_cuts.rows(values)
        if rows:
            STATS["physical_cuts"] += len(rows)
            STATS["rounds_with_cuts"] += 1
        STATS["separation_rounds"] += 1
        return count + PhysicalTail.install(solver, rows)

    scope.enter_context(patch.object(NativeViolationOnly, "separate", add_physical))
    return scope


def run(task):
    sample, repeat, (panel, case, budget, order) = task
    rows = []
    for k, method in enumerate(order):
        STATS.update(physical_cuts=0, rounds_with_cuts=0, separation_rounds=0)
        with configure(method, case[2].shape[1]):
            result = cold.measure(case, budget, method, strengthened=True)
        rows.append(dict(result, sample=sample, repeat=repeat, order=k, panel=panel, **STATS))
    return rows


def verify_cut(window, cut):
    """Independently maximize the cut's left side over the all-binary hull."""
    exact = cold.exact_benders.add_soc_bounds(window, integral=True)
    solver = highs_model(mip_rel_gap=1e-10)
    solver.setOptionValue("mip_abs_gap", 1e-9)
    costs = np.zeros(exact.num_col_)
    costs[cut.columns] = -cut.values
    exact.col_cost_ = costs
    exact.offset_ = 0.
    assert solver.passModel(exact) == cold.exact_benders.highspy.HighsStatus.kOk
    solver.run()
    assert solver.getModelStatus() == cold.exact_benders.highspy.HighsModelStatus.kOptimal
    return -float(solver.getInfo().objective_function_value) - cut.upper


def calibrate():
    masks = np.array(list(product([False, True], repeat=8)))
    rng = np.random.default_rng(29112026)
    max_error = 0.
    count = 0
    for _ in range(35):
        capacity = rng.uniform(1., 160.)
        initial = rng.uniform(0., capacity)
        charge = rng.uniform(.05, 80.)
        discharge = rng.uniform(.05, 80.)
        source, gains, _ = two_pass(masks, initial, capacity, charge, discharge)
        for m, value, values in zip(masks, source, gains, strict=True):
            expected = greedy_value(m, initial, capacity, charge, discharge)
            max_error = max(max_error, abs(value - expected))
            for t in np.flatnonzero(m):
                smaller = m.copy()
                smaller[t] = False
                difference = greedy_value(smaller, initial, capacity, charge, discharge) - expected
                max_error = max(max_error, abs(difference - values[t]))
                count += 1
    assert max_error <= 1e-10
    maximum = -np.inf
    independent = 0
    generated = 0
    for capacity in (60., 200.):
        for fraction in (.1001, .33, .5, .67, .8999):
            window = Window(np.full((10, 8), -15.), np.full(8, .2), fraction * capacity,
                            capacity, 80., np.ones(8, dtype=bool))
            for cut in static_rows(window, drop_duplicates=False):
                maximum = max(maximum, verify_cut(window, cut))
                independent += 1
            soc = np.full(window.h, window.initial)
            charge_energy = min(window.initial - .1 * capacity, .9 * capacity - window.initial,
                                .49 * DT * ETA * POWER)
            charge = np.full(window.h, charge_energy / (DT * ETA))
            discharge = np.full(window.h, charge_energy * ETA / DT)
            p = charge - discharge
            points = np.c_[np.zeros(window.h), p, soc, charge + discharge, np.full(window.h, .49)].ravel()
            rows = PhysicalTail(window).rows(points)
            generated += len(rows)
            for cut in rows:
                assert points[cut.columns] @ cut.values > cut.upper + 1e-7
                maximum = max(maximum, verify_cut(window, cut))
                independent += 1
    assert maximum <= 1e-6
    assert generated > 0
    return {"two_pass_gains": count, "max_gain_error": max_error,
            "binary_validity_rows": independent, "dynamic_validity_rows": generated,
            "max_cut_violation": maximum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", required=True, type=int, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--selector", type=Path)
    parser.add_argument("--coordinate-kernel", type=Path)
    parser.add_argument("--split", type=int, nargs=2, default=(0, 1))
    args = parser.parse_args()
    cold.SCAN = cold.load_library(args.library)
    if args.selector:
        configure_selector(args.selector)
    arms = ARMS
    if args.coordinate_kernel:
        coordinates.TRANSFORM = coordinates.load_transform(args.coordinate_kernel)
        arms += (coordinates.EXPLICIT, EXPLICIT_DYNAMIC)
    cold.replay.SOLVERS.update({arm: (cold.exact_benders, cold.solve) for arm in arms})
    panel, excluded = cold.evaluation_set()
    if args.audit:
        pd.DataFrame([calibrate()]).to_csv(args.out.with_name(args.out.stem + "_audit.csv"), index=False)
    if args.pilot:
        out = []
        for sample in sorted({a for a, _, _ in panel}):
            cases = [case for case in panel if case[0] == sample]
            out.extend(cases[i] for i in np.linspace(0, len(cases) - 1, 12, dtype=int))
        panel = out
    budget = [(1, .25), (2, .25), (1, 1.25)]
    start, num_parts = args.split
    if not 0 <= start < num_parts:
        parser.error("--split needs 0 <= part < number_of_parts")
    ordered = cold.phase_jobs(panel, arms, budget)
    cold.write_jobs(args.out, ordered[start::num_parts], run, args.cpus)
    cold.summarize(args.out, baseline=cold.CLOSEST)


if __name__ == "__main__":
    main()
