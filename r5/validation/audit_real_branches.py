#!/usr/bin/env python3
"""Check guarded conditional bounds against independent LPs at real solver snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from freeze_external import ROOT

sys.path[:0] = [str(ROOT / "r5/conditional"), str(ROOT / "r5/audit")]
import run_benchmark as bench
from verify_conditioned_chain import grouped_graph, solve_reference


def primary_misses():
    old = pd.read_csv(bench.FROZEN / "primary.csv")
    failed = old.loc[old.method.eq(bench.FIXED) & old.budget_s.eq(.25) & ~old.strict_certificate]
    keys = set(failed[["site", "origin"]].itertuples(index=False, name=None))
    return [entry for entry in bench.primary_cases() if entry[2][:2] in keys]


def compare_branches(window, risk, dual, times, native_unchanged, native_bounds, rates,
                     guard, lower, upper, *, identity):
    c = bench.cfg
    counts = np.where(window.mode, 5, 3)
    ends = np.cumsum(counts)
    y_up = np.minimum(dual[ends - 2], 0.)
    y_down = np.maximum(dual[ends - 1], 0.)
    e_max, e_min = .9 * window.capacity, .1 * window.capacity
    charge = c.DT * (window.prices + c.THROUGHPUT_WEIGHT + c.ETA * y_down)
    discharge = c.DT * (window.prices - c.THROUGHPUT_WEIGHT + y_up / c.ETA)
    state = -y_up - y_down
    shift = window.offset + (e_max * y_up + e_min * y_down).sum()
    energy, peak = risk.mixture(dual)
    tariff_scale = c.DT * (window.prices - c.EXPORT_PRICE + c.EXPECTED_LOSS_WEIGHT)
    grouped = [grouped_graph(risk.net[:, t], risk.mass, energy, peak[:, t], tariff_scale[t],
                             c.DT * c.EXPECTED_LOSS_WEIGHT, charge[t], discharge[t],
                             window.limit, c.DT, c.POWER, .5) for t in range(window.h)]
    args = (grouped, c.ETA, c.DT, window.initial, e_min, e_max, .5 * window.capacity,
            c.TERMINAL_WEIGHT, state)
    expected_raw = solve_reference(*args) + shift
    assert abs(native_unchanged + guard - expected_raw) <= 1e-6
    errors = []
    for idx, time in enumerate(times):
        for sign in (0, 1):
            exact = solve_reference(*args, branch=(int(time), sign)) + shift
            chosen = native_bounds[idx, sign]
            assert abs(chosen + guard - exact) <= 1e-6, (identity, time, sign, chosen, exact)
            assert chosen <= exact + 1e-7
            errors.append(dict(sample=identity[0], site=identity[1], origin=identity[2], period=int(time),
                               mode=("discharge" if sign == 0 else "charge"), guard=guard,
                               native_unguarded=chosen + guard, independent_lp=exact,
                               absolute_error=abs(chosen + guard - exact), a_priori_incumbent=upper,
                               a_priori_lower=lower, screened=bool(chosen > upper + 1e-4)))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    args = parser.parse_args()
    ready = ROOT / "r4/verify/repro_new_final/derived/new_trace"
    coord = bench.chain.coordinate
    coord.TRANSFORM = coord.load_transform(ready / "lib_coordinate.so")
    coord.common.SCAN = coord.common.load_library(ready / "lib_scan.so")
    bench.chain.CHAIN_KERNEL = bench.chain.load_chain(ready / "lib_chain.so")
    kernel = bench.screening.load_kernel(args.kernel)
    cases = [*bench.stress_cases(), *primary_misses()]
    rows = []
    for sample, _, (site, stamp, matrix, dates, cap) in cases:
        identity = sample, site, stamp
        begin = len(rows)
        with (patch.object(bench.cfg.BatterySolver, "__call__", bench.INSTRUMENTED),
              bench.chain.settings(bench.FIXED, matrix.shape[1]) as solver):
            solver.conditional_kernel = kernel
            solver.stage_pool = bench.cfg.PrefixStagePool
            solver.recover_conditional = True
            solver.refit_conditional = False
            solver.joint_conditional = False
            solver.recenter_tail = False
            solver.refitter = None
            solver.snapshot = lambda *params: rows.extend(compare_branches(*params, identity=identity))
            solver.conditional_arrival = None
            window = coord.Window.make(matrix, dates, bench.chain.replay.INITIAL, bench.chain.replay.CAPACITY, cap)
            result = solver(window, budget=60.)
            assert result.tight
        print(identity, f"{len(rows) - begin} sign-specific LP checks", flush=True)
    assert rows, "no real sign-split snapshots reached"
    result = pd.DataFrame(rows)
    result.to_csv(args.out, index=False)
    print(f"{len(result)} real branch checks, max {result.absolute_error.max():.3e}", flush=True)


if __name__ == "__main__":
    main()
