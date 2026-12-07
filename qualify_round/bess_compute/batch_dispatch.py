"""Persistent full extensive and separated risk models for same-forecast state batches.

Both keep the previous feasible plan and simplex basis. Time for building each
solver is part of the first served job. All asset requests in a batch share the
same issued scenario paths, grid tariff and capacity, and vary only initial SOC.
"""

from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np
import pandas as pd

from cut_dispatch import (
    ABS_TOL, REL_TOL, NUM_TOL, ETA, PREVIOUS, Window, Result, canonical_plan, elapsed_run, extensive,
    highs_model, incumbent, valid_lower, verify_interval,
)
from path_dispatch import exact_losses, install_blocks, marginal_model, tail_ids


class StateBatch:
    def __init__(self, window, compact):
        self.window = window
        self.compact = compact
        self.basis = None
        self.promoted = np.empty(0, dtype=np.int32)
        self.warm = None
        self.solver = highs_model()
        self.solver.setOptionValue('solver', 'simplex')
        self.solver.setOptionValue('simplex_strategy', 1)
        if compact:
            lp, self.vare, self.varp, self.net, self.mass = marginal_model(window, strong=True)
            self.existing = np.zeros(len(self.net), dtype=bool)
        else:
            lp = extensive(window, integral=False)
        if self.solver.passModel(lp) != highspy.HighsStatus.kOk:
            raise RuntimeError("Failed to pass persistent model")

    def dispatch(self, initial, budget, start=None):
        if start is None:
            start = perf_counter()
        window = replace(self.window, initial=initial)
        solver = self.solver
        solver.changeRowBounds(0, initial, initial)
        if len(self.promoted):
            count = len(self.promoted)
            solver.changeColsIntegrality(count, self.promoted,
                                         np.full(count, int(highspy.HighsVarType.kContinuous), dtype=np.uint8))
        solver.setOptionValue('solver', 'simplex')
        solver.setOptionValue('presolve', 'off' if self.basis is not None else 'on')
        if self.basis is not None and self.basis.valid and len(self.basis.row_status) == solver.getNumRow():
            solver.setBasis(self.basis)
        self.promoted = np.empty(0, dtype=np.int32)
        best = canonical_plan(window, self.warm)
        upper = window.base_cost(best)
        if self.compact and not self.existing.any():
            e, p = exact_losses(window, self.net, window.encode(best))
            active = np.union1d(tail_ids(e, self.mass), tail_ids(p, self.mass))
            install_blocks(solver, window, self.net, self.mass, active, self.vare, self.varp)
            self.existing[active] = True
        elapsed = 0.
        calls = 0
        lower = -np.inf
        status = 'No solve'
        while calls < 48:
            if len(self.promoted):
                x = window.encode(best)
                solver.setSolution(len(x), np.arange(len(x), dtype=np.int32), x)
            values, info, seconds, status = elapsed_run(solver, start, budget)
            elapsed += seconds
            calls += int(seconds > 0.)
            lower = max(lower, valid_lower(info, status, bool(len(self.promoted))))
            if not len(self.promoted) and status == 'Optimal':
                self.basis = solver.getBasis()
            best, upper = incumbent(window, values, best, upper)
            if values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL:
                break
            if self.compact:
                e, p = exact_losses(window, self.net, values[: 5 * window.h])
                active = np.flatnonzero(~self.existing & ((e > values[self.vare] + 1e-7) |
                                                          (p > values[self.varp] + 1e-7)))
                if len(active):
                    install_blocks(solver, window, self.net, self.mass, active, self.vare, self.varp)
                    self.existing[active] = True
                    solver.setOptionValue('presolve', 'off' if not len(self.promoted) else 'on')
                    continue
            # Both extensive and compact versions use the same mode selection.
            x = values[:5 * window.h].reshape(window.h, 5)
            defect = x[:, 1] - np.maximum(ETA * x[:, 0], x[:, 0] / ETA)
            new = np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4
            new = np.setdiff1d(new, self.promoted).astype(np.int32)
            if not len(new):
                break
            solver.setOptionValue('presolve', 'on')
            solver.setOptionValue('solver', 'choose')
            solver.changeColsIntegrality(len(new), new,
                                         np.full(len(new), int(highspy.HighsVarType.kInteger), dtype=np.uint8))
            self.promoted = np.union1d(self.promoted, new)
        verify_interval(lower, upper)
        self.warm = best
        return Result(upper, min(lower, upper), best, perf_counter() - start, elapsed, calls,
                      solver.getNumCol(), solver.getNumRow(), status,
                      int(self.existing.sum()) if self.compact else 0, True)


def benchmark(budget, paths, count):
    with np.load(PREVIOUS / 'panel/site2.npz', allow_pickle=False) as data:
        steps = data['extra_step']
        for day in range(12):
            for extra, step in enumerate(steps):
                net = data['c4'][day, step]
                if paths == 200:
                    net = np.vstack([net, data['c4_extra'][day, extra]])
                timestamps = data['target'][day, step]
                states = np.linspace(38., 162., count)
                rng = np.random.default_rng(405 + day * 7 + int(step))
                rng.shuffle(states)
                groups = {}
                elapsed_cum = dict.fromkeys(('persistent_extensive', 'persistent_path_hull'), 0.)
                for index, state in enumerate(states):
                    order = [False, True] if (index + day + extra) % 2 else [True, False]
                    for compact in order:
                        start = perf_counter()
                        key = 'persistent_path_hull' if compact else 'persistent_extensive'
                        if compact not in groups:
                            window = Window.make(net, timestamps, state)
                            groups[compact] = StateBatch(window, compact)
                        result = groups[compact].dispatch(state, budget, start=start)
                        elapsed_cum[key] += result.elapsed
                        yield dict(day=day, step=step, job=index, deadline_s=budget, paths=paths,
                                   initial_kwh=state, method=key, cost=result.objective, lower=result.bound,
                                   certified=result.tight, elapsed_s=result.elapsed,
                                   batch_elapsed_s=elapsed_cum[key], status=result.status, calls=result.calls,
                                   cols=result.columns, rows=result.rows, paths_added=result.cuts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=float, default=1.25)
    parser.add_argument('--paths', type=int, choices=(100, 200), default=200)
    parser.add_argument('--assets', type=int, default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(benchmark(args.budget, args.paths, args.assets)):
        pd.DataFrame([row]).to_csv(args.out, index=False, mode='w' if i == 0 else 'a', header=i == 0)
        if i % (2 * args.assets) == 0:
            print('batch', i // (2 * args.assets), flush=True)
