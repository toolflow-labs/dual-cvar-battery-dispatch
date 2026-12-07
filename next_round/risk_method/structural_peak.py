"""Exact schedule-independent screening of all empirical peak-CVaR paths."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import conditioned_tail as experiment
from structured_cvar import (
    CUT_TOL, ETA, LOSS, PEAK_STEPS, PEAK_WEIGHT, POWER, TAIL_MASS,
    TailEnvelope, exact_benders, path_losses, weighted_tail,
)


def peak_candidates(paths, mass):
    """Take enough path mass in the low-net-load tail at each leading period."""
    order = np.argsort(paths[:, :PEAK_STEPS], axis=0, kind='stable')
    cumulative = np.cumsum(mass[order], axis=0)
    # Include the path crossing the exact mass threshold. Roundoff can only
    # make this conservative because the tolerance is on the generous side.
    count = np.minimum(len(paths), 1 + (cumulative < TAIL_MASS + 1e-14).sum(axis=0))
    return np.unique(order[np.arange(len(paths))[:, None] < count])


class ScreenedExtensivePeak(TailEnvelope):
    """Solve the screened peak polyhedron explicitly and separate energy risk."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.peak_paths = peak_candidates(paths, mass)
        self.tail = first_tail + np.arange(len(self.peak_paths))
        self.column_cost = PEAK_WEIGHT * mass[self.peak_paths] / TAIL_MASS
        self.loaded = False

    def peak_rows(self):
        net = self.net[self.peak_paths, :PEAK_STEPS]
        ids, periods = np.nonzero(net < POWER)
        modes = self.window.mode[periods]
        rows = []
        for path, time, has_mode in zip(ids, periods, modes, strict=True):
            threshold = self.eta[1]
            auxiliary = self.tail[path]
            base = 5 * time
            load = net[path, time]
            rows.append((np.array([threshold, auxiliary, base + has_mode]),
                         np.array([1., 1., 1. if has_mode else ETA]), -load))
            if has_mode:
                rows.append((np.array([threshold, auxiliary, base, base + 1, base + 4]),
                             np.array([1., 1., ETA / LOSS, -ETA**2 / LOSS, -load]), -load))
        return rows

    def separate(self, solver, values, *, promote=True):
        data = path_losses(self.window, self.net, values)
        selected, weights, _ = weighted_tail(data[0][0], self.mass)
        candidates = [] if self.loaded else self.peak_rows()
        self.loaded = True
        if data[0][0, selected] @ weights - values[self.eta[0]] > CUT_TOL:
            candidates.append(self.supporting_row(0, 0, selected, weights, values, data))
        return self.install(solver, candidates)


class ScreenedCompactPeak(TailEnvelope):
    """Use the exact screen without changing the compact two-cut master."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.peak_paths = peak_candidates(paths, mass)

    def evaluate(self, values):
        data = path_losses(self.window, self.net, values)
        energy = weighted_tail(data[0][0], self.mass)
        ids, weights, cutoff = weighted_tail(data[0][1, self.peak_paths], self.mass[self.peak_paths])
        return data, (energy, (self.peak_paths[ids], weights, cutoff))


ARMS = {
    'compact_prefix': TailEnvelope,
    'structural_screen': ScreenedCompactPeak,
    'structural_matrix': ScreenedExtensivePeak,
}


def solve(window, *, budget, start=None, method='compact_prefix'):
    with patch.object(exact_benders, 'PathRecourse', ARMS[method]):
        return experiment.prefix_direct.solve(window, budget=budget, start=start, method='prefix_direct')


def audit(cases):
    rng = np.random.default_rng(15908)
    records = []
    for panel, (site, when, paths, targets, limit) in cases:
        window = experiment.replay.Window.make(paths, targets, 100., limit=limit)
        net, counts = np.unique(window.net, axis=0, return_counts=True)
        mass = counts / counts.sum()
        screen = peak_candidates(net, mass)
        largest_error = 0.
        for _ in range(16):
            bits = rng.uniform(0., 1., window.h) * window.mode
            charge = POWER * rng.uniform(0., 1., window.h) * bits
            discharge = POWER * rng.uniform(0., 1., window.h) * (1. - bits)
            query = np.column_stack((ETA * charge - discharge / ETA, charge - discharge,
                                     np.zeros((window.h, 2)), bits)).ravel()
            peak = path_losses(window, net, query)[0][1]
            ai, aw, _ = weighted_tail(peak, mass)
            bi, bw, _ = weighted_tail(peak[screen], mass[screen])
            difference = abs(peak[ai] @ aw - peak[screen[bi]] @ bw)
            assert difference < 5e-10, (site, when, difference)
            largest_error = max(largest_error, difference)
        records.append(dict(panel=panel, site=site, origin=when, paths=len(paths),
                            distinct_paths=len(net), screen_paths=len(screen), max_error=largest_error))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, nargs='+', default=[7])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    main, held = experiment.prepare()
    arms = tuple(args.arms)
    experiment.replay.SOLVERS.update({arm: (exact_benders, solve) for arm in arms})
    if args.validation:
        panel, _ = experiment.later_dates(main, held)
        cases = [('holdout', *row) for row in held] + panel
        schedules = [(1, .25), (2, .25), (1, 1.25)]
    else:
        import pandas as pd

        cases = [('main', *row) for row in main]
        schedules = [(1, .25), (2, .25)]
        pd.DataFrame(audit(main + held)).to_csv(args.out.with_name(args.out.stem + '_screen.csv'), index=False)
    experiment.write_jobs(args.out, experiment.phase_jobs(cases, arms, schedules), experiment.run, args.cpus)
    experiment.summarize(args.out, baseline='compact_prefix')


if __name__ == '__main__':
    main()
