"""Test globally valid CVaR supports obtained from averaged master points."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import conditioned_tail as experiment
from structured_cvar import CUT_TOL, TailEnvelope, exact_benders


class InteriorTail(TailEnvelope):
    """Use interior-point supports only when they also cut the master trial."""

    replace = False
    minimum_relative_violation = .5

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.initialize_reference(window)

    def initialize_reference(self, window):
        self.core_size = 5 * window.h
        self.reference = window.encode(window.idle())
        self.calls = 0

    def evaluate_interior(self, values):
        return self.evaluate(values)

    def separate(self, solver, values, *, promote=True):
        self.calls += 1
        data, tails = self.evaluate(values)
        violations = [data[0][m, ids] @ weight - values[self.eta[m]]
                      for m, (ids, weight, _) in enumerate(tails)]
        extras = {}
        current = values[:self.core_size]
        if 2 <= self.calls <= 12 and max(violations) > CUT_TOL:
            auxiliary = .5 * (current + self.reference)
            aux_data, aux_tails = self.evaluate_interior(auxiliary)
            for metric, ((ids, weight, _), violation) in enumerate(zip(aux_tails, violations, strict=True)):
                if violation <= CUT_TOL:
                    continue
                columns, slopes, rhs = self.affine_support(metric, ids, weight, auxiliary, aux_data)
                slack = rhs + slopes @ values[columns] - values[self.eta[metric]]
                if slack > max(CUT_TOL, self.minimum_relative_violation * violation):
                    extras[metric] = self.candidate(metric, columns, slopes, rhs, [self.eta[metric]], [1.])
        self.reference = .7 * self.reference + .3 * current
        cuts = list(extras.values())
        for metric, ((selected, weights, _), violation) in enumerate(zip(tails, violations, strict=True)):
            if violation > CUT_TOL and not (self.replace and extras.get(metric) is not None):
                cuts.append(self.supporting_row(metric, metric, selected, weights, values, data))
        return self.install(solver, cuts)


class InteriorReplacement(InteriorTail):
    replace = True


ARMS = {'compact_prefix': TailEnvelope, 'interior_extra': InteriorTail,
        'interior_replace': InteriorReplacement}


def solve(window, *, budget, start=None, method='compact_prefix'):
    with patch.object(exact_benders, 'PathRecourse', ARMS[method]):
        return experiment.prefix_direct.solve(window, budget=budget, start=start, method='prefix_direct')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, nargs='+', default=[6, 7])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation', action='store_true')
    args = parser.parse_args()
    main, held = experiment.prepare()
    experiment.replay.SOLVERS.update({arm: (exact_benders, solve) for arm in ARMS})
    if args.validation:
        later, _ = experiment.later_dates(main, held)
        cases = [('holdout', *row) for row in held] + later
        arms = ('compact_prefix', 'interior_replace')
        schedules = [(1, .25), (2, .25), (1, 1.25)]
    else:
        cases = [('main', *row) for row in main]
        arms = tuple(ARMS)
        schedules = [(1, .25), (2, .25)]
    experiment.write_jobs(args.out, experiment.phase_jobs(cases, arms, schedules), experiment.run, args.cpus)
    experiment.summarize(args.out, baseline='compact_prefix')


if __name__ == '__main__':
    main()
