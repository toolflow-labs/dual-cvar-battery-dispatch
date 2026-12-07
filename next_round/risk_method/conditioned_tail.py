"""Add recombinable block epigraphs for a dual-feasible CVaR tail measure."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baseline_round/risk_redesign'))

from structured_cvar import CUT_TOL, DT, ETA, LOSS, TailEnvelope, exact_benders
import prefix_direct
from run_prefix_direct import phase_jobs, prepare, run
from run_risk_redesign import replay, summarize, write_jobs
from held_dates import later_dates


class ConditionedTail(TailEnvelope):
    """Keep exact standard separation and lift only selected tail measures."""

    block_size = 8
    install_round = 3
    only_projected_violations = False

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.blocks = tuple(slice(i, i + self.block_size) for i in range(0, window.h, self.block_size))
        self.iteration = 0
        self.measure = None
        self.z = None

    def add_measure(self, solver, selected, weights):
        count = len(self.blocks)
        first = solver.getNumCol()
        self.measure = selected.copy(), weights.copy()
        self.z = np.arange(first, first + count, dtype=np.int32)
        zero = np.zeros(count)
        status = solver.addCols(count, zero, zero, np.full(count, np.inf), 0,
                                np.zeros(count + 1, dtype=np.int32),
                                np.empty(0, dtype=np.int32), np.empty(0))
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError('Unable to add conditioned loss epigraphs')
        return np.r_[self.eta[0], self.z], np.r_[1., np.full(count, -1.)], 0.

    def conditioned_support(self, values, data):
        select, weight = self.measure
        points = values[self.linear_columns]
        _, _, direct, perspective, extra = data
        direct, perspective, extra = direct[select], perspective[select], extra[select]
        net = self.net[select]
        affine = np.where(direct, -net, 0.) - np.where(perspective, net, 0.)
        affine += np.where(extra, net - self.window.limit, 0.)
        intercept = DT * (weight @ affine)
        gradient = np.einsum('i,ijh->jh', weight, self.gradients(0, select, data))
        return intercept, gradient, points

    def separate(self, solver, values, *, promote=True):
        self.iteration += 1
        data, tails = self.evaluate(values)
        candidates = []
        for metric, (selected, weights, _) in enumerate(tails):
            if data[0][metric, selected] @ weights - values[self.eta[metric]] > CUT_TOL:
                candidates.append(self.supporting_row(metric, metric, selected, weights, values, data))
        if self.iteration == self.install_round:
            selected, weights, _ = tails[0]
            candidates.append(self.add_measure(solver, selected, weights))
        if self.measure is not None and (
            not self.only_projected_violations
            or data[0][0, self.measure[0]] @ self.measure[1] > values[self.eta[0]] + CUT_TOL
        ):
            intercept, gradient, points = self.conditioned_support(values, data)
            support = intercept + np.einsum('ij,ij->i', gradient, points)
            for index, block in enumerate(self.blocks):
                column = self.z[index]
                current = values[column] if column < len(values) else 0.
                if support[block].sum() <= current + CUT_TOL:
                    continue
                block_grad = gradient[block]
                mask = np.abs(block_grad) > 1e-9
                safe_offset = intercept[block].sum() - np.abs(block_grad[~mask]) @ self.max_abs[block][~mask]
                candidates.append(self.candidate(
                    ('conditioned', index), self.linear_columns[block][mask], block_grad[mask],
                    safe_offset, [column], [1.],
                ))
        return self.install(solver, candidates)


class AnchoredBlocks(ConditionedTail):
    install_round = 1


class ConditionedStages(ConditionedTail):
    block_size = 1


class ConditionedPairs(ConditionedTail):
    block_size = 4


class ProjectedBlocks(ConditionedPairs):
    only_projected_violations = True


class ProjectedStages(ConditionedStages):
    only_projected_violations = True


ARMS = {
    'compact_prefix': TailEnvelope,
    'idle_blocks': AnchoredBlocks,
    'dynamic_blocks': ConditionedTail,
    'dynamic_four': ConditionedPairs,
    'dynamic_stages': ConditionedStages,
    'projected_four': ProjectedBlocks,
    'projected_stages': ProjectedStages,
}


def solve(window, *, budget, start=None, method='compact_prefix'):
    with patch.object(exact_benders, 'PathRecourse', ARMS[method]):
        return prefix_direct.solve(window, budget=budget, start=start, method='prefix_direct')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, nargs='+', default=[6, 7])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    main, held = prepare()
    arms = tuple(args.arms)
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in arms})
    if args.validation:
        panel, _ = later_dates(main, held)
        cases = [('holdout', *row) for row in held] + panel
        schedules = [(1, .25), (2, .25), (1, 1.25)]
    else:
        cases = [('main', *row) for row in main]
        schedules = [(1, .25), (2, .25)]
    write_jobs(args.out, phase_jobs(cases, arms, schedules), run, args.cpus)
    summarize(args.out, baseline='compact_prefix')


if __name__ == '__main__':
    main()
