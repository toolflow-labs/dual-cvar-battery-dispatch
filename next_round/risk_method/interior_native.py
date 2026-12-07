"""Measure the incremental effect of interior cuts with an equally fast kernel."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import conditioned_tail as experiment
from interior_tail import InteriorReplacement
from run_prefix_direct import grouped_data
from paired_soc import measure
from structured_cvar import exact_benders

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel'))
from native_pipeline import FUSED_SELECT, NativeTail, feasible_incumbent, load_library


BASELINE = 'native_all_cuts'
CANDIDATE = 'native_interior'
VIOLATION_ONLY = 'native_interior_positive'
SCAN = None


class NativeInteriorReplacement(InteriorReplacement, NativeTail):
    def __init__(self, window, paths, mass, eta, first_tail, scan, method, *, hybrid=False):
        NativeTail.__init__(self, window, paths, mass, eta, first_tail, scan, method, hybrid=hybrid)
        self.initialize_reference(window)
        self.interior = NativeTail(window, paths, mass, eta, first_tail, scan, method, hybrid=hybrid)

    def evaluate_interior(self, values):
        return self.interior.evaluate(values)


class NativeViolationOnly(NativeInteriorReplacement):
    minimum_relative_violation = 0.


ORACLES = {BASELINE: NativeTail, CANDIDATE: NativeInteriorReplacement, VIOLATION_ONLY: NativeViolationOnly}


def dispatch(window, *, budget, start=None, method=BASELINE):
    return experiment.prefix_direct.solve(window, budget=budget, start=start, method='prefix_direct')


def run_paired(task):
    sample, repeat, (panel, case, budget, arms) = task
    results = []
    for index, method in enumerate(arms, 1):
        bound_risk = None
        oracle = ORACLES[method]

        def initialize(window, paths, mass, eta, first_tail, *, hybrid=False):
            nonlocal bound_risk
            bound_risk = oracle(window, paths, mass, eta, first_tail, SCAN, FUSED_SELECT, hybrid=hybrid)
            return bound_risk

        def incumbent(window, values, plan, upper):
            return feasible_incumbent(bound_risk, window, values, plan, upper)

        with (patch.object(exact_benders, 'PathRecourse', initialize),
              patch.object(exact_benders, 'incumbent', incumbent)):
            row = measure(case, budget, method, strengthened=True)
        results.append(dict(row, sample=sample, repeat=repeat, arm_position=index, panel=panel))
    return results


def run_scip(task):
    from cross_engine import ScipBackend, next_scip

    with (patch.object(exact_benders, 'highs_model', ScipBackend),
          patch.object(exact_benders, 'elapsed_run', next_scip)):
        return run_paired(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpus', type=int, nargs='+', default=[6, 7])
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--validation', action='store_true')
    phase.add_argument('--scip', action='store_true')
    phase.add_argument('--relative-guard', action='store_true')
    args = parser.parse_args()
    global SCAN
    SCAN = load_library(args.library)
    main, held = experiment.prepare()
    arms = (VIOLATION_ONLY, CANDIDATE) if args.relative_guard else (BASELINE, CANDIDATE)
    experiment.replay.SOLVERS.update({arm: (exact_benders, dispatch) for arm in arms})
    worker = run_paired
    if args.validation or args.relative_guard:
        later, _ = experiment.later_dates(main, held)
        cases = [('holdout', *row) for row in held] + later
        schedules = [(1, .25), (2, .25), (1, 1.25)]
    elif args.scip:
        cases = [('scip', *group[index]) for group in grouped_data(main).values() for index in (0, -1)]
        schedules = [(1, 2.5), (2, 2.5)]
        worker = run_scip
    else:
        cases = [('main', *row) for row in main]
        schedules = [(1, .25), (2, .25)]
    experiment.write_jobs(args.out, experiment.phase_jobs(cases, arms, schedules), worker, args.cpus)
    experiment.summarize(args.out, baseline=arms[0])


if __name__ == '__main__':
    main()
