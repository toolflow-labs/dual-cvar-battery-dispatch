"""Check all new risk formulations against an independent explicit binary model."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import conditioned_tail
import interior_tail
import structural_peak
from audit_exact_benders import Window, native_milp, physical_score
from run_prefix_direct import grouped_data
from structured_cvar import exact_benders


def native_methods(library):
    from interior_native import (
        BASELINE, CANDIDATE, FUSED_SELECT, ORACLES, VIOLATION_ONLY,
        dispatch, feasible_incumbent, load_library,
    )

    scan = load_library(library)

    def native(window, *, budget, method):
        risk = None

        def make(window, paths, mass, eta, first_tail, *, hybrid=False):
            nonlocal risk
            risk = ORACLES[method](window, paths, mass, eta, first_tail, scan, FUSED_SELECT, hybrid=hybrid)
            return risk

        def incumbent(window, values, plan, upper):
            return feasible_incumbent(risk, window, values, plan, upper)

        with (patch.object(exact_benders, 'PathRecourse', make),
              patch.object(exact_benders, 'incumbent', incumbent)):
            return dispatch(window, budget=budget, method=method)

    return {arm: native for arm in (BASELINE, CANDIDATE, VIOLATION_ONLY)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--library', type=Path)
    args = parser.parse_args()
    main, _ = conditioned_tail.prepare()
    arms = {
        'compact_prefix': conditioned_tail.solve,
        'dynamic_four': conditioned_tail.solve,
        'projected_four': conditioned_tail.solve,
        'structural_screen': structural_peak.solve,
        'structural_matrix': structural_peak.solve,
        'interior_extra': interior_tail.solve,
        'interior_replace': interior_tail.solve,
    }
    if args.library is not None:
        arms.update(native_methods(args.library))
    records = []
    for group in grouped_data(main).values():
        _, (site, origin, paths, dates, limit) = group[0]
        for horizon, count, initial, clones in ((8, 17, 20.001, 0), (12, 29, 179.999, 3)):
            inputs = np.r_[paths[:count, :horizon], paths[:clones, :horizon]]
            window = Window.make(inputs, dates[:horizon], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success, reference.message
            for arm, solve in arms.items():
                test = solve(window, budget=3., method=arm)
                upper = physical_score(window, test.plan)
                np.testing.assert_allclose(upper, test.objective, rtol=0., atol=3e-7)
                assert test.tight and test.bound <= reference.fun + 1e-5 <= upper + 2e-5
                records.append(dict(method=arm, site=site, origin=origin, horizon=horizon,
                                    count=len(inputs), repeated=clones, initial=initial,
                                    lower=test.bound, upper=upper, optimum=reference.fun))
    trials = pd.DataFrame(records)
    trials.to_csv(args.out, index=False)
    excess = np.maximum(trials.lower - trials.optimum, trials.optimum - trials.upper).max()
    print(f'{len(trials)} verified exact-oracle intervals, maximum excess {excess:.3g}')


if __name__ == '__main__':
    main()
