"""Audit the compressed marginal perspective and full-risk projection."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from cut_dispatch import (
    ETA, LOSS, POWER, PREVIOUS, Window, highs_model, extensive, full_score, PEAK_STEPS,
    PEAK_WEIGHT,
)
from path_dispatch import install_blocks, marginal_model, block_solver, exact_losses


def check_marginal_identity(samples=4096):
    rng = np.random.default_rng(4501)
    b = rng.random(samples)
    c = rng.random(samples) * b * POWER
    d = rng.random(samples) * (1. - b) * POWER
    n = rng.uniform(-145, 210, samples)
    p, w = c-d, ETA*c-d/ETA
    original = np.maximum(0., np.maximum(-n-p, (ETA**2*p-ETA*w)/LOSS - (1-b)*n))
    decomposed = np.maximum(-b*n-c, 0.) + np.maximum(d-(1-b)*n, 0.)
    np.testing.assert_allclose(decomposed, original, atol=2e-12, rtol=1e-12)


def objective(solver, model):
    solver.passModel(model)
    solver.run()
    status = solver.modelStatusToString(solver.getModelStatus())
    if status != 'Optimal':
        raise RuntimeError(f"Independent LP status is {status}")
    return solver.getInfo().objective_function_value


def audit_panel(file, label, limit, full_horizon=True):
    with np.load(file, allow_pickle=False) as data:
        if label=='stress':
            net = data['c4']
            target = data['target']
            initial = data['initial']
            capacity = 100.
            labels = np.arange(len(initial))
        else:
            days = np.arange(12)
            steps = data['extra_step']
            if label == 'sampled':
                net = data['c4'][days, steps[days % 2]]
                target = data['target'][days, steps[days % 2]]
            else:
                net = np.vstack([np.vstack([data['c4'][d, steps[k]], data['c4_extra'][d, k]])[None, ...]
                                 for d in days for k in range(len(steps))])
                target = np.vstack([data['target'][d, steps[k]][None] for d in days for k in range(len(steps))])
            initial = np.full(len(net), 100.)
            capacity = 200.
            labels = np.arange(len(initial))
        for k in labels:
            w = Window.make(net[k], target[k], initial[k], capacity=capacity, limit=limit)
            if not full_horizon:
                w = Window.make(net[k][:, :8], target[k][:8], initial[k], capacity=capacity, limit=limit)
            base = highs_model(mip_rel_gap=1e-9)
            original = objective(base, extensive(w, integral=False))
            model, vare, varp, unique, masses = marginal_model(w, strong=True)
            compressed = highs_model(mip_rel_gap=1e-9)
            compressed.passModel(model)
            install_blocks(compressed, w, unique, masses, np.arange(len(unique)), vare, varp)
            compressed.run()
            status = compressed.modelStatusToString(compressed.getModelStatus())
            if status != 'Optimal':
                raise RuntimeError(f"Independent compressed LP status is {status}")
            value = compressed.getInfo().objective_function_value
            np.testing.assert_allclose(value, original, atol=6e-6, rtol=1e-9)
            if full_horizon:
                check = block_solver(w, budget=1.25, method='path_hull')
                objective_gap_over_bound = check.objective - check.bound
                if abs(limit-353.4) < 1e-9:
                    np.testing.assert_allclose(check.objective, full_score(
                        w.net, w.prices, check.plan, w.capacity, PEAK_STEPS, PEAK_WEIGHT), atol=1e-8, rtol=0.)
                reference_mip = np.nan
            else:
                # Eight-step independent monolithic MIP is cheap enough to certify to numerical precision.
                reference_mip = objective(highs_model(mip_rel_gap=1e-9), extensive(w, integral=True))
                check = block_solver(w, budget=2., method='path_hull')
                assert check.tight, (label, k, limit, check)
                assert check.bound <= reference_mip + .0005 < check.objective + .0006
                objective_gap_over_bound = check.objective-check.bound
            yield dict(test=label, window=int(k), horizon=w.h, trajectories=len(w.net),
                       import_penalty_kw=limit, original_relaxed_cost=original,
                       compiled_relaxed_cost=value, relaxation_difference=value-original,
                       reference_mip=reference_mip, method_lower=check.bound, method_upper=check.objective,
                       method_gap=objective_gap_over_bound, preserved_original_score=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    check_marginal_identity()
    checks = []
    for file, label, limit, horizon in [
        (PREVIOUS/'panel/site2.npz', 'sampled', 353.4, True),
        (PREVIOUS/'panel/site2.npz', 'sampled', 85., True),
        (PREVIOUS/'panel/site2.npz', 'scale', 353.4, True),
        (PREVIOUS/'stress/inputs.npz', 'stress', 353.4, True),
        (PREVIOUS/'stress/inputs.npz', 'stress', 85., False),
        (PREVIOUS/'panel/site2.npz', 'sampled', 353.4, False),
    ]:
        checks.extend(audit_panel(file, label, limit, horizon))
    options.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(options.out, index=False)
    print(f"{len(checks)} projected LP objective checks; maximum absolute difference "
          f"{max(abs(row['relaxation_difference']) for row in checks):.3g}.")
