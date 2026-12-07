"""Audit the common-gradient and certified screened tail oracles."""

from __future__ import annotations

import numpy as np

from structured_cvar import ETA, POWER, ScreenedTailEnvelope, TailEnvelope, exact_benders, weighted_tail
from common_panel import frozen_cases
from holdout import windows
from cut_dispatch import Window


def random_point(window, rng):
    mode = rng.uniform(0., 1., window.h)
    charge = rng.uniform(0., POWER, window.h) * mode
    discharge = rng.uniform(0., POWER, window.h) * (1. - mode)
    rate = ETA * charge - discharge / ETA
    return np.column_stack((rate, charge - discharge, np.zeros(window.h), charge + discharge, mode)).ravel()


if __name__ == "__main__":
    rng = np.random.default_rng(183066)
    score_error = tangent_error = drift_error = 0.
    points_count = 0
    paths_evaluated = paths_possible = 0
    for _, (_, _, net, times, limit) in list(frozen_cases()) + list(windows()):
        w = Window.make(net, times, 100., limit=limit)
        mass = rng.random(len(net))
        mass /= mass.sum()
        full = TailEnvelope(w, net, mass, (0, 1), 0)
        screened = ScreenedTailEnvelope(w, net, mass, (0, 1), 0)
        legacy = exact_benders.PathRecourse(w, net, mass, (0, 1), 0)
        points = [w.encode(w.idle())] + [random_point(w, rng) for _ in range(4)]
        check_points = points + [points[1] + fraction * (points[4] - points[1])
                                 for fraction in (0., 1e-4, 1e-3, 1e-2)]
        for x in check_points:
            data, tails = full.evaluate(x)
            expected_loss, *_ = legacy.losses(x)
            np.testing.assert_allclose(data[0], expected_loss, atol=2e-10, rtol=0.)
            if screened.anchor is not None:
                upper = screened.anchor_loss + screened.drift(x)[:, None]
                drift_error = max(drift_error, np.max(data[0] - upper))
                assert np.max(data[0] - upper) <= 2e-10
            reduced_data, reduced_tails = screened.evaluate(x)
            for metric, ((selection, weights, _), (selected2, weights2, _)) in enumerate(
                zip(tails, reduced_tails, strict=True)
            ):
                exact_value = data[0][metric, selection] @ weights
                score = reduced_data[0][metric, selected2] @ weights2
                score_error = max(score_error, abs(score - exact_value))
                assert abs(score - exact_value) <= 2e-10
                cols, slope, rhs = full.affine_support(metric, selection, weights, x, data)
                for query in points:
                    losses = legacy.losses(query)[0][metric]
                    picks, dual, _ = weighted_tail(losses, mass)
                    error = rhs + slope @ query[cols] - losses[picks] @ dual
                    tangent_error = max(tangent_error, error)
                    assert error <= 2e-10
            points_count += 1
        paths_evaluated += screened.oracle_paths
        paths_possible += screened.oracle_queries * len(net)
    print(f"Audited {points_count} queries over the fixed panels and unequal scenario masses.")
    print(f"Loss drift upper-bound discrepancy {drift_error:.4g}")
    print(f"Exact CVaR value discrepancy {score_error:.4g}")
    print(f"Affine lower-support discrepancy {tangent_error:.4g}")
    print(f"Screen evaluated {paths_evaluated}/{paths_possible} paths on the synthetic query trace.")
