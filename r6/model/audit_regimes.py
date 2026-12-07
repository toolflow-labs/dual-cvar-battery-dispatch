"""Check regime-conditioned bounds against an independent physical MILP."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from run_regimes import (REGIMES, ROOT, Window, bench, build_panel, initialize,
                         parameter_context, physical_score)
from screening import ConditionalChain

sys.path.insert(0, str(ROOT / "r5/conditional/independent"))
from check_original import solve_relaxation


def direct_milp(window, regime, fixed=None):
    """Original scenario epigraphs in physical charge/discharge coordinates."""
    properties, rows, upper = [], [], []
    horizon, scenarios = window.h, len(window.net)
    dt, eta = bench.cfg.DT, bench.cfg.ETA

    def var(shape, cost=0., low=0., high=np.inf, binary=0):
        count = int(np.prod(shape))
        idx = np.arange(len(properties), len(properties) + count).reshape(shape)
        properties.extend(zip(*(np.broadcast_to(v, shape).ravel() for v in (cost, low, high, binary))))
        return idx

    def inequality(limit, *terms):
        rows.append(terms)
        upper.append(limit)

    p = regime.power
    charge = var((horizon,), dt * (window.prices + bench.cfg.THROUGHPUT_WEIGHT), high=p)
    discharge = var((horizon,), dt * (bench.cfg.THROUGHPUT_WEIGHT - window.prices), high=p)
    soc = var((horizon,), low=.1 * regime.capacity, high=.9 * regime.capacity)
    mode = var((horizon,), high=1., binary=1)
    export = var(window.net.shape,
                 dt * (window.prices - bench.cfg.EXPORT_PRICE + bench.cfg.EXPECTED_LOSS_WEIGHT) / scenarios)
    excess = var(window.net.shape, dt * bench.cfg.EXPECTED_LOSS_WEIGHT / scenarios)
    peak = var((scenarios,))
    energy_var = var((1,), regime.energy_weight)[0]
    peak_var = var((1,), regime.peak_weight)[0]
    energy_slack = var((scenarios,), regime.energy_weight / (regime.tail_mass * scenarios))
    peak_slack = var((scenarios,), regime.peak_weight / (regime.tail_mass * scenarios))
    terminal = var((1,), bench.cfg.TERMINAL_WEIGHT)[0]

    for t in range(horizon):
        inequality(0., (charge[t], 1.), (mode[t], -p))
        inequality(p, (discharge[t], 1.), (mode[t], p))
        terms = [(soc[t], 1.), (charge[t], -dt * eta), (discharge[t], dt / eta)]
        rhs = 0. if t else window.initial
        if t:
            terms.append((soc[t - 1], -1.))
        inequality(rhs, *terms)
        inequality(-rhs, *((column, -value) for column, value in terms))
    inequality(.5 * regime.capacity, (soc[-1], 1.), (terminal, -1.))
    inequality(-.5 * regime.capacity, (soc[-1], -1.), (terminal, -1.))

    for s in range(scenarios):
        for t in range(horizon):
            inequality(window.net[s, t], (charge[t], -1.), (discharge[t], 1.), (export[s, t], -1.))
            inequality(window.limit - window.net[s, t], (charge[t], 1.), (discharge[t], -1.), (excess[s, t], -1.))
            if t < 8:
                inequality(0., (export[s, t], 1.), (peak[s], -1.))
        losses = [(column, dt) for column in np.r_[export[s], excess[s]]]
        inequality(0., *losses, (energy_var, -1.), (energy_slack[s], -1.))
        inequality(0., (peak[s], 1.), (peak_var, -1.), (peak_slack[s], -1.))
    cost, lower, uppers, kinds = map(np.asarray, zip(*properties))
    if fixed is not None:
        t, direction = fixed
        lower[mode[t]] = uppers[mode[t]] = direction
    i, j, value = map(np.asarray, zip(*[(i, j, v) for i, terms in enumerate(rows) for j, v in terms]))
    matrix = coo_matrix((value, (i, j)), shape=(len(rows), len(properties))).tocsc()
    result = milp(cost, integrality=kinds, bounds=Bounds(lower, uppers),
                  constraints=LinearConstraint(matrix, -np.inf, upper), options={"mip_rel_gap": 1e-10})
    assert result.success, result.message
    score = float(result.fun + window.offset)
    np.testing.assert_allclose(physical_score(window, result.x[np.c_[charge, discharge, soc]], regime),
                               score, atol=7e-7, rtol=0.)
    return score


def audit_window(label, case, state):
    site, origin, paths, targets, limit = case
    regime = REGIMES[label]
    initial = regime.capacity * state
    rows = []
    with parameter_context(regime, initial), patch.object(bench.cfg, "PrefixStagePool", bench.SafeStagePool):
        window = Window.make(np.ascontiguousarray(paths[:19, :10]), targets[:10], initial, regime.capacity, limit)
        optimum = direct_milp(window, regime)
        with bench.chain.settings(bench.FIXED, window.h) as arm:
            _, dual = solve_relaxation(arm, window)
            relevant = np.flatnonzero(window.mode)[:2]
            if len(relevant):
                chain = ConditionalChain(window, arm.risk, bench.KERNEL)
                global_lo, bound, plan_rates, guard, *_ = chain.solve(dual, relevant)
                assert global_lo <= optimum + 7e-7 and bound.min(axis=1).max() <= optimum + 7e-7
                for i, t in enumerate(relevant):
                    for sign in (0, 1):
                        exact = direct_milp(window, regime, (t, sign))
                        assert bound[i, sign] <= exact + 7e-7
                        vector = np.zeros(5 * window.h)
                        vector[::5] = plan_rates[i, sign]
                        score = physical_score(window, window.decode(vector), regime)
                        assert score >= exact - 7e-7
                        rows.append(dict(regime=label, site=site, origin=origin, initial_soc=state, period=int(t),
                                         sign=sign, native_bound=bound[i, sign], guard=guard,
                                         native_candidate=score, exact_branch=exact, exact_optimum=optimum))
        for name in (bench.FIXED, bench.REFIT_ONLY, bench.MORALES_FIXED, bench.REFIT, bench.RECENTERED):
            measured = bench.measure((site, origin, window.net, targets[:10], limit), 1.25, name, external=True)
            assert measured["strict_certificate"]
            assert measured["end_lower"] <= optimum + 7e-7 <= measured["end_upper"] + 1.4e-6
            rows.append(dict(regime=label, site=site, origin=origin, initial_soc=state, method=name,
                             observed_lower=measured["end_lower"], observed_upper=measured["end_upper"],
                             exact_optimum=optimum))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kernel-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    initialize(args.kernel_dir)
    panel, _ = build_panel(1)
    rows = pd.DataFrame([row for name in REGIMES for case, state in panel for row in audit_window(name, case, state)])
    rows.to_csv(args.out, index=False)
    print(f"{len(rows)} exact coefficient, score, and branch-bound checks across {len(REGIMES)} regimes", flush=True)


if __name__ == "__main__":
    main()
