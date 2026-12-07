"""Independent exact short-horizon and fallback audit, plus expired-clock injections."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPUTE = ROOT / "qualify_round" / "bess_compute"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--engine", type=Path, default=COMPUTE)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--include-lazy", action="store_true")
options = parser.parse_args()

sys.path[:0] = [str(options.engine), str(COMPUTE)]

from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS,
    PEAK_WEIGHT, POWER, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, Window,
    canonical_plan, extensive_solve,
)
from closed_loop_deadline import improve_first
from path_dispatch import block_solver
from scenario_scale import physical_score


METHODS = ("matrix_adaptive", "hull_full", "path_hull")
if options.include_lazy:
    from lazy_marginal import lazy_hull
    METHODS += ("lazy_hull",)


def native_milp(window):
    """Explicit buy/sell and charge/discharge MILP built independently in SciPy."""
    size = 0
    lo = []
    hi = []
    costs = []

    def add(shape, lower=0., upper=np.inf, cost=0.):
        nonlocal size
        cols = np.arange(size, size + np.prod(shape, dtype=int)).reshape(shape)
        size += cols.size
        lo.extend(np.broadcast_to(lower, shape).ravel())
        hi.extend(np.broadcast_to(upper, shape).ravel())
        costs.extend(np.broadcast_to(cost, shape).ravel())
        return cols

    row = []
    col = []
    coeff = []
    min_constraint = []
    max_constraint = []

    def con(entries, lower=-np.inf, upper=np.inf):
        for variable, value in entries:
            row.append(len(min_constraint))
            col.append(variable)
            coeff.append(value)
        min_constraint.append(lower)
        max_constraint.append(upper)

    n, horizon = window.net.shape
    charge = add((horizon,), upper=POWER, cost=DT * THROUGHPUT_WEIGHT)
    discharge = add((horizon,), upper=POWER, cost=DT * THROUGHPUT_WEIGHT)
    mode = add((horizon,), upper=1.)
    energy = add((horizon,), lower=.1 * window.capacity, upper=.9 * window.capacity)
    terminal, threshold_energy, threshold_peak = add(
        (3,), cost=[TERMINAL_WEIGHT, CVAR_WEIGHT, PEAK_WEIGHT],
    )
    buy = add((n, horizon), cost=DT * window.prices / n)
    sell = add((n, horizon), cost=DT * (EXPECTED_LOSS_WEIGHT - EXPORT_PRICE) / n)
    excess = add((n, horizon), cost=DT * EXPECTED_LOSS_WEIGHT / n)
    peak = add((n,))
    tail_energy = add((n,), cost=CVAR_WEIGHT / (n * TAIL_MASS))
    tail_peak = add((n,), cost=PEAK_WEIGHT / (n * TAIL_MASS))
    con([(terminal, 1.), (energy[-1], -1.)], lower=-window.capacity / 2)
    con([(terminal, 1.), (energy[-1], 1.)], lower=window.capacity / 2)
    for t in range(horizon):
        con([(charge[t], 1.), (mode[t], -POWER)], upper=0.)
        con([(discharge[t], 1.), (mode[t], POWER)], upper=POWER)
        state = [(energy[t], 1.), (charge[t], -DT * ETA), (discharge[t], DT / ETA)]
        if t:
            state.append((energy[t - 1], -1.))
        initial = 0. if t else window.initial
        con(state, initial, initial)
    for s in range(n):
        for t in range(horizon):
            net = window.net[s, t]
            con([(buy[s, t], 1.), (sell[s, t], -1.), (charge[t], -1.),
                 (discharge[t], 1.)], net, net)
            con([(buy[s, t], 1.), (sell[s, t], -1.), (excess[s, t], -1.)],
                upper=window.limit)
            if t < PEAK_STEPS:
                con([(sell[s, t], 1.), (peak[s], -1.)], upper=0.)
        values = [(threshold_energy, -1.), (tail_energy[s], -1.)]
        values.extend((variable, DT) for variable in np.r_[sell[s], excess[s]])
        con(values, upper=0.)
        con([(peak[s], 1.), (threshold_peak, -1.), (tail_peak[s], -1.)], upper=0.)
    matrix = coo_matrix((coeff, (row, col)), shape=(len(min_constraint), size)).tocsc()
    binary = np.zeros(size)
    binary[mode] = 1.
    result = milp(
        costs, integrality=binary, bounds=Bounds(lo, hi),
        constraints=LinearConstraint(matrix, min_constraint, max_constraint),
        options={"time_limit": 20., "mip_rel_gap": 1e-10},
    )
    assert result.success, result
    plan = np.column_stack((result.x[charge], result.x[discharge], result.x[energy]))
    np.testing.assert_allclose(physical_score(window, plan), result.fun, atol=1e-6, rtol=0.)
    return result


def coordinate_reference(window, plan):
    """Minimize the fixed-suffix objective by enumerating all exact slope changes."""
    old_rate = ETA * plan[0, 0] - plan[0, 1] / ETA
    low = max(-POWER / ETA, old_rate + (.1 * window.capacity - plan[:, 2].min()) / DT)
    high = min(POWER * ETA, old_rate + (.9 * window.capacity - plan[:, 2].max()) / DT)
    first = window.net[:, 0]
    rest = window.net[:, 1:] + plan[1:, 0] - plan[1:, 1]
    rest_sell = np.maximum(-rest, 0.)
    other = DT * np.maximum(rest - window.limit, 0.).sum(axis=1) + DT * rest_sell.sum(axis=1)
    carry = rest_sell[:, :PEAK_STEPS - 1].max(axis=1) if rest.shape[1] else np.zeros(len(rest))

    def losses(rate):
        power = rate / ETA if rate >= 0 else rate * ETA
        receipt = first + power
        export = np.maximum(-receipt, 0.)
        energy = other + DT * (export + np.maximum(receipt - window.limit, 0.))
        return energy, np.maximum(export, carry)

    def apply(rate):
        changed = plan.copy()
        changed[0, 0] = max(0., rate) / ETA
        changed[0, 1] = max(0., -rate) * ETA
        changed[:, 2] += DT * (rate - old_rate)
        return physical_score(window, changed)

    power_changes = np.r_[-first, window.limit - first, -first - carry]
    rate_changes = np.where(power_changes >= 0., ETA * power_changes, power_changes / ETA)
    terminal = old_rate + (window.capacity / 2 - plan[-1, 2]) / DT
    base = np.unique(np.clip(np.r_[low, high, 0., rate_changes, terminal], low, high))
    candidates = list(base)
    pairs = np.triu_indices(len(first), 1)
    for a, b in zip(base[:-1], base[1:]):
        left, right = losses(a), losses(b)
        for u, v in zip(left, right):
            ul = u[pairs[0]] - u[pairs[1]]
            vl = v[pairs[0]] - v[pairs[1]]
            crossings = (ul * vl) < 0.
            candidates.extend(a + (b - a) * ul[crossings] / (ul[crossings] - vl[crossings]))
    return min(apply(rate) for rate in candidates)


def shifted_valid_seed(window):
    """Preceding valid plan is shifted one step with an idle terminal action."""
    rate = np.zeros(window.h)
    rate[1] = (.5 * window.capacity - window.initial) / DT
    rate = np.clip(rate, -.25 * POWER, .25 * POWER)
    rate[-1] = -rate[1] / 2
    charge = np.maximum(rate, 0.) / ETA
    discharge = np.maximum(-rate, 0.) * ETA
    levels = window.initial + DT * np.cumsum(rate)
    previous = np.column_stack((charge, discharge, levels))
    return np.vstack((previous[1:], [0., 0., previous[-1, 2]]))


def call(window, method, budget, hint=None, start=None):
    if method == "lazy_hull":
        return lazy_hull(window, hint=hint, budget=budget, start=start)
    invoke = extensive_solve if method == "matrix_adaptive" else block_solver
    return invoke(window, method=method, hint=hint, budget=budget, start=start)


def audit_models():
    rng = np.random.default_rng(81306)
    source = ROOT / "qualify_round" / "bess_external"
    records = []
    for k, (site, e0, horizon, paths, limit) in enumerate([
        ("c", 20.001, 6, 13, 85.), ("f", 179.999, 7, 25, 85.),
        ("c", 66., 8, 17, 85.), ("f", 130., 8, 27, 130.),
        ("synthetic", 53., 8, 19, 85.), ("synthetic", 152., 8, 29, 28.),
    ]):
        if site == "synthetic":
            net = rng.choice([-145., -30., 51., 173.], size=(paths, horizon))
            net += rng.uniform(-5, 5, size=net.shape)
            targets = pd.date_range("2016-08-01 14:00", periods=horizon, freq="30min").to_numpy()
        else:
            with np.load(source / f"umass_{site}.npz") as data:
                day, step = (3 * k + 1) % 12, 15 + 4 * k
                net = data["c4"][day, step, :paths, :horizon]
                targets = data["target"][day, step, :horizon]
        window = Window.make(net, targets, e0, limit=limit)
        hint = shifted_valid_seed(window)
        seed = canonical_plan(window, hint)
        before = physical_score(window, seed)
        fallback = improve_first(window, seed)
        score = physical_score(window, fallback)
        coordinate_minimum = coordinate_reference(window, seed)
        assert score <= before + 1e-7
        assert coordinate_minimum - 1e-7 <= score <= coordinate_minimum + .01
        np.testing.assert_allclose(fallback[1:, :2], seed[1:, :2], atol=0., rtol=0.)
        exact = native_milp(window)
        for method in METHODS:
            normal = call(window, method, 4., hint=fallback)
            expired = call(window, method, .001, hint=fallback, start=perf_counter() - .01)
            assert normal.tight
            assert normal.bound <= exact.fun + 1e-5
            assert physical_score(window, normal.plan) >= exact.mip_dual_bound - 1e-5
            assert not expired.tight and expired.calls == 0 and np.isneginf(expired.bound)
            np.testing.assert_allclose(expired.plan, fallback, atol=2e-7, rtol=0.)
            np.testing.assert_allclose(expired.objective, score, atol=1e-7, rtol=0.)
            records.append(dict(
                test="full_model_and_expired", site=site, fixture=k, method=method,
                horizon=horizon, paths=paths, limit=limit, independent_optimum=exact.fun,
                lower=normal.bound, score=normal.objective, fallback_objective=score,
                original_shifted_objective=before, independent_first_action_minimum=coordinate_minimum,
                expired_bound=expired.bound, expired_calls=expired.calls,
                checked_against_independent_physical_model=True,
            ))
    return records


def audit_bad_hints():
    window = Window(
        np.array([[-70., 115., 20.], [65., -130., 50.]]), np.full(3, .3),
        initial=100., capacity=200., limit=85., mode=np.ones(3, dtype=bool),
    )
    invalid = {
        "negative_command": [[-5., 0., 100.], [0., 0., 100.], [0., 0., 100.]],
        "simultaneous": [[20., 20., 100.], [0., 0., 100.], [0., 0., 100.]],
        "over_power": [[105., 0., 100.], [0., 0., 100.], [0., 0., 100.]],
        "inf_command": [[np.inf, 0., 100.], [0., 0., 100.], [0., 0., 100.]],
        "nan_command": [[0., np.nan, 100.], [0., 0., 100.], [0., 0., 100.]],
        "wrong_shape": [[0., 0., 100.]],
        "non_numeric": [["invalid", 0., 100.], [0., 0., 100.], [0., 0., 100.]],
        "energy_overflow": [[100., 0., 100.], [100., 0., 100.], [0., 0., 100.]],
    }
    records = []
    for case, bad in invalid.items():
        for method in METHODS:
            result = call(window, method, .001, hint=bad, start=perf_counter() - .01)
            assert result.calls == 0 and not result.tight
            np.testing.assert_array_equal(result.plan, window.idle())
            np.testing.assert_allclose(result.objective, physical_score(window, result.plan), atol=1e-8, rtol=0.)
            records.append(dict(test=case, method=method, fallback_objective=result.objective,
                                expired_bound=result.bound, expired_calls=result.calls,
                                checked_against_independent_physical_model=True))
    stale = window.idle()
    stale[0, 0] = 1.
    stale[:, 2] = np.nan
    actual = canonical_plan(window, stale)
    assert (actual[:, 0] == stale[:, 0]).all()
    physical_score(window, actual)
    return records


if __name__ == "__main__":
    audited = audit_models() + audit_bad_hints()
    df = pd.DataFrame(audited)
    df.to_csv(options.out, index=False)
    optimization = df[df.test == "full_model_and_expired"]
    print(
        f"{len(optimization)} short-horizon certificates contain the independent optimum; "
        f"{len(df) - len(optimization)} injected malformed hints return validated idle; "
        f"all {len(df)} expired calls report no solver bound."
    )
    print("Maximum fallback objective above its exact first-action optimum:",
          float((optimization.fallback_objective - optimization.independent_first_action_minimum).max()))
