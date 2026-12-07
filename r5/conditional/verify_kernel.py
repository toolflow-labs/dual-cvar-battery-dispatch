"""Independent LP audit of the native sign-restricted graph calculation."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from screening import load_kernel


def grouped_graph(net, export, imported, charge, discharge, limit, power, width):
    """Reconstruct the grouped objective from weighted hinges in power coordinates."""
    centers = np.column_stack((-net, limit - net)).ravel()
    weights = np.column_stack((export, imported)).ravel()
    present = (centers > -power) & (centers < power) & (weights > 0.)
    bins = np.floor((centers[present] + power) / width).astype(int)
    grouped = [(weights[present][bins == i] @ centers[present][bins == i]
                / weights[present][bins == i].sum(), weights[present][bins == i].sum())
               for i in np.unique(bins)]
    knots = np.unique(np.r_[0., -power, power, [knot for knot, _ in grouped]])
    offset = -power * discharge + export @ np.maximum(0., -net + power)
    offset += imported @ np.maximum(0., net - limit - power)
    left_slope = discharge - export.sum() + weights[centers <= -power].sum()
    costs = offset + (knots + power) * left_slope + (charge - discharge) * np.maximum(0., knots)
    for center, mass in grouped:
        costs += mass * np.maximum(0., knots - center)
    return knots, costs


def reference(graphs, eta, dt, initial, low, high, center, terminal, state, split=None):
    selected = {} if split is None else split if isinstance(split, dict) else dict([split])
    points = []
    for t, (knots, values) in enumerate(graphs):
        mask = (np.ones(len(knots), dtype=bool) if t not in selected
                else (knots <= 0. if selected[t] == 0 else knots >= 0.))
        points.append((knots[mask], values[mask]))
    h = len(points)
    columns = 1 + sum(len(power) for power, _ in points)
    equal = np.zeros((h, columns))
    arrivals = np.zeros((h, columns))
    objective = np.zeros(columns)
    index = 0
    for t, (knots, costs) in enumerate(points):
        k = len(knots)
        equal[t, index:index + k] = 1.
        arrivals[t:, index:index + k] = dt * np.where(knots >= 0., eta * knots, knots / eta)
        objective[index:index + k] = costs
        index += k
    objective += state @ arrivals
    objective[-1] = terminal
    high_terminal, low_terminal = arrivals[-1].copy(), -arrivals[-1]
    high_terminal[-1] = low_terminal[-1] = -1.
    result = linprog(objective, A_eq=equal, b_eq=np.ones(h),
                     A_ub=np.vstack((arrivals, -arrivals, high_terminal, low_terminal)),
                     b_ub=np.r_[np.full(h, high - initial), np.full(h, initial - low),
                                center - initial, initial - center], method="highs")
    assert result.success, result.message
    return float(result.fun + initial * state.sum())


def verify(path, output, joint=False):
    kernel = load_kernel(path)
    multi = load_kernel(path, joint=True) if joint else None
    rng = np.random.default_rng(771902)
    rows = []
    joint_rows = []
    for seed in range(48):
        h = int(rng.integers(2, 18))
        n = int(rng.integers(5, 55))
        eta = rng.uniform(.64, .97)
        dt, low, high, power = .5, 20., 180., 100.
        initial = rng.choice([low, high, rng.uniform(low, high)])
        center, terminal, limit = 100., rng.uniform(.05, 2.), rng.uniform(0., 125.)
        width = rng.uniform(.2, 8.)
        net = np.ascontiguousarray(rng.uniform(-150., 160., (n, h)))
        mass = rng.dirichlet(np.ones(n))
        energy = rng.dirichlet(np.ones(n)) * 3.
        peak = np.ascontiguousarray(rng.dirichlet(np.ones(h * n)).reshape(n, h) * 1.5)
        export_scale = rng.uniform(.1, 3., h)
        import_scale = 2.5
        charge = rng.uniform(-2., 2., h)
        discharge = rng.uniform(-2., 2., h)
        state = rng.uniform(-2., 2., h)
        export = mass[:, None] * export_scale[None, :] + dt * energy[:, None] + peak
        imported = import_scale * mass + dt * energy
        graphs = [grouped_graph(net[:, t], export[:, t], imported, charge[t], discharge[t],
                                limit, power, width) for t in range(h)]
        splits = np.unique(np.array([0, h - 1, int(rng.integers(h))], dtype=np.int32))
        value = np.empty(1)
        bounds = np.empty((len(splits), 2))
        rates = np.empty((len(splits), 2, h))
        args = (h, n, eta, dt, initial, low, high, center, terminal, limit, power, width,
                net.ctypes.data, mass.ctypes.data, energy.ctypes.data, peak.ctypes.data,
                export_scale.ctypes.data, import_scale, charge.ctypes.data, discharge.ctypes.data,
                state.ctypes.data, len(splits), splits.ctypes.data)
        rv = kernel(*args, value.ctypes.data, bounds.ctypes.data, rates.ctypes.data)
        assert rv == 0, (seed, rv)
        baseline = reference(graphs, eta, dt, initial, low, high, center, terminal, state)
        np.testing.assert_allclose(value[0], baseline, atol=1e-8, rtol=0.)
        for j, t in enumerate(splits):
            for sign in (0, 1):
                lp = reference(graphs, eta, dt, initial, low, high, center, terminal, state, (t, sign))
                np.testing.assert_allclose(bounds[j, sign], lp, atol=1e-8, rtol=0.)
                assert bounds[j, sign] >= value[0] - 1e-8
                actions = rates[j, sign]
                states = initial + dt * np.cumsum(actions)
                assert states.min() >= low - 1e-8 and states.max() <= high + 1e-8
                assert actions.min() >= -power / eta - 1e-8 and actions.max() <= power * eta + 1e-8
                assert (actions[t] <= 1e-8 if sign == 0 else actions[t] >= -1e-8)
                rows.append(dict(fixture=seed, horizon=h, paths=n, initial=initial,
                                 period=t, sign=sign, unrestricted=value[0], child=bounds[j, sign],
                                 lp=lp, difference=bounds[j, sign] - lp))
        if multi is not None:
            joint_value = np.empty(1)
            candidate_rates = np.empty((4, h))
            counts = np.empty(4, dtype=np.int32)
            rv = multi(*args, len(splits), len(candidate_rates), value.ctypes.data,
                       bounds.ctypes.data, joint_value.ctypes.data, candidate_rates.ctypes.data,
                       counts.ctypes.data)
            assert rv == 0, (seed, rv)
            children = [reference(graphs, eta, dt, initial, low, high, center, terminal, state,
                                  dict(zip(splits, signs)))
                        for signs in product((0, 1), repeat=len(splits))]
            optimum = min(children)
            np.testing.assert_allclose(joint_value[0], optimum, atol=1e-8, rtol=0.)
            assert joint_value[0] >= bounds.min(axis=1).max() - 1e-8
            states = initial + dt * np.cumsum(candidate_rates[:counts[0]], axis=1)
            assert states.min() >= low - 1e-8 and states.max() <= high + 1e-8
            joint_rows.append(dict(fixture=seed, splits=len(splits), children=len(children),
                                   leaves_evaluated=counts[2], subtrees_pruned=counts[3],
                                   unrestricted=value[0], individual_max=bounds.min(axis=1).max(),
                                   joint=joint_value[0], lp=optimum, difference=joint_value[0] - optimum))
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    best_split = frame.groupby(["fixture", "period"]).child.min()
    base = frame.groupby(["fixture", "period"]).unrestricted.first()
    print(f"{len(rows)} child comparisons, max discrepancy {frame.difference.abs().max():.3g}, "
          f"{int(((best_split - base) > 1e-7).sum())} rigorous unconditional upgrades")
    if joint_rows:
        audit = pd.DataFrame(joint_rows)
        audit.to_csv(output.with_name(output.stem + "_joint.csv"), index=False)
        print(f"{len(audit)} complete partitions, {audit.children.sum()} independent leaf LPs, "
              f"max discrepancy {audit.difference.abs().max():.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path(__file__).with_name("conditional_soc.so"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    verify(args.kernel, args.out, args.joint)
