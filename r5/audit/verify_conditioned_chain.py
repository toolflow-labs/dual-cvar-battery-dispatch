"""Independent convex-combination LP audit of R5's conditioned SOC kernel."""

from __future__ import annotations

import argparse
from csv import DictWriter
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "r5/conditional"))
from screening import load_kernel


def grouped_graph(net, scenario_mass, energy_mass, peak_mass, export_scale, import_scale,
                  charge_slope, discharge_slope, limit, dt, power, width):
    export = export_scale * scenario_mass + dt * energy_mass + peak_mass
    imported = import_scale * scenario_mass + dt * energy_mass
    anchors = np.r_[-net, limit - net]
    weights = np.r_[export, imported]
    internal = (anchors > -power) & (anchors < power)
    weighted = {}
    for kink, weight in zip(anchors[internal], weights[internal], strict=True):
        bucket = int(np.floor((kink + power) / width))
        weighted.setdefault(bucket, []).append((kink, weight))
    groups = []
    for cells in weighted.values():
        locations, mass = np.asarray(cells).T
        groups.append((np.dot(locations, mass) / mass.sum(), mass.sum()))
    pairs = [(kink, weight) for kink, weight in zip(anchors[~internal], weights[~internal], strict=True)]
    pairs.extend(groups)
    powers = np.sort(np.unique([-power, 0., power, *(x for x, _ in groups)]))
    graph = np.where(powers < 0., discharge_slope, charge_slope) * powers
    graph += (np.dot(-net, export) - powers * export.sum())
    for kink, weight in pairs:
        graph += weight * np.maximum(powers - kink, 0.)
    return powers, graph


def solve_reference(graphs, eta, dt, initial, low, high, center, terminal, state, branch=None):
    valid = []
    for stage, (powers, costs) in enumerate(graphs):
        keep = (np.ones(len(powers), dtype=bool) if branch is None or stage != branch[0]
                else (powers <= 0. if branch[1] == 0 else powers >= 0.))
        valid.append((powers[keep], costs[keep]))
    h = len(valid)
    offsets = np.cumsum([0] + [len(powers) for powers, _ in valid])
    width = offsets[-1] + 1
    probability = np.zeros((h, width))
    balance = np.zeros((h, width))
    graph_cost = np.empty(width)
    for t, (powers, values) in enumerate(valid):
        span = slice(offsets[t], offsets[t + 1])
        probability[t, span] = 1.
        balance[t:, span] = dt * np.where(powers >= 0., eta * powers, powers / eta)
        graph_cost[span] = values
    graph_cost[-1] = terminal
    terminal_up = balance[-1].copy()
    terminal_down = -balance[-1]
    terminal_up[-1] = terminal_down[-1] = -1.
    result = linprog(graph_cost + state @ balance,
                     A_eq=probability, b_eq=np.ones(h),
                     A_ub=np.vstack((balance, -balance, terminal_up, terminal_down)),
                     b_ub=np.r_[np.full(h, high - initial), np.full(h, initial - low),
                                center - initial, initial - center], method="highs")
    assert result.success, result.message
    return result.fun + initial * state.sum()


def check_case(kernel, rng, index):
    horizon = int(rng.integers(2, 14))
    paths = int(rng.integers(17, 53))
    eta, dt, power, low, high = rng.uniform(.72, .99), .5, 100., 20., 180.
    width = [.5, 2., 10.][index % 3]
    initial = [low, high, rng.uniform(low, high)][index % 3]
    center, limit, terminal, import_scale = 100., float(rng.integers(45, 105)), rng.uniform(.05, 6.), 1.5
    net = np.ascontiguousarray(rng.uniform(-155., 155., size=(paths, horizon)))
    net[:3, :min(3, horizon)] = np.array([-power, 0., power])[:, None]
    mass = rng.dirichlet(np.ones(paths))
    energy = 3. * rng.dirichlet(np.ones(paths))
    peak = 1.5 * rng.dirichlet(np.ones(paths * horizon)).reshape(paths, horizon)
    export_scale = rng.uniform(.4, 3.4, horizon)
    charge = rng.uniform(-.8, 2., horizon)
    discharge = rng.uniform(-1.5, 2.2, horizon)
    state = rng.uniform(-2.5, 2.5, horizon)
    splits = np.arange(horizon, dtype=np.int32)
    unrestricted = np.empty(1)
    conditional = np.empty((horizon, 2))
    rates = np.empty((horizon, 2, horizon))
    status = kernel(horizon, paths, eta, dt, initial, low, high, center, terminal, limit,
                    power, width, net.ctypes.data, mass.ctypes.data, energy.ctypes.data,
                    peak.ctypes.data, export_scale.ctypes.data, import_scale, charge.ctypes.data,
                    discharge.ctypes.data, state.ctypes.data, horizon, splits.ctypes.data,
                    unrestricted.ctypes.data, conditional.ctypes.data, rates.ctypes.data)
    assert status == 0, (index, status)
    energies = initial + dt * np.cumsum(rates, axis=2)
    assert energies.min() >= low - 2e-8 and energies.max() <= high + 2e-8
    rates_physical = np.where(rates >= 0., rates / eta, rates * eta)
    assert np.abs(rates_physical).max() <= power + 1e-8
    assert rates[splits, 0, splits].max() <= 1e-8 and rates[splits, 1, splits].min() >= -1e-8
    graphs = [grouped_graph(net[:, t], mass, energy, peak[:, t], export_scale[t], import_scale,
                            charge[t], discharge[t], limit, dt, power, width) for t in range(horizon)]
    args = (graphs, eta, dt, initial, low, high, center, terminal, state)
    unconditioned_ref = solve_reference(*args)
    assert abs(unconditioned_ref - unrestricted[0]) <= 1e-7
    rows = []
    for t in splits:
        assert conditional[t].min() >= unrestricted[0] - 1e-7
        for mode in (0, 1):
            expected = solve_reference(*args, branch=(t, mode))
            error = conditional[t, mode] - expected
            assert abs(error) <= 1e-7, (index, t, mode, error)
            rows.append(dict(fixture=index, stages=horizon, paths=paths, width=width, eta=eta,
                             initial=initial, period=t, mode=mode, native_lower=conditional[t, mode],
                             lp_lower=expected, error=error, unrestricted=unrestricted[0],
                             strengthening=conditional[t].min() - unrestricted[0]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=48)
    args = parser.parse_args()
    if args.cases <= 0:
        parser.error("At least one fixture is required")
    rng = np.random.default_rng(20261206)
    kernel = load_kernel(args.kernel)
    rows = [item for i in range(args.cases) for item in check_case(kernel, rng, i)]
    with args.out.open("x", newline="", encoding="utf-8") as handle:
        writer = DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.cases} graphs, {len(rows)} conditioned LPs, max abs error {max(abs(r['error']) for r in rows):.3e}")


if __name__ == "__main__":
    main()
