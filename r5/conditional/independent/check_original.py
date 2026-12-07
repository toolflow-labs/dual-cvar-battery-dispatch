"""Audit implemented conditional bounds against a physical full-risk MILP."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_benchmark as benchmark
from refit import fixed_pattern
from screening import ConditionalChain, cfg, load_kernel
from cut_dispatch import Window


def original(window, fixed):
    """Direct physical formulation of settlement, short peak and cumulative CVaR."""
    horizon = window.h
    scenarios = len(window.net)
    cols, rows, constants = [], [], []

    def block(shape, cost=0., low=0., high=np.inf, integer=False):
        count = int(np.prod(shape))
        indexes = np.arange(len(cols), len(cols) + count).reshape(shape)
        properties = [np.broadcast_to(v, shape).ravel() for v in (cost, low, high, integer)]
        cols.extend(zip(*properties))
        return indexes

    def row(limit, *terms):
        rows.append(terms)
        constants.append(limit)

    charge = block((horizon,), cfg.DT * (window.prices + cfg.THROUGHPUT_WEIGHT), high=cfg.POWER)
    discharge = block((horizon,), cfg.DT * (-window.prices + cfg.THROUGHPUT_WEIGHT), high=cfg.POWER)
    state = block((horizon,), low=.1 * window.capacity, high=.9 * window.capacity)
    mode = block((horizon,), high=1., integer=True)
    exported = block(window.net.shape,
                     cfg.DT * (window.prices - cfg.EXPORT_PRICE + cfg.EXPECTED_LOSS_WEIGHT) / scenarios)
    excess = block(window.net.shape, cfg.DT * cfg.EXPECTED_LOSS_WEIGHT / scenarios)
    peak = block((scenarios,))
    energy_threshold, peak_threshold = block((1,), cfg.CVAR_WEIGHT)[0], block((1,), cfg.PEAK_WEIGHT)[0]
    energy_slack = block((scenarios,), cfg.CVAR_WEIGHT / (.05 * scenarios))
    peak_slack = block((scenarios,), cfg.PEAK_WEIGHT / (.05 * scenarios))
    terminal = block((1,), cfg.TERMINAL_WEIGHT)[0]

    for t in range(horizon):
        row(0., (charge[t], 1.), (mode[t], -cfg.POWER))
        row(cfg.POWER, (discharge[t], 1.), (mode[t], cfg.POWER))
        link = [(state[t], 1.), (charge[t], -cfg.DT * cfg.ETA),
                (discharge[t], cfg.DT / cfg.ETA)]
        rhs = window.initial if t == 0 else 0.
        if t:
            link.append((state[t - 1], -1.))
        row(rhs, *link)
        row(-rhs, *((column, -value) for column, value in link))
    row(.5 * window.capacity, (state[-1], 1.), (terminal, -1.))
    row(-.5 * window.capacity, (state[-1], -1.), (terminal, -1.))
    for s in range(scenarios):
        for t in range(horizon):
            row(window.net[s, t], (charge[t], -1.), (discharge[t], 1.), (exported[s, t], -1.))
            row(window.limit - window.net[s, t], (charge[t], 1.),
                (discharge[t], -1.), (excess[s, t], -1.))
            if t < 8:
                row(0., (exported[s, t], 1.), (peak[s], -1.))
        energy_terms = [(int(v), cfg.DT) for v in np.r_[exported[s], excess[s]]]
        row(0., *energy_terms, (energy_threshold, -1.), (energy_slack[s], -1.))
        row(0., (peak[s], 1.), (peak_threshold, -1.), (peak_slack[s], -1.))

    cost, low, high, integrality = map(np.asarray, zip(*cols))
    for t, sign in fixed.items():
        low[mode[t]] = high[mode[t]] = sign
    triplets = [(i, j, v) for i, terms in enumerate(rows) for j, v in terms]
    a, b, data = map(np.asarray, zip(*triplets))
    matrix = coo_matrix((data, (a, b)), shape=(len(rows), len(cols))).tocsr()
    res = milp(cost, integrality=integrality, bounds=Bounds(low, high),
               constraints=LinearConstraint(matrix, -np.inf, constants),
               options={"mip_rel_gap": 1e-11})
    assert res.success, res.message
    physical = res.x[np.column_stack([charge, discharge, state])]
    return float(res.fun + window.offset), physical


def independent_score(window, plan):
    grid = window.net + plan[:, 0] - plan[:, 1]
    reverse = np.maximum(-grid, 0.)
    total = cfg.DT * (reverse + np.maximum(grid - window.limit, 0.)).sum(axis=1)
    peak = reverse[:, :8].max(axis=1)

    def tail(loss):
        ranked = np.sort(loss)[::-1]
        probability = .05 * len(ranked)
        full = int(probability)
        return float((ranked[:full].sum() + (probability - full) * ranked[full]) / probability)

    return float(
        cfg.DT * (np.maximum(grid, 0.) * window.prices - cfg.EXPORT_PRICE * reverse).sum(axis=1).mean()
        + cfg.DT * cfg.THROUGHPUT_WEIGHT * plan[:, :2].sum()
        + cfg.TERMINAL_WEIGHT * abs(plan[-1, 2] - window.capacity / 2.)
        + cfg.EXPECTED_LOSS_WEIGHT * total.mean()
        + cfg.CVAR_WEIGHT * tail(total)
        + cfg.PEAK_WEIGHT * tail(peak)
    )


def solve_relaxation(arm, window):
    lp, energy, peak, net, mass = cfg.stage_model(window, strong=True)
    expectation = cfg.PrefixStagePool(window, lp)
    risk = cfg.LabeledRisk(window, net, mass, [energy, peak], lp.num_col_, arm.scan, cfg.FUSED_SCAN)
    arm.risk = risk
    solver = cfg.exact_benders.highs_model()
    solver.setOptionValue("solver", "simplex")
    solver.setOptionValue("presolve", "off")
    solver.passModel(lp)
    idle = window.idle()
    expectation.seed(solver, window, idle)
    risk.separate(solver, np.r_[window.encode(idle), np.zeros(lp.num_col_ - 5 * window.h)])
    for _ in range(1000):
        solver.run()
        assert solver.modelStatusToString(solver.getModelStatus()) == "Optimal"
        sol = solver.getSolution()
        values = np.asarray(sol.col_value)
        more_risk = risk.separate(solver, values)
        more_expectation = expectation.separate(solver, values)
        if not (more_risk or more_expectation):
            return solver, np.asarray(sol.row_dual)
    raise AssertionError("relaxation did not converge")


def verify(path, kernel_dir=None, out_dir=HERE):
    root = benchmark.ROOT
    coordinate = benchmark.chain.coordinate
    native = kernel_dir or root / "r4/attribution/results"
    coordinate.TRANSFORM = coordinate.load_transform(native / "lib_coordinate.so")
    coordinate.common.SCAN = coordinate.common.load_library(native / "lib_scan.so")
    benchmark.chain.CHAIN_KERNEL = benchmark.chain.load_chain(native / "lib_chain.so")
    plain = load_kernel(path)
    joint = load_kernel(path, joint=True)
    rng = np.random.default_rng(739821)
    rows = []
    refits = []
    for trial in range(14):
        horizon = int(rng.integers(4, 10))
        scenario_count = int(rng.integers(5, 16))
        profiles = rng.normal(2., 34., (scenario_count, horizon)) + rng.uniform(-12., 45., horizon)
        if trial % 2 == 0:
            profiles[:, -1] = 50.
        times = pd.date_range("2016-10-01 15:00", periods=horizon, freq="30min").to_numpy()
        initial = float(rng.choice([20., 180., rng.uniform(20., 180.)]))
        window = Window.make(profiles, times, initial, limit=85.)
        modes = np.flatnonzero(window.mode).astype(np.int32)
        assert len(modes)
        full_optimum, full_plan = original(window, {})
        np.testing.assert_allclose(independent_score(window, full_plan), full_optimum, atol=5e-7, rtol=0.)
        with benchmark.chain.settings(benchmark.FIXED, horizon) as arm:
            solver, dual = solve_relaxation(arm, window)
            literal = ConditionalChain(window, arm.risk, plain)
            union = ConditionalChain(window, arm.risk, joint)
            raw, pair, rates, guard, *_ = literal.solve(dual, modes)
            grouped, jb, joint_rates, joint_guard, lifted, counts = union.solve(dual, modes, joint=True)
            assert abs(raw + guard - grouped - joint_guard) < 1e-7
            np.testing.assert_allclose(pair + guard, jb + joint_guard, atol=1e-7, rtol=0.)
            assert lifted <= full_optimum + 5e-7
            assert lifted >= jb.min(axis=1).max() - 1e-7
            incumbent = window.idle()
            best = independent_score(window, incumbent)
            excluded = 0
            for j, t in enumerate(modes):
                for sign in (0, 1):
                    child, original_plan = original(window, {int(t): sign})
                    np.testing.assert_allclose(independent_score(window, original_plan), child,
                                               atol=5e-7, rtol=0.)
                    assert pair[j, sign] <= child + 5e-7
                    assert jb[j, sign] <= child + 5e-7
                    if pair[j, sign] > full_optimum + 1e-4:
                        assert child > full_optimum + 1e-4 - 5e-7
                        excluded += 1
                    enc = np.zeros(5 * horizon)
                    enc[::5] = rates[j, sign]
                    plan = window.decode(enc)
                    assert (plan[t, 0 if sign == 0 else 1] < 1e-8)
                    assert plan[:, 2].min() >= .1 * window.capacity - 1e-8
                    assert plan[:, 2].max() <= .9 * window.capacity + 1e-8
                    candidate = independent_score(window, plan)
                    assert candidate >= child - 5e-7
                    if candidate < best:
                        incumbent, best = plan, candidate
                    rows.append(dict(trial=trial, period=t, sign=sign, conditional=pair[j, sign],
                                     conditional_reference=child, candidate=candidate,
                                     unrestricted=raw, partition=lifted, original=full_optimum))
            incumbent_signs = {int(t): int(incumbent[t, 0] > 1e-8) for t in modes}
            exact_refit, _ = original(window, incumbent_signs)
            arm.budget = 1.0
            polished, score = fixed_pattern(arm, solver, window, incumbent, best, perf_counter())
            assert all(polished[t, 0 if mode == 0 else 1] < 1e-7
                       for t, mode in incumbent_signs.items())
            np.testing.assert_allclose(score, independent_score(window, polished), atol=5e-7, rtol=0.)
            assert exact_refit <= score + 5e-7
            assert score <= best + 5e-7
            assert arm.data["refit_attempts"] == 1
            refits.append(dict(trial=trial, horizon=horizon, scenarios=scenario_count, initial=initial,
                               exclusions=excluded, leaf_candidates=int(counts[0]),
                               unrestricted=raw, partition=lifted, original=full_optimum,
                               initial_upper=best, refit_upper=score, exact_refit=exact_refit,
                               refit_rescore=independent_score(window, polished)))
        print(f"fixture {trial} h={horizon} n={scenario_count} sign exclusions={excluded} "
              f"raw={raw:.6f} partition={lifted:.6f} full={full_optimum:.6f} "
              f"refit_gain={best-score:.6f} restricted_post_gap={score-exact_refit:.6g}",
              flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("check_original.csv", rows), ("check_refit.csv", refits)):
        with (out_dir / name).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--kernel-dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=HERE)
    args = p.parse_args()
    print(verify(args.kernel, args.kernel_dir, args.out_dir), "full-risk branch comparisons")
