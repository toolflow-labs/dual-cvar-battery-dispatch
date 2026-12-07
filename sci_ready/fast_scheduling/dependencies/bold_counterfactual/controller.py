"""Cost-budgeted, near-term CVaR of exports attributable to the battery."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import highspy
import numpy as np

from recourse_pilot import (CVAR_WEIGHT, DT, EFFICIENCY, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE,
                            IMPORT_LIMIT, MatrixBuilder, POWER, TAIL_MASS, TERMINAL_WEIGHT,
                            THROUGHPUT_WEIGHT, buy_tariff)


@dataclass
class Plan:
    first_power: float
    next_energy: float
    native_objective: float
    baseline_objective: float
    baseline_lower_bound: float
    planned_added_risk_kw: float
    baseline_added_risk_kw: float
    optimized_added_risk_kw: float
    risk_margin_first_kw: float
    terminals: float
    status1: str
    status2: str
    seconds: float
    charge: np.ndarray
    discharge: np.ndarray
    energy: np.ndarray


def tail_mean(values):
    """Exact equally weighted upper CVaR, including fractional tail counts."""
    descending = np.sort(values)[::-1]
    count = TAIL_MASS * len(descending)
    whole = int(np.floor(count))
    remainder = count - whole
    total = descending[:whole].sum()
    if remainder > 1e-12:
        total += remainder * descending[whole]
    return float(total / count)


def native_c4(net, timestamps, initial, capacity):
    """Construct the original shared C4 plan, including both PCC loss hinges."""
    n, horizon = net.shape
    buy = buy_tariff(timestamps)
    unique, occurrences = np.unique(net, axis=0, return_counts=True)
    weights = occurrences/n
    model = MatrixBuilder()
    action = np.empty((horizon, 3), dtype=int)
    previous = model.variable(initial, initial)
    for h in range(horizon):
        charge = model.variable(0, POWER, DT*(buy[h] + THROUGHPUT_WEIGHT))
        discharge = model.variable(0, POWER, DT*(-buy[h] + THROUGHPUT_WEIGHT))
        energy = model.variable(0.10*capacity, 0.90*capacity)
        mode = model.variable(0, 1, integer=True)
        model.constraint([(energy, 1), (previous, -1), (charge, -DT*EFFICIENCY),
                          (discharge, DT/EFFICIENCY)], lower=0, upper=0)
        model.constraint([(charge, 1), (mode, -POWER)], upper=0)
        model.constraint([(discharge, 1), (mode, POWER)], upper=POWER)
        action[h] = charge, discharge, energy
        previous = energy
    dev = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(dev, 1), (previous, -1)], lower=-0.5*capacity)
    model.constraint([(dev, 1), (previous, 1)], lower=0.5*capacity)
    var = model.variable(cost=CVAR_WEIGHT)
    for row, mass in zip(unique, weights, strict=True):
        tail = model.variable(cost=CVAR_WEIGHT*mass/TAIL_MASS)
        cvar_bound = [(tail, 1), (var, 1)]
        for h, native_net in enumerate(row):
            charge, discharge, _ = action[h]
            if native_net - POWER < 0:
                export = model.variable(cost=DT*mass*(buy[h]-EXPORT_PRICE+EXPECTED_LOSS_WEIGHT))
                model.constraint([(export, 1), (charge, 1), (discharge, -1)], lower=-native_net)
                cvar_bound.append((export, -DT))
            if native_net + POWER > IMPORT_LIMIT:
                excess = model.variable(cost=DT*mass*EXPECTED_LOSS_WEIGHT)
                model.constraint([(excess, 1), (charge, -1), (discharge, 1)], lower=native_net-IMPORT_LIMIT)
                cvar_bound.append((excess, -DT))
        model.constraint(cvar_bound, lower=0)
    return model, action, unique, weights, DT*float(net.mean(axis=0)@buy)


def score_native(net, buy, action, capacity):
    grid = net + action[:, 0] - action[:, 1]
    exports = np.maximum(-grid, 0)
    imports = np.maximum(grid, 0)
    exceed = DT*(exports+np.maximum(imports-IMPORT_LIMIT, 0)).sum(axis=1)
    trade = DT*(imports*buy-exports*EXPORT_PRICE).sum(axis=1).mean()
    throughput = DT*action[:, :2].sum()
    objective = trade + THROUGHPUT_WEIGHT*throughput + TERMINAL_WEIGHT*abs(action[-1, 2]-0.5*capacity)
    return float(objective + EXPECTED_LOSS_WEIGHT*exceed.mean() + CVAR_WEIGHT*tail_mean(exceed))


def scenario_peak(plan, offset, actions):
    h = offset.shape[1]
    battery_export = plan[actions[:h, 1]] - plan[actions[:h, 0]]
    return np.maximum(battery_export - offset, 0).max(axis=1)


def add_peak_term(model, actions, offset, plan, warm, nonworsening):
    """Add CVaR95 of max positive battery power less a supplied per-slot offset."""
    n, h = offset.shape
    scores = scenario_peak(plan, offset, actions)
    choice = max(0, int(np.ceil(n*(1-TAIL_MASS)))-1)
    var = float(np.sort(scores)[choice])
    eta = model.variable(cost=1)
    warm.append(var)
    weighted_var = [(eta, 1)]
    rows, counts = np.unique(offset, axis=0, return_counts=True)
    base_discharge = plan[actions[:h, 1]] - plan[actions[:h, 0]]
    for row, count in zip(rows, counts, strict=True):
        weight = count/(n*TAIL_MASS)
        tail = model.variable(cost=weight)
        warm.append(max(0, np.max(base_discharge-row)-var))
        weighted_var.append((tail, weight))
        for i, value in enumerate(row):
            charge, discharge, _ = actions[i]
            model.constraint([(eta, 1), (tail, 1), (charge, 1), (discharge, -1)], lower=-value)
    if nonworsening:
        model.constraint(weighted_var, upper=tail_mean(scores)+1e-6)


def run_model(model, offset, time_limit, warm_start=None):
    solver = highspy.Highs()
    options = dict(output_flag=False, threads=1, random_seed=2026, time_limit=time_limit,
                   mip_rel_gap=1e-5, mip_abs_gap=0.00005 if warm_start is not None else 0.002,
                   mip_feasibility_tolerance=1e-7)
    for key, value in options.items():
        if solver.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {key}")
    if solver.passModel(model.build(offset)) != highspy.HighsStatus.kOk:
        raise RuntimeError('Model could not be loaded')
    if warm_start is not None:
        idx = np.arange(len(warm_start), dtype=np.int32)
        if solver.setSolution(len(idx), idx, np.asarray(warm_start)) != highspy.HighsStatus.kOk:
            raise RuntimeError('Failed to pass known feasible control plan')
    started = perf_counter()
    solver.run()
    seconds = perf_counter() - started
    solution = solver.getSolution()
    status = solver.modelStatusToString(solver.getModelStatus())
    info = solver.getInfo()
    values = np.asarray(solution.col_value) if solution.value_valid else None
    return values, status, float(info.mip_dual_bound), seconds


def solve(net, timestamps, initial, *, capacity=200.0, budget=8.0, risk_steps=8, time_limit=6.0,
          risk_shift=0.0, absolute_steps=0, risk_scenarios=None):
    """Allow up to ``budget`` extra C4 index units to suppress avoidable export.

    Passing risk_steps=0 computes the C4 control. Otherwise minimize the
    CVaR95 of the worst battery-added reverse power within the leading slots.
    Realized data are excluded from both optimizations and the state update.
    """
    if (not 0 <= risk_steps <= net.shape[1] or not 0 <= absolute_steps <= net.shape[1]
            or not 0.10*capacity - 1e-6 <= initial <= 0.90*capacity + 1e-6):
        raise ValueError('Invalid risk horizon or battery state')
    if time_limit <= 0 or budget < 0 or risk_shift < 0:
        raise ValueError('Time limit must be positive, budget and risk margin nonnegative')
    if risk_scenarios is None:
        risk_scenarios = net
    if not len(risk_scenarios) or risk_scenarios.shape[1] < risk_steps:
        raise ValueError('Invalid scenario support for the harm term')
    model, action, _, _, offset = native_c4(net, timestamps, initial, capacity)
    base, status1, lb, t1 = run_model(model, offset, time_limit)
    if base is None:
        raise RuntimeError(f'No feasible native plan: {status1}')
    native_cost = np.asarray(model.cost)
    j_base = float(native_cost @ base + offset)
    buy = buy_tariff(timestamps)
    assert abs(j_base-score_native(net, buy, base[action], capacity)) < 1e-4
    values = base
    base_risk, t2 = 0.0, 0.0
    status2 = 'Skipped (native policy)'
    margin = np.zeros(risk_steps)
    if risk_steps:
        if risk_shift:
            p05, median = np.quantile(risk_scenarios[:, :risk_steps], [0.05, 0.50],
                                      axis=0, method='inverted_cdf')
            margin = risk_shift*(median-p05)
        # A lower draw maximizes avoidable export within the ex-ante net-load box.
        native_safe = np.maximum(risk_scenarios[:, :risk_steps]-margin, 0)
        base_risk = tail_mean(scenario_peak(base, native_safe, action))
        base_absolute = tail_mean(scenario_peak(base, net[:, :absolute_steps], action)) if absolute_steps else 0
        status2 = 'Skipped (already zero risk)'
        if max(base_risk, base_absolute) > 1e-6:
            entries = [(i, c) for i, c in enumerate(native_cost) if c]
            model.constraint(entries, upper=j_base + budget - offset)
            # A small native-cost term breaks ties inside the explicit cost budget.
            model.cost = (native_cost*1e-3).tolist()
            warm = base.tolist()
            add_peak_term(model, action, native_safe, base, warm, bool(absolute_steps))
            if absolute_steps:
                add_peak_term(model, action, net[:, :absolute_steps], base, warm, True)
            trial, status2, _, t2 = run_model(model, 0.0, time_limit, warm_start=warm)
            if trial is None:
                status2 += ' (native fallback)'
            else:
                safe = tail_mean(scenario_peak(trial, native_safe, action)) <= base_risk + 1e-5
                if absolute_steps:
                    safe &= tail_mean(scenario_peak(trial, net[:, :absolute_steps], action)) <= base_absolute + 1e-5
                if safe:
                    values = trial
                else:
                    status2 += ' (native risk retained)'
    trajectory = values[action]
    first = float(trajectory[0, 0]-trajectory[0, 1])
    native = score_native(net, buy, trajectory, capacity)
    assert native <= j_base + (budget if risk_steps else 0) + 1e-4
    charge, discharge, energy = trajectory.T
    start_and_end = np.r_[initial, energy]
    assert np.max(np.abs(np.diff(start_and_end) - DT*(EFFICIENCY*charge-discharge/EFFICIENCY))) < 1e-5
    assert np.max(np.minimum(charge, discharge)) < 1e-6
    assert energy.max() <= capacity*0.90+1e-6 and energy.min() >= capacity*0.10-1e-6
    # Use a fixed common 4 h metric in reports even for the 1-slot ablation.
    h = min(8, net.shape[1])
    added = np.maximum(discharge[:h]-charge[:h]-np.maximum(net[:, :h], 0), 0).max(axis=1)
    optimized = tail_mean(scenario_peak(values, native_safe, action)) if risk_steps else 0.0
    assert optimized <= base_risk + 1e-3
    return Plan(first, float(energy[0]), native, j_base, lb, tail_mean(added), base_risk, optimized,
                float(margin[0]) if len(margin) else 0, float(energy[-1]),
                status1, status2, t1+t2, charge, discharge, energy)
