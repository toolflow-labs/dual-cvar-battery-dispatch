"""Signed-energy dispatch with explicit control of where battery modes matter."""

from time import perf_counter

import highspy
import numpy as np

from pilot_work.recourse_pilot import (
    CVAR_WEIGHT, DT, EFFICIENCY, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE,
    IMPORT_LIMIT, MatrixBuilder, POWER, TAIL_MASS, TERMINAL_WEIGHT,
    THROUGHPUT_WEIGHT, buy_tariff,
)

from followup_mipspeed.modes import Result, full_score, peak_model, solve, solve_round


def build_model(scenarios, prices, initial, capacity, peak_steps, peak_weight, conservative, fixed_signs=None,
                strengthen=False):
    rows, occurrences = np.unique(scenarios, axis=0, return_counts=True)
    masses = occurrences / len(scenarios)
    horizon = len(prices)
    eta = EFFICIENCY
    model = MatrixBuilder()
    changes, exchanges, energies, modes = [], [], [], []
    selected_mode = {}
    exact_surplus = (scenarios < 0).any(axis=0) if not conservative else np.zeros(horizon, dtype=bool)
    # At the end of an interval, w is the signed rate of stored energy.
    previous = model.variable(initial, initial)
    for h, buy in enumerate(prices):
        minimum = 0 if fixed_signs is not None and fixed_signs[h] else -POWER / eta
        maximum = 0 if fixed_signs is not None and not fixed_signs[h] else POWER * eta
        w = model.variable(minimum, maximum)
        p = model.variable(-POWER, POWER, DT * buy)
        state = model.variable(0.1 * capacity, 0.9 * capacity)
        throughput = model.variable(cost=DT * THROUGHPUT_WEIGHT)
        model.constraint([(state, 1), (previous, -1), (w, -DT)], lower=0, upper=0)
        model.constraint([(p, 1), (w, -1 / eta)], lower=0)
        model.constraint([(p, 1), (w, -eta)], lower=0)
        model.constraint([(throughput, 1), (w, -1 / eta)], lower=0)
        model.constraint([(throughput, 1), (w, eta)], lower=0)
        if fixed_signs is not None:
            physical_rate = 1 / eta if fixed_signs[h] else eta
            model.constraint([(p, 1), (w, -physical_rate)], upper=0)
        elif exact_surplus[h]:
            mode = model.variable(0, 1)
            modes.append(mode)
            selected_mode[h] = mode
            # Maximum difference between the two physical branches at each extreme.
            discharge_span = POWER * (1 / eta**2 - 1)
            charge_span = POWER * (1 - eta**2)
            model.constraint([(p, 1), (w, -1 / eta), (mode, discharge_span)], upper=discharge_span)
            model.constraint([(p, 1), (w, -eta), (mode, -charge_span)], upper=0)
            # In the fractional mode hull, throughput is c + d, not just
            # the throughput after purging simultaneous operation.
            if strengthen:
                loss = 1 - eta**2
                model.constraint([(throughput, 1), (p, -(1 + eta**2) / loss), (w, 2 * eta / loss)], lower=0)
        changes.append(w)
        exchanges.append(p)
        energies.append(state)
        previous = state
    deviation = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(deviation, 1), (previous, -1)], lower=-capacity * 0.5)
    model.constraint([(deviation, 1), (previous, 1)], lower=capacity * 0.5)
    total_threshold = model.variable(cost=CVAR_WEIGHT)
    peak_threshold = model.variable(cost=peak_weight)
    for scenario, mass in zip(rows, masses, strict=True):
        total_tail = model.variable(cost=CVAR_WEIGHT * mass / TAIL_MASS)
        peak_tail = model.variable(cost=peak_weight * mass / TAIL_MASS)
        path = [(total_tail, 1), (total_threshold, 1)]
        for h, n in enumerate(scenario):
            w, p = changes[h], exchanges[h]
            if n - POWER < 0:
                trade_weight = DT * mass * (prices[h] - EXPORT_PRICE)
                risk_weight = DT * mass * EXPECTED_LOSS_WEIGHT
                # For n >= 0, export is exactly the discharge-only hinge on eta*w.
                # For n < 0 with convex relaxation, use ηw as a conservative export bound.
                separate_trade = n < 0 and conservative
                cost = risk_weight if separate_trade else risk_weight + trade_weight
                risk_export = model.variable(cost=cost)
                flow, coefficient = (p, 1) if exact_surplus[h] else (w, eta)
                model.constraint([(risk_export, 1), (flow, coefficient)], lower=-n)
                if strengthen and h in selected_mode:
                    # A discharging mode contributes at least
                    # d - (1-b)*n to export. This is redundant when b is
                    # integral but tightens the LP at fractional modes.
                    loss = 1 - eta**2
                    model.constraint([(risk_export, 1), (p, -eta**2 / loss), (w, eta / loss),
                                      (selected_mode[h], -n)], lower=-n)
                if separate_trade:
                    exchange_export = model.variable(cost=trade_weight)
                    model.constraint([(exchange_export, 1), (p, 1)], lower=-n)
                path.append((risk_export, -DT))
                if h < peak_steps:
                    model.constraint([(peak_threshold, 1), (peak_tail, 1), (risk_export, -1)], lower=0)
            if n + POWER > IMPORT_LIMIT:
                excess = model.variable(cost=DT * mass * EXPECTED_LOSS_WEIGHT)
                model.constraint([(excess, 1), (p, -1)], lower=n - IMPORT_LIMIT)
                path.append((excess, -DT))
        model.constraint(path, lower=0)
    offset = DT * float(scenarios.mean(axis=0) @ prices)
    return model, np.asarray(changes), np.asarray(energies), np.asarray(modes, dtype=np.int32), offset


def attempt(scenarios, prices, initial, capacity, peak_steps, peak_weight, conservative, start, time_limit,
            gap, abs_gap, fixed_signs=None, strengthen=False):
    model, rates, energy_vars, modes, offset = build_model(scenarios, prices, initial, capacity, peak_steps,
                                                         peak_weight, conservative, fixed_signs, strengthen)
    lp = model.build(offset)
    remaining = max(0.001, time_limit - (perf_counter() - start))
    values, bound, nodes, duration, status = solve_round(
        lp, modes, np.arange(len(modes), dtype=np.int32), remaining, gap, abs_gap, None)
    plan = None
    model_objective = np.nan
    if values is not None:
        w = values[rates]
        plan = np.column_stack([np.maximum(w, 0) / EFFICIENCY, np.maximum(-w, 0) * EFFICIENCY,
                                values[energy_vars]])
        np.testing.assert_allclose(np.diff(np.r_[initial, plan[:, 2]]), DT * w, atol=1e-5, rtol=0)
        assert np.min(plan[:, 2]) >= 0.1 * capacity - 1e-6 and np.max(plan[:, 2]) <= 0.9 * capacity + 1e-6
        assert np.max(plan[:, :2]) <= POWER + 1e-6
        model_objective = float(np.asarray(model.cost) @ values + offset)
    return plan, bound, nodes, duration, status, model_objective, len(modes)


def solve_energy(scenarios, timestamps, initial, *, capacity=200.0, method="selective", time_limit=5.0,
                 gap=1e-4, abs_gap=0.002, peak_steps=8, peak_weight=1.5, compute_bound=True):
    if method == "warm":
        return solve_warm(scenarios, timestamps, initial, capacity=capacity, time_limit=time_limit, gap=gap,
                          abs_gap=abs_gap, peak_steps=peak_steps, peak_weight=peak_weight)
    if method not in {"selective", "selective_hull", "conservative", "polished", "polished_hull"}:
        raise ValueError("Unknown signed-energy mode")
    start = perf_counter()
    conservative = method in {"conservative", "polished", "polished_hull"}
    prices = buy_tariff(timestamps)
    assert np.min(prices) >= EXPORT_PRICE > 0
    plan, bound, nodes, duration, status, model_objective, mode_count = attempt(
        scenarios, prices, initial, capacity, peak_steps, peak_weight, conservative, start, time_limit, gap, abs_gap,
        strengthen=method == "selective_hull")
    rounds = 1
    if plan is None:
        plan = np.column_stack([np.zeros(len(prices)), np.zeros(len(prices)), np.full(len(prices), initial)])
    objective = full_score(scenarios, prices, plan, capacity, peak_steps, peak_weight)
    if np.isfinite(model_objective) and model_objective < objective - 1e-5:
        raise RuntimeError(f"Model underestimates physical plan objective: {model_objective} < {objective}")
    lower = bound if not conservative else -np.inf
    if method in {"polished", "polished_hull"} and status == "Optimal" and time_limit - (perf_counter() - start) > 0.025:
        # The initial plan with these signs is feasible for the second LP.
        signs = plan[:, 0] > 1e-9
        refined, regional_bound, nodes_2, duration_2, status_2, regional_obj, _ = attempt(
            scenarios, prices, initial, capacity, peak_steps, peak_weight, False, start, time_limit,
            gap, abs_gap, fixed_signs=signs)
        rounds += 1
        duration += duration_2
        nodes += nodes_2
        status = f"{status} + {status_2}"
        if refined is not None:
            refined_obj = full_score(scenarios, prices, refined, capacity, peak_steps, peak_weight)
            if refined_obj < objective:
                objective, plan = refined_obj, refined
            model_objective, bound = regional_obj, regional_bound
        if compute_bound and time_limit - (perf_counter() - start) > 0.025:
            # A third LP certifies quality in the original, unrestricted MILP.
            # Its convex-hull relaxation allows concurrent charging and discharging.
            if method == "polished_hull":
                hull, _, _, _, offset = build_model(scenarios, prices, initial, capacity, peak_steps,
                                                   peak_weight, conservative=False, strengthen=True)
            else:
                hull, _, offset = peak_model(scenarios, timestamps, initial, capacity, peak_steps, peak_weight)
                hull.integer = [highspy.HighsVarType.kContinuous] * len(hull.cost)
            lp = hull.build(offset)
            remaining = max(0.001, time_limit - (perf_counter() - start))
            _, lower, _, duration_3, status_3 = solve_round(
                lp, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), remaining, gap, abs_gap, None)
            rounds += 1
            duration += duration_3
            status = f"{status} + {status_3}"
    if lower - objective > 1e-4:
        raise RuntimeError("Lower bound exceeds the physical incumbent")
    certified = objective - lower <= max(abs_gap, gap * abs(objective)) + 1e-6
    return Result(objective, lower, plan, perf_counter() - start, duration, rounds, max(0, nodes), mode_count,
                  0, certified, status, model_objective, bound)


def solve_warm(scenarios, timestamps, initial, *, capacity, time_limit, gap, abs_gap, peak_steps, peak_weight):
    """Use the fixed-sign LP to seed the original full MILP."""
    start = perf_counter()
    parameters = dict(capacity=capacity, gap=gap, abs_gap=abs_gap, peak_steps=peak_steps, peak_weight=peak_weight)
    incumbent = solve_energy(scenarios, timestamps, initial, method="polished", compute_bound=False,
                             time_limit=min(0.4, time_limit * 0.2), **parameters)
    remaining = time_limit - (perf_counter() - start)
    if remaining <= 0.025:
        return incumbent
    exact = solve(scenarios, timestamps, initial, method="full", time_limit=remaining, warm_plan=incumbent.plan,
                  **parameters)
    exact.status = f"{incumbent.status} then {exact.status}"
    exact.rounds += incumbent.rounds
    exact.solver_seconds += incumbent.solver_seconds
    exact.elapsed = perf_counter() - start
    return exact
