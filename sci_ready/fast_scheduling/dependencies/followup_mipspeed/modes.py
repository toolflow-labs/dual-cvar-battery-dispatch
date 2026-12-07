"""Exact battery-mode integrality by progressive promotion under a wall budget."""

from dataclasses import dataclass
from time import perf_counter

import highspy
import numpy as np

from bold_counterfactual.controller import add_peak_term, native_c4, score_native, tail_mean
from pilot_work.recourse_pilot import DT, EFFICIENCY, POWER, buy_tariff


@dataclass
class Result:
    objective: float
    lower_bound: float
    plan: np.ndarray
    elapsed: float
    solver_seconds: float
    rounds: int
    total_nodes: int
    promoted_slots: int
    first_round_conflicts: int
    certified: bool
    status: str
    model_objective: float = np.nan
    model_bound: float = np.nan


def peak_model(scenarios, timestamps, initial, capacity, peak_steps=8, peak_weight=1.5):
    """Use the archived C4 energy-risk model and the common leading peak CVaR."""
    model, actions, _, _, offset = native_c4(scenarios, timestamps, initial, capacity)
    native_columns = len(model.cost)
    add_peak_term(model, actions, scenarios[:, :peak_steps], np.zeros(native_columns), [],
                  nonworsening=False)
    model.cost[native_columns:] = (peak_weight * np.asarray(model.cost[native_columns:])).tolist()
    return model, actions, offset


def project_physical(plan, initial):
    """Purge mode conflicts while preserving each prefix of stored energy."""
    charge, discharge, energy = plan.T
    change = EFFICIENCY * charge - discharge / EFFICIENCY
    charge = np.maximum(change, 0) / EFFICIENCY
    discharge = np.maximum(-change, 0) * EFFICIENCY
    projected_energy = initial + np.cumsum(DT * change)
    np.testing.assert_allclose(projected_energy, energy, atol=1e-5, rtol=0)
    return np.column_stack([charge, discharge, projected_energy])


def full_score(scenarios, prices, plan, capacity, peak_steps, peak_weight):
    signed = plan[:peak_steps, 0] - plan[:peak_steps, 1]
    peak_export = np.maximum(0, -scenarios[:, :peak_steps] - signed).max(axis=1)
    return score_native(scenarios, prices, plan, capacity) + peak_weight * tail_mean(peak_export)


def solve_round(lp, modes, active, remaining, gap, abs_gap, warm_hint):
    solver = highspy.Highs()
    for name, value in dict(output_flag=False, threads=1, random_seed=2026, time_limit=remaining,
                            mip_rel_gap=gap, mip_abs_gap=abs_gap, mip_feasibility_tolerance=1e-7,
                            primal_feasibility_tolerance=1e-8, dual_feasibility_tolerance=1e-8).items():
        if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS option unavailable: {name}")
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to pass sparse MPC model")
    if len(active):
        solver.changeColsIntegrality(len(active), modes[active],
                                      np.full(len(active), int(highspy.HighsVarType.kInteger), dtype=np.uint8))
        if warm_hint is not None:
            columns, values = warm_hint
            solver.setSolution(len(columns), columns, values)
    started = perf_counter()
    solver.run()
    solver_seconds = perf_counter() - started
    info = solver.getInfo()
    state = solver.getModelStatus()
    solution = solver.getSolution()
    feasible = int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible)
    values = np.asarray(solution.col_value) if solution.value_valid and feasible else None
    lower = -np.inf
    if len(active):
        lower = float(info.mip_dual_bound)
        if not np.isfinite(lower):
            lower = -np.inf
    elif state == highspy.HighsModelStatus.kOptimal:
        lower = float(info.objective_function_value)
    return values, lower, int(info.mip_node_count), solver_seconds, solver.modelStatusToString(state)


def solve(scenarios, timestamps, initial, *, capacity=200.0, method="promote", time_limit=5.0,
          gap=1e-4, abs_gap=0.002, peak_steps=8, peak_weight=1.5, warm_plan=None):
    """Minimize the original MILP objective and return a physical incumbent.

    A relaxation's lower bound is valid for the full MILP. A relaxed trajectory
    that happens to have exclusive modes is feasible for the full MILP too.
    """
    if method not in {"promote", "full"}:
        raise ValueError("Unknown integrality method")
    start = perf_counter()
    model, actions, offset = peak_model(scenarios, timestamps, initial, capacity, peak_steps, peak_weight)
    modes = np.flatnonzero(np.asarray(model.integer) == highspy.HighsVarType.kInteger).astype(np.int32)
    assert len(modes) == len(timestamps) and np.array_equal(modes, actions[:, 2] + 1)
    model.integer = [highspy.HighsVarType.kContinuous] * len(model.cost)
    lp = model.build(offset)
    prices = buy_tariff(timestamps)
    incumbent = warm_plan
    if incumbent is None:
        incumbent = np.column_stack([np.zeros(len(timestamps)), np.zeros(len(timestamps)),
                                     np.full(len(timestamps), initial)])
    upper = full_score(scenarios, prices, incumbent, capacity, peak_steps, peak_weight)
    lower = -np.inf
    active = np.arange(len(timestamps), dtype=np.int32) if method == "full" else np.empty(0, dtype=np.int32)
    solver_seconds = 0.0
    total_nodes = rounds = first_conflicts = 0
    status = "No solve"
    certified = False
    while time_limit - (perf_counter() - start) > 0.025:
        hint = None
        if rounds > 0 or warm_plan is not None:
            columns = np.r_[actions.ravel(), modes].astype(np.int32)
            hint = (columns, np.r_[incumbent.ravel(), incumbent[:, 0] > 1e-7])
        remaining = max(0.001, time_limit - (perf_counter() - start))
        values, bound, nodes, duration, status = solve_round(lp, modes, active, remaining, gap, abs_gap, hint)
        total_nodes += max(0, nodes)
        solver_seconds += duration
        lower = max(lower, bound)
        rounds += 1
        if values is None:
            break
        plan = values[actions]
        conflicts = np.flatnonzero(np.minimum(plan[:, 0], plan[:, 1]) > 1e-6)
        if rounds == 1:
            first_conflicts = len(conflicts)
        candidate = project_physical(plan, initial) if len(conflicts) else plan
        candidate_value = full_score(scenarios, prices, candidate, capacity, peak_steps, peak_weight)
        if candidate_value < upper:
            upper, incumbent = candidate_value, candidate
        tolerance = max(abs_gap, gap * abs(upper)) + 1e-6
        if lower - upper > 1e-4:
            raise RuntimeError(f"Inconsistent objective interval: {lower:.9f} > {upper:.9f}")
        certified = upper - lower <= tolerance
        if certified or not len(conflicts) or method == "full":
            break
        extra = np.setdiff1d(conflicts, active).astype(np.int32)
        if not len(extra):
            raise RuntimeError("Solver returned simultaneous charge/discharge in an integer mode")
        active = np.union1d(active, extra).astype(np.int32)
    duration = perf_counter() - start
    charge, discharge, energy = incumbent.T
    assert min(energy) >= 0.10 * capacity - 1e-5 and max(energy) <= 0.90 * capacity + 1e-5
    assert np.max(np.minimum(charge, discharge)) <= 1e-6
    assert min(charge) >= -1e-7 and min(discharge) >= -1e-7
    assert max(charge) <= POWER + 1e-6 and max(discharge) <= POWER + 1e-6
    np.testing.assert_allclose(np.diff(np.r_[initial, energy]),
                               DT * (EFFICIENCY * charge - discharge / EFFICIENCY), atol=1e-5, rtol=0)
    return Result(upper, lower, incumbent, duration, solver_seconds, rounds, total_nodes, len(active),
                  first_conflicts, certified, status)
