"""Strong explicit-charge extensive-form MILP for the original double-tail loss."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import sys

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "qualify_round/bess_compute"),
    str(ROOT / "baseline_round/risk_redesign"),
    str(ROOT / "baseline_round/marginal"),
    str(ROOT / "next_round/kernel"),
]
from cut_dispatch import (
    ABS_TOL, CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, NUM_TOL, PEAK_STEPS,
    PEAK_WEIGHT, POWER, REL_TOL, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT,
    MatrixBuilder, Result, SparseRows, canonical_plan, elapsed_run,
    highs_model, valid_lower, verify_interval,
)
from native_pipeline import FUSED_SCAN, NativeTail
from structured_cvar import weighted_tail


@dataclass
class Layout:
    charge: np.ndarray
    discharge: np.ndarray
    state: np.ndarray
    mode: np.ndarray
    terminal: int
    thresholds: tuple[int, int]
    losses: tuple[np.ndarray, np.ndarray]
    exports: tuple[np.ndarray, np.ndarray, np.ndarray]
    imports: tuple[np.ndarray, np.ndarray, np.ndarray]
    net: np.ndarray
    masses: np.ndarray


def battery(window, *, integral, reachable):
    model = MatrixBuilder()
    c, d, e, z = np.empty((4, window.h), dtype=np.int32)
    low, high = .1 * window.capacity, .9 * window.capacity
    time = np.arange(window.h + 1, dtype=float)
    reachable_low = np.maximum(low, window.initial - DT * POWER / ETA * time)
    reachable_high = np.minimum(high, window.initial + DT * ETA * POWER * time)
    if reachable:
        previous_low, previous_high = reachable_low[:-1], reachable_high[:-1]
        current_low, current_high = reachable_low[1:], reachable_high[1:]
    else:
        previous_low, previous_high = np.full(window.h, low), np.full(window.h, high)
        previous_low[0] = previous_high[0] = window.initial
        current_low, current_high = np.full(window.h, low), np.full(window.h, high)
    caps_charge = np.maximum(0., np.minimum(POWER, (high - previous_low) / (DT * ETA)))
    caps_discharge = np.maximum(0., np.minimum(POWER, (previous_high - low) * ETA / DT))
    for t in range(window.h):
        c[t] = model.variable(upper=caps_charge[t], cost=DT * (window.prices[t] + THROUGHPUT_WEIGHT))
        d[t] = model.variable(upper=caps_discharge[t], cost=DT * (-window.prices[t] + THROUGHPUT_WEIGHT))
        e[t] = model.variable(lower=current_low[t], upper=current_high[t])
        z[t] = model.variable(upper=1., integer=integral)
        model.constraint([(c[t], 1.), (z[t], -caps_charge[t])], upper=0.)
        model.constraint([(d[t], 1.), (z[t], caps_discharge[t])], upper=caps_discharge[t])
        change = [(e[t], 1.), (c[t], -DT * ETA), (d[t], DT / ETA)]
        before = [] if t == 0 else [(e[t - 1], 1.)]
        hard_rhs = 0. if t else window.initial
        model.constraint(change + [(index, -value) for index, value in before],
                         lower=hard_rhs, upper=hard_rhs)
        # Pozo/Baldick capacity cuts and the stronger reachable version
        # of Morales (29) and (30). These coincide late in the horizon.
        upper = previous_high[t] if reachable else high
        lower = current_low[t] if reachable else low
        upper_mode = upper - current_high[t] if reachable else 0.
        lower_mode = current_low[t] - previous_low[t] if reachable else 0.
        model.constraint(before + [(c[t], DT * ETA), (z[t], upper_mode)],
                         upper=upper - hard_rhs)
        model.constraint(before + [(d[t], -DT / ETA), (z[t], lower_mode)],
                         lower=lower - hard_rhs)
    terminal = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(terminal, 1.), (e[-1], -1.)], lower=-window.capacity / 2)
    model.constraint([(terminal, 1.), (e[-1], 1.)], lower=window.capacity / 2)
    return model.build(window.offset), (c, d, e, z, terminal), caps_charge, caps_discharge


def build(window, *, integral=True, reachable=True, perspective=True, import_perspective=True):
    battery_lp, columns, max_charge, max_discharge = battery(
        window, integral=integral, reachable=reachable,
    )
    c, d, state, z, terminal = columns
    rows = SparseRows(battery_lp)
    net, counts = np.unique(window.net, axis=0, return_counts=True)
    masses = counts / len(window.net)
    sample = np.arange(len(net), dtype=np.int32)
    total_threshold = int(rows.variables(CVAR_WEIGHT)[0])
    peak_threshold = int(rows.variables(PEAK_WEIGHT)[0])
    total_tails = rows.variables(CVAR_WEIGHT * masses / TAIL_MASS)
    peak_tails = rows.variables(PEAK_WEIGHT * masses / TAIL_MASS)
    energy = rows.row_bounds(len(net), 0., np.inf)
    rows.append(energy, total_threshold, 1.)
    rows.append(energy, total_tails, 1.)

    scenario, step = np.nonzero(net < max_discharge)
    level = net[scenario, step]
    reverse = rows.variables(DT * masses[scenario] *
                             (window.prices[step] - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT))
    direct = rows.row_bounds(len(step), -level, np.inf)
    rows.append(direct, reverse, 1.)
    rows.append(direct, c[step], 1.)
    rows.append(direct, d[step], -1.)
    if perspective:
        crossing = level > -max_charge[step]
        active = rows.row_bounds(int(crossing.sum()), -level[crossing], np.inf)
        rows.append(active, reverse[crossing], 1.)
        rows.append(active, d[step[crossing]], -1.)
        rows.append(active, z[step[crossing]], -level[crossing])
    rows.append(energy[scenario], reverse, -DT)
    lead = step < PEAK_STEPS
    upper_peak = rows.row_bounds(int(lead.sum()), 0., np.inf)
    rows.append(upper_peak, peak_threshold, 1.)
    rows.append(upper_peak, peak_tails[scenario[lead]], 1.)
    rows.append(upper_peak, reverse[lead], -1.)

    sample_over, step_over = np.nonzero(net + max_charge > window.limit)
    above = net[sample_over, step_over] - window.limit
    overshoot = rows.variables(DT * masses[sample_over] * EXPECTED_LOSS_WEIGHT)
    over = rows.row_bounds(len(step_over), above, np.inf)
    rows.append(over, overshoot, 1.)
    rows.append(over, c[step_over], -1.)
    rows.append(over, d[step_over], 1.)
    if perspective and import_perspective:
        crossing = above < max_discharge[step_over]
        active = rows.row_bounds(int(crossing.sum()), 0., np.inf)
        rows.append(active, overshoot[crossing], 1.)
        rows.append(active, c[step_over[crossing]], -1.)
        rows.append(active, z[step_over[crossing]], -above[crossing])
    rows.append(energy[sample_over], overshoot, -DT)
    return rows.build(), Layout(
        c, d, state, z, terminal, (total_threshold, peak_threshold), (total_tails, peak_tails),
        (scenario, step, reverse), (sample_over, step_over, overshoot), net, masses,
    )


def full_start(window, layout, size, plan):
    values = np.zeros(size)
    values[layout.charge], values[layout.discharge], values[layout.state] = plan.T
    values[layout.mode] = plan[:, 0] > 1e-10
    values[layout.terminal] = abs(plan[-1, 2] - window.capacity / 2)
    net = layout.net + plan[:, 0] - plan[:, 1]
    reverse = np.maximum(-net, 0.)
    excess = np.maximum(net - window.limit, 0.)
    for array, (scenario, step, columns) in zip((reverse, excess), (layout.exports, layout.imports), strict=True):
        values[columns] = array[scenario, step]
    path_loss = DT * (reverse + excess).sum(axis=1)
    path_peak = reverse[:, :PEAK_STEPS].max(axis=1)
    for obj, eta, tail in zip((path_loss, path_peak), layout.thresholds, layout.losses, strict=True):
        threshold = weighted_tail(obj, layout.masses)[-1]
        values[eta] = threshold
        values[tail] = np.maximum(obj - threshold, 0.)
    return values


class Tracker:
    """Publish only independently feasible, rescored schedules before the wall deadline."""

    def __init__(self, window, layout, plan, started, budget, scan=None):
        self.window, self.layout = window, layout
        self.started, self.budget = started, budget
        self.scan = NativeTail(window, layout.net, layout.masses, (), 0, scan, FUSED_SCAN) if scan else None
        self.best = plan
        self.upper = self.score(plan)
        self.cutoff_plan = plan
        self.cutoff_upper = self.upper
        self.cutoff_lower = -np.inf
        self.release = 0.

    def score(self, plan):
        if not self.scan:
            return self.window.base_cost(plan)
        return self.scan.score(self.window.encode(plan), plan)

    def primal(self, values):
        if values is None or len(values) < 4 * self.window.h:
            return
        c, d = values[self.layout.charge], values[self.layout.discharge]
        rate = ETA * c - d / ETA
        # Also recovers a physically feasible candidate during an optional root LP.
        plan = np.column_stack((np.maximum(rate, 0.) / ETA, np.maximum(-rate, 0.) * ETA,
                                self.window.initial + DT * np.cumsum(rate)))
        if not np.isfinite(plan).all():
            return
        if (abs(plan[:, :2]).max() > POWER + 2e-5 or plan[:, 2].min() < .1 * self.window.capacity - 2e-5
                or plan[:, 2].max() > .9 * self.window.capacity + 2e-5):
            return
        upper = self.score(plan)
        elapsed = perf_counter() - self.started
        if upper < self.upper:
            self.upper, self.best = upper, plan
        if elapsed <= self.budget and upper < self.cutoff_upper:
            self.cutoff_upper, self.cutoff_plan, self.release = upper, plan, elapsed

    def lower(self, bound):
        if np.isfinite(bound) and abs(bound) < 1e17 and perf_counter() - self.started <= self.budget:
            self.cutoff_lower = max(bound, self.cutoff_lower)


def solve_highs(window, *, budget, start=None, hint=None, scan=None, reachable=True,
                import_perspective=True, adaptive=False):
    start = perf_counter() if start is None else start
    lp, layout = build(window, integral=not adaptive, reachable=reachable,
                       import_perspective=import_perspective)
    solver = highs_model()
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Could not pass fully vectorized extensive MIP to HiGHS")
    plan = canonical_plan(window, hint)
    tracker = Tracker(window, layout, plan, start, budget, scan)
    indices = np.arange(lp.num_col_, dtype=np.int32)

    def apply_hint():
        values = full_start(window, layout, lp.num_col_, tracker.best)
        solver.setSolution(len(values), indices, values)

    def on_solution(event):
        tracker.primal(event.data_out.mip_solution)
        tracker.lower(event.data_out.mip_dual_bound)

    def on_bound(event):
        tracker.lower(event.data_out.mip_dual_bound)

    solver.cbMipImprovingSolution += on_solution
    solver.cbMipInterrupt += on_bound
    if not adaptive:
        apply_hint()
    solved = 0
    seconds = 0.
    final_bound = -np.inf
    promoted = np.zeros(window.h, dtype=bool)
    status_log = []
    while True:
        values, info, spent, status = elapsed_run(solver, start, budget)
        status_log.append(status)
        solved += int(spent > 0)
        seconds += spent
        tracker.primal(values)
        final_bound = max(final_bound, valid_lower(info, status, not adaptive or promoted.any()))
        tracker.lower(final_bound)
        if not adaptive or status != "Optimal" or values is None or perf_counter() - start >= budget:
            break
        if tracker.upper - final_bound <= max(ABS_TOL, REL_TOL * abs(tracker.upper)) + NUM_TOL:
            break
        violation = np.minimum(values[layout.charge], values[layout.discharge]) > 1e-7
        newly_active = ~promoted & violation
        if not newly_active.any():
            break
        cols = layout.mode[newly_active]
        types = np.full(len(cols), int(highspy.HighsVarType.kInteger), dtype=np.uint8)
        if solver.changeColsIntegrality(len(cols), cols, types) != highspy.HighsStatus.kOk:
            raise RuntimeError("Could not activate disjoint storage modes")
        promoted |= newly_active
        apply_hint()
    verify_interval(final_bound, tracker.upper)
    verify_interval(tracker.cutoff_lower, tracker.cutoff_upper)
    result = Result(tracker.upper, min(final_bound, tracker.upper), tracker.best,
                    perf_counter() - start, seconds, solved, lp.num_col_, lp.num_row_, " then ".join(status_log))
    return result, tracker


def solve_scip(window, *, budget, start=None, hint=None, scan=None, reachable=True):
    from tempfile import TemporaryDirectory
    from pyscipopt import Eventhdlr, Model, SCIP_EVENTTYPE

    start = perf_counter() if start is None else start
    lp, layout = build(window, reachable=reachable)
    plan = canonical_plan(window, hint)
    tracker = Tracker(window, layout, plan, start, budget, scan)
    writer = highs_model()
    assert writer.passModel(lp) == highspy.HighsStatus.kOk
    with TemporaryDirectory(prefix="battery-extensive-") as folder:
        path = str(Path(folder) / "model.mps")
        assert writer.writeModel(path) != highspy.HighsStatus.kError
        solver = Model()
        solver.hideOutput()
        for name, value in {
            "parallel/maxnthreads": 1, "lp/threads": 1, "randomization/randomseedshift": 2026,
            "numerics/feastol": 1e-7, "numerics/dualfeastol": 1e-7,
            "limits/gap": 0., "limits/absgap": 0.,
        }.items():
            solver.setParam(name, value)
        solver.readProblem(path)
    # SCIP has its own branch-and-cut engine. The shared MPS adapter avoids
    # manually rebuilding tens of thousands of linear expressions in Python.
    assert solver.getNVars() == lp.num_col_ and solver.getNConss() == lp.num_row_
    assert abs(solver.getObjoffset() - lp.offset_) <= 5e-9
    base_count = 4 * window.h
    variables = [None] * base_count
    for variable in solver.getVars():
        index = int(variable.name[1:])
        if index < base_count:
            variables[index] = variable

    def observe(best):
        if best is not None:
            try:
                current = np.fromiter((solver.getSolVal(best, v) for v in variables),
                                      dtype=float, count=len(variables))
            except Warning:
                return
            tracker.primal(current)

    class DeadlineEvents(Eventhdlr):
        def eventinit(self):
            for event in (SCIP_EVENTTYPE.BESTSOLFOUND, SCIP_EVENTTYPE.NODESOLVED):
                self.model.catchEvent(event, self)

        def eventexit(self):
            for event in (SCIP_EVENTTYPE.BESTSOLFOUND, SCIP_EVENTTYPE.NODESOLVED):
                self.model.dropEvent(event, self)

        def eventexec(self, event):
            if not np.isinf(self.model.getDualbound()):
                tracker.lower(self.model.getDualbound())
            if event.getType() == SCIP_EVENTTYPE.BESTSOLFOUND:
                observe(self.model.getBestSol())

    solver.includeEventhdlr(DeadlineEvents(), "deadline", "Observe validated cutoff incumbents and bounds")
    initial = solver.createPartialSol()
    hint_values = full_start(window, layout, lp.num_col_, plan)
    for variable, value in zip(variables, hint_values[:base_count], strict=True):
        solver.setSolVal(initial, variable, float(value))
    solver.addSol(initial, free=True)
    remain = budget - (perf_counter() - start)
    if remain <= .0002:
        result = Result(tracker.upper, -np.inf, tracker.best, perf_counter() - start,
                        0., 0, lp.num_col_, lp.num_row_, "Budget before solve")
        return result, tracker
    solver.setParam("limits/time", remain)
    solving = perf_counter()
    solver.optimize()
    spent = perf_counter() - solving
    status = str(solver.getStatus())
    observe(solver.getBestSol())
    final_bound = solver.getDualbound()
    if not np.isfinite(final_bound) or abs(final_bound) >= 1e17:
        final_bound = -np.inf
    tracker.lower(final_bound)
    verify_interval(final_bound, tracker.upper)
    verify_interval(tracker.cutoff_lower, tracker.cutoff_upper)
    result = Result(tracker.upper, min(final_bound, tracker.upper), tracker.best,
                    perf_counter() - start, spent, 1, lp.num_col_, lp.num_row_, status)
    return result, tracker
