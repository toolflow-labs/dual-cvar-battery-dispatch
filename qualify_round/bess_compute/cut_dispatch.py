"""Exact scenario MPC with compact full-risk cuts and a vectorized extensive benchmark."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import highspy
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / 'sci_ready/fast_scheduling'
for folder in (PREVIOUS, PREVIOUS / 'dependencies', PREVIOUS / 'dependencies/pilot_work'):
    sys.path.insert(0, str(folder))

from followup_mipspeed.modes import full_score
from pilot_work.recourse_pilot import (
    CVAR_WEIGHT, DT, EFFICIENCY, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, IMPORT_LIMIT,
    MatrixBuilder, POWER, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, buy_tariff,
)

PEAK_WEIGHT = 1.5
PEAK_STEPS = 8
ABS_TOL = 0.002
REL_TOL = 1e-4
NUM_TOL = 3e-6
ETA = EFFICIENCY
LOSS = 1 - ETA * ETA


@dataclass
class Result:
    objective: float
    bound: float
    plan: np.ndarray
    elapsed: float
    solver_seconds: float
    calls: int
    columns: int
    rows: int
    status: str
    cuts: int = 0
    persistent: bool = False

    @property
    def tight(self):
        return self.objective - self.bound <= max(ABS_TOL, REL_TOL * abs(self.objective)) + NUM_TOL


@dataclass
class Window:
    net: np.ndarray
    prices: np.ndarray
    initial: float
    capacity: float
    limit: float
    mode: np.ndarray

    @classmethod
    def make(cls, net, timestamps, initial, capacity=200, limit=IMPORT_LIMIT):
        return cls(net, buy_tariff(timestamps), initial, capacity, limit, (net < 0).any(axis=0))

    @property
    def h(self):
        return len(self.prices)

    @property
    def offset(self):
        return float(DT * (self.net.mean(axis=0) @ self.prices))

    def idle(self):
        return np.column_stack([np.zeros(self.h), np.zeros(self.h), np.full(self.h, self.initial)])

    def base_cost(self, plan):
        grid = self.net + (plan[:, 0] - plan[:, 1])
        reverse = np.maximum(-grid, 0.)
        excess = np.maximum(grid - self.limit, 0.)
        total = DT * (reverse + excess).sum(axis=1)
        peak = reverse[:, :PEAK_STEPS].max(axis=1)
        trade = DT * (np.maximum(grid, 0.) * self.prices - reverse * EXPORT_PRICE).sum(axis=1).mean()
        return (
            trade + DT * THROUGHPUT_WEIGHT * (plan[:, :2].sum())
            + TERMINAL_WEIGHT * abs(plan[-1, 2] - self.capacity / 2)
            + EXPECTED_LOSS_WEIGHT * total.mean()
            + CVAR_WEIGHT * (tail_weights(total) @ total) + PEAK_WEIGHT * (tail_weights(peak) @ peak)
        )

    def encode(self, plan):
        charge, discharge, energy = plan.T
        return np.column_stack([ETA * charge - discharge / ETA, charge - discharge,
                                energy, charge + discharge, charge > 1e-8]).ravel()

    def decode(self, values):
        rate = values[:5 * self.h].reshape(self.h, 5)[:, 0]
        charge = np.maximum(rate, 0) / ETA
        discharge = ETA * np.maximum(-rate, 0)
        states = self.initial + np.cumsum(DT * rate)
        return np.column_stack((charge, discharge, states))


def tail_weights(values):
    """Extreme upper-tail weights for the full original equal-probability sample."""
    count = TAIL_MASS * len(values)
    whole = int(np.floor(count + 1e-12))
    fraction = max(count - whole, 0.)
    order = np.argsort(-values, kind='stable')
    weights = np.zeros(len(values))
    weights[order[:whole]] = 1. / count
    if fraction > 1e-12:
        weights[order[whole]] = fraction / count
    return weights


def canonical_plan(window, hint):
    if hint is None:
        return window.idle()
    plan = hint.copy()
    charge, discharge = plan[:, 0], plan[:, 1]
    states = window.initial + np.cumsum(DT * (ETA * charge - discharge / ETA))
    if states.min() < .1 * window.capacity - 5e-7 or states.max() > .9 * window.capacity + 5e-7:
        return window.idle()
    plan[:, 2] = states
    return plan


def core_lp(window, *, integral, epigraphs=0):
    """Common energy state and strengthened signed-rate mode hull."""
    model = MatrixBuilder()
    h = window.h
    for t in range(h):
        energy, power, state, through, bits = [
            model.variable(-POWER / ETA, POWER * ETA), model.variable(-POWER, POWER, DT * window.prices[t]),
            model.variable(.1 * window.capacity, .9 * window.capacity),
            model.variable(cost=DT * THROUGHPUT_WEIGHT),
            model.variable(0, int(window.mode[t]), integer=integral and bool(window.mode[t])),
        ]
        equality = [(state, 1), (energy, -DT)]
        rhs = window.initial if t == 0 else 0
        if t:
            equality.append((state - 5, -1))
        model.constraint(equality, lower=rhs, upper=rhs)
        model.constraint([(power, 1), (energy, -1 / ETA)], lower=0)
        model.constraint([(power, 1), (energy, -ETA)], lower=0)
        model.constraint([(through, 1), (energy, -1 / ETA)], lower=0)
        model.constraint([(through, 1), (energy, ETA)], lower=0)
        if window.mode[t]:
            discharge_span = POWER * (1 / ETA ** 2 - 1)
            charge_span = POWER * LOSS
            model.constraint([(power, 1), (energy, -1 / ETA), (bits, discharge_span)],
                             upper=discharge_span)
            model.constraint([(power, 1), (energy, -ETA), (bits, -charge_span)], upper=0)
            model.constraint([(through, 1), (power, -(1 + ETA ** 2) / LOSS), (energy, 2 * ETA / LOSS)],
                             lower=0)
    deviation = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(deviation, 1), (state, -1)], lower=-window.capacity * .5)
    model.constraint([(deviation, 1), (state, 1)], lower=window.capacity * .5)
    for _ in range(epigraphs):
        model.variable(cost=1)
    return model.build(window.offset)


def highs_model(mip_rel_gap=None):
    solver = highspy.Highs()
    options = dict(output_flag=False, threads=1, random_seed=2026,
                   mip_rel_gap=REL_TOL if mip_rel_gap is None else mip_rel_gap,
                   mip_abs_gap=ABS_TOL, mip_feasibility_tolerance=1e-7,
                   primal_feasibility_tolerance=1e-8, dual_feasibility_tolerance=1e-8)
    for name, value in options.items():
        status = solver.setOptionValue(name, value)
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Unable to set HiGHS option {name}")
    return solver


def elapsed_run(solver, start, budget):
    left = budget - (perf_counter() - start)
    if left <= .0002:
        return None, -np.inf, 0., "Time budget exhausted before solve"
    # HiGHS 1.16 reports a cumulative timer across run() calls on this instance.
    solver.setOptionValue('time_limit', solver.getRunTime() + max(.00015, left - .00005))
    before = perf_counter()
    solver.run()
    elapsed = perf_counter() - before
    info = solver.getInfo()
    result = solver.getSolution()
    status = solver.getModelStatus()
    feasible = int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible)
    values = np.asarray(result.col_value) if result.value_valid and feasible else None
    # The caller identifies the model explicitly and avoids copying the LP on the timing path.
    return values, info, elapsed, solver.modelStatusToString(status)


def valid_lower(info, status, is_mip):
    if not getattr(info, 'valid', False):
        return -np.inf
    if is_mip:
        return float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else -np.inf
    if status == 'Optimal':
        return float(info.objective_function_value)
    return -np.inf


def incumbent(window, values, best_plan, upper):
    if values is None:
        return best_plan, upper
    plan = window.decode(values)
    tol = 2e-5
    if (abs(plan[:, :2]).max() <= POWER + tol and plan[:, 2].min() >= .1 * window.capacity - tol
            and plan[:, 2].max() <= .9 * window.capacity + tol):
        objective = window.base_cost(plan)
        if objective < upper:
            return plan, objective
    return best_plan, upper


@dataclass
class Oracle:
    window: Window
    grouped: bool = True
    group_size: int = 4
    perspective: bool = True

    @property
    def epigraph_count(self):
        return (int(np.ceil(self.window.h / self.group_size)) if self.grouped else 1) + 2

    def evaluate(self, x):
        """For each term return its value, gradient and affine intercept."""
        w = self.window
        core = x[:5 * w.h].reshape(w.h, 5)
        rates, powers, _, _, modes = core.T
        export_flow = np.where(w.mode, powers, ETA * rates)
        direct = -w.net - export_flow
        choice = (direct > 0)
        exports = np.maximum(direct, 0.)
        go = np.zeros((len(w.net), w.h, 5))
        go[..., 0] = -ETA * choice * ~w.mode
        go[..., 1] = -choice.astype(float) * w.mode
        if self.perspective:
            other = (ETA * ETA * powers - ETA * rates) / LOSS + w.net * (modes - 1.)
            other[:, ~w.mode] = -np.inf
            other[w.net >= POWER] = -np.inf
            use = other > exports
            exports[use] = other[use]
            go[..., 0][use] = -ETA / LOSS
            go[..., 1][use] = ETA * ETA / LOSS
            go[..., 4][use] = w.net[use]
        imports = np.maximum(w.net + powers - w.limit, 0.)
        gi = np.zeros_like(go)
        gi[..., 1] = imports > 0
        exported_weight = DT * (w.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
        imported_weight = DT * EXPECTED_LOSS_WEIGHT
        local_value = exports.mean(axis=0) * exported_weight + imports.mean(axis=0) * imported_weight
        local_grad = go.mean(axis=0) * exported_weight[:, None] + gi.mean(axis=0) * imported_weight
        sections = self.group_size if self.grouped else w.h
        starts = np.arange(0, w.h, sections)
        expected_values = np.add.reduceat(local_value, starts)
        expected_grads = np.zeros((len(starts), w.h, 5))
        for group, start in enumerate(starts):
            expected_grads[group, start:start + sections] = local_grad[start:start + sections]
        total = DT * (exports + imports).sum(axis=1)
        tm = tail_weights(total)
        total_risk_grad = DT * CVAR_WEIGHT * np.einsum('i,ijk->jk', tm, go + gi)
        psteps = min(PEAK_STEPS, w.h)
        lead = exports[:, :psteps]
        winners = np.argmax(lead, axis=1)
        rows = np.arange(len(lead))
        peak = lead[rows, winners]
        pm = tail_weights(peak)
        lead_risk_grad = np.zeros_like(total_risk_grad)
        np.add.at(lead_risk_grad, winners, go[rows, winners] * (PEAK_WEIGHT * pm[:, None]))
        values = np.r_[expected_values, CVAR_WEIGHT * (tm @ total), PEAK_WEIGHT * (pm @ peak)]
        grads = np.concatenate((expected_grads, total_risk_grad[None], lead_risk_grad[None])).reshape(len(values), -1)
        return values, grads, values - grads @ core.ravel()


def append_support(solver, oracle_values, core_columns, keep, seen):
    values, gradients, intercepts = oracle_values
    data, indices, pointers, rhs = [], [], [0], []
    for idx in np.flatnonzero(keep):
        gradient = gradients[idx]
        intercept = intercepts[idx]
        active = np.flatnonzero(np.abs(gradient) > 1e-12)
        identity = (int(idx), np.round(gradient[active], 10).tobytes(), active.tobytes(), round(intercept, 10))
        if identity in seen:
            continue
        seen.add(identity)
        indices.extend(np.r_[active, core_columns + idx])
        data.extend(np.r_[-gradient[active], 1.])
        pointers.append(len(indices))
        rhs.append(intercept)
    if rhs:
        solver.addRows(len(rhs), np.asarray(rhs), np.full(len(rhs), np.inf),
                       len(indices), np.asarray(pointers, dtype=np.int32),
                       np.asarray(indices, dtype=np.int32), np.asarray(data))
    return len(rhs)


def cut_solve(window, *, budget=1.25, hint=None, method='cuts', start=None):
    if start is None:
        start = perf_counter()
    h = window.h
    grouped = method != 'aggregate_cut'
    adaptive = method == 'adaptive_cuts'
    oracle = Oracle(window, grouped=grouped)
    lp = core_lp(window, integral=not adaptive, epigraphs=oracle.epigraph_count)
    solver = highs_model()
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to build the compact master")
    if adaptive:
        solver.setOptionValue('solver', 'simplex')
        solver.setOptionValue('simplex_strategy', 1)
    core_columns = 5 * h + 1
    epigraphs = np.arange(core_columns, lp.num_col_)
    keep = np.full(len(epigraphs), True)
    seen = set()
    best = canonical_plan(window, hint)
    upper = window.base_cost(best)
    initial_support = oracle.evaluate(window.encode(best))
    appended = append_support(solver, initial_support, core_columns, keep, seen)
    # Zero mode and two midrange seeds give initial lower slopes only, so these need not obey SOC.
    for power in (-35., 35.) if grouped else ():
        seeds = window.encode(np.tile([max(power, 0.), max(-power, 0.), window.initial], (h, 1)))
        appended += append_support(solver, oracle.evaluate(seeds), core_columns, keep, seen)
    spent = 0.
    count = 0
    lower = -np.inf
    status = "No solve"
    integral = not adaptive and window.mode.any()
    promoted = np.array([], dtype=np.int32)
    while count < 70:
        if integral:
            start_x = window.encode(best)
            start_e = oracle.evaluate(start_x)[0]
            start_var = np.r_[np.arange(5 * h), epigraphs].astype(np.int32)
            solver.setSolution(len(start_var), start_var, np.r_[start_x, start_e])
        values, info, seconds, status = elapsed_run(solver, start, budget)
        count += int(seconds > 0)
        spent += seconds
        current = valid_lower(info, status, integral)
        if current > lower:
            lower = current
        best, upper = incumbent(window, values, best, upper)
        if values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL:
            break
        values_at = oracle.evaluate(values)
        error = values_at[0] - values[epigraphs]
        added = append_support(solver, values_at, core_columns, error > .000001, seen)
        appended += added
        if added:
            if not integral:
                solver.setOptionValue('presolve', 'off')
            continue
        if adaptive:
            plan = values[:5 * h].reshape(h, 5)
            defect = plan[:, 1] - np.maximum(ETA * plan[:, 0], plan[:, 0] / ETA)
            defect[~window.mode] = 0
            mode_columns = np.flatnonzero(defect > .000001) * 5 + 4
            new = np.setdiff1d(mode_columns, promoted).astype(np.int32)
            if not len(new):
                break
            # Restore only the modes that cause nonphysical power in the tight LP model.
            promoted = np.union1d(promoted, new).astype(np.int32)
            solver.setOptionValue('presolve', 'on')
            solver.changeColsIntegrality(len(new), new,
                                         np.full(len(new), int(highspy.HighsVarType.kInteger), dtype=np.uint8))
            integral = True
        else:
            break
    verify_interval(lower, upper)
    return Result(upper, min(lower, upper), best, perf_counter() - start, spent, count,
                  lp.num_col_, solver.getNumRow(), status, appended, True)


def verify_interval(lower, upper):
    if lower > upper + 1e-4:
        raise ArithmeticError(f"Inconsistent objective bracket {lower} > {upper}")

class SparseRows:
    """Append vectorized blocks of rows to an existing small structural LP."""

    def __init__(self, core):
        self.core = core
        self.row_lb = [np.asarray(core.row_lower_)]
        self.row_ub = [np.asarray(core.row_upper_)]
        self.col_lb = [np.asarray(core.col_lower_)]
        self.col_ub = [np.asarray(core.col_upper_)]
        self.cost = [np.asarray(core.col_cost_)]
        self.indices = []
        self.values = []
        self.rows = []
        self.ncol = core.num_col_
        self.nrow = core.num_row_
        self.matrix = csr_matrix((core.a_matrix_.value_, core.a_matrix_.index_, core.a_matrix_.start_),
                                 shape=(core.num_row_, core.num_col_))

    def variables(self, objective):
        weights = np.atleast_1d(np.asarray(objective, dtype=float))
        count = len(weights)
        self.col_lb.append(np.zeros(count))
        self.col_ub.append(np.full(count, np.inf))
        self.cost.append(weights)
        columns = np.arange(self.ncol, self.ncol + count, dtype=np.int32)
        self.ncol += count
        return columns

    def row_bounds(self, count, lower, upper):
        rows = np.arange(self.nrow, self.nrow + count, dtype=np.int32)
        self.row_lb.append(np.broadcast_to(lower, (count,)))
        self.row_ub.append(np.broadcast_to(upper, (count,)))
        self.nrow += count
        return rows

    def append(self, rows, columns, coeff):
        self.rows.append(np.asarray(rows, dtype=np.int32))
        self.indices.append(np.broadcast_to(np.asarray(columns, dtype=np.int32), (len(rows),)))
        self.values.append(np.broadcast_to(coeff, (len(rows),)))

    def build(self):
        base = self.matrix.tocoo()
        matrix = csr_matrix((np.concatenate([base.data, *self.values]),
                             (np.concatenate([base.row, *self.rows]),
                              np.concatenate([base.col, *self.indices]))), shape=(self.nrow, self.ncol))
        self.core.num_col_, self.core.num_row_ = self.ncol, self.nrow
        self.core.col_cost_ = np.concatenate(self.cost)
        self.core.col_lower_ = np.concatenate(self.col_lb)
        self.core.col_upper_ = np.concatenate(self.col_ub)
        self.core.row_lower_ = np.concatenate(self.row_lb)
        self.core.row_upper_ = np.concatenate(self.row_ub)
        self.core.integrality_ = list(self.core.integrality_) + [
            highspy.HighsVarType.kContinuous] * (self.ncol - len(self.core.integrality_))
        self.core.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        self.core.a_matrix_.start_ = matrix.indptr
        self.core.a_matrix_.index_ = matrix.indices
        self.core.a_matrix_.value_ = matrix.data
        return self.core


def extensive(window, integral, *, deduplicate=True):
    core = SparseRows(core_lp(window, integral=integral))
    if deduplicate:
        net, counts = np.unique(window.net, axis=0, return_counts=True)
    else:
        net, counts = window.net, np.ones(len(window.net), dtype=int)
    masses = counts / len(window.net)
    ids = np.arange(len(net), dtype=np.int32)
    total_threshold = core.variables(CVAR_WEIGHT)[0]
    peak_threshold = core.variables(PEAK_WEIGHT)[0]
    total_tails = core.variables(CVAR_WEIGHT * masses / TAIL_MASS)
    peak_tails = core.variables(PEAK_WEIGHT * masses / TAIL_MASS)
    path = core.row_bounds(len(net), 0., np.inf)
    core.append(path, np.full(len(net), total_threshold), 1)
    core.append(path, total_tails, 1)
    scenario_id, period = np.nonzero(net < POWER)
    ns = net[scenario_id, period]
    modes = window.mode[period]
    exports = core.variables(DT * masses[scenario_id] *
                             (window.prices[period] - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT))
    direct = core.row_bounds(len(period), -ns, np.inf)
    core.append(direct, exports, 1.)
    core.append(direct, 5 * period + modes, np.where(modes, 1., ETA))
    strengthening = core.row_bounds(int(modes.sum()), -ns[modes], np.inf)
    core.append(strengthening, exports[modes], 1.)
    core.append(strengthening, 5 * period[modes] + 1, -ETA ** 2 / LOSS)
    core.append(strengthening, 5 * period[modes], ETA / LOSS)
    core.append(strengthening, 5 * period[modes] + 4, -ns[modes])
    core.append(path[scenario_id], exports, -DT)
    lead = period < min(PEAK_STEPS, window.h)
    peak = core.row_bounds(int(lead.sum()), 0., np.inf)
    core.append(peak, np.full(int(lead.sum()), peak_threshold), 1.)
    core.append(peak, peak_tails[scenario_id[lead]], 1.)
    core.append(peak, exports[lead], -1.)
    scenario_id, period = np.nonzero(net + POWER > window.limit)
    if len(period):
        excess = core.variables(DT * masses[scenario_id] * EXPECTED_LOSS_WEIGHT)
        rows = core.row_bounds(len(period), net[scenario_id, period] - window.limit, np.inf)
        core.append(rows, excess, 1.)
        core.append(rows, 5 * period + 1, -1.)
        core.append(path[scenario_id], excess, -DT)
    return core.build()


def extensive_solve(window, *, budget=1.25, hint=None, method='matrix_screen', start=None):
    if start is None:
        start = perf_counter()
    screen = method in {'matrix_screen', 'matrix_ipm_screen', 'matrix_adaptive'}
    lp = extensive(window, not screen)
    solver = highs_model()
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to pass the vectorized model")
    if method == 'matrix_ipm_screen':
        solver.setOptionValue('solver', 'ipm')
    best = canonical_plan(window, hint)
    upper = window.base_cost(best)
    if window.mode.any() and not screen:
        x = window.encode(best)
        solver.setSolution(len(x), np.arange(len(x), dtype=np.int32), x)
    values, info, spent, status = elapsed_run(solver, start, budget)
    lower = valid_lower(info, status, bool(window.mode.any() and not screen))
    best, upper = incumbent(window, values, best, upper)
    calls = int(spent > 0)
    promoted = np.empty(0, dtype=np.int32)
    while (screen and window.mode.any() and values is not None and
           upper - lower > max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL):
        if method == 'matrix_adaptive':
            points = values[:5 * window.h].reshape(window.h, 5)
            defect = points[:, 1] - np.maximum(ETA * points[:, 0], points[:, 0] / ETA)
            periods = np.flatnonzero(window.mode & (defect > 3e-7))
        else:
            periods = np.flatnonzero(window.mode)
        active = np.setdiff1d(periods * 5 + 4, promoted).astype(np.int32)
        if not len(active):
            break
        promoted = np.union1d(promoted, active).astype(np.int32)
        solver.setOptionValue('solver', 'choose')
        solver.changeColsIntegrality(len(active), active,
                                     np.full(len(active), int(highspy.HighsVarType.kInteger), dtype=np.uint8))
        x = window.encode(best)
        solver.setSolution(len(x), np.arange(len(x), dtype=np.int32), x)
        values, info, t, second_status = elapsed_run(solver, start, budget)
        lower = max(lower, valid_lower(info, second_status, True))
        best, upper = incumbent(window, values, best, upper)
        calls += int(t > 0)
        spent += t
        status = f'{status} then {second_status}'
    verify_interval(lower, upper)
    return Result(upper, min(lower, upper), best, perf_counter() - start, spent, calls,
                  lp.num_col_, solver.getNumRow(), status)


METHODS = ('matrix_mip', 'matrix_screen', 'matrix_ipm_screen', 'matrix_adaptive', 'aggregate_cut', 'cuts', 'adaptive_cuts')


def solve(net, timestamps, initial, *, method, budget, hint=None, capacity=200., limit=IMPORT_LIMIT):
    start = perf_counter()
    window = Window.make(net, timestamps, initial, capacity, limit)
    if method in {'matrix_mip', 'matrix_screen', 'matrix_ipm_screen', 'matrix_adaptive'}:
        return extensive_solve(window, budget=budget, hint=hint, method=method, start=start)
    if method in {'aggregate_cut', 'cuts', 'adaptive_cuts'}:
        return cut_solve(window, budget=budget, hint=hint, method=method, start=start)
    raise ValueError(f"Unknown method {method!r}")


if __name__ == '__main__':
    tests = ((0, 16), (1, 34), (4, 16), (7, 24), (10, 31))
    with np.load(PREVIOUS / 'panel/site2.npz', allow_pickle=False) as frozen:
        for day, step in tests:
            net, timestamps = frozen['c4'][day, step], frozen['target'][day, step]
            window = Window.make(net, timestamps, 100.)
            for method in METHODS:
                r = solve(net, timestamps, 100., method=method, budget=1.25)
                np.testing.assert_allclose(r.objective, full_score(
                    net, window.prices, r.plan, 200., PEAK_STEPS, PEAK_WEIGHT), atol=1e-8, rtol=0)
                print(day, step, method, f'{r.elapsed:.4f}s', f'{r.objective:.3f}, {r.bound:.3f}',
                      r.calls, r.rows, r.cuts, r.status)
