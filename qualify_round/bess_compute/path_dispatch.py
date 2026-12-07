"""Exact marginal compilation plus separated full-path risk blocks for storage MPC.

The master has exact univariate marginal expectations. Every added path block is part
of the original full-scenario epigraph, with its original probability mass. The
lower bound remains valid before all paths are added. Physical candidate plans are
scored using all input trajectories.
"""
from __future__ import annotations
from time import perf_counter

import highspy
import numpy as np
from scipy.sparse import csr_matrix

from cut_dispatch import (
    ABS_TOL, CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS, NUM_TOL,
    PEAK_STEPS, PEAK_WEIGHT, POWER, REL_TOL, TAIL_MASS, Result, SparseRows, Window,
    canonical_plan, core_lp, elapsed_run, highs_model, incumbent, valid_lower, verify_interval,
)


def marginal_hinges(rows, threshold, masses, position, objective, cap, sign):
    """Compile each expected hinge from distinct active prefix coefficients."""
    order = np.argsort(-threshold, axis=0, kind='stable')
    knots = np.take_along_axis(threshold, order, axis=0)
    valid = knots > -cap
    weights = np.where(valid, masses[order] * objective, 0.)
    cumulative_weight = np.cumsum(weights, axis=0)
    intercept = np.cumsum(weights * np.where(valid, knots, 0.), axis=0)
    final = np.vstack([knots[:-1] != knots[1:], np.ones(knots.shape[1], dtype=bool)])
    k, t = np.nonzero(valid & final)
    if not len(k):
        return
    columns = rows.variables(np.ones(knots.shape[1]))
    bounds = rows.row_bounds(len(k), intercept[k, t], np.inf)
    rows.append(bounds, columns[t], 1.)
    rows.append(bounds, position[t], -sign[t] * cumulative_weight[k, t])


def compile_hull_exports(items, window, net, weights, export_weights):
    """Batch the exact marginal projection of the two-mode export hull."""
    t = np.flatnonzero(window.mode)
    if not len(t):
        return
    positions = t * 5
    charge_slots = items.variables(np.zeros(len(t)))
    discharge_slots = items.variables(np.zeros(len(t)))
    row = items.row_bounds(len(t), 0., 0.)
    items.append(row, charge_slots, LOSS)
    items.append(row, positions + 1, -1.)
    items.append(row, positions, ETA)
    row = items.row_bounds(len(t), 0., 0.)
    items.append(row, discharge_slots, LOSS)
    items.append(row, positions + 1, -ETA**2)
    items.append(row, positions, ETA)

    values = net[:, t]
    order = np.argsort(values, axis=0, kind='stable')
    n = np.take_along_axis(values, order, axis=0)
    p = weights[order] * export_weights[t]
    neg = n < 0.
    pos = (n >= 0.) & (n < POWER)
    w_neg, w_pos = np.where(neg, p, 0.), np.where(pos, p, 0.)
    moments_neg = np.cumsum(-n * w_neg, axis=0)
    count_neg = np.cumsum(w_neg, axis=0)
    # Always-active part of discharge on negative-load scenarios.
    linear = items.variables(np.ones(len(t)))
    row = items.row_bounds(len(t), moments_neg[-1], np.inf)
    items.append(row, linear, 1.)
    items.append(row, discharge_slots, -count_neg[-1])
    items.append(row, positions + 4, moments_neg[-1])

    last = np.vstack([n[:-1] != n[1:], np.ones(len(t), dtype=bool)])
    i, j = np.nonzero(neg & last)
    charging = items.variables(np.ones(len(t)))
    row = items.row_bounds(len(i), 0., np.inf)
    items.append(row, charging[j], 1.)
    items.append(row, charge_slots[j], count_neg[i, j])
    items.append(row, positions[j] + 4, -moments_neg[i, j])

    i, j = np.nonzero(pos & last)
    if len(i):
        discharging = items.variables(np.ones(len(t)))
        cumcount = np.cumsum(w_pos, axis=0)[i, j]
        cumload = np.cumsum(w_pos * n, axis=0)[i, j]
        row = items.row_bounds(len(i), -cumload, np.inf)
        items.append(row, discharging[j], 1.)
        items.append(row, discharge_slots[j], -cumcount)
        items.append(row, positions[j] + 4, -cumload)


def marginal_model(window, strong=False):
    """The four risk auxiliaries and marginal expectations use fixed column ordering."""
    items = SparseRows(core_lp(window, integral=False))
    energy_risk = items.variables(CVAR_WEIGHT)[0]
    peak_risk = items.variables(PEAK_WEIGHT)[0]
    net, counts = np.unique(window.net, axis=0, return_counts=True)
    weights = counts / len(window.net)
    slots = np.arange(window.h, dtype=np.int32) * 5
    export_positions = slots + window.mode
    export_slopes = -np.where(window.mode, 1., ETA)
    import_weights = np.full(window.h, DT * EXPECTED_LOSS_WEIGHT)
    export_weights = DT * (window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
    negative_load = -net.copy()
    if strong:
        negative_load[:, window.mode] = -np.inf
        compile_hull_exports(items, window, net, weights, export_weights)
    marginal_hinges(items, negative_load, weights, export_positions, export_weights, POWER, export_slopes)
    marginal_hinges(items, net - window.limit, weights, slots + 1, import_weights, POWER,
                    np.ones_like(slots))
    return items.build(), energy_risk, peak_risk, net, weights


def install(solver, columns_lb, columns_cost, row_lower, row_ids, col_ids, weights):
    n = len(columns_cost)
    if n:
        solver.addCols(n, np.array(columns_cost), np.array(columns_lb), np.full(n, np.inf),
                       0, np.zeros(n + 1, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
    nnz = len(weights)
    m = len(row_lower)
    if m:
        matrix = csr_matrix((weights, (row_ids, col_ids)), shape=(m, solver.getNumCol()))
        if solver.addRows(m, np.asarray(row_lower), np.full(m, np.inf),
                          nnz, matrix.indptr, matrix.indices, matrix.data) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to append a full-risk scenario block")


def install_blocks(solver, window, net, masses, ids, energy_risk, peak_risk, *,
                   perspective=True, include_energy=True, include_peak=True):
    """Batch the selected whole-path epigraphs in the current HiGHS instance."""
    net = net[ids] if include_energy else net[ids, :PEAK_STEPS]
    masses = masses[ids]
    offset = solver.getNumCol()
    columns_cost, row_lower, row_ids, col_ids, weights = [], [], [], [], []

    def new_columns(cost):
        start = offset + len(columns_cost)
        columns_cost.extend(cost)
        return np.arange(start, start + len(cost), dtype=np.int32)

    def rows(count, lower):
        start = len(row_lower)
        row_lower.extend(np.broadcast_to(lower, (count,)))
        return np.arange(start, start + count, dtype=np.int32)

    def append(row, col, value):
        row_ids.extend(row)
        col_ids.extend(np.broadcast_to(col, row.shape))
        weights.extend(np.broadcast_to(value, row.shape))

    if include_energy:
        total_tail = new_columns(CVAR_WEIGHT * masses / TAIL_MASS)
        total = rows(len(net), 0.)
        append(total, total_tail, 1.)
        append(total, energy_risk, 1.)
    if include_peak:
        peak_tail = new_columns(PEAK_WEIGHT * masses / TAIL_MASS)
    path, period = np.nonzero(net < POWER)
    modes = window.mode[period]
    exports = new_columns(np.zeros(len(path)))
    direct = rows(len(path), -net[path, period])
    append(direct, exports, 1.)
    append(direct, 5 * period + modes, np.where(modes, 1., ETA))
    if perspective and modes.any():
        strong = rows(int(modes.sum()), -net[path[modes], period[modes]])
        append(strong, exports[modes], 1.)
        append(strong, 5 * period[modes], ETA / LOSS)
        append(strong, 5 * period[modes] + 1, -ETA ** 2 / LOSS)
        append(strong, 5 * period[modes] + 4, -net[path[modes], period[modes]])
    if include_peak:
        lead = period < PEAK_STEPS
        peak = rows(int(lead.sum()), 0.)
        append(peak, peak_risk, 1.)
        append(peak, peak_tail[path[lead]], 1.)
        append(peak, exports[lead], -1.)
    if include_energy:
        append(total[path], exports, -DT)
        path, period = np.nonzero(net + POWER > window.limit)
        if len(period):
            excess = new_columns(np.zeros(len(path)))
            its = rows(len(path), net[path, period] - window.limit)
            append(its, excess, 1.)
            append(its, 5 * period + 1, -1.)
            append(total[path], excess, -DT)
    install(solver, np.zeros(len(columns_cost)), columns_cost, row_lower, row_ids, col_ids, weights)


def separated_blocks(solver, window, net, masses, e, p, vare, varp):
    both = np.intersect1d(e, p)
    only_energy = np.setdiff1d(e, both)
    only_peak = np.setdiff1d(p, both)
    if len(both):
        install_blocks(solver, window, net, masses, both, vare, varp)
    if len(only_energy):
        install_blocks(solver, window, net, masses, only_energy, vare, varp, include_peak=False)
    if len(only_peak):
        install_blocks(solver, window, net, masses, only_peak, vare, varp, include_energy=False)


def exact_losses(window, net, trial, perspective=True):
    rates, powers, _, _, modes = trial.reshape(window.h, 5).T
    x = np.where(window.mode, powers, ETA * rates)
    reverse = np.maximum(-net - x, 0.)
    if perspective:
        ph = (ETA ** 2 * powers - ETA * rates) / LOSS + net * (modes - 1)
        ph[:, ~window.mode] = -np.inf
        ph[net >= POWER] = -np.inf
        reverse = np.maximum(reverse, ph)
    excess = np.maximum(net + powers - window.limit, 0.)
    return DT * (reverse + excess).sum(axis=1), reverse[:, :PEAK_STEPS].max(axis=1)


def tail_ids(scores, masses):
    order = np.argsort(-scores, kind='stable')
    endpoint = int(np.searchsorted(np.cumsum(masses[order]), TAIL_MASS - 1e-12))
    return order[:endpoint + 1]


def block_solver(window, *, hint=None, budget=1.25, method='path_blocks', start=None):
    if start is None:
        start = perf_counter()
    strong = method in {'path_hull', 'path_hull_top', 'hull_full', 'path_split'}
    split = method == 'path_split'
    lp, vare, varp, net, masses = marginal_model(window, strong=strong)
    solver = highs_model()
    solver.passModel(lp)
    solver.setOptionValue('simplex_strategy', 1)
    solver.setOptionValue('solver', 'simplex')
    best = canonical_plan(window, hint)
    upper = window.base_cost(best)
    lower = -np.inf
    best_code = window.encode(best)
    existing = np.zeros(len(net), dtype=bool)
    peak_existing = existing.copy()
    if method in {'compiled_full', 'hull_full'}:
        energy_ids = peak_ids = np.arange(len(net))
    else:
        energy, peak = exact_losses(window, net, best_code)
        energy_ids, peak_ids = tail_ids(energy, masses), tail_ids(peak, masses)
    if split:
        separated_blocks(solver, window, net, masses, energy_ids, peak_ids, vare, varp)
        existing[energy_ids] = True
        peak_existing[peak_ids] = True
    else:
        chosen = np.union1d(energy_ids, peak_ids)
        install_blocks(solver, window, net, masses, chosen, vare, varp)
        existing[chosen] = True
        peak_existing[chosen] = True
    spent = 0.
    calls = 0
    promoted = np.empty(0, dtype=np.int32)
    status = 'No solve'
    while calls < 48:
        if len(promoted):
            x = window.encode(best)
            solver.setSolution(len(x), np.arange(len(x), dtype=np.int32), x)
        values, info, t, status = elapsed_run(solver, start, budget)
        spent += t
        calls += int(t > 0)
        lower = max(lower, valid_lower(info, status, bool(len(promoted))))
        best, upper = incumbent(window, values, best, upper)
        if values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL:
            break
        energy, peak = exact_losses(window, net, values[:5 * window.h])
        if split:
            e = np.flatnonzero(~existing & (energy > values[vare] + 1e-7))
            p = np.flatnonzero(~peak_existing & (peak > values[varp] + 1e-7))
            if len(e) or len(p):
                separated_blocks(solver, window, net, masses, e, p, vare, varp)
                existing[e] = True
                peak_existing[p] = True
                solver.setOptionValue('presolve', 'off' if not len(promoted) else 'on')
                continue
            chosen = np.empty(0, dtype=np.int32)
        elif method in {'path_blocks_top', 'path_hull_top'}:
            a = tail_ids(energy, masses)
            b = tail_ids(peak, masses)
            chosen = np.union1d(a[(energy[a] > values[vare] + 1e-7) & ~existing[a]],
                                b[(peak[b] > values[varp] + 1e-7) & ~existing[b]])
        else:
            chosen = np.flatnonzero(~existing & ((energy > values[vare] + 1e-7) |
                                                 (peak > values[varp] + 1e-7)))
        if len(chosen):
            install_blocks(solver, window, net, masses, chosen, vare, varp)
            solver.setOptionValue('presolve', 'off' if not len(promoted) else 'on')
            existing[chosen] = True
            peak_existing[chosen] = True
            continue
        defect = values[1:5 * window.h:5] - np.maximum(
            ETA * values[:5 * window.h:5], values[:5 * window.h:5] / ETA)
        additional = np.setdiff1d(np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4, promoted)
        additional = additional.astype(np.int32)
        if not len(additional):
            break
        solver.setOptionValue('presolve', 'on')
        solver.setOptionValue('solver', 'choose')
        solver.changeColsIntegrality(len(additional), additional,
                                      np.full(len(additional), int(highspy.HighsVarType.kInteger), dtype=np.uint8))
        promoted = np.union1d(promoted, additional)
    verify_interval(lower, upper)
    return Result(upper, min(lower, upper), best, perf_counter() - start, spent, calls,
                  solver.getNumCol(), solver.getNumRow(), status, int((existing | peak_existing).sum()), True)
