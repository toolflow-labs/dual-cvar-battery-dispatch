"""Disaggregated L-shaped baseline for native sample-average storage CVaR.

The master retains common battery decisions, the two VaR thresholds, and one
excess variable per original (or exactly repeated) path and risk term. It
eliminates each path recourse LP using its explicit extreme dual solution.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import highspy
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "deadline_round/strengthened"),
    str(ROOT / "advance_round/robustness"),
]

from paired_soc import add_soc_bounds
from cut_dispatch import (
    ABS_TOL, CVAR_WEIGHT, DT, ETA, LOSS, NUM_TOL, PEAK_STEPS, PEAK_WEIGHT,
    POWER, REL_TOL, TAIL_MASS, Result, elapsed_run, highs_model, incumbent,
    valid_lower, verify_interval,
)
from lazy_marginal import MarginPool
from path_dispatch import install, marginal_model
import lazy_marginal
import path_dispatch

CUT_TOL = 1e-7


class PathRecourse:
    """Closed-form recourse values and most violated affine Benders cuts."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        self.window = window
        self.net = paths
        self.eta = np.asarray(eta)
        self.tail = first_tail + np.arange(2 * len(paths)).reshape(2, -1)
        risk_weights = np.array([CVAR_WEIGHT, PEAK_WEIGHT])[:, None]
        self.column_cost = (risk_weights * mass / TAIL_MASS).ravel()
        self.linear_columns = np.arange(window.h)[:, None] * 5 + [0, 1, 4]
        self.seen = set()
        self.hybrid = hybrid
        self.full = np.zeros_like(self.tail, dtype=bool)
        self.violations = np.zeros_like(self.tail, dtype=np.int32)

    def losses(self, values):
        core = values[:5 * self.window.h].reshape(self.window.h, 5)
        rates, powers, _, _, bits = core.T
        physical_export = -self.net - np.where(self.window.mode, powers, ETA * rates)
        perspective = (ETA**2 * powers - ETA * rates) / LOSS + self.net * (bits - 1.)
        perspective[:, ~self.window.mode] = -np.inf
        perspective[self.net >= POWER] = -np.inf
        choose_perspective = perspective > np.maximum(0., physical_export)
        choose_physical = (physical_export > 0.) & ~choose_perspective
        reverse = np.maximum(0., np.maximum(physical_export, perspective))
        raw_excess = self.net + powers - self.window.limit
        excess_on = raw_excess > 0.
        total = DT * (reverse + np.maximum(0., raw_excess)).sum(axis=1)
        lead = reverse[:, :PEAK_STEPS]
        peak_t = lead.argmax(axis=1)
        peak = lead[np.arange(len(self.net)), peak_t]
        return (total, peak), peak_t, choose_physical, choose_perspective, excess_on

    def exact_block(self, solver, ids, metric):
        """Expose a repeatedly active recourse LP using its existing tail column."""
        net = self.net[ids] if metric == 0 else self.net[ids, :PEAK_STEPS]
        path, period = np.nonzero(net < POWER)
        mode = self.window.mode[period]
        active_net = net[path, period]
        lower, row_ids, col_ids, weights = [], [], [], []
        column_cost = []
        offset = solver.getNumCol()

        def rows(count, bounds):
            start = len(lower)
            lower.extend(np.broadcast_to(bounds, (count,)))
            return np.arange(start, start + count, dtype=np.int32)

        def cols(count):
            first = offset + len(column_cost)
            column_cost.extend(np.zeros(count))
            return np.arange(first, first + count, dtype=np.int32)

        def append(row, col, value):
            row_ids.extend(row)
            col_ids.extend(np.broadcast_to(col, row.shape))
            weights.extend(np.broadcast_to(value, row.shape))

        if metric == 1:
            first = rows(len(path), -active_net)
            append(first, self.eta[1], 1.)
            append(first, self.tail[1, ids[path]], 1.)
            append(first, 5 * period + mode, np.where(mode, 1., ETA))
            second = rows(int(mode.sum()), -active_net[mode])
            append(second, self.eta[1], 1.)
            append(second, self.tail[1, ids[path[mode]]], 1.)
            append(second, 5 * period[mode], ETA / LOSS)
            append(second, 5 * period[mode] + 1, -ETA**2 / LOSS)
            append(second, 5 * period[mode] + 4, -active_net[mode])
        else:
            total = rows(len(ids), 0.)
            append(total, self.eta[0], 1.)
            append(total, self.tail[0, ids], 1.)
            export = cols(len(path))
            first = rows(len(path), -active_net)
            append(first, export, 1.)
            append(first, 5 * period + mode, np.where(mode, 1., ETA))
            second = rows(int(mode.sum()), -active_net[mode])
            append(second, export[mode], 1.)
            append(second, 5 * period[mode], ETA / LOSS)
            append(second, 5 * period[mode] + 1, -ETA**2 / LOSS)
            append(second, 5 * period[mode] + 4, -active_net[mode])
            append(total[path], export, -DT)
            path, period = np.nonzero(net + POWER > self.window.limit)
            imported = cols(len(path))
            extra = rows(len(period), net[path, period] - self.window.limit)
            append(extra, imported, 1.)
            append(extra, 5 * period + 1, -1.)
            append(total[path], imported, -DT)
        install(solver, np.zeros(len(column_cost)), column_cost, lower, row_ids, col_ids, weights)
        self.full[metric, ids] = True
        return len(lower)

    def select(self, solver, values, losses, *, promote):
        error = np.array(losses) - values[self.eta, None] - values[self.tail]
        bad = (error > CUT_TOL) & ~self.full
        self.violations += bad
        added = 0
        if self.hybrid and promote:
            # Persistent violation identifies recourse that benefits from keeping
            # its exact primal LP instead of repeatedly discovering active cuts.
            for metric, threshold in enumerate((4, 2)):
                recurring = np.flatnonzero(bad[metric] & (self.violations[metric] >= threshold))
                if len(recurring):
                    limit = 6 if metric == 0 else 20
                    order = np.argsort(-error[metric, recurring], kind="stable")[:limit]
                    ids = recurring[order]
                    added += self.exact_block(solver, ids, metric)
                    bad[metric, ids] = False
        return added, [np.flatnonzero(row) for row in bad]

    def separate(self, solver, values, *, promote=True):
        losses, peak_t, direct, perspective, excess = self.losses(values)
        expanded, (energy_ids, peak_ids) = self.select(solver, values, losses, promote=promote)
        rows, cols, coefs, intercepts = [], [], [], []
        if len(energy_ids):
            n = self.net[energy_ids]
            d = direct[energy_ids]
            a = perspective[energy_ids]
            e = excess[energy_ids]
            grads = DT * np.stack((
                -(ETA * (d & ~self.window.mode)) - (ETA / LOSS) * a,
                -(d & self.window.mode).astype(float) + (ETA**2 / LOSS) * a + e,
                n * a,
            ), axis=-1)
            rhs = DT * ((-n * (d | a)) + (n - self.window.limit) * e).sum(axis=1)
            self.append_candidates(0, energy_ids, grads, self.linear_columns, rhs,
                                   rows, cols, coefs, intercepts)

        if len(peak_ids):
            time = peak_t[peak_ids]
            n = self.net[peak_ids, time]
            d, a = direct[peak_ids, time], perspective[peak_ids, time]
            grads = np.column_stack((
                -(ETA * (d & ~self.window.mode[time])) - (ETA / LOSS) * a,
                -(d & self.window.mode[time]).astype(float) + (ETA**2 / LOSS) * a,
                n * a,
            ))[:, None, :]
            rhs = -n * (d | a)
            self.append_candidates(1, peak_ids, grads, self.linear_columns[time, None, :], rhs,
                                   rows, cols, coefs, intercepts)

        if not intercepts:
            return expanded
        intercepts = np.concatenate(intercepts)
        cuts = csr_matrix(
            (np.concatenate(coefs), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(intercepts), solver.getNumCol()),
        )
        status = solver.addRows(len(intercepts), intercepts, np.full(len(intercepts), np.inf),
                                cuts.nnz, cuts.indptr, cuts.indices, cuts.data)
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to append exact path recourse cuts to master")
        return len(intercepts) + expanded

    def append_candidates(self, metric, ids, gradient, columns, constant,
                          rows, cols, coefs, rhs):
        x = np.broadcast_to(columns, gradient.shape).reshape(len(ids), -1)
        g = gradient.reshape(len(ids), -1)
        used = []
        for position, scenario in enumerate(ids):
            nonzero = g[position] != 0.
            key = (metric, scenario.item(), x[position, nonzero].tobytes(),
                   g[position, nonzero].tobytes(), constant[position].item())
            if key not in self.seen:
                self.seen.add(key)
                used.append(position)
        if not used:
            return
        start = sum(len(part) for part in rhs)
        chosen = np.arange(start, start + len(used), dtype=np.int32)
        nz_i, nz_j = np.nonzero(g[used])
        rows.extend((chosen, chosen, chosen[nz_i]))
        cols.extend((np.full(len(used), self.eta[metric]), self.tail[metric, ids[used]],
                     x[used][nz_i, nz_j]))
        coefs.extend((np.ones(len(used)), np.ones(len(used)), -g[used][nz_i, nz_j]))
        rhs.append(constant[used])


def solve(window, *, budget, start=None, method="benders"):
    if start is None:
        start = perf_counter()
    with (
        patch.object(path_dispatch, "core_lp", add_soc_bounds),
        patch.object(lazy_marginal, "core_lp", add_soc_bounds),
    ):
        lp, eta_energy, eta_peak, net, mass = marginal_model(window, strong=True)
        margins = MarginPool(window, lp)
    risk = PathRecourse(window, net, mass, [eta_energy, eta_peak], first_tail=lp.num_col_,
                        hybrid=method == "benders_primal_dual")
    solver = highs_model()
    solver.setOptionValue("solver", "simplex")
    solver.setOptionValue("simplex_strategy", 1)
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to load marginal/SOC master")
    tails = risk.tail.size
    if solver.addCols(tails, risk.column_cost, np.zeros(tails), np.full(tails, np.inf),
                      0, np.zeros(tails + 1, dtype=np.int32), np.empty(0, dtype=np.int32),
                      np.empty(0)) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to create one epigraph for each path and each risk")

    best = window.idle()
    upper = window.base_cost(best)
    lower = -np.inf
    margins.seed(solver, window, best)
    seed = np.r_[window.encode(best), np.zeros(solver.getNumCol() - 5 * window.h)]
    cuts = risk.separate(solver, seed, promote=False)
    calls = 0
    spent = 0.
    promoted = np.empty(0, dtype=np.int32)
    status = "No solve"
    while perf_counter() - start < budget:
        if len(promoted):
            warm = window.encode(best)
            solver.setSolution(len(warm), np.arange(len(warm), dtype=np.int32), warm)
        values, info, seconds, status = elapsed_run(solver, start, budget)
        calls += int(seconds > 0)
        spent += seconds
        lower = max(lower, valid_lower(info, status, bool(len(promoted))))
        best, upper = incumbent(window, values, best, upper)
        if (values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                or perf_counter() - start >= budget):
            break

        added = risk.separate(solver, values)
        cuts += added
        if margins.separate(solver, values) or added:
            solver.setOptionValue("presolve", "off" if not len(promoted) else "on")
            continue

        points = values[:5 * window.h].reshape(window.h, 5)
        defect = points[:, 1] - np.maximum(ETA * points[:, 0], points[:, 0] / ETA)
        violated = np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4
        modes = np.setdiff1d(violated, promoted).astype(np.int32)
        if not len(modes):
            break
        solver.setOptionValue("presolve", "on")
        solver.setOptionValue("solver", "choose")
        solver.changeColsIntegrality(
            len(modes), modes, np.full(len(modes), int(highspy.HighsVarType.kInteger), dtype=np.uint8),
        )
        promoted = np.union1d(promoted, modes)
    verify_interval(lower, upper)
    return Result(upper, min(lower, upper), best, perf_counter() - start, spent, calls,
                  solver.getNumCol(), solver.getNumRow(), status, cuts, True)
