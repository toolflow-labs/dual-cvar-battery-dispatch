"""Exact lower bounds with lazy marginal support rows and lazy complete-path risk."""

from __future__ import annotations

from time import perf_counter

import highspy
import numpy as np
from scipy.sparse import csr_matrix

from scenario_scale import COMPUTE  # Establish the common solver source paths.
from cut_dispatch import (
    ABS_TOL, ETA, NUM_TOL, REL_TOL, Result, canonical_plan, core_lp, elapsed_run,
    highs_model, incumbent, valid_lower, verify_interval,
)
from path_dispatch import exact_losses, install_blocks, marginal_model, tail_ids


class MarginPool:
    """One maximally violated support per expected-hinge epigraph per iteration."""

    def __init__(self, window, lp):
        matrix = csr_matrix(
            (lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
            shape=(lp.num_row_, lp.num_col_),
        )
        lower = np.asarray(lp.row_lower_)
        upper = np.asarray(lp.row_upper_)
        core_rows = core_lp(window, integral=False).num_row_
        candidates = np.flatnonzero(np.isposinf(upper) & (np.arange(len(lower)) >= core_rows))
        epigraph = matrix.indices[matrix.indptr[candidates + 1] - 1]
        assert np.all(matrix.data[matrix.indptr[candidates + 1] - 1] == 1.)
        occurrences = np.bincount(epigraph, minlength=lp.num_col_)
        self.epigraphs = epigraph[occurrences[epigraph] > 1]
        cut_rows = candidates[occurrences[epigraph] > 1]
        self.matrix = matrix[cut_rows]
        self.lower = lower[cut_rows]
        self.installed = np.zeros(len(cut_rows), dtype=bool)
        self.positions = np.arange(len(cut_rows), dtype=np.int32)
        self.group_count = lp.num_col_
        self.column_count = lp.num_col_
        keep = np.ones(lp.num_row_, dtype=bool)
        keep[cut_rows] = False
        reduced = matrix[keep]
        lp.num_row_ = reduced.shape[0]
        lp.row_lower_ = lower[keep]
        lp.row_upper_ = upper[keep]
        lp.a_matrix_.start_ = reduced.indptr
        lp.a_matrix_.index_ = reduced.indices
        lp.a_matrix_.value_ = reduced.data

    def seed(self, solver, window, plan):
        warm = np.zeros(self.column_count)
        warm[:5 * window.h] = window.encode(plan)
        # The projected charge and discharge variables precede their epigraphs.
        first = 5 * window.h + 3
        active = np.flatnonzero(window.mode)
        count = len(active)
        warm[first:first + count] = plan[active, 0]
        warm[first + count:first + 2 * count] = plan[active, 1]
        self.separate(solver, warm)

    def separate(self, solver, values):
        if self.installed.all():
            return 0
        violations = self.lower - self.matrix @ values[:self.column_count]
        violations[self.installed] = -np.inf
        maxima = np.full(self.group_count, -np.inf)
        np.maximum.at(maxima, self.epigraphs, violations)
        contenders = (violations > 1e-7) & (violations == maxima[self.epigraphs])
        selected = np.full(self.group_count, len(violations))
        np.minimum.at(selected, self.epigraphs[contenders], self.positions[contenders])
        chosen = selected[selected < len(violations)]
        if not len(chosen):
            return 0
        block = self.matrix[chosen]
        ok = solver.addRows(
            block.shape[0], self.lower[chosen], np.full(len(chosen), np.inf),
            block.nnz, block.indptr, block.indices, block.data,
        )
        if ok != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to append marginal supports")
        self.installed[chosen] = True
        return len(chosen)


def lazy_hull(window, *, budget=1.25, hint=None, start=None):
    if start is None:
        start = perf_counter()
    lp, vare, varp, net, masses = marginal_model(window, strong=True)
    margins = MarginPool(window, lp)
    solver = highs_model()
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to pass the initial model")
    solver.setOptionValue("solver", "simplex")
    solver.setOptionValue("simplex_strategy", 1)
    best = canonical_plan(window, hint)
    upper = window.base_cost(best)
    lower = -np.inf
    margins.seed(solver, window, best)
    energy, peak = exact_losses(window, net, window.encode(best))
    selected = np.union1d(tail_ids(energy, masses), tail_ids(peak, masses))
    include = np.zeros(len(net), dtype=bool)
    include[selected] = True
    install_blocks(solver, window, net, masses, selected, vare, varp)
    calls = 0
    spent = 0.
    promoted = np.empty(0, dtype=np.int32)
    status = "No solve"
    while calls < 48:
        if len(promoted):
            warm = window.encode(best)
            solver.setSolution(len(warm), np.arange(len(warm), dtype=np.int32), warm)
        values, info, t, status = elapsed_run(solver, start, budget)
        calls += int(t > 0)
        spent += t
        lower = max(lower, valid_lower(info, status, bool(len(promoted))))
        best, upper = incumbent(window, values, best, upper)
        if (
            values is None or upper - lower <= max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
            or perf_counter() - start >= budget
        ):
            break
        added = margins.separate(solver, values)
        trial = values[:5 * window.h]
        energy, peak = exact_losses(window, net, trial)
        selected = np.flatnonzero(~include & (
            (energy > values[vare] + 1e-7) | (peak > values[varp] + 1e-7)
        ))
        if len(selected):
            install_blocks(solver, window, net, masses, selected, vare, varp)
            include[selected] = True
        if added or len(selected):
            solver.setOptionValue("presolve", "off" if not len(promoted) else "on")
            continue
        points = trial.reshape(window.h, 5)
        defect = points[:, 1] - np.maximum(ETA * points[:, 0], points[:, 0] / ETA)
        integral = np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4
        additional = np.setdiff1d(integral, promoted).astype(np.int32)
        if not len(additional):
            break
        solver.setOptionValue("presolve", "on")
        solver.setOptionValue("solver", "choose")
        solver.changeColsIntegrality(
            len(additional), additional,
            np.full(len(additional), int(highspy.HighsVarType.kInteger), dtype=np.uint8),
        )
        promoted = np.union1d(promoted, additional)
    verify_interval(lower, upper)
    return Result(
        upper, min(lower, upper), best, perf_counter() - start, spent, calls,
        solver.getNumCol(), solver.getNumRow(), status, int(include.sum()), True,
    )
