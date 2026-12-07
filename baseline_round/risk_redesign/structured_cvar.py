"""Exact aggregated and bundled CVaR row separation for the existing master."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import highspy
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "marginal"))
import expected_cuts
from expected_cuts import exact_benders
from exact_benders import CUT_TOL, CVAR_WEIGHT, DT, ETA, LOSS, PEAK_STEPS, PEAK_WEIGHT, POWER, TAIL_MASS

MULTICUT = "risk_path_cuts"
AGGREGATE = "risk_dual_tail"
BUNDLED = "risk_bundle"
SCREENED = "risk_screened_tail"
PATH_SCAN = "risk_sparse_stage_path"
AGG_SCAN = "risk_sparse_stage_tail"
AGG_PREFIX = "risk_prefix_stage_tail"
SCREEN_PREFIX = "risk_prefix_screened_tail"
LIFT_SCAN = "risk_sparse_stage_selective_lift"


def weighted_tail(scores, mass):
    """Return original-array indices, dual masses, and the last selected loss."""
    order = np.argsort(-scores, kind="stable")
    cumulative = np.cumsum(mass[order])
    if cumulative[-1] < TAIL_MASS - 1e-14:
        raise ValueError("The evaluated sample has insufficient probability mass")
    end = min(int(np.searchsorted(cumulative, TAIL_MASS, side="left")), len(order) - 1)
    selected = order[:end + 1]
    weights = mass[selected].copy()
    weights[-1] = min(weights[-1], max(0., TAIL_MASS - np.sum(weights[:-1])))
    return selected, weights / TAIL_MASS, scores[selected[-1]]


def path_losses(window, net, values):
    core = values[:5 * window.h].reshape(window.h, 5)
    rates, powers, _, _, bits = core.T
    physical = -net - np.where(window.mode, powers, ETA * rates)
    perspective = (ETA**2 * powers - ETA * rates) / LOSS + net * (bits - 1.)
    perspective[:, ~window.mode] = -np.inf
    perspective[net >= POWER] = -np.inf
    choose_perspective = perspective > np.maximum(0., physical)
    choose_physical = (physical > 0.) & ~choose_perspective
    reverse = np.maximum(0., np.maximum(physical, perspective))
    raw_excess = net + powers - window.limit
    total = DT * (reverse + np.maximum(0., raw_excess)).sum(axis=1)
    lead = reverse[:, :PEAK_STEPS]
    pick = lead.argmax(axis=1)
    peak = lead[np.arange(len(net)), pick]
    return np.stack((total, peak)), pick, choose_physical, choose_perspective, raw_excess > 0.


class RiskCutPool:
    """A group of global lower supporting hyperplanes with stable deduplication."""

    def __init__(self, window, paths, mass, eta):
        self.window = window
        self.net = paths
        self.mass = mass
        self.eta = np.asarray(eta)
        self.linear_columns = np.arange(window.h)[:, None] * 5 + [0, 1, 4]
        self.max_abs = np.broadcast_to([POWER / ETA, POWER, 1.], (window.h, 3))
        self.seen = set()

    def gradients(self, metric, selected, data):
        _, pick, direct, perspective, excess = data
        n = self.net[selected]
        d, a, e = direct[selected], perspective[selected], excess[selected]
        if metric == 0:
            return DT * np.stack((
                -(ETA * (d & ~self.window.mode)) - (ETA / LOSS) * a,
                -(d & self.window.mode).astype(float) + (ETA**2 / LOSS) * a + e,
                n * a,
            ), axis=-1)
        times = pick[selected]
        d, a, n = d[np.arange(len(times)), times], a[np.arange(len(times)), times], n[np.arange(len(times)), times]
        mode = self.window.mode[times]
        return times, np.column_stack((
            -(ETA * (d & ~mode)) - (ETA / LOSS) * a,
            -(d & mode).astype(float) + (ETA**2 / LOSS) * a,
            n * a,
        ))

    def affine_support(self, metric, selected, weights, values, data):
        grad = np.zeros((self.window.h, 3))
        if metric == 0:
            grad = np.einsum("i,ijh->jh", weights, self.gradients(metric, selected, data))
        else:
            times, path_gradients = self.gradients(metric, selected, data)
            np.add.at(grad, times, weights[:, None] * path_gradients)
        # Do not let HiGHS discard a tiny coefficient without adjusting the
        # right-hand side. Widen by a valid box bound for the omitted terms.
        nonzero = np.abs(grad) > 1e-9
        cols = self.linear_columns[nonzero]
        slopes = grad[nonzero]
        intercept = data[0][metric, selected] @ weights - grad.ravel() @ values[self.linear_columns.ravel()]
        intercept -= np.abs(grad[~nonzero]) @ self.max_abs[~nonzero]
        return cols, slopes, intercept

    def candidate(self, identifier, cols, slopes, intercept, auxiliary, auxiliary_coef):
        signature = (identifier, cols.tobytes(), slopes.tobytes(), float(intercept),
                     tuple(auxiliary), tuple(auxiliary_coef))
        if signature in self.seen:
            return None
        self.seen.add(signature)
        return np.r_[cols, auxiliary], np.r_[-slopes, auxiliary_coef], intercept

    def supporting_row(self, metric, identifier, selected, weights, values, data, extra=()):
        cols, slopes, intercept = self.affine_support(metric, selected, weights, values, data)
        auxiliary = [self.eta[metric]] if not extra else [extra[0], self.eta[metric]]
        auxiliary_coef = [1.] if not extra else [1., extra[1]]
        return self.candidate(identifier, cols, slopes, intercept, auxiliary, auxiliary_coef)

    @staticmethod
    def install(solver, candidates):
        rows = [candidate for candidate in candidates if candidate is not None]
        if not rows:
            return 0
        columns, coefficients, intercepts = zip(*rows)
        starts = np.r_[0, np.cumsum([len(v) for v in columns])]
        cuts = csr_matrix((np.concatenate(coefficients), np.concatenate(columns), starts),
                          shape=(len(rows), solver.getNumCol()))
        status = solver.addRows(len(rows), np.array(intercepts), np.full(len(rows), np.inf),
                                cuts.nnz, cuts.indptr, cuts.indices, cuts.data)
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to append CVaR cuts")
        return len(rows)


class TailEnvelope(RiskCutPool):
    """An exact common CVaR epigraph per risk, with no path excess columns."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta)
        self.tail = np.empty(0, dtype=int)
        self.column_cost = np.empty(0)

    def evaluate(self, values):
        data = path_losses(self.window, self.net, values)
        tails = [weighted_tail(loss, self.mass) for loss in data[0]]
        return data, tails

    def separate(self, solver, values, *, promote=True):
        data, tails = self.evaluate(values)
        candidates = []
        for metric, (selected, weights, _) in enumerate(tails):
            if data[0][metric, selected] @ weights - values[self.eta[metric]] > CUT_TOL:
                candidates.append(self.supporting_row(metric, metric, selected, weights, values, data))
        return self.install(solver, candidates)


class ScreenedTailEnvelope(TailEnvelope):
    """Screen unevaluated paths against a certified upper loss envelope."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.anchor = None
        self.net_min = paths.min(axis=0)
        self.net_max = paths.max(axis=0)
        self.oracle_paths = 0
        self.oracle_queries = 0

    def drift(self, values):
        rate, power, _, _, mode = (
            values[:5 * self.window.h].reshape(self.window.h, 5) - self.anchor
        ).T
        direct = -np.where(self.window.mode, power, ETA * rate)
        perspective = ((ETA**2 * power - ETA * rate) / LOSS
                       + np.where(mode >= 0., self.net_max, self.net_min) * mode)
        perspective[~self.window.mode] = -np.inf
        reverse = np.maximum(0., np.maximum(direct, perspective))
        return np.array([DT * (reverse + np.maximum(0., power)).sum(),
                         reverse[:PEAK_STEPS].max()])

    def reset_anchor(self, values, losses):
        self.anchor = values[:5 * self.window.h].reshape(self.window.h, 5).copy()
        self.anchor_loss = losses.copy()
        self.order = np.argsort(-losses, axis=1, kind="stable")
        threshold = [np.searchsorted(np.cumsum(self.mass[o]), TAIL_MASS) + 1 for o in self.order]
        self.initial = np.maximum(np.array(threshold), 16)

    def evaluate(self, values):
        self.oracle_queries += 1
        size, horizon = self.net.shape
        if self.anchor is None:
            data, tails = super().evaluate(values)
            self.oracle_paths += size
            self.reset_anchor(values, data[0])
            return data, tails

        upper = self.anchor_loss + self.drift(values)[:, None]
        # A strict comparison also preserves the canonical order in tied tails.
        guard = 128 * np.finfo(float).eps * (1. + np.abs(upper).max())
        frontier = np.minimum(self.initial, size)
        evaluated = np.zeros(size, dtype=bool)
        loss = np.empty((2, size))
        time = np.empty(size, dtype=int)
        direct, perspective, excess = [np.empty((size, horizon), dtype=bool) for _ in range(3)]
        while True:
            pending = np.unique(np.r_[self.order[0, :frontier[0]], self.order[1, :frontier[1]]])
            new = pending[~evaluated[pending]]
            if len(new):
                fresh_loss, fresh_time, fresh_direct, fresh_perspective, fresh_excess = (
                    path_losses(self.window, self.net[new], values)
                )
                loss[:, new], time[new] = fresh_loss, fresh_time
                direct[new], perspective[new], excess[new] = fresh_direct, fresh_perspective, fresh_excess
                evaluated[new] = True
                self.oracle_paths += len(new)
            available = np.flatnonzero(evaluated)
            tails = []
            for metric in range(2):
                selection, weight, boundary = weighted_tail(loss[metric, available], self.mass[available])
                tails.append((available[selection], weight, boundary))
            if evaluated.all():
                self.reset_anchor(values, loss)
                return (loss, time, direct, perspective, excess), tails
            certified = upper[:, ~evaluated].max(axis=1) + guard < [t[2] for t in tails]
            if certified.all():
                return (loss, time, direct, perspective, excess), tails
            frontier[~certified] = np.minimum(size, 2 * frontier[~certified])


class SelectiveTailLift(TailEnvelope):
    """Disaggregate repeated supports only on a small fixed group of tail paths.

    At every added dual tail cut, install the matching path support for each
    lifted path that participates. These supports can then be recombined in
    future lower approximations of the same aggregate risk function.
    """

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False, limit=6):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        anchor = path_losses(window, paths, window.encode(window.idle()))[0]
        self.lift_column = np.full(anchor.shape, -1)
        self.kept = []
        columns = []
        for metric, loss in enumerate(anchor):
            ids, _, _ = weighted_tail(loss, mass)
            ids = ids[loss[ids] > CUT_TOL][:limit]
            self.kept.append(ids)
            added = np.arange(len(ids)) + first_tail + len(columns)
            columns.extend(added)
            self.lift_column[metric, ids] = added
        self.tail = np.array(columns, dtype=int)
        self.column_cost = np.zeros(len(self.tail))

    def separate(self, solver, values, *, promote=True):
        data, tails = self.evaluate(values)
        candidates = []
        for metric, (selected, weights, _) in enumerate(tails):
            path_cols = self.lift_column[metric, selected]
            lifted = path_cols >= 0
            violated = data[0][metric, selected] @ weights - values[self.eta[metric]] > CUT_TOL
            kept = self.kept[metric]
            own_violations = kept[data[0][metric, kept] - values[self.lift_column[metric, kept]] > CUT_TOL]
            if violated:
                cols, slopes, intercept = self.affine_support(
                    metric, selected[~lifted], weights[~lifted], values, data,
                )
                auxiliary = [self.eta[metric], *path_cols[lifted]]
                coefficients = [1., *-weights[lifted]]
                cut = self.candidate(metric, cols, slopes, intercept, auxiliary, coefficients)
                candidates.append(cut)
                if cut is not None:
                    own_violations = np.union1d(own_violations, selected[lifted])
            for path in own_violations:
                cols, slopes, intercept = self.affine_support(metric, np.array([path]), np.ones(1), values, data)
                candidates.append(self.candidate(
                    (metric, path), cols, slopes, intercept, [self.lift_column[metric, path]], [1.],
                ))
        return self.install(solver, candidates)


class RiskBundles(RiskCutPool):
    """Keep one VaR per metric and one weighted excess per deterministic bundle."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False, size=8):
        super().__init__(window, paths, mass, eta)
        anchor = path_losses(window, paths, window.encode(window.idle()))[0]
        order = np.argsort(-anchor, axis=1, kind="stable")
        self.member = np.empty_like(order)
        count = (len(paths) + size - 1) // size
        self.member[np.arange(2)[:, None], order] = np.arange(len(paths)) // size
        self.tail = first_tail + np.arange(2 * count).reshape(2, count)
        self.column_cost = np.repeat([CVAR_WEIGHT / TAIL_MASS, PEAK_WEIGHT / TAIL_MASS], count)

    def separate(self, solver, values, *, promote=True):
        data = path_losses(self.window, self.net, values)
        count = self.tail.shape[1]
        candidates = []
        for metric, membership in enumerate(self.member):
            shifted = data[0][metric] - values[self.eta[metric]]
            bound = np.bincount(membership, self.mass * np.maximum(0., shifted), minlength=count)
            for group in np.flatnonzero(bound - values[self.tail[metric]] > CUT_TOL):
                selected = np.flatnonzero((membership == group) & (shifted > 0.))
                weights = self.mass[selected]
                extra = (self.tail[metric, group], weights.sum())
                candidates.append(self.supporting_row(
                    metric, (metric, group), selected, weights, values, data, extra,
                ))
        return self.install(solver, candidates)


def solve(window, *, budget, start=None, method=MULTICUT):
    algorithm = {
        MULTICUT: exact_benders.PathRecourse,
        AGGREGATE: TailEnvelope,
        BUNDLED: RiskBundles,
        SCREENED: ScreenedTailEnvelope,
    }[method]
    with (patch.object(expected_cuts, "BLOCK", 1),
          patch.object(exact_benders, "PathRecourse", algorithm)):
        return expected_cuts.ordinary_cost_cuts(window, budget=budget, start=start)


def synergy(window, *, budget, start=None, method=PATH_SCAN):
    from prefix_direct import solve as marginal_solve

    marginal, risk = {
        PATH_SCAN: ("sparse_scan", exact_benders.PathRecourse),
        AGG_SCAN: ("sparse_scan", TailEnvelope),
        AGG_PREFIX: ("prefix_direct", TailEnvelope),
        SCREEN_PREFIX: ("prefix_direct", ScreenedTailEnvelope),
        LIFT_SCAN: ("sparse_scan", SelectiveTailLift),
    }[method]
    with patch.object(exact_benders, "PathRecourse", risk):
        return marginal_solve(window, budget=budget, start=start, method=marginal)
