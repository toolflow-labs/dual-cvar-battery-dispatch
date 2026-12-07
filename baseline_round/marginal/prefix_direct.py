"""Certified expectation separation without an eagerly generated row pool."""

from __future__ import annotations

from unittest.mock import patch

import highspy
import numpy as np

import expected_cuts
from expected_cuts import exact_benders
from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS,
    PEAK_WEIGHT, POWER, SparseRows,
)


class StagePool:
    """Shared sparse row insertion and epigraph layout for the stage oracles."""

    def __init__(self, window, lp, groups=1):
        self.window = window
        self.stage = np.arange(window.h)
        self.epigraphs = 5 * window.h + 1 + np.arange(groups * window.h)
        self.decisions = 5 * np.tile(self.stage, groups)[:, None] + [0, 1, 4]
        self.columns = np.c_[self.decisions, self.epigraphs].astype(np.int32)
        self.export_weight = DT * (window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
        self.import_weight = DT * EXPECTED_LOSS_WEIGHT
        self.seen = set()

    def seed(self, solver, window, plan):
        values = np.r_[window.encode(plan), np.zeros(solver.getNumCol() - 5 * window.h)]
        return self.separate(solver, values)

    def separate(self, solver, values):
        points = values[:5 * self.window.h].reshape(-1, 5)[:, [0, 1, 4]]
        cuts = self.supports(points)
        target = cuts[:, 0] + np.einsum("ij,ij->i", cuts[:, 1:], values[self.decisions])
        violated = np.flatnonzero(target - values[self.epigraphs] > 1e-7)
        keys = np.round(cuts[violated], decimals=10)
        selected = []
        for index, key in zip(violated, keys, strict=True):
            identity = (int(index), key.tobytes())
            if identity not in self.seen:
                selected.append(index)
                self.seen.add(identity)
        if not selected:
            return 0
        rows = cuts[selected]
        coefficients = np.c_[-rows[:, 1:], np.ones(len(rows))]
        nonzero = np.abs(coefficients) > 1e-12
        starts = np.r_[0, np.cumsum(nonzero.sum(axis=1))].astype(np.int32)
        status = solver.addRows(len(rows), rows[:, 0], np.full(len(rows), np.inf),
                                int(starts[-1]), starts, self.columns[selected][nonzero],
                                coefficients[nonzero])
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to add a stage support")
        return len(rows)


class ScanStagePool(StagePool):
    """Ordinary per-stage max-of-affine subgradient with sparse row insertion."""

    def supports(self, points):
        rate, power, mode = points.T
        net = self.window.net
        use_mode = self.window.mode
        direct = -net - np.where(use_mode, power, ETA * rate)
        mode_affine = (ETA**2 * power - ETA * rate) / LOSS + net * (mode - 1.)
        mode_affine[:, ~use_mode] = -np.inf
        mode_affine[net >= POWER] = -np.inf
        second = mode_affine > np.maximum(direct, 0.)
        first = (direct > 0.) & ~second
        imports = (net + power - self.window.limit) > 0.
        first_mass, second_mass = first.mean(axis=0), second.mean(axis=0)
        first_moment = (net * first).mean(axis=0)
        second_moment = (net * second).mean(axis=0)
        expected_import = imports.mean(axis=0)
        return np.column_stack((
            -self.export_weight * (first_moment + second_moment)
            + self.import_weight * ((net - self.window.limit) * imports).mean(axis=0),
            self.export_weight * (-ETA * first_mass * ~use_mode - ETA / LOSS * second_mass),
            self.export_weight * (-first_mass * use_mode + ETA**2 / LOSS * second_mass)
            + self.import_weight * expected_import,
            self.export_weight * second_moment,
        ))


class PrefixStagePool(StagePool):
    """Construct affine supports by querying weighted net-load prefixes."""

    def __init__(self, window, lp, split=False):
        super().__init__(window, lp, groups=3 if split else 1)
        self.split = split
        self.net = np.ascontiguousarray(np.sort(window.net, axis=0).T)
        self.paths = self.net.shape[1]
        self.moment = np.c_[np.zeros(window.h), np.cumsum(self.net, axis=1)] / self.paths
        self.h = window.h
        mode = window.mode
        negative = (self.net < 0.).sum(axis=1)
        self.negative = np.where(mode, negative, 0)
        self.maximum_rank = np.stack((
            np.where(mode, negative, self.paths),
            np.where(mode, (self.net < POWER).sum(axis=1), 0),
            np.full(window.h, self.paths),
        ))
        self.iterations = self.paths.bit_length()

    def ranks(self, offset, coefficient):
        lower = np.zeros_like(self.maximum_rank)
        upper = self.maximum_rank.copy()
        for _ in range(self.iterations):
            test = lower < upper
            middle = (lower + upper) // 2
            probe = self.net[self.stage, np.minimum(middle, self.paths - 1)]
            increase = offset - coefficient * probe
            # Zero import hinges belong to the excluded prefix. Other zero
            # hinges use the zero branch to avoid an unnecessary active row.
            take = increase > 0.
            take[2] = increase[2] >= 0.
            lower = np.where(test & take, middle + 1, lower)
            upper = np.where(test & ~take, middle, upper)
        return lower

    def supports(self, points):
        rate, power, mode = points.T
        use_mode = self.window.mode
        charge = (power - ETA * rate) / LOSS
        discharge = (ETA**2 * power - ETA * rate) / LOSS
        beta = np.clip(mode, 0., 1.)
        ranks = self.ranks(
            np.stack((np.where(use_mode, -charge, -ETA * rate), discharge,
                      self.window.limit - power)),
            np.stack((np.where(use_mode, beta, 1.), 1. - beta, np.ones(self.h))),
        )
        ranks[1] = np.maximum(ranks[1], self.negative)
        export_q, discharge_q, import_q = ranks / self.paths
        export_n, discharge_n, import_n = self.moment[self.stage, ranks]
        import_q = 1. - import_q
        import_n = self.moment[:, -1] - import_n
        export = self.export_weight[:, None] * np.column_stack((
            np.where(use_mode, 0., -export_n),
            np.where(use_mode, ETA / LOSS, -ETA) * export_q,
            -np.where(use_mode, export_q / LOSS, 0.),
            -np.where(use_mode, export_n, 0.),
        ))
        discharge_branch = self.export_weight[:, None] * np.column_stack((
            -discharge_n, -ETA / LOSS * discharge_q,
            ETA**2 / LOSS * discharge_q, discharge_n,
        ))
        imports = self.import_weight * np.column_stack((
            import_n - self.window.limit * import_q, np.zeros(self.h), import_q, np.zeros(self.h),
        ))
        if self.split:
            return np.concatenate((export, discharge_branch, imports))
        return export + discharge_branch + imports


class SplitPrefixStagePool(PrefixStagePool):
    def __init__(self, window, lp):
        super().__init__(window, lp, split=True)


def stage_model(window, strong=True, groups=1):
    if not strong:
        raise ValueError("This experiment requires the common strengthened relaxation")
    model = SparseRows(exact_benders.add_soc_bounds(window, integral=False, epigraphs=groups * window.h))
    energy = model.variables(CVAR_WEIGHT)[0]
    peak = model.variables(PEAK_WEIGHT)[0]
    net, counts = np.unique(window.net, axis=0, return_counts=True)
    return model.build(), energy, peak, net, counts / len(window.net)


def solve(window, *, budget, start=None, method="prefix_direct"):
    pools = {
        "sparse_scan": ScanStagePool,
        "prefix_direct": PrefixStagePool,
        "prefix_split": SplitPrefixStagePool,
    }
    pool = pools[method]

    def model(window, strong=True):
        return stage_model(window, strong=strong, groups=3 if method == "prefix_split" else 1)

    with (patch.object(exact_benders, "marginal_model", model),
          patch.object(exact_benders, "MarginPool", pool)):
        return exact_benders.solve(window, budget=budget, start=start, method="benders")
