"""Insert near-zero coefficient cuts with conservatively adjusted constants."""

from __future__ import annotations

import highspy
import numpy as np

from cut_dispatch import ETA, POWER
from prefix_direct import PrefixStagePool


class SafeStagePool(PrefixStagePool):
    """Use the same oracle and keep retained row values conservative."""

    def separate(self, solver, values):
        points = values[:5 * self.window.h].reshape(-1, 5)[:, [0, 1, 4]]
        cuts = self.supports(points)
        payoff = cuts[:, 0] + np.einsum("ij,ij->i", cuts[:, 1:], points)
        violated = np.flatnonzero(payoff - values[self.epigraphs] > 1e-7)
        selected = []
        for index, key in zip(violated, np.round(cuts[violated], decimals=10), strict=True):
            identity = (int(index), key.tobytes())
            if identity not in self.seen:
                selected.append(index)
                self.seen.add(identity)
        if not selected:
            return 0
        rows = cuts[selected]
        coefficients = np.c_[-rows[:, 1:], np.ones(len(rows))]
        active = np.abs(coefficients) > 1e-9
        box = np.array([POWER / ETA, POWER, 1., 0.])
        outward = np.abs(np.where(active, 0., coefficients)) @ box
        starts = np.r_[0, np.cumsum(active.sum(axis=1))].astype(np.int32)
        status = solver.addRows(len(rows), rows[:, 0] - outward, np.full(len(rows), np.inf),
                                int(starts[-1]), starts, self.columns[selected][active],
                                coefficients[active])
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Unable to add a guarded stage support: {status}")
        return len(rows)
