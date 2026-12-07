"""Provide native feasible starts to the compact MIP after mode promotion."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from condensed_master import METHOD as CONDENSED, solve as condensed_solve
from early_probes import COMBINED, solve as probe_solve
from structured_cvar import AGG_PREFIX, exact_benders, synergy
from cut_dispatch import DT, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS, tail_weights

FULL = "full_native_start"
FULL_CONDENSED = "full_native_start_condensed"
FULL_COMBINED = "full_native_start_combined"


def full_layout(window, values):
    """Compact-master values from the full physical incumbent trajectory."""
    core = values.reshape(window.h, 5)
    grid = window.net + core[:, 1]
    reverse = np.maximum(-grid, 0.)
    imported = np.maximum(grid - window.limit, 0.)
    stage = DT * (reverse.mean(axis=0) * (window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
                  + imported.mean(axis=0) * EXPECTED_LOSS_WEIGHT)
    losses = DT * (reverse + imported).sum(axis=1)
    peak = reverse[:, :PEAK_STEPS].max(axis=1)
    deviation = abs(core[-1, 2] - window.capacity / 2.)
    # A positive rounding guard keeps the saved feasible solution inside the
    # currently installed relaxed support rows after floating-point evaluation.
    return np.r_[values, deviation, stage, tail_weights(losses) @ losses,
                 tail_weights(peak) @ peak] + np.r_[np.zeros(len(values)), np.full(window.h + 3, 1e-9)]


class CompleteNativeStart:
    def __init__(self, solver, window):
        self._solver = solver
        self.window = window

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def setSolution(self, count, columns, values):
        if count != 5 * self.window.h or self._solver.getNumCol() != 6 * self.window.h + 3:
            return self._solver.setSolution(count, columns, values)
        completed = full_layout(self.window, values)
        return self._solver.setSolution(len(completed), np.arange(len(completed), dtype=np.int32),
                                        completed)


def solve(window, *, budget, start=None, method=FULL):
    backend = exact_benders.highs_model
    methods = {
        FULL: (synergy, AGG_PREFIX),
        FULL_CONDENSED: (condensed_solve, CONDENSED),
        FULL_COMBINED: (probe_solve, COMBINED),
        AGG_PREFIX: (synergy, AGG_PREFIX),
        CONDENSED: (condensed_solve, CONDENSED),
        COMBINED: (probe_solve, COMBINED),
    }
    runner, arm = methods[method]
    if method == arm:
        return runner(window, budget=budget, start=start, method=arm)
    with patch.object(exact_benders, "highs_model", lambda: CompleteNativeStart(backend(), window)):
        return runner(window, budget=budget, start=start, method=arm)
