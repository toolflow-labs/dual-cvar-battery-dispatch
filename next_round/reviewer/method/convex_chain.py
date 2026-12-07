"""One-dimensional exact battery subproblem for mixed risk-dual weights."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from lagrange import (
    BatteryDual, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS, POWER,
    TERMINAL_WEIGHT, THROUGHPUT_WEIGHT,
)


def load_chain(path):
    library = ctypes.CDLL(str(Path(path).resolve()))
    solver = library.soc_relaxation
    solver.restype = ctypes.c_int
    solver.argtypes = [ctypes.c_int] * 2 + [ctypes.c_double] * 7 + [ctypes.c_void_p] * 5
    merger = library.grouped_soc_relaxation
    merger.restype = ctypes.c_int
    merger.argtypes = ([ctypes.c_int] * 2 + [ctypes.c_double] * 10 +
                       [ctypes.c_void_p] * 5 + [ctypes.c_double] + [ctypes.c_void_p] * 5)
    adaptive = getattr(library, "adaptive_soc_relaxation", None)
    if adaptive is not None:
        adaptive.restype = ctypes.c_int
        adaptive.argtypes = ([ctypes.c_int] * 2 + [ctypes.c_double] * 11 +
                             [ctypes.c_void_p] * 5 + [ctypes.c_double] + [ctypes.c_void_p] * 5)
    return solver, merger, adaptive


class SocChain(BatteryDual):
    def __init__(self, window, risk, kernel, explicit):
        super().__init__(window, risk)
        self.kernel = kernel[0]
        self.explicit = explicit
        if explicit:
            counts = np.where(window.mode, 5, 3)
            ends = np.cumsum(counts)
            self.upper, self.lower = ends - 2, ends - 1
        self.powers = np.ascontiguousarray(np.column_stack((
            np.full(window.h, -POWER), self.sorted, np.full(window.h, POWER))))

    def knots(self, dual, strengthen=True):
        window = self.window
        y_up = np.minimum(dual[self.upper], 0.) if strengthen else np.zeros(window.h)
        y_down = np.maximum(dual[self.lower], 0.) if strengthen else np.zeros(window.h)
        if self.explicit:
            charge = DT * (window.prices + THROUGHPUT_WEIGHT + ETA * y_down)
            discharge = DT * (window.prices - THROUGHPUT_WEIGHT + y_up / ETA)
            state = -y_up-y_down
            shift = (.9 * window.capacity * y_up + .1 * window.capacity * y_down).sum()
        else:
            charge = DT * (window.prices + THROUGHPUT_WEIGHT + ETA * LOSS * y_down)
            discharge = DT * (window.prices - THROUGHPUT_WEIGHT + LOSS * y_up / ETA)
            state = -LOSS * (y_up+y_down)
            shift = LOSS * (.9 * window.capacity * y_up + .1 * window.capacity * y_down).sum()
        energy, peak = self.risk.mixture(dual)
        expected = self.risk.mass
        reverse = DT * ((window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)[:, None] * expected
                        + energy) + peak.T
        imports = np.broadcast_to(DT * (EXPECTED_LOSS_WEIGHT * expected + energy), reverse.shape)
        start = (-POWER * discharge + (reverse * np.maximum(self.reverse + POWER, 0)).sum(axis=1)
                 + (imports * np.maximum(-POWER - self.imports, 0)).sum(axis=1))
        initial_slope = discharge - reverse.sum(axis=1)
        jumps = np.column_stack((reverse, imports, charge - discharge))
        slopes = initial_slope[:, None] + np.cumsum(
            np.take_along_axis(jumps, self.order, axis=1), axis=1)
        before = np.column_stack((initial_slope, slopes[:, :-1]))
        value = start[:, None] + np.cumsum(before * self.start_gap, axis=1)
        finish = value[:, -1] + slopes[:, -1] * (POWER - self.sorted[:, -1])
        values = np.ascontiguousarray(np.column_stack((start, value, finish)))
        return values, np.ascontiguousarray(state), window.offset + shift

    def evaluate_chain(self, dual, strengthen=True):
        w = self.window
        value, state, fixed = self.knots(dual, strengthen)
        optimum = np.empty(1)
        rates = np.empty(w.h)
        status = self.kernel(w.h, self.powers.shape[1], ETA, DT, w.initial,
                             .1 * w.capacity, .9 * w.capacity, .5 * w.capacity,
                             TERMINAL_WEIGHT, self.powers.ctypes.data, value.ctypes.data,
                             state.ctypes.data, optimum.ctypes.data, rates.ctypes.data)
        if status != 0:
            raise RuntimeError(f"Battery energy-chain subproblem failed with code {status}")
        best = optimum[0] + fixed
        rounding_guard = 2e-8 * (1. + abs(fixed) + np.max(np.abs(value), axis=1).sum()
                                  + np.abs(state).sum() * w.capacity)
        return best - rounding_guard, rates


class GroupedSocChain:
    """Aggregate nearby hinge breakpoints as rigorous mean-preserving underbounds."""
    def __init__(self, window, risk, kernel, explicit, width=.5, stage_error=None):
        self.window = window
        self.risk = risk
        self.kernel = kernel[1 if stage_error is None else 2]
        self.extra = () if stage_error is None else (stage_error,)
        self.explicit = explicit
        self.width = width
        counts = np.where(window.mode, 5, 3) if explicit else np.where(window.mode, 7, 5)
        ends = np.cumsum(counts)
        self.upper, self.lower = ends - 2, ends - 1

    def evaluate_chain(self, dual):
        w = self.window
        y_up = np.minimum(dual[self.upper], 0.)
        y_down = np.maximum(dual[self.lower], 0.)
        if not self.explicit:
            y_up, y_down = LOSS*y_up, LOSS*y_down
        up, down = .9*w.capacity, .1*w.capacity
        charge = DT * (w.prices + THROUGHPUT_WEIGHT + ETA*y_down)
        discharge = DT * (w.prices - THROUGHPUT_WEIGHT + y_up/ETA)
        state = -y_up-y_down
        shift = w.offset + (up*y_up + down*y_down).sum()
        energy, peak = self.risk.mixture(dual)
        scale = DT * (w.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
        optimum = np.empty(1)
        rates = np.empty(w.h)
        status = self.kernel(w.h, len(self.risk.net), ETA, DT, w.initial, down, up,
                             .5*w.capacity, TERMINAL_WEIGHT, w.limit, POWER, self.width, *self.extra,
                             self.risk.net.ctypes.data, self.risk.mass.ctypes.data, energy.ctypes.data,
                             peak.ctypes.data, scale.ctypes.data, DT*EXPECTED_LOSS_WEIGHT,
                             charge.ctypes.data, discharge.ctypes.data, state.ctypes.data,
                             optimum.ctypes.data, rates.ctypes.data)
        if status != 0:
            raise RuntimeError(f"Grouped battery energy chain failed with code {status}")
        guard = 2e-8 * (1.+abs(shift)+np.abs(state).sum()*w.capacity
                        +np.abs(scale).sum()*(POWER+np.abs(self.risk.net).max())
                        +abs(optimum[0]))
        return optimum[0] + shift - guard, rates
