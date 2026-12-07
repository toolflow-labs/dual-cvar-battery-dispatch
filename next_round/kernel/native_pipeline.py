"""Fused exact path-loss and feasible-incumbent scoring in the dispatch chain."""

from __future__ import annotations

import ctypes
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prefix_direct import solve as solve_prefix
from structured_cvar import TailEnvelope, exact_benders, weighted_tail
from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS,
    PEAK_STEPS, PEAK_WEIGHT, POWER, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT,
)

NATIVE_SCAN = "native_scan"
FUSED_SCAN = "fused_scan"
FUSED_SELECT = "fused_select"


def load_library(path):
    library = ctypes.CDLL(str(Path(path).resolve()))
    scan = library.dispatch_scan
    scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        *([ctypes.c_void_p] * 6),
    ]
    scan.restype = None
    return scan



class NativeTail(TailEnvelope):
    def __init__(self, window, paths, mass, eta, first_tail, scan, method, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.net = np.ascontiguousarray(paths, dtype=np.float64)
        self.mode = np.ascontiguousarray(window.mode, dtype=np.uint8)
        self.scan = scan
        self.fused = method in (FUSED_SCAN, FUSED_SELECT)
        self.partition = method == FUSED_SELECT and np.all(mass == mass[0])
        count, horizon = self.net.shape
        self.stage = np.zeros((horizon, 6))
        self.stage[:, 5] = window.prices
        self.losses = np.empty((2, count))
        self.costs = np.empty((3, count))
        self.peak_time = np.empty(count, dtype=np.int64)
        self.active = tuple(np.empty(self.net.shape, dtype=np.bool_) for _ in range(3))
        self.cached_candidate = None

    def calculate(self, values, plan=None, *, with_risk):
        point = values[:5 * self.window.h].reshape(-1, 5)
        rate, power, mode = point[:, 0], point[:, 1], point[:, 4]
        self.stage[:, 0] = rate
        self.stage[:, 1] = power
        self.stage[:, 2] = (ETA**2 * power - ETA * rate) / LOSS
        self.stage[:, 3] = mode
        if plan is not None:
            self.stage[:, 4] = plan[:, 0] - plan[:, 1]
        self.scan(
            len(self.net), self.window.h, min(PEAK_STEPS, self.window.h),
            self.net.ctypes.data, self.stage.ctypes.data, self.mode.ctypes.data,
            self.window.limit, POWER, DT, ETA, EXPORT_PRICE,
            self.costs.ctypes.data if plan is not None else None,
            self.losses.ctypes.data if with_risk else None,
            self.peak_time.ctypes.data, *(flag.ctypes.data for flag in self.active),
        )
        self.cached_candidate = values if with_risk else None

    def select(self, scores):
        if not self.partition:
            return weighted_tail(scores, self.mass)
        count = int(np.ceil(len(scores) * TAIL_MASS - 1e-12))
        rank = len(scores) - count
        threshold = np.partition(scores, rank)[rank]
        above = np.flatnonzero(scores > threshold)
        ties = np.flatnonzero(scores == threshold)[:count - len(above)]
        subset = np.r_[above, ties]
        selected, weights, boundary = weighted_tail(scores[subset], self.mass[subset])
        return subset[selected], weights, boundary

    def evaluate(self, values):
        if self.cached_candidate is not values:
            self.calculate(values, with_risk=True)
        return (self.losses, self.peak_time, *self.active), [self.select(row) for row in self.losses]

    def score(self, values, plan):
        self.calculate(values, plan, with_risk=self.fused)
        trade, energy, peak = self.costs
        tail_energy, energy_weights, _ = self.select(energy)
        tail_peak, peak_weights, _ = self.select(peak)
        window = self.window
        return (
            self.mass @ trade + DT * THROUGHPUT_WEIGHT * plan[:, :2].sum()
            + TERMINAL_WEIGHT * abs(plan[-1, 2] - window.capacity * .5)
            + EXPECTED_LOSS_WEIGHT * (self.mass @ energy)
            + CVAR_WEIGHT * (energy_weights @ energy[tail_energy])
            + PEAK_WEIGHT * (peak_weights @ peak[tail_peak])
        )


def feasible_incumbent(risk, window, values, best_plan, upper):
    if values is None:
        return best_plan, upper
    plan = window.decode(values)
    tolerance = 2e-5
    if (abs(plan[:, :2]).max() > POWER + tolerance
            or plan[:, 2].min() < .1 * window.capacity - tolerance
            or plan[:, 2].max() > .9 * window.capacity + tolerance):
        return best_plan, upper
    value = risk.score(values, plan)
    return (plan, value) if value < upper else (best_plan, upper)


def native_callbacks(scan, method):
    """Bind one solver run to its reusable native path buffers."""
    current = None

    def make_tail(window, paths, mass, eta, first_tail, *, hybrid):
        nonlocal current
        current = NativeTail(window, paths, mass, eta, first_tail, scan, method, hybrid=hybrid)
        return current

    def score_incumbent(window, values, best_plan, upper):
        return feasible_incumbent(current, window, values, best_plan, upper)

    return make_tail, score_incumbent


def solve(window, *, budget, start=None, method, scan, marginal="prefix_direct"):
    make_tail, score_incumbent = native_callbacks(scan, method)
    with (patch.object(exact_benders, "PathRecourse", make_tail),
          patch.object(exact_benders, "incumbent", score_incumbent)):
        return solve_prefix(window, budget=budget, start=start, method=marginal)
