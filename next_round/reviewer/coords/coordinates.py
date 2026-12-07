"""Standard physical charge/discharge coordinates with equivalent recourse supports."""

from __future__ import annotations

import ctypes

import numpy as np

from cut_dispatch import DT, ETA, LOSS, POWER, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, MatrixBuilder


def explicit_soc(window, *, integral, epigraphs=0):
    """Use charge and discharge plus the standard mode hull and SOC covers."""
    model = MatrixBuilder()
    for step in range(window.h):
        charge = model.variable(0., POWER, DT * (window.prices[step] + THROUGHPUT_WEIGHT))
        discharge = model.variable(0., POWER, DT * (THROUGHPUT_WEIGHT - window.prices[step]))
        state = model.variable(.1 * window.capacity, .9 * window.capacity)
        # Keep the same internal block width and explicit initial-solution schema.
        model.variable()
        use_mode = bool(window.mode[step])
        mode = model.variable(0., float(use_mode), integer=integral and use_mode)
        balance = [(state, 1.), (charge, -DT * ETA), (discharge, DT / ETA)]
        initial = window.initial if step == 0 else 0.
        if step:
            balance.append((state - 5, -1.))
        model.constraint(balance, lower=initial, upper=initial)
        if use_mode:
            model.constraint([(charge, 1.), (mode, -POWER)], upper=0.)
            model.constraint([(discharge, 1.), (mode, POWER)], upper=POWER)
        model.constraint([(state, 1.), (discharge, DT / ETA)], upper=.9 * window.capacity)
        model.constraint([(state, 1.), (charge, -DT * ETA)], lower=.1 * window.capacity)
    deviation = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(deviation, 1.), (state, -1.)], lower=-.5 * window.capacity)
    model.constraint([(deviation, 1.), (state, 1.)], lower=.5 * window.capacity)
    for _ in range(epigraphs):
        model.variable(cost=1.)
    return model.build(window.offset)


def to_signed(values, horizon):
    output = values.copy()
    original = values[:5 * horizon].reshape(horizon, 5)
    result = output[:5 * horizon].reshape(horizon, 5)
    charge, discharge = original[:, 0], original[:, 1]
    result[:, 0] = ETA * charge - discharge / ETA
    result[:, 1] = charge - discharge
    result[:, 3] = charge + discharge
    return output


def to_explicit(values, horizon):
    output = values.copy()
    original = values[:5 * horizon].reshape(horizon, 5)
    result = output[:5 * horizon].reshape(horizon, 5)
    rate, power = original[:, 0], original[:, 1]
    result[:, 0] = np.clip((power - ETA * rate) / LOSS, 0., POWER)
    result[:, 1] = np.clip((ETA * ETA * power - ETA * rate) / LOSS, 0., POWER)
    return output


def load_transform(path):
    transform = ctypes.CDLL(str(path)).transform_supports
    transform.restype = ctypes.c_int
    transform.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 7
    return transform


class ExplicitSolver:
    """Preserve the shared oracle interface; pass all rows to native c,d columns."""

    def __init__(self, solver, horizon, transform):
        self.solver = solver
        self.horizon = horizon
        self.transform = transform

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def addRows(self, count, lower, upper, nnz, starts, columns, values):
        starts = np.ascontiguousarray(starts, dtype=np.int32)
        columns = np.ascontiguousarray(columns, dtype=np.int32)
        values = np.ascontiguousarray(values, dtype=np.float64)
        projected_starts = np.empty(count + 1, dtype=np.int32)
        projected_cols = np.empty(2 * nnz, dtype=np.int32)
        projected_values = np.empty(2 * nnz)
        slack = np.empty(count)
        size = self.transform(
            count, nnz, 5 * self.horizon, ETA, POWER, starts.ctypes.data, columns.ctypes.data,
            values.ctypes.data, projected_starts.ctypes.data, projected_cols.ctypes.data,
            projected_values.ctypes.data, slack.ctypes.data,
        )
        return self.solver.addRows(
            count, lower - slack, upper + slack, size, projected_starts,
            projected_cols[:size], projected_values[:size],
        )

    def setSolution(self, count, indices, values):
        if count != 5 * self.horizon or not np.array_equal(indices, np.arange(count)):
            raise ValueError("The common driver supplies all first-stage columns in order")
        return self.solver.setSolution(count, indices, to_explicit(values, self.horizon))
