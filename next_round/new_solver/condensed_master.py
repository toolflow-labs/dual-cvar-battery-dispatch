"""Eliminate the battery throughput epigraph before solving the exact master."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline_round/risk_redesign"))
from structured_cvar import AGG_PREFIX, exact_benders, synergy

from cut_dispatch import DT, ETA, LOSS, POWER, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, MatrixBuilder

METHOD = "condensed_battery_master"


def condensed_soc(window, *, integral, epigraphs=0):
    """Project throughput onto signed rate and power before row generation."""
    model = MatrixBuilder()
    cost = DT * THROUGHPUT_WEIGHT / LOSS
    discharge_span = POWER * (1. / ETA**2 - 1.)
    charge_span = POWER * LOSS
    for step in range(window.h):
        rate = model.variable(-POWER / ETA, POWER * ETA, -2. * ETA * cost)
        power = model.variable(-POWER, POWER,
                               DT * window.prices[step] + (1. + ETA**2) * cost)
        state = model.variable(.1 * window.capacity, .9 * window.capacity)
        # Keep an unconnected column for the shared five-column layout. Its original
        # nonnegative domain still admits the physical warm-start vector.
        model.variable()
        use_mode = bool(window.mode[step])
        bits = model.variable(0, int(use_mode), integer=integral and use_mode)
        balance = [(state, 1.), (rate, -DT)]
        initial = window.initial if not step else 0.
        if step:
            balance.append((state - 5, -1.))
        model.constraint(balance, lower=initial, upper=initial)
        model.constraint([(power, 1.), (rate, -1. / ETA)], lower=0.)
        model.constraint([(power, 1.), (rate, -ETA)], lower=0.)
        if use_mode:
            model.constraint([(power, 1.), (rate, -1. / ETA), (bits, discharge_span)],
                             upper=discharge_span)
            model.constraint([(power, 1.), (rate, -ETA), (bits, -charge_span)], upper=0.)
        # Also retain the two strengthening rows used by both original controls.
        model.constraint([(rate, -DT), (power, DT * ETA), (state, LOSS)],
                         upper=LOSS * .9 * window.capacity)
        model.constraint([(rate, DT * ETA**2), (power, -DT * ETA), (state, LOSS)],
                         lower=LOSS * .1 * window.capacity)
    deviation = model.variable(cost=TERMINAL_WEIGHT)
    model.constraint([(deviation, 1.), (state, -1.)], lower=-window.capacity * .5)
    model.constraint([(deviation, 1.), (state, 1.)], lower=window.capacity * .5)
    for _ in range(epigraphs):
        model.variable(cost=1)
    return model.build(window.offset)


def solve(window, *, budget, start=None, method=METHOD):
    if method == AGG_PREFIX:
        return synergy(window, budget=budget, start=start, method=method)
    if method != METHOD:
        raise ValueError(f"Unknown method: {method}")
    with patch.object(exact_benders, "add_soc_bounds", condensed_soc):
        return synergy(window, budget=budget, start=start, method=AGG_PREFIX)
