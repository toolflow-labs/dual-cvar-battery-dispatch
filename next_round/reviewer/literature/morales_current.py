"""Morales (2026) storage capacity cuts in the common signed dispatch coordinates.

Implements (20), (21), (22), (29), (30), and Algorithm 1's contiguous sweep,
dominance reduction and gapped greedy search. Conditional ground-set restriction
is necessary where the original model eliminates a mode via dominance.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "baseline_round/risk_redesign"))
from structured_cvar import exact_benders
from cut_dispatch import DT, ETA, LOSS, POWER, SparseRows

TOL = 1e-7
SELECTOR = None


def configure_selector(path):
    global SELECTOR
    function = ctypes.CDLL(str(path)).morales_separate
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    output = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    function.argtypes = [
        ctypes.c_int, ctypes.c_uint64, *([ctypes.c_double] * 4),
        *([vector] * 6), ctypes.c_int, output,
    ]
    function.restype = ctypes.c_int
    SELECTOR = function

CHARGE_RP = (DT * -ETA**2 / LOSS, DT * ETA / LOSS)
DISCHARGE_RP = (-DT / LOSS, DT * ETA / LOSS)


@dataclass(frozen=True)
class UpperRow:
    columns: np.ndarray
    values: np.ndarray
    upper: float


def _upper_row(coefficients, limit):
    columns = np.flatnonzero(np.abs(coefficients) > TOL * .01)
    return UpperRow(columns.astype(np.int32), coefficients[columns], float(limit))


def reach(initial, lower, upper, horizon):
    """Morales (18), (20) after internal-energy conversion and no self-discharge."""
    periods = np.arange(horizon + 1)
    charge_limit = DT * ETA * POWER
    discharge_limit = DT / ETA * POWER
    lo = np.maximum(lower, initial - periods * discharge_limit)
    hi = np.minimum(upper, initial + periods * charge_limit)
    return lo, hi, np.minimum(charge_limit, upper - lo[:-1]), np.minimum(discharge_limit, hi[:-1] - lower)


def static_rows(window, *, drop_duplicates=True):
    """Keep only new reachable rows when the common hull already has its limits."""
    low, high = .1 * window.capacity, .9 * window.capacity
    lo, hi, c_limit, d_limit = reach(window.initial, low, high, window.h)
    output = []
    for t in np.flatnonzero(window.mode):
        start = 5 * t
        columns = np.array([start, start + 1, start + 4], dtype=np.int32)
        if not drop_duplicates or c_limit[t] < DT * ETA * POWER - TOL:
            output.append(UpperRow(columns, np.r_[CHARGE_RP, -c_limit[t]], 0.))
        if not drop_duplicates or d_limit[t] < DT / ETA * POWER - TOL:
            output.append(UpperRow(columns, np.r_[DISCHARGE_RP, d_limit[t]], d_limit[t]))
        # End-of-period SOC makes (29)–(30) usable without a solver s_0 column.
        columns = np.array([start, start + 1, start + 2, start + 4], dtype=np.int32)
        if not drop_duplicates or hi[t] < high - TOL:
            output.append(UpperRow(columns, np.r_[DISCHARGE_RP, 1., hi[t] - hi[t + 1]], hi[t]))
        if not drop_duplicates or lo[t] > low + TOL:
            output.append(UpperRow(columns, np.r_[CHARGE_RP, -1., lo[t] - lo[t + 1]], -lo[t + 1]))
    return output


def strengthen_window(base, window, *, integral, epigraphs=0, explicit=False):
    lp = base(window, integral=integral, epigraphs=epigraphs)
    rows = static_rows(window)
    if not rows:
        return lp
    if explicit:
        expanded = []
        for row in rows:
            coefficient = np.zeros(5 * window.h)
            coefficient[row.columns] = row.values
            blocks = coefficient.reshape(-1, 5)
            rate, power = blocks[:, 0].copy(), blocks[:, 1].copy()
            blocks[:, 0] = ETA * rate + power
            blocks[:, 1] = -rate / ETA - power
            expanded.append(_upper_row(coefficient, row.upper))
        rows = expanded
    model = SparseRows(lp)
    upper = np.array([row.upper for row in rows])
    idx = model.row_bounds(len(rows), -np.inf, upper)
    model.append(
        np.repeat(idx, [len(row.columns) for row in rows]),
        np.concatenate([row.columns for row in rows]),
        np.concatenate([row.values for row in rows]),
    )
    return model.build()


def greedy_value(mask, initial, cap, charge, discharge):
    """Reference greedy rule (13), useful to audit the two-pass gains."""
    state, total = initial, 0.
    for use_charge in mask:
        if use_charge:
            following = min(cap, state + charge)
            total += following - state
        else:
            following = max(0., state - discharge)
        state = following
    return total


def two_pass(masks, initial, cap, charge, discharge):
    """Vectorized Proposition 6, with initial SOC translated to [0, cap]."""
    count, horizon = masks.shape
    after = np.empty((count, horizon))
    gain = np.zeros_like(after)
    total = np.zeros(count)
    state = np.full(count, initial)
    for t in range(horizon):
        member = masks[:, t]
        following = np.where(member, np.minimum(cap, state + charge), np.maximum(0., state - discharge))
        total += member * (following - state)
        after[:, t] = following
        state = following
    kappa = np.full(count, cap)
    for t in range(horizon - 1, -1, -1):
        member = masks[:, t]
        previous = after[:, t - 1] if t else initial
        phi_charge = after[:, t]
        phi_discharge = np.maximum(0., previous - discharge)
        gain[:, t] = member * (np.maximum(0., phi_charge - kappa)
                              - np.maximum(0., phi_discharge - kappa)
                              - (phi_charge - previous))
        kappa = np.where(member, np.maximum(0., kappa - charge), np.minimum(cap, kappa + discharge))
    return total, gain, after


class PhysicalTail:
    """Select the most violated physical upper rows for a shared master solution."""

    def __init__(self, window):
        self.window = window
        self.h = window.h
        self.cap = .8 * window.capacity
        self.initial = window.initial - .1 * window.capacity
        self.eligible = np.flatnonzero(window.mode)
        self.mask = sum(1 << int(t) for t in self.eligible)
        self.c_rate = DT * ETA * POWER
        self.d_rate = DT / ETA * POWER
        _, _, self.c_limit, self.d_limit = reach(window.initial, .1 * window.capacity,
                                                 .9 * window.capacity, window.h)
        self.seen = set()
        self.candidates = None
        self.out = np.empty((8192, 2), dtype=np.uint64) if SELECTOR is not None else None

    def ranges(self):
        if self.candidates is None:
            periods = np.arange(self.h)
            ends = np.array(list(combinations(self.eligible, 2)), dtype=int).reshape(-1, 2)
            selection = (periods >= ends[:, :1]) & (periods <= ends[:, 1:]) & self.window.mode
            self.candidates = ends, selection
        return self.candidates

    def _classify(self, masks, selected, initial, c_rate, d_rate, c, d, z, c_bound, d_bound):
        if not len(masks):
            return []
        total, gain, states = two_pass(masks, initial, self.cap, c_rate, d_rate)
        # Exact pointwise optimal D for the known mode values and for the paper's
        # robust violation over all modes allowed by the singleton restrictions.
        actual_mode = gain * (1. - z)
        safe_d = np.divide(d, d_bound, out=np.zeros(self.h), where=d_bound > TOL).clip(0., 1.)
        safe_c = np.divide(c, c_bound, out=np.zeros(self.h), where=c_bound > TOL).clip(0., 1.)
        robust_mode = np.where(gain > 0., gain * (1. - safe_c), gain * safe_d)
        score = np.sum(masks * (c - np.minimum(d, robust_mode)), axis=1) - total
        actual_credit = np.minimum(d, actual_mode)
        actual = np.sum(masks * (c - actual_credit), axis=1) - total
        robust_choice = d <= robust_mode
        robust_actual = np.sum(masks * (c - np.where(robust_choice, d, actual_mode)), axis=1) - total
        # Lemmas 8–9 are used only for search. Every row produced is a valid
        # Proposition 3 cut, including degenerate or non-facet rows.
        results = []
        for idx, mask in enumerate(masks):
            periods = np.flatnonzero(mask)
            first, last = periods[0], periods[-1]
            after_previous = max(0., initial - first * d_rate)
            trailing_charge = np.cumsum((mask * c_bound)[::-1])[::-1] - mask * c_bound
            split = None
            if self.cap - after_previous >= c_bound[periods].sum() - TOL:
                split = (first - 1, False)
            else:
                gaps = np.flatnonzero((selected >= first) & (selected < last) & ~mask)
                for t in gaps:
                    if self.cap - states[idx, t] >= trailing_charge[t] - TOL:
                        split = (t, False)
                        break
                    if states[idx, t] <= TOL:
                        split = (t, True)
                        break
            removable = (c <= TOL) & ((gain[idx] <= TOL) | ((z <= TOL) & (d >= gain[idx] - TOL)))
            results.append((periods, total[idx], gain[idx], split, mask & removable,
                            score[idx], actual[idx], d <= actual_mode[idx], robust_actual[idx],
                            robust_choice[idx]))
        return results

    def _direction(self, c, d, z, state, sign):
        capacity = self.cap
        reflected = sign < 0
        initial = capacity - self.initial if reflected else self.initial
        c_rate, d_rate = (self.d_rate, self.c_rate) if reflected else (self.c_rate, self.d_rate)
        c_bound, d_bound = (self.d_limit, self.c_limit) if reflected else (self.c_limit, self.d_limit)
        relaxed = np.flatnonzero((c > TOL) & (d > TOL) & self.window.mode)
        if not len(relaxed):
            return []
        if SELECTOR is not None and self.h <= 62:
            return self._fast_direction(c, d, z, state, sign, initial, c_rate, d_rate, c_bound, d_bound)
        starts = 1 + np.maximum.reduce(np.where(np.arange(self.h) < relaxed[:, None],
                                                np.where(state <= TOL, np.arange(self.h), -1), -1), axis=1)
        stops = np.minimum.reduce(np.where(np.arange(self.h) >= relaxed[:, None],
                                           np.where(state >= capacity - TOL, np.arange(self.h), self.h - 1),
                                           self.h - 1), axis=1)
        ends, masks = self.ranges()
        want = ((ends[:, 0, None] >= starts) & (ends[:, 1, None] <= stops)
                & (ends[:, 0, None] <= relaxed) & (ends[:, 1, None] >= relaxed)).any(axis=1)
        # Stronger search fallback for mixing at reachable bounds that cause
        # empty envelopes in a numerically degenerate master point.
        if not want.any():
            want = masks[:, relaxed].any(axis=1)
        masks = masks[want]
        periods = np.arange(self.h)
        memo = {}
        used = []

        def find(batch):
            if not len(batch):
                return []
            options = self._classify(np.asarray(batch), periods, initial, c_rate, d_rate, c, d, z, c_bound, d_bound)
            for item in options:
                idxs, total, gain, split, removable, score, actual, choice, robust, robust_choice = item
                memo[tuple(idxs)] = item
                if split is not None:
                    continue
                for value, continuous in ((actual, choice), (robust, robust_choice)):
                    if value <= TOL:
                        continue
                    key = (sign, tuple(idxs), tuple(idxs[continuous[idxs]]))
                    if key not in self.seen:
                        self.seen.add(key)
                        used.append(self._make_row(sign, idxs, total, gain, continuous))
            return options

        def consider(mask):
            key = tuple(np.flatnonzero(mask))
            if len(key) < 2 or not mask[relaxed].any():
                return None
            if key not in memo:
                find([mask])
            return memo[key]

        def settle(mask):
            todo = [mask]
            settled = []
            while todo:
                mask = todo.pop()
                item = consider(mask)
                if item is None:
                    continue
                _, _, _, division, discard, *_ = item
                if division is not None:
                    boundary, split_right = division
                    todo.append(mask & (periods <= boundary))
                    if split_right:
                        todo.append(mask & (periods > boundary))
                elif discard.any() and (mask & ~discard).sum() >= 2:
                    todo.append(mask & ~discard)
                else:
                    settled.append((mask, item[5]))
            return settled

        seed_options = find(masks)
        candidates = {}
        for m, data in zip(masks, seed_options, strict=True):
            for settled, score in settle(m & ~data[4]):
                candidates[tuple(np.flatnonzero(settled))] = settled, score
        if used:
            return used
        pre_ranked = sorted(candidates.values(), key=lambda item: item[1], reverse=True)
        seeds = {}
        for t, lo, hi in zip(relaxed, starts, stops, strict=True):
            for candidate, _ in settle(self.window.mode & (periods >= lo) & (periods <= hi)):
                seeds[tuple(np.flatnonzero(candidate))] = candidate
            for candidate, _ in [item for item in pre_ranked if item[0][t]][:2]:
                seeds[tuple(np.flatnonzero(candidate))] = candidate
        visited = set()
        for _, mask in sorted(seeds.items(), key=lambda item: len(item[0])):
            while mask is not None:
                key = tuple(np.flatnonzero(mask))
                if key in visited:
                    break
                visited.add(key)
                choices = []
                for t in key:
                    subset = mask.copy()
                    subset[t] = False
                    item = consider(subset)
                    if item is not None:
                        choices.append((item[5] if item[3] is None else -np.inf, subset))
                if not choices:
                    break
                _, preferred = max(choices, key=lambda option: option[0])
                candidates = settle(preferred)
                mask = max(candidates, key=lambda item: item[1])[0] if candidates else None
        return used

    def _fast_direction(self, c, d, z, state, sign, initial, c_rate, d_rate, c_bound, d_bound):
        buffers = [np.ascontiguousarray(v, dtype=float) for v in (c, d, z, state, c_bound, d_bound)]
        n = SELECTOR(self.h, self.mask, initial, self.cap, c_rate, d_rate, *buffers, len(self.out), self.out)
        if n < 0:
            self.out = np.empty((-n, 2), dtype=np.uint64)
            n = SELECTOR(self.h, self.mask, initial, self.cap, c_rate, d_rate, *buffers, len(self.out), self.out)
            if n < 0:
                raise RuntimeError("Morales selector output exceeds allocated buffer")
        if not n:
            return []
        shifts = np.arange(self.h, dtype=np.uint64)
        candidate = []
        for omega, continuous in self.out[:n]:
            key = (sign, int(omega), int(continuous))
            if key not in self.seen:
                self.seen.add(key)
                candidate.append((omega, continuous))
        if not candidate:
            return []
        choice = np.asarray(candidate, dtype=np.uint64)
        mask = ((choice[:, :1] >> shifts) & 1).astype(bool)
        direct = ((choice[:, 1:] >> shifts) & 1).astype(bool)
        total, gains, _ = two_pass(mask, initial, self.cap, c_rate, d_rate)
        return [self._make_row(sign, np.flatnonzero(omega), b, gain, where)
                for omega, b, gain, where in zip(mask, total, gains, direct, strict=True)]

    def _make_row(self, sign, periods, total, gain, continuous):
        c_rp, d_rp = (CHARGE_RP, DISCHARGE_RP) if sign > 0 else (DISCHARGE_RP, CHARGE_RP)
        block = np.zeros((self.h, 5))
        block[periods, :2] = c_rp
        in_d = periods[continuous[periods]]
        binary = periods[~continuous[periods]]
        block[in_d, :2] -= d_rp
        block[binary, 4] = sign * gain[binary]
        # Multiplying the (22) reflected binary credit by actual charge mode
        # avoids the affine constant used for (21).
        upper = total + (gain[binary].sum() if sign > 0 else 0.)
        return _upper_row(block.ravel(), upper)

    def rows(self, values):
        points = values[:5 * self.h].reshape(self.h, 5)
        charge = points[:, :2] @ CHARGE_RP
        discharge = points[:, :2] @ DISCHARGE_RP
        state = points[:, 2] - .1 * self.window.capacity
        z = points[:, 4]
        return self._direction(charge, discharge, z, state, 1) + self._direction(
            discharge, charge, 1. - z, self.cap - state, -1)

    @staticmethod
    def install(solver, rows):
        if not rows:
            return 0
        lengths = np.asarray([len(item.columns) for item in rows], dtype=np.int32)
        status = solver.addRows(len(rows), np.full(len(rows), -np.inf),
                                np.array([row.upper for row in rows]), int(lengths.sum()),
                                np.r_[0, np.cumsum(lengths[:-1], dtype=np.int32)],
                                np.concatenate([row.columns for row in rows]),
                                np.concatenate([row.values for row in rows]))
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Unable to install Morales cuts: {status}")
        return len(rows)
