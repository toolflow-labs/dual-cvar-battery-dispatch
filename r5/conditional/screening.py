"""Full-scenario, sign-conditioned extension of the frozen R4 compact solver."""

from __future__ import annotations

import ctypes
import inspect
from pathlib import Path
import sys
import textwrap
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/method"))

import highspy
import lagrange as cfg
from convex_chain import GroupedSocChain


class ConditionalChain(GroupedSocChain):
    """Keep risk weights and original state residuals fixed across sign queries."""

    def __init__(self, window, risk, kernel):
        super().__init__(window, risk, (None, kernel, None), explicit=True)

    def solve(self, dual, splits, *, recover=True, joint=False, weights=None):
        window = self.window
        y_up = np.minimum(dual[self.upper], 0.)
        y_down = np.maximum(dual[self.lower], 0.)
        up, down = .9 * window.capacity, .1 * window.capacity
        charge = cfg.DT * (window.prices + cfg.THROUGHPUT_WEIGHT + cfg.ETA * y_down)
        discharge = cfg.DT * (window.prices - cfg.THROUGHPUT_WEIGHT + y_up / cfg.ETA)
        state = -y_up - y_down
        shift = window.offset + (up * y_up + down * y_down).sum()
        energy, peak = self.risk.mixture(dual) if weights is None else weights
        scale = cfg.DT * (window.prices - cfg.EXPORT_PRICE + cfg.EXPECTED_LOSS_WEIGHT)
        raw = np.empty(1)
        bounds = np.empty((len(splits), 2))
        splits = np.ascontiguousarray(splits, dtype=np.int32)
        inputs = (
            window.h, len(self.risk.net), cfg.ETA, cfg.DT, window.initial, down, up,
            .5 * window.capacity, cfg.TERMINAL_WEIGHT, window.limit, cfg.POWER, self.width,
            self.risk.net.ctypes.data, self.risk.mass.ctypes.data, energy.ctypes.data,
            peak.ctypes.data, scale.ctypes.data, cfg.DT * cfg.EXPECTED_LOSS_WEIGHT,
            charge.ctypes.data, discharge.ctypes.data, state.ctypes.data, len(splits),
            splits.ctypes.data,
        )
        counts = np.zeros(4, dtype=np.int32)
        union = np.array([-np.inf])
        if joint:
            capacity = 4
            rates = np.empty((capacity, window.h)) if recover else None
            status = self.kernel(*inputs, 7, capacity, raw.ctypes.data, bounds.ctypes.data,
                                 union.ctypes.data, rates.ctypes.data if rates is not None else None,
                                 counts.ctypes.data)
            if rates is not None:
                rates = rates[:counts[0]]
        else:
            rates = np.empty((len(splits), 2, window.h)) if recover else None
            status = self.kernel(*inputs, raw.ctypes.data, bounds.ctypes.data,
                                 rates.ctypes.data if rates is not None else None)
        if status != 0:
            raise RuntimeError(f"Conditional SOC kernel failed with status {status}")
        # Same scale as R4, widened to cover the additional split/suffix solve.
        guard = 4e-8 * (1. + abs(shift) + np.abs(state).sum() * window.capacity
                        + np.abs(scale).sum() * (cfg.POWER + np.abs(self.risk.net).max())
                        + max(abs(raw[0]), np.max(np.abs(bounds)), abs(union[0]) if joint else 0.))
        return raw[0] + shift - guard, bounds + shift - guard, rates, guard, union[0] + shift - guard, counts


def load_kernel(path, *, joint=False):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    solver = lib.joint_soc_relaxation if joint else lib.conditional_soc_relaxation
    solver.restype = ctypes.c_int
    solver.argtypes = ([ctypes.c_int] * 2 + [ctypes.c_double] * 10 + [ctypes.c_void_p] * 5
                       + [ctypes.c_double] + [ctypes.c_void_p] * 3 + [ctypes.c_int]
                       + [ctypes.c_void_p])
    solver.argtypes += ([ctypes.c_int] * 2 + [ctypes.c_void_p] * 5 if joint else [ctypes.c_void_p] * 3)
    return solver


def _choose_candidates(window, values, rates):
    distinct = set()
    candidates = []
    for plan_rate in rates.reshape((-1, window.h)):
        key = tuple(np.round(plan_rate, decimals=7))
        if key in distinct:
            continue
        distinct.add(key)
        encoded = values.copy()
        encoded[:5 * window.h].reshape(window.h, 5)[:, 0] = plan_rate
        plan = window.decode(encoded)
        encoded[:5 * window.h] = window.encode(plan)
        candidates.append(encoded)
    return candidates


def recenter(solver_arm, grouped, dual, window, plan, modes, bounds, *, deadline):
    """Resolve whole sign-specific bounds at admissible complete tail snapshots."""
    if deadline - perf_counter() < .004:
        return bounds
    risk = solver_arm.risk
    old = risk.mixture(dual)
    encoding = window.encode(plan)
    result, tails = risk.evaluate(encoding)
    fresh_energy, fresh_peak = np.zeros_like(old[0]), np.zeros_like(old[1])
    ids, mass, _ = tails[0]
    fresh_energy[ids] = cfg.CVAR_WEIGHT * mass
    ids, mass, _ = tails[1]
    fresh_peak[ids, result[1][ids]] = cfg.PEAK_WEIGHT * mass
    anchor = bounds.copy()
    start = perf_counter()
    for amount in (.05, .2, .5):
        if deadline - perf_counter() < .003:
            break
        weighted = ((1. - amount) * old[0] + amount * fresh_energy,
                    (1. - amount) * old[1] + amount * fresh_peak)
        _, evaluated, _, _, _, _ = grouped.solve(dual, modes, recover=False, weights=weighted)
        bounds = np.maximum(bounds, evaluated)
        solver_arm.data["recenter_trials"] += 1
    solver_arm.data["recenter_wall"] += perf_counter() - start
    solver_arm.data["recenter_lower_gain"] += max(0., float(bounds.min(axis=1).max()
                                                           - anchor.min(axis=1).max()))
    return bounds


def update(solver_arm, window, solver, values, modes, lower, best, upper, *, started):
    if solver_arm.conditional_kernel is None:
        best, upper = refit(solver_arm, solver, window, best, upper, started)
        return modes, lower, best, upper
    solution = solver.getSolution()
    if not solution.dual_valid:
        return modes, lower, best, upper
    before = perf_counter()
    dual = np.asarray(solution.row_dual)
    times = modes // 5
    grouped = ConditionalChain(window, solver_arm.risk, solver_arm.conditional_kernel)
    # A kernel failure preserves the frozen chain/MIP fallback and is recorded.
    solver_arm.data["conditional_attempts"] += 1
    try:
        raw, bounds, rates, guard, union, counts = grouped.solve(
            dual, times, recover=solver_arm.recover_conditional, joint=solver_arm.joint_conditional)
    except RuntimeError:
        solver_arm.data["conditional_failures"] += 1
        return modes, lower, best, upper

    if solver_arm.snapshot is not None:
        solver_arm.snapshot(window, solver_arm.risk, dual, times, raw, bounds, rates, guard, lower, upper)

    first_upper, first_lower = upper, lower
    candidates = _choose_candidates(window, values, rates) if rates is not None else ()
    for candidate in candidates:
        best, upper = cfg.exact_benders.incumbent(window, candidate, best, upper)
    if solver_arm.refit_conditional:
        best, upper = refit(solver_arm, solver, window, best, upper, started)
    if solver_arm.recenter_tail:
        bounds = recenter(solver_arm, grouped, dual, window, best, times, bounds,
                          deadline=started + solver_arm.budget - .002)
    lower = max(lower, float(bounds.min(axis=1).max()), union)
    if lower > upper + 1e-4:
        raise AssertionError(("invalid conditional lower bound", lower, upper, bounds))
    forbidden = bounds > upper + 1e-4
    if np.any(forbidden.all(axis=1)):
        raise AssertionError(("both physical modes excluded", bounds, upper))
    remove = forbidden.any(axis=1)
    if np.any(remove):
        fixed = modes[remove]
        # mode = 1 allows charging, mode = 0 allows discharging.
        fixed_values = np.ascontiguousarray(forbidden[remove, 0], dtype=np.float64)
        assert solver.changeColsBounds(len(fixed), fixed, fixed_values, fixed_values) == highspy.HighsStatus.kOk
        solver_arm.data["mode_fixed"] += len(fixed)

    solver_arm.data["conditional_wall"] += perf_counter() - before
    solver_arm.data["conditional_candidates"] += len(candidates)
    solver_arm.data["conditional_improved_upper"] += max(0., first_upper - upper)
    solver_arm.data["conditional_improved_lower"] += max(0., lower - first_lower)
    solver_arm.data["conditional_modes"] += len(modes)
    solver_arm.data["joint_splits"] += counts[1]
    solver_arm.data["joint_leaves"] += counts[2]
    solver_arm.data["joint_prunes"] += counts[3]
    solver_arm.data["joint_extra_lower"] += max(0., union - float(bounds.min(axis=1).max()))
    solver_arm.conditional_arrival = perf_counter() - started, lower
    return modes[~remove], lower, best, upper


def refit(solver_arm, solver, window, plan, upper, started):
    """Hook for the controlled all-path feasible-incumbent refinement arm."""
    if solver_arm.refitter is None:
        return plan, upper
    return solver_arm.refitter(solver_arm, solver, window, plan, upper, started)


def instrument(original):
    """Reuse the frozen driver with a single, fail-closed pre-promotion hook."""
    source = textwrap.dedent(inspect.getsource(original))
    marker = '        solver.setOptionValue("presolve", "on")\n        solver.setOptionValue("solver", "choose")'
    if source.count(marker) != 1:
        raise RuntimeError("Frozen solver's integral promotion anchor has changed")
    start = "        start = perf_counter()"
    if source.count(start) != 1:
        raise RuntimeError("Frozen solver's benchmark clock anchor has changed")
    source = source.replace(start, start + "\n    self.benchmark_start = start")
    stage_pool = "margins = PrefixStagePool(window, lp)"
    if source.count(stage_pool) != 1:
        raise RuntimeError("Frozen solver's stage-pool anchor has changed")
    source = source.replace(stage_pool, 'margins = getattr(self, "stage_pool", PrefixStagePool)(window, lp)')
    hook = '''        if ((getattr(self, "conditional_kernel", None) is not None or getattr(self, "refit_conditional", False))
                and not len(promoted) and not self.data["conditional_attempts"] and not self.data["refit_attempts"]
                and budget-(perf_counter()-start) > .008):
            self.budget = budget
            modes, lower, best, upper = conditional_update(
                self, window, solver, values, modes, lower, best, upper, started=start)
            threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
            if upper - lower <= threshold:
                self.data["conditional_stopped"] += 1
                break
            if not len(modes):
                continue
'''
    namespace = dict(original.__globals__, conditional_update=update)
    exec(compile(source.replace(marker, hook + marker), "<conditional frozen driver>", "exec"), namespace)
    return namespace["__call__"]
