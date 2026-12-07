"""Separable battery Lagrangian certificate from the risk master's own row duals."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "baseline_round"),
    *(str(ROOT / "baseline_round" / item) for item in ("marginal", "risk_redesign", "benders")),
    *(str(ROOT / "next_round" / item) for item in ("kernel", "new_solver", "risk_method")),
]

from condensed_master import condensed_soc
from cut_dispatch import (
    ABS_TOL, CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE,
    LOSS, NUM_TOL, PEAK_WEIGHT, POWER, REL_TOL, TERMINAL_WEIGHT,
    THROUGHPUT_WEIGHT, Result,
)
from interior_native import NativeViolationOnly
from native_pipeline import FUSED_SCAN
from prefix_direct import PrefixStagePool, stage_model
from structured_cvar import CUT_TOL, exact_benders


BASELINE = "condensed_inout"
BOUND = "physical_dual_bound"
PRUNE = "physical_dual_branch"
CHAIN = "dual_soc_chain"
CHAIN_EARLY = "early_dual_soc_chain"
CHAIN_GROUPED = "grouped_dual_soc_chain"
CHAIN_ADAPTIVE = "gap_budget_dual_soc_chain"
METHODS = (BASELINE, BOUND, PRUNE)


class LabeledRisk(NativeViolationOnly):
    """Keep the same selected cuts while retaining their original tail mass."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def _add_tag(self, rows, tagged, metric, row, ids, weights, data):
        if row is None:
            return False
        rows.append(row)
        times = data[1][ids].copy() if metric == 1 else None
        tagged.append((metric, ids.copy(), weights.copy(), times))
        return True

    def separate(self, solver, values, *, promote=True):
        self.calls += 1
        data, tails = self.evaluate(values)
        violations = [data[0][m, ids] @ weight - values[self.eta[m]]
                      for m, (ids, weight, _) in enumerate(tails)]
        used = np.zeros(2, dtype=bool)
        rows, tags = [], []
        current = values[:self.core_size]
        if 2 <= self.calls <= 12 and max(violations) > CUT_TOL:
            auxiliary = .5 * (current + self.reference)
            aux_data, aux_tails = self.evaluate_interior(auxiliary)
            for metric, (ids, weight, _) in enumerate(aux_tails):
                if violations[metric] <= CUT_TOL:
                    continue
                columns, slopes, rhs = self.affine_support(metric, ids, weight, auxiliary, aux_data)
                slack = rhs + slopes @ values[columns] - values[self.eta[metric]]
                if slack > CUT_TOL:
                    row = self.candidate(metric, columns, slopes, rhs, [self.eta[metric]], [1.])
                    used[metric] = self._add_tag(rows, tags, metric, row, ids, weight, aux_data)
        self.reference = .7 * self.reference + .3 * current
        for metric, (ids, weights, _) in enumerate(tails):
            if violations[metric] > CUT_TOL and not used[metric]:
                row = self.supporting_row(metric, metric, ids, weights, values, data)
                self._add_tag(rows, tags, metric, row, ids, weights, data)
        first_row = solver.getNumRow()
        count = self.install(solver, rows)
        assert count == len(tags)
        self.records.extend((first_row + index, *tag) for index, tag in enumerate(tags))
        return count

    def mixture(self, dual):
        """Sum active row weights, capped by their epigraph's objective coefficient."""
        coefficients = np.zeros(2)
        energy = np.zeros(len(self.mass))
        peak = np.zeros_like(self.net)
        for row, metric, ids, weights, times in self.records:
            coefficient = max(0., dual[row])
            if coefficient == 0.:
                continue
            coefficients[metric] += coefficient
            if metric == 0:
                np.add.at(energy, ids, coefficient * weights)
            else:
                np.add.at(peak, (ids, times), coefficient * weights)
        energy /= max(1., coefficients[0] / CVAR_WEIGHT)
        peak /= max(1., coefficients[1] / PEAK_WEIGHT)
        return energy, peak


class BatteryDual:
    def __init__(self, window, risk):
        self.window = window
        self.risk = risk
        lengths = np.where(window.mode, 7, 5)
        self.balance = np.r_[0, np.cumsum(lengths[:-1])]
        self.upper = self.balance + lengths - 2
        self.lower = self.balance + lengths - 1
        paths = risk.net.T
        self.reverse = -paths
        self.imports = window.limit - paths
        points = np.clip(np.column_stack(
            (self.reverse, self.imports, np.zeros(window.h))), -POWER, POWER)
        self.order = np.argsort(points, axis=1, kind="stable")
        self.sorted = np.take_along_axis(points, self.order, axis=1)
        self.start_gap = np.diff(np.column_stack((np.full(window.h, -POWER), self.sorted)), axis=1)

    def stage_minima(self, charge_slope, discharge_slope, reverse_weight, import_weight):
        # At -POWER, only hinges whose true breakpoints are at or below -POWER
        # are already active on their post-breakpoint slope. Out-of-box knots
        # are clipped and therefore receive zero-length moves at the boundary.
        start_value = (
            -POWER * discharge_slope
            + (reverse_weight * np.maximum(self.reverse + POWER, 0)).sum(axis=1)
            + (import_weight * np.maximum(-POWER - self.imports, 0)).sum(axis=1)
        )
        initial_slope = discharge_slope - reverse_weight.sum(axis=1)
        increments = np.column_stack((reverse_weight, import_weight, charge_slope - discharge_slope))
        slopes = initial_slope[:, None] + np.cumsum(
            np.take_along_axis(increments, self.order, axis=1), axis=1)
        arrival = np.column_stack((initial_slope, slopes[:, :-1]))
        value = start_value[:, None] + np.cumsum(arrival * self.start_gap, axis=1)
        finish = value[:, -1] + slopes[:, -1] * (POWER - self.sorted[:, -1])
        charge = np.minimum(finish, np.min(np.where(self.sorted >= 0, value, np.inf), axis=1))
        discharge = np.minimum(start_value, np.min(np.where(self.sorted <= 0, value, np.inf), axis=1))
        return charge, discharge

    def bound(self, dual):
        window = self.window
        y = dual[self.balance]
        upper_row = np.minimum(dual[self.upper], 0.)
        lower_row = np.maximum(dual[self.lower], 0.)
        rate = DT * (y + upper_row - ETA**2 * lower_row)
        power = DT * (window.prices + ETA * (lower_row - upper_row))
        state = np.r_[y[1:], 0.] - y - LOSS * (upper_row + lower_row)
        lo, hi, middle = np.array([.1, .9, .5]) * window.capacity
        soc = np.minimum(state * lo, state * hi)
        soc[-1] = min(state[-1] * lo + TERMINAL_WEIGHT * (middle - lo),
                      state[-1] * hi + TERMINAL_WEIGHT * (hi - middle),
                      state[-1] * middle)
        energy, peak = self.risk.mixture(dual)
        expected = self.risk.mass
        reverse = DT * ((window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)[:, None] * expected
                       + energy) + peak.T
        imports = np.broadcast_to(DT * (EXPECTED_LOSS_WEIGHT * expected + energy), reverse.shape)
        charge = power + DT * THROUGHPUT_WEIGHT + ETA * rate
        discharge = power - DT * THROUGHPUT_WEIGHT + rate / ETA
        left, right = self.stage_minima(charge, discharge, reverse, imports)
        minima = np.minimum(left, right)
        constants = (window.offset + y[0] * window.initial
                     + LOSS * (hi * upper_row.sum() + lo * lower_row.sum()) + soc.sum())
        raw = constants + minima.sum()
        guard = 2e-8 * max(1., abs(constants) + np.abs(minima).sum())
        return raw - guard, np.maximum(0., left - minima), np.maximum(0., right - minima)


class BatterySolver:
    """Fixed control algorithm with optional dual certificate before integrality."""

    def __init__(self, scan, method, *, chain=None, explicit=False):
        self.scan = scan
        self.method = method
        self.chain = chain
        self.explicit = explicit
        self.data = defaultdict(float)

    def __call__(self, window, *, budget, start=None, method=None):
        if start is None:
            start = perf_counter()
        lp, energy, peak, net, mass = stage_model(window, strong=True)
        margins = PrefixStagePool(window, lp)
        oracle = NativeViolationOnly if self.method == BASELINE else LabeledRisk
        risk = oracle(window, net, mass, [energy, peak], lp.num_col_, self.scan, FUSED_SCAN)

        # measure() wraps exact_benders.incumbent for cutoff accounting. The
        # calling scope installs the same native score in all arms.
        self.risk = risk
        solver = exact_benders.highs_model()
        solver.setOptionValue("solver", "simplex")
        solver.setOptionValue("simplex_strategy", 1)
        assert solver.passModel(lp) == highspy.HighsStatus.kOk
        best = window.idle()
        upper = window.base_cost(best)
        lower = -np.inf
        margins.seed(solver, window, best)
        seed = np.r_[window.encode(best), np.zeros(solver.getNumCol() - 5 * window.h)]
        cuts = risk.separate(solver, seed, promote=False)
        calls, spent = 0, 0.
        promoted = np.empty(0, dtype=np.int32)
        status = "No solve"

        def chain_certificate(values):
            from convex_chain import GroupedSocChain, SocChain

            solution = solver.getSolution()
            if not solution.dual_valid:
                return lower, best, upper
            before = perf_counter()
            if self.method in (CHAIN_GROUPED, CHAIN_ADAPTIVE):
                options = {} if self.method == CHAIN_GROUPED else {
                    "stage_error": .2 * max(ABS_TOL, REL_TOL * abs(upper)) / window.h}
                recovery = GroupedSocChain(window, risk, self.chain, self.explicit, **options)
            else:
                recovery = SocChain(window, risk, self.chain, self.explicit)
            bound, rates = recovery.evaluate_chain(np.asarray(solution.row_dual))
            # The recovered physical trajectory is independently scored against
            # every original scenario. It is not scored with frozen tail mass.
            core = values.copy()
            core[:5 * window.h].reshape(-1,5)[:, 0] = rates
            plan = window.decode(core)
            core[:5*window.h] = window.encode(plan)
            new_best, new_upper = exact_benders.incumbent(window, core, best, upper)
            self.data["chain_attempts"] += 1
            self.data["chain_wall"] += perf_counter() - before
            self.data["chain_raise"] += max(0., bound-lower)
            self.data["chain_upper"] += max(0., upper-new_upper)
            assert bound <= new_upper+1e-4, (bound, new_upper)
            return max(lower, bound), new_best, new_upper

        while perf_counter() - start < budget:
            if len(promoted):
                warm = window.encode(best)
                solver.setSolution(len(warm), np.arange(len(warm), dtype=np.int32), warm)
            values, info, seconds, status = exact_benders.elapsed_run(solver, start, budget)
            calls += int(seconds > 0)
            spent += seconds
            model_lower = exact_benders.valid_lower(info, status, bool(len(promoted)))
            lower = max(lower, model_lower)
            best, upper = exact_benders.incumbent(window, values, best, upper)
            threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
            if values is None or upper - lower <= threshold or perf_counter() - start >= budget:
                break

            if (self.method in (CHAIN_EARLY, CHAIN_GROUPED, CHAIN_ADAPTIVE) and calls >= 8 and not len(promoted)
                    and not self.data["chain_attempts"] and upper-lower <= 4*threshold
                    and budget-(perf_counter()-start) > .008):
                lower, best, upper = chain_certificate(values)
                threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                if upper-lower <= threshold:
                    self.data["chain_stopped"] += 1
                    break
            added = risk.separate(solver, values)
            cuts += added
            if margins.separate(solver, values) or added:
                solver.setOptionValue("presolve", "off" if not len(promoted) else "on")
                continue

            points = values[:5 * window.h].reshape(window.h, 5)
            defect = points[:, 1] - np.maximum(ETA * points[:, 0], points[:, 0] / ETA)
            violated = np.flatnonzero((defect > 3e-7) & window.mode) * 5 + 4
            modes = np.setdiff1d(violated, promoted).astype(np.int32)
            if not len(modes):
                break

            if (self.method in (CHAIN, CHAIN_EARLY, CHAIN_GROUPED, CHAIN_ADAPTIVE) and not len(promoted)
                    and budget-(perf_counter()-start) > .008):
                lower, best, upper = chain_certificate(values)
                threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                if upper-lower <= threshold:
                    self.data["chain_stopped"] += 1
                    break
            if self.method in (BOUND, PRUNE) and not len(promoted) and budget - (perf_counter()-start) > .004:
                solution = solver.getSolution()
                if solution.dual_valid:
                    before = perf_counter()
                    bound, charge, discharge = BatteryDual(window, risk).bound(np.asarray(solution.row_dual))
                    self.data["dual_attempts"] += 1
                    self.data["dual_wall"] += perf_counter() - before
                    self.data["dual_raise"] += max(0., bound-lower)
                    self.data["dual_vs_lp"] += bound-model_lower
                    assert bound <= upper + 1e-4, (bound, upper, model_lower)
                    lower = max(lower, bound)
                    if upper - lower <= threshold:
                        self.data["dual_stopped"] += 1
                        break
                    if self.method == PRUNE:
                        cannot_charge = np.flatnonzero(window.mode & (bound+charge > upper+1e-5))
                        cannot_discharge = np.flatnonzero(window.mode & (bound+discharge > upper+1e-5))
                        fixed = np.r_[cannot_charge, cannot_discharge]
                        if len(fixed):
                            assert len(np.unique(fixed)) == len(fixed)
                            sides = [0.] * len(cannot_charge) + [1.] * len(cannot_discharge)
                            assert solver.changeColsBounds(len(fixed), fixed*5+4, sides, sides) == highspy.HighsStatus.kOk
                            self.data["mode_fixed"] += len(fixed)
                            modes = np.setdiff1d(modes, fixed*5+4).astype(np.int32)
                            if not len(modes):
                                continue

            solver.setOptionValue("presolve", "on")
            solver.setOptionValue("solver", "choose")
            solver.changeColsIntegrality(
                len(modes), modes, np.full(len(modes), int(highspy.HighsVarType.kInteger), dtype=np.uint8),
            )
            promoted = np.union1d(promoted, modes)
        self.data["promoted"] = len(promoted)
        exact_benders.verify_interval(lower, upper)
        return Result(upper, min(lower, upper), best, perf_counter() - start, spent, calls,
                      solver.getNumCol(), solver.getNumRow(), status, cuts, True)
