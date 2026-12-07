"""Bounded compact LP polishing on one admissible physical sign pattern."""

from __future__ import annotations

from time import perf_counter

import highspy
import numpy as np

from screening import cfg


def fixed_pattern(arm, parent, window, plan, upper, started):
    """Refine the full original objective on fixed signs via the same cut oracles.

    The restricted LP supplies candidate plans only. Its lower bound is never
    used as a bound for the original unrestricted problem.
    """
    limit = min(started + arm.budget - .002, perf_counter() + .024)
    if limit - perf_counter() < .004:
        return plan, upper
    entry = perf_counter()
    before = upper
    lp = parent.getLp()
    clone = cfg.exact_benders.highs_model()
    if clone.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to copy compact LP for sign-pattern refit")
    clone.setOptionValue("solver", "simplex")
    clone.setOptionValue("simplex_strategy", 1)
    clone.setOptionValue("presolve", "off")
    relevant = np.flatnonzero(window.mode).astype(np.int32)
    fixed = np.ascontiguousarray(plan[relevant, 0] > 1e-8, dtype=np.float64)
    status = clone.changeColsBounds(len(relevant), relevant * 5 + 4, fixed, fixed)
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError("Unable to fix proposed physical pattern")
    basis = parent.getBasis()
    if basis.valid:
        clone.setBasis(basis)
    parent_risk = arm.risk
    fresh = cfg.LabeledRisk(window, parent_risk.net, parent_risk.mass, parent_risk.eta,
                           parent.getNumCol(), arm.scan, cfg.FUSED_SCAN)
    expectation = cfg.PrefixStagePool(window, lp)

    calls = 0
    while limit - perf_counter() > .001:
        now = perf_counter()
        values, _, _, _ = cfg.exact_benders.elapsed_run(clone, now, limit - now)
        calls += 1
        if values is None:
            break
        plan, upper = cfg.exact_benders.incumbent(window, values, plan, upper)
        added_risk = fresh.separate(clone, values)
        added_expectation = expectation.separate(clone, values)
        if not (added_risk or added_expectation):
            break
    arm.data["refit_attempts"] += 1
    arm.data["refit_calls"] += calls
    arm.data["refit_wall"] += perf_counter() - entry
    arm.data["refit_improved_upper"] += max(0., before - upper)
    return plan, upper
