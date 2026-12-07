"""Set the physical power rating in an isolated process using the R7 stack."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def configure_power(power):
    """Update imported-by-value constants before constructing the solver drivers."""
    if not np.isfinite(power) or power <= 0:
        raise ValueError("Battery power must be positive and finite")
    required = {
        "convex_chain", "coordinates", "cut_dispatch", "exact_benders", "lagrange",
        "native_pipeline", "numerical", "path_dispatch", "scenario_scale",
        "pilot_work.recourse_pilot",
    }
    bindings = []
    for name, module in tuple(sys.modules.items()):
        source = getattr(module, "__file__", None)
        original = getattr(module, "POWER", None)
        if source and isinstance(original, (float, int)) and Path(source).resolve().is_relative_to(ROOT):
            module.POWER = float(power)
            bindings.append(name)
    assert required.issubset(bindings), required.difference(bindings)

    # The existing audit's keyword-only default was bound at import time.
    audit = sys.modules["audit_certificates"]
    from replay_factorial import verify_plan

    verify_plan.__globals__["plan_residuals"] = partial(audit.plan_residuals, power=float(power))
    return sorted(bindings)


def verify_power_guards(power, capacity, existing, bindings):
    """Check bounds, both incumbent guards and the compiled-driver namespaces."""
    import coordinates
    import cut_dispatch
    import morales_current
    import native_pipeline
    import scenario_scale

    assert "morales_current" in bindings
    for module in bindings:
        assert sys.modules[module].POWER == power

    # The warm wrappers use copied globals, so check them explicitly after compilation.
    for driver in (*existing.DRIVERS.values(), existing.factorial.WarmBatterySolver.__call__):
        assert driver.__globals__["POWER"] == power, driver

    horizon = 2
    stamp = np.array(["2000-01-01T08:30", "2000-01-01T09:00"], dtype="datetime64[m]")
    timestamps = __import__("pandas").DatetimeIndex(stamp)
    net = np.full((20, horizon), -2.0 * power)
    window = cut_dispatch.Window.make(net, timestamps, capacity / 2., capacity, power)
    explicit = coordinates.explicit_soc(window, integral=True)
    signed = cut_dispatch.core_lp(window, integral=True)
    assert np.all(np.asarray(explicit.col_upper_)[:5 * horizon].reshape(horizon, 5)[:, :2] == power)
    assert signed.col_upper_[0] == power * cut_dispatch.ETA
    assert signed.col_lower_[0] == -power / cut_dispatch.ETA
    assert signed.col_upper_[1] == power and signed.col_lower_[1] == -power
    assert morales_current.POWER == power

    candidate = window.idle()
    candidate[0, 0] = power + 1.
    candidate[:, 2] += cut_dispatch.DT * cut_dispatch.ETA * candidate[0, 0]
    assert max(candidate[:, 2]) <= .9 * capacity
    encoded = window.encode(candidate)
    idle = window.idle()
    idle_score = window.base_cost(idle)
    assert window.base_cost(candidate) < idle_score
    old, upper = cut_dispatch.incumbent(window, encoded, idle, idle_score)
    assert old is idle and upper == idle_score

    def reject_before_score(*args):
        raise AssertionError("Oversize candidate reached native-path scoring")

    old, upper = native_pipeline.feasible_incumbent(
        SimpleNamespace(score=reject_before_score), window, encoded, idle, idle_score)
    assert old is idle and upper == idle_score
    try:
        scenario_scale.physical_score(window, candidate)
    except AssertionError:
        pass
    else:
        raise AssertionError("Independent scorer accepted an oversize charge action")

    return {
        "explicit_power_upper_kw": float(explicit.col_upper_[0]),
        "signed_power_lower_kw": float(signed.col_lower_[1]),
        "signed_power_upper_kw": float(signed.col_upper_[1]),
        "oversize_proposed_charge_kw": float(candidate[0, 0]),
        "oversize_has_feasible_soc_and_lower_cost": True,
        "oversize_rejected_by_original_and_native_incumbents": True,
        "oversize_rejected_by_independent_scorer": True,
        "copied_driver_globals_verified": True,
        "power_bindings": bindings,
    }
