"""Summarize final and retried field certificates without writing any per-issue records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import private_path

import numpy as np
import pandas as pd


def audit(path, previous_path):
    data = pd.read_csv(path)
    previous = pd.read_csv(previous_path)
    identity = ["timestamp", "month", "pre_dispatch_kw", "threshold_kw", "dispatch_reset",
                "scenario_fingerprint", "policy", "power_kw", "capacity_kwh"]
    pd.testing.assert_frame_equal(data[identity], previous[identity])
    assert data.power_kw.eq(50.).all() and data.capacity_kwh.eq(100.).all()
    assert data.timestamp.is_unique
    assert not data.empty
    assert data.month.eq(pd.to_datetime(data.timestamp).dt.month).all()

    solved = data.scenario_fingerprint.notna()
    retried = data.retried
    metadata = json.loads(path.with_name(path.name.replace("steps_", "manifest_", 1)).with_suffix(".json").read_text())
    retry_enabled = metadata["retry_budget_s"] > 0
    assert (solved & ~data.initial_certified & retry_enabled).equals(retried)
    assert data.retry_objective_gap.notna().equals(retried)
    assert data.initial_objective_gap.notna().equals(solved)
    assert data.loc[retried, "retry_solver_s"].gt(0.).all()
    assert data.loc[~retried, "retry_solver_s"].eq(0.).all()
    assert data.status.eq("numerically_certified").equals(data.certificate)
    assert data.status.eq("feasible_incumbent_gap").equals(solved & ~data.certificate)

    np.testing.assert_allclose(data.solver_s, data.initial_solver_s + data.retry_solver_s, atol=1e-9, rtol=0.)
    gap = data.objective_upper - data.objective_lower
    tolerance = np.maximum(.002, 1e-4 * data.objective_upper.abs()) + 3e-6
    assert data.objective_upper.notna().equals(solved) and data.objective_lower.notna().equals(solved)
    assert np.isfinite(data.loc[solved, ["objective_upper", "objective_lower"]]).all().all()
    np.testing.assert_allclose(data.objective_gap, gap, atol=1e-8, rtol=0.)
    assert gap.ge(-1e-7).equals(solved)
    assert gap.le(tolerance + 2e-8).equals(data.certificate)

    for column in ("charge_kw", "discharge_kw"):
        assert data[column].between(-2e-6, data.power_kw + 2e-5).all()
    assert np.minimum(data.charge_kw, data.discharge_kw).le(1e-7).all()
    np.testing.assert_allclose(
        data.post_dispatch_kw, data.pre_dispatch_kw + data.charge_kw - data.discharge_kw, atol=1e-7, rtol=0.
    )
    np.testing.assert_allclose(
        data.soc_after_kwh, data.soc_before_kwh + .5 * (.95 * data.charge_kw - data.discharge_kw / .95),
        atol=2e-6, rtol=0.
    )
    assert data.soc_after_pct.between(10. - 2e-5, 90. + 2e-5).all()
    reset = ~pd.to_datetime(data.timestamp).diff().eq(pd.Timedelta(minutes=30))
    assert reset.equals(data.dispatch_reset)
    assert data.loc[reset, "soc_before_kwh"].eq(data.loc[reset, "capacity_kwh"] * .5).all()
    np.testing.assert_allclose(
        data.loc[~reset, "soc_before_kwh"], data.soc_after_kwh.shift().loc[~reset], atol=1e-8, rtol=0.
    )
    applied = data.charge_kw - data.discharge_kw
    previous_applied = previous.charge_kw - previous.discharge_kw
    return {
        "power_kw": data.power_kw.iloc[0],
        "capacity_kwh": data.capacity_kwh.iloc[0],
        "policy": data.policy.iloc[0],
        "metered_intervals": len(data),
        "solved_issues": int(solved.sum()),
        "initial_certificates": int(data.initial_certified.sum()),
        "retry_calls": int(retried.sum()),
        "final_certificates": int(data.certificate.sum()),
        "unresolved_after_retry": int((solved & ~data.certificate).sum()),
        "late_initial_calls": int(data.initial_solver_s.gt(metadata["per_solve_budget_s"]).sum()),
        "late_retry_calls": int(data.retry_solver_s.gt(metadata["retry_budget_s"]).sum()),
        "largest_gap_to_tolerance_ratio": float((gap[solved] / tolerance[solved]).max()),
        "peak_export_kw": float(data.export_kw.max()),
        "export_kwh": float(data.export_kwh.sum()),
        "import_excess_kwh": float(data.import_excess_kwh.sum()),
        "first_actions_changed_vs_1s": int((applied - previous_applied).abs().gt(1e-6).sum()),
        "previous_peak_export_kw": float(previous.export_kw.max()),
        "previous_export_kwh": float(previous.export_kwh.sum()),
        "previous_import_excess_kwh": float(previous.import_excess_kwh.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--previous-runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.runs = private_path(options.runs)
    options.previous_runs = private_path(options.previous_runs)
    options.out = private_path(options.out)
    outcomes = [audit(path, options.previous_runs / path.name)
                for path in sorted(options.runs.glob("steps_*.csv"))]
    summary = pd.DataFrame(outcomes)
    if len(summary) != 3 or set(summary.policy) != {"cumulative", "peak", "dual"}:
        raise ValueError("Expected one 50 kW / 100 kWh replay for each risk policy")
    summary.to_csv(options.out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
