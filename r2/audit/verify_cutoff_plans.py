"""Reconstruct the frozen reduction cases and independently score saved plans."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/reduction"))
import benchmark  # noqa: E402
from cut_dispatch import DT, ETA, CVAR_WEIGHT, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS  # noqa: E402
from cut_dispatch import PEAK_WEIGHT, POWER, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, Window  # noqa: E402


def discrete_expected_shortfall(values):
    """Upper-tail mean from sorted order and an exact fractional last element."""
    ordered = np.sort(values)[::-1]
    mass = len(values) * TAIL_MASS
    integral = int(np.floor(mass))
    fraction = mass - integral
    extra = ordered[integral] * fraction if fraction else 0.0
    return (np.sum(ordered[:integral]) + extra) / mass


def verify_plan(window, plan):
    assert plan.shape == (window.h, 3) and np.isfinite(plan).all()
    charge, discharge, energy = plan.T
    assert np.min(plan[:, :2]) >= -2e-6
    assert np.max(plan[:, :2]) <= POWER + 2e-5
    assert np.max(np.minimum(charge, discharge)) <= 1e-7
    assert energy.min() >= .1 * window.capacity - 2e-5
    assert energy.max() <= .9 * window.capacity + 2e-5
    physical_energy = window.initial + DT * np.cumsum(ETA * charge - discharge / ETA)
    np.testing.assert_allclose(physical_energy, energy, atol=2e-6, rtol=0.0)
    net = window.net + (charge - discharge)
    bought = np.clip(net, 0.0, None)
    sold = np.clip(-net, 0.0, None)
    overload = np.clip(net - window.limit, 0.0, None)
    energy_loss = DT * np.sum(sold + overload, axis=1)
    peak_loss = np.max(sold[:, :PEAK_STEPS], axis=1)
    cost = DT * np.sum(bought * window.prices - sold * EXPORT_PRICE, axis=1).mean()
    cost += DT * THROUGHPUT_WEIGHT * np.sum(charge + discharge)
    cost += TERMINAL_WEIGHT * abs(energy[-1] - window.capacity / 2)
    cost += EXPECTED_LOSS_WEIGHT * energy_loss.mean()
    energy_risk = discrete_expected_shortfall(energy_loss)
    peak_risk = discrete_expected_shortfall(peak_loss)
    cost += CVAR_WEIGHT * energy_risk + PEAK_WEIGHT * peak_risk
    return cost, energy_risk, peak_risk


def fingerprints(fixtures):
    result = []
    for key, case in sorted(fixtures.items()):
        _, _, net, stamps, limit = case
        payload = np.ascontiguousarray(net, dtype="<f8").tobytes()
        payload += np.asarray(stamps, dtype="datetime64[ns]").astype("<i8").tobytes()
        payload += np.asarray([limit], dtype="<f8").tobytes()
        cohort, panel, site, origin, paths = key
        result.append({
            "cohort": cohort, "panel": panel, "site": site, "origin": origin,
            "paths": paths, "horizon": net.shape[1], "sha256": hashlib.sha256(payload).hexdigest(),
        })
    return result


def audit(path, cohort_override=None, scenario_count=None):
    frame = pd.read_csv(path)
    keys = ("cohort", "panel", "site", "origin", "paths")
    if cohort_override is not None:
        frame["cohort"] = cohort_override
    fixtures = {}
    for cohort in frame.cohort.unique():
        for panel, case in benchmark.cases(cohort):
            site, origin, net, _, _ = case
            if scenario_count is not None and len(net) != scenario_count:
                continue
            identity = (cohort, panel, site, origin, len(net))
            assert identity not in fixtures
            fixtures[identity] = case
    assert set(fixtures) == set(frame[list(keys)].itertuples(index=False, name=None))
    errors = []
    for row in frame.itertuples(index=False):
        identity = tuple(getattr(row, field) for field in keys)
        _, _, net, stamps, limit = fixtures[identity]
        window = Window.make(net, stamps, benchmark.replay.INITIAL, benchmark.replay.CAPACITY, limit)
        observed = verify_plan(window, np.asarray(json.loads(row.cutoff_plan)))
        reference = row.cutoff_upper, row.cutoff_energy_cvar, row.cutoff_peak_cvar
        np.testing.assert_allclose(observed, reference, atol=8e-8, rtol=2e-13)
        errors.append(np.abs(np.subtract(observed, reference)))
    return {
        "rows_independently_rescored": len(errors),
        "cohort_labelled_cases": len(fixtures),
        "distinct_site_time_scale_keys": len({identity[2:] for identity in fixtures}),
        "max_objective_difference": float(np.max(errors, axis=0)[0]),
        "max_energy_cvar_difference": float(np.max(errors, axis=0)[1]),
        "max_peak_cvar_difference": float(np.max(errors, axis=0)[2]),
    }, fingerprints(fixtures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--cohort", help="Frozen source panel if the CSV has no cohort label")
    parser.add_argument("--paths", type=int, help="Scenario count when auditing a frozen subset")
    parser.add_argument("--out", type=Path, help="Optional audit output folder")
    args = parser.parse_args()
    result, windows = audit(args.csv_file, args.cohort, args.paths)
    output = json.dumps(result, indent=2) + "\n"
    print(output, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "cutoff_plan_audit.json").write_text(output)
        pd.DataFrame(windows).to_csv(args.out / "cutoff_plan_windows.csv", index=False)


if __name__ == "__main__":
    main()
