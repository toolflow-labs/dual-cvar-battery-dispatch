"""Crosscheck signed and native formulations under mixed surplus and tail cases."""
from pathlib import Path

import numpy as np
import pandas as pd

from certified_solvers import ABS_GAP, GAP, METHODS, solve
from followup_mipspeed.modes import solve as solve_native

HERE = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(401)
    times = pd.date_range("2017-01-04 16:00", periods=8, freq="30min")
    fixtures = [
        ("positive", rng.uniform(2, 100, (12, 8)), 100.0, times),
        ("surplus_near_full", -rng.uniform(5, 50, (12, 8)), 179.5, times),
        ("mixed_near_full", rng.uniform(-12, 6, (12, 8)), 179.5, times),
        ("includes_import_limit", rng.uniform(-20, 420, (12, 8)), 20.2, times),
        ("duplicated_masses", np.repeat(rng.uniform(-40, 50, (6, 8)), [1, 2, 3, 4, 1, 1], axis=0), 130., times),
        ("zero_net", np.zeros((12, 8)), 35., times),
    ]
    with np.load(HERE / "panel/site2.npz", allow_pickle=False) as panel:
        for day, step in ((0, 35), (2, 17), (5, 35), (8, 17), (11, 35)):
            fixtures.append((f"site2_{day}_{step}", panel["c4"][day, step, :, :8], 100.,
                             panel["target"][day, step, :8]))
    rows = []
    for case, scenarios, state, targets in fixtures:
        reference = solve_native(scenarios, targets, state, method="full", time_limit=10.0, gap=1e-8, abs_gap=1e-6)
        if not reference.certified:
            raise RuntimeError(f"Native reference failed to close in {case}")
        for method in METHODS:
            result = solve(scenarios, targets, state, method=method, time_limit=2.)
            if result.objective + 1e-5 < reference.lower_bound or result.lower > reference.objective + 1e-5:
                raise RuntimeError(f"Disjoint certified intervals in {case}, {method}")
            if method in {"warm", "strong"} and result.objective - reference.objective > max(
                ABS_GAP, GAP*abs(result.objective)
            ) + 1e-5:
                raise RuntimeError(f"Exact formulation mismatch in {case}, {method}")
            rows.append(dict(case=case, method=method, objective_native=reference.objective,
                             lower_native=reference.lower_bound, objective=result.objective,
                             lower_bound=result.lower, relative_gap_pct=result.relative_gap, tight=result.tight,
                             conflicts=result.initial_conflicts, promoted=result.promoted, calls=result.calls))
    exhausted = solve(fixtures[0][1], times, 100., method="screen", time_limit=1e-6)
    assert not exhausted.tight and np.isneginf(exhausted.lower) and np.all(exhausted.plan[:, 2] == 100.)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "formulation_checks.csv", index=False)
    print(f"Crosschecked {len(table)} case-method combinations, plus a budget-exhaustion fallback.")


if __name__ == "__main__":
    main()
