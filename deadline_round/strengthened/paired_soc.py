"""Paired benchmark with published state-of-charge strengthening in both arms."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from csv import DictWriter
from pathlib import Path
import sys
from unittest.mock import patch

import highspy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "curves"))

import replay_budgets as replay
from replay_budgets import cut_dispatch, lazy_marginal, path_dispatch

from cut_dispatch import DT, ETA, LOSS, SparseRows, core_lp as original_core


def add_soc_bounds(window, *, integral, epigraphs=0):
    """Limit pre-update energy plus charge and minus discharge on each step."""
    lp = original_core(window, integral=integral, epigraphs=epigraphs)
    model = SparseRows(lp)
    positions = 5 * np.arange(window.h, dtype=np.int32)
    upper = model.row_bounds(window.h, -np.inf, LOSS * .9 * window.capacity)
    lower = model.row_bounds(window.h, LOSS * .1 * window.capacity, np.inf)
    for rows, coefficients in (
        (upper, (-DT, DT * ETA, LOSS)),
        (lower, (DT * ETA**2, -DT * ETA, LOSS)),
    ):
        for offset, value in enumerate(coefficients):
            model.append(rows, positions + offset, value)
    return model.build()


def check_physical_rows(case):
    _, _, profiles, dates, limit = case
    window = replay.Window.make(profiles, dates, replay.INITIAL, replay.CAPACITY, limit)
    lp = add_soc_bounds(window, integral=False)
    matrix = cut_dispatch.csr_matrix(
        (lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
        shape=(lp.num_row_, lp.num_col_),
    )
    lower = np.asarray(lp.row_lower_)[-2 * window.h:]
    upper = np.asarray(lp.row_upper_)[-2 * window.h:]
    rng = np.random.default_rng(20131205)

    # Include trajectories that reach each limit as well as mixed dispatch paths.
    patterns = np.vstack((np.ones(window.h), -np.ones(window.h),
                          rng.uniform(-1., 1., (2, window.h))))
    for pattern in patterns:
        energy = window.initial
        plan = np.zeros((window.h, 3))
        for step, change in enumerate(pattern):
            charge_headroom = max(0., (.9 * window.capacity - energy) / (ETA * DT))
            discharge_headroom = max(0., (energy - .1 * window.capacity) * ETA / DT)
            charge = max(change, 0.) * min(cut_dispatch.POWER, charge_headroom)
            discharge = max(-change, 0.) * min(cut_dispatch.POWER, discharge_headroom)
            energy += DT * (ETA * charge - discharge / ETA)
            plan[step] = charge, discharge, energy
        expected = np.r_[LOSS * (plan[:, 2] + DT * plan[:, 1] / ETA),
                         LOSS * (plan[:, 2] - DT * ETA * plan[:, 0])]
        observed = matrix[-2 * window.h:] @ np.r_[window.encode(plan), 0.]
        np.testing.assert_allclose(observed, expected, rtol=2e-13, atol=1e-10)
        assert np.all(observed >= lower - 1e-9) and np.all(observed <= upper + 1e-9)


def measure(case, budget, method, strengthened):
    with ExitStack() as context:
        if strengthened:
            for module in (cut_dispatch, path_dispatch, lazy_marginal):
                context.enter_context(patch.object(module, "core_lp", add_soc_bounds))
        row = replay.measure(case, budget, method, "scale")
    return dict(row, soc_strengthened=strengthened)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, nargs="+", required=True)
    parser.add_argument("--site", choices=("c", "f"), nargs="+", default=["f"])
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    frozen = [
        case for case in replay.cases("scale")
        if case[0] in options.site and len(case[2]) == 800
    ]
    for site in options.site:
        assert sum(case[0] == site for case in frozen) == 12
    arms = ((False, "matrix_adaptive"), (True, "matrix_adaptive"),
            (False, "lazy_hull"), (True, "lazy_hull"))
    rows = []
    options.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"HiGHS {highspy.Highs().version()}", flush=True)
    with options.out.open("w", newline="") as output:
        writer = DictWriter(output, fieldnames=(*replay.COLUMNS, "soc_strengthened"))
        writer.writeheader()
        for key, case in enumerate(frozen):
            check_physical_rows(case)
            for budget in options.budget:
                offset = (key + options.budget.index(budget)) % len(arms)
                group = [measure(case, budget, method, stronger)
                         for stronger, method in arms[offset:] + arms[:offset]]
                max_lower = max(row["end_lower"] for row in group)
                min_upper = min(row["end_upper"] for row in group)
                assert max_lower <= min_upper + 1e-4, group
                writer.writerows(group)
                rows += group
                output.flush()
                print(case[0], case[1], budget, "complete", flush=True)
    panel = pd.DataFrame(rows)
    summary = panel.groupby(["site", "budget_s", "method", "soc_strengthened"], as_index=False).agg(
        windows=("origin", "count"), strict_certificates=("strict_certificate", "sum"),
        available_better_than_idle=("better_than_idle", "sum"), end_p50_s=("elapsed_s", "median"),
        cutoff_objective_p50=("cutoff_upper", "median"), end_bound_p50=("end_lower", "median"),
    )
    summary.to_csv(options.out.with_name(f"{options.out.stem}_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
