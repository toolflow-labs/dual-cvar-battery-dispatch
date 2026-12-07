"""Keep Benders risk cuts fixed and isolate the exact expected-cost formulation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "benders")]

import exact_benders
from common_panel import fixed_jobs, replay, run_exact, write_jobs
from cut_dispatch import (CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS,
                          PEAK_WEIGHT, POWER, SparseRows)


class AllMarginalRows:
    """The master already has all expected-cost rows."""

    def __init__(self, window, lp):
        pass

    def seed(self, solver, window, plan):
        pass

    def separate(self, solver, values):
        return 0


def direct_marginal(window, strong=True):
    """Build expected export and excess by the original path-period epigraphs."""
    if not strong:
        raise ValueError("The direct form uses the same mode-strengthened export hull")
    model = SparseRows(exact_benders.add_soc_bounds(window, integral=False))
    eta_energy = model.variables(CVAR_WEIGHT)[0]
    eta_peak = model.variables(PEAK_WEIGHT)[0]
    net, counts = np.unique(window.net, axis=0, return_counts=True)
    mass = counts / len(window.net)

    path, period = np.nonzero(net < POWER)
    n = net[path, period]
    modes = window.mode[period]
    export_cost = DT * mass[path] * (window.prices[period] - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
    export = model.variables(export_cost)
    direct = model.row_bounds(len(period), -n, np.inf)
    model.append(direct, export, 1.)
    model.append(direct, 5 * period + modes, np.where(modes, 1., ETA))

    if modes.any():
        scenario = n[modes]
        t = 5 * period[modes]
        perspective = model.row_bounds(len(t), -scenario, np.inf)
        model.append(perspective, export[modes], 1.)
        model.append(perspective, t, ETA / LOSS)
        model.append(perspective, t + 1, -ETA**2 / LOSS)
        model.append(perspective, t + 4, -scenario)

    path, period = np.nonzero(net + POWER > window.limit)
    excess = model.variables(DT * EXPECTED_LOSS_WEIGHT * mass[path])
    import_rows = model.row_bounds(len(period), net[path, period] - window.limit, np.inf)
    model.append(import_rows, excess, 1.)
    model.append(import_rows, 5 * period + 1, -1.)
    return model.build(), eta_energy, eta_peak, net, mass


def ordinary_benders(window, *, budget, start=None, method="benders_direct_expectation"):
    with (patch.object(exact_benders, "marginal_model", direct_marginal),
          patch.object(exact_benders, "MarginPool", AllMarginalRows)):
        return exact_benders.solve(window, budget=budget, start=start, method="benders")


def compiled_benders(window, *, budget, start=None, method="benders_full_marginal"):
    with patch.object(exact_benders, "MarginPool", AllMarginalRows):
        return exact_benders.solve(window, budget=budget, start=start, method="benders")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", type=float, nargs="+", default=[.25, 1.25, 2.5])
    cli.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3])
    cli.add_argument("--out", type=Path, default=HERE / "same_benders_marginal.csv")
    args = cli.parse_args()
    replay.SOLVERS["benders_direct_expectation"] = (exact_benders, ordinary_benders)
    replay.SOLVERS["benders_full_marginal"] = (exact_benders, compiled_benders)
    replay.SOLVERS["benders"] = (exact_benders, exact_benders.solve)
    arms = ["benders_direct_expectation", "benders_full_marginal", "benders"]
    write_jobs(args.out, fixed_jobs(args.budget, arms), run_exact, args.cpus)


if __name__ == "__main__":
    main()
