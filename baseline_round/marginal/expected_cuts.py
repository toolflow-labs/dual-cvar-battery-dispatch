"""Use ordinary expected-cost subgradient cuts with the same exact CVaR Benders."""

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
from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, LOSS, PEAK_WEIGHT, POWER,
    SparseRows, append_support,
)

BLOCK = 4


class ExpectedCostCuts:
    """This master generates stage supports directly from full-path subgradients."""

    def __init__(self, window, lp):
        self.window = window
        self.core_columns = 5 * window.h + 1
        self.starts = np.arange(0, window.h, BLOCK)
        self.expected_terms = len(self.starts)
        self.active_columns = self.core_columns + np.arange(self.expected_terms)
        self.seen = set()

    def stage_supports(self, values):
        window = self.window
        decision = values[:5 * window.h].reshape(window.h, 5)
        rate, power, _, _, mode = decision.T
        direct = -window.net - np.where(window.mode, power, ETA * rate)
        perspective = (ETA**2 * power - ETA * rate) / LOSS + window.net * (mode - 1.)
        perspective[:, ~window.mode] = -np.inf
        perspective[window.net >= POWER] = -np.inf
        use_second = perspective > np.maximum(0., direct)
        use_first = (direct > 0.) & ~use_second
        grid_import = window.net + power - window.limit
        exp_multiplier = DT * (window.prices - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT)
        imp_multiplier = DT * EXPECTED_LOSS_WEIGHT
        export = np.maximum(np.maximum(direct, 0.), perspective)
        value_by_stage = (exp_multiplier * export.mean(axis=0) +
                          imp_multiplier * np.maximum(grid_import, 0.).mean(axis=0))
        first_mass, second_mass = use_first.mean(axis=0), use_second.mean(axis=0)
        stage = np.zeros_like(decision)
        stage[:, 0] = (-ETA * first_mass * ~window.mode - ETA / LOSS * second_mass) * exp_multiplier
        stage[:, 1] = ((-first_mass * window.mode + ETA**2 / LOSS * second_mass) * exp_multiplier +
                       imp_multiplier * (grid_import > 0.).mean(axis=0))
        stage[:, 4] = exp_multiplier * (window.net * use_second).mean(axis=0)
        gradients = np.zeros((self.expected_terms, window.h, 5))
        slots = np.arange(window.h)
        gradients[slots // BLOCK, slots] = stage
        gradients = gradients.reshape(self.expected_terms, -1)
        values = np.add.reduceat(value_by_stage, self.starts)
        return values, gradients, values - gradients @ decision.ravel()

    def generate(self, solver, values):
        expected, gradients, intercepts = self.stage_supports(values)
        active = expected - values[self.active_columns] > 1e-7
        return append_support(solver, (expected, gradients, intercepts),
                              self.core_columns, active, self.seen)

    def seed(self, solver, window, plan):
        solution = np.r_[window.encode(plan), np.zeros(solver.getNumCol() - 5 * window.h)]
        return self.generate(solver, solution)

    def separate(self, solver, values):
        return self.generate(solver, values)


def expected_model(window, strong=True):
    if not strong:
        raise ValueError("The ordinary-cut form also uses the strengthened export hull")
    expected_terms = (window.h + BLOCK - 1) // BLOCK
    model = SparseRows(exact_benders.add_soc_bounds(window, integral=False, epigraphs=expected_terms))
    eta_energy = model.variables(CVAR_WEIGHT)[0]
    eta_peak = model.variables(PEAK_WEIGHT)[0]
    net, counts = np.unique(window.net, axis=0, return_counts=True)
    return model.build(), eta_energy, eta_peak, net, counts / len(window.net)


def ordinary_cost_cuts(window, *, budget, start=None, method="benders_expected_cuts"):
    with (patch.object(exact_benders, "marginal_model", expected_model),
          patch.object(exact_benders, "MarginPool", ExpectedCostCuts)):
        return exact_benders.solve(window, budget=budget, start=start, method="benders")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", type=float, nargs="+", default=[.25, 1.25, 2.5])
    cli.add_argument("--cpus", type=int, nargs="+", default=[6, 7, 8])
    cli.add_argument("--out", type=Path, default=HERE / "grouped_expected_comparison.csv")
    args = cli.parse_args()
    replay.SOLVERS["benders_expected_cuts"] = (exact_benders, ordinary_cost_cuts)
    replay.SOLVERS["benders"] = (exact_benders, exact_benders.solve)
    pairs = fixed_jobs(args.budget, ["benders_expected_cuts", "benders"])
    write_jobs(args.out, pairs, run_exact, args.cpus)


if __name__ == "__main__":
    main()
