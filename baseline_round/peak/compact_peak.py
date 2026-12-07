"""Once a scenario's leading peak is active, install its exact short epigraph."""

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
from cut_dispatch import ETA, LOSS, PEAK_STEPS, POWER


class CompactPeakRecourse(exact_benders.PathRecourse):
    """Eliminate peak-export auxiliaries while retaining original scenario mass."""

    def __init__(self, window, paths, mass, eta, first_tail, *, hybrid=False):
        super().__init__(window, paths, mass, eta, first_tail, hybrid=hybrid)
        self.installed_peak = np.zeros(len(paths), dtype=bool)

    def append_candidates(self, metric, ids, gradient, columns, constant, rows, cols, coefs, rhs):
        if metric == 0:
            super().append_candidates(metric, ids, gradient, columns, constant, rows, cols, coefs, rhs)
            return
        active = ids[~self.installed_peak[ids]]
        if not len(active):
            return
        self.installed_peak[active] = True
        prefix = self.net[active, :PEAK_STEPS]
        pos, step = np.nonzero(prefix < POWER)
        scenarios = active[pos]
        net_load = prefix[pos, step]
        start = sum(len(block) for block in rhs)
        direct = start + np.arange(len(step), dtype=np.int32)
        has_mode = self.window.mode[step]
        rows.extend((direct, direct, direct))
        cols.extend((np.full(len(step), self.eta[1]), self.tail[1, scenarios],
                     5 * step + has_mode))
        coefs.extend((np.ones(len(step)), np.ones(len(step)), np.where(has_mode, 1., ETA)))
        rhs.append(-net_load)
        if has_mode.any():
            discretionary = step[has_mode]
            n = net_load[has_mode]
            perspective = start + len(step) + np.arange(len(discretionary), dtype=np.int32)
            rows.extend((perspective, perspective, perspective, perspective, perspective))
            cols.extend((np.full(len(perspective), self.eta[1]), self.tail[1, scenarios[has_mode]],
                         5 * discretionary, 5 * discretionary + 1, 5 * discretionary + 4))
            coefs.extend((np.ones(len(perspective)), np.ones(len(perspective)),
                          np.full(len(perspective), ETA / LOSS),
                          np.full(len(perspective), -ETA**2 / LOSS), -n))
            rhs.append(-n)


def compare(window, *, budget, start=None, method="compact_peak"):
    with patch.object(exact_benders, "PathRecourse", CompactPeakRecourse):
        return exact_benders.solve(window, budget=budget, start=start, method=method)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", type=float, nargs="+", default=[.25, 1.25, 2.5])
    cli.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3])
    cli.add_argument("--out", type=Path, default=HERE / "compact_peak.csv")
    args = cli.parse_args()
    replay.SOLVERS["compact_peak"] = (exact_benders, compare)
    replay.SOLVERS["benders"] = (exact_benders, exact_benders.solve)
    scheduled = fixed_jobs(args.budget, ["benders", "compact_peak"])
    write_jobs(args.out, scheduled, run_exact, args.cpus)


if __name__ == "__main__":
    main()
