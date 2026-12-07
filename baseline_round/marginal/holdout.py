"""Verify the marginal attribution on windows disjoint from the 46-way comparison."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "benders")]

import exact_benders
from common_panel import SCALE_DAYS, frozen_cases, replay, run_exact, write_jobs
from expected_cuts import ordinary_cost_cuts


def windows():
    # Fixed three slots/dates pattern, with the original four pilot dates excluded.
    for site in ("c", "f"):
        with np.load(HERE.parents[1] / f"qualify_round/bess_external/umass_{site}.npz") as archive:
            for day in (1, 4, 7, 10):
                for slot in (10, 35):
                    data, times = archive["c4"][day, slot], archive["target"][day, slot]
                    yield "hundred", (site, str(pd.Timestamp(times[0])), data, times, 353.4)
    for panel, case in (("scale", c) for c in replay.cases("scale")):
        site, date, data, _, _ = case
        if date[:10] not in SCALE_DAYS and not (site == "f" and len(data) == 800):
            yield panel, case


def key(panel, case):
    site, date, data, _, _ = case
    return panel, site, date, len(data)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = cli.parse_args()
    replay.SOLVERS["benders"] = (exact_benders, exact_benders.solve)
    replay.SOLVERS["benders_expected_cuts"] = (exact_benders, ordinary_cost_cuts)
    selected = list(windows())
    assert len(selected) == 34
    assert {key(p, c) for p, c in selected}.isdisjoint({key(p, c) for p, c in frozen_cases()})
    jobs = []
    for j, budget in enumerate((.25, .5, 1.25)):
        for i, (panel, case) in enumerate(selected):
            methods = ["benders", "benders_expected_cuts"]
            if (i + j) % 2:
                methods.reverse()
            jobs.append((panel, case, budget, methods))
    order = np.random.default_rng(1729).permutation(len(jobs))
    write_jobs(HERE / "marginal_holdout.csv", [jobs[i] for i in order], run_exact, args.cpus)
