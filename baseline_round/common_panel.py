"""Fixed comparison cases, SOC strengthening and audited plan scoring."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "deadline_round/strengthened"))

from paired_soc import measure as measure_exact
import replay_budgets as replay


SCALE_DAYS = {"2016-08-22", "2016-10-24", "2016-12-05"}
HUNDRED_DAYS = {0, 3, 6, 9}
DEFAULT_BUDGETS = (.25, 1.25, 2.5)


def frozen_cases():
    """Return the prespecified 46 windows, fixed across all methods and budgets."""
    for site in ("c", "f"):
        with np.load(ROOT / f"qualify_round/bess_external/umass_{site}.npz") as archive:
            for day in sorted(HUNDRED_DAYS):
                for slot in (10, 35):
                    paths = archive["c4"][day, slot]
                    targets = archive["target"][day, slot]
                    yield "hundred", (site, str(pd.Timestamp(targets[0])), paths, targets, 353.4)

    for site in ("c", "f"):
        series = replay.complete_series(site)
        for day in replay.DATES[1:]:
            for slot in replay.ISSUE_SLOTS:
                _, _, paths, targets, now = replay.choose_paths(series, day, slot)
                for count in (400, 800):
                    if day in SCALE_DAYS or (site == "f" and count == 800):
                        yield "scale", (site, str(series.index[now]), paths[:count], targets, replay.LIMIT)


def fixed_jobs(budgets, methods, seed=1902026):
    selected = list(frozen_cases())
    assert len(selected) == 46
    work = []
    for budget_index, budget in enumerate(budgets):
        for case_index, (panel, case) in enumerate(selected):
            arm_shift = (case_index + budget_index) % len(methods)
            rotated = methods[arm_shift:] + methods[:arm_shift]
            work.append((panel, case, budget, rotated))
    order = np.random.default_rng(seed).permutation(len(work))
    return [work[i] for i in order]


def run_exact(task):
    panel, case, budget, methods = task
    results = []
    for method in methods:
        row = measure_exact(case, budget, method, strengthened=True)
        row["panel"] = panel
        results.append(row)
    return results


def write_jobs(output, jobs, worker, cores):
    output.parent.mkdir(exist_ok=True, parents=True)
    with (ProcessPoolExecutor(max_workers=len(cores), initializer=replay.assign_core,
                              initargs=(cores,)) as pool,
          output.open("w", newline="") as file):
        writer = None
        for count, rows in enumerate(pool.map(worker, jobs), 1):
            if writer is None:
                writer = DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            file.flush()
            if count % 16 == 0 or count == len(jobs):
                print(f"{output.stem} {count}/{len(jobs)} pairs", flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", nargs="+", type=float, default=list(DEFAULT_BUDGETS))
    cli.add_argument("--cores", nargs="+", type=int, default=[0, 1, 2, 3])
    cli.add_argument("--out", type=Path, default=HERE / "timing/exact_common.csv")
    cli.add_argument("--methods", nargs="+", choices=replay.SOLVERS,
                     default=["matrix_adaptive", "path_hull", "lazy_hull"])
    args = cli.parse_args()
    write_jobs(args.out, fixed_jobs(args.budget, args.methods), run_exact, args.cores)
