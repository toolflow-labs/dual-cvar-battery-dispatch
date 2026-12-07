"""Recheck the expected-cost ablation using a genuinely independent solver."""

from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "deadline_round/engine"))

from expected_cuts import exact_benders, ordinary_cost_cuts
from common_panel import frozen_cases, replay, run_exact, write_jobs
from compare_scip import ScipBackend


def next_scip(solver, started, budget):
    return solver.advance(started, budget)


def run(task):
    backend, case = task
    if backend == "HiGHS":
        rows = run_exact(case)
    else:
        with (patch.object(exact_benders, "highs_model", ScipBackend),
              patch.object(exact_benders, "elapsed_run", next_scip)):
            rows = run_exact(case)
    return [dict(row, engine=backend) for row in rows]


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = cli.parse_args()
    groups = {}
    for panel, case in frozen_cases():
        site, origin, data, _, _ = case
        groups.setdefault((site, len(data)), []).append((panel, case))
    replay.SOLVERS["benders"] = (exact_benders, exact_benders.solve)
    replay.SOLVERS["benders_expected_cuts"] = (exact_benders, ordinary_cost_cuts)
    jobs = []
    for j, options in enumerate(groups.values()):
        for i, (panel, case) in enumerate((options[0], options[-1])):
            methods = ["benders", "benders_expected_cuts"]
            if (i + j) % 2:
                methods.reverse()
            for engine in ("SCIP", "HiGHS"):
                jobs.append((engine, (panel, case, 2.5, methods)))
    assert len(jobs) == 24
    write_jobs(HERE / "marginal_cross_engine.csv", jobs, run, args.cpus)
