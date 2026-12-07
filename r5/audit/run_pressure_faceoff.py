"""Same-core hard-window comparison with formulation and risk-chain controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "r5/factorial"), str(ROOT / "r5/conditional")]
import run_factorial as f
import run_benchmark as c
from refit import fixed_pattern


ARMS = f.STRONG_ARMS + (c.REFIT_ONLY, c.REFIT, c.RECENTERED, c.MORALES_REFIT)


def worker(job):
    sample, repeat, (panel, case, budget, order) = job
    rows = []
    for i, arm in enumerate(order, 1):
        if arm in f.STRONG_ARMS:
            row, = f.timed_case((sample, repeat, (panel, case, budget, (arm,))), False)
        else:
            row = c.measure(case, budget, arm, False)
        row.update(sample=sample, panel=panel, repeat=repeat, order=i, cpu=next(iter(os.sched_getaffinity(0))))
        rows.append(row)
    for phase in ("cutoff", "end"):
        assert max(x[phase + "_lower"] for x in rows) <= min(x[phase + "_upper"] for x in rows) + 1e-4
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-earlier", action="store_true")
    args = parser.parse_args()
    if len(set(args.cores)) != len(args.cores) or not set(args.cores).issubset(os.sched_getaffinity(0)):
        parser.error("Choose distinct available CPU cores")
    f.setup()
    import run_morales_chain
    c.KERNEL = c.screening.load_kernel(args.extension)
    c.REFITTER = fixed_pattern
    c.STRENGTHENER = run_morales_chain
    hard = c.stress_cases()
    assert len(hard) == 3
    jobs = f.cold.phase_jobs(hard, ARMS, ((1, .125), (1, .25), (2, .25), (1, .5), (1, 1.25), (1, 5.)))
    if args.include_earlier:
        jobs += f.cold.phase_jobs(c.earlier_cases(), ARMS, ((1, .25), (2, .25)))
    with ProcessPoolExecutor(max_workers=len(args.cores), initializer=f.cold.replay.assign_core,
                             initargs=(args.cores,)) as pool:
        data = pd.DataFrame([record for items in pool.map(worker, jobs) for record in items])
    assert len(data) == len(jobs) * len(ARMS)
    key = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    assert not data.duplicated(key + ["method"]).any()
    assert data.groupby(key).method.nunique().eq(len(ARMS)).all()
    data.to_csv(args.out, index=False)
    data["cutoff_gap_pct"] = 100. * (data.cutoff_upper - data.cutoff_lower) / data.cutoff_upper.abs().clip(lower=1.)
    summary = data.groupby(["sample", "budget_s", "repeat", "method"]).agg(
        issued=("strict_certificate", "size"), timely=("strict_certificate", "sum"),
        median_gap=("cutoff_gap_pct", "median"), median_return=("elapsed_s", "median"),
    )
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.csv"))
    print(f"Pressure faceoff: {len(data)} timed runs, {len(jobs)} matched groups.")


if __name__ == "__main__":
    main()
