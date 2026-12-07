"""Measured one-worker queue under explicit simulated simultaneous deadlines.

Requests are archived contiguous competing windows, served in fixed identical order.
Jobs are separate solve inputs with their own initial SOC. No scenario sharing is
claimed for this panel. Every per-job budget is the remaining global time divided
equally by the number of remaining jobs. Empty jobs stay in the denominator.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from cut_dispatch import PREVIOUS, Window, extensive_solve
from path_dispatch import block_solver


def benchmark(nodes, budget, seed, repetitions, scale):
    rng = np.random.default_rng(seed)
    with np.load(PREVIOUS / 'panel/site2.npz', allow_pickle=False) as data:
        if scale:
            catalog = [(day, step, k) for day in range(12) for k, step in enumerate(data['extra_step'])]
        else:
            catalog = [(day, step, None) for day in range(12) for step in range(48)]
        if nodes > len(catalog):
            raise ValueError('A queue cannot contain repeated jobs')
        order = ('matrix_screen', 'path_hull')
        for repetition in range(repetitions):
            choices = rng.choice(len(catalog), size=nodes, replace=False)
            jobs = [catalog[i] for i in choices]
            data_by_job = []
            for day, step, k in jobs:
                net = data['c4'][day, step]
                if scale:
                    net = np.vstack([net, data['c4_extra'][day, k]])
                data_by_job.append((net, data['target'][day, step]))
            for method in order[repetition % 2:] + order[:repetition % 2]:
                clock = perf_counter()
                pending = []
                for j, ((net, timestamps), (day, step, _)) in enumerate(zip(data_by_job, jobs, strict=True)):
                    invocation = perf_counter()
                    remaining = budget - (invocation-clock)
                    if remaining < .0002:
                        pending.append((day, step, j, 0., False, np.nan, np.nan, False, False, 0))
                        continue
                    per_job_budget = remaining / (len(jobs) - j)
                    window = Window.make(net, timestamps, 100.)
                    if method == 'matrix_screen':
                        r = extensive_solve(window, budget=per_job_budget, start=invocation)
                    else:
                        r = block_solver(window, budget=per_job_budget, method=method, start=invocation)
                    pending.append((day, step, j, r.elapsed, r.tight, r.objective, r.bound,
                                    perf_counter()-clock <= budget, r.elapsed <= per_job_budget, r.calls))
                elapsed = perf_counter()-clock
                for day, step, j, local, certified, cost, lower, globally_timely, locally_timely, calls in pending:
                    yield dict(trajectories=200 if scale else 100, repetition=repetition, jobs=nodes,
                               global_budget_s=budget, draw_seed=seed, day=day, step=step, job=j, method=method,
                               elapsed_job_s=local, actual_batch_s=elapsed, certified=certified, original_cost=cost,
                               lower=lower, within_queue_deadline=globally_timely, within_job_share=locally_timely,
                               accepted=globally_timely and certified, solves=calls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batches', type=int, default=12)
    parser.add_argument('--seed', type=int, default=2469)
    opts = parser.parse_args()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    first = True
    for scale in (False, True):
        for nodes in (8, 16, 24):
            for budget in (.25, .5, 1.):
                records = list(benchmark(nodes, budget, opts.seed, opts.batches, scale))
                pd.DataFrame(records).to_csv(opts.out, index=False, mode='w' if first else 'a', header=first)
                first = False
                print(scale, nodes, budget, flush=True)
