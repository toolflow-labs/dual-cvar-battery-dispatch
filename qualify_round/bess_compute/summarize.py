"""Summarize paired solve quality and deadline coverage without dropping failed jobs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_CASES = {
    'regular': 576, 'active': 144, 'scale': 24, 'stress': 12,
    'tight50': 288, 'tight75scale': 24, 'whole_path_ablation':144,
    'stress_whole_path_ablation':12, 'persistent_batch':192,
}


def matched_summary(path):
    table = pd.read_csv(path)
    methods = table.method.unique()
    requested = EXPECTED_CASES.get(path.stem)
    if requested and any(len(g) != requested for _, g in table.groupby('method')):
        raise ValueError(f"Incomplete immutable denominator in {path.name}")
    is_batch = path.stem == 'persistent_batch'
    baseline = 'persistent_extensive' if is_batch else 'matrix_screen'
    time = table.pivot(index=['day', 'step'] + (['job'] if is_batch else []), columns='method', values='elapsed_s')
    eval_rows = []
    for method, group in table.groupby('method'):
        ratio = time[baseline] / time[method]
        elapsed = group.elapsed_s
        eligible = group.certified & (elapsed <= group.deadline_s)
        day_samples = ratio.groupby(level=0).median().to_numpy()
        rng = np.random.default_rng(58271)
        bootstrap = np.median(rng.choice(day_samples, (10000, len(day_samples)), replace=True), axis=1)
        eval_rows.append(dict(
            panel=path.stem, method=method, windows=len(group), cert_by_deadline=int(eligible.sum()),
            certified=int(group.certified.sum()), median_ms=np.median(elapsed)*1000,
            p90_ms=np.quantile(elapsed,.90)*1000, p95_ms=np.quantile(elapsed,.95)*1000,
            p99_ms=np.quantile(elapsed,.99)*1000, total_s=elapsed.sum(),
            p50_paired_speed=ratio.median(), faster_pct=100*(ratio>1).mean(),
            per_day_paired_p025=float(np.quantile(bootstrap,.025)),
            per_day_paired_p975=float(np.quantile(bootstrap,.975)),
            median_paths=float(group.paths_added.median()) if is_batch else
                         float(group.active_paths_or_cuts.median()),
            median_variables=group['cols' if is_batch else 'columns'].median(),
            median_rows=group.rows.median()))
    return eval_rows


def queue_summary(path):
    a = pd.read_csv(path)
    rows = []
    for (paths, jobs, budget), group in a.groupby(['trajectories', 'jobs', 'global_budget_s']):
        counts = group.groupby(['method','repetition']).accepted.sum().unstack(0)
        diff = counts.path_hull-counts.matrix_screen
        rows.append(dict(trajectories=paths,jobs=jobs,global_budget_s=budget,batches=len(counts),
                         median_vector_cert=counts.matrix_screen.median(),
                         median_compact_cert=counts.path_hull.median(),
                         wins=int((diff>0).sum()), ties=int((diff==0).sum()),
                         median_gain=diff.median(),
                         full_vector_batches=int((counts.matrix_screen==jobs).sum()),
                         full_compact_batches=int((counts.path_hull==jobs).sum())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    opts=parser.parse_args()
    report=[]
    for name in EXPECTED_CASES:
        path=opts.source/(name+'.csv')
        if path.exists():
            report.extend(matched_summary(path))
    df=pd.DataFrame(report)
    df.to_csv(opts.source/'summary.csv',index=False)
    print(df.round(2).to_string(index=False))
    queue=opts.source/'queue.csv'
    if queue.exists():
        df=pd.DataFrame(queue_summary(queue))
        df.to_csv(opts.source/'queue_summary.csv',index=False)
        print(df.round(2).to_string(index=False))
