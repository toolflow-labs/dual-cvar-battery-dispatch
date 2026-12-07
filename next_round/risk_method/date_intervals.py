"""Use date-cluster bootstrap for paired time ratios on newly dated windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(path, baseline, candidate):
    data = pd.read_csv(path)
    data = data[data['sample'].str.startswith('new_')]
    panel = data.pivot(index=['sample', 'budget_s', 'repeat', 'site', 'origin'],
                       columns='method', values=['elapsed_s', 'strict_certificate'])
    rng = np.random.default_rng(891415)
    summaries = []
    for (sample, budget, repeat), values in panel.groupby(level=['sample', 'budget_s', 'repeat']):
        assert len(values) == 92
        valid = values['strict_certificate'].all(axis=1)
        ratios = (values['elapsed_s'][candidate] / values['elapsed_s'][baseline])[valid].astype(float)
        clusters = [group.to_numpy() for _, group in ratios.groupby(ratios.index.get_level_values('origin').str[:10])]
        n = len(clusters)
        samplings = [np.median(np.concatenate([clusters[j] for j in draw]))
                     for draw in rng.integers(0, n, (3000, n))]
        low, high = np.quantile(samplings, [.025, .975])
        homes = ratios.groupby(level='site').median()
        summaries.append(dict(sample=sample, budget=budget, repeat=repeat, all=len(values),
                              base_cert=int(values['strict_certificate'][baseline].sum()),
                              trial_cert=int(values['strict_certificate'][candidate].sum()),
                              jointly_certified=int(valid.sum()), dates=n, median=ratios.median(),
                              date_cluster_low=low, date_cluster_high=high, wins=int((ratios < 1.).sum()),
                              home_c=homes['c'], home_f=homes['f']))
    return pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    args = parser.parse_args()
    summary = analyze(args.input, args.baseline, args.candidate)
    summary.to_csv(args.input.with_name(args.input.stem + '_clusters.csv'), index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
