"""Validate and summarize same-issue warm rolling solver comparisons."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ["dataset", "site", "policy", "paths", "budget_s"]
EPISODE = ["episode", "strip_start", "repeat"]
MATCH = EPISODE + ["offset"]


def validate(data):
    key = GROUP + MATCH
    assert data.arm.nunique() == 4 and not data.duplicated(key + ["arm"]).any()
    assert data.groupby(key).arm.nunique().eq(4).all()
    assert data.groupby(key).path_sha256.nunique().eq(1).all()
    assert data.groupby(key).scenario_issuance_s.nunique().eq(1).all()
    assert data.groupby(GROUP + EPISODE + ["arm"]).offset.nunique().eq(6).all()
    assert np.isfinite(data.end_upper).all() and np.isfinite(data.cutoff_upper).all()
    assert (data.cutoff_lower <= data.cutoff_upper + 1e-4).all()
    tolerance = np.maximum(.002, 1e-4 * data.end_upper.abs()) + 3e-6
    computed = ((data.elapsed_s <= data.budget_s)
                & (data.end_upper - data.end_lower <= tolerance + 2e-8))
    assert computed.eq(data.certified).all()

    matched = data[data.policy.eq("matched")].groupby(key)
    assert matched.state_before.nunique().eq(1).all()
    for kind in ("cutoff", "end"):
        assert (matched[kind + "_lower"].max() <= matched[kind + "_upper"].min() + 1e-4).all()
    closed = data[data.policy.eq("closed")].sort_values("offset")
    prior = closed.groupby(GROUP + EPISODE + ["arm"]).state_after.shift().dropna()
    np.testing.assert_allclose(prior, closed.loc[prior.index, "state_before"], atol=2e-6, rtol=0.)


def clustered_interval(wide, values, seed=20261206):
    blocks = wide.reset_index().episode.astype(str).str[:10].to_numpy()
    dates = sorted(set(blocks))
    if len(dates) < 2:
        return np.nan, np.nan
    pieces = [values[blocks == day] for day in dates]
    rng = np.random.default_rng(seed)
    estimates = [np.median(np.concatenate([pieces[i] for i in sample]))
                 for sample in rng.integers(0, len(pieces), size=(2000, len(pieces)))]
    return np.quantile(estimates, [.025, .975])


def summarize(data):
    metrics, comparisons = [], []
    for group, panel in data.groupby(GROUP, sort=True):
        base = dict(zip(GROUP, group, strict=True))
        summaries = panel.groupby(EPISODE + ["arm"]).agg(episode_s=("elapsed_s", "sum")).reset_index()
        episode = summaries.pivot(index=EPISODE, columns="arm", values="episode_s")
        elapsed = panel.pivot(index=MATCH, columns="arm", values="elapsed_s")
        timely = panel.pivot(index=MATCH, columns="arm", values="certified")
        objective = panel.pivot(index=MATCH, columns="arm", values="publication_upper")
        for arm, records in panel.groupby("arm"):
            gap = (records.cutoff_upper - records.cutoff_lower).replace(np.inf, np.nan)
            metrics.append(dict(base, arm=arm, issued=len(records), timely=int(records.certified.sum()),
                                completed=int(records.returned_by_deadline.sum()),
                                finite_cutoff_gap=int(gap.notna().sum()),
                                median_finite_cutoff_gap=gap.median(),
                                p50_return_s=records.elapsed_s.median(), p90_return_s=records.elapsed_s.quantile(.9),
                                measured_export_kwh=records.measured_export_kwh.sum(),
                                measured_import_excess_kwh=records.measured_import_excess_kwh.sum()))

        for control, candidate in itertools.permutations(elapsed.columns, 2):
            common = timely[control] & timely[candidate]
            ratio = elapsed.loc[common, candidate] / elapsed.loc[common, control]
            episode_ratio = (episode[candidate] / episode[control]).to_numpy()
            lo, hi = clustered_interval(episode, episode_ratio)
            relative_objective = ((objective[candidate] - objective[control])
                                  / objective[control].abs().clip(lower=1.) * 100.)
            comparisons.append(dict(
                base, control=control, candidate=candidate, issued=len(common),
                common_timely=int(common.sum()),
                newly_timely=int((~timely[control] & timely[candidate]).sum()),
                newly_late=int((timely[control] & ~timely[candidate]).sum()),
                p50_elapsed_ratio_among_common=ratio.median(),
                p90_elapsed_control_among_common_s=elapsed.loc[common, control].quantile(.9),
                p90_elapsed_candidate_among_common_s=elapsed.loc[common, candidate].quantile(.9),
                median_ratio_all_episodes=np.median(episode_ratio),
                episode_ratio_date_lower=lo, episode_ratio_date_upper=hi,
                median_publication_objective_change_pct=(relative_objective.median()
                                                         if group[2] == "matched" else np.nan),
            ))
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.file)
    validate(data)
    metrics, comparisons = summarize(data)
    metrics.to_csv(args.file.with_name(args.file.stem + "_metrics.csv"), index=False)
    comparisons.to_csv(args.file.with_name(args.file.stem + "_paired.csv"), index=False)
    print(f"{len(data):,} issues by arm, {len(metrics)} summaries, {len(comparisons)} paired rows")


if __name__ == "__main__":
    main()
