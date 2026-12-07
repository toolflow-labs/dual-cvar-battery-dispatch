"""Recompute shared-state coverage and a paired date-cluster sensitivity interval."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

FIXED = "explicit_fixed_chain"
REFIT = "fixed_mode_refit_only"
MORALES = "explicit_morales_fixed_chain"
MORALES_REFIT = "explicit_morales_fixed_chain_refit"
PROPOSED = "conditional_refit_recentered_tail"
CONTROLS = (FIXED, REFIT, MORALES, MORALES_REFIT)
KEYS = ["episode", "offset", "origin"]


def paired_cluster(data, rng):
    """Resample full calendar-date clusters jointly across the compared methods."""
    groups = [item for _, item in data.groupby("date")]
    selected = rng.integers(0, len(groups), (5000, len(groups)))
    contribution = np.array([[len(g), g.delta.sum()] for g in groups])
    counts = contribution[selected].sum(axis=1)
    calendar_rates = 100. * counts[:, 1] / counts[:, 0]
    return np.quantile(calendar_rates, [.025, .975]).tolist()


def report(data, archive, out):
    rng = np.random.default_rng(20261206)
    warm = data[data.warm_seed].copy()
    assert warm.policy.eq("matched").all()
    assert warm.groupby(["repeat", "arm"]).size().eq(195).all()
    known = archive[archive.policy.eq("matched") & archive.warm_seed & archive.arm.eq(FIXED)]
    known = known.set_index(KEYS).sort_index()
    stats, events = [], []
    union_results = []
    common_wins = {arm: None for arm in CONTROLS}
    full = warm.pivot(index=["repeat"]+KEYS, columns="arm", values=[
        "certified", "elapsed_s", "publication_upper", "conditional_stopped",
        "mode_fixed", "physical_cuts", "state_before", "fallback_upper",
    ])
    identity = {}
    for run, block in full.groupby(level="repeat"):
        group = block.droplevel("repeat").sort_index()
        assert len(group) == 195 and group.index.equals(known.index)
        dates = group.index.get_level_values("origin").str[:10]
        source = warm[warm.repeat.eq(run) & warm.arm.eq(FIXED)].set_index(KEYS).sort_index()
        assert source.path_sha256.eq(known.path_sha256).all()
        initial_difference = (group.state_before[FIXED].astype(float) - known.state_before).abs()
        fallback_difference = (group.fallback_upper[FIXED].astype(float) - known.fallback_upper).abs()
        identity[int(run)] = dict(
            issued=len(group), same_path=int(source.path_sha256.eq(known.path_sha256).sum()),
            same_initial_state_to_1e_8=int(initial_difference.le(1e-8).sum()),
            max_initial_kwh_difference=float(initial_difference.max()),
            same_fallback_score_to_1e_7=int(fallback_difference.le(1e-7).sum()),
            max_fallback_objective_difference=float(fallback_difference.max()),
            fixed_certificates_previous=int(known.certified.sum()), fixed_certificates_new=int(source.certified.sum()),
        )
        selected = group.certified[PROPOSED].astype(bool)
        baseline_union = group.certified[list(CONTROLS)].astype(bool).any(axis=1)
        union_delta = selected.astype(int) - baseline_union.astype(int)
        union_only = group[union_delta.gt(0)].index
        union_results.append(dict(
            repeat=int(run), issued=len(group), any_control_cert=int(baseline_union.sum()),
            gains=int(union_delta.gt(0).sum()), losses=int(union_delta.lt(0).sum()),
            gain_dates=int(union_only.get_level_values("origin").str[:10].nunique()),
            proposed_only_issues=[dict(episode=ep, offset=int(st), origin=when)
                                  for ep, st, when in union_only],
        ))
        for control in CONTROLS:
            baseline = group.certified[control].astype(bool)
            both = selected & baseline
            delta = selected.astype(int)-baseline.astype(int)
            ratio = group.elapsed_s.loc[both, PROPOSED].astype(float) / group.elapsed_s.loc[both, control].astype(float)
            gained = set(group[delta.gt(0)].index)
            common_wins[control] = gained if common_wins[control] is None else common_wins[control] & gained
            for column in group[delta.ne(0)].index:
                row = group.loc[column]
                events.append(dict(repeat=run, control=control, episode=column[0], offset=column[1],
                                   origin=column[2], proposed=row.certified[PROPOSED],
                                   baseline=row.certified[control], changed=int(delta.loc[column]),
                                   proposed_s=row.elapsed_s[PROPOSED], baseline_s=row.elapsed_s[control],
                                   proposed_stopped=row.conditional_stopped[PROPOSED],
                                   proposed_modes_fixed=row.mode_fixed[PROPOSED],
                                   cutoff_state_kwh=row.state_before[PROPOSED]))
            spread = paired_cluster(pd.DataFrame(dict(date=dates, delta=delta.to_numpy())), rng)
            stats.append(dict(repeat=run, control=control, issued=len(group), calendar_dates=len(set(dates)),
                              proposed_cert=int(selected.sum()), control_cert=int(baseline.sum()),
                              gains=int(delta.gt(0).sum()), losses=int(delta.lt(0).sum()),
                              gain_dates=int(pd.Index(dates[delta.gt(0)]).nunique()),
                              loss_dates=int(pd.Index(dates[delta.lt(0)]).nunique()),
                              common=int(both.sum()), median_paired_ratio=ratio.median(),
                              p90_proposed_ms=1000*group.elapsed_s.loc[both, PROPOSED].astype(float).quantile(.90),
                              p90_control_ms=1000*group.elapsed_s.loc[both, control].astype(float).quantile(.90),
                              coverage_difference_pp=100*delta.mean(),
                              date_cluster_low_pp=spread[0], date_cluster_high_pp=spread[1],
                              median_published_objective_delta=float(
                                  (group.publication_upper[PROPOSED] - group.publication_upper[control]).median())))
    counts = data.groupby(["repeat", "warm_seed", "arm"]).agg(
        issued=("origin", "size"), certified=("certified", "sum"),
        moves_fixed=("mode_fixed", "sum"), conditional_stops=("conditional_stopped", "sum"),
        physical_cuts=("physical_cuts", "sum"), refit_calls=("refit_calls", "sum"))
    assert counts.loc[counts.index.get_level_values("arm").isin((MORALES,MORALES_REFIT)), "physical_cuts"].gt(0).all()
    counts.to_csv(out / "matched_counts.csv")
    flat = pd.DataFrame(stats)
    flat.to_csv(out / "matched_paired.csv", index=False)
    pd.DataFrame(events).to_csv(out / "matched_changed_issues.csv", index=False)
    (out / "matched_identity.json").write_text(json.dumps(dict(
        replay_index_paths=identity,
        diagnostic_any_control=union_results,
        repeated_proposed_only={
            arm: [dict(episode=ep, offset=int(st), origin=when) for ep, st, when in sorted(wins)]
            for arm, wins in common_wins.items()
        },
    ), indent=2)+"\n")
    print(flat[["repeat", "control", "issued", "proposed_cert", "control_cert", "gains", "losses",
                "common", "median_paired_ratio", "date_cluster_low_pp", "date_cluster_high_pp"]].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--r5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report(pd.read_csv(args.raw), pd.read_csv(args.r5), args.out)


if __name__ == "__main__":
    main()
