"""Paired coverage, unique wins, and household-date clustered uncertainty."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_regimes import ARMS, KEYS, bench


def cluster_interval(values, index, rng):
    dates = index.get_level_values("origin").str[:10]
    sites = index.get_level_values("site")
    groups = pd.Series(values, index=pd.MultiIndex.from_arrays([sites, dates])).groupby(level=[0, 1])
    blocks = [np.asarray(part) for _, part in groups]
    if not blocks:
        return np.nan, np.nan
    samples = rng.integers(0, len(blocks), size=(1000, len(blocks)))
    draws = [np.median(np.concatenate([blocks[k] for k in sample])) for sample in samples]
    return np.quantile(draws, [.025, .975])


def analyze(raw):
    assert not raw.duplicated(KEYS + ["method"]).any() and raw.groupby(KEYS).method.nunique().eq(len(ARMS)).all()
    wide = raw.pivot(index=KEYS, columns="method", values=["strict_certificate", "elapsed_s", "cutoff_upper",
                                                             "cutoff_lower", "conditional_attempts", "mode_fixed"])
    rng = np.random.default_rng(20261206)
    comparisons, unique, repeated = [], [], []
    for key, cohort in wide.groupby(level=["sample", "budget_s", "repeat"]):
        reference = cohort.strict_certificate[bench.FIXED].astype(bool)
        controls = cohort.strict_certificate[[bench.FIXED, bench.REFIT_ONLY, bench.MORALES_FIXED]].astype(bool).any(axis=1)
        for name in (bench.REFIT, bench.RECENTERED):
            contender = cohort.strict_certificate[name].astype(bool)
            shared = contender & reference
            quotient = cohort.elapsed_s[name][shared].astype(float) / cohort.elapsed_s[bench.FIXED][shared].astype(float)
            lower, upper = cluster_interval(quotient.to_numpy(), quotient.index, rng)
            trigger = cohort.conditional_attempts[name].astype(float).gt(0.)
            hit_overall = contender & ~controls
            for sample, site, origin, soc, repeat, budget in cohort.index[hit_overall]:
                unique.append(dict(regime=sample, budget_s=budget, repeat=repeat, arm=name,
                                   site=site, origin=origin, initial_soc=soc))
            comparisons.append(dict(regime=key[0], budget_s=key[1], repeat=key[2], cases=len(cohort),
                                    arm=name, reference_hits=int(reference.sum()), hits=int(contender.sum()),
                                    gains=int((contender & ~reference).sum()), losses=int((~contender & reference).sum()),
                                    all_controls_union_hits=int(controls.sum()),
                                    gains_beyond_all_controls=int(hit_overall.sum()),
                                    missed_despite_some_control=int((~contender & controls).sum()),
                                    active=int(trigger.sum()), active_new_vs_fixed=int((trigger & contender & ~reference).sum()),
                                    safe_mode_fixes=int(cohort.mode_fixed[name].astype(float).sum()),
                                    paired_p50_ratio=float(quotient.median()), p50_lower=float(lower), p50_upper=float(upper)))
    for label, group in wide.loc[wide.index.get_level_values("budget_s") == .25].groupby(level="sample"):
        for arm in (bench.REFIT, bench.RECENTERED):
            hit = group.strict_certificate[arm].astype(bool)
            active = group.conditional_attempts[arm].astype(float).gt(0.)
            ref = group.strict_certificate[bench.FIXED].astype(bool)
            any_control = group.strict_certificate[[bench.FIXED, bench.REFIT_ONLY,
                                                    bench.MORALES_FIXED]].astype(bool).any(axis=1)
            flags = pd.DataFrame({"gain_vs_fixed": hit & ~ref, "loss_vs_fixed": ~hit & ref,
                                  "gain_beyond_all_controls": hit & ~any_control,
                                  "conditional_active": active})
            index = ["site", "origin", "initial_soc"]
            counts = flags.groupby(level=index).size()
            assert counts.eq(2).all(), (label, arm, counts.value_counts())
            stage = flags.groupby(level=index).all()
            for key, row in stage[stage[["gain_vs_fixed", "loss_vs_fixed", "gain_beyond_all_controls"]].any(axis=1)].iterrows():
                repeated.append(dict(regime=label, arm=arm, site=key[0], origin=key[1], initial_soc=key[2], **row.to_dict()))
    return pd.DataFrame(comparisons), pd.DataFrame(unique), pd.DataFrame(repeated)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    detail, unique, repeated = analyze(pd.read_csv(args.raw))
    detail.to_csv(args.out, index=False)
    unique.to_csv(args.out.with_name(args.out.stem + "_unique.csv"), index=False)
    repeated.to_csv(args.out.with_name(args.out.stem + "_repeated.csv"), index=False)


if __name__ == "__main__":
    main()
