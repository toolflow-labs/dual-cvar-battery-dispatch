"""Pair timings at common certificates and retain every issued window in hit rates."""

import numpy as np
import pandas as pd


def summaries(raw, stem):
    keys = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    metrics = ["elapsed_s", "strict_certificate", "cutoff_upper", "cutoff_lower", "solver_calls", "promoted"]
    pivot = raw.pivot(index=keys, columns="method", values=metrics)
    rng = np.random.default_rng(20261206)
    source = raw.copy()
    source["finite"] = np.isfinite(source.cutoff_lower)
    source["cutoff_gap_pct"] = (100*(source.cutoff_upper - source.cutoff_lower)/source.cutoff_upper.abs().clip(lower=1.)).where(source.finite)
    source["cert_elapsed_ms"] = (source.elapsed_s*1e3).where(source.strict_certificate)
    grouped = source.groupby(["sample", "paths", "budget_s", "repeat", "method"])
    totals = grouped.agg(issued=("origin", "size"), certified=("strict_certificate", "sum"),
                         finite=("finite", "sum"), p50_ms=("cert_elapsed_ms", "median"),
                         p90_ms=("cert_elapsed_ms", lambda x: x.quantile(.90)),
                         cutoff_gap_p50_pct=("cutoff_gap_pct", "median"))
    totals.to_csv(stem.with_name(stem.name + "_outcomes.csv"))
    arms = sorted(set(raw.method))
    base = "explicit_compact"
    compare = [(target, base) for target in arms if target != base]
    compare.extend((("signed_fixed_chain", "signed_compact"),
                    ("signed_fixed_chain", "explicit_fixed_chain")))
    data = []
    for (sample, paths, budget, repeat), subset in pivot.groupby(level=[0, 3, 4, 5]):
        for site in (None, *sorted(set(subset.index.get_level_values("site")))):
            group = subset if site is None else subset[subset.index.get_level_values("site") == site]
            if site is not None and len(group) == len(subset):
                continue
            for target, reference in compare:
                certified = group.strict_certificate[target].astype(bool)
                control = group.strict_certificate[reference].astype(bool)
                common = certified & control
                ratio = (group.elapsed_s[target] / group.elapsed_s[reference])[common].astype(float)
                lows = np.nan
                highs = np.nan
                if len(ratio):
                    by_date = ratio.groupby(ratio.index.get_level_values("origin").str[:10])
                    blocks = [block.to_numpy() for _, block in by_date]
                    draws = [np.median(np.concatenate([blocks[j] for j in ids]))
                             for ids in rng.integers(len(blocks), size=(2000, len(blocks)))]
                    lows, highs = np.quantile(draws, (.025, .975))
                base_up = group.cutoff_upper[reference].astype(float)
                difference = 100*(group.cutoff_upper[target].astype(float)-base_up)/base_up.abs().clip(lower=1.)
                output = dict(sample=sample, paths=paths, budget_s=budget, repeat=repeat, split=site or "all",
                              target=target, reference=reference, issued=len(group), certified=certified.sum(),
                              certified_reference=control.sum(), jointly_certified=int(common.sum()),
                              faster_fraction=float((ratio < 1.).mean()), p50_time_ratio=float(ratio.median()),
                              date_ci_low=lows, date_ci_high=highs, median_cutoff_objective_delta_pct=difference.median())
                data.append(output)
    frame = pd.DataFrame(data)
    frame.to_csv(stem.with_name(stem.name + "_paired.csv"), index=False)
    return totals, frame
