"""Assemble paired medians and clustered uncertainty for final method review."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASELINE = "condensed_inout"
ADAPTIVE = "gap_budget_dual_soc_chain"


def check_and_pair(path, baseline, subject, groups=["sample", "budget_s", "repeat"]):
    raw = pd.read_csv(path)
    origin_key = ["site", "origin", "paths"]
    data = raw[raw.method.isin([baseline, subject])]
    assert set(data.method) == {baseline, subject}
    assert not data.duplicated([*groups, *origin_key, "method"]).any()
    assert (~data.strict_certificate | (data.elapsed_s <= data.budget_s)).all()
    interval = data.groupby([groups[0], *origin_key]).agg(
        lower=("end_lower", "max"), upper=("end_upper", "min"))
    assert (interval.lower <= interval.upper+1e-4).all(), path
    output = []
    rng = np.random.default_rng(44171670)
    for keys, block in data.groupby(groups):
        index = block.pivot(index=origin_key, columns="method", values=["strict_certificate", "elapsed_s"])
        before = index.strict_certificate[baseline].astype(bool)
        after = index.strict_certificate[subject].astype(bool)
        both = before & after
        pair = (index.elapsed_s[subject] / index.elapsed_s[baseline])[both].astype(float)
        dates = pair.index.get_level_values("origin").str[:10]
        by_date = pd.Series(pair.to_numpy(), index=dates)
        clusters = [subset.to_numpy() for _, subset in by_date.groupby(level=0)]
        draws = [np.median(np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]))
                 for _ in range(3000)] if len(clusters) > 1 else []
        low, high = np.quantile(draws, [.025, .975]) if draws else [np.nan] * 2
        output.append(dict(
            input=path.name, **dict(zip(groups, keys, strict=True)),
            control=baseline, subject=subject, n=len(index), common=len(pair),
            control_certificates=int(before.sum()), candidate_certificates=int(after.sum()),
            timing_ratio=float(pair.median()), low_95=low, high_95=high,
            wins=int((pair < 1.).sum()), relevant_date_blocks=len(clusters),
        ))
    return output


def main():
    rows = []
    paths = ("adaptive_other_holdout.csv", "adaptive_ausgrid.csv", "adaptive_cossmic.csv",
             "adaptive_scip.csv", "adaptive_hard.csv")
    for name in paths:
        path = HERE / "method" / name
        if path.exists():
            rows += check_and_pair(path, BASELINE, ADAPTIVE)
    for name in ("morales_adaptive_paired_runs.csv",):
        path = HERE / "literature" / name
        if path.exists():
            rows += check_and_pair(path, "morales_explicit_control", "morales_explicit_adaptive_chain")
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "matched_adaptive_results.csv", index=False)
    print(results.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
