"""Join disjoint halves of the prespecified replay and summarize matched baselines."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args()
    replay = pd.concat([pd.read_csv(path) for path in args.parts], ignore_index=True)
    identity = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    assert replay.groupby(identity)["method"].nunique().eq(7).all()
    assert not replay.duplicated(identity + ["method"]).any()
    assert len(replay) == 264 * 3 * 7
    objective = replay.groupby(identity).agg(high=("end_upper", "min"), low=("end_lower", "max"))
    discrepancy = (objective["low"] - objective["high"]).max()
    assert discrepancy <= 1e-4
    replay.sort_values(identity + ["order"]).to_csv(args.out, index=False)
    summaries = replay.groupby(["sample", "budget_s", "repeat", "method"], as_index=False).agg(
        issues=("origin", "size"), certified=("strict_certificate", "sum"),
        cut_count=("physical_cuts", "sum"), median_wall=("elapsed_s", "median"),
        median_solver=("solver_s", "median"), median_rows=("rows", "median"))
    summaries.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)

    matrix = replay.pivot(index=identity, columns="method", values=["strict_certificate", "elapsed_s"])
    report = []
    rng = np.random.default_rng(12062026)
    for (sample, budget, repeat), subset in matrix.groupby(level=["sample", "budget_s", "repeat"]):
        certificate = subset["strict_certificate"].astype(bool)
        time = subset["elapsed_s"]
        for reference in ("compact_native_positive_inout", "compact_native_condensed_positive",
                          "explicit_cd_compact_positive", "morales_polyhedral_explicit"):
            for alt in certificate:
                if alt == reference:
                    continue
                both = certificate[reference] & certificate[alt]
                ratios = (time[alt] / time[reference])[both].astype(float)
                if not len(ratios):
                    continue
                dates = pd.Series(ratios.to_numpy(), index=ratios.index.get_level_values("origin").str[:10])
                blocks = [date.to_numpy() for _, date in dates.groupby(level=0)]
                percent = np.median(ratios)
                draws = [np.median(np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]))
                         for _ in range(2000)]
                lower, upper = np.quantile(draws, [.025, .975])
                report.append(dict(sample=sample, budget=budget, repeat=repeat, reference=reference,
                                   candidate=alt, common=len(ratios), reference_hits=certificate[reference].sum(),
                                   candidate_hits=certificate[alt].sum(), paired_ratio=percent,
                                   ci_lo=lower, ci_hi=upper, fraction_faster=(ratios < 1.).mean()))
    paired = pd.DataFrame(report)
    paired.to_csv(args.out.with_name(args.out.stem + "_matched.csv"), index=False)
    print(f"Joined {len(replay)} rows. Largest lower-minus-feasible-upper discrepancy {discrepancy:.3g}.")
    print(paired.loc[(paired.budget == .25) & (paired.reference == "explicit_cd_compact_positive")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
