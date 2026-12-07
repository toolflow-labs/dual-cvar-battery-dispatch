"""Plot observed budget-specific hit rates and cutoff gaps for two replays."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {
    "explicit_compact": "Explicit compact",
    "explicit_fixed_chain": "Explicit + fixed chain",
    "explicit_morales_fixed_chain": "Morales + fixed chain",
    "signed_compact": "Signed compact",
    "signed_fixed_chain": "Signed + fixed chain",
    "condensed_inout": "Explicit compact",
    "grouped_dual_soc_chain": "Fixed chain",
    "conditional_bound": "Conditional bounds",
    "conditional_bound_and_candidates": "Conditional bounds + recovery",
    "conditional_with_fixed_mode_refit": "Conditional bounds + refit",
    "fixed_mode_refit_only": "Refit only",
    "conditional_refit_recentered_tail": "Conditional refit + tail refresh",
    "morales_conditional_with_refit": "Morales + conditional refit",
}


def draw(rows, columns, title, arms):
    if "strict_certificate" not in rows:
        raise ValueError("Use timed raw rows with the strict certification flag")
    rows = rows[rows.method.isin(arms)].copy()
    if set(arms) != set(rows.method):
        raise ValueError(f"Requested arms absent from {title}")
    keys = ["site", "origin", "paths", "budget_s", "repeat"]
    assert rows.groupby(keys).method.nunique().eq(len(arms)).all()
    assert not rows.duplicated(keys + ["method"]).any()
    rows["gap"] = 100 * (rows.cutoff_upper - rows.cutoff_lower) / rows.cutoff_upper.abs().clip(lower=1.)
    n = rows.groupby("method").size().min()
    for index, arm in enumerate(arms):
        subset = rows[rows.method.eq(arm)]
        grouped = subset.groupby("budget_s", sort=True)
        rates = grouped.strict_certificate.mean() * 100
        full_median = grouped.gap.median()
        style = dict(marker="o", markersize=3.5, linewidth=1.35,
                     label=NAMES.get(arm, arm.replace("_", " ")), color=f"C{index}")
        columns[0].plot(rates.index, rates, **style)
        finite = full_median[np.isfinite(full_median)]
        columns[1].plot(finite.index, finite, **style)
    for ax in columns:
        ax.set_xscale("log")
        ax.grid(axis="y", color=".88", linewidth=.6)
        ax.set_xlabel("Software budget (s)")
        ticks = sorted(rows.budget_s.unique())
        ax.set_xticks(ticks, labels=[f"{x:g}" for x in ticks])
    columns[0].set(ylim=(-4, 104), ylabel="Timely certification (%)", title=title)
    columns[1].set(ylabel="Median cutoff gap (%)", title=f"{title} | cutoff bracket")
    columns[0].legend(fontsize=8, loc="best", frameon=False)
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factorial", type=Path, required=True)
    parser.add_argument("--conditional", type=Path, required=True)
    parser.add_argument("--sample")
    parser.add_argument("--factorial-arms", nargs="+", default=(
        "explicit_compact", "explicit_fixed_chain", "signed_compact", "signed_fixed_chain"))
    parser.add_argument("--conditional-arms", nargs="+", required=True)
    parser.add_argument("--factorial-title", default="Compact formulation comparison")
    parser.add_argument("--conditional-title", default="Conditional SOC-chain comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mpl = plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10., "axes.spines.top": False,
                          "axes.spines.right": False})
    with mpl:
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), layout="constrained")
        first = pd.read_csv(args.factorial)
        second = pd.read_csv(args.conditional)
        if args.sample:
            first = first[first["sample"].eq(args.sample)]
            second = second[second["sample"].eq(args.sample)]
        draw(first, axes[0], args.factorial_title, args.factorial_arms)
        draw(second, axes[1], args.conditional_title, args.conditional_arms)
        fig.savefig(args.out, dpi=230, bbox_inches="tight")


if __name__ == "__main__":
    main()
