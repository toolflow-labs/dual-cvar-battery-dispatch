"""Audit like-for-like marginal timing pairs and render the attribution chart."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
import pandas as pd


HERE = Path(__file__).resolve().parent
METHODS = {
    "benders_direct_expectation": ("Explicit path-period rows", "#797d85", "s"),
    "benders_full_marginal": ("Compiled margins, all supports", "#b75a25", "^"),
    "benders_expected_cuts": ("Ordinary expectation cuts", "#3f6ca6", "o"),
    "benders": ("Compiled margins, supports on demand", "#21855e", "D"),
}
FILES = [
    ("Explicit and compiled", "same_benders_marginal.csv"),
    ("Ordinary cuts comparison", "grouped_expected_comparison.csv"),
    ("Disjoint holdout", "marginal_holdout.csv"),
    ("Independent engine check", "marginal_cross_engine.csv"),
    ("Compact peak comparison", "../peak/compact_peak.csv"),
]


def read():
    rows = []
    pair_rows = []
    for name, file in FILES:
        data = pd.read_csv(HERE / file)
        if "engine" not in data:
            data["engine"] = "HiGHS"
        index = ["engine", "panel", "site", "origin", "paths", "budget_s"]
        assert not data.duplicated([*index, "method"]).any()
        grouped = data.groupby(index)
        inside = grouped.end_lower.max() - grouped.end_upper.min()
        assert inside.max() <= 1e-4, (name, inside.max())
        flags = data.pivot(index=index, columns="method", values="strict_certificate")
        assert not flags.isna().any().any()
        time = data.pivot(index=index, columns="method", values="elapsed_s")
        for (engine, budget), comparison in flags.groupby(level=["engine", "budget_s"]):
            for comparator in comparison.columns.drop("benders"):
                method = comparison["benders"]
                baseline = comparison[comparator]
                both = method & baseline
                times = time.loc[comparison.index]
                ratio = (times[comparator] / times["benders"])[both]
                pair_rows.append(dict(panel=name, engine=engine, budget_s=budget,
                                      comparator=comparator, windows=len(comparison),
                                      benders_only=(method & ~baseline).sum(),
                                      comparator_only=(baseline & ~method).sum(),
                                      both=both.sum(), neither=(~method & ~baseline).sum(),
                                      median_time_ratio_both=ratio.median()))
        table = data.groupby(["engine", "budget_s", "method"], as_index=False).agg(
            windows=("method", "size"), certified=("strict_certificate", "sum"),
            p50_seconds=("elapsed_s", "median"),
        )
        table["fraction"] = 100 * table.certified / table.windows
        rows.append(table.assign(panel=name))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(pair_rows)


def draw(table):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a8b4bc", "text.color": "#253344"})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))
    collected = {}
    for ax, (panel_name, subtitle) in zip(axes, (
        ("Explicit and compiled", "46 common windows"),
        ("Ordinary cuts comparison", "46 common windows"),
        ("Disjoint holdout", "34 disjoint windows"),
    ), strict=True):
        panel = table[table.panel.eq(panel_name)]
        for method, group in panel.groupby("method"):
            label, color, marker = METHODS[method]
            line, = ax.plot(group.budget_s, group.fraction, label=label, color=color,
                            marker=marker, linewidth=1.7, markersize=5)
            collected[method] = line
        budgets = sorted(panel.budget_s.unique())
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(budgets))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.minorticks_off()
        ax.set_xlim(budgets[0] * .84, budgets[-1] * 1.17)
        ax.set_ylim(-5, 107)
        ax.yaxis.set_major_locator(MultipleLocator(25))
        ax.grid(axis="y", color="#e1e7ec", linewidth=.6)
        ax.set_title(f"{panel_name}\n{subtitle}", loc="left", fontsize=10)
        ax.set_xlabel("Measured budget (s)")
    axes[0].set_ylabel("Certified within budget (%)")
    fig.legend(handles=[collected[key] for key in METHODS], loc="lower center", ncol=2,
               bbox_to_anchor=(.53, .015), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.072, right=.977, top=.85, bottom=.29, wspace=.31)
    fig.savefig(HERE / "marginal_attribution.png", dpi=280, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    table, pairs = read()
    table.to_csv(HERE / "marginal_summary.csv", index=False)
    pairs.to_csv(HERE / "marginal_pairs.csv", index=False)
    draw(table)
    print(table.round(4).to_string(index=False))
