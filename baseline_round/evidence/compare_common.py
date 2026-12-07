"""Compare deadline-visible original-risk incumbents and native certificates."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEYS = ["panel", "site", "origin", "paths"]
PAIR = [*KEYS, "budget_s"]
QUALITY_MARGIN_PCT = .01
REFERENCE_MARGIN_PCT = .10
PALETTE = {
    "matrix_adaptive": ("Full scenario matrix", "#667182", "s", "-"),
    "path_hull": ("Whole paths", "#3973b3", "v", "-"),
    "lazy_hull": ("Joint marginal and path generation", "#037254", "D", "-"),
    "benders": ("Multi-cut L-shaped", "#a35718", "^", "-"),
    "batch_multicut": ("Grouped multi-cut L-shaped", "#7c55a5", "<", "-"),
    "tail_medoids": ("Risk-stratified medoids", "#c64556", "o", "--"),
        "iterative_moments": ("Iterative objective projection", "#8e538c", "P", "--"),
    "expanded_moments": ("Budget-expanded projection", "#887029", "*", "--"),
    "compact_peak": ("Compact peak epigraph + L-shaped", "#456b1f", "X", "-"),
    "warm_hybrid": ("Reduction warm start + exact", "#1a777d", "h", "-"),
}


def validate(data, results):
    identifiers = [*PAIR, "method"]
    if data.duplicated(identifiers).any():
        raise ValueError("At least one arm has duplicate runs on a window and budget")
    assert set(results) <= set(data.columns)
    assert np.isfinite(data.cutoff_upper).all()
    assert np.isfinite(data.end_upper).all()
    assert not data.budget_s.isna().any()
    assert (data.cutoff_upper <= data.idle_score + 1e-6).all()
    assert (data.end_upper <= data.cutoff_upper + 1e-6).all()
    assert (data.cutoff_lower <= data.cutoff_upper + 1e-4).all()
    assert (data.end_lower <= data.end_upper + 1e-4).all()
    advanced = data.strict_certificate.eq(True)
    assert (data.elapsed_s[advanced] <= data.budget_s[advanced]).all()
    for name, arm in data.groupby("method"):
        if not arm[KEYS].drop_duplicates().shape[0] == 46:
            raise ValueError(f"{name} does not have the 46 required paired windows")
    if data[["method", "budget_s"]].drop_duplicates().shape[0] * 46 != len(data):
        raise ValueError("Not every method and budget includes all frozen cases")


def combine(paths):
    results = ["end_upper", "end_lower", "cutoff_upper", "cutoff_lower",
               "strict_certificate", "elapsed_s", "idle_score", "independent_certificate_applicable"]
    blocks = []
    for path in paths:
        new = pd.read_csv(path)
        if "independent_certificate_applicable" not in new:
            new["independent_certificate_applicable"] = ~new.method.isin(
                {"tail_medoids", "iterative_moments", "expanded_moments"}
            )
        blocks.append(new[[*PAIR, "method", *results]])
    data = pd.concat(blocks, ignore_index=True)
    validate(data, results)
    historical = pd.read_csv(HERE / "previous_offline_reference.csv")
    original = historical.rename(columns={"offline_upper": "end_upper", "offline_lower": "end_lower"})
    reference = (
        pd.concat((data[[*KEYS, "end_upper", "end_lower"]], original), ignore_index=True)
        .groupby(KEYS)
        .agg(reference_upper=("end_upper", "min"), reference_lower=("end_lower", "max"))
    )
    assert (reference.reference_lower <= reference.reference_upper + 1e-4).all()
    tagged = data.merge(reference, on=KEYS, how="left", validate="many_to_one")
    denom = tagged.reference_upper.abs().clip(lower=1.)
    tagged["excess_over_feasible_pct"] = (100. * (tagged.cutoff_upper - tagged.reference_upper) /
                                          denom).clip(lower=0.)
    bound = tagged.reference_lower
    bound_denom = bound.abs().where(np.isfinite(bound), 1.).clip(lower=1.)
    tagged["max_regret_pct"] = (100. * (tagged.cutoff_upper - bound).clip(lower=0.) / bound_denom)
    tagged["reference_width_pct"] = (
        100. * (tagged.reference_upper - tagged.reference_lower).clip(lower=0.) / denom)
    tagged["offline_within_point_one"] = tagged["max_regret_pct"] <= REFERENCE_MARGIN_PCT
    tagged["cert_or_na"] = tagged.strict_certificate.where(tagged.independent_certificate_applicable)
    return tagged.sort_values([*PAIR, "method"], ignore_index=True)


def summarize(tagged, group):
    return tagged.groupby([*group, "budget_s", "method"]).agg(
        n=("origin", "size"),
        timely=("cert_or_na", lambda x: x.sum(min_count=1)),
        with_nonidle_plan=("excess_over_feasible_pct",
                           lambda x: (tagged.loc[x.index, "cutoff_upper"] <
                                      tagged.loc[x.index, "idle_score"] - 1e-7).sum()),
        reference_width_p90_pct=("reference_width_pct", lambda x: x.quantile(.9)),
        median_excess_pct=("excess_over_feasible_pct", "median"),
        p90_excess_pct=("excess_over_feasible_pct", lambda x: x.quantile(.9)),
        offline_near_optimal=("offline_within_point_one", "sum"),
        median_wall_s=("elapsed_s", "median"),
    ).reset_index()


def pairs(tagged):
    cases = tagged[PAIR].drop_duplicates()
    index = cases.set_index(PAIR).index
    upper = tagged.pivot(index=PAIR, columns="method", values="excess_over_feasible_pct").reindex(index)
    rows = []
    for method in (m for m in upper if m != "lazy_hull"):
        for (site, paths, budget), delta in (upper[method] - upper.lazy_hull).groupby(
            level=["site", "paths", "budget_s"]
        ):
            delta = delta.dropna()
            if not len(delta):
                continue
            rows.append(dict(
                site=site, paths=paths, budget_s=budget, comparator=method, windows=len(delta),
                lazy_better=int((delta > QUALITY_MARGIN_PCT + 1e-8).sum()),
                comparator_better=int((delta < -QUALITY_MARGIN_PCT - 1e-8).sum()),
                practically_tied=int((np.abs(delta) <= QUALITY_MARGIN_PCT + 1e-8).sum()),
                relative_difference_p50_pct=delta.median(),
            ))
    return pd.DataFrame(rows)


def figure(tagged, destination):
    counts = [100, 400, 800]
    groups = [tagged[tagged.paths.eq(count)] for count in counts]
    groups.append(tagged[tagged.paths.eq(800) & tagged.site.eq("f")])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#a5b0ba", "text.color": "#182735",
    })
    fig, axes = plt.subplots(len(groups), 2, figsize=(10.4, 9.4))
    seen = {}
    for row, group in enumerate(groups):
        table = summarize(group, ["paths"])
        table["timely_pct"] = 100. * table.timely / table.n
        table["quality_pct"] = 100. * table.offline_near_optimal / table.n
        budgets = np.sort(table.budget_s.unique())
        count = counts[row] if row < len(counts) else 800
        subset_size = len(group[KEYS].drop_duplicates())
        subset = "Home F" if row == 3 else "Homes C and F"
        for column, key in enumerate(("timely_pct", "quality_pct")):
            ax = axes[row, column]
            for method, values in table.groupby("method"):
                label, color, marker, style = PALETTE.get(method, (method, "#5d6672", "x", ":"))
                visible = values.dropna(subset=[key])
                if not len(visible):
                    continue
                line, = ax.plot(visible.budget_s, visible[key], color=color, marker=marker, linestyle=style,
                                linewidth=1.65, markersize=5, label=label)
                seen[method] = line
            ax.set_xscale("log")
            ax.set_xlim(.86 * budgets[0], 1.15 * budgets[-1])
            ax.xaxis.set_major_locator(FixedLocator(budgets))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
            ax.minorticks_off()
            ax.set_ylim(-5, 105)
            ax.yaxis.set_major_locator(MultipleLocator(25))
            ax.grid(axis="y", color="#e5e9ec", linewidth=.65)
            ax.set_title(f"{subset}  ·  {count} paths  ·  {subset_size} windows", loc="left", fontsize=9)
            if row == 0:
                label = ("Native certificate within budget (%)" if column == 0 else
                         "Within 0.1% of the common offline lower bound (%)")
                ax.annotate(label, (0.0, 1.23), xycoords="axes fraction", weight="bold", fontsize=9)
            if row == len(groups) - 1:
                ax.set_xlabel("Measured wall-clock budget (s)")
    order = [seen[key] for key in PALETTE if key in seen]
    extra = [val for key, val in seen.items() if key not in PALETTE]
    fig.legend(handles=order + extra, loc="lower center", bbox_to_anchor=(.49, .007),
               frameon=False, ncol=3, fontsize=8)
    fig.subplots_adjust(left=.074, right=.98, top=.89, bottom=.12, wspace=.20, hspace=.59)
    fig.savefig(destination, dpi=280, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--outdir", type=Path, default=HERE)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    data = combine(args.files)
    data.to_csv(args.outdir / "paired_original_objectives.csv", index=False)
    table = summarize(data, ["site", "paths"])
    table.to_csv(args.outdir / "results_by_size_and_home.csv", index=False)
    pairs(data).to_csv(args.outdir / "paired_quality_direction.csv", index=False)
    figure(data, args.outdir / "common_budget_comparison.png")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
