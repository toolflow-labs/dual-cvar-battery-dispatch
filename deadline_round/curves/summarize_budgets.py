"""Audit complete replacements and plot fixed-budget certificate and quality curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

ARM_STYLE = {
    "matrix_adaptive": ("Full scenario matrix", "#626e80", "s"),
    "hull_full": ("Exact margins, all paths", "#bb6b15", "^"),
    "path_hull": ("Whole paths on demand", "#3661a9", "o"),
    "lazy_hull": ("Margins and paths on demand", "#17775f", "D"),
}
WINDOW = ["panel", "site", "origin", "paths"]
GROUP = ["panel", "site", "paths", "budget_s", "method"]
METRICS = (
    ("certificate_rate", "Returned and certified within budget (%)"),
    ("quality_p50", "Median objective above the common reference (%)"),
)


def summarize(paths):
    data = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    assert not data.duplicated(WINDOW + ["budget_s", "method"]).any()
    assert (data["release_s"] <= data["budget_s"]).all()
    assert (data["cutoff_upper"] <= data["idle_score"] + 1e-7).all()
    assert (data["end_upper"] <= data["cutoff_upper"] + 1e-7).all()
    assert ((~data["strict_certificate"]) | data["finished_by_cutoff"]).all()
    reference = data.groupby(WINDOW).agg(offline_upper=("end_upper", "min"),
                                         offline_lower=("end_lower", "max"))
    assert (reference["offline_lower"] <= reference["offline_upper"] + 1e-4).all()
    data = data.merge(reference, how="left", on=WINDOW, validate="many_to_one")
    scale = np.maximum(np.abs(data["offline_upper"]), 1.)
    data["cutoff_relative_excess_pct"] = 100. * np.maximum(
        data["cutoff_upper"] - data["offline_upper"], 0.) / scale
    data["reference_width_pct"] = 100. * np.maximum(
        data["offline_upper"] - data["offline_lower"], 0.) / scale
    data["cutoff_bound_gap_pct"] = 100. * np.maximum(
        data["cutoff_upper"] - data["cutoff_lower"], 0.) / np.abs(data["cutoff_upper"]).clip(lower=1.)
    table = data.groupby(GROUP).agg(
        count=("origin", "size"),
        certificates=("strict_certificate", "sum"),
        ontime_returns=("finished_by_cutoff", "sum"),
        better_than_idle=("better_than_idle", "sum"),
        quality_p50=("cutoff_relative_excess_pct", "median"),
        quality_p90=("cutoff_relative_excess_pct", lambda x: x.quantile(.90)),
        reference_width_max=("reference_width_pct", "max"),
        finite_cutoff_bound=("cutoff_lower", lambda x: np.isfinite(x).sum()),
        with_point_one_pct_bound=("cutoff_bound_gap_pct", lambda x: (x <= .1).sum()),
        median_wall_s=("elapsed_s", "median"),
    ).reset_index()
    table["certificate_rate"] = 100 * table["certificates"] / table["count"]
    return data, table, reference


def draw(table, panel, path):
    shown = table.query("panel == @panel")
    groups = list(shown.groupby(["paths", "site"]))
    colors = {"text": "#172839", "grid": "#e3e7ea", "axis": "#b0b9c2"}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": colors["text"],
        "axes.labelcolor": colors["text"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": colors["axis"],
    })
    short_panel = len(groups) == 2
    figure_height = 6.1 if short_panel else 2.03 * len(groups) + 1.12
    fig, axes = plt.subplots(len(groups), 2, figsize=(9.2, figure_height),
                             squeeze=False)
    handles = {}
    for row, ((paths, site), group) in enumerate(groups):
        ticks = sorted(group["budget_s"].unique())
        for col, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            for method, trace in group.groupby("method"):
                name, color, marker = ARM_STYLE[method]
                trace = trace.sort_values("budget_s")
                line = ax.plot(trace["budget_s"], trace[metric], label=name, color=color,
                               marker=marker, markersize=4, linewidth=1.6)[0]
                handles[method] = line
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
            ax.minorticks_off()
            ax.set_xlim(min(ticks) * .86, max(ticks) * 1.15)
            ax.tick_params(length=3, colors="#3c4b5c")
            ax.grid(color=colors["grid"], linewidth=.6, axis="y")
            if col == 0:
                ax.set_ylim(-5, 105)
                ax.yaxis.set_major_locator(MultipleLocator(25))
            else:
                ax.set_ylim(bottom=-.21)
            count = int(group["count"].max())
            ax.set_title(f"Home {site.upper()}  ·  {paths} paths  ·  {count} windows",
                         loc="left", fontsize=9, pad=5)
            if row == 0:
                ax.annotate(label, (0.0, 1.24), xycoords="axes fraction",
                            weight="bold", fontsize=9, ha="left")
            if row == len(groups) - 1:
                ax.set_xlabel("Budget (s)")
    fig.subplots_adjust(left=.07, right=.974, bottom=.16 if short_panel else .10,
                        top=.88 if short_panel else .90, wspace=.24, hspace=.53)
    labels = [handles[key] for key in ARM_STYLE if key in handles]
    fig.legend(handles=labels, ncol=3 if short_panel else 2, loc="lower center",
               bbox_to_anchor=(.54, .027 if short_panel else .005),
               frameon=False, fontsize=9)
    fig.savefig(path, dpi=280, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--files", required=True, nargs="+", type=Path)
    cli.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    data, table, reference = summarize(args.files)
    table.to_csv(args.outdir / "budget_summary.csv", index=False)
    data.to_csv(args.outdir / "budget_objective_by_window.csv", index=False)
    reference.to_csv(args.outdir / "objective_reference.csv")
    for panel in sorted(table.panel.unique()):
        draw(table, panel, args.outdir / f"budget_{panel}.png")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
