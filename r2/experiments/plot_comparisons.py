"""Draw the R2 matched exact-comparison panels from archived run records."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from compile_metrics import CONTROL, UNGROUPED, FIXED, ADAPTIVE, PHYSICAL, PHYSICAL_ADAPTIVE


def duration_panel(ax, records):
    use = records[(records["budget_s"] == 1.25) & (records.repeat == 1)]
    labels = (
        (CONTROL, "Compact control", "#292e33", "--"),
        (UNGROUPED, "Uncompressed chain", "#674465", ":"),
        (FIXED, "Fixed grouping", "#b16a29", "-."),
        (ADAPTIVE, "Adaptive grouping", "#1d6d98", "-"),
    )
    n = use[use.method == CONTROL].shape[0]
    for key, label, color, style in labels:
        arm = use[(use.method == key) & use.strict_certificate]
        timing = np.sort(1000 * arm.elapsed_s.to_numpy())
        start = 8.
        xx = np.r_[start, np.maximum(start, timing), 1250.]
        yy = np.r_[0, np.arange(1, len(timing) + 1) / n, len(timing) / n]
        ax.step(xx, yy, where="post", color=color, ls=style, linewidth=1.55, label=label)
    ax.set_xscale("log")
    ax.set_xlim(8, 1250)
    ax.set_xticks([10, 25, 50, 125, 250, 1250])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Elapsed time (ms)")
    ax.set_ylabel("Windows certified")
    ax.set_title("(a) Chain ablation at 800 paths", loc="left")
    ax.legend(loc="lower right", fontsize=8.4, frameon=False)
    ax.grid(axis="y", color="#d0d4d8", linewidth=.5)


def factorial_panel(ax, records):
    use = records[(records["sample"] == "new_800") & (records.budget_s == .25)]
    terms = ((ADAPTIVE, CONTROL, "Chain on compact"),
             (PHYSICAL_ADAPTIVE, PHYSICAL, "Chain on Morales"),
             (PHYSICAL, CONTROL, "Morales on compact"),
             (PHYSICAL_ADAPTIVE, CONTROL, "Both on compact"))
    for row, (candidate, control, _) in enumerate(terms):
        trials = use[(use.candidate == candidate) & (use.control == control)].sort_values("repeat")
        if len(trials) != 2:
            raise ValueError(f"Expected two repeats for {candidate} vs {control}")
        for i, trial in enumerate(trials.itertuples()):
            x = trial.median_ratio
            lo = trial.date_ci_low
            hi = trial.date_ci_high
            ax.errorbar(x, row + (-.13 if i == 0 else .13), xerr=[[x - lo], [hi - x]],
                        marker="o" if i == 0 else "s", ms=4.2, lw=1.1, capsize=2,
                        color="#23587c" if i == 0 else "#9b582e",
                        markerfacecolor="white" if i == 1 else "#23587c",
                        label=f"Repeat {i + 1}" if row == 0 else None)
    ax.axvline(1., lw=.8, color="#777777", ls="--")
    ax.set_yticks(range(len(terms)), [label for _, _, label in terms])
    ax.invert_yaxis()
    ax.set_ylim(3.56, -.52)
    ax.set_xlabel("Candidate / comparator time")
    ax.set_title("(b) Physical cuts at 250 ms", loc="left")
    ax.legend(loc="upper center", frameon=False, fontsize=8.2, ncol=2,
              bbox_to_anchor=(.55, -.39), borderaxespad=0)
    ax.grid(axis="x", color="#e1e3e5", linewidth=.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--factorial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(5.3, 4.1))
    duration_panel(axes[0], pd.read_csv(opts.ablation))
    factorial_panel(axes[1], pd.read_csv(opts.factorial))
    fig.subplots_adjust(left=.31, right=.97, top=.94, bottom=.21, hspace=.72)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(opts.out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
