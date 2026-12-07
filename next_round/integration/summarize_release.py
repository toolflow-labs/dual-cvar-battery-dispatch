"""Summarize fixed-design rolling response time including failed deadlines."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def rapid_curve(data, times):
    return np.asarray([(data.certified & (data.elapsed <= value)).mean() for value in times])


def main():
    released = pd.read_csv(HERE / "full_chain.csv")
    times = np.linspace(.015, .25, 180)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), constrained_layout=True, sharey=True)
    colors = {"shift": "#415a77", "full_shift": "#77885d", "interior_shift": "#bd482f"}
    labels = {"shift": "Previous strong baseline", "full_shift": "Condensed + fused scan",
              "interior_shift": "Also with stabilized risk"}
    for axis, size in zip(axes, (400, 800), strict=True):
        for arm, color in colors.items():
            rows = released[(released.scenarios == size) & (released.arm == arm)]
            axis.step(1000 * times, 100 * rapid_curve(rows, times), where="post",
                      label=labels[arm], color=color, linewidth=1.9)
        axis.axvline(125, color="#b5bac0", linestyle="--", linewidth=.9)
        axis.grid(axis="y", color="#dfe5eb", linewidth=.65)
        axis.set(xlabel="Elapsed time (ms)", title=f"{size} scenarios", ylim=(0, 100), xlim=(15, 250))
    axes[0].set_ylabel("Issuances with full certificate (%)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(HERE / "rolling_certification.png", dpi=220, facecolor="white")


if __name__ == "__main__":
    main()
