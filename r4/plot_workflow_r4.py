"""Draw the optimality-certification workflow used in the manuscript."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw(output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.9, 2.45))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 10), ylim=(0, 4.35))
    ax.axis("off")

    navy = "#183248"
    blue = "#e5eef4"
    teal = "#e6f0ec"
    neutral = "#f5f5f2"

    def box(x, y, width, height, heading, detail, color):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor=navy, linewidth=0.85,
        ))
        ax.text(x + width / 2, y + 0.69 * height, heading, ha="center",
                va="center", fontsize=9.3, fontweight="bold", color=navy)
        ax.text(x + width / 2, y + 0.30 * height, detail, ha="center",
                va="center", fontsize=9, linespacing=1.2, color=navy)

    def arrow(x0, y0, x1, y1, style="arc3,rad=0"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>", "color": navy, "lw": 1.1,
                        "connectionstyle": style, "shrinkA": 1, "shrinkB": 1},
        )

    box(0.36, 2.75, 2.70, 1.12, "Risk-cut master",
        "Two families of cuts", blue)
    box(3.71, 2.75, 2.56, 1.12, "Weighted risk losses",
        "Weights and peak times", blue)
    box(6.91, 2.75, 2.70, 1.12, "Battery energy chain",
        "Grouping and convex DP", blue)
    box(6.91, 0.55, 2.70, 1.12, "Full-scenario scoring",
        "Admitted plan score", teal)
    box(2.82, 0.55, 3.32, 1.12, "Numerical objective gap",
        "Compare score and lower bound", neutral)

    arrow(3.14, 3.28, 3.63, 3.28)
    arrow(6.35, 3.28, 6.82, 3.28)
    arrow(8.26, 2.66, 8.26, 1.76)
    ax.text(8.44, 2.19, "Recovered plan", ha="left", va="center",
            fontsize=8.2, color=navy)
    arrow(6.83, 1.10, 6.25, 1.10)
    arrow(6.99, 2.65, 5.77, 1.76)
    ax.text(5.27, 2.31, "Chain lower bound", ha="center", va="center",
            fontsize=8.2, color=navy)
    arrow(2.42, 2.66, 3.40, 1.76)
    ax.text(1.70, 2.30, "Master lower bound", ha="center", va="center",
            fontsize=8.2, color=navy)
    arrow(2.73, 0.79, 0.20, 0.79)
    arrow(0.20, 0.79, 0.20, 2.92)
    ax.text(1.45, 1.02, "If the gap is too large", ha="center",
            va="center", fontsize=8.2, color=navy)
    ax.text(4.50, 0.20, "Stop when the gap meets the prescribed tolerance",
            ha="center", va="center", fontsize=8.2, color=navy)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/workflow.pdf"))
    draw(parser.parse_args().output)
