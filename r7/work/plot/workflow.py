"""Render the two uses of the state-of-charge chain as a vector workflow."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#193447"
PALE = "#edf2f5"
CHAIN = "#e1eff3"
CONDITIONAL = "#e5f0e8"


def draw(output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 3.75))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 12.35), ylim=(0, 7.5), aspect="equal")
    ax.axis("off")

    def box(x, y, w, h, name, detail, color):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=color, edgecolor=INK, linewidth=0.85))
        ax.text(x + w / 2, y + h * .73, name, ha="center", va="center",
                color=INK, weight="bold", fontsize=10.1)
        ax.text(x + w / 2, y + h * .31, detail, ha="center", va="center",
                color=INK, fontsize=9, linespacing=1.26)

    def arrow(start, end, *, connection="arc3,rad=0", dashed=False):
        ax.add_patch(FancyArrowPatch(
            start, end, connectionstyle=connection, shrinkA=0, shrinkB=0,
            arrowstyle="-|>", mutation_scale=10.4, color=INK, linewidth=1.05,
            linestyle="--" if dashed else "-"))

    box(.22, 5.95, 5.22, 1.35, "Risk-cut master",
        "Battery model and two risk families", PALE)
    box(6.54, 5.95, 5.22, 1.35, "Fixed-width energy chain",
        "Lower bound and recovered schedule\nScore schedule on all original paths", CHAIN)
    box(6.54, 3.95, 5.22, 1.21, "Evaluate numerical gap",
        "Certify if the gap closes", PALE)
    box(.22, 2.08, 5.22, 2.89, "Conditional chain and refit",
        "Compute charge and discharge bounds\n"
        "Score candidates and refit modes\n"
        "Refresh admissible tail weights\n"
        "Combine bounds and screen modes",
        CONDITIONAL)
    box(6.54, 1.83, 5.22, 1.22, "Recheck numerical gap",
        "Certify if the updated gap closes", PALE)
    box(6.54, .22, 5.22, 1.0, "Continue the compact solver",
        "Add cuts or promote remaining modes", PALE)
    arrow((5.46, 6.64), (6.48, 6.64))
    arrow((9.16, 5.91), (9.16, 5.20))
    arrow((6.49, 4.50), (5.48, 4.50))
    ax.text(6.00, 3.80, "If eligible\nbefore\npromotion", ha="center",
            va="center", color=INK, fontsize=7.4, linespacing=1.06)
    arrow((5.48, 2.52), (6.48, 2.52))
    arrow((9.16, 1.80), (9.16, 1.26))
    ax.text(9.32, 1.53, "Gap remains open", ha="left", va="center",
            color=INK, fontsize=8.1)
    arrow((11.04, 3.91), (11.04, 1.24), connection="arc3,rad=-0.68", dashed=True)
    ax.text(10.03, 3.49, "If ineligible", ha="left", va="center",
            color=INK, fontsize=8.2)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
