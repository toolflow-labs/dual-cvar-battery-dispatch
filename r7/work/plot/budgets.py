"""Plot timely certification and the saved cutoff bracket at all tested budgets."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARMS = {
    "condensed_inout": ("Compact", "#4a5466", "x"),
    "grouped_dual_soc_chain": ("Fixed chain", "#2864a1", "o"),
    "fixed_mode_refit_only": ("Generic refit", "#9b6029", "s"),
    "conditional_refit_recentered_tail": ("Conditioned chain", "#25846f", "D"),
}
KEYS = [(0.125, 1), (0.250, 1), (0.250, 2), (1.25, 1)]


def plot(input_csv: Path, pdf_path: Path, summary_path: Path) -> None:
    data = pd.read_csv(input_csv)
    data = data[data.method.isin(ARMS)].copy()
    assert np.isfinite(data[["cutoff_lower", "cutoff_upper"]]).all().all()
    gap = (data.cutoff_upper - data.cutoff_lower).clip(lower=0.0)
    data["gap_over_tolerance"] = gap / (np.maximum(.002, .0001 * data.cutoff_upper.abs()) + .000003)
    data["certified"] = data.strict_certificate.astype(int)
    rows = data.groupby(["budget_s", "repeat", "method"]).agg(
        issued=("certified", "size"),
        certificates=("certified", "sum"),
        cutoff_gap_90=("gap_over_tolerance", lambda values: values.quantile(.90)),
    )
    assert rows.issued.eq(72).all()
    for (_, _), subset in data.groupby(["budget_s", "repeat"]):
        assert subset.groupby(["site", "origin"]).method.nunique().eq(len(ARMS)).all()
    rows.to_csv(summary_path)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, (coverage, bracket) = plt.subplots(
        2, 1, figsize=(6.3, 4.25), sharex=True, layout="constrained")
    for ax in (coverage, bracket):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce1e5", linewidth=.65, zorder=0)
    x = np.arange(len(KEYS))
    for i, (arm, (label, color, marker)) in enumerate(ARMS.items()):
        group = rows.xs(arm, level="method").reindex(KEYS)
        loc = x + (-.12 + i * .08)
        coverage.plot(loc, group.certificates, marker=marker, color=color, ms=5, label=label)
        bracket.plot(loc, group.cutoff_gap_90, marker=marker, color=color, ms=5)
    coverage.set_ylabel("Timely certificates\nout of 72")
    coverage.set_ylim(43, 72)
    coverage.set_yticks([45, 54, 63, 72])
    coverage.legend(loc="lower right", frameon=False, ncol=2, fontsize=8.5)
    bracket.axhline(1, color="#737e86", linestyle=":", linewidth=1)
    bracket.set_ylabel("90th percentile gap\n/ gap tolerance")
    bracket.set_xticks(x, ["125 ms", "250 ms\nrepeat 1", "250 ms\nrepeat 2", "1.25 s"])
    bracket.set_xlabel("Wall-clock budget")
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.figure, args.summary)
