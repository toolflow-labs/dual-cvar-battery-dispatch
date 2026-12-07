"""Summarize paired warm-start coverage with issue-date cluster resampling."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROPOSED = "conditional_refit_recentered_tail"
KEY = ["episode", "offset", "origin"]


def compare_warm(data: pd.DataFrame, repeats: int = 10000) -> dict:
    selected = data[data.policy.eq("matched") & data.warm_seed].copy()
    report = {}
    for repeat, panel in selected.groupby("repeat"):
        unique = panel.groupby(KEY)[["path_sha256", "state_before", "fallback_upper"]].nunique()
        assert unique.eq(1).all().all()
        flags = panel.pivot(index=KEY, columns="arm", values="certified").astype(bool)
        date = pd.to_datetime(flags.index.get_level_values("origin")).strftime("%Y-%m-%d")
        arms = {}
        for control in flags.columns.drop(PROPOSED):
            difference = flags[PROPOSED].astype(int) - flags[control].astype(int)
            blocks = difference.groupby(date).agg(["sum", "size"])
            rng = np.random.default_rng(20261206)
            samples = rng.integers(0, len(blocks), size=(repeats, len(blocks)))
            draws = blocks["sum"].to_numpy()[samples].sum(axis=1)
            denominators = blocks["size"].to_numpy()[samples].sum(axis=1)
            arms[control] = {
                "issues": len(flags),
                "dates": len(blocks),
                "proposed_certificates": int(flags[PROPOSED].sum()),
                "control_certificates": int(flags[control].sum()),
                "gains": int(difference.eq(1).sum()),
                "losses": int(difference.eq(-1).sum()),
                "gain_dates": int(difference.gt(0).groupby(date).any().sum()),
                "loss_dates": int(difference.lt(0).groupby(date).any().sum()),
                "difference_percentage_points": 100.0 * difference.mean(),
                "descriptive_date_cluster_95_percentiles": np.quantile(
                    100.0 * draws / denominators, [0.025, 0.975]).tolist(),
            }
        report[str(repeat)] = arms
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare_warm(pd.read_csv(args.input)), indent=2) + "\n",
                           encoding="utf-8")
