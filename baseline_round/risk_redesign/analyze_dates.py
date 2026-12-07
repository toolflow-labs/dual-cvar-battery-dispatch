"""Summarize the paired timing ratios with date-cluster resampling."""

from pathlib import Path

import numpy as np
import pandas as pd

PREFIX = "risk_prefix_stage_tail"
SCAN = "risk_sparse_stage_tail"
PATH = "risk_sparse_stage_path"


def summarize(path, repetitions=3000):
    data = pd.read_csv(path)
    selected = data[np.isclose(data.budget_s, 1.25)]
    pivot = selected.pivot(index=["sample", "site", "origin", "paths", "repeat"], columns="method",
                           values=["strict_certificate", "elapsed_s"])
    random = np.random.default_rng(1228)
    rows = []
    for name, group in pivot.groupby(level="sample"):
        valid = group.strict_certificate[PREFIX].astype(bool) & group.strict_certificate[SCAN].astype(bool)
        ratios = (group.elapsed_s[PREFIX][valid] / group.elapsed_s[SCAN][valid]).rename("ratio").reset_index()
        ratios["date"] = ratios.origin.str[:10]
        blocks = [block.ratio.to_numpy() for _, block in ratios.groupby("date")]
        draws = [np.median(np.concatenate([blocks[i] for i in random.integers(len(blocks), size=len(blocks))]))
                 for _ in range(repetitions)]
        low, high = np.quantile(draws, [.025, .975])
        path_ok = group.strict_certificate[PREFIX].astype(bool) & group.strict_certificate[PATH].astype(bool)
        path_ratio = group.elapsed_s[PREFIX][path_ok] / group.elapsed_s[PATH][path_ok]
        per_site = ratios.groupby("site").ratio.median()
        rows.append(dict(sample=name, dates=len(blocks), common_stage_cases=len(ratios),
                         median_ratio=ratios.ratio.median(), date_cluster_low=low, date_cluster_high=high,
                         c_ratio=per_site.get("c", np.nan), f_ratio=per_site.get("f", np.nan),
                         prefix_faster=int((ratios.ratio < 1.).sum()), common_path_cases=int(path_ok.sum()),
                         median_ratio_against_path=path_ratio.median()))
    result = pd.DataFrame(rows)
    result.to_csv(path.with_name(path.stem + "_date_cluster.csv"), index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    summarize(parser.parse_args().raw)
