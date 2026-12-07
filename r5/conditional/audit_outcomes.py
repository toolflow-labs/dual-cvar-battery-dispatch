"""Independently recompute published certification frequencies and brackets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(path):
    rows = pd.read_csv(path)
    data = json.loads(path.with_name(path.stem + "_run.json").read_text())
    keys = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    assert not rows.duplicated(keys + ["method"]).any()
    matches = rows.groupby(keys, sort=False)
    counts = matches.method.agg(lambda methods: set(methods) == set(data["arms"]))
    assert counts.all() and len(counts) == data["jobs"], path
    assert (rows.conditional_failures == 0).all(), path
    gap = rows.end_upper - rows.end_lower
    threshold = np.maximum(.002, 1e-4 * rows.end_upper.abs()) + 3e-6
    rebuilt = (rows.elapsed_s <= rows.budget_s) & (gap <= threshold)
    assert np.array_equal(rebuilt, rows.strict_certificate.to_numpy()), path
    assert (rows.release_s <= rows.budget_s).all(), path
    assert (rows.cutoff_upper <= rows.idle_score + 1e-7).all(), path
    cutoff = matches.cutoff_lower.max() - matches.cutoff_upper.min()
    final = matches.end_lower.max() - matches.end_upper.min()
    assert cutoff.max() <= 1e-4 and final.max() <= 1e-4, path
    hit = rows.groupby(["budget_s", "repeat", "method"]).strict_certificate.agg(["sum", "count"])
    records = [dict(budget_s=b, repeat=i, arm=m, issued=int(row["count"]), timely=int(row["sum"]))
               for (b, i, m), row in hit.iterrows()]
    return dict(rows=len(rows), matches=len(counts), blocks=records, strict_disagreements=0,
                mode_fixes=int(rows.mode_fixed.sum()), conditional_failures=0,
                max_positive_cutoff_inversion=max(0., float(cutoff.max())),
                max_positive_final_inversion=max(0., float(final.max())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("outcomes", type=Path, nargs="+")
    args = parser.parse_args()
    result = {path.stem: audit(path) for path in args.outcomes}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Checked {sum(item['rows'] for item in result.values())} runs "
          f"in {sum(item['matches'] for item in result.values())} matched groups")


if __name__ == "__main__":
    main()
