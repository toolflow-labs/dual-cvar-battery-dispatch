"""Check when the weighted stage graph can lift the unrestricted SOC bound."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_risk_scope import (DATA, DESIGNS, NUMERICAL_TOLERANCE, assemble_case, graph_chain,
                               native_function, physical_reference, supports, write_csv)


def slopes_at_zero(increments, scores):
    at_zero = int(np.searchsorted(increments, 0.))
    assert increments[at_zero] == 0. and 0 < at_zero < len(increments) - 1
    left = (scores[at_zero] - scores[at_zero - 1]) / (-increments[at_zero - 1])
    right = (scores[at_zero + 1] - scores[at_zero]) / increments[at_zero + 1]
    return left, right


def audit(kernel):
    native = native_function(kernel)
    rows = []
    for source in DATA:
        with np.load(source) as dataset:
            dates = np.linspace(0, len(dataset["origins"]) - 1, 6).round().astype(int)
            for i, index in enumerate(dates):
                for design in DESIGNS:
                    case = assemble_case(dataset, source.stem.removesuffix("_800"), index, i,
                                         design, 12, 16)
                    _, relaxed = physical_reference(case, relaxed=True)
                    for method, anchor in (("idle", np.zeros(case.horizon)), ("relaxed", relaxed)):
                        _, compressed, _ = supports(case, anchor, .30)
                        splits = (0, case.horizon // 2, case.horizon - 1)
                        base, bounds, _ = graph_chain(native, case, compressed, splits)
                        for t, pair in zip(splits, bounds, strict=True):
                            left, right = slopes_at_zero(*compressed[t])
                            lift = min(pair) - base
                            convex = left <= right + NUMERICAL_TOLERANCE
                            if convex:
                                assert abs(lift) <= NUMERICAL_TOLERANCE
                            rows.append(dict(home=case.home, issue=case.issue, design=design,
                                             reference=method, period=t, left_slope=left,
                                             right_slope=right, convex_at_zero=convex,
                                             unconditional_bound=base, two_branch_bound=min(pair),
                                             lower_lift=lift))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.kernel)
    write_csv(args.out, rows)
    convex = [row for row in rows if row["convex_at_zero"]]
    nonconvex = [row for row in rows if not row["convex_at_zero"]]
    summary = dict(stages=len(rows), convex=len(convex), nonconvex=len(nonconvex),
                   convex_max_absolute_lift=max(abs(row["lower_lift"]) for row in convex),
                   nonconvex_with_strict_lift=int(sum(row["lower_lift"] > 1e-6 for row in nonconvex)))
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
