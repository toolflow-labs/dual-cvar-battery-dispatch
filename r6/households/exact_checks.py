"""Independent full-scenario numerical checks on new households."""

from __future__ import annotations

import argparse
from csv import DictWriter
from pathlib import Path
from unittest.mock import patch

from run_panel import ARMS, bench, load_cases, setup
from audit_exact_benders import native_milp
from cut_dispatch import Window


def check(cases):
    result = []
    for _, _, case in cases:
        site, origin, values, times, limit = case
        for horizon, count, state in ((10, 21, .15), (14, 33, .85)):
            reduced = (site, origin, values[:count, :horizon].copy(), times[:horizon].copy(), limit)
            capacity = bench.chain.replay.CAPACITY
            initial = state * capacity
            window = Window.make(reduced[2], reduced[3], initial, capacity, limit)
            reference = native_milp(window)
            assert reference.success, (site, reference.message)
            with patch.object(bench.chain.replay, "INITIAL", initial):
                for arm in ARMS:
                    outcome = bench.measure(reduced, 3., arm, external=True)
                    assert outcome["strict_certificate"], (site, arm, horizon, outcome)
                    assert (outcome["end_lower"] <= reference.fun + 2e-5
                            and reference.fun <= outcome["end_upper"] + 2e-5)
                    result.append(dict(site=site, origin=origin, horizon=horizon, count=count,
                                       state=state, method=arm, lower=outcome["end_lower"],
                                       upper=outcome["end_upper"], independent_optimum=reference.fun,
                                       conditional_attempts=outcome["conditional_attempts"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    all_cases = load_cases(args.input)
    chosen = {}
    for case in all_cases:
        if len(case[2][2]) == 800:
            chosen.setdefault(case[2][0], case)
    setup(args.kernel_dir)
    result = check(chosen.values())
    with args.out.open("x", newline="", encoding="utf-8") as handle:
        writer = DictWriter(handle, fieldnames=tuple(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"{len(result)} original-objective bounds verified against an independent MILP")


if __name__ == "__main__":
    main()
