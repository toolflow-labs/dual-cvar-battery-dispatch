"""Test whether a short, LP-free dual support sequence can finish certification."""

from __future__ import annotations

import argparse
from csv import DictWriter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from run_panel import bench, load_cases, setup
from cut_dispatch import PEAK_STEPS, Window, tail_weights
from scenario_scale import physical_score


cfg = bench.cfg
SUPPORT_STEPS = (1., .5, .5, .5)
PRECHECK_SECONDS = .040


def exact_tails(window, plan):
    exchange = window.net + plan[:, 0] - plan[:, 1]
    exported = np.maximum(-exchange, 0.)
    imported = np.maximum(exchange - window.limit, 0.)
    energy = cfg.CVAR_WEIGHT * tail_weights(cfg.DT * (exported + imported).sum(axis=1))
    early = exported[:, :PEAK_STEPS]
    max_at = early.argmax(axis=1)
    peak = np.zeros_like(window.net)
    peak[np.arange(len(early)), max_at] = cfg.PEAK_WEIGHT * tail_weights(early.max(axis=1))
    return energy, peak


def original_case_check(window, kernel):
    start = perf_counter()
    items = len(window.net)
    risk = SimpleNamespace(net=window.net, mass=np.full(items, 1. / items))
    chain = bench.screening.ConditionalChain(window, risk, kernel)
    dual = np.zeros(int(chain.lower.max()) + 1)
    weights = (np.zeros(items), np.zeros_like(window.net))
    plan = window.idle()
    lower, upper = -np.inf, window.base_cost(plan)
    split_lower = np.full(2, -np.inf)
    steps, iteration = 0, 0
    for iteration, weight in enumerate(SUPPORT_STEPS, start=1):
        if perf_counter() - start > PRECHECK_SECONDS:
            break
        raw, conditional, rates, _, _, _ = chain.solve(dual, [0], weights=weights)
        split_lower = np.maximum(split_lower, conditional[0])
        lower = max(lower, raw, float(split_lower.min()))
        options = []
        for branch in rates[0]:
            layout = np.zeros((window.h, 5))
            layout[:, 0] = branch
            candidate = window.decode(layout.ravel())
            options.append((window.base_cost(candidate), candidate))
        new_upper, anchor = min(options, key=lambda row: row[0])
        if new_upper < upper:
            upper, plan = new_upper, anchor
        assert lower <= upper + 1e-4
        steps = iteration
        if upper - lower <= max(cfg.ABS_TOL, cfg.REL_TOL * abs(upper)) + cfg.NUM_TOL:
            break
        updated = exact_tails(window, anchor)
        weights = tuple(np.ascontiguousarray((1. - weight) * a + weight * b)
                        for a, b in zip(weights, updated, strict=True))
    elapsed = perf_counter() - start
    np.testing.assert_allclose(physical_score(window, plan), upper, rtol=0., atol=1e-7)
    return dict(precheck_s=elapsed, attempted=steps, upper=upper, lower=lower,
                idle=window.base_cost(window.idle()),
                certificate=bool(upper - lower <= max(cfg.ABS_TOL, cfg.REL_TOL * abs(upper)) + cfg.NUM_TOL
                                 and elapsed <= PRECHECK_SECONDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--paired-panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    setup(args.native)
    raw = pd.read_csv(args.paired_panel)
    final_best = raw.groupby(["site", "origin", "paths"]).end_upper.min()
    data = [("external", case) for _, _, case in load_cases(args.input)]
    data += [("pressure", case) for _, _, case in bench.stress_cases()]
    records = []
    for panel, (site, origin, paths, times, limit) in data:
        window = Window.make(paths, times, bench.chain.replay.INITIAL, bench.chain.replay.CAPACITY, limit)
        r = original_case_check(window, bench.KERNEL)
        known_upper = final_best.get((site, origin, len(paths)), np.nan)
        assert np.isnan(known_upper) or r["lower"] <= known_upper + 1e-4
        records.append(dict(panel=panel, site=site, origin=origin, paths=len(paths),
                            reference_upper=known_upper, **r))
    with args.out.open("x", newline="", encoding="utf-8") as handle:
        writer = DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(pd.DataFrame(records).groupby(["panel", "paths"]).certificate.agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
