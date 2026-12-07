"""Exact-dual SOC-chain screen against the explicit c,d in-out benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import lagrange
import pandas as pd

from lagrange import BASELINE, CHAIN, CHAIN_EARLY, CHAIN_GROUPED, CHAIN_ADAPTIVE, BatterySolver, ROOT, exact_benders
import sys
sys.path.insert(0, str(ROOT / "next_round/reviewer/coords"))
import run_coords as coordinate
from convex_chain import load_chain
from common_panel import frozen_cases, replay, write_jobs
from paired_soc import measure
from run_prefix_direct import phase_jobs
from run import summarize, DIAGNOSTICS

ARMS = (BASELINE, CHAIN_EARLY, CHAIN_GROUPED)
CHAIN_KERNEL = None
CHAIN_DIAGNOSTICS = ("chain_attempts", "chain_wall", "chain_raise", "chain_upper", "chain_stopped")


@contextmanager
def settings(arm, horizon):
    with coordinate.settings(coordinate.EXPLICIT, horizon):
        solve = BatterySolver(coordinate.common.SCAN, arm, chain=CHAIN_KERNEL, explicit=True)
        from native_pipeline import feasible_incumbent

        def evaluate(window, values, plan, upper):
            return feasible_incumbent(solve.risk, window, values, plan, upper)

        with patch.object(exact_benders, "incumbent", evaluate):
            yield solve


def run(task):
    sample, repeat, (panel, case, budget, methods) = task
    records = []
    for index, arm in enumerate(methods):
        with settings(arm, case[2].shape[1]) as solve:
            replay.SOLVERS[arm] = (exact_benders, solve)
            result = measure(case, budget, arm, strengthened=True)
        records.append(dict(result, sample=sample, repeat=repeat, order=index,
                            **{key: solve.data[key] for key in DIAGNOSTICS + CHAIN_DIAGNOSTICS}))
    return records


def run_scip(task):
    from scip_dual import ScipDualBackend
    from cross_engine import next_scip

    with (patch.object(exact_benders, "highs_model", ScipDualBackend),
          patch.object(exact_benders, "elapsed_run", next_scip)):
        return run(task)


def binary_checks(samples):
    from audit_exact_benders import native_milp
    from cut_dispatch import Window
    from scenario_scale import physical_score

    rows = []
    for sample, _, (site, origin, paths, stamps, limit) in samples:
        for horizon, count, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(paths[:count, :horizon], stamps[:horizon], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for arm in ARMS:
                with settings(arm, horizon) as solve:
                    result = solve(window, budget=2.5)
                score = physical_score(window, result.plan)
                np.testing.assert_allclose(result.objective, score, rtol=0., atol=8e-8)
                assert result.bound <= reference.fun+1e-5 <= score+2e-5 and result.tight
                rows.append(dict(sample=sample, site=site, origin=origin, horizon=horizon, paths=count,
                                 arm=arm, low=result.bound, independent=reference.fun, up=score,
                                 **{key: solve.data[key] for key in CHAIN_DIAGNOSTICS}))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--transform", required=True, type=Path)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", nargs="+", default=(2, 3), type=int)
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument("--hard", action="store_true")
    fixture.add_argument("--holdout", action="store_true")
    fixture.add_argument("--other-holdout", action="store_true")
    fixture.add_argument("--external", choices=("ausgrid", "strict"))
    parser.add_argument("--paths", type=int, nargs="+")
    parser.add_argument("--scip", action="store_true")
    parser.add_argument("--per-group", type=int)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--late", action="store_true", help="Repeat the initial ungrouped ablation")
    args = parser.parse_args()
    global CHAIN_KERNEL, ARMS
    if args.adaptive:
        ARMS = (BASELINE, CHAIN_GROUPED, CHAIN_ADAPTIVE)
    if args.late:
        ARMS = (BASELINE, CHAIN, CHAIN_EARLY)
    coordinate.TRANSFORM = coordinate.load_transform(args.transform)
    coordinate.common.SCAN = coordinate.common.load_library(args.library)
    CHAIN_KERNEL = load_chain(args.chain)
    if args.external:
        import sys

        sys.path.insert(0, str(ROOT / "next_round/reviewer/scenarios"))
        from run_external import cases, SafeStagePool

        windows = list(cases(args.external))
        assert windows
        lagrange.PrefixStagePool = SafeStagePool
        schedule = [(1,.125), (1,.25), (2,.25), (1,1.25)]
    elif args.hard:
        held, _ = coordinate.common.evaluation_set()
        windows = coordinate.previous_hard_cases(held)
        schedule = [(1,.125), (1,.25), (2,.25), (1,1.25), (1,5.)]
    elif args.other_holdout:
        from held_dates import later_dates

        windows, _ = later_dates(*coordinate.common.prepare())
        schedule = [(1,.125),(1,.25),(2,.25),(1,1.25)]
    elif args.holdout:
        windows, _ = coordinate.common.evaluation_set()
        schedule = [(1,.25), (2,.25), (1,1.25)]
    else:
        windows = [(f"pilot_{len(case[2])}", panel, case) for panel, case in frozen_cases()]
        schedule = [(1,.25), (2,.25), (1,1.25)]
    if args.paths:
        windows = [case for case in windows if len(case[2][2]) in args.paths]
    if args.scip:
        schedule = [(1,1.25), (1,2.5)]
        ARMS = (BASELINE, CHAIN_ADAPTIVE if args.adaptive else CHAIN_GROUPED)
    if args.per_group:
        samples = []
        for group in sorted({(sample,record[0]) for sample,_,record in windows}):
            selected = [entry for entry in windows if (entry[0],entry[2][0]) == group]
            slots = np.linspace(0,len(selected)-1,num=min(args.per_group,len(selected)),dtype=int)
            samples.extend(selected[i] for i in slots)
        windows = samples
    if not windows:
        raise ValueError("The selected fixture contains no windows")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    for sample in sorted({item[0] for item in windows}):
        cases = [item for item in windows if item[0] == sample]
        samples.extend((cases[0], cases[-1]))
    binary_checks(samples).to_csv(args.out.with_name(args.out.stem+"_binary.csv"), index=False)
    write_jobs(args.out, phase_jobs(windows, ARMS, schedule), run_scip if args.scip else run, args.cpus)
    output = pd.read_csv(args.out)
    summarize(output, args.out.with_name(args.out.stem+"_summary.csv"))
    detail = output.groupby(["sample","budget_s","repeat","method"])[list(CHAIN_DIAGNOSTICS)].sum()
    detail.to_csv(args.out.with_name(args.out.stem+"_chain.csv"))
    print(detail.round(5).to_string())


if __name__ == "__main__":
    main()
