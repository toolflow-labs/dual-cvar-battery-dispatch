"""Four-arm ablation combining physical cuts and the grouped SOC certificate."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "next_round/reviewer/method"), str(ROOT / "next_round/integration")]
import run_chain as chain
from lagrange import BASELINE, CHAIN_GROUPED, CHAIN_ADAPTIVE, LabeledRisk
from interior_native import NativeViolationOnly
from morales_current import PhysicalTail, configure_selector, strengthen_window
from convex_chain import load_chain
import cold_confirmation as cold

PHYSICS = "morales_explicit_control"
COMBINED = "morales_explicit_grouped_chain"
SUBJECT = CHAIN_GROUPED
ARMS = (BASELINE, SUBJECT, PHYSICS, COMBINED)


def with_physical_cuts(call, counts):
    def separate(oracle, solver, values, *, promote=True):
        risk_count = call(oracle, solver, values, promote=promote)
        if not promote:
            return risk_count
        if not hasattr(oracle, "morales"):
            oracle.morales = PhysicalTail(oracle.window)
        rows = oracle.morales.rows(values)
        counts["cuts"] += len(rows)
        return risk_count + PhysicalTail.install(solver, rows)

    return separate


def case_task(task):
    sample, repeat, (panel, case, budget, methods) = task
    records = []
    for index, arm in enumerate(methods):
        counts = {"cuts": 0}
        native_arm = BASELINE if arm in (BASELINE, PHYSICS) else SUBJECT
        with ExitStack() as scope:
            solve = scope.enter_context(chain.settings(native_arm, case[2].shape[1]))
            if arm in (PHYSICS, COMBINED):
                master = cold.exact_benders.add_soc_bounds

                def construct(window, *, integral, epigraphs=0):
                    return strengthen_window(master, window, integral=integral, epigraphs=epigraphs,
                                             explicit=True)

                scope.enter_context(patch.object(cold.exact_benders, "add_soc_bounds", construct))
                for cls in (NativeViolationOnly, LabeledRisk):
                    scope.enter_context(patch.object(cls, "separate", with_physical_cuts(cls.separate, counts)))
            cold.replay.SOLVERS[arm] = (cold.exact_benders, solve)
            scored = cold.measure(case, budget, arm, strengthened=True)
        records.append(dict(scored, sample=sample, repeat=repeat, order=index,
                            physical_cuts=counts["cuts"], **{key: solve.data[key] for key in chain.CHAIN_DIAGNOSTICS}))
    return records


def pilot_cases():
    from run_coords import previous_hard_cases

    panel, unavailable = cold.evaluation_set()
    explicit_hard = previous_hard_cases(panel)
    # Keep all strong-control hard cases. For the frequency comparison, use
    # previously unused dates selected by ordered protected cases, never by gains.
    regular = []
    for s in ("fresh_400", "fresh_800"):
        source = [case for case in panel if case[0] == s]
        regular += [source[i] for i in range(0, len(source), 6)]
    return [(f"hard_{len(case[2])}", panel, case) for _, panel, case in explicit_hard] + regular


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--selector", type=Path, required=True)
    p.add_argument("--transform", type=Path, required=True)
    p.add_argument("--chain", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", type=int, nargs="+", required=True)
    p.add_argument("--adaptive", action="store_true")
    args = p.parse_args()
    global SUBJECT, ARMS, COMBINED
    if args.adaptive:
        CONFIG = "morales_explicit_adaptive_chain"
        COMBINED = CONFIG
        SUBJECT = CHAIN_ADAPTIVE
        ARMS = (BASELINE, SUBJECT, PHYSICS, COMBINED)
    cold.SCAN = cold.load_library(args.library)
    chain.coordinate.TRANSFORM = chain.coordinate.load_transform(args.transform)
    chain.CHAIN_KERNEL = load_chain(args.chain)
    configure_selector(args.selector)
    cases = pilot_cases()
    schedules = [(1, .125), (1, .25), (1, 1.25)]
    cold.write_jobs(args.out, cold.phase_jobs(cases, ARMS, schedules), case_task, args.cpus)
    cold.summarize(args.out, baseline=PHYSICS)


if __name__ == "__main__":
    main()
