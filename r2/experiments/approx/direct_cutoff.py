"""Compare the final adaptive SOC chain and reductions on the same original paths.

The comparison reuses the archived representative selection algorithms and the
published exact solver settings. It scores each last visible feasible plan
again on the original distribution in an independent Python calculation.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import highspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REVIEWER = ROOT / "next_round" / "reviewer"
sys.path[:0] = [str(REVIEWER / subdir) for subdir in ("reduction", "method", "coords")]

import benchmark as reduction
import run_chain as chain
from common_panel import write_jobs
from cut_dispatch import ABS_TOL, NUM_TOL, REL_TOL, Window
from scenario_scale import cvar_premium

CONTROL = chain.BASELINE
ADAPTIVE = chain.CHAIN_ADAPTIVE
REDUCTIONS = (reduction.FORWARD, reduction.SCALAR, reduction.DUAL, reduction.TAIL)
ARMS = (CONTROL, ADAPTIVE, *REDUCTIONS)
SEED = 412625
SELECTOR_TOLERANCE = 1e-4
BUDGETS = {
    "primary": (.125, .25, 1.25),
    "hard_extended": (.25, 1.25, 5.),
    "pilot": (.125, .25),
}
REFERENCE_SCORE = reduction.replay.physical_score


def solve_reduced_explicit(window, representatives, counts, observer, started, budget):
    """Use the same compact solver and explicit coordinates for reduced solves."""
    if budget - (perf_counter() - started) <= .001:
        return None
    net = window.net[np.repeat(representatives, counts)]
    assert len(net) == len(window.net)
    smaller = replace(window, net=net, mode=(net < 0).any(axis=0))
    with chain.settings(CONTROL, smaller.h) as solver:
        native_incumbent = chain.exact_benders.incumbent

        def rescore(reduced, vector, plan, upper):
            candidate, value = native_incumbent(reduced, vector, plan, upper)
            if candidate is not plan:
                observer.consider(candidate, "reduced candidate")
            return candidate, value

        with patch.object(chain.exact_benders, "incumbent", rescore):
            result = solver(smaller, budget=budget, start=started)
    observer.consider(result.plan, "reduced return")
    return result


def compare_exact(panel, case, budget, arm):
    with chain.settings(arm, case[2].shape[1]) as solver:
        reduction.replay.SOLVERS[arm] = (chain.exact_benders, solver)
        row = reduction.replay.measure(case, budget, arm, panel)
    return dict(row, representatives=len(case[2]), rounds=0, mip_rounds=0,
                mip_optimal=0, selection_s=0., recheck_attempts=0, trace="[]",
                chain_attempts=int(solver.data["chain_attempts"]),
                chain_stops=int(solver.data["chain_stopped"]))


def compare_one(panel, case, budget, arm):
    captured = None

    def audit(window, plan):
        nonlocal captured
        value = REFERENCE_SCORE(window, plan)
        captured = (window, plan, value)
        return value

    with patch.object(reduction.replay, "physical_score", audit):
        if arm in (CONTROL, ADAPTIVE):
            row = compare_exact(panel, case, budget, arm)
        else:
            with patch.object(reduction, "solve_reduced", solve_reduced_explicit):
                row = reduction.score_reduction(
                    panel, case, budget, arm,
                    selector_objective_tolerance=SELECTOR_TOLERANCE,
                )
            row.update(chain_attempts=0, chain_stops=0)

    # Both runners independently rescore the visible feasible plan last.
    assert captured is not None
    window, plan, independent = captured
    assert window.net is case[2], "Cutoff audit must reevaluate the original matrix."
    np.testing.assert_allclose(independent, row["cutoff_upper"], rtol=2e-13, atol=8e-8)
    _, energy_losses, peak_losses = reduction.losses(window, plan).T
    threshold = max(ABS_TOL, REL_TOL * abs(row["end_upper"])) + NUM_TOL
    if row["strict_certificate"]:
        assert row["elapsed_s"] <= budget
        assert row["end_upper"] - row["end_lower"] <= threshold + 2e-9
        np.testing.assert_allclose(row["end_upper"], independent, rtol=2e-13, atol=8e-8)
    assert row["release_s"] <= budget
    return dict(row, cutoff_energy_cvar=cvar_premium(energy_losses),
                cutoff_peak_cvar=cvar_premium(peak_losses),
                cutoff_plan=json.dumps(plan.tolist(), separators=(",", ":"), allow_nan=False))


def run_case(job):
    cohort, panel, case, budget, order = job
    rows = [dict(compare_one(panel, case, budget, method), cohort=cohort, order=index + 1)
            for index, method in enumerate(order)]
    best_lower = max(row["cutoff_lower"] for row in rows)
    best_upper = min(row["cutoff_upper"] for row in rows)
    assert best_lower <= best_upper + 2e-5, (cohort, case[:2], budget, best_lower, best_upper)
    return rows


def make_jobs(cohorts):
    for cohort in cohorts:
        cases = list(reduction.cases(cohort))
        assert len(cases) == dict(primary=50, hard_extended=6, pilot=6)[cohort]
        keys = [(case[0], case[1], len(case[2])) for _, case in cases]
        assert len(set(keys)) == len(keys)
        for index, (panel, case) in enumerate(cases):
            for budget_index, budget in enumerate(BUDGETS[cohort]):
                shift = (index + budget_index) % len(ARMS)
                yield cohort, panel, case, budget, ARMS[shift:] + ARMS[:shift]


def summarize(raw, output):
    frame = pd.read_csv(raw)
    keys = ["cohort", "panel", "site", "origin", "paths", "budget_s"]
    assert (frame.groupby(keys).method.nunique() == len(ARMS)).all()
    upper = frame.pivot(index=keys, columns="method", values="cutoff_upper")
    lower = frame.pivot(index=keys, columns="method", values="cutoff_lower")
    assert (lower.max(axis=1) <= upper.min(axis=1) + 2e-5).all()
    rows = []
    for (cohort, paths, budget), group in frame.groupby(["cohort", "paths", "budget_s"]):
        u = group.pivot(index=["panel", "site", "origin"], columns="method", values="cutoff_upper")
        elapsed = group.pivot(index=["panel", "site", "origin"], columns="method", values="elapsed_s")
        cert = group.pivot(index=["panel", "site", "origin"], columns="method", values="strict_certificate")
        for method in ARMS:
            exact_pair = cert[method] & cert[ADAPTIVE]
            difference = 100 * (u[method] - u[ADAPTIVE]) / np.maximum(abs(u[ADAPTIVE]), 1e-8)
            raw_delta = u[method] - u[ADAPTIVE]
            traces = group.loc[group.method == method]
            rows.append(dict(
                cohort=cohort, paths=paths, budget_s=budget, method=method, windows=len(u),
                certificates=int(cert[method].sum()), common_certificates=int(exact_pair.sum()),
                joint_time_ratio=(elapsed[method][exact_pair] / elapsed[ADAPTIVE][exact_pair]).median(),
                median_objective_delta_percent=difference.median(),
                p90_objective_delta_percent=difference.quantile(.90),
                better_objective=int((raw_delta < -2e-5).sum()),
                equal_objective=int((raw_delta.abs() <= 2e-5).sum()),
                worse_objective=int((raw_delta > 2e-5).sum()),
                median_available_s=traces["release_s"].median(),
                median_selection_s=traces["selection_s"].median(),
                mip_rounds=int(traces["mip_rounds"].sum()),
                optimal_mip_rounds=int(traces["mip_optimal"].sum()),
            ))
    summary = pd.DataFrame(rows)
    summary.to_csv(output, index=False)
    print(summary.drop(columns=["median_available_s","median_selection_s"]).round(5)
          .to_string(index=False), flush=True)


def cpu_description():
    try:
        rows = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line.split(":", 1)[1].strip() for line in rows if line.startswith("model name"))
    except (FileNotFoundError, StopIteration):
        return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--cohorts", choices=tuple(BUDGETS), nargs="+",
                        default=["primary", "hard_extended"])
    args = parser.parse_args()
    assert len(set(args.cpus)) == len(args.cpus)
    assert set(args.cpus) <= os.sched_getaffinity(0)
    assert highspy.Highs().version() == "1.16.1"
    chain.coordinate.TRANSFORM = chain.coordinate.load_transform(args.transform)
    chain.coordinate.common.SCAN = chain.coordinate.common.load_library(args.scan)
    chain.CHAIN_KERNEL = chain.load_chain(args.chain)
    tasks = list(make_jobs(args.cohorts))
    permuted = np.random.default_rng(SEED).permutation(len(tasks))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        solver=highspy.Highs().version(), hardware=cpu_description(), cpus=args.cpus,
        threads=1, seed=SEED, selector_relative_tolerance=SELECTOR_TOLERANCE,
        cohorts={cohort: BUDGETS[cohort] for cohort in args.cohorts},
        methods=ARMS, cutoff_groups=len(tasks),
        kernels={key: hashlib.sha256(getattr(args,key).read_bytes()).hexdigest()
                 for key in ("scan", "transform", "chain")},
    )
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    write_jobs(args.out, [tasks[item] for item in permuted], run_case, args.cpus)
    assert len(pd.read_csv(args.out)) == len(ARMS) * len(tasks)
    summarize(args.out, args.out.with_name(f"{args.out.stem}_summary.csv"))


if __name__ == "__main__":
    main()
