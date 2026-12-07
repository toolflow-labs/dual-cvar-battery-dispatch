"""Common-window factorial for the adaptive SOC certificate and Morales cuts."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import highspy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "next_round/reviewer/literature")]
import run_morales_chain as experiment

from audit_exact_benders import native_milp
from held_dates import later_dates
from run_coords import previous_hard_cases

CHAIN = experiment.CHAIN_ADAPTIVE
BASE = experiment.BASELINE
MORALES = experiment.PHYSICS
JOINT = "morales_explicit_adaptive_chain"
ARMS = (BASE, CHAIN, MORALES, JOINT)
PRIMARY = ((1, .125), (1, .25), (2, .25), (1, 1.25))
STRESS = ((1, .25), (1, 1.25), (1, 5.))
ORIGINAL_MEASURE = experiment.cold.measure


def measure_with_chain_bound(case, budget, method, strengthened):
    """Track lower bounds already computed by the native chain at cutoff."""
    from convex_chain import GroupedSocChain

    shared = experiment.cold.replay.SOLVERS
    module, solve = shared[method]
    visible_bound = -np.inf
    visible_time = np.nan

    def timed_solve(window, *, budget, start, method):
        evaluate = GroupedSocChain.evaluate_chain

        def track(chain, dual):
            nonlocal visible_bound, visible_time
            bound, rates = evaluate(chain, dual)
            available = perf_counter() - start
            if available <= budget and bound > visible_bound:
                visible_bound, visible_time = bound, available
            return bound, rates

        with patch.object(GroupedSocChain, "evaluate_chain", track):
            return solve(window, budget=budget, start=start, method=method)

    with patch.dict(shared, {method: (module, timed_solve)}):
        row = ORIGINAL_MEASURE(case, budget, method, strengthened)
    assert visible_bound <= row["cutoff_upper"] + 1e-4, row
    return dict(row, cutoff_master_or_returned_lower=row["cutoff_lower"],
                cutoff_chain_lower=visible_bound, cutoff_chain_lower_s=visible_time,
                cutoff_lower=max(visible_bound, row["cutoff_lower"]))


def fixture_cases():
    cold = experiment.cold
    primary, excluded = later_dates(*cold.prepare())
    primary = [entry for entry in primary if entry[0] == "new_800"]
    held, _ = cold.evaluation_set()
    stress = previous_hard_cases(held)
    assert len(primary) == 92 and len(stress) == 3
    return primary, stress, excluded


def fingerprint(case):
    site, origin, paths, stamps, limit = case
    data = np.ascontiguousarray(paths.astype("<f8"))
    timeline = np.ascontiguousarray(stamps.astype("datetime64[ns]").astype("<i8"))
    digest = sha256(data.tobytes() + timeline.tobytes() + np.array([limit], dtype="<f8").tobytes())
    return {"site": site, "origin": origin, "paths": len(paths), "horizon": paths.shape[1],
            "import_limit": limit, "sha256": digest.hexdigest()}


def write_manifest(out, jobs, selected, cores, kernel_paths):
    info = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if info.exists() else platform.processor()
    pins = sorted(os.sched_getaffinity(0))
    manifest = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": cpu,
        "allowed_logical_cores": pins,
        "worker_logical_cores": cores,
        "threads_per_solver": 1,
        "environment_thread_limits": {name: os.environ[name] for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "highs": highspy.Highs().version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "gcc": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "arm_order": "full permutation cycle with alternating reversal; seeded within-panel job order",
        "seed": 20261206,
        "primary_schedule": PRIMARY,
        "stress_schedule": STRESS,
        "selected_window_counts": dict(pd.Series([entry[0] for entry in selected]).value_counts()),
        "runs": len(jobs) * len(ARMS),
        "binary_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in kernel_paths.items()},
    }
    out.with_name("factorial_environment.json").write_text(
        json.dumps(manifest, indent=2, default=int) + "\n", encoding="utf-8")
    entries = [dict(fingerprint(entry[2]), sample=entry[0]) for entry in selected]
    assert len({(x["sample"], x["site"], x["origin"], x["paths"]) for x in entries}) == len(entries)
    pd.DataFrame(entries).to_csv(out.with_name("factorial_windows.csv"), index=False)


def short_milp_checks(cases):
    results = []
    # Representative first and last UMass issuances per house; no timing claims.
    for site in ("c", "f"):
        eligible = [entry for entry in cases if entry[2][0] == site]
        if not eligible:
            continue
        for sample, panel, (site, stamp, net, time, limit) in (eligible[0], eligible[-1]):
            for periods, count in ((8, 17), (12, 29)):
                small = (site, stamp, net[:count, :periods], time[:periods], limit)
                window = experiment.cold.replay.Window.make(
                    small[2], small[3], experiment.cold.replay.INITIAL,
                    experiment.cold.replay.CAPACITY, limit)
                independent = native_milp(window)
                assert independent.success, (site, stamp, independent)
                for row in experiment.case_task((sample, 1, (panel, small, 2.5, ARMS))):
                    assert row["strict_certificate"], row
                    assert row["end_lower"] <= independent.fun + 1e-5 <= row["end_upper"] + 2e-5, row
                    row["periods"] = periods
                    row["independent_milp_objective"] = independent.fun
                    results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    available = set(os.sched_getaffinity(0))
    if not set(args.cpus) <= available or len(set(args.cpus)) != len(args.cpus):
        parser.error("--cpus must be distinct logical cores in the available affinity set")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    experiment.SUBJECT = CHAIN
    experiment.COMBINED = JOINT
    experiment.ARMS = ARMS
    experiment.cold.measure = measure_with_chain_bound
    experiment.cold.SCAN = experiment.cold.load_library(args.library)
    experiment.chain.coordinate.TRANSFORM = experiment.chain.coordinate.load_transform(args.transform)
    experiment.chain.CHAIN_KERNEL = experiment.load_chain(args.chain)
    experiment.configure_selector(args.selector)

    primary, stress, excluded = fixture_cases()
    if args.smoke:
        primary = [next(entry for entry in primary if entry[2][0] == house) for house in ("c", "f")]
        stress = stress[:1]
    jobs = experiment.cold.phase_jobs(primary, ARMS, PRIMARY) + experiment.cold.phase_jobs(stress, ARMS, STRESS)
    write_manifest(args.out, jobs, primary + stress, args.cpus, {
        name: getattr(args, name) for name in ("library", "selector", "transform", "chain")})
    pd.DataFrame(excluded, columns=["site", "date", "slot", "reason"]).to_csv(
        args.out.with_name("factorial_source_exclusions.csv"), index=False)
    print(f"Full objective, four arms, {len(primary)} primary and {len(stress)} stress cases.", flush=True)
    audit = short_milp_checks(primary)
    pd.DataFrame(audit).to_csv(args.out.with_name("factorial_short_milp.csv"), index=False)
    print(f"{len(audit)} independent short-window MILP comparisons passed.", flush=True)
    experiment.cold.write_jobs(args.out, jobs, experiment.case_task, args.cpus)


if __name__ == "__main__":
    main()
