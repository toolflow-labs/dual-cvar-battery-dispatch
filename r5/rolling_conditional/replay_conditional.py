"""Compare conditional sign refinements in the guarded rolling service."""

from __future__ import annotations

import argparse
import builtins
from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / part) for part in ("r5/rolling", "r5/conditional")]

import replay_factorial as rolling
from refit import fixed_pattern
import screening
import summarize_rolling

factorial = rolling.factorial
ARMS = ("explicit_fixed_chain", "fixed_mode_refit_only", "conditional_with_fixed_mode_refit",
        "conditional_refit_recentered_tail")
CONDITIONAL_ARMS = ARMS[2:]
EXTRA_FIELDS = ("promoted", "mode_fixed", "chain_attempts", "chain_wall", "conditional_attempts",
                "conditional_failures", "conditional_stopped", "conditional_candidates",
                "conditional_modes", "conditional_wall", "conditional_improved_lower",
                "conditional_improved_upper", "refit_attempts", "refit_calls", "refit_wall",
                "refit_improved_upper", "recenter_trials", "recenter_wall", "recenter_lower_gain")
DRIVERS = {}
DIAGNOSTICS = []
KERNEL = None


def driver_setup(build_dir):
    """Compose the exact existing warm seed and pre-promotion instrumentation."""
    global KERNEL
    factorial.setup(build_dir)
    extension = build_dir / "conditional_soc.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                    str(ROOT / "r5/conditional/conditional_soc.cpp"), "-o", str(extension)], check=True)
    KERNEL = screening.load_kernel(extension)

    base = factorial.lagrange.BatterySolver.__call__
    DRIVERS[False] = screening.instrument(base)
    captured = []

    def compile_warm(source, filename, mode):
        captured.append(source)
        return builtins.compile(source, filename, mode)

    if factorial.WarmBatterySolver is not None:
        raise RuntimeError("Expected to initialize the warm driver exactly once")
    with patch.object(factorial, "compile", compile_warm, create=True):
        factorial.warm_battery_solver()
    [source] = captured
    warm_pool = "margins = self.stage_pool(window, lp)"
    if source.count(warm_pool) != 1:
        raise RuntimeError("The guarded warm driver anchor has changed")
    source = source.replace(warm_pool, "margins = PrefixStagePool(window, lp)")
    with patch.object(screening, "inspect", SimpleNamespace(getsource=lambda _: source)):
        DRIVERS[True] = screening.instrument(base)
    return extension


def solve(window, budget, *, arm, warm_plan, start):
    if warm_plan is not None:
        factorial.physical_score(window, warm_plan)
    with factorial.settings(factorial.FIXED, window.h, guarded=True, warm_plan=warm_plan) as optimizer:
        optimizer.stage_pool = factorial.SafeStagePool
        optimizer.conditional_kernel = KERNEL if arm in CONDITIONAL_ARMS else None
        optimizer.joint_conditional = False
        optimizer.recover_conditional = arm in CONDITIONAL_ARMS
        optimizer.refit_conditional = arm != ARMS[0]
        optimizer.refitter = fixed_pattern if optimizer.refit_conditional else None
        optimizer.recenter_tail = arm == ARMS[-1]
        optimizer.snapshot = None
        optimizer.conditional_arrival = None
        result = DRIVERS[warm_plan is not None](optimizer, window, budget=budget, start=start)
        info = dict(optimizer.data)
        arrival, lower = optimizer.conditional_arrival or (np.nan, np.nan)
    DIAGNOSTICS.append(dict(arm=arm, warm_seed=warm_plan is not None,
                            conditional_lower_arrival_s=arrival, conditional_lower=lower,
                            **{key: info.get(key, 0.) for key in EXTRA_FIELDS}))
    # The rolling service publishes only a returned certificate or its shifted
    # fallback. Conditional diagnostics do not change that publication policy.
    return result, info


def run_episode(job):
    DIAGNOSTICS.clear()
    with patch.object(factorial, "solve", solve):
        rows = rolling.episode_rows(job)
    for row, diagnostic in zip(rows, DIAGNOSTICS, strict=True):
        assert row["arm"] == diagnostic["arm"]
        assert bool(row["offset"]) == diagnostic["warm_seed"]
        row.update(diagnostic, core=next(iter(os.sched_getaffinity(0))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", nargs="+", type=int, default=(5, 6))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(set(args.cpus)) != len(args.cpus) or not set(args.cpus).issubset(os.sched_getaffinity(0)):
        parser.error("Choose distinct available cores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extension = driver_setup(args.out.parent / "build")
    cases = rolling.strips(("cossmic4",))
    assert len(cases) == 39 and all(case.site == "residential4" for case in cases)
    if args.smoke:
        cases = cases[:2]
    jobs = [(case, 800, .25, 1, policy, ARMS)
            for case in cases for policy in ("matched", "closed")]
    order = np.random.default_rng(20261206).permutation(len(jobs))
    began = perf_counter()
    with (ProcessPoolExecutor(max_workers=len(args.cpus), initializer=rolling.replay.assign_core,
                              initargs=(args.cpus,)) as pool,
          args.out.open("x", newline="", encoding="utf-8") as handle):
        writer = None
        for i, rows in enumerate(pool.map(run_episode, [jobs[j] for j in order]), 1):
            if writer is None:
                writer = DictWriter(handle, fieldnames=tuple(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            if i % 8 == 0 or i == len(jobs):
                print(f"{args.out.stem}: {i}/{len(jobs)} complete episodes", flush=True)

    data = pd.read_csv(args.out)
    summarize_rolling.validate(data)
    metrics, comparisons = summarize_rolling.summarize(data)
    metrics.to_csv(args.out.with_name(args.out.stem + "_metrics.csv"), index=False)
    comparisons.to_csv(args.out.with_name(args.out.stem + "_paired.csv"), index=False)
    triggers = data.groupby(["policy", "warm_seed", "arm"]).agg(
        rows=("arm", "size"), certified=("certified", "sum"),
        mode_promotions=("promoted", "sum"),
        conditional_attempts=("conditional_attempts", "sum"),
        conditional_failures=("conditional_failures", "sum"),
        modes_fixed=("mode_fixed", "sum"),
        refit_attempts=("refit_attempts", "sum"),
        refit_improved=("refit_improved_upper", lambda v: (v > 1e-8).sum()),
        recenter_trials=("recenter_trials", "sum"),
    )
    triggers.to_csv(args.out.with_name(args.out.stem + "_triggers.csv"))
    meta = dict(episodes=len(jobs), rows=len(data), cores=args.cpus, budget_s=.25,
                horizon=48, paths=800, conditional_kernel_sha256=sha256(extension.read_bytes()).hexdigest(),
                python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                highspy=factorial.highspy.Highs().version(), elapsed_wall_s=perf_counter() - began)
    args.out.with_name(args.out.stem + "_run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(triggers.to_string(), flush=True)


if __name__ == "__main__":
    main()
