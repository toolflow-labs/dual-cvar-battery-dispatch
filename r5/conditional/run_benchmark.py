"""Paired benchmarks on archived and separately frozen dual-CVaR panels."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd

import screening
from screening import cfg, ROOT

sys.path.insert(0, str(ROOT / "next_round/reviewer/scenarios"))
import run_chain as chain
from run_external import SafeStagePool
from held_dates import later_dates

HERE = Path(__file__).resolve().parent
BASE = cfg.BASELINE
FIXED = cfg.CHAIN_GROUPED
BOUND = "conditional_bound"
JOINT = "conditional_bound_and_candidates"
REFIT = "conditional_with_fixed_mode_refit"
REFIT_ONLY = "fixed_mode_refit_only"
MULTI = "joint_sign_partition"
MULTI_REFIT = "joint_partition_with_refit"
RECENTERED = "conditional_refit_recentered_tail"
LEAN = "conditional_bound_refit_recentered_tail"
MORALES = "morales_explicit_control"
MORALES_FIXED = "morales_explicit_grouped_chain"
MORALES_ADAPTIVE = "morales_explicit_adaptive_chain"
MORALES_REFIT = "morales_conditional_with_refit"
MORALES_ARMS = (MORALES, MORALES_FIXED, MORALES_ADAPTIVE, MORALES_REFIT)
ALL = (BASE, FIXED, BOUND, JOINT, REFIT, REFIT_ONLY, MULTI, MULTI_REFIT, RECENTERED, LEAN, *MORALES_ARMS)
DEFAULT = (BASE, FIXED, JOINT)
DIAGNOSTICS = ("conditional_attempts", "conditional_failures", "conditional_wall",
               "conditional_candidates", "conditional_improved_upper", "conditional_improved_lower",
               "conditional_modes", "conditional_stopped", "refit_attempts",
               "refit_calls", "refit_wall", "refit_improved_upper", "joint_splits",
               "joint_leaves", "joint_prunes", "joint_extra_lower", "recenter_trials",
               "recenter_wall", "recenter_lower_gain")
FROZEN = ROOT / "r2/experiments/ablation"
ORDINARY = ((1, .125), (1, .25), (2, .25), (1, 1.25))
HARD = ((1, .125), (1, .25), (2, .25), (1, .5), (1, 1.25), (1, 5.))
PILOT = ((1, .25), (1, 1.25))
KERNEL = None
JOINT_KERNEL = None
REFITTER = None
STRENGTHENER = None
INSTRUMENTED = screening.instrument(cfg.BatterySolver.__call__)


def measure(case, budget, arm, external):
    driver = BASE if arm in (BASE, MORALES) else cfg.CHAIN_ADAPTIVE if arm == MORALES_ADAPTIVE else FIXED
    counts = {"cuts": 0}
    visible_fixed_lower = -np.inf
    with ExitStack() as scope:
        scope.enter_context(patch.object(cfg.BatterySolver, "__call__", INSTRUMENTED))
        if external:
            scope.enter_context(patch.object(cfg, "PrefixStagePool", SafeStagePool))
        solver = scope.enter_context(chain.settings(driver, case[2].shape[1]))
        solver.stage_pool = cfg.PrefixStagePool
        ordinary_chain = screening.GroupedSocChain.evaluate_chain

        def timed_chain(chain_arm, dual):
            nonlocal visible_fixed_lower
            bound, rates = ordinary_chain(chain_arm, dual)
            if perf_counter() - solver.benchmark_start <= budget:
                visible_fixed_lower = max(visible_fixed_lower, bound)
            return bound, rates

        scope.enter_context(patch.object(screening.GroupedSocChain, "evaluate_chain", timed_chain))
        if arm in MORALES_ARMS:
            master = cfg.exact_benders.add_soc_bounds

            def construct(window, *, integral, epigraphs=0):
                return STRENGTHENER.strengthen_window(master, window, integral=integral,
                                                      epigraphs=epigraphs, explicit=True)

            scope.enter_context(patch.object(cfg.exact_benders, "add_soc_bounds", construct))
            for kind in (cfg.NativeViolationOnly, cfg.LabeledRisk):
                scope.enter_context(patch.object(kind, "separate", STRENGTHENER.with_physical_cuts(kind.separate, counts)))
        solver.joint_conditional = arm in (MULTI, MULTI_REFIT)
        solver.conditional_kernel = (JOINT_KERNEL if solver.joint_conditional
                                     else KERNEL if arm in (BOUND, JOINT, REFIT, RECENTERED, LEAN, MORALES_REFIT) else None)
        solver.recover_conditional = arm in (JOINT, REFIT, MULTI, MULTI_REFIT, RECENTERED, MORALES_REFIT)
        solver.refit_conditional = arm in (REFIT, REFIT_ONLY, MULTI_REFIT, RECENTERED, LEAN, MORALES_REFIT)
        solver.recenter_tail = arm in (RECENTERED, LEAN)
        solver.refitter = REFITTER
        solver.snapshot = None
        solver.conditional_arrival = None
        chain.replay.SOLVERS[arm] = (cfg.exact_benders, solver)
        record = chain.measure(case, budget, arm, strengthened=True)
    record["cutoff_lower"] = max(record["cutoff_lower"], visible_fixed_lower)
    if solver.conditional_arrival is not None and solver.conditional_arrival[0] <= budget:
        record["cutoff_lower"] = max(record["cutoff_lower"], solver.conditional_arrival[1])
    assert record["cutoff_lower"] <= record["cutoff_upper"] + 1e-4
    return dict(record, physical_cuts=counts["cuts"], **{key: solver.data[key] for key in
                                                        chain.DIAGNOSTICS + chain.CHAIN_DIAGNOSTICS + DIAGNOSTICS})


def match(job):
    sample, panel, case, repetition, budget, order = job
    rows = []
    for position, arm in enumerate(order, start=1):
        row = measure(case, budget, arm, panel == "fresh_cossmic4")
        rows.append(dict(row, sample=sample, panel=panel, repeat=repetition, order=position,
                         cpu=next(iter(os.sched_getaffinity(0)))))
    assert max(row["end_lower"] for row in rows) <= min(row["end_upper"] for row in rows) + 1e-4
    assert max(row["cutoff_lower"] for row in rows) <= min(row["cutoff_upper"] for row in rows) + 1e-4
    return rows


def primary_cases():
    dates, _ = later_dates(*chain.coordinate.common.prepare())
    return [row for row in dates if len(row[2][2]) == 800]


def stress_cases():
    cases, _ = chain.coordinate.common.evaluation_set(include_legacy_ausgrid=False)
    return chain.coordinate.previous_hard_cases(cases)


def earlier_cases():
    sys.path.insert(0, str(ROOT / "deadline_round/hard"))
    from diagnose_f800 import read_cases, LIMIT

    return [("earlier_f800", "earlier_f800", ("f", str(origin), panel, targets, LIMIT))
            for _, origin, panel, targets in read_cases()]


def external_cases(paths):
    result = []
    for count in paths:
        with np.load(ROOT / "r5/validation/fixtures" / f"raw_residential4_{count}.npz") as fixture:
            for i, origin in enumerate(fixture["origins"]):
                result.append((f"fresh_cossmic4_{count}", "fresh_cossmic4", (
                    "raw_residential4", str(origin), fixture["panel"][i], fixture["target"][i],
                    float(fixture["limit"][i]),
                )))
    return result


def fixtures(which, paths):
    if which == "primary":
        return primary_cases(), ORDINARY
    if which == "stress":
        return stress_cases(), HARD
    if which == "earlier":
        return earlier_cases(), ((1, .25), (1, 1.25), (1, 5.))
    if which == "external":
        return external_cases(paths), ORDINARY
    primary = primary_cases()
    frozen = pd.read_csv(FROZEN / "primary.csv")
    misses = frozen.loc[frozen.budget_s.eq(.25) & frozen.method.eq(FIXED) & ~frozen.strict_certificate]
    missed = set(zip(misses.site, misses.origin))
    selection = [row for row in primary if row[2][:2] in missed]
    for site in ("c", "f"):
        site_cases = [row for row in primary if row[2][0] == site and row[2][:2] not in missed]
        selection.extend(site_cases[i] for i in (0, len(site_cases) // 2, -1))
    return list(stress_cases()) + selection, PILOT


def make_jobs(cases, schedule, arms):
    jobs = []
    for i, (sample, panel, case) in enumerate(cases):
        for j, (rep, budget) in enumerate(schedule):
            shift = (i + j) % len(arms)
            order = arms[shift:] + arms[:shift]
            if j % 2:
                order = order[::-1]
            jobs.append((sample, panel, case, rep, budget, order))
    indices = np.random.default_rng(20261206).permutation(len(jobs))
    return [jobs[i] for i in indices]


def check_identity(cases, panel):
    if panel not in ("primary", "stress"):
        return
    table = pd.read_csv(FROZEN / f"{panel}_windows.csv")
    rebuilt = pd.DataFrame([dict(sample=sample, panel=source, site=case[0], origin=case[1],
                                 paths=len(case[2]), horizon=case[2].shape[1], import_reference=case[-1],
                                 path_digest=sha256(np.ascontiguousarray(case[2]).tobytes()).hexdigest(),
                                 time_digest=sha256(np.ascontiguousarray(case[3], dtype="datetime64[ns]").tobytes()).hexdigest())
                            for sample, source, case in cases])
    pd.testing.assert_frame_equal(rebuilt, table, check_dtype=False)


def summarize(out):
    raw = pd.read_csv(out)
    rows = []
    groups = ["sample", "paths", "budget_s", "repeat"]
    for key, group in raw.groupby(groups):
        metrics = ["strict_certificate", "elapsed_s", "cutoff_upper", "cutoff_lower"]
        wide = group.pivot(index=["site", "origin"], columns="method", values=metrics)
        for arm, result in group.groupby("method"):
            cert = wide.strict_certificate[arm].astype(bool)
            time = wide.elapsed_s[arm].astype(float)
            gap = ((wide.cutoff_upper[arm] - wide.cutoff_lower[arm]) /
                   wide.cutoff_upper[arm].abs().clip(lower=1.)).astype(float)
            relative_cutoff = ((wide.cutoff_upper[arm] - wide.cutoff_upper[FIXED]) /
                               wide.cutoff_upper[FIXED].abs().clip(lower=1.)).astype(float)
            fixed_cert = wide.strict_certificate[FIXED].astype(bool)
            both = cert & fixed_cert
            ratio = time[both] / wide.elapsed_s[FIXED].astype(float)[both]
            rows.append(dict(dict(zip(groups, key)), arm=arm, cases=len(cert), hits=int(cert.sum()),
                             gained=int((cert & ~fixed_cert).sum()), lost=int((~cert & fixed_cert).sum()),
                             pair_n=int(both.sum()), paired_ratio=ratio.median(),
                             p90_ms=1000. * time.quantile(.9),
                             cutoff_gap_pct=100. * gap.replace(np.inf, np.nan).median(),
                             cutoff_vs_fixed_pct=100. * relative_cutoff.median(),
                             attempts=int(result.conditional_attempts.sum()),
                             modes=int(result.conditional_modes.sum()), fixed=int(result.mode_fixed.sum()),
                             conditional_stops=int(result.conditional_stopped.sum()),
                             whole_upper_win=int(result.conditional_improved_upper.gt(1e-8).sum()),
                             whole_lower_win=int(result.conditional_improved_lower.gt(1e-8).sum()),
                             conditional_ms=1000. * result.loc[result.conditional_attempts.gt(0), "conditional_wall"].median()))
    frame = pd.DataFrame(rows)
    frame.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    print(frame.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("pilot", "primary", "stress", "earlier", "external"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", default=(3, 4))
    parser.add_argument("--arms", nargs="+", default=DEFAULT, choices=ALL)
    parser.add_argument("--paths", nargs="+", default=(400, 800), type=int)
    parser.add_argument("--kernel-dir", type=Path, default=ROOT / "r4/verify/repro_new_final/derived/new_trace")
    parser.add_argument("--extension", type=Path, default=HERE / "conditional_soc.so")
    parser.add_argument("--morales-selector", type=Path,
                        default=ROOT / "r4/verify/repro_legacy/derived/smoke/lib_morales.so")
    parser.add_argument("--repeat-offset", type=int, default=0)
    parser.add_argument("--extra-repeat", type=float, nargs="*", default=())
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    global KERNEL, JOINT_KERNEL, REFITTER, STRENGTHENER
    assert set(args.cpus).issubset(os.sched_getaffinity(0)) and FIXED in args.arms
    coordinate = chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(args.kernel_dir / "lib_coordinate.so")
    coordinate.common.SCAN = coordinate.common.load_library(args.kernel_dir / "lib_scan.so")
    chain.CHAIN_KERNEL = chain.load_chain(args.kernel_dir / "lib_chain.so")
    KERNEL = screening.load_kernel(args.extension)
    if any(arm in args.arms for arm in (MULTI, MULTI_REFIT)):
        JOINT_KERNEL = screening.load_kernel(args.extension, joint=True)
    if any(arm in args.arms for arm in (REFIT, REFIT_ONLY, MULTI_REFIT, RECENTERED, LEAN, MORALES_REFIT)):
        from refit import fixed_pattern
        REFITTER = fixed_pattern
    if any(arm in args.arms for arm in MORALES_ARMS):
        sys.path.insert(0, str(ROOT / "next_round/reviewer/literature"))
        import run_morales_chain as STRENGTHENER
        STRENGTHENER.configure_selector(args.morales_selector)
    cases, schedule = fixtures(args.panel, args.paths)
    check_identity(cases, args.panel)
    for deadline in args.extra_repeat:
        repeat = max((key for key, budget in schedule if budget == deadline), default=0)
        schedule += ((1 + repeat, deadline),)
    schedule = tuple((rep + args.repeat_offset, deadline) for rep, deadline in schedule)
    jobs = make_jobs(cases, schedule, tuple(args.arms))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(panel=args.panel, cases=len(cases), jobs=len(jobs), solver=screening.highspy.Highs().version(),
                    schedule=schedule, arms=args.arms, cores=args.cpus,
                    kernel_sha=sha256(args.extension.read_bytes()).hexdigest())
    manifest_path = args.out.with_name(args.out.stem + "_run.json")
    complete = 0
    if args.resume and args.out.exists():
        old_manifest = json.loads(manifest_path.read_text())
        current = json.loads(json.dumps(metadata))
        for key in ("panel", "cases", "jobs", "solver", "schedule", "arms", "kernel_sha", "cores"):
            if old_manifest[key] != current[key]:
                raise ValueError(f"Cannot resume with changed {key}")
        recovered = pd.read_csv(args.out)
        keys = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
        blocks = recovered.groupby(keys, sort=False)
        valid = {key for key, block in blocks if len(block) == len(args.arms)
                 and set(block.method) == set(args.arms) and block.order.is_unique}
        pending = []
        preserved = []
        for job in jobs:
            sample, _, case, repeat, deadline, _ = job
            key = (sample, case[0], case[1], len(case[2]), deadline, repeat)
            if key in valid:
                preserved.append(blocks.get_group(key))
            else:
                pending.append(job)
        complete = len(preserved)
        temporary = args.out.with_suffix(".resume")
        if preserved:
            pd.concat(preserved, ignore_index=True).to_csv(temporary, index=False)
        else:
            temporary.write_text("")
        temporary.replace(args.out)
        jobs = pending
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{args.panel}: {len(cases)} cases, {complete} recovered and {len(jobs)} pending groups", flush=True)
    assert args.batch_size > 0
    with args.out.open("a" if complete else "w") as stream:
        for start in range(0, len(jobs), args.batch_size):
            with ProcessPoolExecutor(max_workers=len(args.cpus), mp_context=get_context("fork"),
                                     initializer=chain.replay.assign_core, initargs=(args.cpus,)) as pool:
                for rows in pool.map(match, jobs[start:start + args.batch_size]):
                    pd.DataFrame(rows).to_csv(stream, header=complete == 0, index=False)
                    stream.flush()
                    complete += 1
            print(f"{args.panel}: {complete}/{metadata['jobs']} matched groups", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
