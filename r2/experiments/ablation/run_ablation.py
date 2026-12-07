"""Compare four matched chain variants with two tightened extensive models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader, DictWriter
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REVIEW = ROOT / "next_round/reviewer"
sys.path[:0] = [str(REVIEW / "method"), str(REVIEW / "extensive")]

import run_chain as chain

# Older experiment modules prepend their own benchmark directories.
sys.path.insert(0, str(REVIEW / "extensive"))
import benchmark as extensive
from common_panel import replay
from held_dates import later_dates
from method_stats import paired

CHAIN_ARMS = (chain.BASELINE, chain.CHAIN_EARLY, chain.CHAIN_GROUPED, chain.CHAIN_ADAPTIVE)
EXTENSIVE_ARMS = (extensive.STRONG, extensive.ADAPT)
ALL_ARMS = CHAIN_ARMS + EXTENSIVE_ARMS
STANDARD = ((1, .125), (1, .25), (2, .25), (1, 1.25))
STRESS = ((1, .25), (1, 1.25), (1, 5.))


def measure_group(job):
    sample, repeat, (panel, case, budget, methods) = job
    output = []
    for position, arm in enumerate(methods, 1):
        if arm in CHAIN_ARMS:
            row, = chain.run((sample, repeat, (panel, case, budget, (arm,))))
        else:
            row = extensive.evaluate_native(case, budget, arm, sample, panel, repeat, position, "highs")
            row.update({name: np.nan for name in chain.DIAGNOSTICS + chain.CHAIN_DIAGNOSTICS})
        row.update(panel=panel, order=position, backend="highs", cpu=next(iter(os.sched_getaffinity(0))))
        output.append(row)
    assert max(row["end_lower"] for row in output) <= min(row["end_upper"] for row in output) + 1e-4
    assert max(row["cutoff_lower"] for row in output) <= min(row["cutoff_upper"] for row in output) + 1e-4
    return output


def phase_jobs(cases, arms, schedule):
    jobs = []
    for index, (sample, panel, case) in enumerate(cases):
        for slot, (repeat, budget) in enumerate(schedule):
            shift = (index + slot) % len(arms)
            order = arms[shift:] + arms[:shift]
            if slot % 2:
                order = order[::-1]
            jobs.append((sample, repeat, (panel, case, budget, order)))
    permutation = np.random.default_rng(20261206).permutation(len(jobs))
    return [jobs[i] for i in permutation]


def job_key(job):
    sample, repeat, (_, case, budget, _) = job
    return sample, case[0], case[1], len(case[2]), budget, repeat


def row_key(row):
    return (row["sample"], row["site"], row["origin"], int(row["paths"]),
            float(row["budget_s"]), int(row["repeat"]))


def run_batches(out, jobs, cores, batch_size, resume):
    recovered = []
    if resume and out.exists():
        prior = {}
        with out.open(newline="") as stream:
            for row in DictReader(stream):
                if not row.get("method") or not row.get("end_upper") or row.get("cpu") is None:
                    break
                prior.setdefault(row_key(row), []).append(row)
        # Validate identity and within-task ordering before admitting a checkpoint.
        for job in jobs:
            group = prior.get(job_key(job), [])
            arms = job[-1][-1]
            if len(group) == len(arms):
                assert tuple(row["method"] for row in group) == arms
                recovered.extend(group)
    completed = {row_key(row) for row in recovered}
    pending = [job for job in jobs if job_key(job) not in completed]
    print(f"{out.stem}: {len(completed)} complete jobs recovered, {len(pending)} pending", flush=True)
    if recovered:
        temporary = out.with_suffix(".recover.csv")
        with temporary.open("w", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(recovered[0].keys()))
            writer.writeheader()
            writer.writerows(recovered)
        temporary.replace(out)
    with out.open("a" if recovered else "w", newline="") as output:
        writer = DictWriter(output, fieldnames=list(recovered[0].keys())) if recovered else None
        done = len(completed)
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            with ProcessPoolExecutor(max_workers=len(cores), initializer=replay.assign_core,
                                     initargs=(cores,)) as pool:
                for rows in pool.map(measure_group, batch):
                    if writer is None:
                        writer = DictWriter(output, fieldnames=list(rows[0].keys()))
                        writer.writeheader()
                    writer.writerows(rows)
                    output.flush()
                    done += 1
            print(f"{out.stem} {done}/{len(jobs)} complete matched jobs", flush=True)


def case_manifest(cases):
    return pd.DataFrame([
        dict(sample=sample, panel=panel, site=case[0], origin=case[1], paths=len(case[2]),
             horizon=case[2].shape[1], import_reference=case[-1],
             path_digest=hashlib.sha256(np.ascontiguousarray(case[2]).tobytes()).hexdigest(),
             time_digest=hashlib.sha256(np.ascontiguousarray(case[3], dtype="datetime64[ns]").tobytes()).hexdigest())
        for sample, panel, case in cases
    ])


def summary(raw, cases, schedule, arms, out):
    group = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    assert len(raw) == len(cases) * len(schedule) * len(arms)
    assert raw.groupby(group).method.nunique().eq(len(arms)).all()
    assert not raw.duplicated(group + ["method"]).any()
    assert (raw.release_s <= raw.budget_s).all()
    tolerance = np.maximum(.002, 1e-4 * np.abs(raw.cutoff_upper)) + 3e-6
    assert (raw[raw.strict_certificate].cutoff_upper - raw[raw.strict_certificate].cutoff_lower
            <= tolerance[raw.strict_certificate] + 1e-10).all()
    pairs = paired(raw)
    pairs.to_csv(out.with_name(out.stem + "_paired.csv"), index=False)

    records = []
    for (sample, limit, repeat), times in raw.groupby(["sample", "budget_s", "repeat"], sort=True):
        by_method = times.pivot(index=["site", "origin", "paths"], columns="method",
                               values=["cutoff_upper", "elapsed_s", "strict_certificate", "cutoff_lower"])
        best_end_upper = times.groupby(["site", "origin", "paths"]).end_upper.min()
        best_end_lower = times.groupby(["site", "origin", "paths"]).end_lower.max()
        assert (best_end_lower <= best_end_upper + 1e-4).all()
        scale = np.maximum(1, np.abs(best_end_upper))
        main = chain.CHAIN_ADAPTIVE
        for arm in arms:
            cert = by_method.strict_certificate[arm].astype(bool)
            jointly = cert & by_method.strict_certificate[main].astype(bool)
            elapsed = by_method.elapsed_s[arm].astype(float)
            cutoff = by_method.cutoff_upper[arm].astype(float)
            lower = by_method.cutoff_lower[arm].astype(float)
            comparison = (cutoff - by_method.cutoff_upper[main].astype(float)) / scale * 100
            ratio = elapsed[jointly] / by_method.elapsed_s[main][jointly].astype(float)
            gap = (cutoff - lower) / np.maximum(1, np.abs(cutoff)) * 100
            records.append(dict(
                sample=sample, budget_s=limit, repeat=repeat, arm=arm, windows=len(cert),
                certified=int(cert.sum()), jointly_certified_with_adaptive=int(jointly.sum()),
                p50_wall_on_certified_ms=1000 * elapsed[cert].median(),
                median_time_ratio_vs_adaptive=ratio.median(),
                median_cutoff_objective_difference_pct=comparison.median(),
                finite_cutoff_bound=int(np.isfinite(lower).sum()),
                median_finite_cutoff_gap_pct=gap[np.isfinite(gap)].median(),
                median_noncertified_finite_gap_pct=gap[np.isfinite(gap) & ~cert].median(),
            ))
    pd.DataFrame(records).to_csv(out.with_name(out.stem + "_outcomes.csv"), index=False)
    print(pairs[["sample", "budget_s", "repeat", "arm", "control", "candidate", "paired",
                 "median_ratio", "date_low", "date_high"]].round(4).to_string(index=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", choices=("primary", "ausgrid", "stress"), required=True)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--transform", type=Path, required=True)
    cli.add_argument("--chain", type=Path, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, default=(3, 4))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--smoke", type=int)
    cli.add_argument("--without-extensive", action="store_true")
    cli.add_argument("--batch-size", type=int, default=2)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    expected = {"primary": 92, "ausgrid": 48, "stress": 3}
    if not set(args.cpus).issubset(os.sched_getaffinity(0)) or len(args.cpus) != len(set(args.cpus)):
        cli.error("Use distinct cores available to the process")
    coordinate = chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(args.transform)
    coordinate.common.SCAN = coordinate.common.load_library(args.library)
    chain.CHAIN_KERNEL = chain.load_chain(args.chain)
    extensive.SCAN = coordinate.common.SCAN

    schedule = STANDARD
    if args.panel == "primary":
        dated, _ = later_dates(*coordinate.common.prepare())
        cases = [case for case in dated if len(case[2][2]) == 800]
    else:
        held, _ = coordinate.common.evaluation_set()
        if args.panel == "ausgrid":
            cases = [case for case in held if case[0] == "ausgrid_100"]
        else:
            cases = coordinate.previous_hard_cases(held)
            schedule = STRESS
    assert len(cases) == expected[args.panel]
    if args.smoke:
        cases = cases[:args.smoke]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    case_manifest(cases).to_csv(args.out.with_name(args.out.stem + "_windows.csv"), index=False)
    arms = CHAIN_ARMS if args.without_extensive else ALL_ARMS
    chain.ARMS = CHAIN_ARMS
    args.batch_size > 0 or cli.error("Batch size must be positive")
    manifest = dict(panel=args.panel, cases=len(cases), methods=arms, schedule=schedule,
                    available_cpus=sorted(os.sched_getaffinity(0)), timing_cores=args.cpus,
                    wall_budget_unit="seconds", clock="time.perf_counter",
                    python=platform.python_version(), platform=platform.platform(),
                    worker_batch_size=args.batch_size, resumed=args.resume)
    args.out.with_name(args.out.stem + "_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    binary_cases = (cases[0], cases[-1])
    # The launcher is pinned to a separate core. All timing tasks have one
    # dedicated affinity core and share the same arm order within each task.
    checked = chain.binary_checks(binary_cases)
    checked.to_csv(args.out.with_name(args.out.stem + "_binary.csv"), index=False)
    run_batches(args.out, phase_jobs(cases, arms, schedule), args.cpus, args.batch_size, args.resume)
    raw = pd.read_csv(args.out)
    manifest["latest_requested_cores"] = args.cpus
    manifest["timing_cores"] = sorted(int(core) for core in raw.cpu.unique())
    args.out.with_name(args.out.stem + "_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary(raw, cases, schedule, arms, args.out)


if __name__ == "__main__":
    main()
