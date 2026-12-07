"""Refresh the 19 frozen UMass 800-path comparisons with the current exact solver.

Run from the root of the extracted R7 reproducibility package, with this script
at experiments/public/reduction/run_matched.py. The archived representatives and
reduced compact solver are reused. Every arm's last timely incumbent is scored
and checked on the full unweighted set of 800 paths.
"""
from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import highspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "r2/experiments/approx"), str(ROOT / "r5/conditional")]
import direct_cutoff as archived
import retention_check as retention
import run_benchmark as current
from refit import fixed_pattern

KEY = ["panel", "site", "origin"]
EXACT = (current.BASE, current.FIXED, current.REFIT_ONLY, current.RECENTERED)
REDUCED = (*archived.REDUCTIONS, *((method, 80) for method in retention.IPDSR_METHODS))
ARMS = EXACT + REDUCED
STUDY = ((.25, 1), (.25, 2), (1.25, 1))
METHODS = {method: label for method, label in zip(EXACT, ("compact", "fixed_chain", "generic_refit", "proposed"))}


def variant(arm):
    if isinstance(arm, tuple):
        method, count = arm
        return f"{method}_k{count}"
    return METHODS.get(arm, f"{arm}_k40")


def exact_timed(panel, case, budget, arm):
    row = current.measure(case, budget, arm, False)
    assert row["panel"] == panel, (panel, row["panel"])
    common = {key: row[key] for key in archived.reduction.replay.COLUMNS}
    return dict(common, representatives=len(case[2]), rounds=0, mip_rounds=0,
                mip_optimal=0, selection_s=0., recheck_attempts=0, trace="[]",
                chain_attempts=row["chain_attempts"], chain_stops=row["chain_stopped"])


def measure(panel, case, budget, arm):
    if arm in EXACT:
        with (patch.object(archived, "CONTROL", current.BASE),
              patch.object(archived, "ADAPTIVE", arm),
              patch.object(archived, "compare_exact", exact_timed)):
            return archived.compare_one(panel, case, budget, arm)
    if isinstance(arm, tuple):
        method, count = arm
        select = partial(retention.with_representative_count, representative_count=count)
        with patch.object(archived.reduction, "score_reduction", select):
            return archived.compare_one(panel, case, budget, method)
    return archived.compare_one(panel, case, budget, arm)


def fixture():
    cases = [(panel, case) for panel, case in archived.reduction.cases("primary") if len(case[2]) == 800]
    assert len(cases) == 19
    historical = pd.read_csv(ROOT / "r2/experiments/approx/direct_cutoff.csv")
    selected = historical.loc[(historical.cohort == "primary") & (historical.paths == 800)]
    assert sorted((panel, case[0], case[1]) for panel, case in cases) == sorted(
        selected[KEY].drop_duplicates().itertuples(index=False, name=None))
    idle = selected.groupby(KEY).idle_score.first()
    for panel, case in cases:
        window = archived.Window.make(case[2], case[3], archived.reduction.replay.INITIAL,
                                      archived.reduction.replay.CAPACITY, case[-1])
        np.testing.assert_allclose(archived.REFERENCE_SCORE(window, window.idle()),
                                   idle.loc[(panel, case[0], case[1])], atol=8e-8, rtol=2e-13)
    return cases


def run_group(job):
    panel, case, budget, repeat, order = job
    rows = []
    for index, arm in enumerate(order):
        row = measure(panel, case, budget, arm)
        row.update(variant=variant(arm), repeat=repeat, order=index+1,
                   cpu=next(iter(os.sched_getaffinity(0))))
        rows.append(row)
    assert max(row["cutoff_lower"] for row in rows) <= min(row["cutoff_upper"] for row in rows) + 1e-4
    return rows


def summarize(raw, output):
    rows = []
    brackets = []
    for key, cases in raw.groupby(KEY):
        wide = cases.loc[(cases.budget_s == 1.25) & cases.variant.isin(METHODS.values())]
        low = wide.cutoff_lower.max()
        high = wide.cutoff_upper.min()
        assert 0. < low <= high + 1e-4
        assert wide.strict_certificate.any(), key
        brackets.append(dict(zip(KEY, key), reference_lower=low, reference_upper=high))
    bounds = pd.DataFrame(brackets).set_index(KEY)
    bounds.to_csv(output / "original_objective_brackets.csv")
    for (budget, repeat), cases in raw.groupby(["budget_s", "repeat"]):
        scores = cases.pivot(index=KEY, columns="variant", values="cutoff_upper")
        baseline = scores["proposed"]
        for arm, sample in cases.groupby("variant"):
            delta = scores[arm] - baseline
            objective = scores[arm]
            low = (objective - bounds.reference_upper).clip(lower=0.) / bounds.reference_upper * 100.
            high = (objective - bounds.reference_lower).clip(lower=0.) / bounds.reference_lower * 100.
            rows.append(dict(budget_s=budget, repeat=repeat, method=arm, cases=len(sample),
                             certified=int(sample.strict_certificate.sum()),
                             improved_over_idle=int(sample.better_than_idle.sum()),
                             median_vs_proposed_percent=100.*(delta / baseline.abs().clip(lower=1e-8)).median(),
                             p90_vs_proposed_percent=100.*(delta / baseline.abs().clip(lower=1e-8)).quantile(.90),
                             higher_than_proposed=int((delta > 2e-5).sum()),
                             lower_than_proposed=int((delta < -2e-5).sum()),
                             median_regret_lower_percent=low.median(), median_regret_upper_percent=high.median(),
                             median_selection_s=sample.selection_s.median(),
                             median_usable_plan_s=sample.release_s.median(),
                             median_solver_return_s=sample.elapsed_s.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "matched_summary.csv", index=False)
    return summary


def setup(build):
    build.mkdir(parents=True)
    sources = {
        "scan": "next_round/kernel/path_scan.cpp",
        "transform": "next_round/reviewer/coords/support_rows.cpp",
        "chain": "next_round/reviewer/method/soc_relaxation_adaptive.cpp",
        "conditional_soc": "r5/conditional/conditional_soc.cpp",
    }
    libraries = {name: (build / f"{name}.so").resolve() for name in sources}
    for name, path in sources.items():
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        str(ROOT / path), "-o", str(libraries[name])], check=True)
    assert archived.chain is current.chain
    archived.chain.coordinate.TRANSFORM = archived.chain.coordinate.load_transform(libraries["transform"])
    archived.chain.coordinate.common.SCAN = archived.chain.coordinate.common.load_library(libraries["scan"])
    archived.chain.CHAIN_KERNEL = archived.chain.load_chain(libraries["chain"])
    current.KERNEL = current.screening.load_kernel(libraries["conditional_soc"])
    current.REFITTER = fixed_pattern
    return {name: sha256((ROOT/path).read_bytes()).hexdigest() for name, path in sources.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cores", required=True, type=int, nargs="+")
    parser.add_argument("--smoke-windows", type=int, choices=range(1, 20),
                        help="Only time this many windows after verifying the full 19-window input ledger.")
    args = parser.parse_args()
    if len(args.cores) != len(set(args.cores)) or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Use distinct logical cores from the current affinity set")
    if highspy.Highs().version() != "1.16.1":
        parser.error("This timing comparison uses HiGHS 1.16.1")
    kernels = setup(args.out / "build")
    cases = fixture()
    if args.smoke_windows is not None:
        cases = cases[:args.smoke_windows]
    fixtures = []
    jobs = []
    for index, (panel, case) in enumerate(cases):
        fixtures.append(dict(panel=panel, site=case[0], origin=case[1], paths=len(case[2]),
                             horizon=case[2].shape[1], soft_import_reference=case[-1],
                             path_sha256=sha256(np.ascontiguousarray(case[2]).tobytes()).hexdigest(),
                             target_sha256=sha256(np.ascontiguousarray(case[3], dtype="datetime64[ns]").tobytes()).hexdigest()))
        for schedule, (budget, repeat) in enumerate(STUDY):
            shift = (index + schedule) % len(ARMS)
            order = ARMS[shift:] + ARMS[:shift]
            jobs.append((panel, case, budget, repeat, order if repeat == 1 else order[::-1]))
    pd.DataFrame(fixtures).to_csv(args.out / "fixtures.csv", index=False)
    manifest = dict(highs=highspy.Highs().version(), cpu=archived.cpu_description(), python=sys.version,
                    numpy=np.__version__, pandas=pd.__version__, cores=args.cores, threads=1,
                    selector_relative_tolerance=archived.SELECTOR_TOLERANCE,
                    rows=len(jobs)*len(ARMS), n_windows=len(fixtures), studies=STUDY,
                    arms=list(map(variant, ARMS)), native_source_sha256=kernels)
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    order = np.random.default_rng(archived.SEED).permutation(len(jobs))
    outfile = args.out / "matched.csv"
    archived.write_jobs(outfile, [jobs[index] for index in order], run_group, args.cores)
    data = pd.read_csv(outfile)
    assert len(data) == manifest["rows"]
    assert not data.duplicated(KEY+["budget_s", "repeat", "variant"]).any()
    assert data.groupby(KEY+["budget_s","repeat"]).variant.nunique().eq(len(ARMS)).all()
    print(summarize(data, args.out).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
