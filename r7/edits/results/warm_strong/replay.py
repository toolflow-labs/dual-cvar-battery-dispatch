"""Matched warm replay with the published cross-period storage controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from csv import DictWriter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "r5/rolling_conditional"))
import replay_conditional as existing

FIXED, REFIT, _, PROPOSED = existing.ARMS
MORALES = "explicit_morales_fixed_chain"
MORALES_REFIT = "explicit_morales_fixed_chain_refit"
ARMS = (FIXED, REFIT, MORALES, MORALES_REFIT, PROPOSED)
ORIGINAL_SOLVE = existing.solve


def solve(window, budget, *, arm, warm_plan, start):
    if arm not in (MORALES, MORALES_REFIT):
        return ORIGINAL_SOLVE(window, budget, arm=arm, warm_plan=warm_plan, start=start)
    settings = existing.factorial.settings
    counters = {}

    @contextmanager
    def strengthened_settings(_ignored, horizon, **options):
        with settings(existing.factorial.MORALES_FIXED, horizon, **options) as optimizer:
            yield optimizer
        counters["physical_cuts"] = optimizer.data["physical_cuts"]

    controller = FIXED if arm == MORALES else REFIT
    before = len(existing.DIAGNOSTICS)
    with patch.object(existing.factorial, "settings", strengthened_settings):
        result = ORIGINAL_SOLVE(window, budget, arm=controller, warm_plan=warm_plan, start=start)
    assert len(existing.DIAGNOSTICS) == before+1
    existing.DIAGNOSTICS[-1].update(arm=arm, **counters)
    return result


def measures(job):
    existing.DIAGNOSTICS.clear()
    with patch.object(existing.factorial, "solve", solve):
        rows = existing.rolling.episode_rows(job)
    for row, diagnostic in zip(rows, existing.DIAGNOSTICS, strict=True):
        assert row["arm"] == diagnostic["arm"]
        assert bool(row["offset"]) == diagnostic["warm_seed"]
        diagnostic.setdefault("physical_cuts", 0)
        row.update(diagnostic, core=next(iter(os.sched_getaffinity(0))))
    return rows


def run(args):
    if len(set(args.cores)) != len(args.cores) or not set(args.cores).issubset(os.sched_getaffinity(0)):
        raise ValueError("Select distinct available CPU cores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extension = existing.driver_setup(args.out.parent / "build")
    cases = existing.rolling.strips(("cossmic4",))
    assert len(cases) == 39 and all(case.site == "residential4" for case in cases)
    if args.smoke:
        cases = cases[:1]
    jobs = [(case, 800, .25, repeat, "matched", ARMS)
            for case in cases for repeat in range(1, args.repeats+1)]
    ordering = np.random.default_rng(20261206).permutation(len(jobs))
    began = perf_counter()
    with (ProcessPoolExecutor(max_workers=len(args.cores),
                              initializer=existing.rolling.replay.assign_core, initargs=(args.cores,)) as pool,
          args.out.open("x", newline="", encoding="utf-8") as stream):
        writer = None
        for completed, rows in enumerate(pool.map(measures, [jobs[i] for i in ordering]), 1):
            if writer is None:
                writer = DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            if completed % 6 == 0 or completed == len(jobs):
                print(f"{completed}/{len(jobs)} episodes", flush=True)

    raw = pd.read_csv(args.out)
    keys = ["episode", "offset", "origin", "repeat"]
    group = raw.groupby(keys)
    assert len(raw) == len(jobs)*6*len(ARMS)
    assert group.arm.nunique().eq(len(ARMS)).all()
    assert group.path_sha256.nunique().eq(1).all() and group.state_before.nunique().eq(1).all()
    assert group.fallback_upper.nunique().eq(1).all()
    assert raw.core.isin(args.cores).all()
    assert (group.end_lower.max() <= group.end_upper.min()+1e-4).all()
    tol = np.maximum(.002, 1e-4*raw.end_upper.abs())+3e-6
    assert (raw.elapsed_s.le(raw.budget_s) & (raw.end_upper-raw.end_lower).le(tol)).eq(raw.certified).all()
    metadata = dict(
        raw_rows=len(raw), episodes=len(jobs), original_episodes=len(cases), arms=ARMS,
        budget_s=.25, repeats=args.repeats, cores=args.cores,
        warm_seed="fixed-chain published plan shifted and energy-feasibility repaired, current risk supports",
        engine=existing.factorial.highspy.Highs().version(), numpy=np.__version__, pandas=pd.__version__,
        driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        conditional_kernel_sha256=sha256(extension.read_bytes()).hexdigest(),
        cpu_model=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                       if line.startswith("model name")), elapsed_wall_s=perf_counter() - began,
    )
    args.out.with_name(args.out.stem+"_manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
