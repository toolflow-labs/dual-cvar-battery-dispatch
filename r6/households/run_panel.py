"""Run matched certification jobs for the untouched R6 residence panel."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
from hashlib import sha256
import json
from pathlib import Path
import os
import platform
import sys

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("r5/conditional", "next_round/reviewer/literature")]
import run_benchmark as bench
import run_morales_chain
from refit import fixed_pattern


ARMS = (bench.BASE, bench.FIXED, bench.REFIT_ONLY, bench.RECENTERED, bench.MORALES_FIXED)
SCHEDULE = ((1, .125), (1, .25), (2, .25), (1, 1.25))


def fingerprint(matrix):
    return sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()


def load_cases(directory):
    manifest = pd.read_csv(directory / "windows.csv", dtype={"site": str, "origin": str})
    cases = []
    for (site, count), group in manifest.groupby(["site", "paths"], sort=True):
        with np.load(directory / f"{site}_{count}.npz", allow_pickle=False) as payload:
            times = payload["target"].astype("datetime64[ns]")
            values = payload["panel"]
            assert len(times) == len(group) and values.shape == (len(group), int(count), 48)
            for i, row in enumerate(group.itertuples(index=False)):
                assert str(payload["origins"][i]) == row.origin
                assert fingerprint(values[i]) == row.path_digest and fingerprint(times[i]) == row.time_digest
                assert float(payload["limit"][i]) == row.import_reference
                case = (site, row.origin, values[i], times[i], row.import_reference)
                cases.append((row.sample, row.panel, case))
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    assert len(set(c[2][0] for c in cases)) == len(provenance["selected_households"])
    assert len(cases) == len(provenance["selected_households"]) * provenance["dates_per_household"] * 2 * 2
    return cases


def benchmark_group(job):
    sample, panel, case, repeat, budget, order = job
    rows = []
    for i, arm in enumerate(order, start=1):
        r = bench.measure(case, budget, arm, external=True)
        r.update(sample=sample, panel=panel, repeat=repeat, order=i,
                 cpu=next(iter(os.sched_getaffinity(0))))
        rows.append(r)
    for phase in ("end", "cutoff"):
        assert max(row[f"{phase}_lower"] for row in rows) <= min(row[f"{phase}_upper"] for row in rows) + 1e-4
    return rows


def setup(directory):
    coordinate = bench.chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(directory / "lib_coordinate.so")
    coordinate.common.SCAN = coordinate.common.load_library(directory / "lib_scan.so")
    bench.chain.CHAIN_KERNEL = bench.chain.load_chain(directory / "lib_chain.so")
    bench.KERNEL = bench.screening.load_kernel(directory / "conditional_soc.so")
    bench.REFITTER = fixed_pattern
    bench.STRENGTHENER = run_morales_chain
    run_morales_chain.configure_selector(directory / "lib_morales.so")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not set(args.cores).issubset(os.sched_getaffinity(0)) or len(set(args.cores)) != len(args.cores):
        parser.error("Choose distinct available cores")
    cases = load_cases(args.input)
    if args.smoke:
        cases = cases[:2]
    setup(args.kernel_dir)
    jobs = bench.make_jobs(cases, SCHEDULE, ARMS)
    manifest = dict(python=platform.python_version(), numpy=np.__version__,
                    highs=bench.screening.highspy.Highs().version(), cores=args.cores,
                    cases=len(cases), arms=ARMS, schedule=SCHEDULE,
                    groups=len(jobs), runs=len(jobs) * len(ARMS),
                    frozen_manifest_sha256=sha256((args.input / "windows.csv").read_bytes()).hexdigest(),
                    native_digests={p.name: sha256(p.read_bytes()).hexdigest()
                                    for p in args.kernel_dir.glob("*.so")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_name(args.out.stem + "_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (ProcessPoolExecutor(max_workers=len(args.cores), initializer=bench.chain.replay.assign_core,
                              initargs=(args.cores,)) as pool,
          args.out.open("x", newline="", encoding="utf-8") as handle):
        writer = None
        for start in range(0, len(jobs), 40):
            for rows in pool.map(benchmark_group, jobs[start:start + 40]):
                if writer is None:
                    writer = DictWriter(handle, fieldnames=tuple(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                handle.flush()
            print(f"{min(start + 40, len(jobs))}/{len(jobs)} matched groups", flush=True)


if __name__ == "__main__":
    main()
