"""SCIP cross-check of conditional SOC bounds and matched sign-pattern refit."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader, DictWriter
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import highspy
import numpy as np
import pandas as pd
import pyscipopt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "r5/conditional"))
import run_benchmark as bench
from cross_engine import next_scip
from refit import fixed_pattern
from run_soc_transfer import panel as boundary_panel
from scip_dual import ScipDualBackend


class MirroredScip(ScipDualBackend):
    """Keep a solver-free copy of the current model for refit clones."""

    def __init__(self):
        super().__init__()
        self.shadow = highspy.Highs()
        self.shadow.setOptionValue("output_flag", False)
        self.shadow.setOptionValue("threads", 1)

    def passModel(self, lp):
        if self.shadow.passModel(lp) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to initialize SCIP model mirror")
        return super().passModel(lp)

    def addRows(self, count, *rows):
        if self.shadow.addRows(count, *rows) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to mirror SCIP cut rows")
        status = super().addRows(count, *rows)
        assert self.shadow.getNumRow() == self.rows
        return status

    def addCols(self, count, *cols):
        if self.shadow.addCols(count, *cols) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to mirror SCIP columns")
        status = super().addCols(count, *cols)
        assert self.shadow.getNumCol() == len(self.variables)
        return status

    def changeColsIntegrality(self, count, columns, integrality):
        if self.shadow.changeColsIntegrality(count, columns, integrality) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to mirror SCIP integer columns")
        return super().changeColsIntegrality(count, columns, integrality)

    def changeColsBounds(self, count, columns, lower, upper):
        if self.shadow.changeColsBounds(count, columns, lower, upper) != highspy.HighsStatus.kOk:
            raise RuntimeError("Unable to mirror changed SCIP column bounds")
        self.original()
        for column, lo, hi in zip(columns, lower, upper, strict=True):
            variable = self.variables[int(column)]
            if lo > hi or lo < variable.getLbOriginal() - 1e-9 or hi > variable.getUbOriginal() + 1e-9:
                raise ValueError("The conditional solver expects a tightening of existing mode bounds.")
            self.model.chgVarLb(variable, float(lo))
            self.model.chgVarUb(variable, float(hi))
        return highspy.HighsStatus.kOk

    def getLp(self):
        lp = self.shadow.getLp()
        assert lp.num_row_ == self.getNumRow() and lp.num_col_ == self.getNumCol()
        return lp

    def getBasis(self):
        return SimpleNamespace(valid=False)


def match(job):
    sample, panel, case, repetition, budget, order = job
    external = panel == "fresh_cossmic4"
    initial = (int(case[0].rsplit("_", 1)[1]) / 100.
               * bench.chain.replay.CAPACITY if external else 100.)
    rows = []
    with (patch.object(bench.cfg.exact_benders, "highs_model", MirroredScip),
          patch.object(bench.cfg.exact_benders, "elapsed_run", next_scip),
          patch.object(bench.chain.replay, "INITIAL", initial)):
        for position, arm in enumerate(order, start=1):
            row = bench.measure(case, budget, arm, external)
            rows.append(dict(row, sample=sample, panel=panel, repeat=repetition,
                             order=position, initial_kwh=initial,
                             cpu=next(iter(os.sched_getaffinity(0)))))
    assert max(row["end_lower"] for row in rows) <= min(row["end_upper"] for row in rows) + 1e-4
    assert max(row["cutoff_lower"] for row in rows) <= min(row["cutoff_upper"] for row in rows) + 1e-4
    return rows


def setup(kernel_dir):
    bench.chain.coordinate.TRANSFORM = bench.chain.coordinate.load_transform(kernel_dir / "lib_coordinate.so")
    bench.chain.coordinate.common.SCAN = bench.chain.coordinate.common.load_library(kernel_dir / "lib_scan.so")
    bench.chain.CHAIN_KERNEL = bench.chain.load_chain(kernel_dir / "lib_chain.so")
    bench.KERNEL = bench.screening.load_kernel(kernel_dir / "conditional_soc.so")
    bench.REFITTER = fixed_pattern


def row_key(row):
    return (row["sample"], row["site"], row["origin"], int(row["paths"]),
            int(row["repeat"]), float(row["budget_s"]))


def job_key(job):
    sample, panel, case, repeat, budget, order = job
    return (sample, case[0], case[1], len(case[2]), repeat, budget)


def run(args):
    if args.panel == "stress":
        cases = bench.stress_cases()
        bench.check_identity(cases, "stress")
        assert len(cases) == 3
        manifest = pd.read_csv(bench.FROZEN / "stress_windows.csv")
    else:
        cases, manifest = boundary_panel()
        assert len(cases) == 72
    if args.smoke:
        cases = cases[:args.smoke]
        manifest = manifest.head(args.smoke)
    manifest.to_csv(args.out.with_name(args.out.stem + "_windows.csv"), index=False)
    schedule = ((1, .25), (1, 1.25), (1, 2.5))
    arms = (bench.FIXED, bench.REFIT_ONLY, bench.REFIT, bench.RECENTERED)
    jobs = bench.make_jobs(cases, schedule, arms)
    gathered = {}
    if args.resume and args.out.exists():
        with args.out.open() as stream:
            for row in DictReader(stream):
                if row.get("cpu") is not None:
                    gathered.setdefault(row_key(row), []).append(row)
    complete = [gathered[job_key(job)] for job in jobs
                if tuple(r["method"] for r in gathered.get(job_key(job), ())) == job[-1]]
    recovered = {row_key(rows[0]) for rows in complete}
    todo = [job for job in jobs if job_key(job) not in recovered]
    print(f"{args.panel}: {len(recovered)} recovered and {len(todo)} pending groups", flush=True)
    with args.out.open("w", newline="") as stream:
        writer = None
        for rows in complete:
            if writer is None:
                writer = DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
        for offset in range(0, len(todo), 12):
            with ProcessPoolExecutor(max_workers=len(args.cores), mp_context=get_context("fork"),
                                     initializer=bench.chain.replay.assign_core, initargs=(args.cores,)) as pool:
                for n, rows in enumerate(pool.map(match, todo[offset:offset+12]), offset+1):
                    if writer is None:
                        writer = DictWriter(stream, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
            print(f"{args.panel}: {n}/{len(todo)} new groups", flush=True)

    raw = pd.read_csv(args.out)
    group = raw.groupby(["sample", "site", "origin", "paths", "budget_s", "repeat"])
    hit = raw.elapsed_s.le(raw.budget_s) & ((raw.end_upper - raw.end_lower) <= (
        np.maximum(bench.cfg.ABS_TOL, bench.cfg.REL_TOL * raw.end_upper.abs()) + bench.cfg.NUM_TOL))
    assert hit.eq(raw.strict_certificate).all()
    assert raw.cpu.isin(args.cores).all()
    assert len(raw) == len(jobs) * len(arms)
    assert group.size().eq(len(arms)).all() and group.method.nunique().eq(len(arms)).all()
    cut_error = max(0., (group.cutoff_lower.max() - group.cutoff_upper.min()).max())
    end_error = max(0., (group.end_lower.max() - group.end_upper.min()).max())
    assert max(cut_error, end_error) < 1e-4
    record = dict(panel=args.panel, solver=f"SCIP via PySCIPOpt {pyscipopt.__version__}",
                  cores=args.cores, schedule=schedule, arms=arms, cases=len(cases), jobs=len(jobs),
                  kernel_sha=sha256((args.kernel_dir / "conditional_soc.so").read_bytes()).hexdigest(),
                  max_cutoff_inversion=float(cut_error), max_end_inversion=float(end_error),
                  lp_basis_transfer=False, recovered_groups=len(recovered))
    args.out.with_name(args.out.stem + "_manifest.json").write_text(json.dumps(record, indent=2)+"\n")
    bench.summarize(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("stress", "fresh"), required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cores", "--core", type=int, nargs="+", default=[0])
    parser.add_argument("--smoke", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(args.cores) != len(set(args.cores)) or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Use distinct available timing cores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    setup(args.kernel_dir)
    run(args)


if __name__ == "__main__":
    main()
