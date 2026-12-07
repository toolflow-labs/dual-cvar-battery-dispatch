"""Isolate end-to-end wall-deadline handling in the frozen R2 extensive MILPs."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import highspy
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "r2/experiments/ablation"))
import run_ablation as ablation

REVIEW = ROOT / "next_round/reviewer"
sys.path.insert(0, str(REVIEW / "extensive"))
import model as extensive_model

CASE_KEYS = ("site", "origin", "paths", "path_digest", "time_digest")
MODES = ("stock", "wall_interrupt", "fresh_mip")


class PhaseLog:
    """Keep standard solver settings and optionally request a wall-clock stop via callbacks."""

    def __init__(self, mode, original, integral_first):
        self.mode = mode
        self.integral_first = integral_first
        self.original = original
        self.rows = []

    def __call__(self, solver, start, budget):
        planned = perf_counter() - start
        prior = solver.getRunTime()
        is_mip = self.integral_first or bool(self.rows)
        prior_for_limit = prior
        copied_start = False
        if self.mode == "fresh_mip" and is_mip and self.rows:
            # Rebuild the same promoted model on a phase-local HiGHS clock.
            # The previous LP's basis is not transferred.
            fresh = extensive_model.highs_model()
            assert fresh.passModel(solver.getLp()) == highspy.HighsStatus.kOk
            existing_start = solver.getSolution()
            if existing_start.value_valid:
                values = np.asarray(existing_start.col_value)
                indices = np.arange(len(values), dtype=np.int32)
                copied_start = fresh.setSolution(len(indices), indices, values) == highspy.HighsStatus.kOk
            for name in ("cbMipImprovingSolution", "cbMipInterrupt"):
                old_event, fresh_event = getattr(solver, name), getattr(fresh, name)
                for callback in old_event.callbacks:
                    fresh_event.subscribe(callback, old_event.user_callback_data.get(callback))
            solver = fresh
            prior_for_limit = solver.getRunTime()
        times = {"last": None, "first_request": None, "calls": 0}

        def interrupt_on_deadline(event):
            wall = perf_counter() - start
            times["calls"] += 1
            times["last"] = wall
            if wall >= budget:
                if times["first_request"] is None:
                    times["first_request"] = wall
                event.interrupt()

        if self.mode == "wall_interrupt" and is_mip:
            solver.cbMipInterrupt += interrupt_on_deadline
        try:
            values, info, spent, status = self.original(solver, start, budget)
        finally:
            if self.mode == "wall_interrupt" and is_mip:
                solver.cbMipInterrupt -= interrupt_on_deadline
        self.rows.append({
            "phase": len(self.rows) + 1,
            "problem": "MIP" if is_mip else "LP",
            "phase_start_wall_s": planned,
            "wall_remaining_s": budget - planned,
            "prior_solver_timer_s": prior,
            "solver_timer_before_s": prior_for_limit,
            "copied_mip_start": copied_start,
            "solver_timer_after_s": solver.getRunTime(),
            "time_limit_option_s": solver.getOptionValue("time_limit")[1],
            "solver_call_wall_s": spent,
            "phase_return_wall_s": perf_counter() - start,
            "phase_status": status,
            "phase_solution_returned": values is not None,
            "mip_callback_count": times["calls"],
            "last_mip_callback_wall_s": times["last"],
            "first_interrupt_request_wall_s": times["first_request"],
        })
        return values, info, spent, status


def fields_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--library", type=Path, required=True, help="Use the R2-compiled shared scan kernel")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--method", choices=("lp_first", "integral"), default="lp_first")
    cli.add_argument("--budget", type=float, default=5.)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = cli.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        cli.error("timing core unavailable")
    os.sched_setaffinity(0, {args.cpu})
    coord = ablation.chain.coordinate
    ablation.extensive.SCAN = coord.common.load_library(args.library)
    conditions, _ = coord.common.evaluation_set()
    cases = coord.previous_hard_cases(conditions)
    case_ledger = ablation.case_manifest(cases)
    old_case_ledger = pd.read_csv(ROOT / "r2/experiments/ablation/stress_windows.csv")
    pd.testing.assert_frame_equal(
        case_ledger[list(CASE_KEYS)].sort_values(list(CASE_KEYS)).reset_index(drop=True),
        old_case_ledger[list(CASE_KEYS)].sort_values(list(CASE_KEYS)).reset_index(drop=True),
    )
    print("Frozen stress fixtures verified, including path and timestamp digests.", flush=True)
    arm = ablation.extensive.ADAPT if args.method == "lp_first" else ablation.extensive.STRONG
    archives = pd.read_csv(ROOT / "r2/experiments/ablation/stress.csv")
    archives = archives[(archives.method == arm) & (archives.budget_s == args.budget)]
    args.out.mkdir(parents=True, exist_ok=True)
    cpu_model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    (args.out / f"{args.method}_environment.json").write_text(pd.Series({
        "cpu_model": cpu_model, "affinity_cpu": args.cpu, "budget_s": args.budget,
        "python": platform.python_version(), "highs": highspy.Highs().version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "pandas": pd.__version__, "platform": platform.platform(),
        "scan_sha256": fields_sha256(args.library),
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    }).to_json(indent=2) + "\n")

    outcomes, phases = [], []
    original = extensive_model.elapsed_run
    for index, (sample, panel, case) in enumerate(cases):
        modes = tuple(args.modes)
        offset = index % len(modes)
        mode_order = modes[offset:] + modes[:offset]
        for position, mode in enumerate(mode_order, start=1):
            phase = PhaseLog(mode, original, args.method == "integral")
            with patch.object(extensive_model, "elapsed_run", phase):
                res = ablation.extensive.evaluate_native(
                    case, args.budget, arm, sample, panel, repeat=1, order=position, backend="highs")
            previous, = archives[(archives.site == res["site"]) & (archives.origin == res["origin"])].to_dict("records")
            res.update(datetime_pair=res["origin"], mode=mode, cpu=args.cpu,
                       archive_wall_s=previous["elapsed_s"], archive_cutoff_upper=previous["cutoff_upper"],
                       archive_cutoff_lower=previous["cutoff_lower"],
                       archive_certified=previous["strict_certificate"])
            outcomes.append(res)
            phases.extend(dict(row, site=res["site"], origin=res["origin"], budget_s=args.budget, mode=mode)
                          for row in phase.rows)
            print(f'{res["origin"]} {mode}: {res["elapsed_s"]:.4f} s, {res["status"]}, '
                  f'strict={res["strict_certificate"]}, cutoff={res["cutoff_lower"]:.4f}/{res["cutoff_upper"]:.4f}',
                  flush=True)
            pd.DataFrame(outcomes).to_csv(args.out / f"{args.method}_outcomes.csv", index=False)
            pd.DataFrame(phases).to_csv(args.out / f"{args.method}_phases.csv", index=False)

    results = pd.DataFrame(outcomes)
    for _, pair in results.groupby("origin"):
        assert max(pair.end_lower) <= min(pair.end_upper) + 1e-4
        assert max(pair.cutoff_lower) <= min(pair.cutoff_upper) + 1e-4
        assert (pair.release_s <= args.budget).all()
        assert (pair.strict_certificate <= pair.finished_by_cutoff).all()
    print(results.groupby("mode")["elapsed_s"].median().to_string(), flush=True)


if __name__ == "__main__":
    main()
