#!/usr/bin/env python3
"""Matched early-activation study with unchanged R5 objective oracles."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from csv import DictWriter
from hashlib import sha256
import inspect
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from textwrap import dedent
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd
from pyscipopt import SCIP_PARAMSETTING

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "r5/backend"))
import run_conditional_scip as backend

bench = backend.bench
FIXED = bench.FIXED
REFIT_LATE = bench.REFIT_ONLY
R5_COND = bench.RECENTERED
REFIT_EARLY = "early_generic_refit"
COND_EARLY = "early_conditioned_refit"
ARMS = (FIXED, REFIT_LATE, R5_COND, REFIT_EARLY, COND_EARLY)
PREVIEW_CHAIN = "deadline_preview_usual_chain"
PREVIEW_CONDITION = "deadline_preview_conditioned_bound"
PREVIEW_ARMS = (FIXED, R5_COND, PREVIEW_CHAIN, PREVIEW_CONDITION)
DIAGNOSTICS = (
    "first_valid_lp", "first_mode_defect", "first_mode_defect_gap_multiple",
    "first_early_eligible", "promotion_hook_time", "early_fire_time",
    "early_effective_call", "early_hook_wall", "early_upper_gain",
    "early_lower_gain", "early_fixed_modes", "early_closed",
    "preview_cond_attempts", "preview_visible_lower",
)
R5_DIAGNOSTICS = bench.DIAGNOSTICS


def replace_once(source, marker, patched):
    if source.count(marker) != 1:
        raise RuntimeError(f"Frozen driver no longer matches the instrumentation anchor: {marker!r}")
    return source.replace(marker, patched)


def instrument(early, preview="none"):
    """R5 dispatch, with one optional pre-separation activation opportunity."""
    original = bench.cfg.BatterySolver.__call__
    source = dedent(inspect.getsource(original))
    start = "        start = perf_counter()"
    source = replace_once(source, start, start + r"""
    self.benchmark_start = start
    for field in TIMESTAMP_DIAGNOSTICS:
        self.data[field] = float("inf")
    self.data["preview_visible_lower"] = -np.inf
""".rstrip())
    stage_pool = "margins = PrefixStagePool(window, lp)"
    source = replace_once(source, stage_pool,
                          'margins = getattr(self, "stage_pool", PrefixStagePool)(window, lp)')
    separation = "        added = risk.separate(solver, values)"
    early_gate = r"""        if not len(promoted) and status == "Optimal" and np.isfinite(lower):
            elapsed = perf_counter() - start
            if not np.isfinite(self.data["first_valid_lp"]):
                self.data["first_valid_lp"] = elapsed
            points_early = values[:5 * window.h].reshape(window.h, 5)
            defect_early = points_early[:, 1] - np.maximum(
                ETA * points_early[:, 0], points_early[:, 0] / ETA)
            modes_early = 5 * np.flatnonzero((defect_early > 3e-7) & window.mode) + 4
            if len(modes_early):
                multiple = (upper - lower) / threshold
                if not np.isfinite(self.data["first_mode_defect"]):
                    self.data["first_mode_defect"] = elapsed
                    self.data["first_mode_defect_gap_multiple"] = multiple
                if calls >= 4 and multiple <= 12. and budget - elapsed >= .035:
                    if not np.isfinite(self.data["first_early_eligible"]):
                        self.data["first_early_eligible"] = elapsed
                    if (early and not self.data["conditional_attempts"] and not self.data["refit_attempts"]
                            and not np.isfinite(self.data["early_fire_time"])):
                        self.budget = budget
                        self.data["early_fire_time"] = elapsed
                        old_upper, old_lower = upper, lower
                        beginning = perf_counter()
                        available, lower, best, upper = conditional_update(
                            self, window, solver, values, modes_early, lower, best, upper, started=start)
                        fixed = len(modes_early) - len(available)
                        self.data["early_hook_wall"] = perf_counter() - beginning
                        self.data["early_effective_call"] = bool(
                            self.data["conditional_attempts"] or self.data["refit_attempts"])
                        self.data["early_upper_gain"] = max(0., old_upper - upper)
                        self.data["early_lower_gain"] = max(0., lower - old_lower)
                        self.data["early_fixed_modes"] = fixed
                        threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                        if upper - lower <= threshold:
                            self.data["conditional_stopped"] += 1
                            self.data["early_closed"] += 1
                            break
                        if fixed:
                            # Resolve the now-tightened LP before using trial modes.
                            continue
"""
    preview_gate = r"""            if (preview != "none" and len(modes_early) and calls >= 4 and
                    (upper - lower) <= 12. * threshold and
                    elapsed >= max(.60 * budget, budget - .100) and budget - elapsed >= .015 and
                    not np.isfinite(self.data["early_fire_time"]) and
                    not self.data["conditional_attempts"] and not self.data["refit_attempts"]):
                self.budget = budget
                self.data["early_fire_time"] = elapsed
                first_upper, first_lower = upper, lower
                beginning = perf_counter()
                fixed = 0
                if preview == "usual_chain":
                    before = self.data["chain_attempts"]
                    lower, best, upper = chain_certificate(values)
                    effective = self.data["chain_attempts"] > before
                else:
                    # Translation: retain the R5 polish opportunity for its
                    # original mature snapshot, while tightening the bound now.
                    had_recovery, had_refit = self.recover_conditional, self.refit_conditional
                    self.recover_conditional = self.refit_conditional = False
                    try:
                        still_open, lower, best, upper = conditional_update(
                            self, window, solver, values, modes_early, lower, best, upper, started=start)
                    finally:
                        self.recover_conditional, self.refit_conditional = had_recovery, had_refit
                    self.data["preview_cond_attempts"] = self.data["conditional_attempts"]
                    effective = self.data["preview_cond_attempts"] > 0
                    fixed = len(modes_early) - len(still_open)
                self.data["early_hook_wall"] = perf_counter() - beginning
                if perf_counter() - start <= budget:
                    self.data["preview_visible_lower"] = lower
                self.data["early_effective_call"] = effective
                self.data["early_upper_gain"] = max(0., first_upper - upper)
                self.data["early_lower_gain"] = max(0., lower - first_lower)
                self.data["early_fixed_modes"] = fixed
                threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
                if upper - lower <= threshold:
                    self.data["conditional_stopped"] += 1
                    self.data["early_closed"] += 1
                    break
                if fixed:
                    continue
"""
    source = replace_once(source, separation, early_gate + preview_gate + separation)
    promotion = '        solver.setOptionValue("presolve", "on")\n        solver.setOptionValue("solver", "choose")'
    frozen_hook = r"""        if not np.isfinite(self.data["promotion_hook_time"]):
            self.data["promotion_hook_time"] = perf_counter() - start
        if ((getattr(self, "conditional_kernel", None) is not None or getattr(self, "refit_conditional", False))
                and not len(promoted) and self.data["conditional_attempts"] == self.data["preview_cond_attempts"]
                and not self.data["refit_attempts"]
                and budget-(perf_counter()-start) > .008):
            self.budget = budget
            modes, lower, best, upper = conditional_update(
                self, window, solver, values, modes, lower, best, upper, started=start)
            threshold = max(ABS_TOL, REL_TOL * abs(upper)) + NUM_TOL
            if upper - lower <= threshold:
                self.data["conditional_stopped"] += 1
                break
            if not len(modes):
                continue
"""
    source = replace_once(source, promotion, frozen_hook + promotion)
    timestamps = DIAGNOSTICS[:6]
    namespace = dict(original.__globals__, conditional_update=bench.screening.update,
                     early=early, preview=preview, TIMESTAMP_DIAGNOSTICS=timestamps)
    exec(compile(source, "<R6 early conditional driver>", "exec"), namespace)
    return namespace["__call__"]


LATE_DRIVER = instrument(early=False)
EARLY_DRIVER = instrument(early=True)
PREVIEW_DRIVERS = {
    PREVIEW_CHAIN: instrument(early=False, preview="usual_chain"),
    PREVIEW_CONDITION: instrument(early=False, preview="conditioned_bound"),
}


class LPWithoutPresolve(backend.MirroredScip):
    """Sensitivity arm: skip repeated LP presolve, restore normal MIP settings."""

    def __init__(self):
        super().__init__()
        self.model.setPresolve(SCIP_PARAMSETTING.OFF)

    def changeColsIntegrality(self, count, columns, integrality):
        if count and not self.promoted:
            self.original()
            self.model.setPresolve(SCIP_PARAMSETTING.DEFAULT)
        return super().changeColsIntegrality(count, columns, integrality)


def match(job):
    sample, panel, case, repeat, budget, order, engine = job
    external = panel == "fresh_cossmic4"
    initial = (int(case[0].rsplit("_", 1)[1]) / 100. * bench.chain.replay.CAPACITY
               if external else 100.)
    rows = []
    with ExitStack() as scope:
        if engine in ("scip", "scip_no_lp_presolve"):
            factory = backend.MirroredScip if engine == "scip" else LPWithoutPresolve
            scope.enter_context(patch.object(bench.cfg.exact_benders, "highs_model", factory))
            scope.enter_context(patch.object(bench.cfg.exact_benders, "elapsed_run", backend.next_scip))
        scope.enter_context(patch.object(bench.chain.replay, "INITIAL", initial))
        scope.enter_context(patch.object(bench, "DIAGNOSTICS", R5_DIAGNOSTICS + DIAGNOSTICS))
        for position, arm in enumerate(order, start=1):
            earlier = arm in (REFIT_EARLY, COND_EARLY)
            driver = PREVIEW_DRIVERS.get(arm, EARLY_DRIVER if earlier else LATE_DRIVER)
            r5_arm = {REFIT_EARLY: bench.REFIT_ONLY, COND_EARLY: bench.RECENTERED,
                      PREVIEW_CHAIN: bench.RECENTERED, PREVIEW_CONDITION: bench.RECENTERED}.get(arm, arm)
            with patch.object(bench, "INSTRUMENTED", driver):
                row = bench.measure(case, budget, r5_arm, external)
            row["cutoff_lower"] = max(row["cutoff_lower"], row["preview_visible_lower"])
            row.update(method=arm, sample=sample, panel=panel, repeat=repeat, order=position,
                       initial_kwh=initial, engine=engine, cpu=next(iter(os.sched_getaffinity(0))))
            rows.append(row)
    for clock in ("end", "cutoff"):
        assert max(row[f"{clock}_lower"] for row in rows) <= min(row[f"{clock}_upper"] for row in rows) + 1e-4
    return rows


def frozen_panel(name):
    if name == "stress":
        cases = bench.stress_cases()
        bench.check_identity(cases, "stress")
        return cases, pd.read_csv(bench.FROZEN / "stress_windows.csv")
    if name == "fresh_preview":
        from run_soc_transfer import SOURCES

        cases, recorded = [], []
        for path in SOURCES:
            site = path.stem.rsplit("_", 1)[0]
            with np.load(path) as arrays:
                dates = arrays["origins"]
                old = np.linspace(0, len(dates) - 1, 12, dtype=int)
                unused = np.setdiff1d(np.arange(len(dates)), old)
                picks = unused[np.linspace(0, len(unused) - 1, 5, dtype=int)]
                for index in picks:
                    for state in (15, 85):
                        tag = f"{site}_soc_{state}"
                        paths, times = arrays["panel"][index], arrays["target"][index]
                        limit = float(arrays["limit"][index])
                        cases.append((tag, "fresh_cossmic4", (tag, str(dates[index]), paths, times, limit)))
                        recorded.append(dict(sample=tag, origin=str(dates[index]), ordinal=int(index),
                                             pilot_overlap=False, initial_soc=state / 100.,
                                             path_digest=sha256(np.ascontiguousarray(paths).tobytes()).hexdigest(),
                                             time_digest=sha256(np.ascontiguousarray(times).tobytes()).hexdigest()))
        return cases, pd.DataFrame(recorded)
    cases, windows = backend.boundary_panel()
    if name == "smoke":
        # Two opposite initial states of the first chronological case per site.
        selection = [24 * home + index for home in range(3) for index in (0, 1)]
        return [cases[i] for i in selection], windows.iloc[selection]
    return cases, windows


def analyze(raw):
    outcomes = []
    for (engine, budget, repeat), group in raw.groupby(["engine", "budget_s", "repeat"]):
        matched = group.pivot(index=["sample", "site", "origin"], columns="method",
                              values=["strict_certificate", "elapsed_s", "cutoff_upper", "cutoff_lower"])
        fixed_hits = matched.strict_certificate[FIXED].astype(bool)
        fixed_upper = matched.cutoff_upper[FIXED].astype(float)
        r5_hits = matched.strict_certificate[R5_COND].astype(bool)
        for arm, part in group.groupby("method"):
            took = matched.strict_certificate[arm].astype(bool)
            shared_cert = took & fixed_hits
            paired = (matched.elapsed_s[arm][shared_cert] / matched.elapsed_s[FIXED][shared_cert]).astype(float)
            current_gap = ((part.cutoff_upper - part.cutoff_lower) / part.cutoff_upper.abs().clip(lower=1.) * 100.)
            eligible, defect, active = (np.isfinite(part[key]) for key in
                                        ("first_early_eligible", "first_mode_defect", "early_fire_time"))
            elapsed = part.elapsed_s * 1000.
            outcomes.append(dict(
                engine=engine, budget_s=budget, repeat=repeat, arm=arm, issued=len(took),
                hits=int(took.sum()), gained=int((took & ~fixed_hits).sum()), lost=int((~took & fixed_hits).sum()),
                gained_vs_r5=int((took & ~r5_hits).sum()), lost_vs_r5=int((~took & r5_hits).sum()),
                paired_time_ratio=paired.median(), p50_ms=elapsed.median(), p90_ms=elapsed.quantile(.9),
                median_cutoff_gap_pct=current_gap[np.isfinite(current_gap)].median(),
                cutoff_upper_improved=int((matched.cutoff_upper[arm].astype(float) < fixed_upper - 1e-7).sum()),
                saw_defect=int(defect.sum()), defect_ms_median=part.loc[defect, "first_mode_defect"].median() * 1000.,
                first_promotion_before_deadline=int(part.promotion_hook_time.lt(budget).sum()),
                earlier_eligible=int(eligible.sum()), early_fires=int(active.sum()),
                active_ms_median=part.loc[active, "early_fire_time"].median() * 1000.,
                early_fixed_modes=int(part.early_fixed_modes.sum()), early_closed=int(part.early_closed.sum()),
                cond_attempts=int(part.conditional_attempts.sum()), refit_attempts=int(part.refit_attempts.sum()),
                modes_fixed=int(part.mode_fixed.sum()),
            ))
    return pd.DataFrame(outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("stress", "fresh", "smoke", "fresh_preview"), required=True)
    parser.add_argument("--study", choices=("early", "preview"), default="early")
    parser.add_argument("--engine", choices=("scip", "highs", "scip_no_lp_presolve"), nargs="+",
                        default=["scip", "highs"])
    parser.add_argument("--budget", type=float, nargs="+", default=[.25, 1.25])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cores", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--kernel-dir", type=Path, default=ROOT / "r5/backend/build")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.cores) != len(set(args.cores)) or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Use distinct available cores")
    if len(set(args.engine)) != len(args.engine) or len(set(args.budget)) != len(args.budget):
        parser.error("Use unique engine and budget arguments")
    if min(args.budget) <= .035 or args.repeat < 1:
        parser.error("Each budget must exceed the pre-registered activation slack")
    backend.setup(args.kernel_dir)
    cases, windows = frozen_panel(args.panel)
    schedule = [(repeat, budget) for repeat in range(1, args.repeat + 1) for budget in args.budget]
    arms = ARMS if args.study == "early" else PREVIEW_ARMS
    common_jobs = bench.make_jobs(cases, schedule, arms)
    jobs = [(*job, engine) for job in common_jobs for engine in args.engine]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.out.with_name(args.out.stem + "_windows.csv"), index=False)
    print(f"{args.panel}: {len(jobs)} matched groups", flush=True)
    with args.out.open("w", newline="") as handle:
        writer = None
        for offset in range(0, len(jobs), 24):
            with ProcessPoolExecutor(max_workers=len(args.cores), mp_context=get_context("fork"),
                                     initializer=bench.chain.replay.assign_core, initargs=(args.cores,)) as pool:
                for i, rows in enumerate(pool.map(match, jobs[offset:offset+24]), offset+1):
                    if writer is None:
                        writer = DictWriter(handle, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    handle.flush()
            print(f"{args.panel}: {i}/{len(jobs)} matched groups", flush=True)
    raw = pd.read_csv(args.out)
    group = raw.groupby(["engine", "sample", "site", "origin", "paths", "budget_s", "repeat"])
    certificate = raw.elapsed_s.le(raw.budget_s) & ((raw.end_upper - raw.end_lower) <= (
        np.maximum(bench.cfg.ABS_TOL, bench.cfg.REL_TOL * raw.end_upper.abs()) + bench.cfg.NUM_TOL))
    assert certificate.eq(raw.strict_certificate).all()
    assert len(raw) == len(jobs) * len(arms)
    assert group.size().eq(len(arms)).all() and group.method.nunique().eq(len(arms)).all()
    for clock in ("end", "cutoff"):
        assert (group[f"{clock}_lower"].max() - group[f"{clock}_upper"].min()).max() <= 1e-4
    analysis = analyze(raw)
    analysis.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    meta = dict(panel=args.panel, study=args.study, cases=len(cases), engines=args.engine, schedule=schedule, arms=arms,
                groups=len(jobs), runs=len(raw), cores=args.cores,
                conditional_kernel_sha=sha256((args.kernel_dir / "conditional_soc.so").read_bytes()).hexdigest(),
                early_gate=dict(min_lp_calls=4, max_gap_multiple=12., min_remaining_s=.035,
                                requires_optimal_lp=True, requires_physical_defect=True),
                preview_gate=dict(min_remaining_s=.015, max_lookahead_s=.100,
                                  min_budget_consumed=.60, min_lp_calls=4, max_gap_multiple=12.,
                                  retain_final_r5_hook=True))
    args.out.with_name(args.out.stem + "_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(analysis.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
