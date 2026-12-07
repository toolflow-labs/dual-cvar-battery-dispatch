"""Compare unchanged exact dispatch and compiled scan with paired original cases."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "baseline_round" / part) for part in ("risk_redesign", "marginal", "benders")]

from audit_exact_benders import native_milp, physical_score
from common_panel import replay, write_jobs
from cross_engine import next_scip
from held_dates import later_dates
from run_prefix_direct import grouped_data, phase_jobs, prepare
from paired_soc import measure
from prefix_direct import solve as solve_prefix
from run_risk_redesign import summarize
from structured_cvar import (
    AGG_PREFIX, AGG_SCAN, TailEnvelope, exact_benders, synergy,
)
from cut_dispatch import ETA, POWER, Window
from native_pipeline import (
    FUSED_SCAN, FUSED_SELECT, NATIVE_SCAN, NativeTail, load_library, native_callbacks, solve,
)

NATIVE_SPARSE = "native_sparse_stage"
SCAN = None
CANDIDATE = None


def check(load_scan, cases, method):
    rng = np.random.default_rng(441683)
    counts = 0
    risk_error = 0.
    physical_error = 0.
    certified_error = 0.
    for _, (_, _, panel, dates, limit) in cases:
        window = Window.make(panel, dates, 100., limit=limit)
        # Retain a nonuniform-mass case alongside the usual exact distinct paths.
        for inputs in (panel, np.r_[panel, panel[:7], panel[:3]]):
            base = Window.make(inputs, dates, 100., limit=limit)
            paths, counts_by_path = np.unique(inputs, axis=0, return_counts=True)
            mass = counts_by_path / len(inputs)
            reference = TailEnvelope(base, paths, mass, [5 * base.h + 3, 5 * base.h + 4], 0)
            candidate = NativeTail(base, paths, mass, reference.eta, 0, load_scan, method)
            for i in range(20):
                z = rng.uniform(size=base.h)
                if i == 0:
                    z[:] = 0.
                if i == 1:
                    z[:] = 1.
                if i == 2:
                    z[:] = .5
                charge = rng.uniform(0., POWER, size=base.h) * z
                discharge = rng.uniform(0., POWER, size=base.h) * (1. - z)
                values = np.column_stack((ETA * charge - discharge / ETA, charge - discharge,
                                          np.zeros(base.h), charge + discharge, z)).ravel()
                if i == 3:
                    values = base.encode(base.idle())
                plan = base.decode(values)
                original_risk, original_tails = reference.evaluate(values)
                original_physical = base.base_cost(plan)
                modified_physical = candidate.score(values, plan)
                modified_risk, modified_tails = candidate.evaluate(values)
                risk_error = max(risk_error, np.max(np.abs(modified_risk[0] - original_risk[0])))
                physical_error = max(physical_error, abs(original_physical - modified_physical))
                np.testing.assert_allclose(modified_risk[0], original_risk[0], rtol=0., atol=3e-10)
                np.testing.assert_allclose(modified_physical, original_physical, rtol=0., atol=3e-9)
                for metric, (old, new) in enumerate(zip(original_tails, modified_tails, strict=True)):
                    old_value = original_risk[0][metric, old[0]] @ old[1]
                    new_value = modified_risk[0][metric, new[0]] @ new[1]
                    np.testing.assert_allclose(old_value, new_value, rtol=0., atol=3e-10)
                assert all(np.array_equal(old, new) for old, new in zip(original_risk[1:], modified_risk[1:]))
                counts += 1
        for horizon, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            small = Window.make(panel[:size, :horizon], dates[:horizon], initial, limit=limit)
            expected = native_milp(small)
            assert expected.success
            result = solve(small, budget=2.5, method=method, scan=load_scan)
            score = physical_score(small, result.plan)
            assert result.tight
            certified_error = max(certified_error, result.bound - expected.fun, expected.fun - score)
            assert result.bound <= expected.fun + 1e-5 <= score + 2e-5
    print(f"{counts} oracle pairs: risk {risk_error:.3g}, upper {physical_error:.3g}, "
          f"{2 * len(cases)} independent binary optimum pairs {certified_error:.3g}", flush=True)


def run(task):
    sample, repeat, (panel, case, budget, order) = task
    rows = []
    for position, method in enumerate(order, 1):
        if method in (AGG_PREFIX, AGG_SCAN):
            row = measure(case, budget, method, strengthened=True)
        else:
            risk, incumbent = native_callbacks(SCAN, CANDIDATE if method == NATIVE_SPARSE else method)
            with (patch.object(exact_benders, "PathRecourse", risk),
                  patch.object(exact_benders, "incumbent", incumbent)):
                # The original deadline tracker wraps the active incumbent evaluator.
                row = measure(case, budget, method, strengthened=True)
        rows.append(dict(row, panel=panel, sample=sample, repeat=repeat, order=position))
    return rows


def run_scip(task):
    from compare_scip import ScipBackend

    class ScipNumericalBackend(ScipBackend):
        def __init__(self):
            super().__init__()
            self.model.setParam("numerics/feastol", 1e-7)
            self.model.setParam("numerics/dualfeastol", 1e-7)

    with (patch.object(exact_benders, "highs_model", ScipNumericalBackend),
          patch.object(exact_benders, "elapsed_run", next_scip)):
        return run(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--phase", choices=("pilot", "external", "scip"), required=True)
    parser.add_argument("--method", default=FUSED_SELECT, choices=(NATIVE_SCAN, FUSED_SCAN, FUSED_SELECT))
    args = parser.parse_args()
    global SCAN, CANDIDATE
    SCAN = load_library(args.library)
    CANDIDATE = args.method

    def native_method(window, *, budget, start=None, method):
        marginal = "sparse_scan" if method == NATIVE_SPARSE else "prefix_direct"
        return solve_prefix(window, budget=budget, start=start, method=marginal)

    replay.SOLVERS.update({
        AGG_PREFIX: (exact_benders, synergy), AGG_SCAN: (exact_benders, synergy),
        **{key: (exact_benders, native_method)
           for key in (NATIVE_SCAN, FUSED_SCAN, FUSED_SELECT, NATIVE_SPARSE)},
    })
    main_data, held = prepare()
    representative = [(panel, case) for group in grouped_data(main_data).values()
                      for panel, case in (group[0], group[-1])]
    if args.phase == "pilot":
        check(SCAN, representative, FUSED_SELECT)
        cases = [("pilot", *case) for case in representative]
        arms = AGG_PREFIX, NATIVE_SCAN, FUSED_SCAN, FUSED_SELECT
        schedules = ((1, .25), (2, .25))
        worker = run
    elif args.phase == "external":
        cases, _ = later_dates(main_data, held)
        cases.extend(("original", *case) for case in main_data + held)
        arms = AGG_PREFIX, args.method, AGG_SCAN, NATIVE_SPARSE
        schedules = ((1, .25), (2, .25), (1, 1.25))
        worker = run
    else:
        cases = [("scip", *case) for case in representative]
        arms = AGG_PREFIX, args.method
        schedules = ((1, 2.5), (2, 2.5))
        worker = run_scip
    started = perf_counter()
    write_jobs(args.out, phase_jobs(cases, arms, schedules), worker, args.cpus)
    summarize(args.out, baseline=AGG_PREFIX)
    print(f"Batch wall time {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
