"""Frozen paired extensive-vs-compact comparison with a common physical objective."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from model import (
    ROOT, DT, ETA, POWER, build, full_start, solve_highs, solve_scip,
)
sys.path.insert(0, str(ROOT / "next_round/integration"))
from cut_dispatch import Window, valid_lower
from cold_confirmation import (
    CONDENSED_POSITIVE, evaluation_set, run as paired_compact,
)
import cold_confirmation
from audit_exact_benders import native_milp
from common_panel import replay, write_jobs
from cross_engine import ScipBackend, next_scip
from held_dates import later_dates
from native_pipeline import load_library
from run_prefix_direct import phase_jobs, prepare
from scenario_scale import physical_score

STRONG = "extensive_cd_reachable"
SIMPLE = "extensive_cd_capacity"
ADAPT = "extensive_cd_adaptive"
SCAN = None
COORDS = None
SOLVERS = {
    STRONG: solve_highs,
    SIMPLE: partial(solve_highs, reachable=False, import_perspective=False),
    ADAPT: partial(solve_highs, adaptive=True),
}


def fixtures(which):
    if which in ("fresh", "long", "scip", "ausgrid", "hard800"):
        panel, _ = evaluation_set()
        if which == "fresh":
            return panel
        if which == "ausgrid":
            return [entry for entry in panel if entry[0] == "ausgrid_100"]
        if which == "hard800":
            return COORDS.previous_hard_cases(panel)
        groups = defaultdict(list)
        for sample, group, case in panel:
            groups[(sample, case[0])].append((sample, group, case))
        return [entries[i] for entries in groups.values() for i in (0, len(entries) - 1)]
    main, held = prepare()
    if which == "pilot":
        groups = defaultdict(list)
        for group, case in main:
            groups[(case[0], len(case[2]))].append((f"pilot_{len(case[2])}", group, case))
        return [entries[0] for entries in groups.values()]
    from_path = ROOT / "baseline_round/risk_redesign/results/held_dates.csv"
    old = pd.read_csv(from_path)
    failed = old[(old.method == "risk_prefix_stage_tail") & (old.budget_s == .25) & ~old.strict_certificate]
    keys = set(failed[["site", "origin", "paths"]].itertuples(index=False, name=None))
    dated, _ = later_dates(main, held)
    matched = [(f"hard_{len(case[2])}", group, case)
               for _, group, case in dated if (case[0], case[1], len(case[2])) in keys]
    assert len(matched) == len(keys) and len(matched)
    return matched


def candidate_settings(backend):
    if backend == "highs":
        return ExitStack()

    class CandidateScip(ScipBackend):
        def __init__(self):
            super().__init__()
            self.model.setParam("numerics/feastol", 1e-7)
            self.model.setParam("numerics/dualfeastol", 1e-7)

    scope = ExitStack()
    exact = cold_confirmation.exact_benders
    scope.enter_context(patch.object(exact, "highs_model", CandidateScip))
    scope.enter_context(patch.object(exact, "elapsed_run", next_scip))
    return scope


def evaluate_native(case, budget, method, sample, panel, repeat, order, backend):
    site, origin, data, targets, cap = case
    start = perf_counter()
    window = Window.make(data, targets, replay.INITIAL, replay.CAPACITY, cap)
    solver = solve_scip if backend == "scip" else SOLVERS[method]
    result, tracked = solver(window, budget=budget, start=start, scan=SCAN)
    wall = perf_counter() - start
    end_upper = physical_score(window, result.plan)
    cutoff_upper = physical_score(window, tracked.cutoff_plan)
    idle = physical_score(window, window.idle())
    np.testing.assert_allclose(end_upper, result.objective, atol=8e-8, rtol=2e-13)
    np.testing.assert_allclose(cutoff_upper, tracked.cutoff_upper, atol=8e-8, rtol=2e-13)
    assert tracked.cutoff_lower <= cutoff_upper + 1e-4
    return dict(
        panel=panel, site=site, origin=origin, paths=len(data), budget_s=budget, method=method,
        elapsed_s=wall, solver_s=result.solver_seconds, solver_calls=result.calls,
        end_upper=end_upper, end_lower=result.bound,
        strict_certificate=bool(wall <= budget and result.tight),
        release_s=tracked.release, cutoff_upper=cutoff_upper, cutoff_lower=tracked.cutoff_lower,
        finished_by_cutoff=wall <= budget, better_than_idle=cutoff_upper < idle - 1e-7,
        idle_score=idle, rows=result.rows, columns=result.columns, status=result.status,
        soc_strengthened=True, sample=sample, repeat=repeat, order=order, backend=backend,
    )


def run_task(task, backend):
    sample, repeat, (panel, case, budget, arms) = task
    output = []
    for order, arm in enumerate(arms, 1):
        if arm == CONDENSED_POSITIVE:
            with candidate_settings(backend):
                row, = paired_compact((sample, repeat, (panel, case, budget, (arm,))))
            row.update(order=order, backend=backend)
        elif COORDS is not None and arm == COORDS.EXPLICIT:
            with candidate_settings(backend), COORDS.settings(arm, case[2].shape[1]):
                row = cold_confirmation.measure(case, budget, arm, strengthened=True)
            row.update(sample=sample, repeat=repeat, panel=panel, order=order, backend=backend)
        else:
            row = evaluate_native(case, budget, arm, sample, panel, repeat, order, backend)
        output.append(row)
    assert max(row["end_lower"] for row in output) <= min(row["end_upper"] for row in output) + 1e-4
    return output


def independent_audit(include_scip=False):
    rng = np.random.default_rng(32119)
    result = []
    for idx, (_, _, case) in enumerate(fixtures("pilot")):
        _, _, paths, targets, cap = case
        for h, n, initial in ((8, 17, 20.), (12, 29, 180.), (7, 19, 100.)):
            panel = paths[:n, :h]
            if h == 7:
                panel = rng.uniform(-140., 180., size=(n, h))
                panel[3:6] = panel[0]
            window = Window.make(panel, targets[:h], initial, limit=cap)
            reference = native_milp(window).fun
            short_lp, layout = build(window)
            matrix = csr_matrix((short_lp.a_matrix_.value_, short_lp.a_matrix_.index_,
                                 short_lp.a_matrix_.start_), shape=(short_lp.num_row_, short_lp.num_col_))
            for _ in range(10):
                state = initial
                plan = np.zeros((h, 3))
                for t in range(h):
                    signed = rng.uniform(-POWER, POWER)
                    c = min(max(0., signed), (.9 * window.capacity - state) / (DT * ETA))
                    d = min(max(0., -signed), (state - .1 * window.capacity) * ETA / DT)
                    state += DT * (ETA * c - d / ETA)
                    plan[t] = c, d, state
                x = full_start(window, layout, short_lp.num_col_, plan)
                v = matrix @ x
                assert (v >= np.array(short_lp.row_lower_) - 2e-8).all()
                assert (v <= np.array(short_lp.row_upper_) + 2e-8).all()
                np.testing.assert_allclose(x @ short_lp.col_cost_ + short_lp.offset_,
                                           physical_score(window, plan), atol=5e-8, rtol=2e-13)
            arms = dict(SOLVERS, extensive_cd_scip=solve_scip) if include_scip else SOLVERS
            for backend, solver in arms.items():
                solved, _ = solver(window, budget=2.5, scan=SCAN)
                np.testing.assert_allclose(physical_score(window, solved.plan), solved.objective,
                                           atol=8e-8, rtol=2e-13)
                assert solved.tight and solved.bound <= reference + 1e-6 <= solved.objective + 1e-6 + 2e-7
                result.append(dict(fixture=idx, horizon=h, paths=n, initial=initial, arm=backend,
                                   reference=reference, physical_upper=solved.objective,
                                   lower=solved.bound, certified=solved.tight))
    return pd.DataFrame(result)


def summary(data, output, candidate):
    key = ["site", "origin", "paths", "sample", "budget_s", "repeat"]
    report = []
    for (sample, budget, repeat), group in data.groupby(["sample", "budget_s", "repeat"]):
        outcomes = group.pivot(index=key, columns="method")
        incumbent = outcomes["cutoff_upper"]
        millis = outcomes["elapsed_s"]
        certificate = outcomes["strict_certificate"].astype(bool)
        lower = outcomes["cutoff_lower"]
        for arm in sorted(set(group.method) - {candidate}):
            both = certificate[arm] & certificate[candidate]
            previous = incumbent[arm]
            newer = incumbent[candidate]
            ratio = millis[candidate][both] / millis[arm][both]
            denominator = np.maximum(1., np.abs(np.minimum(previous, newer)))
            gap_counts = (np.isfinite(lower[arm]).sum(), np.isfinite(lower[candidate]).sum())
            report.append(dict(
                sample=sample, budget_s=budget, repeat=repeat, baseline=arm, benders_method=candidate, n=len(outcomes),
                extensive_cert=int(certificate[arm].sum()),
                benders_cert=int(certificate[candidate].sum()),
                common_cert=int(both.sum()), benders_over_extensive=float(ratio.median()),
                ext_finite_lower=gap_counts[0], benders_finite_lower=gap_counts[1],
                benders_relative_cutoff_objective=float(((newer - previous) / denominator).median()),
                benders_better_cutoff=int((newer < previous - 1e-7).sum()),
                extensive_better_cutoff=int((previous < newer - 1e-7).sum()),
            ))
    summary = pd.DataFrame(report)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=("pilot", "fresh", "long", "scip", "hard", "ausgrid", "hard800"), required=True)
    parser.add_argument("--backend", choices=("highs", "scip"), default="highs")
    parser.add_argument("--control", choices=tuple(SOLVERS), nargs="+", default=[STRONG, ADAPT])
    parser.add_argument("--budgets", type=float, nargs="+")
    parser.add_argument("--explicit-transform", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    cli = parser.parse_args()
    assert cli.backend == "highs" or cli.control == [STRONG]
    global SCAN, COORDS
    SCAN = load_library(cli.library)
    cold_confirmation.SCAN = SCAN
    candidate = CONDENSED_POSITIVE
    if cli.explicit_transform:
        sys.path.insert(0, str(ROOT / "next_round/reviewer/coords"))
        import run_coords as coords

        COORDS = coords
        COORDS.TRANSFORM = COORDS.load_transform(cli.explicit_transform)
        candidate = COORDS.EXPLICIT
    assert cli.panel != "hard800" or COORDS is not None
    replay.SOLVERS[candidate] = (cold_confirmation.exact_benders, cold_confirmation.solve)
    if cli.audit or cli.audit_only:
        frame = independent_audit(include_scip=cli.backend == "scip")
        frame.to_csv(cli.out.with_name(cli.out.stem + "_audit.csv"), index=False)
        print(f"Independent explicit-form short-model checks {len(frame)}", flush=True)
        if cli.audit_only:
            return
    pairs = fixtures(cli.panel)
    budgets = cli.budgets or ((.125, .25) if cli.panel == "fresh" else (.25, 1.25, 2.50))
    schedules = [(1, budget) for budget in budgets]
    methods = tuple(cli.control) + (candidate,)
    write_jobs(cli.out, phase_jobs(pairs, methods, schedules), partial(run_task, backend=cli.backend), cli.cpus)
    summary(pd.read_csv(cli.out), cli.out.with_name(cli.out.stem + "_summary.csv"), candidate)


if __name__ == "__main__":
    main()
