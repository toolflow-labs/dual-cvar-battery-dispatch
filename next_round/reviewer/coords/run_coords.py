"""Frozen fair comparison of signed and explicit charge/discharge Benders masters."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "next_round/integration"))
import cold_confirmation as common

from audit_exact_benders import native_milp
from cut_dispatch import ETA, POWER, Window
from paired_soc import measure
from scenario_scale import physical_score

from coordinates import ExplicitSolver, explicit_soc, load_transform, to_signed

EXPLICIT = "explicit_cd_compact_positive"
ARMS = (common.CLOSEST, common.CONDENSED_POSITIVE, EXPLICIT)
TRANSFORM = None


@contextmanager
def settings(arm, horizon):
    base = common.CONDENSED_POSITIVE if arm == EXPLICIT else arm
    with common.settings(base) as stack:
        if arm == EXPLICIT:
            original_solver = common.exact_benders.highs_model
            original_run = common.exact_benders.elapsed_run

            def solver_factory(*args, **kwargs):
                return ExplicitSolver(original_solver(*args, **kwargs), horizon, TRANSFORM)

            def signed_run(solver, started, budget):
                values, info, seconds, status = original_run(solver, started, budget)
                return (None if values is None else to_signed(values, horizon),
                        info, seconds, status)

            stack.enter_context(patch.object(common.exact_benders, "highs_model", solver_factory))
            stack.enter_context(patch.object(common.exact_benders, "elapsed_run", signed_run))
            stack.enter_context(patch.object(common.exact_benders, "add_soc_bounds", explicit_soc))
        yield


def support_audit():
    rng = np.random.default_rng(926173)
    horizon, size = 48, 5 * 48 + 51
    rows = 128
    supports = rng.normal(size=(rows, size)) * rng.choice([1., 1e-11], size=(rows, size), p=[.8, .2])
    supports[rng.random((rows, size)) < .74] = 0.
    original_coord = rng.normal(size=size)
    original_coord[:5 * horizon].reshape(horizon, 5)[:, :2] = rng.uniform(0., POWER, size=(horizon, 2))
    # Throughput column is absent from all shared oracle cuts.
    supports[:, np.arange(horizon) * 5 + 3] = 0.
    expected = supports @ to_signed(original_coord, horizon)
    sparse_rows, indexes = np.nonzero(supports)
    starts = np.r_[0, np.cumsum(np.bincount(sparse_rows, minlength=rows))].astype(np.int32)
    indexes = indexes.astype(np.int32)
    values = supports[sparse_rows, indexes]
    projected_starts = np.empty_like(starts)
    projected_cols = np.empty(2 * len(values), dtype=np.int32)
    projected_values = np.empty(2 * len(values))
    safety = np.empty(rows)
    nnz = TRANSFORM(rows, len(values), 5 * horizon, ETA, POWER, starts.ctypes.data,
                    indexes.ctypes.data, values.ctypes.data, projected_starts.ctypes.data,
                    projected_cols.ctypes.data, projected_values.ctypes.data, safety.ctypes.data)
    assert nnz == projected_starts[-1]
    projected = _projected_action(projected_starts, projected_cols, projected_values, original_coord)
    np.testing.assert_array_less(np.abs(projected - expected), safety + 2e-10)


def _projected_action(starts, indexes, values, trial):
    products = values[:starts[-1]] * trial[indexes[:starts[-1]]]
    totals = np.r_[0., np.cumsum(products)]
    return totals[starts[1:]] - totals[starts[:-1]]


def native_optimum_audit(cases):
    rows = []
    for group in sorted({sample for sample, _, _ in cases}):
        eligible = [case for sample, _, case in cases if sample == group]
        for fixture in (eligible[0], eligible[len(eligible)//2], eligible[-1]):
            site, origin, paths, timestamps, limit = fixture
            for horizon, count, initial in ((8, 17, 20.001), (12, 29, 179.999), (12, 29, 100.)):
                window = Window.make(paths[:count, :horizon], timestamps[:horizon], initial, limit=limit)
                reference = native_milp(window)
                assert reference.success
                for arm in ARMS:
                    with settings(arm, horizon):
                        result = common.solve(window, budget=3., method=arm)
                    score = physical_score(window, result.plan)
                    np.testing.assert_allclose(score, result.objective, rtol=0., atol=8e-8)
                    assert result.tight and result.bound <= reference.fun + 1e-5 <= score + 2e-5
                    rows.append(dict(sample=group, site=site, origin=origin, horizon=horizon,
                                     scenarios=count, initial=initial, arm=arm, lower=result.bound,
                                     independent_optimum=reference.fun, upper=score))
    return pd.DataFrame(rows)


def pair_case(task):
    sample, repeat, (panel, case, budget, order) = task
    rows = []
    horizon = case[2].shape[1]
    for position, arm in enumerate(order, 1):
        with settings(arm, horizon):
            result = measure(case, budget, arm, strengthened=True)
        rows.append(dict(result, sample=sample, repeat=repeat, order=position, panel=panel))
    return rows


def pair_case_scip(task):
    from cross_engine import ScipBackend, next_scip

    def scip_factory():
        backend = ScipBackend()
        backend.model.setParam("numerics/feastol", 1e-7)
        backend.model.setParam("numerics/dualfeastol", 1e-7)
        return backend

    with (patch.object(common.exact_benders, "highs_model", scip_factory),
          patch.object(common.exact_benders, "elapsed_run", next_scip)):
        return pair_case(task)


def cluster_summary(raw, output):
    p = raw.pivot(index=["sample", "site", "origin", "budget_s", "repeat"], columns="method",
                  values=["strict_certificate", "elapsed_s", "solver_s"])
    rng = np.random.default_rng(4075270)
    rows = []
    for (sample, budget, repeat), group in p.groupby(level=["sample", "budget_s", "repeat"]):
        for subject, reference in ((EXPLICIT, common.CONDENSED_POSITIVE),
                                   (common.CONDENSED_POSITIVE, common.CLOSEST),
                                   (EXPLICIT, common.CLOSEST)):
            both = group.strict_certificate[subject].astype(bool) & group.strict_certificate[reference].astype(bool)
            ratio = (group.elapsed_s[subject] / group.elapsed_s[reference])[both].astype(float)
            solver_ratio = (group.solver_s[subject] / group.solver_s[reference])[both].astype(float)
            dates = pd.Series(ratio.to_numpy(), index=ratio.index.get_level_values("origin").str[:10])
            blocks = [date.to_numpy() for _, date in dates.groupby(level=0)]
            draws = [np.median(np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]))
                     for _ in range(3000)] if blocks else []
            ci = np.quantile(draws, [.025, .975]) if draws else (np.nan, np.nan)
            rows.append(dict(sample=sample, budget_s=budget, repeat=repeat, subject=subject,
                             reference=reference, issued=len(group),
                             certificates_subject=group.strict_certificate[subject].sum(),
                             certificates_reference=group.strict_certificate[reference].sum(),
                             common=len(ratio), faster=(ratio < 1.).mean(), ratio=ratio.median(),
                             seed_and_oracle_excluded_ratio=solver_ratio.median(),
                             date_low=ci[0], date_high=ci[1]))
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    print(frame.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--transform", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", required=True, type=int, nargs="+")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true")
    selection.add_argument("--hard", action="store_true")
    selection.add_argument("--scip", action="store_true")
    args = parser.parse_args()
    global TRANSFORM
    TRANSFORM = load_transform(args.transform)
    common.SCAN = common.load_library(args.library)
    common.replay.SOLVERS.update({arm: (common.exact_benders, common.solve) for arm in ARMS})
    cases, omitted = common.evaluation_set()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    support_audit()
    native_optimum_audit(cases).to_csv(args.out.with_name(args.out.stem + "_native_checks.csv"), index=False)
    pd.DataFrame(omitted, columns=["site", "date", "slot", "cause"]).to_csv(
        args.out.with_name(args.out.stem + "_excluded.csv"), index=False)
    if args.pilot:
        cases = [entry for index, entry in enumerate(cases) if index % 16 < 2]
    schedules = ((1, .125), (1, .25), (2, .25), (1, 1.25))
    worker = pair_case
    if args.hard:
        cases = previous_hard_cases(cases)
        schedules = ((1, .05), (1, .125), (1, .25), (1, 1.25), (1, 5.))
    if args.scip:
        cases = stratified_scip_cases(cases)
        worker = pair_case_scip
        schedules = ((1, 1.25), (1, 2.5))
    common.write_jobs(args.out, common.phase_jobs(cases, ARMS, schedules), worker, args.cpus)
    common.summarize(args.out, baseline=ARMS[0])
    cluster_summary(pd.read_csv(args.out), args.out.with_name(args.out.stem + "_coords_clusters.csv"))


def previous_hard_cases(cases):
    """Union of 800-path instances missing 0.25 seconds in earlier benches."""
    hard = set()
    for name in ("next_round/integration/closest.csv", "next_round/new_solver/native_warm_hard.csv"):
        recorded = pd.read_csv(ROOT / name)
        missed = recorded[(recorded.paths == 800) & (recorded.budget_s == .25) & ~recorded.strict_certificate]
        hard.update(zip(missed.site, missed.origin))
    main, held = common.prepare()
    earlier, _ = common.later_dates(main, held)
    selected = [(sample, panel, case) for sample, panel, case in cases + earlier
                if (case[0], case[1]) in hard and len(case[2]) == 800]
    assert len(selected) == len(hard)
    return [("hard_800", panel, case) for _, panel, case in selected]


def stratified_scip_cases(cases):
    groups = {}
    for sample, panel, case in cases:
        groups.setdefault((sample, case[0]), []).append((sample, panel, case))
    return [group[index] for group in groups.values()
            for index in np.linspace(0, len(group) - 1, 4, dtype=int)]


if __name__ == "__main__":
    main()
