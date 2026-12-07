"""Frozen factorial confirmation on new UMass dates and an Ausgrid panel."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "next_round/kernel"), str(ROOT / "next_round/new_solver"),
    str(ROOT / "next_round/risk_method"),
    *(str(ROOT / "baseline_round" / part) for part in ("benders", "marginal", "risk_redesign")),
]
sys.path.insert(0, str(ROOT / "baseline_round"))

from audit_exact_benders import native_milp
from common_panel import replay, write_jobs
from condensed_master import condensed_soc
from cut_dispatch import Window
from held_dates import later_dates
from native_pipeline import FUSED_SCAN, feasible_incumbent, load_library, native_callbacks
from interior_native import NativeInteriorReplacement, NativeViolationOnly
from paired_soc import measure
from run_prefix_direct import phase_jobs, prepare
from run_risk_redesign import summarize
from structured_cvar import AGG_PREFIX, exact_benders, synergy

CONDENSED = "compact_condensed"
NATIVE = "compact_native"
COMBINED = "compact_native_condensed"
INTERIOR = "compact_native_condensed_interior"
CLOSEST = "compact_native_positive_inout"
CONDENSED_POSITIVE = "compact_native_condensed_positive"
ARMS = (AGG_PREFIX, CONDENSED, NATIVE, COMBINED)
SCAN = None


def evaluation_set(*, include_legacy_ausgrid=True):
    main, held = prepare()
    existing, _ = later_dates(main, held)
    prior_dates = {case[1][:10] for _, case in main + held}
    prior_dates.update(case[1][:10] for _, _, case in existing)
    output, omitted = [], []
    dates = pd.date_range("2016-09-02", "2016-12-13")
    release = [date.strftime("%Y-%m-%d") for date in dates if date.weekday() in (1, 4)]
    sites = "cf"
    for site in sites:
        series = replay.complete_series(site)
        for day in release:
            if day in prior_dates:
                continue
            for slot in replay.ISSUE_SLOTS:
                try:
                    _, _, paths, targets, now = replay.choose_paths(series, day, slot)
                except (KeyError, AssertionError) as problem:
                    omitted.append((site, day, slot, type(problem).__name__))
                    continue
                for count in (400, 800):
                    output.append((f"fresh_{count}", "scale",
                                   (site, str(series.index[now]), paths[:count], targets, replay.LIMIT)))
    if include_legacy_ausgrid:
        forecast_file = ROOT / "sci_ready/fast_scheduling/panel/site2.npz"
        if not forecast_file.is_file():
            raise FileNotFoundError("The historical 100-path Ausgrid panel requires its separately "
                                    "frozen forecast inputs. See the public reproduction guide.")
        with np.load(forecast_file, allow_pickle=False) as panel:
            for day in range(len(panel["c4"])):
                for slot in (10, 17, 26, 35):
                    net = panel["c4"][day, slot]
                    targets = panel["target"][day, slot]
                    output.append(("ausgrid_100", "hundred",
                                   ("ausgrid_site_2", str(pd.Timestamp(targets[0])), net, targets, 353.4)))
    return output, omitted


def settings(arm):
    scope = ExitStack()
    if arm in (CONDENSED, COMBINED, INTERIOR, CONDENSED_POSITIVE):
        scope.enter_context(patch.object(exact_benders, "add_soc_bounds", condensed_soc))
    if arm in (NATIVE, COMBINED):
        factory, evaluate = native_callbacks(SCAN, FUSED_SCAN)
        scope.enter_context(patch.object(exact_benders, "PathRecourse", factory))
        scope.enter_context(patch.object(exact_benders, "incumbent", evaluate))
    elif arm in (INTERIOR, CLOSEST, CONDENSED_POSITIVE):
        risk = None
        risk_oracle = NativeInteriorReplacement if arm == INTERIOR else NativeViolationOnly

        def factory(window, paths, mass, eta, first_tail, *, hybrid=False):
            nonlocal risk
            risk = risk_oracle(window, paths, mass, eta, first_tail, SCAN, FUSED_SCAN,
                                             hybrid=hybrid)
            return risk

        def evaluate(window, values, plan, upper):
            return feasible_incumbent(risk, window, values, plan, upper)

        scope.enter_context(patch.object(exact_benders, "PathRecourse", factory))
        scope.enter_context(patch.object(exact_benders, "incumbent", evaluate))
    else:
        from structured_cvar import TailEnvelope

        scope.enter_context(patch.object(exact_benders, "PathRecourse", TailEnvelope))
    return scope


def solve(window, *, budget, start=None, method):
    from prefix_direct import solve as prefix_solve

    return prefix_solve(window, budget=budget, start=start, method="prefix_direct")


def run(task):
    sample, repeat, (panel, case, budget, order) = task
    rows = []
    for position, arm in enumerate(order, 1):
        with settings(arm):
            result = measure(case, budget, arm, strengthened=True)
        rows.append(dict(result, sample=sample, repeat=repeat, order=position, panel=panel))
    return rows


def native_checks(cases, arms):
    records = []
    for group in sorted({sample for sample, _, _ in cases}):
        eligible = [case for sample, _, case in cases if sample == group]
        for case in (eligible[0], eligible[-1]):
            site, origin, path, stamp, limit = case
            for horizon, samples, initial in ((8, 17, 20.001), (12, 29, 179.999)):
                window = Window.make(path[:samples, :horizon], stamp[:horizon], initial, limit=limit)
                reference = native_milp(window)
                assert reference.success
                from scenario_scale import physical_score

                for arm in arms:
                    with settings(arm):
                        result = solve(window, budget=2.5, method=arm)
                    score = physical_score(window, result.plan)
                    np.testing.assert_allclose(score, result.objective, rtol=0., atol=8e-8)
                    assert result.bound <= reference.fun + 1e-5 <= score + 2e-5 and result.tight
                    records.append(dict(sample=group, site=site, origin=origin, horizon=horizon,
                                        scenarios=samples, arm=arm, lower=result.bound,
                                        independent_optimum=reference.fun, upper=score))
    return pd.DataFrame(records)


def cluster_summary(raw, output):
    pivot = raw.pivot(index=["sample", "site", "origin", "budget_s", "repeat"], columns="method",
                      values=["strict_certificate", "elapsed_s"])
    rng = np.random.default_rng(789522731)
    rows = []
    for (sample, budget, repeat), subset in pivot.groupby(level=["sample", "budget_s", "repeat"]):
        arms = set(subset["elapsed_s"].columns)
        comparisons = ((COMBINED, AGG_PREFIX), (COMBINED, NATIVE), (COMBINED, CONDENSED),
                       (INTERIOR, AGG_PREFIX), (INTERIOR, COMBINED),
                       (CONDENSED_POSITIVE, CLOSEST), (INTERIOR, CLOSEST),
                       (INTERIOR, CONDENSED_POSITIVE))
        for arm, base in comparisons:
            if not {arm, base} <= arms:
                continue
            both = subset["strict_certificate"][arm].astype(bool) & subset["strict_certificate"][base].astype(bool)
            paired = (subset["elapsed_s"][arm] / subset["elapsed_s"][base])[both].astype(float)
            if not len(paired):
                continue
            by_date = pd.Series(paired.to_numpy(), index=paired.index.get_level_values("origin").str[:10])
            blocks = [group.to_numpy() for _, group in by_date.groupby(level=0)]
            draws = [np.median(np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]))
                     for _ in range(3000)]
            low, high = np.quantile(draws, [.025, .975])
            rows.append(dict(sample=sample, budget_s=budget, repeat=repeat, arm=arm, reference=base,
                             common=len(paired), proportion_faster=np.mean(paired < 1.),
                             ratio=np.median(paired), date_low=low, date_high=high))
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", required=True, type=int, nargs="+")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--include-risk", action="store_true")
    variants.add_argument("--closest", action="store_true")
    args = parser.parse_args()
    global SCAN
    SCAN = load_library(args.library)
    arms = (AGG_PREFIX, COMBINED, INTERIOR) if args.include_risk else ARMS
    if args.closest:
        arms = (CLOSEST, CONDENSED_POSITIVE, INTERIOR)
    replay.SOLVERS.update({arm: (exact_benders, solve) for arm in arms})
    cases, omitted = evaluation_set()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(omitted, columns=["site", "date", "slot", "cause"]).to_csv(
        args.out.with_name(args.out.stem + "_excluded.csv"), index=False)
    native_checks(cases, arms).to_csv(args.out.with_name(args.out.stem + "_native_binaries.csv"), index=False)
    print(pd.Series([sample for sample, _, _ in cases]).value_counts().to_string(), flush=True)
    phases = ((1, .25), (2, .25), (1, 1.25))
    write_jobs(args.out, phase_jobs(cases, arms, phases), run, args.cpus)
    summarize(args.out, baseline=arms[0])
    cluster_summary(pd.read_csv(args.out), args.out.with_name(args.out.stem + "_paired_clusters.csv"))


if __name__ == "__main__":
    main()
