"""Replay the fixed UMass F 800-path holdout and time separate HiGHS phases."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROBUSTNESS = HERE.parents[1] / "advance_round" / "robustness"
sys.path.insert(0, str(ROBUSTNESS))

from scenario_scale import (CAPACITY, DATES, HORIZON, INITIAL, ISSUE_SLOTS, LIMIT,
                            Window, choose_paths, complete_series, physical_score)
import cut_dispatch
import highspy
import lazy_marginal
import path_dispatch


METHODS = ("matrix_adaptive", "path_hull", "lazy_hull")
ORIGINAL_RUN = cut_dispatch.elapsed_run
ORIGINAL_INCUMBENT = cut_dispatch.incumbent
SOLVERS = {
    "matrix_adaptive": cut_dispatch.extensive_solve,
    "path_hull": path_dispatch.block_solver,
    "lazy_hull": lazy_marginal.lazy_hull,
}


def read_cases():
    ledger = pd.read_csv(ROBUSTNESS / "lazy_holdout" / "scenario_scale_history.csv",
                         parse_dates=["origin", "historical_origin", "historical_last"])
    ledger = ledger[ledger.site == "f"].set_index("origin")
    series = complete_series("f")
    for index, (date, slot) in enumerate((d, s) for d in DATES[1:] for s in ISSUE_SLOTS):
        _, chosen, panel, stamps, now = choose_paths(series, date, slot)
        origin = series.index[now]
        frozen = ledger.loc[origin].sort_values("rank")
        assert len(chosen) == len(frozen) == 800
        np.testing.assert_array_equal(series.index[chosen], frozen.historical_origin)
        np.testing.assert_array_equal(series.index[chosen + HORIZON - 1], frozen.historical_last)
        yield index, origin, panel, stamps


def replay(panel, stamps, budget, method):
    window = Window.make(panel, stamps, INITIAL, CAPACITY, LIMIT)
    idle = physical_score(window, window.idle())
    phases = []
    candidate = idle
    lower = -np.inf
    timely_candidate = idle
    timely_lower = -np.inf

    def monitor(solver, start, allowance):
        nonlocal timely_lower, lower
        n_integer = sum(
            solver.getColIntegrality(int(t) * 5 + 4)[1] == highspy.HighsVarType.kInteger
            for t in np.flatnonzero(window.mode)
        )
        clock_before = solver.getRunTime()
        begin_wall = perf_counter() - start
        reply = ORIGINAL_RUN(solver, start, allowance)
        end_wall = perf_counter() - start
        _, info, elapsed, status = reply
        bound = cut_dispatch.valid_lower(info, status, n_integer > 0)
        lower = max(lower, bound)
        if end_wall <= budget:
            timely_lower = max(timely_lower, bound)
        phases.append(dict(
            call=len(phases) + 1, phase="MIP" if n_integer else "LP", integral_modes=n_integer,
            rows=solver.getNumRow(), columns=solver.getNumCol(),
            begin_wall_s=begin_wall, run_wall_s=elapsed, end_wall_s=end_wall,
            internal_start_s=clock_before, internal_end_s=solver.getRunTime(),
            configured_limit_s=solver.getOptionValue("time_limit")[1],
            solver_bound=bound, running_lower=lower, candidate_before_score=candidate,
            incumbent_after_score=np.nan, score_available_wall_s=np.nan,
            incumbent_at_deadline=np.nan,
            nodes=getattr(info, "mip_node_count", None), status=status,
        ))
        return reply

    def track_incumbent(problem, values, best, upper):
        nonlocal candidate, timely_candidate
        result = ORIGINAL_INCUMBENT(problem, values, best, upper)
        candidate = result[1]
        wall = perf_counter() - started
        if wall <= budget:
            timely_candidate = min(timely_candidate, candidate)
        phases[-1].update(incumbent_after_score=candidate, score_available_wall_s=wall,
                          incumbent_at_deadline=timely_candidate)
        return result

    modules = (cut_dispatch, path_dispatch, lazy_marginal)
    for module in modules:
        module.elapsed_run = monitor
        module.incumbent = track_incumbent
    try:
        started = perf_counter()
        window = Window.make(panel, stamps, INITIAL, CAPACITY, LIMIT)
        if method == "lazy_hull":
            answer = SOLVERS[method](window, budget=budget, start=started)
        else:
            answer = SOLVERS[method](window, method=method, budget=budget, start=started)
        returned = perf_counter() - started
    finally:
        for module in modules:
            module.elapsed_run = ORIGINAL_RUN
            module.incumbent = ORIGINAL_INCUMBENT

    if returned <= budget:
        timely_candidate = answer.objective
        timely_lower = answer.bound
    audit = physical_score(window, answer.plan)
    np.testing.assert_allclose(audit, answer.objective, atol=5e-9, rtol=2e-13)
    cutoff_gap = max(0., timely_candidate - timely_lower)
    cutoff_scale = max(abs(timely_candidate), cut_dispatch.ABS_TOL)
    timed_lp = sum(item["run_wall_s"] for item in phases if item["phase"] == "LP")
    timed_mip = sum(item["run_wall_s"] for item in phases if item["phase"] == "MIP")
    first_mip = next((call for call in phases if call["phase"] == "MIP"), None)
    return dict(
        method=method, measured_wall_s=returned, budget_s=budget,
        observed_timely_certificate=bool(returned <= budget and answer.tight),
        certificate_on_return=answer.tight,
        idle_objective=idle, returned_objective=answer.objective, returned_lower=answer.bound,
        returned_gap=answer.objective - answer.bound,
        objective_at_deadline=timely_candidate, lower_at_deadline=timely_lower,
        gap_at_deadline=cutoff_gap, gap_percent_at_deadline=100 * cutoff_gap / cutoff_scale,
        total_solver_s=answer.solver_seconds, lp_solver_s=timed_lp, mip_solver_s=timed_mip,
        first_mip_start_s=first_mip["begin_wall_s"] if first_mip else np.nan,
        calls=answer.calls, modes_promoted=max(item["integral_modes"] for item in phases),
        initial_rows=phases[0]["rows"], final_rows=answer.rows, columns=answer.columns,
        final_paths=answer.cuts if method != "matrix_adaptive" else len(panel),
        late_return_s=max(0., returned - budget), reported_status=answer.status,
    ), phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=float, nargs="+", default=[5., 15.])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be less than the number of shards")
    args.outdir.mkdir(exist_ok=True, parents=True)
    cases = [case for case in read_cases() if case[0] % args.shards == args.shard]
    print(f"HiGHS {highspy.Highs().version()}; frozen F/800 cases: {len(cases)}", flush=True)
    with (
        (args.outdir / "outcomes.csv").open("w", newline="") as outcomes_file,
        (args.outdir / "phases.csv").open("w", newline="") as phases_file,
    ):
        outcomes = phases_out = None
        for bidx, budget in enumerate(args.budgets):
            for index, origin, panel, stamps in cases:
                offset = (index + bidx) % len(METHODS)
                order = METHODS[offset:] + METHODS[:offset]
                for method in order:
                    result, phases = replay(panel, stamps, budget, method)
                    record = dict(window=index, origin=origin, site="f", paths=len(panel), **result)
                    if outcomes is None:
                        outcomes = csv.DictWriter(outcomes_file, fieldnames=list(record))
                        outcomes.writeheader()
                    outcomes.writerow(record)
                    outcomes_file.flush()
                    for event in phases:
                        row = dict(window=index, origin=origin, method=method, budget_s=budget, **event)
                        if phases_out is None:
                            phases_out = csv.DictWriter(phases_file, fieldnames=list(row))
                            phases_out.writeheader()
                        phases_out.writerow(row)
                    phases_file.flush()
                    print(origin, budget, method, f"wall {result['measured_wall_s']:.3f}s",
                          "timely", int(result["observed_timely_certificate"]),
                          f"gap-at-cutoff {result['gap_percent_at_deadline']:.4f}%",
                          f"LP {result['lp_solver_s']:.3f}s MIP {result['mip_solver_s']:.3f}s",
                          flush=True)


if __name__ == "__main__":
    main()
