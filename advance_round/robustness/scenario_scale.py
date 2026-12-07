"""Matched scenario-count stress test on historical UMass net-load paths."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import highspy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPUTE = ROOT / "qualify_round" / "bess_compute"
EXTERNAL = ROOT / "qualify_round" / "bess_external"
sys.path[:0] = [str(COMPUTE), str(EXTERNAL)]

from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS,
    PEAK_WEIGHT, POWER, TAIL_MASS, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, Window,
    extensive_solve,
)
from path_dispatch import block_solver
from prepare_external import complete_series

METHODS = ("matrix_adaptive", "hull_full", "path_hull")
DATES = (
    "2016-08-01", "2016-08-22", "2016-09-12", "2016-10-03",
    "2016-10-24", "2016-11-14", "2016-12-05",
)
ISSUE_SLOTS = (17, 35)
SCALE = 50.
CAPACITY = 200.
LIMIT = 85.
INITIAL = 100.
HORIZON = 48
LOOKBACK = 4
PATH_COUNTS = (400, 800)


def choose_paths(series, date, slot):
    windows = np.lib.stride_tricks.sliding_window_view(
        series.to_numpy(), LOOKBACK + HORIZON
    )
    starts = np.arange(LOOKBACK, len(series) - HORIZON + 1)
    complete = np.isfinite(windows).all(axis=1)
    stamp = pd.Timestamp(date) + pd.Timedelta(minutes=30 * slot)
    now = series.index.get_loc(stamp)
    assert np.isfinite(windows[now - LOOKBACK, :LOOKBACK]).all()
    eligible = (
        complete & (np.abs(starts % 48 - slot) <= 2) & (starts + HORIZON <= now)
    )
    past = starts[eligible]
    histories = windows[past - LOOKBACK, :LOOKBACK]
    current = windows[now - LOOKBACK, :LOOKBACK]
    scale = max(.2, np.quantile(np.abs(histories), .75))
    distance = (
        np.abs(histories - current) @ np.array([.15, .20, .25, .40]) / scale
        + .07 * ((series.index[past].dayofweek >= 5) != (stamp.dayofweek >= 5))
    )
    ranked = past[np.argsort(distance, kind="stable")]
    ranked_values = windows[ranked - LOOKBACK, LOOKBACK:]
    # Preserve the best-ranked origin of every exactly unique trajectory.
    _, first = np.unique(ranked_values, axis=0, return_index=True)
    ranked = ranked[np.sort(first)]
    assert len(ranked) >= max(PATH_COUNTS)
    chosen = ranked[:max(PATH_COUNTS)]
    assert (chosen + HORIZON - 1 < now).all()
    targets = series.index[now:now + HORIZON].to_numpy()
    return ranked, chosen, windows[chosen - LOOKBACK, LOOKBACK:] * SCALE, targets, now


def cvar_premium(loss):
    """Independent upper-tail value through the Rockafellar–Uryasev threshold."""
    k = int(np.ceil(len(loss) * TAIL_MASS)) - 1
    upper_quantile = np.sort(loss)[::-1][k]
    return upper_quantile + np.maximum(loss - upper_quantile, 0.).mean() / TAIL_MASS


def physical_score(window, plan):
    """Run outside the timed region. Score explicit charge/discharge economically."""
    assert plan.shape == (window.h, 3)
    assert np.isfinite(plan).all()
    charge, discharge, energy = plan.T
    np.testing.assert_allclose(
        energy, window.initial + DT * np.cumsum(ETA * charge - discharge / ETA),
        atol=2e-6, rtol=0,
    )
    assert min(charge.min(), discharge.min()) >= -2e-6
    assert max(charge.max(), discharge.max()) <= POWER + 2e-5
    assert np.minimum(charge, discharge).max() <= 1e-7
    assert energy.min() >= .1 * window.capacity - 2e-5
    assert energy.max() <= .9 * window.capacity + 2e-5
    receipt = window.net + charge - discharge
    purchase = np.maximum(receipt, 0.)
    sale = np.maximum(-receipt, 0.)
    energy_risk = DT * np.sum(sale + np.maximum(receipt - window.limit, 0.), axis=1)
    peak_risk = sale[:, :PEAK_STEPS].max(axis=1)
    return (
        DT * (purchase @ window.prices - EXPORT_PRICE * sale.sum(axis=1)).mean()
        + DT * THROUGHPUT_WEIGHT * (charge + discharge).sum()
        + TERMINAL_WEIGHT * abs(energy[-1] - window.capacity / 2)
        + EXPECTED_LOSS_WEIGHT * energy_risk.mean()
        + CVAR_WEIGHT * cvar_premium(energy_risk)
        + PEAK_WEIGHT * cvar_premium(peak_risk)
    )


def evaluate(panel, targets, methods, budget):
    by_method = {}
    for method in methods:
        start = perf_counter()
        window = Window.make(panel, targets, INITIAL, CAPACITY, LIMIT)
        if method == "matrix_adaptive":
            result = extensive_solve(window, method=method, budget=budget, start=start)
        elif method == "lazy_hull":
            from lazy_marginal import lazy_hull
            result = lazy_hull(window, budget=budget, start=start)
        else:
            result = block_solver(window, method=method, budget=budget, start=start)
        elapsed = perf_counter() - start
        score = physical_score(window, result.plan)
        np.testing.assert_allclose(score, result.objective, rtol=2e-13, atol=5e-9)
        strict_within = bool(result.tight and elapsed <= budget)
        by_method[method] = dict(
            method=method, measured_wall_s=elapsed, internal_wall_s=result.elapsed,
            solver_s=result.solver_seconds, deadline_s=budget, tight=result.tight,
            strict_within=strict_within, calls=result.calls, rows=result.rows,
            columns=result.columns, paths_loaded=result.cuts if method != "matrix_adaptive" else len(panel),
            upper=result.objective, lower=result.bound, gap=result.objective - result.bound,
            independent_objective=score, status=result.status,
        )
    # Every independently feasible schedule is an upper bound for every arm's model.
    min_upper = min(row["upper"] for row in by_method.values())
    max_lower = max(row["lower"] for row in by_method.values())
    assert max_lower <= min_upper + 1e-4, by_method
    for row in by_method.values():
        row["shared_lower"] = max_lower
        row["shared_upper"] = min_upper
        row["upper_excess_over_best_physical"] = row["upper"] - min_upper
        yield row


def summarize(rows, outdir):
    data = pd.DataFrame(rows)
    lines = []
    for (paths, site, method), group in data.groupby(["paths", "site", "method"]):
        elapsed = group.measured_wall_s
        lines.append(dict(
            paths=paths, site=site, method=method, instances=len(group),
            strict_observed=int(group.strict_within.sum()), tight=int(group.tight.sum()),
            late=int((elapsed > group.deadline_s).sum()),
            time_p50=elapsed.median(), time_p95=elapsed.quantile(.95),
            time_p99=elapsed.quantile(.99), time_max=elapsed.max(),
            gap_median=group.gap.median(), rows_median=group.rows.median(),
            paths_loaded_median=group.paths_loaded.median(),
        ))
    pd.DataFrame(lines).to_csv(outdir / "scenario_scale_summary.csv", index=False)
    key = ["site", "origin", "paths"]
    pair = data.pivot(index=key, columns="method", values="strict_within")
    time = data.pivot(index=key, columns="method", values="measured_wall_s")
    print(pd.DataFrame(lines).round(4).to_string(index=False))
    candidates = ("path_hull", "lazy_hull") if "lazy_hull" in pair else ("path_hull",)
    for candidate in candidates:
        for base in ("matrix_adaptive", "hull_full", "path_hull"):
            if candidate == base:
                continue
            both = pair[base] & pair[candidate]
            print(candidate, "vs", base, "wins/losses",
                  int((~pair[base] & pair[candidate]).sum()),
                  int((pair[base] & ~pair[candidate]).sum()),
                  "common timely certificates", int(both.sum()),
                  "median speed ratio on common",
                  float((time.loc[both, base] / time.loc[both, candidate]).median()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=1.25)
    parser.add_argument("--outdir", type=Path, default=HERE)
    parser.add_argument("--holdout-lazy", action="store_true",
                        help="Test lazy marginal supports in the six dates after its pilot.")
    args = parser.parse_args()
    if args.holdout_lazy and args.outdir == HERE:
        parser.error("Provide a separate --outdir for the marginal-support holdout.")
    methods = METHODS + ("lazy_hull",) if args.holdout_lazy else METHODS
    dates = DATES[1:] if args.holdout_lazy else DATES
    args.outdir.mkdir(exist_ok=True, parents=True)
    rows = []
    print(f"HiGHS {highspy.Highs().version()}; sequential measurements", flush=True)
    with (
        (args.outdir / "scenario_scale_windows.csv").open("w", newline="") as windows_file,
        (args.outdir / "scenario_scale_history.csv").open("w", newline="") as histories_file,
        (args.outdir / "scenario_scale_results.csv").open("w", newline="") as results_file,
    ):
        windows_writer = histories_writer = results_writer = None
        arm_offset = 0
        for site in "fc":
            series = complete_series(site)
            for date in dates:
                for slot in ISSUE_SLOTS:
                    ranked, chosen, panel, targets, now = choose_paths(series, date, slot)
                    origin = series.index[now]
                    if histories_writer is None:
                        histories_writer = csv.writer(histories_file)
                        histories_writer.writerow([
                            "site", "origin", "rank", "historical_origin", "historical_last", "slot_offset",
                        ])
                    for i, k in enumerate(chosen):
                        histories_writer.writerow([
                            site, origin, i + 1, series.index[k],
                            series.index[k + HORIZON - 1], int(k % 48) - slot,
                        ])
                    histories_file.flush()
                    for paths in PATH_COUNTS:
                        past = chosen[:paths]
                        _, counts = np.unique(
                            series.index[past].normalize().to_numpy(), return_counts=True
                        )
                        record = dict(
                            site=site, origin=origin, paths=paths, eligible_unique=len(ranked),
                            first_history=series.index[past.min()],
                            last_history=series.index[past.max() + HORIZON - 1],
                            distinct_historical_origins_days=len(counts),
                            origin_day_kish_ess=paths**2 / np.sum(counts**2),
                            max_within_day_paths=int(max(counts)),
                            same_clock_paths=int(np.sum(past % 48 == slot)),
                            physical_limit_kw=LIMIT / SCALE,
                            input_low_kw=panel[:paths].min() / SCALE,
                            input_high_kw=panel[:paths].max() / SCALE,
                            paths_with_idle_import_overflow=int(np.any(panel[:paths] > LIMIT, axis=1).sum()),
                            paths_with_idle_reverse=int(np.any(panel[:paths] < 0, axis=1).sum()),
                        )
                        if windows_writer is None:
                            windows_writer = csv.DictWriter(windows_file, fieldnames=record.keys())
                            windows_writer.writeheader()
                        windows_writer.writerow(record)
                        windows_file.flush()
                        order = methods[arm_offset:] + methods[:arm_offset]
                        arm_offset = (arm_offset + 1) % len(methods)
                        batch = []
                        for result in evaluate(panel[:paths], targets, order, args.budget):
                            line = dict(site=site, origin=origin, paths=paths, **result)
                            if results_writer is None:
                                results_writer = csv.DictWriter(results_file, fieldnames=line.keys())
                                results_writer.writeheader()
                            results_writer.writerow(line)
                            rows.append(line)
                            batch.append(f'{result["method"]} {result["measured_wall_s"]:.3f}s {int(result["strict_within"])}')
                        results_file.flush()
                        print(site, origin, paths, "  ".join(batch), flush=True)
    summarize(rows, args.outdir)


if __name__ == "__main__":
    main()
