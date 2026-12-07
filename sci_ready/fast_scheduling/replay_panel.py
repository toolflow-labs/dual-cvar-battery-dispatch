"""Roll physically independent controls and benchmark identical optimization states."""
import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import highspy
import numpy as np
import pandas as pd

from certified_solvers import CAPACITY, REPAIR_BATCH, REPAIR_ROUNDS, METHODS, ROLLING_METHOD, solve
from pilot_work.recourse_pilot import DT, EFFICIENCY, EXPORT_PRICE, buy_tariff

HERE = Path(__file__).resolve().parent
PANEL = {}
INITIAL = CAPACITY / 2
REPLAY_METHODS = ("lp3", "repair", "screen", "warm")
DIAGNOSTIC = (
    ("base", 100, 48, 1.25, REPAIR_BATCH, REPAIR_ROUNDS),
    ("tight_deadline", 100, 48, 0.25, REPAIR_BATCH, REPAIR_ROUNDS),
    ("short_horizon", 100, 24, 1.25, REPAIR_BATCH, REPAIR_ROUNDS),
    ("50_paths", 50, 48, 1.25, REPAIR_BATCH, REPAIR_ROUNDS),
    ("200_paths", 200, 48, 1.25, REPAIR_BATCH, REPAIR_ROUNDS),
    ("one_mode_at_a_time", 100, 48, 1.25, 1, REPAIR_ROUNDS),
    ("six_modes_at_a_time", 100, 48, 1.25, 6, REPAIR_ROUNDS),
)


def load_panel(path):
    with np.load(path, allow_pickle=False) as source:
        PANEL.update({key: source[key] for key in source.files})


def row(method, day, step, state, target, scenarios, actual, buy, budget, experiment,
        batch=REPAIR_BATCH, rounds=REPAIR_ROUNDS, capacity=CAPACITY, seed_plan=None, return_plan=False):
    result = solve(scenarios, target, state, method=method, time_limit=budget, repair_batch=batch,
                   repair_rounds=rounds, capacity=capacity, seed_plan=seed_plan)
    charge, discharge, energy = result.plan[0]
    meter = actual + charge - discharge
    reverse = max(0, -meter)
    purchased = max(0, meter)
    record = dict(experiment=experiment, day=day, step=step, timestamp=pd.Timestamp(target[0]),
                method=method, before_kwh=state, after_kwh=energy, net_load_kw=actual,
                battery_kw=charge-discharge, pcc_kw=meter, import_kw=purchased, export_kw=reverse,
                added_kw=max(0, reverse-max(0, -actual)), throughput_kwh=DT*(charge+discharge),
                trading_index=DT*(purchased*buy-EXPORT_PRICE*reverse), objective=result.objective,
                lower=result.lower, gap_pct=result.relative_gap, tight=result.tight, elapsed=result.elapsed,
                solver_seconds=result.solver_seconds, deadline_s=budget, deadline_met=result.elapsed <= budget,
                status=result.status, calls=result.calls, nodes=result.nodes, modes=result.modes,
                first_conflicts=result.initial_conflicts, promoted=result.promoted,
                before_repair=result.before_repair, lower_before_repair=result.lower_before_repair,
                horizon=len(target), paths=len(scenarios), repair_batch=batch)
    return (record, result.plan) if return_plan else record


def day_replay(job):
    day, budget, arms, steps, folder = job
    states = dict.fromkeys(arms, INITIAL)
    seed_plan = None
    target = PANEL["target"][day]
    actual = PANEL["actual"][day]
    prices = buy_tariff(target[:, 0])
    c4 = PANEL["c4"][day]
    rows = []
    for step in range(steps):
        # Rotate order to balance timing warmup and deviations under concurrent simulation.
        offset = (step + day) % len(arms)
        for method in arms[offset:] + arms[:offset]:
            item, plan = row(method, day, step, states[method], target[step], c4[step], actual[step], prices[step],
                             budget, "replay", seed_plan=seed_plan if method == ROLLING_METHOD else None,
                             return_plan=True)
            if method == ROLLING_METHOD:
                seed_plan = np.vstack((plan[1:], [0., 0., plan[-1, 2]]))
            states[method] = item["after_kwh"]
            rows.append(item)
    frame = pd.DataFrame(rows)
    for name, group in frame.groupby("method"):
        np.testing.assert_allclose(group.before_kwh.to_numpy()[1:], group.after_kwh.to_numpy()[:-1], atol=1e-7,
                                   rtol=0, err_msg=name)
    frame.to_csv(folder / f"day_{day:02d}.csv", index=False)
    return str(frame.timestamp.iloc[0].date()), len(frame)


def paired_day(job):
    day, folder, requested_methods = job
    rows = []
    for extra_index, step in enumerate(PANEL["extra_step"]):
        state = INITIAL
        target = PANEL["target"][day, step]
        prices = buy_tariff(target)
        c4 = PANEL["c4"][day, step]
        actual = PANEL["actual"][day, step]
        for name, paths, horizon, budget, batch, rounds in DIAGNOSTIC:
            choices = tuple(method for method in requested_methods
                            if batch == REPAIR_BATCH or method in {"repair", "screen"})
            if not choices:
                continue
            offset = (day + extra_index) % len(choices)
            scenarios = c4[:paths]
            if paths > len(c4):
                scenarios = np.vstack((c4, PANEL["c4_extra"][day, extra_index]))
            for method in choices[offset:] + choices[:offset]:
                rows.append(row(method, day, step, state, target[:horizon], scenarios[:, :horizon],
                                actual, prices[0], budget, name, batch, rounds))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / f"day_{day:02d}.csv", index=False)
    return str(frame.timestamp.iloc[0].date()), len(frame)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("replay", "paired"))
    parser.add_argument("--panel", type=Path, default=HERE / "panel/site2.npz")
    parser.add_argument("--output", type=Path, help="Explicit output directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=float, default=1.25)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--days", type=int, nargs="+", default=range(12))
    parser.add_argument("--methods", choices=(*METHODS, ROLLING_METHOD), nargs="+")
    return parser.parse_args()


def main():
    args = options()
    folder = args.output or HERE / args.run
    folder.mkdir(parents=True, exist_ok=True)
    cpu_name = next(
        (line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), platform.processor(),
    )
    (folder / "runtime.json").write_text(json.dumps({
        "clock": "wall seconds, tariff/model/sparse assembly/HiGHS/physical scoring",
        "affinity": sorted(os.sched_getaffinity(0)), "cpu": cpu_name, "highs": highspy.Highs().version(),
        "python": platform.python_version(), "os": platform.platform(), "workers": args.workers,
        "numpy": np.__version__, "pandas": pd.__version__,
    }, indent=2) + "\n")
    if args.run == "replay":
        runner = day_replay
        jobs = [(day, args.limit, tuple(args.methods or REPLAY_METHODS), args.steps, folder) for day in args.days]
    else:
        if args.methods and ROLLING_METHOD in args.methods:
            raise ValueError("Previous-MPC-plan warm start applies only to closed-loop replay")
        runner = paired_day
        jobs = [(day, folder, tuple(args.methods or METHODS)) for day in args.days]
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=load_panel, initargs=(args.panel,)) as executor:
        for day, rows in executor.map(runner, jobs):
            print(f"{day}: {rows} rows, cumulative {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
