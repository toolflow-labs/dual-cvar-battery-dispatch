"""Test which risk signals are present in metered replay without timing optimization."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/coords"))
from run_coords import EXPLICIT, common, load_transform, settings
import run_coords
import cut_dispatch
from cut_dispatch import Window
import native_pipeline
import prefix_direct
import scenario_scale
from common_panel import write_jobs
from numerical import SafeStagePool
from panel import POWER_SCALE, SOFT_IMPORT

WEIGHTS = {
    "dual": (cut_dispatch.CVAR_WEIGHT, cut_dispatch.PEAK_WEIGHT),
    "energy_only": (cut_dispatch.CVAR_WEIGHT, 0.),
    "peak_only": (0., cut_dispatch.PEAK_WEIGHT),
}
MODULES = (cut_dispatch, native_pipeline, prefix_direct, scenario_scale)
OFFLINE_BUDGET = 3.


def loss_values(grid, limit):
    reverse = np.maximum(-grid, 0.)
    excess = np.maximum(grid - limit, 0.)
    return cut_dispatch.DT * np.sum(reverse + excess, axis=-1), reverse[..., :cut_dispatch.PEAK_STEPS].max(axis=-1)


def tail_set(x):
    if x.max() <= 1e-8:
        return set()
    return set(np.flatnonzero(cut_dispatch.tail_weights(x) > 0.))


def full_solution(window, kind):
    with ExitStack() as stack:
        for module in MODULES:
            for label, coefficient in zip(("CVAR_WEIGHT", "PEAK_WEIGHT"), WEIGHTS[kind], strict=True):
                stack.enter_context(patch.object(module, label, coefficient))
        stack.enter_context(patch.object(prefix_direct, "PrefixStagePool", SafeStagePool))
        stack.enter_context(settings(EXPLICIT, window.h))
        result = common.solve(window, budget=OFFLINE_BUDGET, method=EXPLICIT)
        upper = scenario_scale.physical_score(window, result.plan)
        np.testing.assert_allclose(upper, result.objective, rtol=0., atol=8e-8)
    return result


def evaluate(task):
    sample, origin, forecast, times, actual, limit, scale = task
    window = Window.make(forecast, times, 100., limit=limit)
    rows = []
    for kind in ("idle", *WEIGHTS):
        if kind == "idle":
            plan = window.idle()
            tight = None
            terminal_gap = None
        else:
            result = full_solution(window, kind)
            plan, tight, terminal_gap = result.plan, result.tight, result.objective - result.bound
        battery = plan[:, 0] - plan[:, 1]
        energy, peak = loss_values(forecast + battery, limit)
        measured_energy, measured_peak = loss_values(actual * scale + battery, limit)
        energy_set, peak_set = tail_set(energy), tail_set(peak)
        common_tail = len(energy_set & peak_set) / len(energy_set | peak_set) if energy_set and peak_set else np.nan
        rows.append(dict(
            sample=sample, origin=origin, policy=kind, paths=len(forecast), exact=tight, gap=terminal_gap,
            energy_cvar=(cut_dispatch.tail_weights(energy) @ energy) / scale,
            peak_cvar=(cut_dispatch.tail_weights(peak) @ peak) / scale,
            eval_energy=measured_energy / scale, eval_peak=measured_peak / scale,
            shared_tail_jaccard=common_tail, energy_tail_positive=bool(energy_set), peak_tail_positive=bool(peak_set),
            eval_plan_method="same_open_loop_plan_on_recorded_day",
        ))
    return rows


def planned_panel():
    for path in sorted((HERE / "panel").glob("*.npz")):
        is_ausgrid = path.stem.startswith("ausgrid")
        is_strict = path.stem.startswith("raw_")
        if not (is_ausgrid or is_strict):
            continue
        if not path.stem.endswith("_800"):
            continue
        with np.load(path, allow_pickle=False) as data:
            origins = data["origins"]
            paths = data["panel"]
            targets = data["target"]
            actuals = data["actual"]
            limits = data["limit"] if is_ausgrid else np.full(len(paths), SOFT_IMPORT * POWER_SCALE)
        for index, origin in enumerate(origins):
            yield (path.stem, str(origin), paths[index], targets[index], actuals[index], float(limits[index]),
                   1. if is_ausgrid else POWER_SCALE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=3.)
    args = parser.parse_args()
    global OFFLINE_BUDGET
    OFFLINE_BUDGET = args.budget
    common.SCAN = common.load_library(args.library)
    run_coords.TRANSFORM = load_transform(args.transform)
    cases = list(planned_panel())
    assert cases
    write_jobs(args.out, cases, evaluate, args.cpus)
    data = pd.read_csv(args.out)
    stats = data.groupby(["sample", "policy"], as_index=False).agg(
        windows=("origin", "size"), certificate=("exact", "sum"),
        energy_cvar=("energy_cvar", "mean"), peak_cvar=("peak_cvar", "mean"),
        measured_energy=("eval_energy", "mean"), measured_peak=("eval_peak", "mean"),
        median_both_tail_jaccard=("shared_tail_jaccard", "median"),
        energy_tail_cases=("energy_tail_positive", "sum"), peak_tail_cases=("peak_tail_positive", "sum"),
    )
    stats.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    print(stats.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
