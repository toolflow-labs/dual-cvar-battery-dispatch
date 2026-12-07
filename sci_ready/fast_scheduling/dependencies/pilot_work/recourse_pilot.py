"""Paired rolling C4 pilot with an optional, once-revealed causal branch."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

DT = 0.5
POWER = 100.0
MIN_ENERGY = 20.0
MAX_ENERGY = 180.0
REFERENCE_ENERGY = 100.0
EFFICIENCY = 0.95
IMPORT_LIMIT = 353.4
EXPORT_PRICE = 0.2
THROUGHPUT_WEIGHT = 0.02
TERMINAL_WEIGHT = 0.05
EXPECTED_LOSS_WEIGHT = 4.0
CVAR_WEIGHT = 3.0
TAIL_MASS = 0.05


def buy_tariff(targets):
    hours = pd.DatetimeIndex(targets).hour.to_numpy()
    return np.where((hours >= 17) & (hours < 21), 1.5, 1.0)


def branch_groups(scenarios, point, reveal):
    # At the first branched action, intervals 0 through reveal-1 have ended.
    history = (scenarios[:, :reveal] - point[:reveal]).mean(axis=1)
    return (history > np.median(history)).astype(int)


class MatrixBuilder:
    def __init__(self):
        self.lower, self.upper, self.cost, self.integer = [], [], [], []
        self.row, self.col, self.coef = [], [], []
        self.row_lower, self.row_upper = [], []

    def variable(self, lower=0.0, upper=np.inf, cost=0.0, integer=False):
        index = len(self.cost)
        self.lower.append(lower)
        self.upper.append(upper)
        self.cost.append(cost)
        self.integer.append(highspy.HighsVarType.kInteger if integer else highspy.HighsVarType.kContinuous)
        return index

    def constraint(self, entries, lower=-np.inf, upper=np.inf):
        index = len(self.row_lower)
        for col, coef in entries:
            self.row.append(index)
            self.col.append(col)
            self.coef.append(coef)
        self.row_lower.append(lower)
        self.row_upper.append(upper)

    def build(self, offset):
        sparse = csr_matrix((self.coef, (self.row, self.col)), shape=(len(self.row_lower), len(self.cost)))
        lp = highspy.HighsLp()
        lp.num_col_ = sparse.shape[1]
        lp.num_row_ = sparse.shape[0]
        lp.col_cost_ = np.asarray(self.cost)
        lp.col_lower_ = np.asarray(self.lower)
        lp.col_upper_ = np.asarray(self.upper)
        lp.row_lower_ = np.asarray(self.row_lower)
        lp.row_upper_ = np.asarray(self.row_upper)
        lp.integrality_ = self.integer
        lp.offset_ = float(offset)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = sparse.indptr
        lp.a_matrix_.index_ = sparse.indices
        lp.a_matrix_.value_ = sparse.data
        return lp


@dataclass
class Result:
    power: float
    energy: float
    objective: float
    lower_bound: float
    seconds: float
    status: str
    group_count: int
    charge_path: np.ndarray
    discharge_path: np.ndarray
    energy_path: np.ndarray


def solve_window(scenarios, point, timestamps, start_energy, *, reveal=None, fixed_power=None, time_limit=10.0,
                 peak_weight=0.0, guard_quantile=None, battery_added_peak=False, peak_steps=None,
                 peak_top_k=1, soft_guard_weight=0.0, correct_surplus_losses=False, mip_rel_gap=1e-5,
                 energy_capacity=200.0, attributable_weight=0.0, attributable_scenarios=None,
                 attributable_steps=8):
    count, horizon = scenarios.shape
    if not np.isfinite(energy_capacity) or energy_capacity <= 0:
        raise ValueError("Storage energy capacity must be finite and positive")
    minimum = energy_capacity * 0.10
    maximum = energy_capacity * 0.90
    midpoint = energy_capacity * 0.50
    if not 0 < TAIL_MASS < 1 or not minimum - 1e-6 <= start_energy <= maximum + 1e-6:
        raise ValueError("Invalid tail mass or storage state")
    if reveal is not None and not 1 <= reveal < horizon:
        raise ValueError("The branch must follow the common first action and precede window end")
    if not np.isfinite(peak_weight) or peak_weight < 0:
        raise ValueError("The export peak risk weight must be finite and nonnegative")
    if battery_added_peak and not peak_weight:
        raise ValueError("The battery-added peak term requires a positive risk weight")
    if guard_quantile is not None and not 0 < guard_quantile < 1:
        raise ValueError("The discharge guard quantile must be in (0, 1)")
    if soft_guard_weight < 0 or (soft_guard_weight and guard_quantile is None):
        raise ValueError("The soft guard requires a nonnegative weight and an issued discharge quantile")
    peak_steps = horizon if peak_steps is None else peak_steps
    if not 1 <= peak_top_k <= peak_steps <= horizon:
        raise ValueError("Invalid peak risk horizon or number of high intervals")
    if not np.isfinite(attributable_weight) or attributable_weight < 0:
        raise ValueError("The attributed reverse risk weight must be finite and nonnegative")
    if attributable_weight:
        if not 1 <= attributable_steps <= horizon:
            raise ValueError("Invalid attributable risk horizon")
        if attributable_scenarios is None:
            attributable_scenarios = scenarios
        attributable_scenarios = np.asarray(attributable_scenarios, dtype=float)
        if attributable_scenarios.shape != scenarios.shape or not np.isfinite(attributable_scenarios).all():
            raise ValueError("Safety scenarios must align with the native samples")
    groups = np.zeros(count, dtype=int) if reveal is None else branch_groups(scenarios, point, reveal)
    members = np.bincount(groups)
    num_groups = len(members)
    split = horizon if num_groups == 1 else reveal
    weight = 1.0 / count
    scenario_mean = scenarios.mean(axis=0)
    guard_caps = np.full(horizon, POWER)
    if guard_quantile is not None:
        # Keep the issued constraint identical in every branch and the shared plan.
        # Use the uncompressed sample to preserve duplicate-scenario weights.
        guard_caps = np.clip(np.quantile(scenarios, guard_quantile, axis=0, method="inverted_cdf"), 0, POWER)
    discharge_caps = np.full(horizon, POWER) if soft_guard_weight else guard_caps
    # Sampling with replacement creates identical rows. Their weights add exactly.
    keys_for_duplicates = (np.column_stack((scenarios, attributable_scenarios[:, :attributable_steps]))
                           if attributable_weight else scenarios)
    _, first_indices, occurrences = np.unique(keys_for_duplicates, axis=0, return_index=True, return_counts=True)
    scenarios = scenarios[first_indices]
    if attributable_weight:
        attributable_scenarios = attributable_scenarios[first_indices]
    groups = groups[first_indices]
    buy = buy_tariff(timestamps)
    model = MatrixBuilder()
    keys = {}
    initial = model.variable(start_energy, start_energy)
    # The vector stored at each policy node is charge, discharge, end energy.
    for h in range(horizon):
        for g in range(1 if h < split else num_groups):
            probability = 1.0 if h < split else members[g] * weight
            charge = model.variable(0, POWER, DT * probability * (buy[h] + THROUGHPUT_WEIGHT))
            discharge_cap = discharge_caps[h]
            discharge = model.variable(0, discharge_cap, DT * probability * (-buy[h] + THROUGHPUT_WEIGHT))
            end_energy = model.variable(minimum, maximum)
            keys[g, h] = (charge, discharge, end_energy)
            previous = initial if h == 0 else keys[g if h - 1 >= split else 0, h - 1][2]
            model.constraint([(end_energy, 1), (previous, -1), (charge, -DT * EFFICIENCY),
                              (discharge, DT / EFFICIENCY)], lower=0, upper=0)
            if discharge_cap > 0:
                mode = model.variable(0, 1, integer=True)
                model.constraint([(charge, 1), (mode, -POWER)], upper=0)
                model.constraint([(discharge, 1), (mode, discharge_cap)], upper=discharge_cap)
            if soft_guard_weight and guard_caps[h] < POWER:
                violation = model.variable(cost=DT * probability * soft_guard_weight)
                model.constraint([(discharge, 1), (violation, -1)], upper=guard_caps[h])
            if h == horizon - 1:
                deviation = model.variable(cost=TERMINAL_WEIGHT * probability)
                model.constraint([(deviation, 1), (end_energy, -1)], lower=-midpoint)
                model.constraint([(deviation, 1), (end_energy, 1)], lower=midpoint)
    if fixed_power is not None:
        charge, discharge, _ = keys[0, 0]
        model.constraint([(charge, 1), (discharge, -1)], lower=fixed_power, upper=fixed_power)
    threshold = model.variable(cost=CVAR_WEIGHT)
    peak_threshold = model.variable(cost=peak_weight) if peak_weight else None
    attribution_threshold = model.variable(cost=attributable_weight) if attributable_weight else None
    for s, g in enumerate(groups):
        mass = occurrences[s] * weight
        tail = model.variable(cost=CVAR_WEIGHT * mass / TAIL_MASS)
        tail_entries = [(tail, 1), (threshold, 1)]
        peak_tail = model.variable(cost=peak_weight * mass / TAIL_MASS) if peak_weight else None
        attribution_tail = (model.variable(cost=attributable_weight * mass / TAIL_MASS)
                            if attributable_weight else None)
        if peak_weight and peak_top_k > 1:
            within_window_cutoff = model.variable()
            peak_entries = [(peak_tail, 1), (peak_threshold, 1), (within_window_cutoff, -1)]
        for h, net in enumerate(scenarios[s]):
            charge, discharge, _ = keys[g if h >= split else 0, h]
            # Trading = buy * grid + (buy - sell) * positive_part(-grid).
            # The original export target is zero, so export doubles as its exceedance.
            if net - POWER < 0:
                export = model.variable(cost=DT * mass * (buy[h] - EXPORT_PRICE + EXPECTED_LOSS_WEIGHT))
                model.constraint([(export, 1), (charge, 1), (discharge, -1)], lower=-net)
                tail_entries.append((export, -DT))
                if peak_weight and h < peak_steps:
                    baseline_export = max(-net, 0) if battery_added_peak else 0
                    if peak_top_k == 1:
                        model.constraint([(peak_tail, 1), (peak_threshold, 1), (export, -1)], lower=-baseline_export)
                    else:
                        excess_peak = model.variable()
                        model.constraint([(excess_peak, 1), (within_window_cutoff, 1), (export, -1)],
                                         lower=-baseline_export)
                        peak_entries.append((excess_peak, -1 / peak_top_k))
            if net + POWER > IMPORT_LIMIT:
                excess = model.variable(cost=DT * mass * EXPECTED_LOSS_WEIGHT)
                model.constraint([(excess, 1), (charge, -1), (discharge, 1)], lower=net - IMPORT_LIMIT)
                tail_entries.append((excess, -DT))
            if correct_surplus_losses and net < 0:
                # Restore energy dissipated by conversion during forecast surplus to the risk accounting.
                for variable, coefficient in ((charge, DT * (1 - EFFICIENCY)),
                                              (discharge, DT * (1 / EFFICIENCY - 1))):
                    tail_entries.append((variable, -coefficient))
                    model.cost[variable] += mass * EXPECTED_LOSS_WEIGHT * coefficient
            if attributable_weight and h < attributable_steps:
                # Added export = positive_part(discharge - charge - positive_part(net)).
                native_load = max(0, attributable_scenarios[s, h])
                if native_load < POWER:
                    model.constraint([(attribution_tail, 1), (attribution_threshold, 1), (charge, 1),
                                      (discharge, -1)], lower=-native_load)
        model.constraint(tail_entries, lower=0)
        if peak_weight and peak_top_k > 1:
            model.constraint(peak_entries, lower=0)

    solver = highspy.Highs()
    for key, value in dict(output_flag=False, threads=1, random_seed=2026, time_limit=time_limit,
                           mip_rel_gap=mip_rel_gap, mip_abs_gap=0.002, mip_feasibility_tolerance=1e-7).items():
        if solver.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {key}")
    offset = DT * np.sum(scenario_mean * buy)
    solver.passModel(model.build(offset))
    started = perf_counter()
    solver.run()
    seconds = perf_counter() - started
    solution = solver.getSolution()
    status = solver.modelStatusToString(solver.getModelStatus())
    if not solution.value_valid:
        raise RuntimeError(f"No feasible incumbent: {status}")
    values = np.asarray(solution.col_value)
    info = solver.getInfo()
    trajectories = np.asarray([[values[list(keys[g if h >= split else 0, h])]
                                for h in range(horizon)] for g in range(num_groups)])
    charge, discharge, energy = trajectories.transpose(2, 0, 1)
    first = values[keys[0, 0][0]] - values[keys[0, 0][1]]
    initial_column = np.full((num_groups, 1), start_energy)
    energy_path = np.concatenate([initial_column, energy], axis=1)
    dynamics = np.diff(energy_path) - DT * (EFFICIENCY * charge - discharge / EFFICIENCY)
    assert np.max(np.abs(dynamics)) < 1e-5 and np.max(np.minimum(charge, discharge)) < 1e-6
    assert np.max(discharge - discharge_caps) < 1e-6
    assert energy.min() >= minimum - 1e-6 and energy.max() <= maximum + 1e-6
    if fixed_power is not None:
        assert abs(first - fixed_power) < 1e-5
    return Result(float(first), float(energy[0, 0]), float(info.objective_function_value),
                  float(info.mip_dual_bound), seconds, status, num_groups, charge, discharge, energy_path)


def run_day(data, day, start, steps, count, reveal, time_limit, fixed_checks, *,
            peak_weight=0.0, guard_quantile=None, battery_added_peak=False, verbose=True):
    target_times = data["target_time"]
    first_targets = target_times[:, 0]
    match = np.flatnonzero(first_targets == np.datetime64(f"{day}T{start}"))
    if len(match) != 1:
        raise ValueError(f"No unique first target for {day} {start}")
    initial = int(match[0])
    assert np.all(np.diff(first_targets[initial:initial + steps]) == np.timedelta64(30, "m"))
    energy = {"shared": REFERENCE_ENERGY, "recourse": REFERENCE_ENERGY}
    rows = []
    checks = []
    options = dict(time_limit=time_limit, peak_weight=peak_weight, guard_quantile=guard_quantile,
                   battery_added_peak=battery_added_peak)
    for k in range(steps):
        i = initial + k
        scenario = data["scenario_kw"][i, :count]
        point, times = data["point_kw"][i], target_times[i]
        actual = float(data["actual_kw"][i])
        results = {}
        for policy in energy:
            result = solve_window(scenario, point, times, energy[policy],
                                  reveal=reveal if policy == "recourse" else None, **options)
            results[policy] = result
            grid = actual + result.power
            rows.append(dict(day=day, timestamp=pd.Timestamp(times[0]), controller=policy, step=k,
                             actual_net_kw=actual, first_power_kw=result.power, start_energy_kwh=energy[policy],
                             end_energy_kwh=result.energy, grid_kw=grid, export_kwh=DT * max(-grid, 0),
                             import_kwh=DT * max(grid, 0), throughput_kwh=DT * abs(result.power),
                             trading_index=DT * (buy_tariff(times)[0] * max(grid, 0) - EXPORT_PRICE * max(-grid, 0)),
                             objective=result.objective, lower_bound=result.lower_bound, solve_s=result.seconds,
                             solver_status=result.status, groups=result.group_count))
        if abs(energy["shared"] - energy["recourse"]) < 1e-5:
            matched = results["recourse"]
        else:
            matched = None
        if fixed_checks and matched is None and k < 8 and (k % 2 == 0 or len(checks) < 2):
            matched = solve_window(scenario, point, times, energy["shared"], reveal=reveal, **options)
        if matched is not None:
            null = results["shared"]
            entry = dict(day=day, timestamp=pd.Timestamp(times[0]), shared_energy_kwh=energy["shared"],
                         shared_power_kw=null.power, recourse_power_kw=matched.power,
                         shared_obj=null.objective, recourse_obj=matched.objective,
                         shared_lb=null.lower_bound, recourse_lb=matched.lower_bound,
                         fixed_obj=np.nan, fixed_lb=np.nan)
            if matched.lower_bound > null.objective + 0.005:
                raise RuntimeError("Recourse could not embed the common trajectory")
            if fixed_checks and abs(matched.power - null.power) > 1 and len(checks) < 8:
                fixed = solve_window(scenario, point, times, energy["shared"], reveal=reveal,
                                     fixed_power=null.power, **options)
                entry.update(fixed_obj=fixed.objective, fixed_lb=fixed.lower_bound)
            checks.append(entry)
        for policy, result in results.items():
            energy[policy] = result.energy
        if verbose:
            print(f"{day} {str(pd.Timestamp(times[0]))[11:16]}  "
                  f"shared {results['shared'].power:+.2f}  recourse {results['recourse'].power:+.2f}", flush=True)
    return rows, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument("--start", default="08:00")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--reveal", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--fixed-checks", action="store_true")
    parser.add_argument("--peak-weight", type=float, default=0.0)
    parser.add_argument("--guard-quantile", type=float)
    parser.add_argument("--battery-added-peak", action="store_true")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as bundle:
        data = {key: bundle[key] for key in ("scenario_kw", "point_kw", "actual_kw", "target_time")}
    if not 1 <= args.scenarios <= data["scenario_kw"].shape[1]:
        parser.error("Requested scenario count is unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    for day in args.days:
        rows, checks = run_day(data, day, args.start, args.steps, args.scenarios, args.reveal,
                               args.time_limit, args.fixed_checks, peak_weight=args.peak_weight,
                               guard_quantile=args.guard_quantile, battery_added_peak=args.battery_added_peak)
        for label, records in (("rolling", rows), ("same_soc", checks)):
            with (args.output / f"{day}_{label}.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
