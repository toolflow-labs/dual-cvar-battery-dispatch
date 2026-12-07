"""Fixed-budget, original-distribution tests of risk-aware scenario reduction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from multiprocessing import current_process
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import highspy
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT / "deadline_round/strengthened")]

from common_panel import frozen_cases
from paired_soc import add_soc_bounds, replay
from cut_dispatch import (
    CVAR_WEIGHT, DT, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS,
    PEAK_WEIGHT, POWER, TAIL_MASS, MatrixBuilder, Window, extensive_solve, highs_model,
    incumbent as reduced_incumbent,
)

METHODS = ("tail_medoids", "iterative_moments", "expanded_moments")


def losses(window, plan):
    """Terms which depend on trajectories, including both scalar risk losses."""
    grid = window.net + plan[:, 0] - plan[:, 1]
    reverse = np.maximum(-grid, 0.)
    excess = np.maximum(grid - window.limit, 0.)
    energy = DT * (reverse + excess).sum(axis=1)
    peak = reverse[:, :min(window.h, PEAK_STEPS)].max(axis=1)
    trade = DT * (np.maximum(grid, 0.) @ window.prices - EXPORT_PRICE * reverse.sum(axis=1))
    return np.column_stack((trade + EXPECTED_LOSS_WEIGHT * energy, energy, peak))


def normalize(values):
    scales = np.std(values, axis=0)
    return (values - np.mean(values, axis=0)) / np.maximum(scales, 1e-9)


def tail_groups(values):
    count = int(np.ceil(len(values) * TAIL_MASS - 1e-12))
    groups = np.zeros(len(values), dtype=int)
    thresholds = []
    for flag, cost in enumerate(values[:, 1:].T):
        selected = np.argsort(-cost, kind="stable")[:count]
        groups[selected] |= 1 << flag
        thresholds.append(cost[selected[-1]])
    return groups, thresholds


def allocate(groups, size):
    count = np.bincount(groups, minlength=4)
    target = np.sqrt(count)
    allotted = (count > 0).astype(int)
    for _ in range(size - int(allotted.sum())):
        priority = np.where(allotted < count, target / (allotted + 1), -np.inf)
        allotted[np.argmax(priority)] += 1
    return allotted


def medoid_clusters(points, count):
    """Deterministic farthest-point seeds plus four Lloyd passes."""
    centroid = points.mean(axis=0, keepdims=True)
    representatives = [int(np.argmin(cdist(points, centroid, "sqeuclidean")[:, 0]))]
    closest = np.full(len(points), np.inf)
    for _ in range(count - 1):
        last = points[[representatives[-1]]]
        closest = np.minimum(closest, cdist(points, last, "sqeuclidean")[:, 0])
        closest[representatives] = -1.
        representatives.append(int(np.argmax(closest)))
    centers = points[representatives].copy()
    for _ in range(4):
        label = cdist(points, centers, "sqeuclidean").argmin(axis=1)
        # Give empty groups a distinct seed even if the features are identical.
        label[representatives] = np.arange(count)
        for group in range(count):
            centers[group] = points[label == group].mean(axis=0)
    result = []
    for group in range(count):
        members = np.flatnonzero(label == group)
        nearest = np.argsort(cdist(points[members], centers[[group]], "sqeuclidean")[:, 0],
                             kind="stable")
        result.append(members[nearest])
    return result


def partition(window, costs, k):
    groups, thresholds = tail_groups(costs)
    allocations = allocate(groups, k)
    expected = costs[:, [0, 1, 2]]
    trajectories = normalize(window.net) / np.sqrt(window.h)
    points = np.column_stack((normalize(expected), trajectories))
    clusters = []
    for tail_id, count in enumerate(allocations):
        if count:
            members = np.flatnonzero(groups == tail_id)
            clusters.extend(members[local] for local in medoid_clusters(points[members], count))
    return clusters, thresholds, points


def balance_moments(clusters, values, thresholds, points, allowance):
    """Choose an original path per fixed cluster by minimizing projection mismatch."""
    initial = np.array([group[0] for group in clusters])
    if allowance <= .003:
        return initial, "medoids"
    start = perf_counter()
    expected = values[:, 0]
    energy = CVAR_WEIGHT / TAIL_MASS * np.maximum(values[:, 1] - thresholds[0], 0.)
    peak = PEAK_WEIGHT / TAIL_MASS * np.maximum(values[:, 2] - thresholds[1], 0.)
    moments = np.column_stack((expected, energy, peak))
    scales = np.maximum(np.mean(np.abs(moments), axis=0), 1.)
    moments /= scales
    weights = np.array([len(group) / len(values) for group in clusters])
    master = MatrixBuilder()
    selections = []
    for group, weight in zip(clusters, weights, strict=True):
        loss = cdist(points[group], points[group].mean(axis=0, keepdims=True), "sqeuclidean")[:, 0]
        nominees = [master.variable(0, 1, cost=.001 * weight * distance, integer=True)
                    for distance in loss]
        master.constraint([(col, 1.) for col in nominees], lower=1., upper=1.)
        selections.append(nominees)

    target = moments.mean(axis=0)
    for column in range(moments.shape[1]):
        deviation = master.variable(0, cost=1.)
        equality = [(index, value)
                    for group, cols, mass in zip(clusters, selections, weights, strict=True)
                    for index, value in zip(cols, mass * moments[group, column], strict=True)
                    if abs(value) > 1e-11]
        master.constraint([*equality, (deviation, 1.)], lower=target[column])
        master.constraint([*equality, (deviation, -1.)], upper=target[column])
    solver = highs_model()
    assert solver.passModel(master.build(0.)) == highspy.HighsStatus.kOk
    left = allowance - (perf_counter() - start)
    if left <= .002:
        return initial, "medoids"
    seed_columns = np.concatenate(selections).astype(np.int32)
    seed_values = np.zeros(len(seed_columns))
    seed_values[np.r_[0, np.cumsum([len(group) for group in clusters])[:-1]]] = 1.
    solver.setSolution(len(seed_columns), seed_columns, seed_values)
    solver.setOptionValue("time_limit", left)
    solver.run()
    opt = solver.getSolution()
    if not opt.value_valid:
        return initial, "medoids"
    values = np.array(opt.col_value)
    if any(np.sum(values[cols] > .5) != 1 for cols in selections):
        return initial, "medoids"
    choices = np.array([members[np.argmax(values[cols])]
                        for members, cols in zip(clusters, selections, strict=True)])
    status = solver.modelStatusToString(solver.getModelStatus())
    return choices, status


@dataclass
class VisibleBest:
    window: Window
    start: float
    budget: float
    best: float
    plan: np.ndarray
    release_s: float = 0.
    seen: int = 0
    verified_before: int = 0
    released: list[dict] = field(default_factory=list)

    def consider(self, plan, label):
        if plan is None or not np.isfinite(plan).all():
            return
        charge, discharge, state = plan.T
        if (min(charge.min(), discharge.min()) < -2e-6
                or max(charge.max(), discharge.max()) > POWER + 2e-5
                or np.minimum(charge, discharge).max() > 1e-7
                or state.min() < .1 * self.window.capacity - 2e-5
                or state.max() > .9 * self.window.capacity + 2e-5):
            return
        score = self.window.base_cost(plan)
        elapsed = perf_counter() - self.start
        self.seen += 1
        if elapsed > self.budget:
            return
        self.verified_before += 1
        if score < self.best:
            self.plan, self.best, self.release_s = plan.copy(), score, elapsed
            self.released.append(dict(wall_s=elapsed, objective=score, phase=label))

    def on_solve(self, reduced, values, old_plan, old_upper):
        plan, upper = reduced_incumbent(reduced, values, old_plan, old_upper)
        if values is not None:
            self.consider(reduced.decode(values), "reduced_solver")
        return plan, upper


def record_case(panel, case, budget, method):
    site, origin, net, timestamps, limit = case
    started = perf_counter()
    window = Window.make(net, timestamps, replay.INITIAL, replay.CAPACITY, limit)
    idle = window.idle()
    idle_score = window.base_cost(idle)
    observer = VisibleBest(window, started, budget, idle_score, idle)
    # Keep 10 of 100, 20 of 400, and 40 of 800 as fixed primary design points.
    initial_k = min(len(net), max(10, len(net) // 20))
    reduced_attempts, phases = [], []
    selection_time, optimization_time = 0., 0.
    rounds = 1 if method == "tail_medoids" else 3
    for iteration in range(rounds):
        if perf_counter() - started + .003 > budget:
            break
        prep = perf_counter()
        k = min(len(net), initial_k * 2**iteration) if method == "expanded_moments" else initial_k
        current = losses(window, observer.plan)
        clusters, thresholds, points = partition(window, current, k)
        remaining = budget - (perf_counter() - started)
        if iteration == 0:
            representatives, select_status = np.array([group[0] for group in clusters]), "medoids"
        else:
            representatives, select_status = balance_moments(
                clusters, current, thresholds, points, min(.13, .13 * remaining),
            )
        # Repeating each selected row by its cluster count conserves exact mass.
        groups = np.array([len(cluster) for cluster in clusters])
        reassigned = np.repeat(representatives, groups)
        assert len(reassigned) == len(net) and len(np.unique(representatives)) == k
        reduced = replace(window, net=net[reassigned])
        selection_time += perf_counter() - prep
        phase_begin = perf_counter()
        remaining = budget - (phase_begin - started)
        if remaining < .003:
            break
        starting_plan = observer.plan.copy()
        allowance = remaining if iteration == rounds - 1 else remaining / (rounds - iteration)
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(replay.cut_dispatch, "core_lp", add_soc_bounds))
            ctx.enter_context(patch.object(replay.cut_dispatch, "incumbent", observer.on_solve))
            ans = extensive_solve(reduced, budget=allowance, start=phase_begin,
                                  method="matrix_adaptive", hint=starting_plan)
        observer.consider(ans.plan, "reduced_return")
        optimization_time += perf_counter() - phase_begin
        phases.append(dict(iteration=iteration, solver_status=ans.status,
                           finished_reduced_certificate=bool(ans.tight),
                           representative_selection=select_status))
        reduced_attempts.append(dict(representatives=representatives.tolist(),
                                     original_cluster_counts=groups.tolist(),
                                     reduced_lower=ans.bound if np.isfinite(ans.bound) else None,
                                     reduced_upper=ans.objective))
    elapsed = perf_counter() - started
    audited = replay.physical_score(window, observer.plan)
    independent_idle = replay.physical_score(window, idle)
    np.testing.assert_allclose(audited, observer.best, atol=8e-8, rtol=2e-13)
    np.testing.assert_allclose(independent_idle, idle_score, atol=8e-8, rtol=2e-13)
    return dict(panel=panel, site=site, origin=origin, paths=len(net), budget_s=budget,
                method=method, reps=initial_k, max_reps=max((len(x["representatives"])
                     for x in reduced_attempts), default=0),
                elapsed_s=elapsed, release_s=observer.release_s,
                end_upper=audited, end_lower=-np.inf, cutoff_upper=audited, cutoff_lower=-np.inf,
                strict_certificate=False,
                idle_score=idle_score, better_than_idle=audited < idle_score - 1e-7,
                selection_time_s=selection_time, optimization_and_recheck_s=optimization_time,
                candidates_rechecked=observer.seen, verified_before=observer.verified_before,
                phases=json.dumps(phases), assignments=json.dumps(reduced_attempts),
                releases=json.dumps(observer.released))


def init_cpu(cpus):
    identity = current_process()._identity[-1]
    os.sched_setaffinity(0, {cpus[(identity - 1) % len(cpus)]})


def run_task(task):
    panel, case, budget, order = task
    return [record_case(panel, case, budget, method) for method in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", nargs="+", type=float, default=(1.25, 2.5))
    parser.add_argument("--cpus", nargs="+", type=int, default=(6, 7, 8))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:2])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frozen = list(frozen_cases())
    if args.smoke:
        frozen = [next((panel, case) for panel, case in frozen if case[0] == site
                       and len(case[2]) == size) for size in (100, 400, 800) for site in ("c", "f")]
    methods = tuple(args.methods)
    tasks = [(panel, case, budget, methods[(i + j) % len(methods):]
              + methods[:(i + j) % len(methods)])
             for j, budget in enumerate(args.budget)
             for i, (panel, case) in enumerate(frozen)]
    perm = np.random.default_rng(94315).permutation(len(tasks))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (ProcessPoolExecutor(max_workers=len(args.cpus), initializer=init_cpu,
                              initargs=(args.cpus,)) as pool,
          args.out.open("w", newline="") as handle):
        writer = None
        for i, rows in enumerate(pool.map(run_task, [tasks[index] for index in perm]), start=1):
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            if i % 8 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} paired scenarios completed", flush=True)


if __name__ == "__main__":
    main()
